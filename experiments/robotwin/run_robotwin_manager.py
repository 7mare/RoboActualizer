import csv
import json
import os
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import hydra
import yaml
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SINGLE_ENTRY = PROJECT_ROOT / "experiments" / "robotwin" / "eval_robotwin_single.py"
EVAL_STEP_LIMIT_FILE = PROJECT_ROOT / "third_party" / "RoboTwin" / "task_config" / "_eval_step_limit.yml"
TERMINATE_TIMEOUT_SEC = 10
POLL_INTERVAL_SEC = 2


def _resolve_path(path_str: str, *, base: Path) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(path_str))))
    if not path.is_absolute():
        path = (base / path).resolve()
    return path.resolve()


def _resolve_ckpt_tag(ckpt_path: Path) -> str:
    """Result directory name for a ckpt; must match eval_robotwin_single._resolve_ckpt_tag."""
    parts = ckpt_path.resolve().parts
    if "runs" in parts:
        runs_idx = parts.index("runs")
        if runs_idx + 2 >= len(parts):
            raise ValueError(
                f"`ckpt` under runs must follow .../runs/<task>/<date_dir>/..., got: {ckpt_path}"
            )
        task_name = parts[runs_idx + 1]
        date_dir = parts[runs_idx + 2]
        if task_name == "" or date_dir == "":
            raise ValueError(
                f"`ckpt` under runs must follow .../runs/<task>/<date_dir>/..., got: {ckpt_path}"
            )
        return f"{task_name}_{date_dir}"
    # Otherwise <run name>_<ckpt name>, so equal steps of different runs never collide.
    resolved = ckpt_path.resolve()
    if "checkpoints" in parts:
        ck_idx = parts.index("checkpoints")
        if ck_idx >= 1:
            return f"{parts[ck_idx - 1]}_{resolved.stem}"
    return resolved.stem


def _is_blocked_override(raw_override: str) -> bool:
    key = raw_override.split("=", 1)[0].lstrip("+~")
    if key in {
        "ckpt",
        "gpu_id",
        "EVALUATION.task_name",
        "EVALUATION.task_config",
        "EVALUATION.output_dir",
    }:
        return True
    return key.startswith("MULTIRUN.") or key.startswith("hydra.")


def _collect_worker_overrides() -> list[str]:
    return [ov for ov in HydraConfig.get().overrides.task if not _is_blocked_override(ov)]


def _load_all_tasks() -> list[str]:
    if not EVAL_STEP_LIMIT_FILE.exists():
        raise FileNotFoundError(f"Task list file not found: {EVAL_STEP_LIMIT_FILE}")
    with EVAL_STEP_LIMIT_FILE.open("r", encoding="utf-8") as f:
        task_map = yaml.safe_load(f)
    if not isinstance(task_map, dict) or len(task_map) == 0:
        raise ValueError(f"Invalid task map in: {EVAL_STEP_LIMIT_FILE}")
    tasks = list(task_map.keys())
    # Keep original order and remove duplicates.
    seen = set()
    dedup_tasks: list[str] = []
    for task in tasks:
        if task in seen:
            continue
        seen.add(task)
        dedup_tasks.append(task)
    return dedup_tasks


def _parse_success_rate(result_file: Path) -> float:
    if not result_file.exists():
        raise FileNotFoundError(f"Result file not found: {result_file}")
    text = result_file.read_text(encoding="utf-8")
    last_value: float | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "":
            continue
        try:
            last_value = float(stripped)
        except ValueError:
            continue
    if last_value is None:
        raise ValueError(f"Failed to parse success rate from: {result_file}")
    return last_value


def _phase_result_filename(phase: str) -> str:
    if phase == "clean":
        return "_result_clean.txt"
    if phase == "random":
        return "_result_random.txt"
    raise ValueError(f"Unsupported phase: {phase}")


def _mean_or_none(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    if len(valid) == 0:
        return None
    return float(sum(valid) / len(valid))


def _to_jsonable(value: float | None) -> float | None:
    if value is None:
        return None
    return float(value)


@dataclass
class RunningState:
    task_name: str
    gpu_id: int
    phase: str  # "clean" | "random"
    process: subprocess.Popen[str]


@hydra.main(version_base="1.3", config_path="../../configs", config_name="eval_robotwin_dits_clean.yaml")
def main(cfg: DictConfig):
    if cfg.ckpt is None:
        raise ValueError("`ckpt` must not be None.")
    if not SINGLE_ENTRY.exists():
        raise FileNotFoundError(f"Single evaluation entry not found: {SINGLE_ENTRY}")

    ckpt_path = _resolve_path(str(cfg.ckpt), base=PROJECT_ROOT)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt_tag = _resolve_ckpt_tag(ckpt_path)

    robotwin_root = _resolve_path(str(cfg.EVALUATION.robotwin_root), base=PROJECT_ROOT)
    if not robotwin_root.exists():
        raise FileNotFoundError(f"RoboTwin root not found: {robotwin_root}")

    num_gpus = int(cfg.MULTIRUN.num_gpus)
    if num_gpus <= 0:
        raise ValueError("`MULTIRUN.num_gpus` must be > 0.")
    max_tasks_per_gpu = int(cfg.MULTIRUN.max_tasks_per_gpu)
    if max_tasks_per_gpu <= 0:
        raise ValueError("`MULTIRUN.max_tasks_per_gpu` must be > 0.")
    # Physical GPU ids: workers set CUDA_VISIBLE_DEVICES themselves.
    explicit_gpu_ids = cfg.MULTIRUN.get("gpu_ids", None)
    if explicit_gpu_ids:
        gpu_ids = [int(g) for g in explicit_gpu_ids]
        if len(set(gpu_ids)) != len(gpu_ids):
            raise ValueError(f"Duplicate `MULTIRUN.gpu_ids`: {gpu_ids}")
        if any(g < 0 for g in gpu_ids):
            raise ValueError(f"`MULTIRUN.gpu_ids` must be non-negative: {gpu_ids}")
    else:
        gpu_ids = list(range(num_gpus))

    output_dir = _resolve_path(str(cfg.EVALUATION.output_dir), base=PROJECT_ROOT)
    run_ts = output_dir.name
    if run_ts == "":
        raise ValueError(f"Invalid EVALUATION.output_dir (missing run_ts): {output_dir}")
    # Resume: reuse a result dir and skip finished (task, phase) jobs.
    resume_dir_cfg = cfg.MULTIRUN.get("resume_dir", None)
    if resume_dir_cfg:
        run_output_dir = _resolve_path(str(resume_dir_cfg), base=PROJECT_ROOT)
        if not run_output_dir.is_dir():
            raise FileNotFoundError(f"`MULTIRUN.resume_dir` not found: {run_output_dir}")
        if run_output_dir.parent.name != ckpt_tag:
            raise ValueError(
                f"`MULTIRUN.resume_dir` belongs to {run_output_dir.parent.name!r}, not {ckpt_tag!r}."
            )
        # Workers derive their result dir from the last segment of EVALUATION.output_dir.
        run_ts = run_output_dir.name
        output_dir = output_dir.parent / run_ts
    else:
        run_output_dir = PROJECT_ROOT / "evaluate_results" / "robotwin" / ckpt_tag / run_ts
    run_output_dir.mkdir(parents=True, exist_ok=True)

    manager_log = run_output_dir / "manager.log"
    failed_tasks_file = run_output_dir / "failed_tasks.txt"
    summary_csv = run_output_dir / "summary.csv"
    summary_json = run_output_dir / "summary.json"

    task_name_cfg = cfg.EVALUATION.task_name
    task_file_cfg = cfg.MULTIRUN.get("task_file", None)
    if task_name_cfg is not None and str(task_name_cfg).strip() != "":
        tasks = [str(task_name_cfg)]
    elif task_file_cfg:
        # Task subset, one name per line ('#' comments), e.g. to split tasks across managers.
        task_file = _resolve_path(str(task_file_cfg), base=PROJECT_ROOT)
        if not task_file.exists():
            raise FileNotFoundError(f"`MULTIRUN.task_file` not found: {task_file}")
        all_tasks = set(_load_all_tasks())
        tasks = []
        for line in task_file.read_text(encoding="utf-8").splitlines():
            name = line.strip()
            if not name or name.startswith("#") or name in tasks:
                continue
            if name not in all_tasks:
                raise ValueError(f"Unknown task in `MULTIRUN.task_file`: {name!r}")
            tasks.append(name)
        if not tasks:
            raise ValueError(f"Empty `MULTIRUN.task_file`: {task_file}")
    else:
        tasks = _load_all_tasks()

    extra_overrides = _collect_worker_overrides()

    task_rates: dict[str, dict[str, float | None]] = {
        task: {"clean": None, "random": None} for task in tasks
    }
    failed_records: list[dict[str, Any]] = []
    running_states: list[RunningState] = []

    # Queue (task, first missing phase); clean chains into random, and each job runs at most once.
    def _done_rate(task_name: str, phase: str):
        f = run_output_dir / task_name / _phase_result_filename(phase)
        if not f.exists():
            return None
        try:
            return _parse_success_rate(f)
        except Exception:
            return None  # unreadable result: rerun

    # phase_order: "interleaved" (default) runs each task's clean phase and chains its random phase right after;
    # "clean_first" queues every clean phase before any random phase (Easy results arrive early).
    phase_order = str(cfg.MULTIRUN.get("phase_order", "interleaved") or "interleaved")
    if phase_order not in {"interleaved", "clean_first"}:
        raise ValueError(f"MULTIRUN.phase_order must be interleaved|clean_first, got {phase_order!r}")
    clean_first = phase_order == "clean_first"
    pending_tasks: deque[tuple[str, str]] = deque()
    random_later: list[tuple[str, str]] = []
    resumed_clean = resumed_random = 0
    for task in tasks:
        r_clean = _done_rate(task, "clean")
        r_random = _done_rate(task, "random")
        if r_clean is not None:
            task_rates[task]["clean"] = r_clean
            resumed_clean += 1
        if r_random is not None:
            task_rates[task]["random"] = r_random
            resumed_random += 1
        if clean_first:
            if r_clean is None:
                pending_tasks.append((task, "clean"))
            if r_random is None:
                random_later.append((task, "random"))
        elif r_clean is None:
            pending_tasks.append((task, "clean"))
        elif r_random is None:
            pending_tasks.append((task, "random"))
    pending_tasks.extend(random_later)
    if resumed_clean or resumed_random:
        print(
            f"[resume] reused clean {resumed_clean}/{len(tasks)}, "
            f"random {resumed_random}/{len(tasks)}; {len(pending_tasks)} jobs pending",
            flush=True,
        )

    phase_to_task_config = {
        "clean": "demo_clean",
        "random": "demo_randomized",
    }

    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with manager_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    # continue_from: a finished eval dir; each (task, phase) job starts at that run's recorded next_seed
    # (<task>/_episodes_<phase>.json), so this run adds episodes after the earlier ones (e.g. 25 + 75 = official 100).
    continue_from = cfg.MULTIRUN.get("continue_from", None)
    start_seeds: dict[tuple[str, str], int] = {}
    if continue_from:
        prev_dir = _resolve_path(str(continue_from), base=PROJECT_ROOT)
        if any(ov.split("=", 1)[0].lstrip("+~") == "EVALUATION.start_seed" for ov in extra_overrides):
            raise ValueError("MULTIRUN.continue_from sets EVALUATION.start_seed per job; do not pass it as well.")
        for task in tasks:
            for ph in ("clean", "random"):
                f = prev_dir / task / f"_episodes_{ph}.json"
                if not f.is_file():
                    raise FileNotFoundError(f"continue_from: missing {f}")
                start_seeds[(task, ph)] = int(json.loads(f.read_text(encoding="utf-8"))["next_seed"])
        print(f"[continue_from] {prev_dir}: per-task start seeds loaded for {len(tasks)} tasks", flush=True)

    def build_cmd(*, task_name: str, gpu_id: int, phase: str) -> list[str]:
        task_config = phase_to_task_config[phase]
        cmd = [
            sys.executable,
            str(SINGLE_ENTRY),
            # --config-name is not among the key=value overrides, so forward it explicitly.
            "--config-name",
            str(HydraConfig.get().job.config_name),
            f"ckpt={str(ckpt_path)}",
            f"gpu_id={gpu_id}",
            f"EVALUATION.task_name={task_name}",
            f"EVALUATION.task_config={task_config}",
            f"EVALUATION.output_dir={str(output_dir)}",
        ]
        cmd.extend(extra_overrides)
        if start_seeds:
            cmd.append(f"EVALUATION.start_seed={start_seeds[(task_name, phase)]}")
        return cmd

    def launch_phase(task_name: str, gpu_id: int, phase: str) -> RunningState:
        cmd = build_cmd(task_name=task_name, gpu_id=gpu_id, phase=phase)
        log(
            f"launch task={task_name} phase={phase} gpu={gpu_id} "
            f"cmd={' '.join(cmd)}"
        )
        process = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            text=True,
        )
        return RunningState(
            task_name=task_name,
            gpu_id=gpu_id,
            phase=phase,
            process=process,
        )

    def terminate_all_running() -> None:
        for state in list(running_states):
            if state.process.poll() is not None:
                continue
            log(f"terminating task={state.task_name} phase={state.phase} gpu={state.gpu_id}")
            state.process.terminate()
        deadline = time.time() + TERMINATE_TIMEOUT_SEC
        for state in list(running_states):
            if state.process.poll() is not None:
                continue
            remaining = max(0.0, deadline - time.time())
            try:
                state.process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                log(f"killing task={state.task_name} phase={state.phase} gpu={state.gpu_id}")
                state.process.kill()
                state.process.wait()

    def gpu_running_count(gpu_id: int) -> int:
        count = 0
        for state in running_states:
            if state.gpu_id != gpu_id:
                continue
            if state.process.poll() is None:
                count += 1
        return count

    def try_launch_pending(gpu_id: int) -> None:
        while len(pending_tasks) > 0 and gpu_running_count(gpu_id) < max_tasks_per_gpu:
            task_name, start_phase = pending_tasks.popleft()
            running_states.append(
                launch_phase(task_name=task_name, gpu_id=gpu_id, phase=start_phase)
            )

    def write_outputs() -> None:
        clean_mean = _mean_or_none([task_rates[t]["clean"] for t in tasks])
        random_mean = _mean_or_none([task_rates[t]["random"] for t in tasks])

        with summary_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task_name", "clean_success_rate", "random_success_rate"])
            for task in tasks:
                writer.writerow(
                    [
                        task,
                        task_rates[task]["clean"],
                        task_rates[task]["random"],
                    ]
                )
            writer.writerow(["__overall__", clean_mean, random_mean])

        payload = {
            "per_task": [
                {
                    "task_name": task,
                    "clean_success_rate": _to_jsonable(task_rates[task]["clean"]),
                    "random_success_rate": _to_jsonable(task_rates[task]["random"]),
                }
                for task in tasks
            ],
            "overall": {
                "clean_mean_success_rate": _to_jsonable(clean_mean),
                "random_mean_success_rate": _to_jsonable(random_mean),
            },
        }
        summary_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        with failed_tasks_file.open("w", encoding="utf-8") as f:
            for rec in failed_records:
                f.write(
                    f"{rec['task_name']},{rec['phase']},gpu={rec['gpu_id']},"
                    f"return_code={rec['return_code']},reason={rec['reason']}\n"
                )

    log(
        f"manager start tasks={len(tasks)} gpu_ids={gpu_ids} "
        f"max_tasks_per_gpu={max_tasks_per_gpu} output_dir={run_output_dir}"
    )

    # Launch initial tasks for each GPU up to capacity.
    for gpu_id in gpu_ids:
        try_launch_pending(gpu_id)

    has_failure = False
    failure_message = ""

    while len(running_states) > 0:
        progressed = False
        for state in list(running_states):
            gpu_id = state.gpu_id
            return_code = state.process.poll()
            if return_code is None:
                continue
            progressed = True
            running_states.remove(state)

            if return_code != 0:
                has_failure = True
                failure_message = (
                    f"worker failed: task={state.task_name}, phase={state.phase}, "
                    f"gpu={gpu_id}, return_code={return_code}"
                )
                failed_records.append(
                    {
                        "task_name": state.task_name,
                        "phase": state.phase,
                        "gpu_id": gpu_id,
                        "return_code": return_code,
                        "reason": "process_failed",
                    }
                )
                log(failure_message)
                terminate_all_running()
                running_states.clear()
                break

            result_file = run_output_dir / state.task_name / _phase_result_filename(state.phase)
            try:
                success_rate = _parse_success_rate(result_file)
            except Exception as exc:
                has_failure = True
                failure_message = (
                    f"result parse failed: task={state.task_name}, phase={state.phase}, "
                    f"gpu={gpu_id}, error={repr(exc)}"
                )
                failed_records.append(
                    {
                        "task_name": state.task_name,
                        "phase": state.phase,
                        "gpu_id": gpu_id,
                        "return_code": return_code,
                        "reason": "result_parse_failed",
                    }
                )
                log(failure_message)
                terminate_all_running()
                running_states.clear()
                break

            task_rates[state.task_name][state.phase] = success_rate
            log(
                f"done task={state.task_name} phase={state.phase} gpu={gpu_id} "
                f"success_rate={success_rate:.4f}"
            )

            if state.phase == "clean" and not clean_first:
                existing_random = _done_rate(state.task_name, "random")
                if existing_random is None:
                    running_states.append(launch_phase(
                        task_name=state.task_name,
                        gpu_id=gpu_id,
                        phase="random",
                    ))
                    continue
                task_rates[state.task_name]["random"] = existing_random
                log(f"skip task={state.task_name} phase=random (result exists: {existing_random:.4f})")

            try_launch_pending(gpu_id)

        if has_failure:
            break
        if not progressed:
            time.sleep(POLL_INTERVAL_SEC)

    # Mark not started tasks when failure happened.
    if has_failure:
        for task_name, start_phase in pending_tasks:
            failed_records.append(
                {
                    "task_name": task_name,
                    "phase": "not_started",
                    "gpu_id": -1,
                    "return_code": -1,
                    "reason": f"aborted_not_started(start_phase={start_phase})",
                }
            )

    write_outputs()
    log(f"summary saved: {summary_csv} and {summary_json}")

    if has_failure:
        raise RuntimeError(failure_message)

    log("manager finished successfully")


if __name__ == "__main__":
    main()
