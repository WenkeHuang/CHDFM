#!/usr/bin/env python3

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional


FATAL_KEYWORDS = (
    "traceback",
    "sigterm",
    "actordied",
    "cuda out of memory",
    "segmentation fault",
    "sigsegv",
    "runtimeerror",
    "childfailederror",
    "failed to initialize",
)

HEALTHY_KEYWORDS = (
    "start validation",
    "finish validation",
    "load from checkpoint",
    "saving model",
    "before vllm offload",
    "after vllm wake up",
    "compute log probs",
    "start generating batch",
    "finish generating",
    "running step",
)


@dataclass
class GPUStat:
    index: int
    used_mb: int
    free_mb: int
    util: int
    app_pids: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch EasyR1 GRPO training and auto-resume on interruption.")
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--launch-script", required=True)
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--expected-gpus", default="")
    parser.add_argument("--exclude-gpus", default="")
    parser.add_argument("--log-file", default="")
    parser.add_argument("--launch-log-file", default="")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--low-mem-threshold-mb", type=int, default=8000)
    parser.add_argument("--low-util-threshold", type=int, default=10)
    parser.add_argument("--stall-seconds", type=int, default=1200)
    parser.add_argument("--idle-rounds", type=int, default=3)
    parser.add_argument("--cpu-idle-seconds", type=float, default=2.0)
    parser.add_argument("--restart-max-used-mb", type=int, default=2000)
    parser.add_argument("--restart-max-util", type=int, default=10)
    parser.add_argument("--required-gpu-count", type=int, default=4)
    parser.add_argument("--restart-grace-seconds", type=int, default=60)
    parser.add_argument("--kill-grace-seconds", type=int, default=15)
    parser.add_argument("--max-restarts", type=int, default=10)
    parser.add_argument("--expected-final-step", type=int, default=-1)
    parser.add_argument("--force-expected-gpus", action="store_true")
    parser.add_argument("--env", action="append", default=[], help="Extra env in KEY=VALUE form.")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--no-restart", action="store_true")
    return parser.parse_args()


def parse_int_list(raw: str) -> list[int]:
    if not raw.strip():
        return []
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def run_command(cmd: list[str], check: bool = True) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return proc.stdout


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def append_log(log_path: Path, message: str, **fields: Any) -> None:
    ts = time.strftime("%F %T")
    suffix = ""
    if fields:
        safe_fields = ", ".join(f"{key}={fields[key]}" for key in sorted(fields))
        suffix = f" | {safe_fields}"
    line = f"[{ts}] {message}{suffix}\n"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line)


def acquire_singleton_lock(lock_path: Path) -> Any:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close()
        return None
    lock_file.write(str(os.getpid()))
    lock_file.flush()
    return lock_file


def read_tail(path: Path, max_bytes: int = 65536) -> str:
    if not path.exists():
        return ""
    size = path.stat().st_size
    with path.open("rb") as f:
        if size > max_bytes:
            f.seek(-max_bytes, os.SEEK_END)
        return f.read().decode("utf-8", errors="ignore")


def contains_keyword(text: str, keywords: tuple[str, ...]) -> Optional[str]:
    lowered = text.lower()
    for keyword in keywords:
        if keyword in lowered:
            return keyword
    return None


def parse_process_table() -> dict[int, tuple[int, str]]:
    table: dict[int, tuple[int, str]] = {}
    output = run_command(["ps", "-eo", "pid=,ppid=,args="], check=True)
    for raw in output.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split(None, 2)
        if len(parts) < 3:
            continue
        pid = int(parts[0])
        ppid = int(parts[1])
        cmd = parts[2]
        table[pid] = (ppid, cmd)
    return table


def find_root_pid(process_table: dict[int, tuple[int, str]], experiment_name: str, launch_script: str) -> Optional[int]:
    python_candidates: list[int] = []
    bash_candidates: list[int] = []
    for pid, (_, cmd) in process_table.items():
        if "verl.trainer.main" in cmd and f"trainer.experiment_name={experiment_name}" in cmd:
            python_candidates.append(pid)
        elif (
            "easyr1_watchdog.py" not in cmd
            and cmd.startswith("bash ")
            and launch_script in cmd
        ):
            bash_candidates.append(pid)
    if python_candidates:
        return min(python_candidates)
    if bash_candidates:
        return min(bash_candidates)
    return None


def collect_descendants(process_table: dict[int, tuple[int, str]], root_pid: Optional[int]) -> list[int]:
    if root_pid is None:
        return []
    children: dict[int, list[int]] = {}
    for pid, (ppid, _) in process_table.items():
        children.setdefault(ppid, []).append(pid)
    result: list[int] = []
    stack = [root_pid]
    seen = set()
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        result.append(current)
        stack.extend(children.get(current, []))
    return sorted(result)


def read_cpu_ticks(pid: int) -> int:
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.exists():
        return 0
    try:
        raw = stat_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return 0
    fields = raw.split()
    if len(fields) < 15:
        return 0
    return int(fields[13]) + int(fields[14])


def total_cpu_ticks(pids: list[int]) -> int:
    return sum(read_cpu_ticks(pid) for pid in pids)


def query_gpu_stats() -> dict[int, GPUStat]:
    gpu_output = run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    compute_output = run_command(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        check=False,
    )

    uuid_to_index: dict[str, int] = {}
    stats: dict[int, GPUStat] = {}
    for raw in gpu_output.splitlines():
        if not raw.strip():
            continue
        index, uuid, used_mb, free_mb, util = [item.strip() for item in raw.split(",")]
        gpu_index = int(index)
        uuid_to_index[uuid] = gpu_index
        stats[gpu_index] = GPUStat(
            index=gpu_index,
            used_mb=int(used_mb),
            free_mb=int(free_mb),
            util=int(util),
            app_pids=[],
        )

    for raw in compute_output.splitlines():
        if not raw.strip():
            continue
        parts = [item.strip() for item in raw.split(",")]
        if len(parts) < 2:
            continue
        uuid, pid_raw = parts[0], parts[1]
        if uuid not in uuid_to_index:
            continue
        gpu_index = uuid_to_index[uuid]
        try:
            pid = int(pid_raw)
        except ValueError:
            continue
        stats[gpu_index].app_pids.append(pid)

    return stats


def latest_step_from_log(log_path: Path) -> int:
    if not log_path.exists():
        return -1
    max_step = -1
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            step = obj.get("step")
            if isinstance(step, int):
                max_step = max(max_step, step)
    return max_step


def latest_checkpoint_step(checkpoint_dir: Path) -> int:
    tracker_path = checkpoint_dir / "checkpoint_tracker.json"
    if tracker_path.exists():
        tracker = load_json(tracker_path)
        step = tracker.get("last_global_step")
        if isinstance(step, int):
            candidate = checkpoint_dir / f"global_step_{step}"
            if candidate.exists():
                return step
    max_step = -1
    for child in checkpoint_dir.iterdir() if checkpoint_dir.exists() else []:
        if child.is_dir() and child.name.startswith("global_step_"):
            try:
                max_step = max(max_step, int(child.name.split("_")[-1]))
            except ValueError:
                continue
    return max_step


def latest_checkpoint_path(checkpoint_dir: Path) -> Optional[Path]:
    step = latest_checkpoint_step(checkpoint_dir)
    if step < 0:
        return None
    path = checkpoint_dir / f"global_step_{step}"
    return path if path.exists() else None


def find_training_steps(config_obj: Any) -> list[int]:
    found: list[int] = []
    if isinstance(config_obj, dict):
        for key, value in config_obj.items():
            if key == "training_steps" and isinstance(value, int):
                found.append(value)
            else:
                found.extend(find_training_steps(value))
    elif isinstance(config_obj, list):
        for item in config_obj:
            found.extend(find_training_steps(item))
    return found


def expected_final_step(experiment_config_path: Path, cli_value: int) -> int:
    if cli_value > 0:
        return cli_value
    config = load_json(experiment_config_path)
    steps = find_training_steps(config)
    return max(steps) if steps else -1


def parse_env_overrides(raw_items: list[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"invalid env override: {item}")
        key, value = item.split("=", 1)
        overrides[key] = value
    return overrides


def matching_running_pids(pids: list[int]) -> list[int]:
    return [pid for pid in pids if Path(f"/proc/{pid}").exists()]


def kill_pids(pids: list[int], sig: int) -> None:
    for pid in pids:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            continue
        except PermissionError:
            continue


def terminate_process_tree(pids: list[int], grace_seconds: int, log_path: Path) -> None:
    alive = matching_running_pids(sorted(set(pids)))
    if not alive:
        return
    append_log(log_path, "terminate training tree", pids=",".join(str(pid) for pid in alive))
    kill_pids(alive, signal.SIGTERM)
    deadline = time.time() + grace_seconds
    while time.time() < deadline:
        remaining = matching_running_pids(alive)
        if not remaining:
            return
        time.sleep(1)
    remaining = matching_running_pids(alive)
    if remaining:
        append_log(log_path, "force kill training tree", pids=",".join(str(pid) for pid in remaining))
        kill_pids(remaining, signal.SIGKILL)


def low_usage_target_gpus(target_gpus: list[int], gpu_stats: dict[int, GPUStat], low_mem_threshold_mb: int, low_util_threshold: int) -> tuple[bool, str]:
    if not target_gpus:
        return False, "no-target-gpus"
    mem_low = 0
    util_low = 0
    for gpu in target_gpus:
        stat = gpu_stats.get(gpu)
        if stat is None:
            continue
        if stat.used_mb <= low_mem_threshold_mb:
            mem_low += 1
        if stat.util <= low_util_threshold:
            util_low += 1
    majority = max(1, len(target_gpus) // 2 + len(target_gpus) % 2)
    mem_flag = mem_low >= majority
    util_flag = util_low >= majority
    if mem_flag and util_flag:
        return True, "low-mem-and-low-util"
    if mem_flag:
        return True, "low-mem"
    if util_flag:
        return True, "low-util"
    return False, "active"


def detect_active_gpus(descendant_pids: list[int], gpu_stats: dict[int, GPUStat]) -> list[int]:
    pid_set = set(descendant_pids)
    active: list[int] = []
    for gpu, stat in gpu_stats.items():
        if pid_set.intersection(stat.app_pids):
            active.append(gpu)
    return sorted(active)


def group_available(
    group: list[int],
    gpu_stats: dict[int, GPUStat],
    max_used_mb: int,
    max_util: int,
    ignore_pids: set[int],
) -> bool:
    if not group:
        return False
    for gpu in group:
        stat = gpu_stats.get(gpu)
        if stat is None:
            return False
        foreign_pids = [pid for pid in stat.app_pids if pid not in ignore_pids]
        if foreign_pids:
            return False
        if stat.used_mb > max_used_mb or stat.util > max_util:
            return False
    return True


def pick_free_gpus(
    gpu_stats: dict[int, GPUStat],
    required_gpu_count: int,
    exclude_gpus: list[int],
    max_used_mb: int,
    max_util: int,
    ignore_pids: set[int],
) -> list[int]:
    candidates: list[tuple[int, int]] = []
    for gpu, stat in gpu_stats.items():
        if gpu in exclude_gpus:
            continue
        foreign_pids = [pid for pid in stat.app_pids if pid not in ignore_pids]
        if foreign_pids:
            continue
        if stat.used_mb > max_used_mb or stat.util > max_util:
            continue
        candidates.append((gpu, stat.free_mb))
    candidates.sort(key=lambda item: item[1], reverse=True)
    selected = [gpu for gpu, _ in candidates[:required_gpu_count]]
    return selected if len(selected) >= required_gpu_count else []


def launch_training(
    launch_script: Path,
    checkpoint_dir: Path,
    latest_ckpt: Optional[Path],
    selected_gpus: list[int],
    launch_log_path: Path,
    env_overrides: dict[str, str],
) -> int:
    env = os.environ.copy()
    env.update(env_overrides)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in selected_gpus)
    if latest_ckpt is not None:
        env["LOAD_CHECKPOINT_PATH"] = str(latest_ckpt)
    else:
        env.pop("LOAD_CHECKPOINT_PATH", None)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    launch_log_path.parent.mkdir(parents=True, exist_ok=True)
    with launch_log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"\n[{time.strftime('%F %T')}] launch watchdog restart\n")
        log_file.flush()
        proc = subprocess.Popen(
            ["bash", str(launch_script)],
            cwd=str(launch_script.parent.parent),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return proc.pid


def format_gpu_summary(target_gpus: list[int], gpu_stats: dict[int, GPUStat]) -> str:
    chunks = []
    for gpu in target_gpus:
        stat = gpu_stats.get(gpu)
        if stat is None:
            chunks.append(f"{gpu}:missing")
            continue
        chunks.append(f"{gpu}:{stat.used_mb}MB/{stat.util}%")
    return " ".join(chunks)


def main() -> int:
    args = parse_args()

    launch_script = Path(args.launch_script).resolve()
    checkpoint_dir = Path(args.checkpoint_dir or f"${CHDFM_REPO_ROOT}/frameworks/easyr1/checkpoints/{args.experiment_name}").resolve()
    experiment_log_path = checkpoint_dir / "experiment_log.jsonl"
    experiment_config_path = checkpoint_dir / "experiment_config.json"
    state_path = checkpoint_dir / "watchdog_state.json"
    lock_path = checkpoint_dir / "watchdog.lock"
    log_path = Path(args.log_file).resolve() if args.log_file else checkpoint_dir / "watchdog.log"
    launch_log_path = Path(args.launch_log_file).resolve() if args.launch_log_file else checkpoint_dir / "watchdog_launch.log"

    log_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    lock_handle = acquire_singleton_lock(lock_path)
    if lock_handle is None:
        append_log(log_path, "watchdog already running, exit")
        return 0

    env_overrides = parse_env_overrides(args.env)
    preferred_gpus = parse_int_list(args.expected_gpus)
    exclude_gpus = parse_int_list(args.exclude_gpus)
    clock_ticks = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    cpu_idle_threshold_ticks = max(1, int(args.cpu_idle_seconds * clock_ticks))
    expected_step = expected_final_step(experiment_config_path, args.expected_final_step)

    state = load_json(state_path)
    if not preferred_gpus and isinstance(state.get("preferred_gpus"), list):
        preferred_gpus = [int(item) for item in state["preferred_gpus"]]

    last_step = latest_step_from_log(experiment_log_path)
    last_ckpt_step = latest_checkpoint_step(checkpoint_dir)
    last_progress_ts = time.time()
    if last_step >= 0 or last_ckpt_step >= 0:
        last_progress_ts = max(
            experiment_log_path.stat().st_mtime if experiment_log_path.exists() else 0.0,
            checkpoint_dir.stat().st_mtime if checkpoint_dir.exists() else 0.0,
        )

    prev_root_pid: Optional[int] = None
    prev_cpu_ticks = 0
    low_usage_since: Optional[float] = None
    idle_rounds = 0

    append_log(
        log_path,
        "watchdog started",
        experiment=args.experiment_name,
        checkpoint_dir=str(checkpoint_dir),
        expected_final_step=expected_step,
        preferred_gpus=",".join(str(gpu) for gpu in preferred_gpus) if preferred_gpus else "auto",
        force_expected_gpus=args.force_expected_gpus,
    )

    while True:
        now = time.time()
        process_table = parse_process_table()
        root_pid = find_root_pid(process_table, args.experiment_name, str(launch_script))
        descendants = collect_descendants(process_table, root_pid)
        gpu_stats = query_gpu_stats()

        if root_pid is not None and not preferred_gpus:
            detected_gpus = detect_active_gpus(descendants, gpu_stats)
            if detected_gpus:
                preferred_gpus = detected_gpus

        target_gpus = preferred_gpus or detect_active_gpus(descendants, gpu_stats)
        current_step = latest_step_from_log(experiment_log_path)
        current_ckpt_step = latest_checkpoint_step(checkpoint_dir)

        if current_step > last_step or current_ckpt_step > last_ckpt_step:
            last_progress_ts = now
            last_step = current_step
            last_ckpt_step = current_ckpt_step
            append_log(
                log_path,
                "progress observed",
                step=current_step,
                checkpoint_step=current_ckpt_step,
                gpus=format_gpu_summary(target_gpus, gpu_stats),
            )

        cpu_ticks = total_cpu_ticks(descendants)
        if root_pid != prev_root_pid:
            prev_cpu_ticks = cpu_ticks
        cpu_delta = max(0, cpu_ticks - prev_cpu_ticks)
        prev_cpu_ticks = cpu_ticks
        prev_root_pid = root_pid

        launch_tail = read_tail(launch_log_path)
        fatal_keyword = contains_keyword(launch_tail, FATAL_KEYWORDS)
        healthy_keyword = contains_keyword(launch_tail, HEALTHY_KEYWORDS)
        low_usage, low_reason = low_usage_target_gpus(
            target_gpus,
            gpu_stats,
            args.low_mem_threshold_mb,
            args.low_util_threshold,
        )

        if low_usage:
            if low_usage_since is None:
                low_usage_since = now
            if cpu_delta <= cpu_idle_threshold_ticks:
                idle_rounds += 1
            else:
                idle_rounds = 0
        else:
            low_usage_since = None
            idle_rounds = 0

        state.update(
            {
                "experiment_name": args.experiment_name,
                "preferred_gpus": target_gpus or preferred_gpus,
                "root_pid": root_pid,
                "descendant_pids": descendants,
                "last_seen_step": current_step,
                "last_seen_checkpoint_step": current_ckpt_step,
                "expected_final_step": expected_step,
                "last_seen_at": now,
                "last_progress_at": last_progress_ts,
                "last_low_usage_reason": low_reason,
                "last_cpu_delta_ticks": cpu_delta,
            }
        )
        dump_json(state_path, state)

        completed = expected_step > 0 and max(current_step, current_ckpt_step) >= expected_step
        if completed and root_pid is None:
            append_log(log_path, "training completed, watchdog exit", step=max(current_step, current_ckpt_step))
            return 0

        should_restart = False
        reason = ""
        if root_pid is None and not completed:
            should_restart = True
            reason = "training-process-missing"
        elif fatal_keyword:
            should_restart = True
            reason = f"fatal-log:{fatal_keyword}"
        elif low_usage and low_usage_since is not None:
            low_usage_duration = now - low_usage_since
            stalled = (
                low_usage_duration >= args.stall_seconds
                and idle_rounds >= args.idle_rounds
                and now - last_progress_ts >= args.stall_seconds
                and healthy_keyword is None
            )
            if stalled:
                should_restart = True
                reason = f"stall:{low_reason}"

        append_log(
            log_path,
            "watchdog heartbeat",
            root_pid=root_pid if root_pid is not None else "none",
            step=current_step,
            checkpoint_step=current_ckpt_step,
            gpus=format_gpu_summary(target_gpus, gpu_stats),
            low_usage=low_usage,
            low_reason=low_reason,
            cpu_delta_ticks=cpu_delta,
            idle_rounds=idle_rounds,
            should_restart=should_restart,
            reason=reason or "healthy",
        )

        if should_restart:
            restart_count = int(state.get("restart_count", 0))
            if args.no_restart:
                append_log(log_path, "restart skipped due to --no-restart", reason=reason)
            elif restart_count >= args.max_restarts:
                append_log(log_path, "restart limit reached, watchdog exit", restart_count=restart_count, reason=reason)
                return 1
            else:
                stale_pids = set(int(pid) for pid in state.get("descendant_pids", [])) | set(descendants)
                terminate_process_tree(sorted(stale_pids), args.kill_grace_seconds, log_path)
                time.sleep(5)

                gpu_stats = query_gpu_stats()
                if args.force_expected_gpus and preferred_gpus:
                    selected_gpus = preferred_gpus
                else:
                    preferred_ok = group_available(
                        target_gpus,
                        gpu_stats,
                        args.restart_max_used_mb,
                        args.restart_max_util,
                        ignore_pids=set(),
                    )
                    if preferred_ok:
                        selected_gpus = target_gpus
                    else:
                        selected_gpus = pick_free_gpus(
                            gpu_stats,
                            args.required_gpu_count,
                            exclude_gpus,
                            args.restart_max_used_mb,
                            args.restart_max_util,
                            ignore_pids=set(),
                        )

                if len(selected_gpus) < args.required_gpu_count:
                    append_log(log_path, "restart delayed, insufficient free gpus", reason=reason)
                else:
                    latest_ckpt = latest_checkpoint_path(checkpoint_dir)
                    launcher_pid = launch_training(
                        launch_script=launch_script,
                        checkpoint_dir=checkpoint_dir,
                        latest_ckpt=latest_ckpt,
                        selected_gpus=selected_gpus,
                        launch_log_path=launch_log_path,
                        env_overrides=env_overrides,
                    )
                    state["restart_count"] = restart_count + 1
                    state["last_restart_reason"] = reason
                    state["last_restart_at"] = time.time()
                    state["preferred_gpus"] = selected_gpus
                    state["last_launcher_pid"] = launcher_pid
                    dump_json(state_path, state)
                    append_log(
                        log_path,
                        "restart launched",
                        reason=reason,
                        launcher_pid=launcher_pid,
                        gpus=",".join(str(gpu) for gpu in selected_gpus),
                        checkpoint=str(latest_ckpt) if latest_ckpt is not None else "none",
                    )
                    preferred_gpus = selected_gpus
                    low_usage_since = None
                    idle_rounds = 0
                    time.sleep(args.restart_grace_seconds)

        if args.once:
            lock_handle.flush()
            return 0

        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    sys.exit(main())
