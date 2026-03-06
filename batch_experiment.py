import argparse
import json
import queue
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


RESULT_JSON_PATTERN = re.compile(r"Results saved to\s+(.+\.json)")
RESULT_TXT_PATTERN = re.compile(
    r"Detailed log (?:written to|also saved to)\s+(.+\.txt)")


@dataclass
class RunTask:
    scenario_index: int
    scenario_id: str
    repeat: int
    seed: int
    run_id: str


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def read_success_run_ids(manifest_path: Path) -> set[str]:
    if not manifest_path.exists():
        return set()
    success_ids: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("status") == "success" and item.get("run_id"):
                success_ids.add(item["run_id"])
    return success_ids


def append_manifest(manifest_path: Path, payload: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def parse_result_paths(output: str) -> tuple[str | None, str | None]:
    json_match = RESULT_JSON_PATTERN.search(output)
    txt_match = RESULT_TXT_PATTERN.search(output)
    json_path = json_match.group(1).strip() if json_match else None
    txt_path = txt_match.group(1).strip() if txt_match else None
    return json_path, txt_path


def port_for_slot(slot: int) -> tuple[int, int, int]:
    """Return (router_port, fast_worker_port, slow_worker_port) for a given slot index."""
    return (9000 + slot, 50051 + slot * 10, 50052 + slot * 10)


def build_runner_config(
    run_id: str,
    scenario: dict[str, Any],
    global_cfg: dict[str, Any],
    seed: int,
    slot: int = 0,
) -> dict[str, Any]:
    routing_cfg = global_cfg.get("routing", {})
    policies = global_cfg.get(
        "policies", ["round_robin", "random", "least_outstanding", "linucb"]
    )
    scenario_worker = scenario.get("worker_profiles", {})

    fast = scenario_worker.get("fast", {})
    slow = scenario_worker.get("slow", {})

    requests = int(scenario.get("requests", global_cfg.get("requests", 10000)))
    concurrent_limit = int(
        scenario.get("concurrent_limit",
                     global_cfg.get("concurrent_limit", 20))
    )

    workload_cfg = dict(scenario.get("workload", {}))
    workload_cfg["seed"] = seed
    # 重试衰减参数：场景级覆写 > 全局默认
    workload_cfg.setdefault("retry_initial_prob",
                            float(routing_cfg.get("retry_initial_prob", 0.8)))
    workload_cfg.setdefault("retry_decay",
                            float(routing_cfg.get("retry_decay", 0.5)))
    workload_cfg.setdefault("retry_max",
                            int(routing_cfg.get("retry_max", 3)))

    router_port, fast_port, slow_port = port_for_slot(slot)

    # 会话配置 / 混沌注入配置（可选，场景级覆写全局）
    session_cfg = scenario.get("session", global_cfg.get("session", {}))
    chaos_cfg = scenario.get("chaos", global_cfg.get("chaos", None))

    return {
        "name": run_id,
        "routing": {
            "port": router_port,
            "policy": "linucb",
            "policies": policies,
            "routing_mode": routing_cfg.get("routing_mode", "sticky_session"),
            "linucb_alpha": float(routing_cfg.get("linucb_alpha", 1.0)),
            "linucb_lambda": float(routing_cfg.get("linucb_lambda", 0.1)),
            "linucb_feature_dim": int(routing_cfg.get("linucb_feature_dim", 4)),
            "linucb_forgetting_factor": float(routing_cfg.get("linucb_forgetting_factor", 1.0)),
            "linucb_congestion_beta": float(routing_cfg.get("linucb_congestion_beta", 0.0)),
            "reward_max_latency_ms": float(routing_cfg.get("reward_max_latency_ms", 1000.0)),
            "reward_success_weight": float(routing_cfg.get("reward_success_weight", 0.8)),
            "reward_latency_penalty_weight": float(routing_cfg.get("reward_latency_penalty_weight", 0.9)),
            "reward_failed_response_penalty": float(routing_cfg.get("reward_failed_response_penalty", -0.6)),
            "reward_rpc_failure_penalty": float(routing_cfg.get("reward_rpc_failure_penalty", -1.0)),
        },
        "workers": [
            {
                "id": "worker-fast",
                "profile": "fast",
                "port": fast_port,
                "capability": float(fast.get("capability", 0.3)),
                "base_latency_ms": float(fast.get("base_latency_ms", 50)),
                "latency_std": float(fast.get("latency_std", 10)),
            },
            {
                "id": "worker-slow",
                "profile": "slow",
                "port": slow_port,
                "capability": float(slow.get("capability", 0.9)),
                "base_latency_ms": float(slow.get("base_latency_ms", 500)),
                "latency_std": float(slow.get("latency_std", 100)),
            },
        ],
        "client": {
            "requests": requests,
            "concurrent_limit": concurrent_limit,
        },
        "workload": workload_cfg,
        "session": session_cfg,
        "chaos": chaos_cfg,
        "target": f"localhost:{router_port}",
        "scenario_metadata": {
            "scenario_id": scenario.get("id"),
            "description": scenario.get("description"),
            "heterogeneity_level": scenario.get("heterogeneity_level"),
            "workload_mix": scenario.get("workload_mix"),
        },
    }


def expand_tasks(matrix: dict[str, Any], repeats: int, base_seed: int) -> list[RunTask]:
    tasks: list[RunTask] = []
    scenarios = matrix.get("scenarios", [])
    for idx, scenario in enumerate(scenarios):
        scenario_id = scenario.get("id", f"scenario_{idx}")
        for rep in range(1, repeats + 1):
            seed = base_seed + idx * 1000 + rep
            run_id = f"{scenario_id}__r{rep:02d}__s{seed}"
            tasks.append(
                RunTask(
                    scenario_index=idx,
                    scenario_id=scenario_id,
                    repeat=rep,
                    seed=seed,
                    run_id=run_id,
                )
            )
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch experiment runner for scenario matrix")
    parser.add_argument(
        "--matrix",
        default="config/experiment_matrix.yaml",
        help="Path to experiment matrix YAML",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for manifest/config snapshots (default: results/batch_<batch_id>)",
    )
    parser.add_argument("--repeats", type=int,
                        default=None, help="Override repeats")
    parser.add_argument("--base-seed", type=int,
                        default=None, help="Override base seed")
    parser.add_argument("--max-retries", type=int,
                        default=None, help="Override max retries")
    parser.add_argument("--timeout-sec", type=int,
                        default=None, help="Override per-run timeout")
    parser.add_argument("--resume", action="store_true",
                        help="Skip runs already marked success")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print planned runs without execution")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only execute first N runs after resume filtering",
    )
    parser.add_argument(
        "--parallelism",
        type=int,
        default=3,
        help="Number of concurrent experiment slots (each slot = 1 router + 2 workers, default: 3)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    matrix_path = (project_root / args.matrix).resolve() if not Path(
        args.matrix).is_absolute() else Path(args.matrix)
    matrix = load_yaml(matrix_path)

    batch_cfg = matrix.get("batch", {})
    global_cfg = matrix.get("global", {})
    scenarios = matrix.get("scenarios", [])
    if not scenarios:
        raise ValueError(f"No scenarios found in matrix: {matrix_path}")

    batch_id = str(batch_cfg.get(
        "id", f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"))
    repeats = int(
        args.repeats if args.repeats is not None else batch_cfg.get("repeats", 30))
    base_seed = int(args.base_seed if args.base_seed is not None else batch_cfg.get(
        "base_seed", 20260227))
    max_retries = int(
        args.max_retries if args.max_retries is not None else batch_cfg.get("max_retries", 2))
    timeout_sec = int(
        args.timeout_sec if args.timeout_sec is not None else batch_cfg.get("timeout_sec", 900))

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else (project_root / "results" / f"batch_{batch_id}")
    )
    if not output_dir.is_absolute():
        output_dir = (project_root / output_dir).resolve()

    configs_dir = output_dir / "configs"
    manifest_path = output_dir / "manifest.jsonl"

    tasks = expand_tasks(matrix, repeats=repeats, base_seed=base_seed)
    successful_ids = read_success_run_ids(
        manifest_path) if args.resume else set()
    pending = [t for t in tasks if t.run_id not in successful_ids]

    if args.limit is not None:
        pending = pending[: args.limit]

    parallelism = args.parallelism

    print(
        f"Batch {batch_id}: scenarios={len(scenarios)}, repeats={repeats}, "
        f"total_runs={len(tasks)}, pending_runs={len(pending)}, parallelism={parallelism}"
    )
    print(f"Manifest: {manifest_path}")
    for i in range(parallelism):
        rp, fp, sp = port_for_slot(i)
        print(f"  slot {i}: router={rp}, worker-fast={fp}, worker-slow={sp}")

    if args.dry_run:
        for t in pending:
            print(f"DRY-RUN {t.run_id}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    results_subdir = output_dir / "results"
    results_subdir.mkdir(parents=True, exist_ok=True)

    # --- slot pool: each slot = dedicated port trio ---
    slot_pool: queue.Queue[int] = queue.Queue()
    for i in range(parallelism):
        slot_pool.put(i)

    manifest_lock = threading.Lock()
    counter_lock = threading.Lock()
    completed_count = 0

    def run_one(task: RunTask) -> None:
        nonlocal completed_count
        slot = slot_pool.get()
        try:
            scenario = scenarios[task.scenario_index]
            run_config = build_runner_config(
                run_id=task.run_id,
                scenario=scenario,
                global_cfg=global_cfg,
                seed=task.seed,
                slot=slot,
            )
            run_config_path = configs_dir / f"{task.run_id}.yaml"
            write_yaml(run_config_path, run_config)

            with counter_lock:
                completed_count += 1
                idx = completed_count
            print(f"[{idx}/{len(pending)}] slot={slot} Running {task.run_id}")

            attempt = 0
            status = "failed"
            exit_code: int | None = None
            error_message: str | None = None
            result_json_path: str | None = None
            result_txt_path: str | None = None
            started_at = datetime.now().isoformat(timespec="seconds")
            run_start = time.time()

            while attempt <= max_retries:
                attempt += 1
                cmd = [
                    sys.executable,
                    str(project_root / "experiment_runner.py"),
                    "--config",
                    str(run_config_path),
                    "--show-summary-only",
                    "--output-dir",
                    str(results_subdir),
                ]

                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=project_root,
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                    )
                    combined_output = f"{proc.stdout}\n{proc.stderr}"
                    exit_code = proc.returncode

                    parsed_json, parsed_txt = parse_result_paths(
                        combined_output)
                    if parsed_json:
                        result_json_path = parsed_json
                    if parsed_txt:
                        result_txt_path = parsed_txt

                    if proc.returncode == 0:
                        status = "success"
                        error_message = None
                        break
                    status = "failed"
                    error_message = f"non-zero exit: {proc.returncode}"
                except subprocess.TimeoutExpired:
                    status = "timeout"
                    exit_code = None
                    error_message = f"timeout after {timeout_sec}s"

            ended_at = datetime.now().isoformat(timespec="seconds")
            duration_sec = round(time.time() - run_start, 3)

            record = {
                "batch_id": batch_id,
                "run_id": task.run_id,
                "scenario_id": task.scenario_id,
                "repeat": task.repeat,
                "seed": task.seed,
                "status": status,
                "slot": slot,
                "retries_used": max(0, attempt - 1),
                "max_retries": max_retries,
                "start_ts": started_at,
                "end_ts": ended_at,
                "duration_sec": duration_sec,
                "exit_code": exit_code,
                "timeout_sec": timeout_sec,
                "config_path": str(run_config_path),
                "result_json_path": result_json_path,
                "result_txt_path": result_txt_path,
                "error_message": error_message,
            }
            with manifest_lock:
                append_manifest(manifest_path, record)

            status_icon = "✅" if status == "success" else "❌"
            print(f"{status_icon} slot={slot} {task.run_id} -> {status}")
        finally:
            slot_pool.put(slot)

    with ThreadPoolExecutor(max_workers=parallelism) as executor:
        futures = [executor.submit(run_one, task) for task in pending]
        for fut in as_completed(futures):
            exc = fut.exception()
            if exc:
                print(f"[ERROR] A task raised an exception: {exc}")

    print("Batch run complete.")
    print(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
