import argparse
import csv
import json
from pathlib import Path
from typing import Any


BASELINES = [
    "round_robin",
    "random",
    "least_outstanding",
    "quality_threshold",
    "success_rate_greedy",
    "bucketed_success_rate_greedy",
    "oracle_capability",
]

PRIMARY_BASELINES = [
    "quality_threshold",
    "success_rate_greedy",
    "bucketed_success_rate_greedy",
    "oracle_capability",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def safe_load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def extract_policy_row(
    manifest_item: dict[str, Any],
    policy_item: dict[str, Any],
) -> dict[str, Any]:
    metrics = policy_item.get("metrics", {}) or {}
    throughput = metrics.get("throughput", {}) or {}
    rt = metrics.get("round_trip_latency_ms", {}) or {}
    worker = metrics.get("worker_latency_ms", {}) or {}
    worker_distribution = metrics.get("worker_distribution", {}) or {}
    session_m = metrics.get("session_metrics", {}) or {}

    total_requests = float(throughput.get("total_requests", 0) or 0)
    fast_count = float(worker_distribution.get("worker-fast", 0) or 0)
    slow_count = float(worker_distribution.get("worker-slow", 0) or 0)

    run_meta = policy_item.get("run_metadata", {}) or {}
    workload_meta = run_meta.get("workload", {}) or {}

    return {
        "batch_id": manifest_item.get("batch_id"),
        "run_id": manifest_item.get("run_id"),
        "scenario_id": manifest_item.get("scenario_id"),
        "repeat": manifest_item.get("repeat"),
        "seed": manifest_item.get("seed"),
        "status": manifest_item.get("status"),
        "duration_sec": manifest_item.get("duration_sec"),
        "result_json_path": manifest_item.get("result_json_path"),
        "result_txt_path": manifest_item.get("result_txt_path"),
        "policy": policy_item.get("policy"),
        "policy_success": policy_item.get("success"),
        "routing_mode": run_meta.get("routing_mode"),
        "requests": throughput.get("total_requests"),
        "success_count": throughput.get("success_count"),
        "fail_count": throughput.get("fail_count"),
        "success_rate": throughput.get("success_rate"),
        "qps": throughput.get("qps"),
        "total_time_sec": throughput.get("total_time_sec"),
        "rt_mean_ms": rt.get("mean"),
        "rt_median_ms": rt.get("median"),
        "rt_p95_ms": rt.get("p95"),
        "rt_p99_ms": rt.get("p99"),
        "rt_std_ms": rt.get("std"),
        "worker_mean_ms": worker.get("mean"),
        "worker_median_ms": worker.get("median"),
        "worker_p95_ms": worker.get("p95"),
        "worker_p99_ms": worker.get("p99"),
        "worker_std_ms": worker.get("std"),
        "worker_fast_ratio": ratio(fast_count, total_requests),
        "worker_slow_ratio": ratio(slow_count, total_requests),
        "linucb_alpha": run_meta.get("linucb_alpha"),
        "linucb_lambda": run_meta.get("linucb_lambda"),
        "workload_simple_ratio": workload_meta.get("simple_ratio"),
        "workload_simple_range": workload_meta.get("simple_complexity_range"),
        "workload_complex_range": workload_meta.get("complex_complexity_range"),
        "workload_seed": workload_meta.get("seed"),
        # Session / retry metrics (populated only for send_sessions() runs)
        "session_num_sessions": session_m.get("num_sessions"),
        "session_mean_turns": session_m.get("mean_turns_to_success"),
        "session_mean_retries": session_m.get("mean_retries_per_session"),
        "session_p95_retries": session_m.get("p95_retries"),
    }


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def to_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_delta_rows(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, int], dict[str, dict[str, Any]]] = {}
    for row in summary_rows:
        if row.get("status") != "success":
            continue
        repeat_val = to_int(row.get("repeat"))
        seed_val = to_int(row.get("seed"))
        if repeat_val is None or seed_val is None:
            continue
        key = (
            str(row.get("scenario_id")),
            repeat_val,
            seed_val,
        )
        grouped.setdefault(key, {})[str(row.get("policy"))] = row

    delta_rows: list[dict[str, Any]] = []

    for (scenario_id, repeat, seed), policies in grouped.items():
        linucb = policies.get("linucb")
        if not linucb:
            continue

        linucb_p95 = to_float(linucb.get("rt_p95_ms"))
        linucb_qps = to_float(linucb.get("qps"))
        linucb_success_rate = to_float(linucb.get("success_rate"))

        for baseline in BASELINES:
            base = policies.get(baseline)
            if not base:
                continue

            base_p95 = to_float(base.get("rt_p95_ms"))
            base_qps = to_float(base.get("qps"))
            base_success_rate = to_float(base.get("success_rate"))

            delta_rows.append(
                {
                    "scenario_id": scenario_id,
                    "repeat": repeat,
                    "seed": seed,
                    "baseline": baseline,
                    "linucb_p95_ms": linucb_p95,
                    "baseline_p95_ms": base_p95,
                    "delta_p95_ms": (linucb_p95 - base_p95)
                    if linucb_p95 is not None and base_p95 is not None
                    else None,
                    "linucb_qps": linucb_qps,
                    "baseline_qps": base_qps,
                    "delta_qps": (linucb_qps - base_qps)
                    if linucb_qps is not None and base_qps is not None
                    else None,
                    "linucb_success_rate": linucb_success_rate,
                    "baseline_success_rate": base_success_rate,
                    "delta_success_rate": (linucb_success_rate - base_success_rate)
                    if linucb_success_rate is not None and base_success_rate is not None
                    else None,
                }
            )

    return delta_rows


def build_scenario_summary(delta_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generate high-level scenario-based summary aggregating all runs and baselines."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in delta_rows:
        scenario = str(row.get("scenario_id"))
        grouped.setdefault(scenario, []).append(row)

    summary_rows: list[dict[str, Any]] = []

    for scenario, runs in grouped.items():
        primary_runs = [
            r for r in runs if str(r.get("baseline")) in PRIMARY_BASELINES
        ]
        focus_runs = primary_runs if primary_runs else runs
        focus_name = "primary" if primary_runs else "all"

        # Focus metrics (used by downstream analysis and plots)
        qps_deltas = [r.get("delta_qps")
                      for r in focus_runs if r.get("delta_qps") is not None]
        p95_deltas = [r.get("delta_p95_ms")
                      for r in focus_runs if r.get("delta_p95_ms") is not None]

        qps_wins = sum(1 for d in qps_deltas if d is not None and d > 0)
        # negative delta = lower latency = better
        p95_wins = sum(1 for d in p95_deltas if d is not None and d < 0)

        avg_qps_delta = sum(d for d in qps_deltas if d is not None) / \
            len(qps_deltas) if qps_deltas else None
        avg_p95_delta = sum(d for d in p95_deltas if d is not None) / \
            len(p95_deltas) if p95_deltas else None

        # Calculate percentage improvements for focus runs
        qps_improvement_pct = None
        p95_improvement_pct = None

        if avg_qps_delta is not None and focus_runs:
            baseline_qps_values = [
                value
                for r in focus_runs
                if (value := to_float(r.get("baseline_qps"))) is not None
            ]
            baseline_qps = (
                sum(baseline_qps_values) / len(baseline_qps_values)
                if baseline_qps_values else None
            )
            if baseline_qps and baseline_qps > 0:
                qps_improvement_pct = (avg_qps_delta / baseline_qps) * 100

        if avg_p95_delta is not None and focus_runs:
            baseline_p95_values = [
                value
                for r in focus_runs
                if (value := to_float(r.get("baseline_p95_ms"))) is not None
            ]
            baseline_p95 = (
                sum(baseline_p95_values) / len(baseline_p95_values)
                if baseline_p95_values else None
            )
            if baseline_p95 and baseline_p95 > 0:
                # negative delta = better (lower latency)
                p95_improvement_pct = (-avg_p95_delta / baseline_p95) * 100

        # All-baseline reference metrics
        all_qps_deltas = [
            value
            for r in runs
            if (value := to_float(r.get("delta_qps"))) is not None
        ]
        all_p95_deltas = [
            value
            for r in runs
            if (value := to_float(r.get("delta_p95_ms"))) is not None
        ]
        avg_qps_delta_all = sum(all_qps_deltas) / \
            len(all_qps_deltas) if all_qps_deltas else None
        avg_p95_delta_all = sum(all_p95_deltas) / \
            len(all_p95_deltas) if all_p95_deltas else None

        summary_rows.append({
            "scenario_id": scenario,
            "total_runs": len(runs),
            "focus_baseline_set": focus_name,
            "focus_baseline_count": len(focus_runs),
            "avg_qps_delta": avg_qps_delta,
            "qps_improvement_pct": qps_improvement_pct,
            "qps_wins": qps_wins,
            "qps_win_rate": (qps_wins / len(qps_deltas) * 100) if qps_deltas else None,
            "avg_p95_delta_ms": avg_p95_delta,
            "p95_improvement_pct": p95_improvement_pct,
            "p95_wins": p95_wins,
            "p95_win_rate": (p95_wins / len(p95_deltas) * 100) if p95_deltas else None,
            "avg_qps_delta_all": avg_qps_delta_all,
            "avg_p95_delta_ms_all": avg_p95_delta_all,
        })

    return summary_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            f.write("")
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_manifest_path(project_root: Path, manifest_arg: str | None) -> Path:
    if manifest_arg:
        p = Path(manifest_arg)
        return p if p.is_absolute() else (project_root / p).resolve()

    batch_dirs = sorted(
        (project_root / "results").glob("batch_*"), key=lambda x: x.stat().st_mtime)
    if not batch_dirs:
        raise FileNotFoundError(
            "No batch_* directory found under results/. Please provide --manifest.")

    latest_batch_dir = batch_dirs[-1]
    manifest = latest_batch_dir / "manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(
            f"Manifest not found in latest batch dir: {manifest}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate batch experiment outputs into summary CSVs")
    parser.add_argument(
        "--manifest",
        default=None,
        help="Path to manifest.jsonl (default: latest results/batch_*/manifest.jsonl)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Path to summary CSV (default: <manifest_dir>/summary.csv)",
    )
    parser.add_argument(
        "--delta-out",
        default=None,
        help="Path to delta CSV (default: <manifest_dir>/summary_deltas.csv)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    try:
        manifest_path = resolve_manifest_path(project_root, args.manifest)
    except FileNotFoundError as exc:
        print(str(exc))
        print("Tip: run batch_experiment.py first, or pass --manifest <path>.")
        return
    manifest_items = read_jsonl(manifest_path)

    summary_rows: list[dict[str, Any]] = []

    for item in manifest_items:
        if item.get("status") != "success":
            continue
        result_json_path = item.get("result_json_path")
        if not result_json_path:
            continue

        result_path = Path(result_json_path)
        if not result_path.is_absolute():
            result_path = (project_root / result_json_path).resolve()
        if not result_path.exists():
            continue

        policy_items = safe_load_json(result_path)
        if not isinstance(policy_items, list):
            continue

        for policy_item in policy_items:
            if not isinstance(policy_item, dict):
                continue
            summary_rows.append(extract_policy_row(item, policy_item))

    summary_out = (
        Path(args.out)
        if args.out
        else manifest_path.parent / "summary.csv"
    )
    if not summary_out.is_absolute():
        summary_out = (project_root / summary_out).resolve()

    delta_out = (
        Path(args.delta_out)
        if args.delta_out
        else manifest_path.parent / "summary_deltas.csv"
    )
    if not delta_out.is_absolute():
        delta_out = (project_root / delta_out).resolve()

    write_csv(summary_out, summary_rows)

    delta_rows = build_delta_rows(summary_rows)
    write_csv(delta_out, delta_rows)

    # Generate high-level scenario summary
    scenario_summary_out = manifest_path.parent / "scenario_summary.csv"
    scenario_rows = build_scenario_summary(delta_rows)
    write_csv(scenario_summary_out, scenario_rows)

    print(f"Loaded manifest entries: {len(manifest_items)}")
    print(f"Summary rows: {len(summary_rows)}")
    print(f"Delta rows: {len(delta_rows)}")
    print(f"Scenario summary rows: {len(scenario_rows)}")
    print(f"summary.csv -> {summary_out}")
    print(f"summary_deltas.csv -> {delta_out}")
    print(f"scenario_summary.csv -> {scenario_summary_out}")


if __name__ == "__main__":
    main()
