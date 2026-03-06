import asyncio
import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional

import grpc
import typer
import yaml

from src.client.workload import WorkloadGenerator
from src.utils import llm_service_pb2, llm_service_pb2_grpc

app = typer.Typer(help="Run routing experiments with configurable policies.")

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config" / "default.yaml"
POLICY_ARG_MAP = {
    "round_robin": "rr",
    "random": "random",
    "least_outstanding": "lor",
    "lor": "lor",
    "quality_threshold": "quality_threshold",
    "success_rate_greedy": "success_rate_greedy",
    "bucketed_success_rate_greedy": "bucketed_success_rate_greedy",
    "oracle_capability": "oracle_capability",
    "linucb": "linucb",
}
DEFAULT_COMPARE_POLICIES = ["round_robin",
                            "random", "least_outstanding", "quality_threshold", "success_rate_greedy", "bucketed_success_rate_greedy", "oracle_capability", "linucb"]


def load_config(config_path: Path) -> dict:
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    # Fallback minimal config
    return {
        "routing": {"port": 9000, "policies": ["linucb"]},
        "workers": [
            {"id": "worker-fast", "profile": "fast"},
            {"id": "worker-slow", "profile": "slow"},
        ],
        "client": {"requests": 20, "concurrent_limit": 5},
        "target": "localhost:9000",
    }


def start_workers(workers_cfg: List[dict], stream_logs: bool) -> List[subprocess.Popen]:
    procs: List[subprocess.Popen] = []
    stdout = None if stream_logs else subprocess.DEVNULL
    stderr = None if stream_logs else subprocess.DEVNULL
    for w in workers_cfg:
        profile = w.get("profile", "fast")
        args = [sys.executable, "-m", "src.worker.server"]
        args.append("slow" if profile.lower() == "slow" else "fast")
        if w.get("id"):
            args.extend(["--worker-id", str(w["id"])])
        if w.get("port") is not None:
            args.extend(["--port", str(w["port"])])
        if w.get("capability") is not None:
            args.extend(["--capability-score", str(w["capability"])])
        if w.get("base_latency_ms") is not None:
            args.extend(["--base-latency-ms", str(w["base_latency_ms"])])
        if w.get("latency_std") is not None:
            args.extend(["--latency-std", str(w["latency_std"])])
        proc = subprocess.Popen(args, stdout=stdout, stderr=stderr)
        procs.append(proc)
    return procs


def stop_processes(procs: List[subprocess.Popen]):
    for p in procs:
        p.terminate()
    for p in procs:
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()


def reset_worker_profiles(
    workers_cfg: List[dict],
    worker_addresses: dict,
    log: Callable[[str, bool], None],
) -> None:
    """Reset each worker's runtime profile to configured baseline values."""
    for worker in workers_cfg:
        worker_id = worker.get("id")
        if not worker_id:
            continue
        worker_addr = worker_addresses.get(worker_id)
        if not worker_addr:
            log(
                f"⚠️ Reset skipped: address not found for worker '{worker_id}'", True)
            continue

        capability = float(worker.get("capability", 0.0))
        base_latency_ms = float(worker.get("base_latency_ms", 0.0))
        latency_std = float(worker.get("latency_std", 0.0))

        try:
            with grpc.insecure_channel(worker_addr) as channel:
                stub = llm_service_pb2_grpc.LLMWorkerStub(channel)
                request = llm_service_pb2.ProfileUpdateRequest(  # type: ignore
                    worker_id=worker_id,
                    capability_score=capability,
                    base_latency_ms=base_latency_ms,
                    latency_std=latency_std,
                )
                response = stub.UpdateProfile(request, timeout=5)
                log(f"🔄 Reset worker '{worker_id}' profile: {response.message}", True)
        except Exception as exc:
            log(f"⚠️ Failed to reset worker '{worker_id}': {exc}", True)


async def run_client(
    target: str,
    requests: int,
    concurrent_limit: int,
    quiet: bool,
    simple_ratio: float,
    simple_complexity_range: tuple[float, float],
    complex_complexity_range: tuple[float, float],
    seed: Optional[int],
    retry_initial_prob: float = 0.8,
    retry_decay: float = 0.5,
    retry_max: int = 3,
):
    generator = WorkloadGenerator(
        target,
        verbose=not quiet,
        simple_ratio=simple_ratio,
        simple_complexity_range=simple_complexity_range,
        complex_complexity_range=complex_complexity_range,
        seed=seed,
        retry_initial_prob=retry_initial_prob,
        retry_decay=retry_decay,
        retry_max=retry_max,
    )
    return await generator.send_batch(batch_size=requests, concurrent_limit=concurrent_limit)


async def run_client_sessions(
    target: str,
    num_sessions: int,
    turns_per_session: int,
    concurrent_sessions: int,
    quiet: bool,
    simple_ratio: float,
    simple_complexity_range: tuple[float, float],
    complex_complexity_range: tuple[float, float],
    seed: Optional[int],
    retry_initial_prob: float = 0.8,
    retry_decay: float = 0.5,
    retry_max: int = 3,
):
    """会话化工作负载（Idea 1 / Idea 4）。"""
    generator = WorkloadGenerator(
        target,
        verbose=not quiet,
        simple_ratio=simple_ratio,
        simple_complexity_range=simple_complexity_range,
        complex_complexity_range=complex_complexity_range,
        seed=seed,
        retry_initial_prob=retry_initial_prob,
        retry_decay=retry_decay,
        retry_max=retry_max,
    )
    return await generator.send_sessions(
        num_sessions=num_sessions,
        turns_per_session=turns_per_session,
        concurrent_sessions=concurrent_sessions,
    )


def run_policy_once(
    policy: str,
    target: str,
    requests: int,
    concurrent_limit: int,
    *,
    log: Callable[[str, bool], None],
    quiet_client: bool,
    stream_logs: bool,
    routing_mode: str = "sticky_session",
    linucb_alpha: float,
    linucb_lambda: float,
    linucb_feature_dim: int = 4,
    linucb_forgetting_factor: float = 1.0,
    linucb_congestion_beta: float = 0.0,
    reward_max_latency_ms: float,
    reward_success_weight: float,
    reward_latency_penalty_weight: float,
    reward_failed_response_penalty: float,
    reward_rpc_failure_penalty: float,
    simple_ratio: float,
    simple_complexity_range: tuple[float, float],
    complex_complexity_range: tuple[float, float],
    seed: Optional[int],
    retry_initial_prob: float = 0.8,
    retry_decay: float = 0.5,
    retry_max: int = 3,
    # 会话模式参数（num_sessions=None 时退回 flat batch 模式）
    num_sessions: Optional[int] = None,
    turns_per_session: int = 1,
    concurrent_sessions: int = 10,
    # 混沌注入参数（None 表示不注入）
    chaos_config: Optional[dict] = None,
    router_port: int = 9000,
    worker_addresses: Optional[dict] = None,
    workers_cfg: Optional[List[dict]] = None,
) -> dict:
    """
    启动 Router 子进程，可选地启动混沌线程，然后运行客户端。

    chaos_config 格式：
      {
        "trigger_after_sec": 5,      # 实验开始多少秒后触发
        "target_worker": "worker-fast",
        "capability_score": 0.05,    # 0.0 = 不改
        "base_latency_ms": 400.0,    # 0.0 = 不改
        "latency_std": 60.0          # 0.0 = 不改
      }
    """
    router_arg = POLICY_ARG_MAP.get(policy, policy)
    if workers_cfg and worker_addresses:
        reset_worker_profiles(workers_cfg, worker_addresses, log)

    # LUCB must use dynamic_per_turn to re-route on every turn;
    # override regardless of the global routing_mode config.
    if policy == "linucb":
        routing_mode = "dynamic_per_turn"
    log(f"🚦 Running policy '{policy}' (arg: {router_arg}, mode: {routing_mode})", True)
    stdout = None if stream_logs else subprocess.DEVNULL
    stderr = None if stream_logs else subprocess.DEVNULL
    router_cmd = [
        sys.executable, "-m", "src.router.service",
        router_arg,
        "--port", str(router_port),
        "--routing-mode", routing_mode,
        "--linucb-alpha", str(linucb_alpha),
        "--linucb-lambda", str(linucb_lambda),
        "--linucb-feature-dim", str(linucb_feature_dim),
        "--linucb-forgetting-factor", str(linucb_forgetting_factor),
        "--linucb-congestion-beta", str(linucb_congestion_beta),
        "--reward-max-latency-ms", str(reward_max_latency_ms),
        "--reward-success-weight", str(reward_success_weight),
        "--reward-latency-penalty-weight", str(reward_latency_penalty_weight),
        "--reward-failed-response-penalty", str(
            reward_failed_response_penalty),
        "--reward-rpc-failure-penalty", str(reward_rpc_failure_penalty),
    ]
    if worker_addresses:
        for wid, addr in worker_addresses.items():
            router_cmd.extend(["--worker-addr", f"{wid}={addr}"])

    router_proc = subprocess.Popen(router_cmd, stdout=stdout, stderr=stderr)
    time.sleep(2)  # 等待 Router 启动

    # ── 混沌注入线程 ──────────────────────────────────────────────────
    chaos_thread: Optional[threading.Thread] = None
    chaos_stop = threading.Event()

    if chaos_config and worker_addresses:
        trigger_sec = float(chaos_config.get("trigger_after_sec", 10))
        target_worker = chaos_config.get("target_worker", "")
        worker_addr = worker_addresses.get(target_worker, "")

        def _chaos_fire():
            """独立线程：等待 trigger_sec 秒后向目标 Worker 注入扰动参数。"""
            if chaos_stop.wait(timeout=trigger_sec):
                return  # 实验已结束，取消注入
            if not worker_addr:
                log(f"⚠️ Chaos: worker '{target_worker}' not found in addresses", True)
                return
            try:
                with grpc.insecure_channel(worker_addr) as ch:
                    stub = llm_service_pb2_grpc.LLMWorkerStub(ch)
                    req = llm_service_pb2.ProfileUpdateRequest(  # type: ignore
                        worker_id=target_worker,
                        capability_score=float(
                            chaos_config.get("capability_score", 0.0)),
                        base_latency_ms=float(
                            chaos_config.get("base_latency_ms", 0.0)),
                        latency_std=float(
                            chaos_config.get("latency_std", 0.0)),
                    )
                    resp = stub.UpdateProfile(req, timeout=5)
                    log(f"💥 CHAOS FIRED → {target_worker}: {resp.message}", True)
            except Exception as exc:
                log(f"⚠️ Chaos injection failed: {exc}", True)

        chaos_thread = threading.Thread(target=_chaos_fire, daemon=True)
        chaos_thread.start()
        log(
            f"⏳ Chaos armed: will degrade '{target_worker}' "
            f"after {trigger_sec}s", True
        )

    result = {
        "policy": policy,
        "routing_mode": routing_mode,
        "success": True,
        "metrics": None,
        "router_hyperparams": {
            "linucb_alpha": linucb_alpha,
            "linucb_lambda": linucb_lambda,
            "linucb_feature_dim": linucb_feature_dim,
            "linucb_forgetting_factor": linucb_forgetting_factor,
            "linucb_congestion_beta": linucb_congestion_beta,
            "routing_mode": routing_mode,
        },
        "chaos_config": chaos_config,
    }
    try:
        if num_sessions is not None:
            metrics = asyncio.run(run_client_sessions(
                target,
                num_sessions=num_sessions,
                turns_per_session=turns_per_session,
                concurrent_sessions=concurrent_sessions,
                quiet=quiet_client,
                simple_ratio=simple_ratio,
                simple_complexity_range=simple_complexity_range,
                complex_complexity_range=complex_complexity_range,
                seed=seed,
                retry_initial_prob=retry_initial_prob,
                retry_decay=retry_decay,
                retry_max=retry_max,
            ))
        else:
            metrics = asyncio.run(run_client(
                target,
                requests,
                concurrent_limit,
                quiet=quiet_client,
                simple_ratio=simple_ratio,
                simple_complexity_range=simple_complexity_range,
                complex_complexity_range=complex_complexity_range,
                seed=seed,
                retry_initial_prob=retry_initial_prob,
                retry_decay=retry_decay,
                retry_max=retry_max,
            ))
        result["metrics"] = metrics
        tp = metrics.get("throughput", {})
        latency = metrics.get("round_trip_latency_ms", {})
        success_rate = tp.get("success_rate", 0.0)
        avg_latency = latency.get("mean", 0.0)
        p95_latency = latency.get("p95", 0.0)
        log(
            f"📊 {policy}: success={success_rate:.1f}% | "
            f"avg={avg_latency:.1f}ms | p95={p95_latency:.1f}ms | "
            f"qps={tp.get('qps', 0):.2f}",
            True,
        )
        sess = metrics.get("session_metrics", {})
        if sess:
            log(
                f"   └ session: mean_retries={sess.get('mean_retries_per_session', 0):.2f} | "
                f"p95_retries={sess.get('p95_retries', 0):.1f}",
                True,
            )
    except Exception as exc:  # noqa: BLE001
        result["success"] = False
        result["error"] = str(exc)
        log(f"❌ Client failed: {exc}", True)
    finally:
        # 停止混沌线程
        if chaos_thread is not None:
            chaos_stop.set()
            chaos_thread.join(timeout=2)
        router_proc.terminate()
        try:
            router_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            router_proc.kill()
    return result


def ensure_results_dir(output_dir: Optional[Path] = None) -> Path:
    if output_dir:
        results_dir = Path(output_dir) if isinstance(
            output_dir, (str, Path)) else output_dir
    else:
        results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def save_results(results: List[dict], label: str, output_dir: Optional[Path] = None) -> Path:
    results_dir = ensure_results_dir(output_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = results_dir / f"results_{label}_{ts}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return out_path


@app.command(name="run")
def run(
    config: Path = typer.Option(
        DEFAULT_CONFIG_PATH, "--config", "-c", help="Path to YAML config"
    ),
    policy: Optional[List[str]] = typer.Option(
        None,
        "--policy",
        "-p",
        help="Policy list to run (overrides config). Choices: round_robin, random, least_outstanding, quality_threshold, success_rate_greedy, bucketed_success_rate_greedy, oracle_capability, linucb",
    ),
    requests: Optional[int] = typer.Option(
        None, help="Number of requests to send"),
    concurrent_limit: Optional[int] = typer.Option(
        None, help="Concurrent client limit"
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Output directory for results (default: ./results)",
    ),
    compare: bool = typer.Option(
        False, "--compare", help="Run all built-in policies for comparison"
    ),
    stream_logs: bool = typer.Option(
        False,
        "--stream-logs",
        help="Print experiment logs live to console instead of only writing them to file",
    ),
    show_summary_only: bool = typer.Option(
        True,
        "--show-summary-only/--no-show-summary-only",
        help="Show concise progress and per-policy summaries in console while full logs are still written to file",
    ),
    linucb_alpha: Optional[float] = typer.Option(
        None,
        "--linucb-alpha",
        help="LUCB exploration parameter alpha (default: routing.linucb_alpha or 1.0)",
    ),
    linucb_lambda: Optional[float] = typer.Option(
        None,
        "--linucb-lambda",
        help="LUCB regularization parameter lambda (default: routing.linucb_lambda or 0.1)",
    ),
    linucb_forgetting_factor: Optional[float] = typer.Option(
        None,
        "--linucb-forgetting-factor",
        help="LUCB time-forgetting factor gamma in (0, 1] (default: routing.linucb_forgetting_factor or 1.0)",
    ),
    linucb_congestion_beta: Optional[float] = typer.Option(
        None,
        "--linucb-congestion-beta",
        help="LUCB congestion-aware penalty beta >= 0 (default: routing.linucb_congestion_beta or 0.0)",
    ),
):
    log_messages: List[str] = []

    def emit(message: str, summary: bool = False):
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{timestamp}] {message}"
        log_messages.append(formatted)
        if stream_logs or (show_summary_only and summary):
            typer.echo(formatted)

    cfg = load_config(config)
    target = cfg.get("target", "localhost:9000")
    client_cfg = cfg.get("client", {})
    routing_cfg = cfg.get("routing", {})
    workload_cfg = cfg.get("workload", {})
    session_cfg = cfg.get("session", {})
    chaos_cfg_global = cfg.get("chaos", None)

    requests_val = requests or client_cfg.get("requests", 20)
    concurrent_val = concurrent_limit or client_cfg.get("concurrent_limit", 5)
    linucb_alpha_val = linucb_alpha if linucb_alpha is not None else routing_cfg.get(
        "linucb_alpha", 1.0)
    linucb_lambda_val = linucb_lambda if linucb_lambda is not None else routing_cfg.get(
        "linucb_lambda", 0.1)
    linucb_feature_dim_val = int(routing_cfg.get("linucb_feature_dim", 4))
    linucb_forgetting_factor_val = (
        linucb_forgetting_factor
        if linucb_forgetting_factor is not None
        else float(routing_cfg.get("linucb_forgetting_factor", 1.0))
    )
    linucb_congestion_beta_val = (
        linucb_congestion_beta
        if linucb_congestion_beta is not None
        else float(routing_cfg.get("linucb_congestion_beta", 0.0))
    )
    routing_mode_val = routing_cfg.get("routing_mode", "sticky_session")
    reward_max_latency_ms_val = float(
        routing_cfg.get("reward_max_latency_ms", 1000.0))
    reward_success_weight_val = float(
        routing_cfg.get("reward_success_weight", 0.8))
    reward_latency_penalty_weight_val = float(
        routing_cfg.get("reward_latency_penalty_weight", 0.9))
    reward_failed_response_penalty_val = float(
        routing_cfg.get("reward_failed_response_penalty", -0.6))
    reward_rpc_failure_penalty_val = float(
        routing_cfg.get("reward_rpc_failure_penalty", -1.0))

    simple_ratio_val = float(workload_cfg.get("simple_ratio", 0.8))
    simple_range_val = tuple(workload_cfg.get(
        "simple_complexity_range", [0.1, 0.4]))
    complex_range_val = tuple(workload_cfg.get(
        "complex_complexity_range", [0.7, 1.0]))
    seed_val = workload_cfg.get("seed")

    # 重试衰减参数
    retry_initial_prob_val = float(workload_cfg.get("retry_initial_prob", 0.8))
    retry_decay_val = float(workload_cfg.get("retry_decay", 0.5))
    retry_max_val = int(workload_cfg.get("retry_max", 3))

    # 会话模式参数
    num_sessions_val = session_cfg.get("num_sessions", None)
    turns_per_session_val = int(session_cfg.get("turns_per_session", 1))
    concurrent_sessions_val = int(session_cfg.get("concurrent_sessions", 10))

    if compare:
        policies = DEFAULT_COMPARE_POLICIES
    elif policy:
        policies = policy
    else:
        policies = cfg.get("routing", {}).get("policies") or [
            cfg.get("routing", {}).get("policy", "linucb")]

    workers_cfg = cfg.get("workers") or [
        {"id": "worker-fast", "profile": "fast"},
        {"id": "worker-slow", "profile": "slow"},
    ]

    router_port = int(routing_cfg.get("port", 9000))

    def _default_worker_port(w: dict) -> int:
        if w.get("port") is not None:
            return int(w["port"])
        return 50052 if w.get("profile", "fast").lower() == "slow" else 50051

    worker_addresses = {
        w["id"]: f"localhost:{_default_worker_port(w)}" for w in workers_cfg
    }

    emit(
        f"🎯 Target: {target}, Requests: {requests_val}, Concurrent: {concurrent_val}",
        True,
    )
    emit(f"🧠 Policies: {policies}", True)
    emit(
        "🧪 LUCB params: "
        f"alpha={linucb_alpha_val}, lambda={linucb_lambda_val}, "
        f"forgetting_factor={linucb_forgetting_factor_val}, "
        f"congestion_beta={linucb_congestion_beta_val}",
        True,
    )
    emit(
        "🎛 Reward params: "
        f"max_latency_ms={reward_max_latency_ms_val}, "
        f"success_w={reward_success_weight_val}, "
        f"latency_penalty_w={reward_latency_penalty_weight_val}, "
        f"failed_penalty={reward_failed_response_penalty_val}, "
        f"rpc_penalty={reward_rpc_failure_penalty_val}",
        True,
    )
    emit(
        f"🌐 Workload: simple_ratio={simple_ratio_val}, simple_range={simple_range_val}, complex_range={complex_range_val}",
        True,
    )

    # Start workers once
    worker_procs: List[subprocess.Popen] = []
    results: List[dict] = []
    results_path: Optional[Path] = None
    run_label = "compare" if compare else "run"
    quiet_client = not stream_logs
    try:
        emit("⚙️ Starting worker processes...", True)
        worker_procs = start_workers(workers_cfg, stream_logs=stream_logs)
        emit("✅ Workers ready.", True)
        time.sleep(2)

        for pol in policies:
            res = run_policy_once(
                pol,
                target,
                requests_val,
                concurrent_val,
                log=emit,
                quiet_client=quiet_client,
                stream_logs=stream_logs,
                routing_mode=routing_mode_val,
                linucb_alpha=linucb_alpha_val,
                linucb_lambda=linucb_lambda_val,
                linucb_feature_dim=linucb_feature_dim_val,
                linucb_forgetting_factor=linucb_forgetting_factor_val,
                linucb_congestion_beta=linucb_congestion_beta_val,
                reward_max_latency_ms=reward_max_latency_ms_val,
                reward_success_weight=reward_success_weight_val,
                reward_latency_penalty_weight=reward_latency_penalty_weight_val,
                reward_failed_response_penalty=reward_failed_response_penalty_val,
                reward_rpc_failure_penalty=reward_rpc_failure_penalty_val,
                simple_ratio=simple_ratio_val,
                simple_complexity_range=simple_range_val,
                complex_complexity_range=complex_range_val,
                seed=seed_val,
                retry_initial_prob=retry_initial_prob_val,
                retry_decay=retry_decay_val,
                retry_max=retry_max_val,
                num_sessions=num_sessions_val,
                turns_per_session=turns_per_session_val,
                concurrent_sessions=concurrent_sessions_val,
                chaos_config=chaos_cfg_global,
                router_port=router_port,
                worker_addresses=worker_addresses,
                workers_cfg=workers_cfg,
            )
            res["run_metadata"] = {
                "routing_mode": routing_mode_val,
                "linucb_alpha": linucb_alpha_val,
                "linucb_lambda": linucb_lambda_val,
                "linucb_feature_dim": linucb_feature_dim_val,
                "linucb_forgetting_factor": linucb_forgetting_factor_val,
                "linucb_congestion_beta": linucb_congestion_beta_val,
                "reward_max_latency_ms": reward_max_latency_ms_val,
                "reward_success_weight": reward_success_weight_val,
                "reward_latency_penalty_weight": reward_latency_penalty_weight_val,
                "reward_failed_response_penalty": reward_failed_response_penalty_val,
                "reward_rpc_failure_penalty": reward_rpc_failure_penalty_val,
                "workload": {
                    "simple_ratio": simple_ratio_val,
                    "simple_complexity_range": list(simple_range_val),
                    "complex_complexity_range": list(complex_range_val),
                    "seed": seed_val,
                    "retry_initial_prob": retry_initial_prob_val,
                    "retry_decay": retry_decay_val,
                    "retry_max": retry_max_val,
                },
                "session": {
                    "num_sessions": num_sessions_val,
                    "turns_per_session": turns_per_session_val,
                    "concurrent_sessions": concurrent_sessions_val,
                } if num_sessions_val else None,
                "chaos_config": chaos_cfg_global,
            }
            results.append(res)
            time.sleep(1)

        results_path = save_results(
            results, label=run_label, output_dir=output_dir)
        emit(f"💾 Results persisted for label '{run_label}'.", True)
    finally:
        stop_processes(worker_procs)
        emit("🧹 Cleaned up worker processes.", True)

    if results_path is None:
        results_path = save_results(
            results, label=run_label, output_dir=output_dir)

    log_path = results_path.with_suffix(".txt")
    log_path.write_text("\n".join(log_messages), encoding="utf-8")

    if not stream_logs:
        typer.echo(f"🗒 Detailed log written to {log_path}")
    else:
        typer.echo(f"🗒 Detailed log also saved to {log_path}")
    typer.echo(f"📦 Results saved to {results_path}")


if __name__ == "__main__":
    app()
