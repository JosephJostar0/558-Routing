import asyncio
import grpc
import random
import time
import uuid
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from typing import DefaultDict, Dict, List, Optional, Tuple

# 修正导入路径
from src.utils import llm_service_pb2, llm_service_pb2_grpc


@dataclass
class RequestStats:
    total: int = 0
    success: int = 0
    fail: int = 0
    round_trip_latencies: List[float] = field(default_factory=list)
    worker_latencies: List[float] = field(default_factory=list)
    worker_distribution: DefaultDict[str, int] = field(
        default_factory=lambda: defaultdict(int)
    )
    routing_matrix: DefaultDict[str, int] = field(
        default_factory=lambda: defaultdict(int)
    )
    # ── 会话级统计 ────────────────────────────────────────────────────
    # 每个 session 达成首次成功所需的总轮次数（含重试）
    session_turns_to_success: List[int] = field(default_factory=list)
    # 每个 session 的累计重试次数
    session_total_retries: List[int] = field(default_factory=list)

    SIMPLE_THRESHOLD = 0.5

    def _bucket_key(self, features: List[float], worker_id: str) -> str:
        complexity = features[0] if features else 0.0
        difficulty = "complex" if complexity >= self.SIMPLE_THRESHOLD else "simple"
        return f"{difficulty}->{worker_id}"

    def record(
        self,
        *,
        success: bool,
        worker_id: str,
        round_trip_ms: float,
        worker_latency_ms: float,
        features: List[float],
    ):
        self.total += 1
        if success:
            self.success += 1
        else:
            self.fail += 1

        self.round_trip_latencies.append(round_trip_ms)
        self.worker_latencies.append(worker_latency_ms)

        if worker_id:
            self.worker_distribution[worker_id] += 1
            bucket_key = self._bucket_key(features, worker_id)
            self.routing_matrix[bucket_key] += 1

    def record_failure(self, *, worker_id: str, features: List[float]):
        self.total += 1
        self.fail += 1
        self.worker_distribution[worker_id] += 1
        bucket_key = self._bucket_key(features, worker_id)
        self.routing_matrix[bucket_key] += 1

    def record_session_outcome(self, *, turns: int, retries: int):
        """记录一个会话的完成情况。"""
        self.session_turns_to_success.append(turns)
        self.session_total_retries.append(retries)

    @staticmethod
    def _aggregate_latencies(samples: List[float]) -> Dict[str, float]:
        if not samples:
            return {"mean": 0.0, "median": 0.0, "p95": 0.0, "p99": 0.0, "std": 0.0}
        arr = np.array(samples)
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "std": float(np.std(arr, ddof=0)),
        }

    def summary(self, total_time_sec: float) -> str:
        latency_info = self._aggregate_latencies(self.round_trip_latencies)
        success_rate = (self.success / self.total *
                        100) if self.total > 0 else 0
        qps = (self.total / total_time_sec) if total_time_sec > 0 else 0
        return (
            f"Total: {self.total} | Success: {success_rate:.1f}% | "
            f"Avg Latency: {latency_info['mean']:.1f}ms | "
            f"P95: {latency_info['p95']:.1f}ms | QPS: {qps:.2f}"
        )

    def as_metrics(self, total_time_sec: float) -> Dict:
        success_rate = (self.success / self.total *
                        100) if self.total > 0 else 0
        qps = (self.total / total_time_sec) if total_time_sec > 0 else 0

        # 会话级均值（仅在 send_sessions 模式下有数据）
        session_metrics: Dict = {}
        if self.session_turns_to_success:
            arr_t = np.array(self.session_turns_to_success)
            arr_r = np.array(self.session_total_retries)
            session_metrics = {
                "num_sessions": len(arr_t),
                "mean_turns_to_success": float(np.mean(arr_t)),
                "mean_retries_per_session": float(np.mean(arr_r)),
                "p95_retries": float(np.percentile(arr_r, 95)),
            }

        return {
            "round_trip_latency_ms": self._aggregate_latencies(self.round_trip_latencies),
            "worker_latency_ms": self._aggregate_latencies(self.worker_latencies),
            "throughput": {
                "total_requests": self.total,
                "success_count": self.success,
                "fail_count": self.fail,
                "success_rate": success_rate,
                "total_time_sec": total_time_sec,
                "qps": qps,
            },
            "worker_distribution": dict(self.worker_distribution),
            "routing_matrix": dict(self.routing_matrix),
            "session_metrics": session_metrics,
        }


class WorkloadGenerator:
    """
    工作负载生成器，支持两种模式：

    1. send_batch() —— 原有的无状态平铺并发模式，用于基础对比实验。
    2. send_sessions() —— 会话化模式，每个 session 内部按顺序发送多轮请求，
       引入"动态耐心衰减"重试机制模拟真实用户行为。多个 session 之间并发。
    """

    def __init__(
        self,
        target_addr: str,
        verbose: bool = True,
        simple_ratio: float = 0.8,
        simple_complexity_range: Tuple[float, float] = (0.1, 0.4),
        complex_complexity_range: Tuple[float, float] = (0.7, 1.0),
        seed: Optional[int] = None,
        # ── 动态耐心衰减参数 ──────────────────────────────────────────
        retry_initial_prob: float = 0.8,   # 首次重试触发概率
        retry_decay: float = 0.5,          # 每次失败后耐心衰减系数（乘法）
        retry_max: int = 3,                # 系统硬上限（熔断器）
        # ── 会话复杂度渐进参数 ────────────────────────────────────────
        complexity_escalation: bool = True,  # 是否随轮次升高复杂度
    ):
        self.target_addr = target_addr
        self.verbose = verbose
        self.simple_ratio = simple_ratio
        self.simple_complexity_range = simple_complexity_range
        self.complex_complexity_range = complex_complexity_range
        self.random_gen = random.Random(seed)
        self.stats = RequestStats()

        # 重试衰减参数
        self.retry_initial_prob = retry_initial_prob
        self.retry_decay = retry_decay
        self.retry_max = retry_max
        self.complexity_escalation = complexity_escalation

    # ── 特征生成 ──────────────────────────────────────────────────────

    def generate_context(self, turn_index: int = 0, max_turns: int = 1) -> List[float]:
        """
        生成合成特征向量。
        当 complexity_escalation=True 时，随着 turn_index 增大，
        complex 请求的概率线性攀升（模拟深度对话复杂度渐增）。
        """
        if self.complexity_escalation and max_turns > 1:
            # turn 0 用原始 simple_ratio；最后一轮 simple_ratio 降至 0.2
            escalation_factor = turn_index / max(max_turns - 1, 1)
            effective_simple_ratio = self.simple_ratio * \
                (1 - 0.6 * escalation_factor)
        else:
            effective_simple_ratio = self.simple_ratio

        if self.random_gen.random() < effective_simple_ratio:
            complexity = self.random_gen.uniform(*self.simple_complexity_range)
            length = self.random_gen.uniform(0.1, 0.3)
        else:
            complexity = self.random_gen.uniform(
                *self.complex_complexity_range)
            length = self.random_gen.uniform(0.5, 1.0)

        # Feature 2: domain_id（当前固定为 0）
        # Feature 3: retry_count_normalized（由客户端在发送时填入）
        return [complexity, length, 0.0, 0.0]

    # ── 重试概率计算 ──────────────────────────────────────────────────

    def _should_retry(self, retry_count: int) -> bool:
        """
        动态耐心衰减模型：
          P(retry | n次失败) = initial_prob * decay^n
        并受 retry_max 硬上限约束。
        """
        if retry_count >= self.retry_max:
            return False
        prob = self.retry_initial_prob * (self.retry_decay ** retry_count)
        return self.random_gen.random() < prob

    # ── 核心发送方法 ──────────────────────────────────────────────────

    async def send_batch(self, batch_size: int, concurrent_limit: int = 10):
        """
        无状态平铺并发模式（兼容旧接口）。
        所有请求无 session_id / turn_index，模拟独立单轮查询。
        """
        if self.verbose:
            print(
                f"🌊 Starting flat workload: {batch_size} requests to {self.target_addr}...")

        start_batch = time.perf_counter()

        async with grpc.aio.insecure_channel(self.target_addr) as channel:
            stub = llm_service_pb2_grpc.LLMWorkerStub(channel)
            sem = asyncio.Semaphore(concurrent_limit)

            async def send_single(req_id):
                async with sem:
                    features = self.generate_context()
                    try:
                        request = llm_service_pb2.PredictRequest(  # type: ignore
                            request_id=f"req-{req_id}",
                            features=features,
                            session_id=f"flat-{req_id}",
                            turn_index=0,
                            retry_count=0,
                        )
                        start_time = time.perf_counter()
                        response = await stub.Predict(request)
                        end_time = time.perf_counter()

                        self.stats.record(
                            success=bool(response.success),
                            worker_id=response.worker_id or "unknown",
                            round_trip_ms=(end_time - start_time) * 1000.0,
                            worker_latency_ms=float(
                                getattr(response, "latency_ms", 0.0)),
                            features=features,
                        )
                        if self.verbose and req_id % 10 == 0:
                            print(".", end="", flush=True)

                    except grpc.RpcError as e:
                        if self.verbose:
                            print(f"RPC Failed: {e.code()}")
                        self.stats.record_failure(
                            worker_id="unknown", features=features)

            await asyncio.gather(*[send_single(i) for i in range(batch_size)])

        total_time_sec = time.perf_counter() - start_batch
        if self.verbose:
            print("\n✅ Workload Finished!")
            print(self.stats.summary(total_time_sec))

        return self.stats.as_metrics(total_time_sec)

    async def send_sessions(
        self,
        num_sessions: int,
        turns_per_session: int,
        concurrent_sessions: int = 10,
    ):
        """
        会话化模式。

        每个 session 内部：
          - 顺序发送 turns_per_session 轮请求，session_id 和 turn_index 一同传给 Router。
          - 每轮若失败，根据"动态耐心衰减"模型决定是否立即重试。
            重试时 retry_count +1 并注入到特征，供 LUCB 感知。
          - 超过 retry_max 或耐心耗尽，该轮视为放弃，继续下一轮。
        多个 session 之间在 concurrent_sessions 并发度限制下同时运行。

        Args:
            num_sessions:       要模拟的会话数量
            turns_per_session:  每个会话的对话轮次
            concurrent_sessions: 并发会话上限
        """
        if self.verbose:
            print(
                f"🌊 Starting session workload: {num_sessions} sessions × "
                f"{turns_per_session} turns → {self.target_addr}"
            )

        start_batch = time.perf_counter()

        async with grpc.aio.insecure_channel(self.target_addr) as channel:
            stub = llm_service_pb2_grpc.LLMWorkerStub(channel)
            sem = asyncio.Semaphore(concurrent_sessions)

            async def run_session(sess_idx: int):
                async with sem:
                    session_id = f"sess-{sess_idx}-{uuid.uuid4().hex[:6]}"
                    total_attempts = 0    # 本 session 的总请求数（含重试）
                    total_retries = 0     # 本 session 的总重试次数
                    turn_index = 0        # 逻辑轮次（不含重试）

                    while turn_index < turns_per_session:
                        retry_count = 0
                        turn_success = False

                        while True:
                            features = self.generate_context(
                                turn_index=turn_index,
                                max_turns=turns_per_session,
                            )
                            # 将当前 retry_count 写入特征第 4 维
                            features[3] = min(
                                retry_count / max(self.retry_max, 1), 1.0)

                            req_id = f"{session_id}-t{turn_index}-r{retry_count}"
                            try:
                                request = llm_service_pb2.PredictRequest(  # type: ignore
                                    request_id=req_id,
                                    features=features,
                                    session_id=session_id,
                                    turn_index=turn_index,
                                    retry_count=retry_count,
                                )
                                start_t = time.perf_counter()
                                response = await stub.Predict(request)
                                elapsed_ms = (
                                    time.perf_counter() - start_t) * 1000.0

                                total_attempts += 1
                                self.stats.record(
                                    success=bool(response.success),
                                    worker_id=response.worker_id or "unknown",
                                    round_trip_ms=elapsed_ms,
                                    worker_latency_ms=float(
                                        getattr(response, "latency_ms", 0.0)
                                    ),
                                    features=features,
                                )

                                if response.success:
                                    turn_success = True
                                    break  # 本轮成功，无需重试

                                # ── 动态耐心衰减决策 ──────────────────
                                # 先用当前 retry_count（仍为失败次数）判断是否继续，
                                # 再递增，保证首次重试概率等于 retry_initial_prob。
                                if not self._should_retry(retry_count):
                                    break  # 耐心耗尽，放弃本轮
                                retry_count += 1
                                total_retries += 1

                            except grpc.RpcError as e:
                                if self.verbose:
                                    print(
                                        f"[{session_id}] RPC Err t={turn_index}: {e.code()}")
                                total_attempts += 1
                                self.stats.record_failure(
                                    worker_id="unknown", features=features
                                )
                                if not self._should_retry(retry_count):
                                    break
                                retry_count += 1
                                total_retries += 1

                        if turn_success:
                            # 记录：达到首次 success 共用了多少次尝试
                            self.stats.record_session_outcome(
                                turns=total_attempts, retries=total_retries
                            )
                        turn_index += 1

                    if self.verbose and sess_idx % 20 == 0:
                        print(f".", end="", flush=True)

            await asyncio.gather(*[run_session(i) for i in range(num_sessions)])

        total_time_sec = time.perf_counter() - start_batch
        if self.verbose:
            print("\n✅ Session Workload Finished!")
            print(self.stats.summary(total_time_sec))

        return self.stats.as_metrics(total_time_sec)


if __name__ == "__main__":
    generator = WorkloadGenerator("localhost:9000")
    asyncio.run(generator.send_batch(batch_size=200))
