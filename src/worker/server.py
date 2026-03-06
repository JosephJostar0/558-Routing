import asyncio
import time
import random
import logging
import argparse
import grpc
from concurrent import futures

# 导入我们生成的 proto 代码 (注意路径)
from src.utils import llm_service_pb2, llm_service_pb2_grpc
from src.worker.config import WorkerProfile

# 配置日志
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MockLLMWorker(llm_service_pb2_grpc.LLMWorkerServicer):
    def __init__(self, profile: WorkerProfile):
        # 将 profile 字段拆开存为可变实例变量，支持运行时注入
        self._worker_id = profile.worker_id
        self._capability_score = profile.capability_score
        self._base_latency_ms = profile.base_latency_ms
        self._latency_std = profile.latency_std
        # 保护并发修改
        self._lock = asyncio.Lock()
        logger.info(
            f"Worker initialized: {profile.worker_id} "
            f"(Cap: {profile.capability_score}, Latency: {profile.base_latency_ms}ms)"
        )

    # ── 便捷属性，让下面代码读起来和以前一样 ──────────────────────────
    @property
    def worker_id(self) -> str:
        return self._worker_id

    async def _snapshot(self):
        """原子地读取当前参数快照，避免 chaos 注入时数据撕裂。"""
        async with self._lock:
            return (
                self._capability_score,
                self._base_latency_ms,
                self._latency_std,
            )

    # ── Chaos Control Plane ──────────────────────────────────────────
    async def UpdateProfile(self, request, context):
        """
        混沌控制接口：运行时覆写 Worker 模拟参数。
        传入 0.0 表示"不修改该字段"。
        """
        async with self._lock:
            old = (self._capability_score,
                   self._base_latency_ms, self._latency_std)
            if request.capability_score > 0.0:
                self._capability_score = request.capability_score
            if request.base_latency_ms > 0.0:
                self._base_latency_ms = request.base_latency_ms
            if request.latency_std > 0.0:
                self._latency_std = request.latency_std
            new = (self._capability_score,
                   self._base_latency_ms, self._latency_std)

        msg = (
            f"[{self._worker_id}] CHAOS INJECT: "
            f"cap {old[0]:.2f}->{new[0]:.2f} | "
            f"latency {old[1]:.0f}->{new[1]:.0f}ms | "
            f"std {old[2]:.0f}->{new[2]:.0f}ms"
        )
        logger.warning(msg)
        # type: ignore
        return llm_service_pb2.ProfileUpdateResponse(success=True, message=msg)

    # ── Main Predict ─────────────────────────────────────────────────
    async def Predict(self, request, context):
        """
        接收 Router 的请求，模拟推理过程
        """
        request_id = request.request_id
        features = request.features

        # 读取当前参数快照（可能已被 Chaos 修改）
        capability_score, base_latency_ms, latency_std = await self._snapshot()

        # --- 1. 模拟延迟 (Simulate Latency) ---
        complexity = features[0] if features else 0.5

        # 基础延迟 + 复杂度带来的额外计算时间 + 随机波动
        simulated_latency = (
            base_latency_ms
            + (complexity * 100)
            + random.gauss(0, latency_std)
        )
        simulated_latency = max(10.0, simulated_latency)

        await asyncio.sleep(simulated_latency / 1000.0)

        # --- 2. 模拟成功率 (Simulate Success/Quality) ---
        if capability_score >= complexity:
            success_prob = 0.95
        else:
            gap = complexity - capability_score
            success_prob = max(0.1, 0.9 - (gap * 2))

        is_success = random.random() < success_prob

        logger.info(
            f"[{self._worker_id}] Req {request_id[:4]}... | "
            f"Complexity: {complexity:.2f} | Cap: {capability_score:.2f} | "
            f"Latency: {simulated_latency:.1f}ms | Success: {is_success}"
        )

        return llm_service_pb2.PredictResponse(  # type: ignore
            request_id=request_id,
            worker_id=self._worker_id,
            success=is_success,
            latency_ms=simulated_latency,
        )


async def serve(profile: WorkerProfile):
    """启动 gRPC 服务"""
    server = grpc.aio.server(futures.ThreadPoolExecutor(max_workers=10))
    llm_service_pb2_grpc.add_LLMWorkerServicer_to_server(
        MockLLMWorker(profile), server
    )
    listen_addr = f'[::]:{profile.port}'
    server.add_insecure_port(listen_addr)
    logger.info(f"🚀 Starting {profile.worker_id} on {listen_addr}")
    await server.start()
    await server.wait_for_termination()

if __name__ == '__main__':
    from src.worker.config import build_profile

    parser = argparse.ArgumentParser(description="Start mock worker server")
    parser.add_argument(
        "profile",
        nargs="?",
        default="fast",
        choices=["fast", "slow"],
        help="Preset profile type",
    )
    parser.add_argument("--worker-id", default=None, help="Worker ID override")
    parser.add_argument("--port", type=int, default=None, help="Port override")
    parser.add_argument(
        "--capability-score",
        type=float,
        default=None,
        help="Capability score override",
    )
    parser.add_argument(
        "--base-latency-ms",
        type=float,
        default=None,
        help="Base latency override in ms",
    )
    parser.add_argument(
        "--latency-std",
        type=float,
        default=None,
        help="Latency stddev override",
    )
    args = parser.parse_args()

    profile = build_profile(
        args.profile,
        worker_id=args.worker_id,
        port=args.port,
        capability_score=args.capability_score,
        base_latency_ms=args.base_latency_ms,
        latency_std=args.latency_std,
    )
    asyncio.run(serve(profile))
