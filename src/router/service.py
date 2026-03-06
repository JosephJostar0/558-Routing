import argparse
import asyncio
import grpc
import logging
import time
from concurrent import futures
from collections import defaultdict
from typing import Dict, Optional

from src.utils import llm_service_pb2, llm_service_pb2_grpc
from src.router.policy import (
    RoundRobinPolicy,
    RoutingPolicy,
    RandomPolicy,
    LeastOutstandingRequestsPolicy,
    LUCBPolicy,
    ComplexityThresholdPolicy,
    SuccessRateGreedyPolicy,
    BucketedSuccessRateGreedyPolicy,
    OracleCapabilityPolicy,
)

# 配置日志
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - [Router] - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MAX_LATENCY_MS = 1000.0
SUCCESS_REWARD_WEIGHT = 0.8
LATENCY_PENALTY_WEIGHT = 0.9
FAILED_RESPONSE_PENALTY = -0.6
RPC_FAILURE_PENALTY = -1.0
LINUCB_CONGESTION_BETA = 0.0

# 路由模式
ROUTING_MODE_STICKY = "sticky_session"    # 仅首轮决策，粘滞于同一 Worker
ROUTING_MODE_DYNAMIC = "dynamic_per_turn"  # 每轮重新决策（LUCB 专用）


class LLMRouter(llm_service_pb2_grpc.LLMWorkerServicer):
    def __init__(
        self,
        policy: RoutingPolicy,
        worker_addresses: Dict[str, str],
        routing_mode: str = ROUTING_MODE_DYNAMIC,
        reward_max_latency_ms: float = MAX_LATENCY_MS,
        reward_success_weight: float = SUCCESS_REWARD_WEIGHT,
        reward_latency_penalty_weight: float = LATENCY_PENALTY_WEIGHT,
        reward_failed_response_penalty: float = FAILED_RESPONSE_PENALTY,
        reward_rpc_failure_penalty: float = RPC_FAILURE_PENALTY,
    ):
        """
        Args:
            policy:       路由策略实例
            worker_addresses: 字典 {worker_id: ip_address}
            routing_mode: ROUTING_MODE_STICKY 或 ROUTING_MODE_DYNAMIC
        """
        self.policy = policy
        self.worker_addresses = worker_addresses
        self.routing_mode = routing_mode
        self.reward_max_latency_ms = reward_max_latency_ms
        self.reward_success_weight = reward_success_weight
        self.reward_latency_penalty_weight = reward_latency_penalty_weight
        self.reward_failed_response_penalty = reward_failed_response_penalty
        self.reward_rpc_failure_penalty = reward_rpc_failure_penalty
        self.worker_stubs = {}
        self.worker_channels = {}

        # ── 会话状态 ──────────────────────────────────────────────────
        # session_id → 绑定的 worker_id（sticky 模式使用）
        self._session_map: Dict[str, str] = {}
        # session_id → 当前累计重试次数（注入特征用）
        self._session_retry: Dict[str, int] = {}
        # worker_id -> 当前 in-flight 请求数（用于拥塞感知）
        self._outstanding_counts = defaultdict(int)
        # 并发保护（asyncio 单线程内其实是安全的，但显式加锁增强可读性）
        self._state_lock = asyncio.Lock()

        self._init_connections()

    def _init_connections(self):
        """建立到所有 Worker 的 gRPC 连接"""
        for w_id, addr in self.worker_addresses.items():
            logger.info(f"Connecting to worker {w_id} at {addr}...")
            channel = grpc.aio.insecure_channel(addr)
            stub = llm_service_pb2_grpc.LLMWorkerStub(channel)
            self.worker_channels[w_id] = channel
            self.worker_stubs[w_id] = stub

    # ── 特征注入辅助 ──────────────────────────────────────────────────
    @staticmethod
    def _inject_retry(features: list, retry_count: int) -> list:
        """
        将重试次数归一化后注入特征向量第 4 维（index 3）。
        归一化为 retry / max_retries_cap，上限 1.0，不改变前 3 维语义。
        """
        MAX_RETRIES_CAP = 3.0
        normalized = min(retry_count / MAX_RETRIES_CAP, 1.0)
        enriched = list(features)
        if len(enriched) >= 4:
            enriched[3] = normalized
        else:
            # 补齐到 4 维
            while len(enriched) < 3:
                enriched.append(0.0)
            enriched.append(normalized)
        return enriched

    async def Predict(self, request, context):
        """
        核心路由逻辑（支持 sticky / dynamic 两种模式）：
        1. 解析 session_id / turn_index / retry_count
        2. 根据路由模式决定是查表还是调用 Policy
        3. 注入重试特征，转发请求
        4. 根据结果更新 Policy 和会话状态
        """
        request_id = request.request_id
        raw_features = list(request.features)
        session_id = request.session_id or request_id   # 无 session 时降级为请求级
        turn_index = request.turn_index
        client_retry_count = request.retry_count

        # ── 读取并更新会话重试状态 ──────────────────────────────────────
        async with self._state_lock:
            # 客户端传来的 retry_count 优先；若为 0 则沿用 Router 侧累计值
            current_retry = client_retry_count if client_retry_count > 0 \
                else self._session_retry.get(session_id, 0)
            # 注入特征
            features = self._inject_retry(raw_features, current_retry)

        available_ids = list(self.worker_stubs.keys())

        # ── 路由决策 ──────────────────────────────────────────────────
        async with self._state_lock:
            if (
                self.routing_mode == ROUTING_MODE_STICKY
                and turn_index > 0
                and session_id in self._session_map
            ):
                # 粘滞模式：非首轮直接查表，不走 Policy
                selected_worker_id = self._session_map[session_id]
                logger.debug(
                    f"[Sticky] Session {session_id[:8]} turn={turn_index} "
                    f"→ pinned to {selected_worker_id}"
                )
            else:
                # 动态模式 or 首轮决策：调用 Policy
                worker_loads = {
                    w_id: self._outstanding_counts.get(w_id, 0)
                    for w_id in available_ids
                }
                selected_worker_id = self.policy.select_worker(
                    features, available_ids, worker_loads=worker_loads)
                if self.routing_mode == ROUTING_MODE_STICKY:
                    # 首轮绑定
                    self._session_map[session_id] = selected_worker_id

            # 计入 in-flight，反映实时拥塞状态
            self._outstanding_counts[selected_worker_id] += 1

        logger.info(
            f"Routing Req {request_id} [session={session_id[:8]}, "
            f"turn={turn_index}, retry={current_retry}] → {selected_worker_id}"
        )

        stub = self.worker_stubs[selected_worker_id]
        start_time = time.perf_counter()

        try:
            worker_response = await stub.Predict(request)

            end_time = time.perf_counter()
            latency_ms = (end_time - start_time) * 1000.0

            normalized_latency = min(
                latency_ms, self.reward_max_latency_ms) / self.reward_max_latency_ms
            success = bool(worker_response.success)
            if success:
                success_term = self.reward_success_weight
            elif current_retry == 0:
                # First failure: mild penalty, let LUCB keep exploring
                success_term = self.reward_failed_response_penalty
            else:
                # Repeated failure on retry: severe penalty, push LUCB away from this worker
                success_term = self.reward_rpc_failure_penalty
            reward = success_term - \
                (self.reward_latency_penalty_weight * normalized_latency)

            logger.info(
                f"Req {request_id} finished in {latency_ms:.2f}ms "
                f"(success={success}). Reward: {reward:.4f}"
            )

            self.policy.update(features, selected_worker_id, reward=reward)

            # ── 失败时在 Router 侧累加重试计数 ────────────────────────
            if not success:
                async with self._state_lock:
                    self._session_retry[session_id] = \
                        self._session_retry.get(session_id, 0) + 1
            else:
                # 成功后归零
                async with self._state_lock:
                    self._session_retry.pop(session_id, None)

            return worker_response

        except grpc.RpcError as e:
            logger.error(f"Worker {selected_worker_id} failed: {e}")

            self.policy.update(features, selected_worker_id,
                               reward=self.reward_rpc_failure_penalty)

            # RPC 失败也算一次重试
            async with self._state_lock:
                self._session_retry[session_id] = \
                    self._session_retry.get(session_id, 0) + 1

            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"Worker failure: {e}")
            return llm_service_pb2.PredictResponse()  # type: ignore
        finally:
            async with self._state_lock:
                if self._outstanding_counts[selected_worker_id] > 0:
                    self._outstanding_counts[selected_worker_id] -= 1


async def serve(
    port: int,
    worker_map: Dict[str, str],
    policy_name: str = "random",
    routing_mode: str = ROUTING_MODE_STICKY,
    linucb_alpha: float = 1.0,
    linucb_lmbda: float = 0.1,
    linucb_feature_dim: int = 4,
    linucb_forgetting_factor: float = 1.0,
    linucb_congestion_beta: float = LINUCB_CONGESTION_BETA,
    reward_max_latency_ms: float = MAX_LATENCY_MS,
    reward_success_weight: float = SUCCESS_REWARD_WEIGHT,
    reward_latency_penalty_weight: float = LATENCY_PENALTY_WEIGHT,
    reward_failed_response_penalty: float = FAILED_RESPONSE_PENALTY,
    reward_rpc_failure_penalty: float = RPC_FAILURE_PENALTY,
):
    server = grpc.aio.server(futures.ThreadPoolExecutor(max_workers=10))

    # 工厂模式
    if policy_name == "rr":
        policy = RoundRobinPolicy()
        mode = routing_mode
        logger.info(f"🧠 Policy: Round Robin | mode={mode}")
    elif policy_name == "lor":
        policy = LeastOutstandingRequestsPolicy()
        mode = routing_mode
        logger.info(
            f"🧠 Policy: Least Outstanding Requests (LOR) | mode={mode}")
    elif policy_name == "quality_threshold":
        policy = ComplexityThresholdPolicy(complexity_threshold=0.5)
        mode = routing_mode
        logger.info(
            f"🧠 Policy: Quality Heuristic (Complexity Threshold) | mode={mode}")
    elif policy_name == "success_rate_greedy":
        policy = SuccessRateGreedyPolicy()
        mode = routing_mode
        logger.info(f"🧠 Policy: Success Rate Greedy (Global) | mode={mode}")
    elif policy_name == "bucketed_success_rate_greedy":
        policy = BucketedSuccessRateGreedyPolicy(complexity_threshold=0.5)
        mode = routing_mode
        logger.info(f"🧠 Policy: Success Rate Greedy (Bucketed) | mode={mode}")
    elif policy_name == "oracle_capability":
        policy = OracleCapabilityPolicy()
        mode = routing_mode
        logger.info(
            f"🧠 Policy: Oracle Capability (Upper Bound Reference) | mode={mode}")
    elif policy_name == "linucb":
        # 特征维度 4: [complexity, length, domain_id, retry_count_normalized]
        policy = LUCBPolicy(
            feature_dim=linucb_feature_dim,
            alpha=linucb_alpha,
            lmbda=linucb_lmbda,
            forgetting_factor=linucb_forgetting_factor,
            congestion_penalty_beta=linucb_congestion_beta,
        )
        # LUCB 强制使用动态模式以充分利用上下文感知能力
        mode = ROUTING_MODE_DYNAMIC
        logger.info(
            f"🧠 Policy: Contextual Bandit (LUCB) | mode={mode} "
            f"(alpha={linucb_alpha}, lambda={linucb_lmbda}, feature_dim={linucb_feature_dim}, "
            f"forgetting_factor={linucb_forgetting_factor}, congestion_beta={linucb_congestion_beta})"
        )
    else:
        policy = RandomPolicy()
        mode = routing_mode
        logger.info(f"🧠 Policy: Random | mode={mode}")

    router = LLMRouter(
        policy,
        worker_map,
        routing_mode=mode,
        reward_max_latency_ms=reward_max_latency_ms,
        reward_success_weight=reward_success_weight,
        reward_latency_penalty_weight=reward_latency_penalty_weight,
        reward_failed_response_penalty=reward_failed_response_penalty,
        reward_rpc_failure_penalty=reward_rpc_failure_penalty,
    )
    llm_service_pb2_grpc.add_LLMWorkerServicer_to_server(router, server)

    listen_addr = f'[::]:{port}'
    server.add_insecure_port(listen_addr)
    logger.info(f"🚀 Router started on {listen_addr}")

    await server.start()
    await server.wait_for_termination()

if __name__ == '__main__':
    TEST_WORKERS = {
        "worker-fast": "localhost:50051",
        "worker-slow": "localhost:50052"
    }

    parser = argparse.ArgumentParser(description="Start router service")
    parser.add_argument(
        "policy",
        nargs="?",
        default="random",
        help="Routing policy: random | rr | lor | quality_threshold | success_rate_greedy | bucketed_success_rate_greedy | oracle_capability | linucb",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9000,
        help="Port for the router to listen on (default: 9000)",
    )
    parser.add_argument(
        "--routing-mode",
        dest="routing_mode",
        default=ROUTING_MODE_STICKY,
        choices=[ROUTING_MODE_STICKY, ROUTING_MODE_DYNAMIC],
        help=(
            f"Session routing mode: '{ROUTING_MODE_STICKY}' pins a session to its "
            f"first-turn worker; '{ROUTING_MODE_DYNAMIC}' re-routes every turn. "
            f"LUCB always uses '{ROUTING_MODE_DYNAMIC}' regardless of this flag."
        ),
    )
    parser.add_argument(
        "--worker-addr",
        action="append",
        metavar="ID=HOST:PORT",
        dest="worker_addrs",
        help="Worker address in format worker_id=host:port (repeatable; default: TEST_WORKERS)",
    )
    parser.add_argument(
        "--linucb-alpha",
        type=float,
        default=1.0,
        help="LUCB exploration parameter alpha",
    )
    parser.add_argument(
        "--linucb-lambda",
        dest="linucb_lmbda",
        type=float,
        default=0.1,
        help="LUCB ridge regularization parameter lambda",
    )
    parser.add_argument(
        "--linucb-feature-dim",
        dest="linucb_feature_dim",
        type=int,
        default=4,
        help="Feature dimension for LUCB (default: 4 = complexity, length, domain_id, retry_normalized)",
    )
    parser.add_argument(
        "--linucb-forgetting-factor",
        dest="linucb_forgetting_factor",
        type=float,
        default=1.0,
        help="LUCB time-forgetting factor gamma in (0, 1]; 1.0 means no forgetting",
    )
    parser.add_argument(
        "--linucb-congestion-beta",
        dest="linucb_congestion_beta",
        type=float,
        default=LINUCB_CONGESTION_BETA,
        help="LUCB congestion-aware penalty coefficient beta (>=0)",
    )
    parser.add_argument(
        "--reward-max-latency-ms",
        type=float,
        default=MAX_LATENCY_MS,
        help="Latency normalization cap for reward shaping",
    )
    parser.add_argument(
        "--reward-success-weight",
        type=float,
        default=SUCCESS_REWARD_WEIGHT,
        help="Positive reward weight when worker returns success=true",
    )
    parser.add_argument(
        "--reward-latency-penalty-weight",
        type=float,
        default=LATENCY_PENALTY_WEIGHT,
        help="Latency penalty coefficient in reward function",
    )
    parser.add_argument(
        "--reward-failed-response-penalty",
        type=float,
        default=FAILED_RESPONSE_PENALTY,
        help="Reward term when worker returns success=false",
    )
    parser.add_argument(
        "--reward-rpc-failure-penalty",
        type=float,
        default=RPC_FAILURE_PENALTY,
        help="Reward applied when RPC fails",
    )
    args = parser.parse_args()

    if args.worker_addrs:
        worker_map = {}
        for entry in args.worker_addrs:
            wid, addr = entry.split("=", 1)
            worker_map[wid.strip()] = addr.strip()
    else:
        worker_map = TEST_WORKERS

    try:
        asyncio.run(
            serve(
                args.port,
                worker_map,
                args.policy,
                routing_mode=args.routing_mode,
                linucb_alpha=args.linucb_alpha,
                linucb_lmbda=args.linucb_lmbda,
                linucb_feature_dim=args.linucb_feature_dim,
                linucb_forgetting_factor=args.linucb_forgetting_factor,
                linucb_congestion_beta=args.linucb_congestion_beta,
                reward_max_latency_ms=args.reward_max_latency_ms,
                reward_success_weight=args.reward_success_weight,
                reward_latency_penalty_weight=args.reward_latency_penalty_weight,
                reward_failed_response_penalty=args.reward_failed_response_penalty,
                reward_rpc_failure_penalty=args.reward_rpc_failure_penalty,
            )
        )
    except KeyboardInterrupt:
        pass
