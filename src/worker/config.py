from dataclasses import dataclass
from typing import Optional


@dataclass
class WorkerProfile:
    worker_id: str
    port: int
    # 模拟能力值 (0.0 - 1.0): 值越高，能处理的问题越复杂
    capability_score: float
    # 模拟基础延迟 (ms)
    base_latency_ms: float
    # 延迟波动 (标准差)
    latency_std: float


# 预定义的两种 Worker 类型
# 类型 A: "快但弱" (类比 Mistral-Small / Llama-Nano)
PROFILE_FAST_WEAK = WorkerProfile(
    worker_id="worker-fast",
    port=50051,
    capability_score=0.3,  # 只能处理简单问题
    base_latency_ms=50.0,  # 很快，50ms
    latency_std=10.0
)

# 类型 B: "慢但强" (类比 GPT-4 / DeepSeek-V3)
PROFILE_SLOW_STRONG = WorkerProfile(
    worker_id="worker-slow",
    port=50052,
    capability_score=0.9,  # 能处理复杂问题
    base_latency_ms=500.0,  # 很慢，500ms
    latency_std=100.0
)


def build_profile(
    preset: str = "fast",
    *,
    worker_id: Optional[str] = None,
    port: Optional[int] = None,
    capability_score: Optional[float] = None,
    base_latency_ms: Optional[float] = None,
    latency_std: Optional[float] = None,
) -> WorkerProfile:
    base = PROFILE_SLOW_STRONG if preset.lower() == "slow" else PROFILE_FAST_WEAK
    return WorkerProfile(
        worker_id=worker_id or base.worker_id,
        port=port if port is not None else base.port,
        capability_score=capability_score if capability_score is not None else base.capability_score,
        base_latency_ms=base_latency_ms if base_latency_ms is not None else base.base_latency_ms,
        latency_std=latency_std if latency_std is not None else base.latency_std,
    )
