import numpy as np
from abc import ABC, abstractmethod
import random
from typing import List, Dict, Any
from collections import defaultdict


class RoutingPolicy(ABC):
    """
    路由策略的基类 (Interface)。
    所有的策略 (Random, RoundRobin, LUCB) 都必须遵守这个标准。
    """

    @abstractmethod
    def select_worker(
        self,
        context_features: List,
        available_workers: List[str],
        worker_loads: Dict[str, int] | None = None,
    ) -> str:
        """
        输入:
            context_features: 请求的特征向量 (e.g., [complexity, length])
            available_workers: 当前可用的 Worker ID 列表
            worker_loads: 每个 Worker 当前 in-flight 请求数（可选）
        输出:
            选中的 Worker ID
        """
        pass

    @abstractmethod
    def update(self, context_features: List, worker_id: str, reward: float):
        """
        根据执行结果更新模型 (Feedback Loop)。
        """
        pass


class RandomPolicy(RoutingPolicy):
    """
    最简单的策略：瞎选。
    用于测试系统连通性。
    """

    def select_worker(
        self,
        context_features: List,
        available_workers: List[str],
        worker_loads: Dict[str, int] | None = None,
    ) -> str:
        if not available_workers:
            raise ValueError("No workers available!")
        # 纯随机选择
        return random.choice(available_workers)

    def update(self, context_features: List, worker_id: str, reward: float):
        # 随机策略不需要学习，所以这里什么都不做
        pass


class RoundRobinPolicy(RoutingPolicy):
    """
    轮询策略：1 -> 2 -> 3 -> 1 -> ...
    公平分配，但不考虑 Worker 的快慢。
    """

    def __init__(self):
        self.counter = 0

    def select_worker(
        self,
        context_features: List,
        available_workers: List[str],
        worker_loads: Dict[str, int] | None = None,
    ) -> str:
        if not available_workers:
            raise ValueError("No workers available!")

        # 简单的取模运算
        idx = self.counter % len(available_workers)
        selected = available_workers[idx]

        self.counter += 1
        return selected

    def update(self, context_features: List, worker_id: str, reward: float):
        # RR 是无状态的 (Stateless wrt feedback)，不需要更新
        pass


class LeastOutstandingRequestsPolicy(RoutingPolicy):
    """
    最小未完成请求数策略 (LOR)。
    核心思想：谁手里活儿最少，就给谁。
    这是一种动态负载均衡，天然倾向于快节点（因为快节点清空任务快）。
    """

    def __init__(self):
        # 记录每个 Worker 当前正在处理多少个请求
        # Key: worker_id, Value: count
        self.outstanding_counts = defaultdict(int)

    def select_worker(
        self,
        context_features: List,
        available_workers: List[str],
        worker_loads: Dict[str, int] | None = None,
    ) -> str:
        if not available_workers:
            raise ValueError("No workers available!")

        # 找出 outstanding_counts 最小的那个 worker
        # 如果有多个最小值，random.choice 打散，避免羊群效应
        min_count = float('inf')
        candidates = []

        for w_id in available_workers:
            count = self.outstanding_counts[w_id]
            if count < min_count:
                min_count = count
                candidates = [w_id]
            elif count == min_count:
                candidates.append(w_id)

        selected = random.choice(candidates)

        # 关键点：选中后，计数器 +1
        self.outstanding_counts[selected] += 1
        return selected

    def update(self, context_features: List, worker_id: str, reward: float):
        # 关键点：请求结束（无论成功失败），计数器 -1
        if self.outstanding_counts[worker_id] > 0:
            self.outstanding_counts[worker_id] -= 1


class LUCBPolicy(RoutingPolicy):
    """
    LUCB 路由策略。
    基于上下文老虎机 (Contextual Bandit) 算法，通过学习请求特征与奖励之间的线性映射，
    在探索 (Exploration) 与利用 (Exploitation) 之间取得平衡。
    """

    def __init__(
        self,
        feature_dim: int,
        alpha: float = 1.0,
        lmbda: float = 0.1,
        forgetting_factor: float = 1.0,
        congestion_penalty_beta: float = 0.0,
    ):
        """
        参数:
            feature_dim: 特征向量的维度 (d)。
            alpha: 探索参数，控制置信区间的宽度。
            lmbda: 岭回归正则化参数，用于初始化 A 矩阵。
            forgetting_factor: 时间遗忘因子 γ，范围 (0, 1]。
                              γ=1.0 表示不遗忘；越小越偏向近期样本。
            congestion_penalty_beta: 拥塞惩罚系数 β（>=0）。
                                     选择时会减去 β*log(1+load)。
        """
        self.d = feature_dim
        self.alpha = alpha
        self.lmbda = lmbda
        if not (0.0 < forgetting_factor <= 1.0):
            raise ValueError("forgetting_factor must be in (0, 1]")
        self.forgetting_factor = forgetting_factor
        if congestion_penalty_beta < 0.0:
            raise ValueError("congestion_penalty_beta must be >= 0")
        self.congestion_penalty_beta = congestion_penalty_beta

        # 为每个可能的 Worker 维护 A 和 b
        # A_k: (d x d) 协方差矩阵
        # b_k: (d x 1) 响应向量
        self.A = {}
        self.b = {}

    def _init_worker_if_new(self, worker_id: str):
        """如果该 Worker 是第一次出现，初始化其模型参数。"""
        if worker_id not in self.A:
            self.A[worker_id] = self.lmbda * np.eye(self.d)
            self.b[worker_id] = np.zeros((self.d, 1))

    def select_worker(
        self,
        context_features: List,
        available_workers: List[str],
        worker_loads: Dict[str, int] | None = None,
    ) -> str:
        if not available_workers:
            raise ValueError("No workers available!")

        # 将 list 转换为 numpy 列向量 (d x 1)
        x = np.array(context_features).reshape(-1, 1)

        best_worker = None
        max_ucb = -float('inf')

        for w_id in available_workers:
            self._init_worker_if_new(w_id)

            A_inv = np.linalg.inv(self.A[w_id])
            # 计算权重预估值 theta = A^-1 * b
            theta = A_inv @ self.b[w_id]

            # 计算预期收益 p = x^T * theta
            expected_reward = (x.T @ theta).item()

            # 计算置信区间宽度 (Exploration Bonus)
            confidence_bound = self.alpha * np.sqrt(x.T @ A_inv @ x).item()

            # UCB 得分 = 预期收益 + 探索增益
            ucb_score = expected_reward + confidence_bound

            # 拥塞感知惩罚：对高 in-flight worker 做温和降权
            if worker_loads is not None and self.congestion_penalty_beta > 0.0:
                load = max(0, int(worker_loads.get(w_id, 0)))
                congestion_penalty = self.congestion_penalty_beta * \
                    float(np.log1p(load))
                ucb_score -= congestion_penalty

            if ucb_score > max_ucb:
                max_ucb = ucb_score
                best_worker = w_id

        assert best_worker is not None, "Should have selected a worker!"
        return best_worker

    def update(self, context_features: List, worker_id: str, reward: float):
        """
        更新指定 Worker 的模型参数。
        注意：传入的 reward 应当是根据"方案 A"计算后的复合奖励标量。
        """
        self._init_worker_if_new(worker_id)

        x = np.array(context_features).reshape(-1, 1)
        gamma = self.forgetting_factor

        # 折扣更新（指数遗忘）：
        # A_t = γ A_{t-1} + (1-γ)λI + x x^T
        # b_t = γ b_{t-1} + r x
        # 其中 (1-γ)λI 用于保持正则化基线，避免 A 在强遗忘下退化。
        if gamma < 1.0:
            self.A[worker_id] = (
                gamma * self.A[worker_id]
                + (1.0 - gamma) * self.lmbda * np.eye(self.d)
            )
            self.b[worker_id] = gamma * self.b[worker_id]

        # 增量观测
        self.A[worker_id] += x @ x.T
        self.b[worker_id] += reward * x


class ComplexityThresholdPolicy(RoutingPolicy):
    """
    质量启发式基线：按复杂度阈值路由。
    默认规则：complex -> worker-slow, simple -> worker-fast。
    """

    def __init__(self, complexity_threshold: float = 0.5):
        self.complexity_threshold = complexity_threshold

    def _pick_with_hint(self, available_workers: List[str], hint: str) -> str:
        hinted = [w for w in available_workers if hint in w.lower()]
        if hinted:
            return random.choice(hinted)
        return random.choice(available_workers)

    def select_worker(
        self,
        context_features: List,
        available_workers: List[str],
        worker_loads: Dict[str, int] | None = None,
    ) -> str:
        if not available_workers:
            raise ValueError("No workers available!")

        complexity = float(context_features[0]) if context_features else 0.0
        if complexity >= self.complexity_threshold:
            return self._pick_with_hint(available_workers, "slow")
        return self._pick_with_hint(available_workers, "fast")

    def update(self, context_features: List, worker_id: str, reward: float):
        pass


class SuccessRateGreedyPolicy(RoutingPolicy):
    """
    成功率贪心基线（全局版）。
    由于 update 接口只接收 reward，本实现通过 reward 阈值近似判定 success。
    """

    def __init__(self, success_reward_cutoff: float = -0.2):
        self.success_reward_cutoff = success_reward_cutoff
        self.success_count = defaultdict(int)
        self.total_count = defaultdict(int)

    def _estimated_success_rate(self, worker_id: str) -> float:
        success = self.success_count[worker_id]
        total = self.total_count[worker_id]
        # Beta(1,1) 平滑，避免冷启动除零
        return (success + 1.0) / (total + 2.0)

    def select_worker(
        self,
        context_features: List,
        available_workers: List[str],
        worker_loads: Dict[str, int] | None = None,
    ) -> str:
        if not available_workers:
            raise ValueError("No workers available!")

        # 每个 worker 至少探索一次
        for w_id in available_workers:
            if self.total_count[w_id] == 0:
                return w_id

        best_rate = -1.0
        candidates = []
        for w_id in available_workers:
            rate = self._estimated_success_rate(w_id)
            if rate > best_rate:
                best_rate = rate
                candidates = [w_id]
            elif rate == best_rate:
                candidates.append(w_id)

        return random.choice(candidates)

    def update(self, context_features: List, worker_id: str, reward: float):
        self.total_count[worker_id] += 1
        if reward >= self.success_reward_cutoff:
            self.success_count[worker_id] += 1


class BucketedSuccessRateGreedyPolicy(RoutingPolicy):
    """
    成功率贪心基线（按复杂度分桶）。
    """

    def __init__(self, complexity_threshold: float = 0.5, success_reward_cutoff: float = -0.2):
        self.complexity_threshold = complexity_threshold
        self.success_reward_cutoff = success_reward_cutoff
        self.success_count = defaultdict(lambda: defaultdict(int))
        self.total_count = defaultdict(lambda: defaultdict(int))

    def _bucket(self, context_features: List) -> str:
        complexity = float(context_features[0]) if context_features else 0.0
        return "complex" if complexity >= self.complexity_threshold else "simple"

    def _estimated_success_rate(self, bucket: str, worker_id: str) -> float:
        success = self.success_count[bucket][worker_id]
        total = self.total_count[bucket][worker_id]
        return (success + 1.0) / (total + 2.0)

    def select_worker(
        self,
        context_features: List,
        available_workers: List[str],
        worker_loads: Dict[str, int] | None = None,
    ) -> str:
        if not available_workers:
            raise ValueError("No workers available!")

        bucket = self._bucket(context_features)

        for w_id in available_workers:
            if self.total_count[bucket][w_id] == 0:
                return w_id

        best_rate = -1.0
        candidates = []
        for w_id in available_workers:
            rate = self._estimated_success_rate(bucket, w_id)
            if rate > best_rate:
                best_rate = rate
                candidates = [w_id]
            elif rate == best_rate:
                candidates.append(w_id)

        return random.choice(candidates)

    def update(self, context_features: List, worker_id: str, reward: float):
        bucket = self._bucket(context_features)
        self.total_count[bucket][worker_id] += 1
        if reward >= self.success_reward_cutoff:
            self.success_count[bucket][worker_id] += 1


class OracleCapabilityPolicy(RoutingPolicy):
    """
    Oracle 参考上界：已知 worker capability 与请求 complexity 的关系。
    仅用于离线对照，不是可部署算法。
    """

    def __init__(self, worker_capabilities: Dict[str, float] | None = None):
        self.worker_capabilities = worker_capabilities or {}

    def _default_capability(self, worker_id: str) -> float:
        worker_id_l = worker_id.lower()
        if "slow" in worker_id_l:
            return 0.9
        if "fast" in worker_id_l:
            return 0.3
        return 0.5

    def _capability(self, worker_id: str) -> float:
        return float(self.worker_capabilities.get(worker_id, self._default_capability(worker_id)))

    def _expected_success_prob(self, capability: float, complexity: float) -> float:
        if capability >= complexity:
            return 0.95
        gap = complexity - capability
        return max(0.1, 0.9 - (gap * 2.0))

    def select_worker(
        self,
        context_features: List,
        available_workers: List[str],
        worker_loads: Dict[str, int] | None = None,
    ) -> str:
        if not available_workers:
            raise ValueError("No workers available!")

        complexity = float(context_features[0]) if context_features else 0.0

        best_score = -1.0
        candidates = []
        for w_id in available_workers:
            cap = self._capability(w_id)
            score = self._expected_success_prob(cap, complexity)
            if score > best_score:
                best_score = score
                candidates = [w_id]
            elif score == best_score:
                candidates.append(w_id)

        return random.choice(candidates)

    def update(self, context_features: List, worker_id: str, reward: float):
        pass
