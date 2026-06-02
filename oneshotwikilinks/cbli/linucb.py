from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LinUCBResult:
    chosen_arms: list[str]
    rewards: list[float]
    oracle_rewards: list[float]
    regret: list[float]


class DisjointLinUCB:
    """Disjoint LinUCB with one linear model per arm.

    This is the core contextual bandit used by the Jump-style baseline.  LLM
    generated prior samples warm-start the per-arm sufficient statistics, then
    online replay continues updating from those initialized statistics.
    """

    def __init__(self, arm_ids: list[str], n_features: int, alpha: float = 10.0):
        if not arm_ids:
            raise ValueError("arm_ids must not be empty")
        if n_features <= 0:
            raise ValueError("n_features must be positive")
        self.arm_ids = list(arm_ids)
        self.arm_to_index = {arm_id: idx for idx, arm_id in enumerate(self.arm_ids)}
        self.n_features = n_features
        self.alpha = alpha
        self.A = np.array([np.eye(n_features) for _ in self.arm_ids], dtype=float)
        self.A_inv = np.array([np.eye(n_features) for _ in self.arm_ids], dtype=float)
        self.b = np.zeros((len(self.arm_ids), n_features), dtype=float)

    def copy(self) -> "DisjointLinUCB":
        copied = DisjointLinUCB(self.arm_ids, self.n_features, self.alpha)
        copied.A = self.A.copy()
        copied.A_inv = self.A_inv.copy()
        copied.b = self.b.copy()
        return copied

    def score(self, x: np.ndarray, arm_id: str) -> float:
        arm_idx = self.arm_to_index[arm_id]
        theta = self.A_inv[arm_idx].dot(self.b[arm_idx])
        bonus = self.alpha * np.sqrt(x.dot(self.A_inv[arm_idx]).dot(x))
        return float(theta.dot(x) + bonus)

    def choose(self, x: np.ndarray, candidate_arm_ids: list[str]) -> str:
        if not candidate_arm_ids:
            raise ValueError("candidate_arm_ids must not be empty")
        return max(candidate_arm_ids, key=lambda arm_id: self.score(x, arm_id))

    def update(self, x: np.ndarray, arm_id: str, reward: float, weight: float = 1.0) -> None:
        if weight <= 0:
            return
        arm_idx = self.arm_to_index[arm_id]
        xw = np.sqrt(weight) * x
        self.A[arm_idx] += np.outer(xw, xw)
        self.b[arm_idx] += weight * reward * x

        # Sherman-Morrison update for (A + x x^T)^-1.  With weighted samples,
        # xw already includes sqrt(weight).
        inv = self.A_inv[arm_idx]
        denom = 1.0 + xw.dot(inv).dot(xw)
        self.A_inv[arm_idx] = inv - np.outer(inv.dot(xw), xw.dot(inv)) / denom

    def pretrain(
        self,
        features_by_context: dict[str, np.ndarray],
        prior_rows: list[tuple[str, str, float, float]],
    ) -> None:
        for context_id, arm_id, reward, weight in prior_rows:
            self.update(features_by_context[context_id], arm_id, reward, weight)


def replay(
    model: DisjointLinUCB,
    features_by_context: dict[str, np.ndarray],
    eval_rounds: list[tuple[str, list[tuple[str, float]]]],
) -> LinUCBResult:
    chosen_arms: list[str] = []
    rewards: list[float] = []
    oracle_rewards: list[float] = []
    regret: list[float] = []
    cumulative_regret = 0.0

    for context_id, candidates in eval_rounds:
        x = features_by_context[context_id]
        candidate_arm_ids = [arm_id for arm_id, _ in candidates]
        reward_by_arm = {arm_id: reward for arm_id, reward in candidates}
        chosen_arm = model.choose(x, candidate_arm_ids)
        observed_reward = float(reward_by_arm[chosen_arm])
        oracle_reward = float(max(reward_by_arm.values()))
        model.update(x, chosen_arm, observed_reward)

        cumulative_regret += oracle_reward - observed_reward
        chosen_arms.append(chosen_arm)
        rewards.append(observed_reward)
        oracle_rewards.append(oracle_reward)
        regret.append(cumulative_regret)

    return LinUCBResult(
        chosen_arms=chosen_arms,
        rewards=rewards,
        oracle_rewards=oracle_rewards,
        regret=regret,
    )
