from __future__ import annotations

import numpy as np
import torch


class CorralFastIGW:
    def __init__(self, *, eta: float, nalgos: int, min_prob: float, device: torch.device):
        self.min_prob = float(min_prob)
        self.eta = float(eta) / int(nalgos)
        self.invpalgo = torch.tensor([nalgos] * nalgos, dtype=torch.float32, device=device)

    @staticmethod
    def _solve_normalizer(invp: np.ndarray) -> float:
        zlb = 0.0
        zub = 1.0
        while np.sum(1 / (invp + zub)) > 1:
            zlb = zub
            zub *= 2
        for _ in range(80):
            mid = (zlb + zub) / 2
            if np.sum(1 / (invp + mid)) > 1:
                zlb = mid
            else:
                zub = mid
        return zub

    def update(self, algo: torch.Tensor, invprop: torch.Tensor, reward: torch.Tensor):
        if torch.any(reward < 0) or torch.any(reward > 1):
            raise ValueError("Corral reward must be in [0, 1]")
        weighted_losses = self.eta * (-reward.squeeze(1)) * invprop.squeeze(1)
        newinv = self.invpalgo.clone()
        newinv.index_add_(0, algo, weighted_losses)
        invp = newinv.detach().cpu().numpy()
        invp += 1 - np.min(invp)
        root = self._solve_normalizer(invp)
        self.invpalgo = torch.tensor(invp + root, device=self.invpalgo.device)

    def sample_algo(self, batch_size: int):
        probs = 1.0 / self.invpalgo
        probs = probs.clone()
        probs[0] = max(self.min_prob, float(probs[0]))
        probs[1] = 1 - probs[0]
        sampler = torch.distributions.categorical.Categorical(
            probs=probs, validate_args=False
        )
        algo = sampler.sample((batch_size,))
        invpalgo = torch.gather(
            input=self.invpalgo.unsqueeze(0).expand(batch_size, -1),
            dim=1,
            index=algo.unsqueeze(1),
        )
        return algo, invpalgo

    @staticmethod
    def sample(
        algo: torch.Tensor,
        lm_predicted_labels: torch.Tensor,
        bandit_predicted_labels: torch.Tensor,
    ) -> torch.Tensor:
        return algo * lm_predicted_labels + (1 - algo) * bandit_predicted_labels
