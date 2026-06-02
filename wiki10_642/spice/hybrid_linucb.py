from __future__ import annotations

import torch


class Wiki10HybridLinUCBAgent:
    """Hybrid LinUCB with per-action theta_a and shared beta over phi(x, z_a)."""

    def __init__(
        self,
        *,
        label_features: torch.Tensor,
        context_dim: int,
        alpha: float,
        device: torch.device,
        hybrid_feature: str = "hadamard",
        action_ridge: float = 1.0,
        shared_ridge: float = 1.0,
    ):
        if hybrid_feature != "hadamard":
            raise ValueError(f"unsupported hybrid_feature={hybrid_feature!r}")
        self.label_features = label_features.to(device=device, dtype=torch.float32).contiguous()
        self.n_actions = int(self.label_features.shape[0])
        self.context_dim = int(context_dim)
        self.shared_dim = int(self.label_features.shape[1])
        self.alpha = float(alpha)
        self.hybrid_feature = hybrid_feature
        if self.context_dim != self.shared_dim:
            raise ValueError(
                "hadamard Hybrid LinUCB needs context and label embeddings with the same "
                f"dimension; got context_dim={self.context_dim}, label_dim={self.shared_dim}"
            )
        action_ridge = float(action_ridge)
        shared_ridge = float(shared_ridge)
        if action_ridge <= 0 or shared_ridge <= 0:
            raise ValueError("Hybrid LinUCB ridge values must be positive")

        action_eye = torch.eye(self.context_dim, device=device, dtype=torch.float32) / action_ridge
        self.A_inv = action_eye.unsqueeze(0).repeat(self.n_actions, 1, 1)
        self.b = torch.zeros(self.n_actions, self.context_dim, 1, device=device)

        self.shared_A_inv = torch.eye(self.shared_dim, device=device, dtype=torch.float32) / shared_ridge
        self.shared_b = torch.zeros(self.shared_dim, 1, device=device)

    def _context_col(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 1:
            x = x.reshape(-1)
        if x.numel() != self.context_dim:
            raise ValueError(f"context dim {x.numel()} != expected {self.context_dim}")
        return x.reshape(self.context_dim, 1)

    def _phi_all(self, x: torch.Tensor) -> torch.Tensor:
        return self.label_features * x.reshape(1, self.context_dim)

    def _phi_one(self, arm: int, x: torch.Tensor) -> torch.Tensor:
        return (self.label_features[int(arm)] * x.reshape(self.context_dim)).reshape(self.shared_dim, 1)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        x_col = self._context_col(x)
        x_vec = x_col.reshape(self.context_dim)
        x_expanded = x_col.expand(self.n_actions, -1, -1)

        theta = torch.bmm(self.A_inv, self.b)
        action_mean = torch.bmm(theta.transpose(1, 2), x_expanded).reshape(-1)
        a_inv_x = torch.bmm(self.A_inv, x_expanded)
        action_var = torch.bmm(x_expanded.transpose(1, 2), a_inv_x).reshape(-1).clamp_min(0.0)

        phi = self._phi_all(x_vec)
        beta = torch.mm(self.shared_A_inv, self.shared_b)
        shared_mean = torch.mm(phi, beta).reshape(-1)
        shared_a_inv_phi = torch.mm(phi, self.shared_A_inv)
        shared_var = (shared_a_inv_phi * phi).sum(dim=1).clamp_min(0.0)

        return action_mean + shared_mean + self.alpha * torch.sqrt(action_var + shared_var)

    def update(self, arm: int, x: torch.Tensor, reward: float) -> None:
        x_col = self._context_col(x)
        arm_idx = int(arm)
        phi_col = self._phi_one(arm_idx, x_col.reshape(self.context_dim))

        theta = torch.mm(self.A_inv[arm_idx], self.b[arm_idx])
        beta = torch.mm(self.shared_A_inv, self.shared_b)
        action_mean = float(torch.mm(x_col.t(), theta).item())
        shared_mean = float(torch.mm(phi_col.t(), beta).item())

        action_target = float(reward) - shared_mean
        shared_target = float(reward) - action_mean

        a_inv = self.A_inv[arm_idx]
        a_inv_x = torch.mm(a_inv, x_col)
        self.A_inv[arm_idx] -= torch.mm(a_inv_x, a_inv_x.t()) / (1.0 + torch.mm(x_col.t(), a_inv_x))
        self.b[arm_idx] += action_target * x_col

        shared_a_inv_phi = torch.mm(self.shared_A_inv, phi_col)
        self.shared_A_inv -= torch.mm(shared_a_inv_phi, shared_a_inv_phi.t()) / (
            1.0 + torch.mm(phi_col.t(), shared_a_inv_phi)
        )
        self.shared_b += shared_target * phi_col
