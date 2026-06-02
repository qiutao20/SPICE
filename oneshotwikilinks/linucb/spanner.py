from __future__ import annotations

import math

import torch


class EasyAcc:
    def __init__(self):
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0

    def __iadd__(self, other):
        value = float(other.detach().cpu().item() if torch.is_tensor(other) else other)
        self.n += 1
        self.sum += value
        self.sumsq += value * value
        return self

    def mean(self) -> float:
        return self.sum / max(self.n, 1)

    def std(self) -> float:
        return math.sqrt(max(self.sumsq / max(self.n, 1) - self.mean() ** 2, 0.0))


class Bilinear(torch.nn.Module):
    def __init__(self, dobs: int, daction: int, device: torch.device):
        super().__init__()
        self.W = torch.nn.Parameter(torch.zeros(dobs, daction, device=device))

    def forward(self, Xs: torch.Tensor, Zs: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(Xs, self.W), Zs.T)


class RankOneDetset:
    def __init__(self, actions: torch.Tensor):
        self.actions = actions
        self.N, self.K, self.D = actions.shape
        self.device = actions.device
        self.batcheye = torch.eye(self.D, device=self.device).unsqueeze(0).expand(
            self.N, -1, -1
        )
        self.S = self.batcheye.clone()
        self.Sinv = self.batcheye.clone()
        self.logdetfac = torch.zeros(self.N, device=self.device)

    def computePhi(self, i: int):
        return self.Sinv[:, i, :], self.logdetfac

    def updateCoord(self, i: int, fstar: torch.Tensor, astar: torch.Tensor):
        y = torch.gather(
            input=self.actions,
            dim=1,
            index=astar.reshape(self.N, 1, 1).expand(self.N, 1, self.D),
        ).squeeze(1)
        y = y / torch.exp(self.logdetfac).reshape(self.N, 1)

        u = y - self.S[:, :, i]
        sinvu = torch.bmm(self.Sinv, u.unsqueeze(2)).squeeze(2)
        vtop_sinv = self.Sinv[:, i, :]
        vtop_sinvu = sinvu[:, i].unsqueeze(1).unsqueeze(2)
        self.Sinv -= (1 / (1 + vtop_sinvu)) * torch.bmm(
            sinvu.unsqueeze(2), vtop_sinv.unsqueeze(1)
        )

        self.S[:, :, i] = y
        this_logdet = 1 / self.D * (torch.log(fstar) - self.logdetfac)
        scale = torch.exp(this_logdet).reshape(self.N, 1, 1)
        self.S /= scale
        self.Sinv *= scale
        self.logdetfac += this_logdet


class SpannerEG(torch.nn.Module):
    """Spanner epsilon-greedy sampler from Chen et al.'s notebook."""

    def __init__(self, actions: torch.Tensor, epsilon: float, tzero: float):
        super().__init__()
        self.epsilon = float(epsilon)
        self.tzero = float(tzero)
        self.t = 0
        with torch.no_grad():
            self.spanner = self._make_spanner(actions.unsqueeze(0))

    def _make_spanner(self, actions: torch.Tensor) -> torch.Tensor:
        c = 2
        n, _, d = actions.shape
        device = actions.device
        detset = RankOneDetset(actions)
        design = torch.zeros(n, d, device=device).long()

        for i in range(d):
            psi, _ = detset.computePhi(i)
            dets = torch.abs(torch.bmm(actions, psi.unsqueeze(2))).squeeze(2)
            fstar, astar = torch.max(dets, dim=1)
            design[:, i] = astar
            detset.updateCoord(i, fstar.clamp_min(1e-12), astar)

        for _ in range(int(d * math.log(max(d, 2)))):
            replaced = False
            for i in range(d):
                psi, logdetfac = detset.computePhi(i)
                dets = torch.abs(torch.bmm(actions, psi.unsqueeze(2))).squeeze(2)
                fstar, astar = torch.max(dets, dim=1)
                if torch.any(fstar >= c * torch.exp(logdetfac)):
                    design[:, i] = astar
                    detset.updateCoord(i, fstar.clamp_min(1e-12), astar)
                    replaced = True
                    break
            if not replaced:
                break

        return design

    def sample(self, fhat: torch.Tensor) -> torch.Tensor:
        epsilon = self.epsilon * pow(self.tzero / (self.t + self.tzero), 1 / 3)
        self.t += 1
        exploit = torch.argmax(fhat, dim=1, keepdim=True)
        exploreindex = torch.randint(
            low=0,
            high=self.spanner.shape[1],
            size=(fhat.shape[0], 1),
            device=fhat.device,
        )
        explore = torch.gather(
            input=self.spanner[0, :].expand(fhat.shape[0], -1),
            dim=1,
            index=exploreindex,
        )
        should_explore = (
            torch.rand(size=(fhat.shape[0], 1), device=fhat.device) < epsilon
        ).long()
        sample = should_explore * (explore - exploit) + exploit
        return sample.squeeze(1)
