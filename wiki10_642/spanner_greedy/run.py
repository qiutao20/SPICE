from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wiki10_common import (  # noqa: E402
    IndexedWikiDataset,
    RewardTracker,
    add_common_run_args,
    build_actions,
    collate_wiki,
    filter_summary_fields,
    load_dataset_for_args,
    make_indices,
    resolve_device,
    reward_tensor,
    set_seed,
)


METHOD = "spanner_greedy"


class Bilinear(torch.nn.Module):
    def __init__(self, dobs: int, daction: int, device: torch.device):
        super().__init__()
        self.W = torch.nn.Parameter(torch.zeros(dobs, daction, device=device))

    def forward(self, xs: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(xs, self.W), zs.T)


class RankOneDetset:
    def __init__(self, actions: torch.Tensor):
        self.actions = actions
        self.N, self.K, self.D = actions.shape
        self.device = actions.device
        eye = torch.eye(self.D, device=self.device)
        self.S = eye.unsqueeze(0).expand(self.N, -1, -1).clone()
        self.Sinv = self.S.clone()
        self.logdetfac = torch.zeros(self.N, device=self.device)

    def compute_phi(self, i: int):
        return self.Sinv[:, i, :], self.logdetfac

    def update_coord(self, i: int, fstar: torch.Tensor, astar: torch.Tensor) -> None:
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
        thislogdet = (torch.log(fstar.clamp_min(1e-12)) - self.logdetfac) / self.D
        scale = torch.exp(thislogdet).reshape(self.N, 1, 1)
        self.S /= scale
        self.Sinv *= scale
        self.logdetfac += thislogdet


class SpannerEG(torch.nn.Module):
    def __init__(self, actions: torch.Tensor, epsilon: float, tzero: float):
        super().__init__()
        self.epsilon = float(epsilon)
        self.tzero = float(tzero)
        self.t = 0
        with torch.no_grad():
            self.spanner = self._make_spanner(actions.unsqueeze(0))

    def _make_spanner(self, actions: torch.Tensor) -> torch.Tensor:
        c = 2.0
        n, _, d = actions.shape
        detset = RankOneDetset(actions)
        design = torch.zeros(n, d, device=actions.device, dtype=torch.long)
        for i in range(d):
            psi, _ = detset.compute_phi(i)
            dets = torch.abs(torch.bmm(actions, psi.unsqueeze(2))).squeeze(2)
            fstar, astar = torch.max(dets, dim=1)
            design[:, i] = astar
            detset.update_coord(i, fstar, astar)
        for _ in range(int(d * max(math.log(max(d, 2)), 1.0))):
            replaced = False
            for i in range(d):
                psi, logdetfac = detset.compute_phi(i)
                dets = torch.abs(torch.bmm(actions, psi.unsqueeze(2))).squeeze(2)
                fstar, astar = torch.max(dets, dim=1)
                if torch.any(fstar >= c * torch.exp(logdetfac)):
                    design[:, i] = astar
                    detset.update_coord(i, fstar, astar)
                    replaced = True
                    break
            if not replaced:
                break
        return design

    def sample(self, fhat: torch.Tensor) -> torch.Tensor:
        epsilon = self.epsilon * pow(self.tzero / (self.t + self.tzero), 1 / 3)
        self.t += 1
        exploit = torch.argmax(fhat, dim=1, keepdim=True)
        explore_index = torch.randint(
            low=0,
            high=self.spanner.shape[1],
            size=(fhat.shape[0], 1),
            device=fhat.device,
        )
        explore = torch.gather(
            self.spanner[0, :].expand(fhat.shape[0], -1),
            dim=1,
            index=explore_index,
        )
        should_explore = (
            torch.rand(size=(fhat.shape[0], 1), device=fhat.device) < epsilon
        ).long()
        return (should_explore * (explore - exploit) + exploit).squeeze(1)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    dataset = load_dataset_for_args(args)
    device = resolve_device(args.device)
    actions = build_actions(dataset, device=device, rank=args.rank)
    model = Bilinear(dobs=dataset.Xs.shape[1], daction=actions.shape[1], device=device)
    sampler = SpannerEG(actions=actions, epsilon=args.epsilon, tzero=args.epsilon_tzero)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.init_lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda t: math.sqrt(args.tzero) / math.sqrt(args.tzero + t),
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    indices = make_indices(
        len(dataset),
        seed=args.seed,
        max_rounds=args.max_rounds,
        shuffle=not args.no_shuffle,
    )
    loader = torch.utils.data.DataLoader(
        IndexedWikiDataset(dataset, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_wiki,
    )
    tracker = RewardTracker(method=METHOD, seed=args.seed)
    for sample_ids, xs, _texts, ys in loader:
        sample_ids_list = [int(v) for v in sample_ids.tolist()]
        xs = xs.to(device)
        ys = ys.to(device)
        optimizer.zero_grad()
        scores = model(args.context_scale * xs, actions)
        with torch.no_grad():
            sample = sampler.sample(scores)
            reward = reward_tensor(sample, ys)
        sample_logits = torch.gather(scores, dim=1, index=sample.unsqueeze(1))
        loss = loss_fn(sample_logits, reward)
        loss.backward()
        optimizer.step()
        scheduler.step()
        tracker.add_torch_batch(
            sample_ids=sample_ids_list,
            actions=sample,
            ys=ys,
            rewards=reward,
            loss=float(loss.detach().cpu().item()),
        )
    return tracker.finish(
        output_dir=args.output_dir,
        run_id=f"{METHOD}_seed{args.seed}",
        extra_summary={
            "rank": args.rank,
            "context_scale": args.context_scale,
            **filter_summary_fields(dataset),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Wiki10-642 SpannerGreedy baseline.")
    add_common_run_args(parser)
    parser.add_argument("--rank", type=int, default=50)
    parser.add_argument("--init-lr", type=float, default=1 / 3)
    parser.add_argument("--tzero", type=float, default=5000.0)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--epsilon-tzero", type=float, default=200.0)
    parser.add_argument("--context-scale", type=float, default=1e-4)
    return parser.parse_args()


def main() -> None:
    print(json.dumps(run(parse_args()), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
