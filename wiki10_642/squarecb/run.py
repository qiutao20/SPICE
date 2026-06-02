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


METHOD = "squarecb_base"


class Bilinear(torch.nn.Module):
    def __init__(self, dobs: int, daction: int, device: torch.device):
        super().__init__()
        self.W = torch.nn.Parameter(torch.zeros(dobs, daction, device=device))

    def forward(self, xs: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(xs, self.W), zs.T)


def squarecb_sample(
    scores: torch.Tensor,
    gamma: float,
    max_other_mass: float,
) -> torch.Tensor:
    best = torch.argmax(scores, dim=1)
    best_scores = torch.gather(scores, 1, best.reshape(-1, 1))
    gaps = (best_scores - scores).clamp_min(0.0)
    weights = 1.0 / (float(gamma) + gaps)
    weights.scatter_(1, best.reshape(-1, 1), 0.0)
    sums = weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    probs = weights / sums * float(max_other_mass)
    probs.scatter_(1, best.reshape(-1, 1), 1.0 - float(max_other_mass))
    return torch.multinomial(probs, num_samples=1).squeeze(1)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    dataset = load_dataset_for_args(args)
    device = resolve_device(args.device)
    actions = build_actions(dataset, device=device, rank=args.rank)
    model = Bilinear(dobs=dataset.Xs.shape[1], daction=actions.shape[1], device=device)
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
            sample = squarecb_sample(
                scores,
                gamma=args.squarecb_gamma,
                max_other_mass=args.squarecb_max_other_mass,
            )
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
    parser = argparse.ArgumentParser(description="Run Wiki10-642 SquareCB baseline.")
    add_common_run_args(parser)
    parser.add_argument("--rank", type=int, default=50)
    parser.add_argument("--init-lr", type=float, default=1 / 3)
    parser.add_argument("--tzero", type=float, default=5000.0)
    parser.add_argument("--context-scale", type=float, default=1e-4)
    parser.add_argument("--squarecb-gamma", type=float, default=10.0)
    parser.add_argument("--squarecb-max-other-mass", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    print(json.dumps(run(parse_args()), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
