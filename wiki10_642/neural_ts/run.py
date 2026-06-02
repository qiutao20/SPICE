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


METHOD = "neural_ts_base"


class NeuralPairScorer(torch.nn.Module):
    def __init__(self, context_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(context_dim + action_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, xs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        batch, n_actions = xs.shape[0], actions.shape[0]
        x_rep = xs[:, None, :].expand(batch, n_actions, xs.shape[1])
        a_rep = actions[None, :, :].expand(batch, n_actions, actions.shape[1])
        pairs = torch.cat([x_rep, a_rep], dim=2).reshape(
            batch * n_actions,
            xs.shape[1] + actions.shape[1],
        )
        return self.net(pairs).reshape(batch, n_actions)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    dataset = load_dataset_for_args(args)
    device = resolve_device(args.device)
    actions = build_actions(dataset, device=device, rank=args.rank)
    model = NeuralPairScorer(
        context_dim=dataset.Xs.shape[1],
        action_dim=actions.shape[1],
        hidden_dim=args.neural_hidden_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.neural_lr)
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
            noise = args.neural_noise / math.sqrt(tracker.round_no + 1.0)
            sample = torch.argmax(scores + noise * torch.randn_like(scores), dim=1)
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
    parser = argparse.ArgumentParser(description="Run Wiki10-642 NeuralTS baseline.")
    add_common_run_args(parser)
    parser.add_argument("--rank", type=int, default=50)
    parser.add_argument("--tzero", type=float, default=5000.0)
    parser.add_argument("--context-scale", type=float, default=1e-4)
    parser.add_argument("--neural-hidden-dim", type=int, default=128)
    parser.add_argument("--neural-lr", type=float, default=1e-3)
    parser.add_argument("--neural-noise", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    print(json.dumps(run(parse_args()), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
