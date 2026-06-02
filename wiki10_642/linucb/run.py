from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wiki10_common import (  # noqa: E402
    IndexedWikiDataset,
    RewardTracker,
    add_common_run_args,
    collate_wiki,
    filter_summary_fields,
    label_embeddings,
    load_dataset_for_args,
    make_indices,
    resolve_device,
    reward_tensor,
    set_seed,
)
from hybrid_linucb import Wiki10HybridLinUCBAgent  # noqa: E402


METHOD = "linucb_base"


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    dataset = load_dataset_for_args(args)
    device = resolve_device(args.device)
    labels = label_embeddings(dataset).to(device)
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
    agent: Wiki10HybridLinUCBAgent | None = None
    for sample_ids, xs, _texts, ys in loader:
        sample_ids_list = [int(v) for v in sample_ids.tolist()]
        xs = xs.to(device)
        ys = ys.to(device)
        if agent is None:
            agent = Wiki10HybridLinUCBAgent(
                label_features=labels,
                context_dim=xs.shape[1],
                alpha=args.linucb_alpha,
                device=device,
                hybrid_feature=getattr(args, "hybrid_feature", "hadamard"),
                action_ridge=getattr(args, "hybrid_action_ridge", 1.0),
                shared_ridge=getattr(args, "hybrid_shared_ridge", 1.0),
            )
        chosen: list[int] = []
        rewards: list[float] = []
        with torch.no_grad():
            for row_idx in range(xs.shape[0]):
                context = args.context_scale * xs[row_idx]
                arm = int(torch.argmax(agent.scores(context)).item())
                reward = float(reward_tensor(torch.tensor([arm], device=device), ys[row_idx : row_idx + 1]).item())
                agent.update(arm, context, reward)
                chosen.append(arm)
                rewards.append(reward)
        tracker.add_torch_batch(
            sample_ids=sample_ids_list,
            actions=torch.tensor(chosen, dtype=torch.long, device=device),
            ys=ys,
            rewards=torch.tensor(rewards, dtype=torch.float32, device=device),
        )
    return tracker.finish(
        output_dir=args.output_dir,
        run_id=f"{METHOD}_seed{args.seed}",
        extra_summary={
            "rank": "",
            "linucb_variant": "hybrid",
            "hybrid_feature": getattr(args, "hybrid_feature", "hadamard"),
            "hybrid_action_ridge": getattr(args, "hybrid_action_ridge", 1.0),
            "hybrid_shared_ridge": getattr(args, "hybrid_shared_ridge", 1.0),
            "linucb_alpha": args.linucb_alpha,
            "context_scale": args.context_scale,
            **filter_summary_fields(dataset),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Wiki10-642 Hybrid LinUCB baseline.")
    add_common_run_args(parser)
    parser.add_argument("--linucb-alpha", type=float, default=0.25)
    parser.add_argument("--context-scale", type=float, default=1e-4)
    parser.add_argument("--hybrid-feature", choices=["hadamard"], default="hadamard")
    parser.add_argument("--hybrid-action-ridge", type=float, default=1.0)
    parser.add_argument("--hybrid-shared-ridge", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    print(json.dumps(run(parse_args()), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
