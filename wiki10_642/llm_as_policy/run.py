from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wiki10_common import (  # noqa: E402
    RewardTracker,
    add_common_run_args,
    dataset_raw_sample_id,
    filter_summary_fields,
    hint_top1_action,
    load_dataset_for_args,
    load_hint_matrix_for_dataset,
    make_indices,
    positive_labels,
    reward_for_action,
    set_seed,
)


METHOD = "llm_argmax"


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    dataset = load_dataset_for_args(args)
    labels = positive_labels(dataset)
    hints = load_hint_matrix_for_dataset(args.hint_distribution, dataset)
    rng = np.random.default_rng(args.seed + 991)
    indices = make_indices(
        len(dataset),
        seed=args.seed,
        max_rounds=args.max_rounds,
        shuffle=not args.no_shuffle,
    )
    tracker = RewardTracker(method=METHOD, seed=args.seed)
    for sample_id in indices:
        raw_sample_id = dataset_raw_sample_id(dataset, sample_id)
        action = hint_top1_action(
            hints.getrow(raw_sample_id),
            num_labels=len(dataset.labelfeats),
            rng=rng,
        )
        reward = reward_for_action(action, labels[int(sample_id)])
        tracker.add_one(
            sample_id=raw_sample_id,
            action=action,
            labels=labels[int(sample_id)],
            reward=reward,
        )
    return tracker.finish(
        output_dir=args.output_dir,
        run_id=f"{METHOD}_seed{args.seed}",
        extra_summary=filter_summary_fields(dataset),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Wiki10-642 LLM-as-policy top-1 baseline.")
    add_common_run_args(parser)
    return parser.parse_args()


def main() -> None:
    print(json.dumps(run(parse_args()), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
