from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wiki10_common import (  # noqa: E402
    DEFAULT_HINT_DIR,
    DEFAULT_RESULTS,
    dataset_raw_sample_id,
    filter_summary_fields,
    load_dataset_for_args,
    load_hint_matrix_for_dataset,
    make_indices,
    positive_labels,
    read_csv,
    reward_for_action,
    update_summary,
    write_csv,
)


METHOD = "llm_explore"


def build_top_candidates(matrix, max_k: int) -> tuple[np.ndarray, np.ndarray]:
    top = np.full((matrix.shape[0], max_k), -1, dtype=np.int32)
    sizes = np.zeros(matrix.shape[0], dtype=np.int16)
    for row in range(matrix.shape[0]):
        start, end = int(matrix.indptr[row]), int(matrix.indptr[row + 1])
        if start == end:
            continue
        row_indices = matrix.indices[start:end]
        row_data = matrix.data[start:end]
        order = np.lexsort((row_indices, -row_data))
        take = min(max_k, int(order.shape[0]))
        top[row, :take] = row_indices[order[:take]].astype(np.int32, copy=False)
        sizes[row] = take
    return top, sizes


def choose_ucb1(candidates: np.ndarray, counts: np.ndarray, reward_sums: np.ndarray, total_pulls: int, rng) -> int:
    candidate_counts = counts[candidates]
    untried = candidates[candidate_counts == 0]
    if untried.size:
        return int(untried[int(rng.integers(0, untried.size))])
    means = reward_sums[candidates] / candidate_counts
    bonuses = np.sqrt((2.0 * math.log(max(total_pulls, 2))) / candidate_counts)
    scores = means + bonuses
    best = np.flatnonzero(scores == scores.max())
    return int(candidates[int(best[int(rng.integers(0, best.size))])])


def write_llm_explore_table(output_dir: Path) -> None:
    rows = read_csv(output_dir / "summary.csv")
    groups: dict[int, list[dict]] = {}
    for row in rows:
        groups.setdefault(int(row["llm_explore_k"]), []).append(row)
    table = []
    for k, group in sorted(groups.items()):
        rewards = np.asarray([float(r["final_cumulative_average_reward"]) for r in group], dtype=np.float64)
        regrets = np.asarray([float(r["regret"]) for r in group], dtype=np.float64)
        table.append(
            {
                "method": METHOD,
                "dataset": "wiki10_642",
                "llm_explore_k": k,
                "runs": len(group),
                "final_cumulative_average_reward_mean": float(np.mean(rewards)),
                "final_cumulative_average_reward_std": float(np.std(rewards)),
                "hit_rate_mean": float(np.mean(rewards)),
                "hit_rate_std": float(np.std(rewards)),
                "regret_mean": float(np.mean(regrets)),
                "regret_std": float(np.std(regrets)),
            }
        )
    write_csv(output_dir / "final_table.csv", table)
    if table:
        best = max(table, key=lambda row: (float(row["final_cumulative_average_reward_mean"]), -int(row["llm_explore_k"])))
        (output_dir / "best_llm_explore.json").write_text(
            json.dumps(best, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def run(args: argparse.Namespace) -> None:
    dataset = load_dataset_for_args(args)
    valid_labels = np.arange(len(dataset.labelfeats), dtype=np.int64)
    labels = positive_labels(dataset)
    hints = load_hint_matrix_for_dataset(args.hint_distribution, dataset)
    top_candidates, candidate_sizes = build_top_candidates(hints, max(args.ks))
    output_dir = Path(args.output_dir)
    summary_path = output_dir / "summary.csv"
    for k in args.ks:
        for seed in args.seeds:
            rng = np.random.default_rng(seed + 20260225 + 1009 * int(k))
            indices = make_indices(
                len(dataset),
                seed=seed,
                max_rounds=args.max_rounds,
                shuffle=not args.no_shuffle,
            )
            counts = np.zeros(len(dataset.labelfeats), dtype=np.int64)
            reward_sums = np.zeros(len(dataset.labelfeats), dtype=np.float64)
            total_reward = 0.0
            oracle_total = 0.0
            fallback_rows = 0
            for round_no, sample_id in enumerate(indices, start=1):
                raw_sample_id = dataset_raw_sample_id(dataset, sample_id)
                size = int(candidate_sizes[raw_sample_id])
                if size <= 0:
                    fallback_rows += 1
                    action = int(valid_labels[int(rng.integers(0, valid_labels.size))])
                else:
                    candidates = top_candidates[raw_sample_id, : min(int(k), size)].astype(np.int64, copy=False)
                    action = choose_ucb1(candidates, counts, reward_sums, round_no - 1, rng)
                reward = reward_for_action(action, labels[sample_id])
                counts[action] += 1
                reward_sums[action] += reward
                total_reward += reward
                oracle_total += 1.0 if labels[sample_id] else 0.0
            row = {
                "run_id": f"wiki10_642_llm_explore_k{k}_seed{seed}",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "dataset": "wiki10_642",
                "method": METHOD,
                "seed": seed,
                "llm_explore_k": int(k),
                "rounds": len(indices),
                "cumulative_reward": total_reward,
                "oracle_cumulative_reward": oracle_total,
                "final_cumulative_average_reward": total_reward / max(len(indices), 1),
                "final_hit_rate": total_reward / max(len(indices), 1),
                "regret": oracle_total - total_reward,
                "fallback_empty_candidate_rows": fallback_rows,
                **filter_summary_fields(dataset),
            }
            update_summary(summary_path, row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    write_llm_explore_table(output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Wiki10-642 LLM-Explore top-K proxy.")
    parser.add_argument("--dataset-path", type=Path, default=Path(__file__).resolve().parents[2] / "data/mydataset.50.pickle.gz")
    parser.add_argument("--hint-distribution", type=Path, default=DEFAULT_HINT_DIR / "hint_distributions.npz")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS / "llm_explore")
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--drop-label-names", default="")
    parser.add_argument("--drop-label-ids", default="")
    parser.add_argument("--drop-empty-filtered-labels", action="store_true")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
