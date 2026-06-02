from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import pickle
import random
import warnings
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np


DEFAULT_ROOT = Path(__file__).resolve().parent
DEFAULT_WIKILINKS_DATASET = (
    DEFAULT_ROOT.parent / "data/mydataset.5000.pickle.gz"
)
DEFAULT_WIKILINKS_HINTS = (
    DEFAULT_ROOT / "llm_hint/hint_distributions.npz"
)
DEFAULT_AMAZON_SAMPLES = DEFAULT_ROOT / "exp-amazoncat13k/data/online_samples.jsonl"
DEFAULT_AMAZON_HINTS = DEFAULT_ROOT / "exp-amazoncat13k/hints/hint_distributions.npz"
DEFAULT_OUTPUT = Path("results_llm_explore")
DEFAULT_KS = (1, 2, 3, 4, 5, 7, 10)
DEFAULT_SEEDS = (1, 2, 3, 4, 5)


class PickledMyDataset:
    """Compatibility target for pickles created from __main__.MyDataset."""

    def __len__(self) -> int:
        return int(len(self.ys))


class _DatasetUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "__main__" and name == "MyDataset":
            return PickledMyDataset
        if module == "main_script.data_utils" and name in {
            "PickledMyDataset",
            "SyntheticDataset",
            "WikilinksDataset",
        }:
            return PickledMyDataset
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            return super().find_class(module, name)


def tensor_or_array_to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def load_labels(dataset_path: Path) -> np.ndarray:
    opener = gzip.open if dataset_path.suffix == ".gz" else open
    with opener(dataset_path, "rb") as handle:
        dataset = _DatasetUnpickler(handle).load()
    if not hasattr(dataset, "ys"):
        raise ValueError(f"Dataset at {dataset_path} has no ys field")
    labels = tensor_or_array_to_numpy(dataset.ys).astype(np.int64, copy=False).reshape(-1)
    return labels


def load_amazon_multilabels(
    samples_path: Path, *, limit: Optional[int] = None
) -> list[tuple[int, ...]]:
    labels: list[tuple[int, ...]] = []
    with open(samples_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if limit is not None and len(labels) >= int(limit):
                break
            item = json.loads(line)
            labels.append(tuple(int(x) for x in item["labels"]))
    return labels


def load_hint_matrix(path: Path):
    try:
        from scipy import sparse
    except ImportError as exc:
        raise RuntimeError("scipy is required to load sparse hint distributions") from exc
    return sparse.load_npz(path).tocsr()


def build_top_candidates(matrix, max_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Cache deterministic descending-mass top candidates for every row."""
    n_rows = int(matrix.shape[0])
    top = np.full((n_rows, max_k), -1, dtype=np.int32)
    sizes = np.zeros(n_rows, dtype=np.int16)
    indptr = matrix.indptr
    indices = matrix.indices
    data = matrix.data

    for row in range(n_rows):
        start = int(indptr[row])
        end = int(indptr[row + 1])
        if start == end:
            continue
        row_indices = indices[start:end]
        row_data = data[start:end]
        order = np.lexsort((row_indices, -row_data))
        take = min(max_k, int(order.shape[0]))
        chosen = row_indices[order[:take]]
        top[row, :take] = chosen.astype(np.int32, copy=False)
        sizes[row] = take
    return top, sizes


def make_indices(
    n_samples: int,
    *,
    max_rounds: Optional[int],
    seed: int,
    shuffle: bool,
    shuffle_engine: str = "python",
) -> list[int]:
    if shuffle:
        if shuffle_engine == "torch":
            import torch

            generator = torch.Generator()
            generator.manual_seed(int(seed))
            indices = torch.randperm(int(n_samples), generator=generator).tolist()
        else:
            indices = list(range(n_samples))
            random.Random(seed).shuffle(indices)
    else:
        indices = list(range(n_samples))
    if max_rounds is not None:
        indices = indices[: int(max_rounds)]
    return indices


def choose_ucb1(
    candidates: np.ndarray,
    *,
    counts: np.ndarray,
    reward_sums: np.ndarray,
    total_pulls: int,
    rng: np.random.Generator,
) -> int:
    candidate_counts = counts[candidates]
    untried = candidates[candidate_counts == 0]
    if untried.size:
        return int(untried[int(rng.integers(0, untried.size))])

    means = reward_sums[candidates] / candidate_counts
    log_term = math.log(max(total_pulls, 2))
    bonuses = np.sqrt((2.0 * log_term) / candidate_counts)
    scores = means + bonuses
    best = np.flatnonzero(scores == scores.max())
    return int(candidates[int(best[int(rng.integers(0, best.size))])])


def write_reward_header(writer: csv.writer):
    writer.writerow(
        [
            "round",
            "sample_id",
            "action",
            "label",
            "reward",
            "cumulative_reward",
            "cumulative_average_reward",
            "regret",
            "candidate_count",
            "fallback_empty_candidates",
        ]
    )


def reward_for_label(label, action: int) -> float:
    if isinstance(label, tuple):
        return 1.0 if int(action) in label else 0.0
    return 1.0 if int(action) == int(label) else 0.0


def label_for_csv(label) -> str | int:
    if isinstance(label, tuple):
        return " ".join(str(x) for x in label)
    return int(label)


def run_one(
    *,
    labels,
    dataset_name: str,
    top_candidates: np.ndarray,
    candidate_sizes: np.ndarray,
    num_labels: int,
    k: int,
    seed: int,
    output_dir: Path,
    max_rounds: Optional[int],
    shuffle: bool,
    write_rewards: bool,
    reward_log_interval: int,
    shuffle_engine: str,
) -> dict:
    counts = np.zeros(num_labels, dtype=np.int64)
    reward_sums = np.zeros(num_labels, dtype=np.float64)
    rng = np.random.default_rng(seed + 20260225 + 1009 * int(k))
    indices = make_indices(
        int(len(labels)),
        max_rounds=max_rounds,
        seed=seed,
        shuffle=shuffle,
        shuffle_engine=shuffle_engine,
    )

    run_id = f"{dataset_name}_llm_explore_k{k}_seed{seed}"
    rewards_path = output_dir / f"rewards_{run_id}.csv"
    output_dir.mkdir(parents=True, exist_ok=True)

    total_reward = 0.0
    fallback_rows = 0
    short_candidate_rows = 0
    writer_handle = None
    writer = None
    if write_rewards:
        writer_handle = open(rewards_path, "w", encoding="utf-8", newline="")
        writer = csv.writer(writer_handle)
        write_reward_header(writer)

    try:
        rounds = len(indices)
        log_interval = max(int(reward_log_interval), 1)
        for round_no, sample_id in enumerate(indices, start=1):
            size = int(candidate_sizes[sample_id])
            if size <= 0:
                candidate_count = 0
                fallback = 1
                fallback_rows += 1
                action = int(rng.integers(0, num_labels))
            else:
                candidate_count = min(int(k), size)
                fallback = 0
                if candidate_count < int(k):
                    short_candidate_rows += 1
                candidates = top_candidates[sample_id, :candidate_count].astype(
                    np.int64, copy=False
                )
                action = choose_ucb1(
                    candidates,
                    counts=counts,
                    reward_sums=reward_sums,
                    total_pulls=round_no - 1,
                    rng=rng,
                )

            label = labels[sample_id]
            reward = reward_for_label(label, action)
            counts[action] += 1
            reward_sums[action] += reward
            total_reward += reward
            avg_reward = total_reward / round_no
            regret = round_no - total_reward

            should_log = (
                round_no == 1
                or round_no == rounds
                or log_interval == 1
                or round_no % log_interval == 0
            )
            if writer is not None and should_log:
                writer.writerow(
                    [
                        round_no,
                        int(sample_id),
                        int(action),
                        label_for_csv(label),
                        reward,
                        total_reward,
                        avg_reward,
                        regret,
                        candidate_count,
                        fallback,
                    ]
                )
    finally:
        if writer_handle is not None:
            writer_handle.close()

    rounds = len(indices)
    return {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset_name,
        "method": "llm_explore",
        "learner": "ucb1_candidate",
        "hint_kind": "llm_topk_proxy",
        "seed": seed,
        "llm_explore_k": int(k),
        "rounds": rounds,
        "cumulative_reward": total_reward,
        "final_cumulative_average_reward": total_reward / rounds,
        "final_hit_rate": total_reward / rounds,
        "regret": rounds - total_reward,
        "fallback_empty_candidate_rows": fallback_rows,
        "short_candidate_rows": short_candidate_rows,
        "rewards_path": str(rewards_path) if write_rewards else "",
    }


def read_summary(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_summary(path: Path, rows: Sequence[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def update_summary(path: Path, row: dict):
    rows = read_summary(path)
    rows = [old for old in rows if old.get("run_id") != row["run_id"]]
    rows.append({key: str(value) for key, value in row.items()})
    write_summary(path, rows)


def aggregate(summary_rows: Sequence[dict]) -> list[dict]:
    groups: dict[tuple[str, int], list[dict]] = {}
    for row in summary_rows:
        if row.get("method") != "llm_explore":
            continue
        dataset = row.get("dataset") or "oneshotwikilinks"
        groups.setdefault((dataset, int(row["llm_explore_k"])), []).append(row)

    table = []
    for (dataset, k), rows in sorted(groups.items()):
        rewards = np.asarray(
            [float(row["final_cumulative_average_reward"]) for row in rows],
            dtype=np.float64,
        )
        regrets = np.asarray([float(row["regret"]) for row in rows], dtype=np.float64)
        fallbacks = np.asarray(
            [float(row["fallback_empty_candidate_rows"]) for row in rows],
            dtype=np.float64,
        )
        table.append(
            {
                "method": "llm_explore",
                "dataset": dataset,
                "llm_explore_k": k,
                "runs": len(rows),
                "final_cumulative_average_reward_mean": float(np.mean(rewards)),
                "final_cumulative_average_reward_std": float(np.std(rewards)),
                "hit_rate_mean": float(np.mean(rewards)),
                "hit_rate_std": float(np.std(rewards)),
                "regret_mean": float(np.mean(regrets)),
                "regret_std": float(np.std(regrets)),
                "fallback_empty_candidate_rows_mean": float(np.mean(fallbacks)),
            }
        )
    return table


def write_table(path: Path, rows: Sequence[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_best_artifacts(output_dir: Path, table_rows: Sequence[dict]):
    if not table_rows:
        return
    best = max(
        table_rows,
        key=lambda row: (
            float(row["final_cumulative_average_reward_mean"]),
            -int(row["llm_explore_k"]),
        ),
    )
    mean = float(best["final_cumulative_average_reward_mean"])
    std = float(best["final_cumulative_average_reward_std"])
    k = int(best["llm_explore_k"])
    dataset = str(best.get("dataset", "oneshotwikilinks"))
    dataset_label = {
        "amazoncat13k": "AmazonCat-13K",
        "oneshotwikilinks": "OneShotWikiLinks",
    }.get(dataset, dataset)
    payload = {
        "method": "llm_explore",
        "candidate_source": "hint top-K proxy",
        "dataset": dataset_label,
        "best_k": k,
        "mean": mean,
        "std": std,
        "table1_cell": f"{mean:.4f}$\\pm${std:.4f}",
    }
    (output_dir / "best_llm_explore.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    tex = (
        "% Auto-generated by run.py\n"
        f"% {dataset_label} LLM-Explore using hint top-K proxy candidates.\n"
        f"% Best K={k}; 5-seed mean average reward +/- std.\n"
        f"{mean:.4f}$\\pm${std:.4f}\n"
    )
    (output_dir / "table1_llm_explore_cell.tex").write_text(tex, encoding="utf-8")


def positive_ints(values: Iterable[str]) -> list[int]:
    out = [int(value) for value in values]
    if any(value <= 0 for value in out):
        raise argparse.ArgumentTypeError("values must be positive integers")
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run isolated LLM-Explore top-K proxy experiments."
    )
    parser.add_argument(
        "--dataset",
        choices=("oneshotwikilinks", "amazoncat13k"),
        default="oneshotwikilinks",
    )
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--hint-distribution", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ks", nargs="+", type=int, default=list(DEFAULT_KS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--no-reward-csv", action="store_true")
    parser.add_argument("--reward-log-interval", type=int, default=1)
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Only regenerate final_table.csv and best-cell artifacts from summary.csv.",
    )
    args = parser.parse_args(argv)
    if any(k <= 0 for k in args.ks):
        raise ValueError("--ks must contain positive integers")
    if any(seed <= 0 for seed in args.seeds):
        raise ValueError("--seeds must contain positive integers")
    if args.max_rounds is not None and args.max_rounds <= 0:
        raise ValueError("--max-rounds must be positive")
    if args.reward_log_interval <= 0:
        raise ValueError("--reward-log-interval must be positive")
    if args.dataset_path is None:
        args.dataset_path = (
            DEFAULT_AMAZON_SAMPLES
            if args.dataset == "amazoncat13k"
            else DEFAULT_WIKILINKS_DATASET
        )
    if args.hint_distribution is None:
        args.hint_distribution = (
            DEFAULT_AMAZON_HINTS
            if args.dataset == "amazoncat13k"
            else DEFAULT_WIKILINKS_HINTS
        )
    return args


def main(argv: Optional[Sequence[str]] = None):
    args = parse_args(argv)
    summary_path = args.output_dir / "summary.csv"

    if not args.aggregate_only:
        if args.dataset == "amazoncat13k":
            labels = load_amazon_multilabels(args.dataset_path, limit=args.max_rounds)
            shuffle_engine = "torch"
        else:
            labels = load_labels(args.dataset_path)
            shuffle_engine = "python"
        hint_matrix = load_hint_matrix(args.hint_distribution)
        if hint_matrix.shape[0] < len(labels):
            raise ValueError(
                f"Hint matrix has {hint_matrix.shape[0]} rows but labels has "
                f"{len(labels)} rows"
            )
        max_label = (
            max(max(row) for row in labels if row)
            if args.dataset == "amazoncat13k"
            else int(labels.max())
        )
        if int(max_label) >= int(hint_matrix.shape[1]):
            raise ValueError(
                f"Label id {int(max_label)} is outside hint columns "
                f"{hint_matrix.shape[1]}"
            )
        max_k = max(int(k) for k in args.ks)
        top_candidates, candidate_sizes = build_top_candidates(hint_matrix, max_k)

        for k in args.ks:
            for seed in args.seeds:
                row = run_one(
                    labels=labels,
                    dataset_name=args.dataset,
                    top_candidates=top_candidates,
                    candidate_sizes=candidate_sizes,
                    num_labels=int(hint_matrix.shape[1]),
                    k=int(k),
                    seed=int(seed),
                    output_dir=args.output_dir,
                    max_rounds=args.max_rounds,
                    shuffle=not args.no_shuffle,
                    write_rewards=not args.no_reward_csv,
                    reward_log_interval=args.reward_log_interval,
                    shuffle_engine=shuffle_engine,
                )
                update_summary(summary_path, row)
                print(json.dumps(row, ensure_ascii=False), flush=True)

    summary_rows = read_summary(summary_path)
    table_rows = aggregate(summary_rows)
    write_table(args.output_dir / "final_table.csv", table_rows)
    write_best_artifacts(args.output_dir, table_rows)
    print(f"wrote {args.output_dir / 'final_table.csv'}", flush=True)


if __name__ == "__main__":
    main()
