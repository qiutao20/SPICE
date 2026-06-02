from __future__ import annotations

import argparse
import csv
import gzip
import json
import pickle
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np


class PickledMyDataset:
    """Compatibility target for pickles created from __main__.MyDataset."""

    def __len__(self) -> int:
        return int(self.Xs.shape[0])

    def __getitem__(self, index: int):
        return (
            self.Xs[index],
            self.ys[index],
            self.pre_texts[index],
            self.post_texts[index],
            self.text_entities[index],
        )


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
        return super().find_class(module, name)


@dataclass
class ReplayResult:
    seed: int
    rounds: int
    cumulative_reward: float
    final_cumulative_average_reward: float
    regret: float
    rewards_path: str


def load_pickled_dataset(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        dataset = _DatasetUnpickler(handle).load()
    required = ["Xs", "ys", "labelfeats"]
    missing = [name for name in required if not hasattr(dataset, name)]
    if missing:
        raise ValueError(f"Dataset at {path} is missing required fields: {missing}")
    return dataset


def to_numpy(value, *, dtype=np.float32) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def make_indices(dataset_size: int, *, seed: int, max_rounds: int | None, shuffle: bool) -> np.ndarray:
    indices = list(range(dataset_size))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(indices)
    if max_rounds is not None:
        indices = indices[: int(max_rounds)]
    return np.asarray(indices, dtype=np.int64)


def project_features(
    x: np.ndarray,
    *,
    feature_dim: int,
    seed: int,
    normalize: bool,
    bias: bool,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if feature_dim > 0 and feature_dim < x.shape[1]:
        rng = np.random.default_rng(seed)
        projection = rng.normal(
            loc=0.0,
            scale=1.0 / np.sqrt(float(feature_dim)),
            size=(x.shape[1], feature_dim),
        ).astype(np.float32)
        x = x @ projection
    if normalize:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.maximum(norms, 1e-12)
    if bias:
        x = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float32)], axis=1)
    return np.ascontiguousarray(x, dtype=np.float32)


def topk_hint_coo(hint_matrix, *, top_k: int | None):
    """Return one COO-style view, optionally retaining only top-k entries per row."""
    if top_k is None or top_k <= 0:
        return hint_matrix.tocoo()

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    data: list[np.ndarray] = []
    indptr = hint_matrix.indptr
    indices = hint_matrix.indices
    values = hint_matrix.data
    for row_id in range(hint_matrix.shape[0]):
        start, end = int(indptr[row_id]), int(indptr[row_id + 1])
        if start == end:
            continue
        row_values = values[start:end]
        keep = min(int(top_k), row_values.shape[0])
        if keep == row_values.shape[0]:
            chosen = np.arange(row_values.shape[0])
        else:
            chosen = np.argpartition(row_values, -keep)[-keep:]
        rows.append(np.full(chosen.shape[0], row_id, dtype=np.int64))
        cols.append(indices[start:end][chosen].astype(np.int64, copy=False))
        data.append(row_values[chosen].astype(np.float32, copy=False))

    if not rows:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(data)


def build_prior_statistics(
    x: np.ndarray,
    hint_matrix,
    *,
    n_arms: int,
    prior_top_k: int | None,
    prior_mode: str,
    ridge: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coo = topk_hint_coo(hint_matrix, top_k=prior_top_k)
    if hasattr(coo, "row"):
        rows = coo.row.astype(np.int64, copy=False)
        cols = coo.col.astype(np.int64, copy=False)
        values = coo.data.astype(np.float32, copy=False)
    else:
        rows, cols, values = coo

    n_features = int(x.shape[1])
    a = np.zeros((n_arms, n_features, n_features), dtype=np.float64)
    b = np.zeros((n_arms, n_features), dtype=np.float64)
    for arm_id in range(n_arms):
        mask = cols == arm_id
        if not np.any(mask):
            continue
        row_idx = rows[mask]
        hint_values = values[mask].astype(np.float64, copy=False)
        x_arm = x[row_idx].astype(np.float64, copy=False)
        if prior_mode == "probability":
            weights = np.ones_like(hint_values)
            rewards = hint_values
        elif prior_mode == "positive_weight":
            weights = hint_values
            rewards = np.ones_like(hint_values)
        else:
            raise ValueError(f"Unsupported prior_mode={prior_mode}")
        wx = x_arm * weights[:, None]
        a[arm_id] = x_arm.T @ wx
        b[arm_id] = x_arm.T @ (weights * rewards)

    eye = np.eye(n_features, dtype=np.float64)
    a += float(ridge) * eye[None, :, :]
    a_inv = np.linalg.inv(a)
    return a, a_inv, b


def replay_one_seed(
    *,
    seed: int,
    x: np.ndarray,
    labels: np.ndarray,
    a: np.ndarray,
    a_inv: np.ndarray,
    b: np.ndarray,
    alpha: float,
    output_dir: Path,
    max_rounds: int | None,
    shuffle: bool,
    covariance: str,
    write_rounds: bool,
) -> ReplayResult:
    n_arms = int(a.shape[0])
    indices = make_indices(len(labels), seed=seed, max_rounds=max_rounds, shuffle=shuffle)
    a = a.copy()
    a_inv = a_inv.copy()
    b = b.copy()
    theta = np.einsum("aij,aj->ai", a_inv, b)
    diag_inv = np.diagonal(a_inv, axis1=1, axis2=2).copy() if covariance == "diagonal" else None

    rewards_path = output_dir / f"rewards_jump_adapted_seed{seed}.csv"
    reward_rows: list[dict] = []
    total_reward = 0.0
    fieldnames = [
        "round",
        "sample_id",
        "action",
        "label",
        "reward",
        "cumulative_reward",
        "cumulative_average_reward",
        "regret",
    ]

    def flush_rows() -> None:
        nonlocal reward_rows
        if not write_rounds or not reward_rows:
            return
        exists = rewards_path.exists()
        with rewards_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            writer.writerows(reward_rows)
        reward_rows = []

    if write_rounds and rewards_path.exists():
        rewards_path.unlink()

    for round_no, sample_id in enumerate(indices.tolist(), start=1):
        context = x[sample_id].astype(np.float64, copy=False)
        scores = theta @ context
        if alpha != 0.0:
            if covariance == "diagonal":
                assert diag_inv is not None
                variance = diag_inv @ (context * context)
            else:
                variance = np.einsum("i,aij,j->a", context, a_inv, context)
            scores = scores + float(alpha) * np.sqrt(np.maximum(variance, 0.0))

        action = int(np.argmax(scores))
        label = int(labels[sample_id])
        reward = 1.0 if action == label else 0.0
        total_reward += reward

        # Online LinUCB update for the actually selected arm.
        a[action] += np.outer(context, context)
        b[action] += reward * context
        inv = a_inv[action]
        denom = 1.0 + context.dot(inv).dot(context)
        a_inv[action] = inv - np.outer(inv.dot(context), context.dot(inv)) / denom
        theta[action] = a_inv[action].dot(b[action])
        if diag_inv is not None:
            diag_inv[action] = np.diag(a_inv[action])

        if write_rounds:
            reward_rows.append(
                {
                    "round": round_no,
                    "sample_id": sample_id,
                    "action": action,
                    "label": label,
                    "reward": reward,
                    "cumulative_reward": total_reward,
                    "cumulative_average_reward": total_reward / round_no,
                    "regret": round_no - total_reward,
                }
            )
            if len(reward_rows) >= 10000:
                flush_rows()

    flush_rows()
    rounds = int(indices.shape[0])
    return ReplayResult(
        seed=seed,
        rounds=rounds,
        cumulative_reward=total_reward,
        final_cumulative_average_reward=total_reward / max(rounds, 1),
        regret=rounds - total_reward,
        rewards_path=str(rewards_path) if write_rounds else "",
    )


def write_summary(output_dir: Path, rows: list[ReplayResult], config: dict) -> dict:
    summary_rows = []
    timestamp = datetime.now().isoformat(timespec="seconds")
    for row in rows:
        summary_rows.append(
            {
                "run_id": f"jump_adapted_seed{row.seed}",
                "timestamp": timestamp,
                "method": "jump_adapted",
                "seed": row.seed,
                "rounds": row.rounds,
                "cumulative_reward": row.cumulative_reward,
                "final_cumulative_average_reward": row.final_cumulative_average_reward,
                "final_hit_rate": row.final_cumulative_average_reward,
                "regret": row.regret,
                "rewards_path": row.rewards_path,
            }
        )
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    rewards = np.asarray([row.final_cumulative_average_reward for row in rows], dtype=np.float64)
    regrets = np.asarray([row.regret for row in rows], dtype=np.float64)
    table = {
        "method": "jump_adapted",
        "runs": len(rows),
        "final_cumulative_average_reward_mean": float(np.mean(rewards)),
        "final_cumulative_average_reward_std": float(np.std(rewards)),
        "final_cumulative_average_reward_stderr": float(np.std(rewards) / np.sqrt(max(len(rows), 1))),
        "hit_rate_mean": float(np.mean(rewards)),
        "hit_rate_std": float(np.std(rewards)),
        "hit_rate_stderr": float(np.std(rewards) / np.sqrt(max(len(rows), 1))),
        "regret_mean": float(np.mean(regrets)),
        "regret_std": float(np.std(regrets)),
    }
    with (output_dir / "final_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table.keys()))
        writer.writeheader()
        writer.writerow(table)
    payload = {"config": config, "runs": summary_rows, "table": table}
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return table


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Jump-style LLM-initialized LinUCB baseline on OneShotWikiLinks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path("../data/mydataset.5000.pickle.gz"),
    )
    parser.add_argument(
        "--hint-distribution",
        type=Path,
        default=Path("llm_hint/hint_distributions.npz"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/oneshotwikilinks_jump"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--feature-dim", type=int, default=16)
    parser.add_argument("--projection-seed", type=int, default=20240513)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--no-bias", action="store_true")
    parser.add_argument("--prior-top-k", type=int, default=1)
    parser.add_argument("--prior-mode", choices=["positive_weight", "probability"], default="positive_weight")
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--covariance", choices=["full", "diagonal"], default="diagonal")
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--write-rounds", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from scipy import sparse
    except ImportError as exc:
        raise RuntimeError("scipy is required to load the sparse hint distribution") from exc

    dataset = load_pickled_dataset(args.dataset_path)
    raw_x = to_numpy(dataset.Xs, dtype=np.float32)
    labels = to_numpy(dataset.ys, dtype=np.int64)
    n_arms = len(dataset.labelfeats)
    if int(labels.max()) >= n_arms:
        raise ValueError(f"Label id {int(labels.max())} exceeds n_arms={n_arms}")

    x = project_features(
        raw_x,
        feature_dim=args.feature_dim,
        seed=args.projection_seed,
        normalize=not args.no_normalize,
        bias=not args.no_bias,
    )
    hint_matrix = sparse.load_npz(args.hint_distribution).tocsr()
    if hint_matrix.shape[0] != x.shape[0]:
        raise ValueError(f"Hint rows {hint_matrix.shape[0]} != dataset rows {x.shape[0]}")
    if hint_matrix.shape[1] != n_arms:
        raise ValueError(f"Hint labels {hint_matrix.shape[1]} != dataset labels {n_arms}")

    a, a_inv, b = build_prior_statistics(
        x,
        hint_matrix,
        n_arms=n_arms,
        prior_top_k=args.prior_top_k,
        prior_mode=args.prior_mode,
        ridge=args.ridge,
    )

    results = []
    for seed in args.seeds:
        result = replay_one_seed(
            seed=int(seed),
            x=x,
            labels=labels,
            a=a,
            a_inv=a_inv,
            b=b,
            alpha=args.alpha,
            output_dir=args.output_dir,
            max_rounds=args.max_rounds,
            shuffle=not args.no_shuffle,
            covariance=args.covariance,
            write_rounds=args.write_rounds,
        )
        results.append(result)
        print(
            json.dumps(
                {
                    "seed": result.seed,
                    "rounds": result.rounds,
                    "final_cumulative_average_reward": result.final_cumulative_average_reward,
                    "regret": result.regret,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    config = vars(args).copy()
    config["dataset_path"] = str(args.dataset_path)
    config["hint_distribution"] = str(args.hint_distribution)
    config["output_dir"] = str(args.output_dir)
    table = write_summary(args.output_dir, results, config)
    print(json.dumps(table, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
