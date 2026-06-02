from __future__ import annotations

import argparse
import csv
import gzip
import json
import pickle
import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch


METHOD_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = METHOD_ROOT if (METHOD_ROOT / "data").exists() else METHOD_ROOT.parent
DEFAULT_DATASET = DATA_ROOT / "data/mydataset.50.pickle.gz"
DEFAULT_RESULTS = METHOD_ROOT / "results"
DEFAULT_HINT_DIR = METHOD_ROOT / "llm_hint"


class PickledWikiDataset(torch.utils.data.Dataset):
    """Compatibility target for pickles created from notebook-local MyDataset."""

    def __len__(self) -> int:
        return int(self.Xs.shape[0])

    def __getitem__(self, index: int):
        return self.Xs[index], self.text_contents[index], self.ys[index]


class _DatasetUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if name == "MyDataset":
            return PickledWikiDataset
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def load_dataset(path: str | Path = DEFAULT_DATASET):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        dataset = _DatasetUnpickler(handle).load()
    required = ["Xs", "ys", "text_contents", "labelfeats"]
    missing = [name for name in required if not hasattr(dataset, name)]
    if missing:
        raise ValueError(f"Dataset at {path} is missing required fields: {missing}")
    return dataset


def to_numpy(value, dtype=np.float32) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def label_names(dataset) -> list[str]:
    by_id = {int(label_id): name for name, (label_id, _) in dataset.labelfeats.items()}
    return [by_id[i].replace("_", " ") for i in range(len(by_id))]


def label_embeddings(dataset) -> torch.Tensor:
    by_id = {int(label_id): emb for _, (label_id, emb) in dataset.labelfeats.items()}
    return torch.stack(
        [torch.as_tensor(by_id[i], dtype=torch.float32) for i in range(len(by_id))]
    )


def positive_labels(dataset) -> list[tuple[int, ...]]:
    return [tuple(int(v) for v in labels if int(v) >= 0) for labels in dataset.ys]


def _take_rows(value, rows: Sequence[int]):
    if hasattr(value, "__getitem__") and not isinstance(value, list):
        try:
            return value[list(map(int, rows))]
        except Exception:
            pass
    return [value[int(row)] for row in rows]


class FilteredWikiDatasetView(torch.utils.data.Dataset):
    """Compact dataset view with filtered labels remapped to a contiguous action space."""

    def __init__(
        self,
        dataset,
        *,
        dropped_label_ids: Sequence[int],
        drop_empty_filtered_labels: bool,
    ):
        self.raw_dataset = dataset
        self.raw_num_samples = len(dataset)
        self.raw_num_labels = len(dataset.labelfeats)
        self.dropped_label_ids = tuple(sorted(map(int, dropped_label_ids)))
        self.drop_empty_filtered_labels = bool(drop_empty_filtered_labels)

        dropped = set(self.dropped_label_ids)
        self.filtered_label_ids = tuple(
            label_id for label_id in range(self.raw_num_labels) if label_id not in dropped
        )
        if not self.filtered_label_ids:
            raise ValueError("All labels were filtered")
        self.raw_to_filtered_label_id = {
            raw_id: filtered_id for filtered_id, raw_id in enumerate(self.filtered_label_ids)
        }
        self.filtered_to_raw_label_id = {v: k for k, v in self.raw_to_filtered_label_id.items()}
        self.labelfeats = {}
        for name, (raw_label_id, embedding) in dataset.labelfeats.items():
            raw_label_id = int(raw_label_id)
            if raw_label_id in self.raw_to_filtered_label_id:
                self.labelfeats[name] = (self.raw_to_filtered_label_id[raw_label_id], embedding)

        raw_sample_ids: list[int] = []
        filtered_ys: list[tuple[int, ...]] = []
        for raw_sample_id, labels in enumerate(dataset.ys):
            mapped = tuple(
                self.raw_to_filtered_label_id[int(label_id)]
                for label_id in labels
                if int(label_id) >= 0 and int(label_id) in self.raw_to_filtered_label_id
            )
            if self.drop_empty_filtered_labels and not mapped:
                continue
            raw_sample_ids.append(int(raw_sample_id))
            filtered_ys.append(mapped)
        self.raw_sample_ids = tuple(raw_sample_ids)
        self.ys = filtered_ys
        self.Xs = _take_rows(dataset.Xs, self.raw_sample_ids)
        self.text_contents = [str(dataset.text_contents[int(row)]) for row in self.raw_sample_ids]

    def __len__(self) -> int:
        return len(self.raw_sample_ids)

    def __getitem__(self, index: int):
        index = int(index)
        return self.Xs[index], self.text_contents[index], self.ys[index]

    def raw_sample_id(self, index: int) -> int:
        return int(self.raw_sample_ids[int(index)])


def filter_positive_values(labels: Sequence[int], dropped_label_ids: Sequence[int] | set[int]) -> tuple[int, ...]:
    dropped = set(map(int, dropped_label_ids))
    return tuple(int(v) for v in labels if int(v) >= 0 and int(v) not in dropped)


def filtered_positive_labels(dataset, dropped_label_ids: Sequence[int]) -> list[tuple[int, ...]]:
    return [filter_positive_values(labels, dropped_label_ids) for labels in dataset.ys]


def filter_indices_with_labels(dataset, indices: Sequence[int], dropped_label_ids: Sequence[int]) -> list[int]:
    if not dropped_label_ids:
        return list(map(int, indices))
    labels = filtered_positive_labels(dataset, dropped_label_ids)
    return [int(sample_id) for sample_id in indices if labels[int(sample_id)]]


def _split_csv_values(value: str | Sequence[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_values = value.replace(";", ",").split(",")
    else:
        raw_values = []
        for item in value:
            raw_values.extend(str(item).replace(";", ",").split(","))
    return [item.strip() for item in raw_values if item.strip()]


def _label_key(value: str) -> str:
    return value.replace("_", " ").strip().casefold()


def resolve_dropped_label_ids(dataset, *, names: str | Sequence[str] | None, ids: str | Sequence[str] | None) -> tuple[int, ...]:
    dropped: set[int] = set()
    if ids:
        for raw_id in _split_csv_values(ids):
            dropped.add(int(raw_id))
    if names:
        by_name = {_label_key(name): int(label_id) for name, (label_id, _) in dataset.labelfeats.items()}
        missing = []
        for raw_name in _split_csv_values(names):
            label_id = by_name.get(_label_key(raw_name))
            if label_id is None:
                missing.append(raw_name)
            else:
                dropped.add(label_id)
        if missing:
            raise ValueError(f"Unknown label names for filtering: {missing}")
    n_labels = len(dataset.labelfeats)
    bad = sorted(label_id for label_id in dropped if label_id < 0 or label_id >= n_labels)
    if bad:
        raise ValueError(f"Filtered label ids out of range 0..{n_labels - 1}: {bad}")
    return tuple(sorted(dropped))


def dropped_label_summary(dataset, dropped_label_ids: Sequence[int]) -> str:
    if not dropped_label_ids:
        return ""
    names = label_names(dataset)
    return ";".join(f"{label_id}:{names[int(label_id)]}" for label_id in dropped_label_ids)


def apply_label_filter(
    dataset,
    *,
    drop_label_names: str | Sequence[str] | None = "",
    drop_label_ids: str | Sequence[str] | None = "",
    drop_empty_filtered_labels: bool = False,
):
    dropped_label_ids = resolve_dropped_label_ids(
        dataset,
        names=drop_label_names,
        ids=drop_label_ids,
    )
    if not dropped_label_ids and not drop_empty_filtered_labels:
        return dataset
    return FilteredWikiDatasetView(
        dataset,
        dropped_label_ids=dropped_label_ids,
        drop_empty_filtered_labels=drop_empty_filtered_labels,
    )


def load_dataset_for_args(args: argparse.Namespace):
    dataset = load_dataset(args.dataset_path)
    return apply_label_filter(
        dataset,
        drop_label_names=getattr(args, "drop_label_names", ""),
        drop_label_ids=getattr(args, "drop_label_ids", ""),
        drop_empty_filtered_labels=getattr(args, "drop_empty_filtered_labels", False),
    )


def dataset_raw_sample_id(dataset, sample_id: int) -> int:
    if hasattr(dataset, "raw_sample_id"):
        return int(dataset.raw_sample_id(int(sample_id)))
    return int(sample_id)


def filter_summary_fields(dataset) -> dict:
    dropped_label_ids = tuple(map(int, getattr(dataset, "dropped_label_ids", ())))
    return {
        "dropped_label_ids": " ".join(map(str, dropped_label_ids)),
        "dropped_labels": dropped_label_summary(
            getattr(dataset, "raw_dataset", dataset),
            dropped_label_ids,
        ),
        "drop_empty_filtered_labels": bool(getattr(dataset, "drop_empty_filtered_labels", False)),
        "raw_num_samples": int(getattr(dataset, "raw_num_samples", len(dataset))),
        "filtered_num_samples": int(len(dataset)),
        "raw_num_labels": int(getattr(dataset, "raw_num_labels", len(dataset.labelfeats))),
        "filtered_num_labels": int(len(dataset.labelfeats)),
    }


def make_action_mask(num_labels: int, dropped_label_ids: Sequence[int], *, device: torch.device) -> torch.Tensor:
    mask = torch.ones(int(num_labels), dtype=torch.bool, device=device)
    if dropped_label_ids:
        mask[torch.tensor(list(map(int, dropped_label_ids)), dtype=torch.long, device=device)] = False
    return mask


def mask_action_scores(scores: torch.Tensor, action_mask: torch.Tensor | None) -> torch.Tensor:
    if action_mask is None or bool(action_mask.all().item()):
        return scores
    mask = action_mask
    while mask.dim() < scores.dim():
        mask = mask.unsqueeze(0)
    return scores.masked_fill(~mask, torch.finfo(scores.dtype).min)


def mask_hint_dense(hint: torch.Tensor, action_mask: torch.Tensor | None) -> torch.Tensor:
    if action_mask is None or bool(action_mask.all().item()):
        return hint
    return hint * action_mask.to(dtype=hint.dtype).reshape(1, -1)


def replace_masked_actions(actions: torch.Tensor, scores: torch.Tensor, action_mask: torch.Tensor | None) -> torch.Tensor:
    if action_mask is None or bool(action_mask.all().item()):
        return actions
    valid = action_mask[actions]
    fallback = torch.argmax(mask_action_scores(scores, action_mask), dim=1)
    return torch.where(valid, actions, fallback)


def reward_for_action(action: int, labels: Sequence[int]) -> float:
    return 1.0 if int(action) in set(map(int, labels)) else 0.0


def make_indices(n: int, *, seed: int, max_rounds: Optional[int], shuffle: bool) -> list[int]:
    indices = list(range(int(n)))
    if shuffle:
        random.Random(int(seed)).shuffle(indices)
    if max_rounds is not None:
        indices = indices[: int(max_rounds)]
    return indices


class IndexedWikiDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset,
        indices: Sequence[int],
        *,
        dropped_label_ids: Sequence[int] | None = None,
        drop_empty_filtered_labels: bool = False,
    ):
        self.dataset = dataset
        self.dropped_label_ids = set(map(int, dropped_label_ids or ()))
        self.indices = list(map(int, indices))
        if drop_empty_filtered_labels and self.dropped_label_ids:
            self.indices = [
                sample_id
                for sample_id in self.indices
                if self._filtered_labels(self.dataset[sample_id][2])
            ]

    def _filtered_labels(self, labels) -> list[int]:
        if hasattr(self.dataset, "raw_dataset"):
            return [int(v) for v in labels if int(v) >= 0]
        return [
            int(v)
            for v in labels
            if int(v) >= 0 and int(v) not in self.dropped_label_ids
        ]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        dataset_sample_id = self.indices[position]
        x, text, labels = self.dataset[dataset_sample_id]
        return (
            dataset_raw_sample_id(self.dataset, dataset_sample_id),
            torch.as_tensor(x, dtype=torch.float32),
            str(text),
            self._filtered_labels(labels),
        )


def collate_wiki(batch):
    sample_ids, xs, texts, labels = zip(*batch)
    max_len = max([len(v) for v in labels] + [1])
    padded = torch.full((len(labels), max_len), -1, dtype=torch.long)
    for row, values in enumerate(labels):
        if values:
            padded[row, : len(values)] = torch.tensor(values, dtype=torch.long)
    return (
        torch.tensor(sample_ids, dtype=torch.long),
        torch.stack(xs),
        list(texts),
        padded,
    )


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(value: str) -> torch.device:
    return torch.device(value if value != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))


def safe_name(value: float | int | str) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def build_actions(dataset, *, device: torch.device, rank: Optional[int]) -> torch.Tensor:
    actions = label_embeddings(dataset).to(device)
    if rank is not None and 0 < int(rank) < actions.shape[1]:
        with torch.no_grad():
            u, s, _ = torch.linalg.svd(actions, full_matrices=False)
            actions = u[:, : int(rank)] @ torch.diag(s[: int(rank)])
    return actions.contiguous()


def reward_tensor(sample: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    valid = ys >= 0
    hits = (ys == sample.reshape(-1, 1)) & valid
    return hits.any(dim=1).float().unsqueeze(1)


def sparse_rows_to_dense(matrix, sample_ids: Sequence[int], *, num_labels: int, device: torch.device) -> torch.Tensor:
    rows = matrix[list(map(int, sample_ids))]
    dense = rows.toarray().astype("float32", copy=False)
    if dense.shape[1] != num_labels:
        raise ValueError(f"Hint cols {dense.shape[1]} != num_labels {num_labels}")
    return torch.from_numpy(dense).to(device)


def load_hint_matrix_for_dataset(path: Path, dataset):
    expected_shape = (
        int(getattr(dataset, "raw_num_samples", len(dataset))),
        int(getattr(dataset, "raw_num_labels", len(dataset.labelfeats))),
    )
    matrix = load_hint_matrix(path, expected_shape=expected_shape)
    filtered_label_ids = getattr(dataset, "filtered_label_ids", None)
    if filtered_label_ids is not None:
        matrix = matrix[:, list(map(int, filtered_label_ids))].tocsr()
    return matrix


def add_hint_prior(
    scores: torch.Tensor,
    hint: torch.Tensor,
    *,
    lambda_hint: float,
    epsilon_prior: float,
) -> torch.Tensor:
    prior = torch.log(hint.clamp_min(float(epsilon_prior)))
    unavailable = hint.sum(dim=1, keepdim=True) <= 0
    prior = torch.where(unavailable, torch.zeros_like(prior), prior)
    return scores + float(lambda_hint) * prior


def hint_top1_action(
    row,
    *,
    num_labels: int,
    rng: np.random.Generator,
    dropped_label_ids: Sequence[int] | None = None,
) -> int:
    dropped = set(map(int, dropped_label_ids or ()))
    valid_labels = None
    if dropped:
        valid_labels = np.asarray([i for i in range(num_labels) if i not in dropped], dtype=np.int64)
        if valid_labels.size == 0:
            raise ValueError("All labels were filtered")
    if row.nnz > 0 and float(row.data.sum()) > 0:
        indices = row.indices
        data = row.data
        if dropped:
            keep = np.asarray([int(idx) not in dropped for idx in indices], dtype=bool)
            indices = indices[keep]
            data = data[keep]
        if indices.size:
            return int(indices[int(np.argmax(data))])
    if valid_labels is not None:
        return int(valid_labels[int(rng.integers(0, valid_labels.size))])
    return int(rng.integers(0, num_labels))


def load_hint_matrix(path: Path, *, expected_shape: tuple[int, int] | None = None):
    from scipy import sparse

    matrix = sparse.load_npz(path).tocsr()
    if expected_shape is not None and matrix.shape != expected_shape:
        raise ValueError(f"bad hint shape {matrix.shape}; expected {expected_shape}")
    return matrix


def write_reward_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No reward rows to write")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def update_summary(path: Path, row: dict) -> None:
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = read_csv(path)
        rows = [old for old in rows if old.get("run_id") != row["run_id"]]
        rows.append({key: str(value) for key, value in row.items()})
        write_csv(path, rows)
        fcntl.flock(lock, fcntl.LOCK_UN)


@dataclass
class RewardTracker:
    method: str
    seed: int
    started_at: float = field(default_factory=time.time)
    rows: list[dict] = field(default_factory=list)
    total_reward: float = 0.0
    oracle_total: float = 0.0
    round_no: int = 0

    def add_one(
        self,
        *,
        sample_id: int,
        action: int,
        labels: Sequence[int],
        reward: float,
        loss: float = 0.0,
    ) -> None:
        positives = [int(v) for v in labels if int(v) >= 0]
        self.round_no += 1
        self.total_reward += float(reward)
        self.oracle_total += 1.0 if positives else 0.0
        self.rows.append(
            {
                "round": self.round_no,
                "sample_id": int(sample_id),
                "action": int(action),
                "labels": " ".join(map(str, positives)),
                "reward": float(reward),
                "cumulative_reward": self.total_reward,
                "oracle_cumulative_reward": self.oracle_total,
                "cumulative_average_reward": self.total_reward / self.round_no,
                "regret": self.oracle_total - self.total_reward,
                "loss": float(loss),
            }
        )

    def add_torch_batch(
        self,
        *,
        sample_ids: Sequence[int],
        actions: torch.Tensor,
        ys: torch.Tensor,
        rewards: torch.Tensor,
        loss: float = 0.0,
    ) -> None:
        action_values = actions.detach().cpu().tolist()
        label_values = ys.detach().cpu().tolist()
        reward_values = rewards.reshape(-1).detach().cpu().tolist()
        for sample_id, action, labels, reward in zip(sample_ids, action_values, label_values, reward_values):
            self.add_one(
                sample_id=int(sample_id),
                action=int(action),
                labels=labels,
                reward=float(reward),
                loss=loss,
            )

    def finish(
        self,
        *,
        output_dir: Path,
        run_id: str,
        extra_summary: dict | None = None,
    ) -> dict:
        if not self.rows:
            raise ValueError("No rounds were executed")
        rewards_path = Path(output_dir) / "rewards" / f"rewards_{run_id}.csv"
        write_reward_csv(rewards_path, self.rows)
        summary = {
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "dataset": "Wiki10-642",
            "method": self.method,
            "seed": self.seed,
            "rounds": self.round_no,
            "cumulative_reward": self.total_reward,
            "oracle_cumulative_reward": self.oracle_total,
            "final_cumulative_average_reward": self.total_reward / self.round_no,
            "final_hit_rate": self.total_reward / self.round_no,
            "regret": self.oracle_total - self.total_reward,
            "elapsed_seconds": time.time() - self.started_at,
            "rewards_path": str(rewards_path),
        }
        if extra_summary:
            summary.update(extra_summary)
        update_summary(Path(output_dir) / "summary.csv", summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return summary


def add_common_run_args(parser: argparse.ArgumentParser, *, default_output: Path | None = None) -> None:
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--hint-distribution", type=Path, default=DEFAULT_HINT_DIR / "hint_distributions.npz")
    parser.add_argument("--output-dir", type=Path, default=default_output or DEFAULT_RESULTS / "main")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--drop-label-names", default="")
    parser.add_argument("--drop-label-ids", default="")
    parser.add_argument("--drop-empty-filtered-labels", action="store_true")
