from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch


def load_sparse_hint_matrix(path: str | Path):
    try:
        from scipy import sparse
    except ImportError as exc:
        raise RuntimeError("scipy is required to load sparse hint distributions") from exc
    return sparse.load_npz(path).tocsr()


def sparse_rows_to_dense(
    matrix,
    sample_ids: Sequence[int],
    *,
    num_labels: int,
    device: torch.device,
) -> torch.Tensor:
    rows = matrix[list(map(int, sample_ids))]
    dense = rows.toarray().astype("float32", copy=False)
    if dense.shape[1] != num_labels:
        raise ValueError(
            f"Hint matrix has {dense.shape[1]} labels, but dataset has {num_labels}"
        )
    return torch.from_numpy(dense).to(device)


def hint_prior_from_distribution(
    z: torch.Tensor,
    *,
    epsilon_prior: float,
    fallback_zero: bool = True,
) -> torch.Tensor:
    if z.numel() == 0:
        return z
    prior = torch.log(z.clamp_min(float(epsilon_prior)))
    if fallback_zero:
        unavailable = z.sum(dim=1, keepdim=True) <= 0
        prior = torch.where(unavailable, torch.zeros_like(prior), prior)
    return prior


def oracle_distribution(ys: torch.Tensor, num_labels: int) -> torch.Tensor:
    z = torch.zeros((ys.shape[0], num_labels), device=ys.device)
    z.scatter_(1, ys.reshape(-1, 1), 1.0)
    return z


def read_jsonl(path: str | Path) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_keyword_jsonl(path: str | Path) -> Dict[int, dict]:
    return {int(row["sample_id"]): row for row in read_jsonl(path)}


def top_indices_from_sparse_row(row, m: int) -> List[int]:
    if row.nnz == 0:
        return []
    order = np.argsort(row.data)[::-1]
    return [int(row.indices[i]) for i in order[:m]]


def compute_hint_quality_rows(matrix, labels: Sequence[int], sample_ids: Sequence[int]):
    rows = []
    for sample_id, label in zip(sample_ids, labels):
        row = matrix[int(sample_id)]
        top = top_indices_from_sparse_row(row, 10)
        values = {int(col): float(val) for col, val in zip(row.indices, row.data)}
        hit_at = {m: int(int(label) in top[:m]) for m in (1, 5, 10)}
        rows.append(
            {
                "sample_id": int(sample_id),
                "label": int(label),
                "precision@1": hit_at[1] / 1,
                "precision@5": hit_at[5] / 5,
                "precision@10": hit_at[10] / 10,
                "recall@1": float(hit_at[1]),
                "recall@5": float(hit_at[5]),
                "recall@10": float(hit_at[10]),
                "expected_reward": values.get(int(label), 0.0),
                "sparsity": int(row.nnz),
            }
        )
    return rows


def write_csv(path: str | Path, rows: Sequence[dict]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
