from __future__ import annotations

import gzip
import os
import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


class PickledMyDataset(torch.utils.data.Dataset):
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
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def load_pickled_dataset(path: str | os.PathLike) -> PickledMyDataset:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        dataset = _DatasetUnpickler(handle).load()
    required = ["Xs", "ys", "labelfeats", "pre_texts", "post_texts", "text_entities"]
    missing = [name for name in required if not hasattr(dataset, name)]
    if missing:
        raise ValueError(f"Dataset at {path} is missing required fields: {missing}")
    return dataset


def label_embeddings(dataset) -> torch.Tensor:
    by_id = {int(label_id): emb for label_id, emb in dataset.labelfeats.values()}
    return torch.stack(
        [torch.as_tensor(by_id[i], dtype=torch.float32) for i in range(len(by_id))]
    )


def label_names(dataset) -> List[str]:
    by_id = {int(label_id): name for name, (label_id, _) in dataset.labelfeats.items()}
    return [by_id[i].replace("_", " ") for i in range(len(by_id))]


def context_text(pre: str, post: str) -> str:
    return f"{pre} ____ {post}".strip()


class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices: Optional[Sequence[int]] = None):
        self.dataset = dataset
        self.indices = list(indices) if indices is not None else list(range(len(dataset)))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        idx = int(self.indices[position])
        X, y, pre, post, entity = self.dataset[idx]
        return (
            idx,
            torch.as_tensor(X, dtype=torch.float32),
            int(y),
            str(pre),
            str(post),
            str(entity),
        )


def make_indices(
    dataset_size: int,
    *,
    max_samples: Optional[int],
    seed: int,
    shuffle: bool,
) -> List[int]:
    indices = list(range(dataset_size))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(indices)
    if max_samples is not None:
        indices = indices[: int(max_samples)]
    return indices


@dataclass
class SyntheticDataset(torch.utils.data.Dataset):
    Xs: torch.Tensor
    ys: torch.Tensor
    labelfeats: Dict[str, Tuple[int, np.ndarray]]
    pre_texts: List[str]
    post_texts: List[str]
    text_entities: List[str]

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


@dataclass
class WikilinksDataset(torch.utils.data.Dataset):
    Xs: torch.Tensor
    ys: torch.Tensor
    labelfeats: Dict[str, Tuple[int, np.ndarray]]
    pre_texts: List[str]
    post_texts: List[str]
    text_entities: List[str]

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


def make_synthetic_dataset(
    *,
    num_samples: int = 256,
    num_labels: int = 32,
    context_dim: int = 64,
    label_dim: int = 32,
    seed: int = 0,
) -> SyntheticDataset:
    rng = np.random.default_rng(seed)
    label_emb = rng.normal(size=(num_labels, label_dim)).astype("float32")
    label_emb /= np.linalg.norm(label_emb, axis=1, keepdims=True) + 1e-12
    bridge = rng.normal(size=(label_dim, context_dim)).astype("float32")
    ys = rng.integers(0, num_labels, size=num_samples, dtype=np.int64)
    X = label_emb[ys] @ bridge + 0.25 * rng.normal(size=(num_samples, context_dim))
    X = X.astype("float32")
    labelfeats = {
        f"label_{i}": (i, label_emb[i].astype("float32")) for i in range(num_labels)
    }
    pre_texts = [f"synthetic context {i} before" for i in range(num_samples)]
    post_texts = [f"after label {int(ys[i])}" for i in range(num_samples)]
    text_entities = [f"label {int(y)}" for y in ys]
    return SyntheticDataset(
        Xs=torch.from_numpy(X),
        ys=torch.from_numpy(ys),
        labelfeats=labelfeats,
        pre_texts=pre_texts,
        post_texts=post_texts,
        text_entities=text_entities,
    )


def load_dataset_or_synthetic(
    dataset_path: str,
    *,
    synthetic: bool = False,
    seed: int = 0,
    synthetic_samples: int = 256,
    synthetic_labels: int = 32,
) -> torch.utils.data.Dataset:
    if synthetic or dataset_path == "synthetic":
        return make_synthetic_dataset(
            num_samples=synthetic_samples,
            num_labels=synthetic_labels,
            seed=seed,
        )
    return load_pickled_dataset(dataset_path)
