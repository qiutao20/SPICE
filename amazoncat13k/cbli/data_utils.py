from __future__ import annotations

import gzip
import pickle
from pathlib import Path

import numpy as np


class PickledMyDataset:
    """Compatibility target for pickles created from __main__.MyDataset."""

    def __len__(self) -> int:
        return int(self.Xs.shape[0])

    def __getitem__(self, index: int):
        return self.Xs[index], self.ys[index]


class _DatasetUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "__main__" and name == "MyDataset":
            return PickledMyDataset
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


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
