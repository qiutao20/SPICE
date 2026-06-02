from __future__ import annotations

import csv
import gzip
import json
import math
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

import yaml


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Sample:
    sample_id: int
    uid: str
    title: str
    content: str
    labels: tuple[int, ...]

    @property
    def context(self) -> str:
        title = self.title.strip()
        content = self.content.strip()
        if title and content:
            return f"{title}\n{content}"
        return title or content


def load_config(path: str | os.PathLike = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_labels(path: str | os.PathLike) -> list[str]:
    labels: list[str] = []
    with open(path, "r", encoding="ISO-8859-1") as handle:
        for line in handle:
            labels.append(line.strip())
    return labels


def iter_raw_samples(path: str | os.PathLike, *, offset: int = 0, limit: int | None = None) -> Iterator[Sample]:
    seen = 0
    yielded = 0
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if seen < offset:
                seen += 1
                continue
            if limit is not None and yielded >= limit:
                break
            item = json.loads(line)
            labels = tuple(int(x) for x in item["target_ind"])
            yield Sample(
                sample_id=seen,
                uid=str(item.get("uid", seen)),
                title=str(item.get("title", "")),
                content=str(item.get("content", "")),
                labels=labels,
            )
            seen += 1
            yielded += 1


def write_samples_jsonl(samples: Iterable[Sample], path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(
                json.dumps(
                    {
                        "sample_id": sample.sample_id,
                        "uid": sample.uid,
                        "title": sample.title,
                        "content": sample.content,
                        "labels": list(sample.labels),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def load_samples_jsonl(path: str | os.PathLike, *, limit: int | None = None) -> list[Sample]:
    samples: list[Sample] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if limit is not None and len(samples) >= limit:
                break
            item = json.loads(line)
            samples.append(
                Sample(
                    sample_id=int(item["sample_id"]),
                    uid=str(item.get("uid", item["sample_id"])),
                    title=str(item.get("title", "")),
                    content=str(item.get("content", "")),
                    labels=tuple(int(x) for x in item["labels"]),
                )
            )
    return samples


def ensure_online_samples(config: dict, path: str | os.PathLike, *, limit: int | None = None) -> list[Sample]:
    target = Path(path)
    if target.exists():
        samples = load_samples_jsonl(target, limit=limit)
        if limit is None or len(samples) >= limit:
            return samples[:limit] if limit is not None else samples

    num_rounds = int(limit or config["samples"]["num_rounds"])
    offset = int(config["samples"].get("offset", 0))
    samples = list(iter_raw_samples(config["paths"]["train_json"], offset=offset, limit=num_rounds))
    write_samples_jsonl(samples, target)
    return samples


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def versioned_path(path: str | os.PathLike, stamp: str | None = None) -> Path:
    fixed = Path(path)
    stamp = stamp or timestamp()
    return fixed.with_name(f"{fixed.stem}_{stamp}{fixed.suffix}")


def copy_to_versioned(path: str | os.PathLike, stamp: str | None = None) -> Path:
    fixed = Path(path)
    out = versioned_path(fixed, stamp)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fixed, out)
    return out


def append_manifest(path: str | os.PathLike, *, kind: str, note: str = "") -> None:
    manifest = ROOT / "MANIFEST.md"
    rel = os.path.relpath(path, ROOT)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if not manifest.exists():
        manifest.write_text("# Output Manifest\n\n", encoding="utf-8")
    with open(manifest, "a", encoding="utf-8") as handle:
        handle.write(f"- {now} | {kind} | `{rel}`")
        if note:
            handle.write(f" | {note}")
        handle.write("\n")


def stable_softmax(logits):
    import numpy as np

    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits)
    probs = np.exp(shifted)
    total = probs.sum()
    if not math.isfinite(float(total)) or total <= 0:
        return np.ones_like(logits, dtype=np.float64) / len(logits)
    return probs / total


def sample_categorical(rng, probs) -> int:
    import numpy as np

    cdf = np.cumsum(probs)
    r = rng.random()
    return int(np.searchsorted(cdf, r, side="right"))


def normalize_keywords(keywords: Iterable[str], *, max_keywords: int = 10) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for keyword in keywords:
        keyword = re.sub(r"\s+", " ", str(keyword).strip())
        keyword = keyword.strip(" .,:;")
        if not keyword:
            continue
        key = keyword.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(keyword)
        if len(out) >= max_keywords:
            break
    return out


def write_csv(path: str | os.PathLike, rows: list[dict], fieldnames: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
