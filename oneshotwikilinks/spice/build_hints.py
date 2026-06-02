from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from data_utils import label_names, load_dataset_or_synthetic


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def unique_keywords(values: Iterable[object], max_keywords: int | None) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for value in values:
        text = str(value).strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if max_keywords is not None and len(out) >= max_keywords:
            break
    return out


def topk(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(int(k), scores.shape[0])
    if k == scores.shape[0]:
        idx = np.arange(scores.shape[0])
    else:
        idx = np.argpartition(scores, -k)[-k:]
    return idx[np.argsort(scores[idx])[::-1]]


def stable_softmax(scores: np.ndarray, tau: float) -> np.ndarray:
    scaled = scores.astype(np.float64) / float(tau)
    scaled -= scaled.max()
    probs = np.exp(scaled)
    probs /= probs.sum()
    return probs.astype(np.float32)


def write_quality(path: Path, matrix, labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["sample_id", "label", "precision@1", "precision@5", "precision@10", "recall@1", "recall@5", "recall@10", "expected_reward", "sparsity"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sample_id in range(matrix.shape[0]):
            row = matrix.getrow(sample_id)
            label = int(labels[sample_id])
            if row.nnz:
                order = np.argsort(row.data)[::-1]
                ranked = [int(row.indices[i]) for i in order[:10]]
                values = {int(c): float(v) for c, v in zip(row.indices, row.data)}
            else:
                ranked = []
                values = {}
            hit1 = int(label in ranked[:1])
            hit5 = int(label in ranked[:5])
            hit10 = int(label in ranked[:10])
            writer.writerow({
                "sample_id": sample_id,
                "label": label,
                "precision@1": hit1,
                "precision@5": hit5 / 5,
                "precision@10": hit10 / 10,
                "recall@1": float(hit1),
                "recall@5": float(hit5),
                "recall@10": float(hit10),
                "expected_reward": values.get(label, 0.0),
                "sparsity": int(row.nnz),
            })


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sparse distributions from generated LLM keyword hints")
    parser.add_argument("--dataset-path", default="../data/mydataset.5000.pickle.gz")
    parser.add_argument("--keywords", default="hints/llm_keywords.jsonl")
    parser.add_argument("--output", default="hints/hint_distributions.npz")
    parser.add_argument("--quality-output", default="hints/hint_quality.csv")
    parser.add_argument("--encoder", default="sentence-transformers/bert-base-nli-mean-tokens")
    parser.add_argument("--device", default=None)
    parser.add_argument("--allow-remote-encoder", action="store_true")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--max-keywords", type=int, default=None)
    parser.add_argument("--cache-size", type=int, default=100000)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    if args.tau <= 0:
        raise ValueError("--tau must be positive")

    from scipy import sparse
    from sentence_transformers import SentenceTransformer

    dataset = load_dataset_or_synthetic(args.dataset_path, synthetic=args.synthetic)
    labels = np.asarray(dataset.ys, dtype=np.int64)
    num_samples = len(dataset)

    model_kwargs = {}
    if args.device:
        model_kwargs["device"] = args.device
    if not args.allow_remote_encoder:
        model_kwargs["local_files_only"] = True
    encoder = SentenceTransformer(args.encoder, **model_kwargs)
    label_emb = encoder.encode(
        label_names(dataset), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False,
    ).astype(np.float32)
    num_labels = label_emb.shape[0]

    cache: Dict[str, np.ndarray] = {}
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    parse_success = 0
    rows_seen = 0
    rows_with_keywords = 0
    keyword_counts: List[int] = []
    start = time.time()

    for row in read_jsonl(Path(args.keywords)):
        sample_id = int(row["sample_id"])
        if sample_id < 0 or sample_id >= num_samples:
            continue
        keywords = unique_keywords(row.get("keywords", []), args.max_keywords)
        rows_seen += 1
        keyword_counts.append(len(keywords))
        rows_with_keywords += int(bool(keywords))
        parse_success += int(bool(row.get("parse_success", False)) and bool(keywords))
        if not keywords:
            continue
        missing = [kw for kw in keywords if kw not in cache]
        if args.cache_size > 0 and len(cache) + len(missing) > args.cache_size:
            cache.clear()
            missing = keywords
        if missing:
            encoded = encoder.encode(missing, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            for kw, emb in zip(missing, encoded):
                cache[kw] = emb
        kw_emb = np.stack([cache[kw] for kw in keywords]).astype(np.float32)
        sims = kw_emb @ label_emb.T
        accum: Dict[int, float] = {}
        for score_vec in sims:
            for label_id in topk(score_vec, args.top_k):
                lid = int(label_id)
                accum[lid] = accum.get(lid, 0.0) + float(score_vec[lid])
        active_cols = np.fromiter(accum.keys(), dtype=np.int64)
        active_scores = np.fromiter(accum.values(), dtype=np.float32)
        probs = stable_softmax(active_scores, args.tau)
        rows.extend([sample_id] * len(active_cols))
        cols.extend(active_cols.tolist())
        vals.extend(probs.tolist())
        if rows_seen % 1000 == 0:
            elapsed = max(time.time() - start, 1e-9)
            print(f"hint_distribution {rows_seen} keyword rows | rate={rows_seen / elapsed:.1f}/s", flush=True)

    matrix = sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
        shape=(num_samples, num_labels),
        dtype=np.float32,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output, matrix)
    write_quality(Path(args.quality_output), matrix, labels)

    meta = {
        "dataset_path": args.dataset_path,
        "keywords": args.keywords,
        "output": args.output,
        "quality_output": args.quality_output,
        "encoder": args.encoder,
        "top_k": args.top_k,
        "tau": args.tau,
        "max_keywords": args.max_keywords if args.max_keywords is not None else "",
        "num_samples": num_samples,
        "keyword_rows_seen": rows_seen,
        "num_samples_with_keywords": rows_with_keywords,
        "parse_success_rate": parse_success / max(rows_seen, 1),
        "average_keywords_per_row": float(np.mean(keyword_counts)) if keyword_counts else 0.0,
        "average_hint_sparsity": float(matrix.getnnz(axis=1).mean()) if matrix.nnz else 0.0,
        "elapsed_seconds": time.time() - start,
    }
    output.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
