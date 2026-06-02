from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common import append_manifest, ensure_online_samples, load_config, load_labels, normalize_keywords


def load_keywords(path: str | Path, *, max_keywords: int) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            rows[int(item["sample_id"])] = {
                "keywords": normalize_keywords(item.get("keywords", []), max_keywords=max_keywords),
                "parse_success": bool(item.get("parse_success", False)),
                "parse_method": item.get("parse_method", ""),
            }
    return rows


def model_cache_name(model_path: str) -> str:
    digest = hashlib.sha1(model_path.encode("utf-8")).hexdigest()[:10]
    return f"label_embeddings_{digest}.npy"


def encode_texts(model, texts: list[str], *, batch_size: int, normalize: bool = True) -> np.ndarray:
    return model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
        show_progress_bar=True,
    ).astype(np.float32)


def softmax_sparse(scores: dict[int, float], tau: float) -> tuple[list[int], list[float]]:
    if not scores:
        return [], []
    idx = np.array(list(scores.keys()), dtype=np.int32)
    vals = np.array([scores[int(i)] for i in idx], dtype=np.float64)
    scaled = vals / tau
    scaled -= scaled.max()
    probs = np.exp(scaled)
    probs /= probs.sum()
    return idx.tolist(), probs.astype(np.float32).tolist()


def quality_for_row(indices: np.ndarray, probs: np.ndarray, labels: set[int], k_total: int) -> dict[str, float]:
    out: dict[str, float] = {}
    if len(indices) == 0:
        for m in (1, 5, 10):
            out[f"precision_at_{m}"] = 0.0
            out[f"recall_at_{m}"] = 0.0
        out["expected_reward"] = len(labels) / float(k_total)
        out["hint_sparsity"] = 0
        return out

    order = np.argsort(-probs)
    sorted_idx = indices[order]
    for m in (1, 5, 10):
        top = sorted_idx[:m]
        hits = sum(1 for item in top if int(item) in labels)
        out[f"precision_at_{m}"] = hits / float(m)
        out[f"recall_at_{m}"] = hits / float(max(len(labels), 1))
    expected = 0.0
    for idx, prob in zip(indices, probs):
        if int(idx) in labels:
            expected += float(prob)
    out["expected_reward"] = expected
    out["hint_sparsity"] = len(indices)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--samples", default="../data/online_samples.jsonl")
    parser.add_argument("--keywords", default="llm_hint/llm_keywords.jsonl")
    parser.add_argument("--output", default="llm_hint/hint_distributions.npz")
    parser.add_argument("--quality-output", default="llm_hint/hint_quality.csv")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--max-keywords", type=int, default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force-label-cache", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    top_k = args.top_k or int(config["hint"]["top_k"])
    tau = args.tau or float(config["hint"]["tau"])
    max_keywords = args.max_keywords or int(config["hint"]["max_keywords"])
    embedding_model = args.embedding_model or config["paths"]["embedding_model"]
    limit = args.limit or int(config["samples"]["num_rounds"])

    from sentence_transformers import SentenceTransformer

    labels = load_labels(config["paths"]["labels"])
    samples = ensure_online_samples(config, args.samples, limit=limit)
    keyword_rows = load_keywords(args.keywords, max_keywords=max_keywords)

    model = SentenceTransformer(embedding_model)
    cache_dir = Path("llm_hint/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    label_cache = cache_dir / model_cache_name(embedding_model)
    if label_cache.exists() and not args.force_label_cache:
        label_embeddings = np.load(label_cache)
    else:
        label_embeddings = encode_texts(model, labels, batch_size=args.batch_size, normalize=True)
        np.save(label_cache, label_embeddings)
        append_manifest(label_cache, kind="cache", note="label embeddings")

    unique_keywords: list[str] = []
    seen: set[str] = set()
    for sample in samples:
        for keyword in keyword_rows.get(sample.sample_id, {}).get("keywords", []):
            key = keyword.lower()
            if key not in seen:
                seen.add(key)
                unique_keywords.append(keyword)
    keyword_embeddings: dict[str, np.ndarray] = {}
    if unique_keywords:
        emb = encode_texts(model, unique_keywords, batch_size=args.batch_size, normalize=True)
        keyword_embeddings = {kw.lower(): emb[i] for i, kw in enumerate(unique_keywords)}

    indptr = [0]
    all_indices: list[int] = []
    all_data: list[float] = []
    quality_rows: list[dict] = []
    k_total = len(labels)

    for row_id, sample in enumerate(samples):
        item = keyword_rows.get(sample.sample_id, {})
        keywords = item.get("keywords", [])[:max_keywords]
        score_accum: dict[int, float] = {}
        for keyword in keywords:
            vec = keyword_embeddings.get(keyword.lower())
            if vec is None:
                continue
            sims = label_embeddings @ vec
            k = min(top_k, len(sims))
            top_idx = np.argpartition(-sims, k - 1)[:k]
            for idx in top_idx:
                score_accum[int(idx)] = score_accum.get(int(idx), 0.0) + float(sims[int(idx)])
        indices, probs = softmax_sparse(score_accum, tau)
        all_indices.extend(indices)
        all_data.extend(probs)
        indptr.append(len(all_indices))
        label_set = set(sample.labels)
        q = quality_for_row(np.array(indices, dtype=np.int32), np.array(probs, dtype=np.float32), label_set, k_total)
        q.update(
            {
                "row": row_id,
                "sample_id": sample.sample_id,
                "parse_success": bool(item.get("parse_success", False)),
                "keyword_count": len(keywords),
                "top_k": top_k,
                "tau": tau,
                "max_keywords": max_keywords,
            }
        )
        quality_rows.append(q)

    matrix = sparse.csr_matrix(
        (np.array(all_data, dtype=np.float32), np.array(all_indices, dtype=np.int32), np.array(indptr, dtype=np.int64)),
        shape=(len(samples), k_total),
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(out_path, matrix)
    pd.DataFrame(quality_rows).to_csv(args.quality_output, index=False)
    append_manifest(out_path, kind="hint_distribution", note=f"top_k={top_k}, tau={tau}, max_keywords={max_keywords}")
    append_manifest(args.quality_output, kind="hint_quality", note=f"top_k={top_k}, tau={tau}, max_keywords={max_keywords}")


if __name__ == "__main__":
    main()
