from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import pickle
import random
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import torch


METHOD_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = METHOD_ROOT if (METHOD_ROOT / "data").exists() else METHOD_ROOT.parent
DEFAULT_DATASET = DATA_ROOT / "data/mydataset.50.pickle.gz"
DEFAULT_RESULTS = METHOD_ROOT / "results"
DEFAULT_HINT_DIR = METHOD_ROOT / "llm_hint"
DEFAULT_HINT_ENCODER = "sentence-transformers/bert-base-nli-mean-tokens"
DEFAULT_QWEN = Path("Qwen/Qwen2.5-7B-Instruct")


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
    def __init__(self, dataset, indices: Sequence[int]):
        self.dataset = dataset
        self.indices = list(map(int, indices))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        sample_id = self.indices[position]
        x, text, labels = self.dataset[sample_id]
        return (
            sample_id,
            torch.as_tensor(x, dtype=torch.float32),
            str(text),
            [int(v) for v in labels if int(v) >= 0],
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


METHOD_CONFIGS = {
    "oracle_prior": ("oracle", "oracle"),
    "llm_argmax": ("static", "llm"),
    "linucb_base": ("linucb", "none"),
    "linucb_llm": ("linucb", "llm"),
    "spanner_greedy": ("spanner_greedy", "none"),
    "spanner_llm": ("spanner_greedy", "llm"),
    "squarecb_base": ("squarecb", "none"),
    "squarecb_llm": ("squarecb", "llm"),
    "neural_ts_base": ("neural_ts", "none"),
    "neural_ts_llm": ("neural_ts", "llm"),
    "chen": ("chen", "llm"),
}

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


def run_method(args: argparse.Namespace) -> dict | list[dict]:
    import run as module

    return module.run_experiments(args)


PROMPT = """You are an expert at assigning Wiki10-31K article tags.
Read the article and infer concise topical tags or keywords that would help identify its relevant labels.
Return only a JSON array of 5-10 short words or phrases. Do not include explanations.

Article:
{context}
"""

DIRECT_LABEL_SYSTEM_PROMPT = (
    "You are an expert in classifying articles. Your task is to predict the single most "
    "relevant topic tag for the given text.\n\n"
    "## Instructions:\n"
    "1. **Analyze the Current Task:** Carefully read the new content.\n"
    "2. **Make a Prediction:** Based on your analysis, choose the single best label.\n"
    "3. **Output Format:** You MUST output ONLY the label name. Do not include any reasoning, "
    "quotation marks, or extra text."
)

DIRECT_LABEL_USER_TEMPLATE = "Article Content: {content}\n\nPredict the most relevant tag."


def truncate_context(text: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    half = max_chars // 2
    return f"{text[:half]} ... {text[-half:]}"


def truncate_content_tokens(tokenizer, content: str, max_model_len: int, reserved_tokens: int) -> tuple[str, bool, int, int]:
    content = str(content)
    content_tokens = tokenizer.encode(content, add_special_tokens=False)
    original_tokens = len(content_tokens)
    max_content_tokens = max(1, int(max_model_len) - int(reserved_tokens))
    if original_tokens <= max_content_tokens:
        return content, False, original_tokens, original_tokens

    safe_max_tokens = max(1, max_content_tokens - 50)
    truncated_tokens = content_tokens[:safe_max_tokens]
    truncated = tokenizer.decode(truncated_tokens, skip_special_tokens=True)

    for punct in [". ", ".\n", "? ", "?\n", "! ", "!\n", ".\n\n", ".\n \n"]:
        last_punct = truncated.rfind(punct)
        if last_punct > len(truncated) * 0.8:
            truncated = truncated[: last_punct + len(punct.rstrip())]
            break
    else:
        last_para = truncated.rfind("\n\n")
        if last_para > len(truncated) * 0.8:
            truncated = truncated[:last_para]
        else:
            last_space = truncated.rfind(" ")
            if last_space > len(truncated) * 0.9:
                truncated = truncated[:last_space]

    after_tokens = tokenizer.encode(truncated, add_special_tokens=False)
    if len(after_tokens) > max_content_tokens:
        truncated = tokenizer.decode(truncated_tokens, skip_special_tokens=True)
        last_space = truncated.rfind(" ")
        if last_space > 0:
            truncated = truncated[:last_space]
        after_tokens = tokenizer.encode(truncated, add_special_tokens=False)

    return truncated, True, original_tokens, len(after_tokens)


def strip_code_fence(text: str) -> str:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
    return raw.strip()


def first_json_array(text: str) -> Optional[str]:
    start = text.find("[")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for pos in range(start, len(text)):
        ch = text[pos]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start : pos + 1]
    return None


def dedupe_keywords(values: Iterable[object], limit: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = re.sub(r"\s+", " ", str(value)).strip().strip("` ")
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= int(limit):
            break
    return out


def parse_keywords(raw: str, max_keywords: int) -> tuple[list[str], bool]:
    text = strip_code_fence(raw)
    candidates = [text]
    arr = first_json_array(text)
    if arr and arr != text:
        candidates.insert(0, arr)
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return dedupe_keywords(parsed, max_keywords), True
    quoted = [m.group(1) or m.group(2) for m in re.finditer(r'''"([^"\n]+)"|'([^'\n]+)' ''', text, flags=re.VERBOSE)]
    values = dedupe_keywords(quoted, max_keywords)
    return values, bool(values)


def parse_label_prediction(raw: str) -> tuple[list[str], bool]:
    text = strip_code_fence(raw).strip()
    if not text:
        return [], False
    arr = first_json_array(text)
    if arr:
        try:
            parsed = json.loads(arr)
            if isinstance(parsed, list) and parsed:
                value = str(parsed[0]).strip()
                return ([value] if value else []), bool(value)
        except json.JSONDecodeError:
            pass
    try:
        parsed = json.loads(text)
        if isinstance(parsed, str):
            text = parsed
        elif isinstance(parsed, list) and parsed:
            text = str(parsed[0])
    except json.JSONDecodeError:
        pass
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        text = lines[0]
    text = re.sub(r"^(?:label|tag|prediction)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = text.strip().strip("\"'` ")
    return ([text] if text else []), bool(text)


def existing_jsonl_ids(path: Path) -> set[int]:
    done: set[int] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                done.add(int(json.loads(line)["sample_id"]))
            except Exception:
                continue
    return done


def batched(values: Sequence[int], batch_size: int):
    for start in range(0, len(values), int(batch_size)):
        yield list(values[start : start + int(batch_size)])


class VllmKeywordGenerator:
    def __init__(self, args: argparse.Namespace):
        from vllm import LLM, SamplingParams

        self.args = args
        quant = args.quantization
        if quant == "auto":
            quant = "gptq" if "GPTQ" in str(args.model_path).upper() else "none"
        quantization = None if quant.lower() in {"", "none", "null"} else quant
        kwargs = {
            "model": str(args.model_path),
            "trust_remote_code": True,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "tensor_parallel_size": args.tensor_parallel_size,
            "quantization": quantization,
        }
        if args.max_model_len:
            kwargs["max_model_len"] = args.max_model_len
        self.llm = LLM(**kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        self.params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    def _chat(self, prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def _direct_label_chat(self, content: str) -> tuple[str, dict]:
        truncated, did_truncate, original_tokens, used_tokens = truncate_content_tokens(
            self.tokenizer,
            content,
            self.args.max_model_len or 32768,
            self.args.reserved_tokens,
        )
        prompt_limit = max(1, int(self.args.max_model_len or 32768) - int(self.args.max_tokens))

        def make_prompt(current_content: str) -> str:
            messages = [
                {"role": "system", "content": DIRECT_LABEL_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": DIRECT_LABEL_USER_TEMPLATE.format(content=current_content),
                },
            ]
            if hasattr(self.tokenizer, "apply_chat_template"):
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            return DIRECT_LABEL_SYSTEM_PROMPT + "\n\n" + messages[-1]["content"]

        prompt = make_prompt(truncated)
        prompt_tokens = len(self.tokenizer.encode(prompt, add_special_tokens=False))
        while prompt_tokens > prompt_limit:
            content_tokens = self.tokenizer.encode(truncated, add_special_tokens=False)
            overflow = prompt_tokens - prompt_limit
            keep_tokens = max(1, len(content_tokens) - overflow - 32)
            if keep_tokens >= len(content_tokens):
                keep_tokens = max(1, len(content_tokens) - 64)
            truncated = self.tokenizer.decode(content_tokens[:keep_tokens], skip_special_tokens=True)
            last_space = truncated.rfind(" ")
            if last_space > 0:
                truncated = truncated[:last_space]
            did_truncate = True
            used_tokens = len(self.tokenizer.encode(truncated, add_special_tokens=False))
            prompt = make_prompt(truncated)
            new_prompt_tokens = len(self.tokenizer.encode(prompt, add_special_tokens=False))
            if new_prompt_tokens >= prompt_tokens and keep_tokens <= 1:
                break
            prompt_tokens = new_prompt_tokens
        meta = {
            "content_truncated": bool(did_truncate),
            "content_tokens_original": int(original_tokens),
            "content_tokens_used": int(used_tokens),
            "prompt_tokens": int(prompt_tokens),
        }
        return prompt, meta

    def build_requests(self, contents: Sequence[object]) -> tuple[list[str], list[dict]]:
        prompts: list[str] = []
        metas: list[dict] = []
        for content in contents:
            if self.args.prompt_style == "direct-label":
                prompt, meta = self._direct_label_chat(str(content))
            else:
                user_prompt = PROMPT.format(
                    context=truncate_context(str(content), self.args.max_context_chars)
                )
                prompt = self._chat(user_prompt)
                meta = {
                    "content_truncated": len(str(content)) > int(self.args.max_context_chars),
                    "content_chars_original": len(str(content)),
                    "content_chars_used": len(truncate_context(str(content), self.args.max_context_chars)),
                }
            prompts.append(prompt)
            metas.append(meta)
        return prompts, metas

    def generate(self, prompts: list[str]) -> list[str]:
        prompts = [self._chat(p) for p in prompts]
        outputs = self.llm.generate(prompts, self.params, use_tqdm=False)
        return [item.outputs[0].text.strip() for item in outputs]

    def generate_contents(self, contents: Sequence[object]) -> tuple[list[str], list[dict]]:
        prompts, metas = self.build_requests(contents)
        outputs = self.llm.generate(prompts, self.params, use_tqdm=False)
        return [item.outputs[0].text.strip() for item in outputs], metas


def generate_keywords(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.dataset_path)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    start = max(0, int(args.start_sample))
    end = len(dataset) if args.end_sample is None else min(int(args.end_sample), len(dataset))
    ids = list(range(start, end))
    if args.resume:
        done = existing_jsonl_ids(output)
        ids = [sample_id for sample_id in ids if sample_id not in done]
    print(
        json.dumps(
            {
                "event": "keyword_generation_start",
                "output": str(output),
                "start": start,
                "end": end,
                "pending": len(ids),
                "model": str(args.model_path),
                "prompt_style": args.prompt_style,
                "max_model_len": args.max_model_len,
                "max_context_chars": args.max_context_chars,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not ids:
        return
    generator = VllmKeywordGenerator(args)
    with output.open("a", encoding="utf-8") as handle:
        for chunk in batched(ids, args.batch_size):
            contents = [dataset.text_contents[sample_id] for sample_id in chunk]
            raws, metas = generator.generate_contents(contents)
            for sample_id, raw, meta in zip(chunk, raws, metas):
                if args.prompt_style == "direct-label":
                    keywords, ok = parse_label_prediction(raw)
                else:
                    keywords, ok = parse_keywords(raw, args.max_keywords)
                handle.write(
                    json.dumps(
                        {
                            "sample_id": int(sample_id),
                            "keywords": keywords,
                            "raw_output": raw,
                            "parse_success": bool(ok),
                            "prompt_style": args.prompt_style,
                            **meta,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            handle.flush()
            print(f"keywords {chunk[-1] + 1}/{end}", flush=True)


def merge_keywords(args: argparse.Namespace) -> None:
    rows: dict[int, dict] = {}
    for path in args.inputs:
        p = Path(path)
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                rows[int(row["sample_id"])] = row
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for sample_id in sorted(rows):
            handle.write(json.dumps(rows[sample_id], ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(output), "rows": len(rows)}, ensure_ascii=False), flush=True)


def unique_keywords(values: Iterable[object], max_keywords: Optional[int]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = str(value).strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if max_keywords is not None and len(out) >= int(max_keywords):
            break
    return out


def topk(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(int(k), scores.shape[0])
    if k == scores.shape[0]:
        idx = np.arange(scores.shape[0])
    else:
        idx = np.argpartition(scores, -k)[-k:]
    return idx[np.argsort(scores[idx])[::-1]]


def stable_softmax_np(scores: np.ndarray, tau: float) -> np.ndarray:
    scaled = scores.astype(np.float64) / float(tau)
    scaled -= scaled.max()
    probs = np.exp(scaled)
    probs /= probs.sum()
    return probs.astype(np.float32)


def build_hints(args: argparse.Namespace) -> None:
    from scipy import sparse
    from sentence_transformers import SentenceTransformer

    dataset = load_dataset(args.dataset_path)
    labels = positive_labels(dataset)
    try:
        encoder = SentenceTransformer(args.encoder, device=args.device, local_files_only=not args.allow_remote_encoder)
    except TypeError:
        encoder = SentenceTransformer(args.encoder, device=args.device)
    label_emb = encoder.encode(
        label_names(dataset), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False,
    ).astype(np.float32)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    cache: dict[str, np.ndarray] = {}
    keyword_counts: list[int] = []
    parse_success = 0
    rows_seen = 0

    with Path(args.keywords).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            sample_id = int(item["sample_id"])
            if sample_id < 0 or sample_id >= len(dataset):
                continue
            kws = unique_keywords(item.get("keywords", []), args.max_keywords)
            rows_seen += 1
            keyword_counts.append(len(kws))
            parse_success += int(bool(item.get("parse_success")) and bool(kws))
            if not kws:
                continue
            missing = [kw for kw in kws if kw not in cache]
            if missing:
                encoded = encoder.encode(
                    missing,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ).astype(np.float32)
                for kw, emb in zip(missing, encoded):
                    cache[kw] = emb
            kw_emb = np.stack([cache[kw] for kw in kws]).astype(np.float32)
            sims = kw_emb @ label_emb.T
            accum: dict[int, float] = {}
            for score_vec in sims:
                for label_id in topk(score_vec, args.top_k):
                    lid = int(label_id)
                    accum[lid] = accum.get(lid, 0.0) + float(score_vec[lid])
            active_cols = np.fromiter(accum.keys(), dtype=np.int64)
            active_scores = np.fromiter(accum.values(), dtype=np.float32)
            probs = stable_softmax_np(active_scores, args.tau)
            rows.extend([sample_id] * len(active_cols))
            cols.extend(active_cols.tolist())
            vals.extend(probs.tolist())
            if rows_seen % 1000 == 0:
                print(f"hint rows {rows_seen}", flush=True)

    matrix = sparse.csr_matrix(
        (
            np.asarray(vals, dtype=np.float32),
            (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)),
        ),
        shape=(len(dataset), len(dataset.labelfeats)),
        dtype=np.float32,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output, matrix)
    quality_rows = []
    for sample_id, positives in enumerate(labels):
        row = matrix.getrow(sample_id)
        if row.nnz:
            order = np.argsort(row.data)[::-1]
            ranked = [int(row.indices[i]) for i in order[:10]]
            values = {int(c): float(v) for c, v in zip(row.indices, row.data)}
        else:
            ranked, values = [], {}
        pos = set(positives)
        quality_rows.append(
            {
                "sample_id": sample_id,
                "labels": " ".join(map(str, positives)),
                "precision@1": float(any(label in pos for label in ranked[:1])),
                "precision@5": float(any(label in pos for label in ranked[:5])),
                "precision@10": float(any(label in pos for label in ranked[:10])),
                "expected_reward": float(sum(values.get(label, 0.0) for label in pos)),
                "sparsity": int(row.nnz),
            }
        )
    write_csv(Path(args.quality_output), quality_rows)
    meta = {
        "dataset_path": str(args.dataset_path),
        "keywords": str(args.keywords),
        "output": str(output),
        "quality_output": str(args.quality_output),
        "encoder": args.encoder,
        "top_k": args.top_k,
        "tau": args.tau,
        "num_samples": len(dataset),
        "num_labels": len(dataset.labelfeats),
        "keyword_rows_seen": rows_seen,
        "parse_success_rate": parse_success / max(rows_seen, 1),
        "average_keywords_per_row": float(np.mean(keyword_counts)) if keyword_counts else 0.0,
        "average_hint_sparsity": float(matrix.getnnz(axis=1).mean()) if matrix.nnz else 0.0,
    }
    output.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)



def run_llm_explore(args: argparse.Namespace) -> None:
    raise RuntimeError("Use ../llm_explore/run.py for the Wiki10 LLM-Explore baseline.")


def run_cbli(args: argparse.Namespace) -> None:
    raise RuntimeError("Use ../cbli/run.py for the Wiki10 CBLI baseline.")

def write_aggregate_table(summary_path: Path, output_path: Path) -> None:
    rows = read_csv(summary_path)
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["method"], []).append(row)
    table = []
    for method, group in sorted(groups.items()):
        rewards = np.asarray([float(row["final_cumulative_average_reward"]) for row in group], dtype=np.float64)
        regrets = np.asarray([float(row["regret"]) for row in group], dtype=np.float64)
        table.append(
            {
                "method": method,
                "runs": len(group),
                "final_cumulative_average_reward_mean": float(np.mean(rewards)),
                "final_cumulative_average_reward_std": float(np.std(rewards)),
                "hit_rate_mean": float(np.mean(rewards)),
                "hit_rate_std": float(np.std(rewards)),
                "regret_mean": float(np.mean(regrets)),
                "regret_std": float(np.std(regrets)),
            }
        )
    write_csv(output_path, table)
    print(f"wrote {output_path}", flush=True)


TABLE_METHODS = [
    ("Oracle prior", "upper bound", "oracle_prior"),
    ("Ours$^\\dagger$", "score-level hint", "linucb_llm"),
    ("CORRAL-LLM \\cite{Chen2024}", "LLM+bandit", "chen"),
    ("LLM-Explore \\cite{harris2025should}", "LLM+bandit", "llm_explore"),
    ("CBLI\\cite{alamdari2024jump}", "LLM+bandit", "cbli_direct_pref"),
    ("LLM-as-policy\\cite{Krishnamurthy2024}", "LLM-only", "llm_argmax"),
    ("LinUCB", "bandit-only", "linucb_base"),
    ("SpannerGreedy", "bandit-only", "spanner_greedy"),
    ("\\textsc{SquareCB}", "bandit-only", "squarecb_base"),
    ("NeuralTS", "bandit-only", "neural_ts_base"),
]


def read_table_value(path: Path, method: str) -> tuple[float, float] | None:
    for row in read_csv(path):
        if row.get("method") == method:
            return (
                float(row["final_cumulative_average_reward_mean"]),
                float(row["final_cumulative_average_reward_std"]),
            )
    return None


def aggregate_table1(args: argparse.Namespace) -> None:
    results_dir = Path(args.results_dir)
    main_table = results_dir / "main" / "final_table.csv"
    llm_table = results_dir / "llm_explore" / "final_table.csv"
    cbli_table = results_dir / "cbli" / "final_table.csv"
    values: dict[str, tuple[float, float]] = {}
    for row in read_csv(main_table):
        values[row["method"]] = (
            float(row["final_cumulative_average_reward_mean"]),
            float(row["final_cumulative_average_reward_std"]),
        )
    best_llm = None
    for row in read_csv(llm_table):
        value = (
            float(row["final_cumulative_average_reward_mean"]),
            float(row["final_cumulative_average_reward_std"]),
            int(row["llm_explore_k"]),
        )
        if best_llm is None or value[0] > best_llm[0] or (value[0] == best_llm[0] and value[2] < best_llm[2]):
            best_llm = value
    if best_llm is not None:
        values["llm_explore"] = (best_llm[0], best_llm[1])
    cbli_value = read_table_value(cbli_table, "cbli_direct_pref")
    if cbli_value is not None:
        values["cbli_direct_pref"] = cbli_value
    rows = []
    for label, family, method in TABLE_METHODS:
        mean, std = values.get(method, (float("nan"), float("nan")))
        rows.append(
            {
                "label": label,
                "family": family,
                "method": method,
                "mean": mean,
                "std": std,
                "cell": "undo" if math.isnan(mean) else f"{mean:.4f}$\\pm${std:.4f}",
            }
        )
    output = Path(args.output)
    write_csv(output, rows)
    print(json.dumps({"output": str(output), "rows": len(rows), "best_llm_explore_k": best_llm[2] if best_llm else None}, indent=2), flush=True)


def compile_paper(args: argparse.Namespace) -> None:
    paper_dir = Path(args.paper_dir)
    for _ in range(int(args.runs)):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"], cwd=paper_dir, check=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wiki10-642 Table 1 experiment pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inspect")
    p.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)

    p = sub.add_parser("generate-keywords")
    p.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--output", type=Path, default=DEFAULT_HINT_DIR / "llm_keywords.jsonl")
    p.add_argument("--model-path", type=Path, default=DEFAULT_QWEN)
    p.add_argument("--quantization", default="auto")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--prompt-style", choices=["keywords", "direct-label"], default="keywords")
    p.add_argument("--max-context-chars", type=int, default=3000)
    p.add_argument("--reserved-tokens", type=int, default=100)
    p.add_argument("--max-keywords", type=int, default=10)
    p.add_argument("--start-sample", type=int, default=0)
    p.add_argument("--end-sample", type=int, default=None)
    p.add_argument("--resume", action="store_true")

    p = sub.add_parser("merge-keywords")
    p.add_argument("--output", type=Path, default=DEFAULT_HINT_DIR / "llm_keywords.jsonl")
    p.add_argument("inputs", nargs="+")

    p = sub.add_parser("build-hints")
    p.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--keywords", type=Path, default=DEFAULT_HINT_DIR / "llm_keywords.jsonl")
    p.add_argument("--output", type=Path, default=DEFAULT_HINT_DIR / "hint_distributions.npz")
    p.add_argument("--quality-output", type=Path, default=DEFAULT_HINT_DIR / "hint_quality.csv")
    p.add_argument("--encoder", default=DEFAULT_HINT_ENCODER)
    p.add_argument("--device", default=None)
    p.add_argument("--allow-remote-encoder", action="store_true")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--max-keywords", type=int, default=10)

    p = sub.add_parser("run-method")
    p.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--hint-distribution", type=Path, default=DEFAULT_HINT_DIR / "hint_distributions.npz")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS / "main")
    p.add_argument("--method", choices=["linucb_llm"], default="linucb_llm")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-rounds", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--drop-label-names", default="")
    p.add_argument("--drop-label-ids", default="")
    p.add_argument("--drop-empty-filtered-labels", action="store_true")
    p.add_argument("--rank", type=int, default=50)
    p.add_argument("--init-lr", type=float, default=1 / 3)
    p.add_argument("--tzero", type=float, default=5000.0)
    p.add_argument("--epsilon", type=float, default=0.01)
    p.add_argument("--epsilon-tzero", type=float, default=200.0)
    p.add_argument("--context-scale", type=float, default=1e-4)
    p.add_argument("--lambda-hint", type=float, default=0.1)
    p.add_argument("--epsilon-prior", type=float, default=1e-8)
    p.add_argument("--hybrid-feature", choices=["hadamard"], default="hadamard")
    p.add_argument("--hybrid-action-ridge", type=float, default=1.0)
    p.add_argument("--hybrid-shared-ridge", type=float, default=1.0)
    p.add_argument("--corral-eta", type=float, default=0.05)
    p.add_argument("--corral-min-prob", type=float, default=0.2)
    p.add_argument("--linucb-alpha", type=float, default=None)
    p.add_argument("--squarecb-gamma", type=float, default=10.0)
    p.add_argument("--squarecb-max-other-mass", type=float, default=0.5)
    p.add_argument("--neural-hidden-dim", type=int, default=128)
    p.add_argument("--neural-lr", type=float, default=1e-3)
    p.add_argument("--neural-noise", type=float, default=0.1)
    p.add_argument("--no-shuffle", action="store_true")

    p = sub.add_parser("aggregate-main")
    p.add_argument("--summary", type=Path, default=DEFAULT_RESULTS / "main/summary.csv")
    p.add_argument("--output", type=Path, default=DEFAULT_RESULTS / "main/final_table.csv")

    p = sub.add_parser("llm-explore")
    p.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--hint-distribution", type=Path, default=DEFAULT_HINT_DIR / "hint_distributions.npz")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS / "llm_explore")
    p.add_argument("--ks", nargs="+", type=int, default=[1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--max-rounds", type=int, default=None)
    p.add_argument("--no-shuffle", action="store_true")

    p = sub.add_parser("cbli")
    p.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--hint-distribution", type=Path, default=DEFAULT_HINT_DIR / "hint_distributions.npz")
    p.add_argument("--model-path", type=Path, default=DEFAULT_QWEN)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS / "cbli")
    p.add_argument("--cache-path", type=Path, default=None)
    p.add_argument("--pretrain-samples", type=int, default=2000)
    p.add_argument("--pretrain-seed", type=int, default=20240513)
    p.add_argument("--candidate-count", type=int, default=8)
    p.add_argument("--limit-new-prompts", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--max-context-chars", type=int, default=3000)
    p.add_argument("--feature-dim", type=int, default=256)
    p.add_argument("--projection-seed", type=int, default=20240513)
    p.add_argument("--no-normalize", action="store_true")
    p.add_argument("--no-bias", action="store_true")
    p.add_argument("--alpha", type=float, default=10.0)
    p.add_argument("--ridge", type=float, default=1.0)
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--max-rounds", type=int, default=None)
    p.add_argument("--no-shuffle", action="store_true")
    p.add_argument("--generate-only", action="store_true")

    p = sub.add_parser("aggregate-table1")
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--output", type=Path, default=DEFAULT_RESULTS / "table1_wiki10_642.csv")

    p = sub.add_parser("compile-paper")
    p.add_argument("--paper-dir", type=Path, default=METHOD_ROOT / "paper")
    p.add_argument("--runs", type=int, default=2)

    args = parser.parse_args(argv)
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.cmd == "inspect":
        dataset = load_dataset(args.dataset_path)
        lengths = [len(v) for v in positive_labels(dataset)]
        print(
            json.dumps(
                {
                    "dataset_path": str(args.dataset_path),
                    "samples": len(dataset),
                    "labels": len(dataset.labelfeats),
                    "feature_shape": list(to_numpy(dataset.Xs).shape),
                    "empty_label_rows": int(sum(1 for v in lengths if v == 0)),
                    "avg_labels_per_row": float(np.mean(lengths)),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.cmd == "generate-keywords":
        generate_keywords(args)
    elif args.cmd == "merge-keywords":
        merge_keywords(args)
    elif args.cmd == "build-hints":
        build_hints(args)
    elif args.cmd == "run-method":
        print(json.dumps(run_method(args), ensure_ascii=False), flush=True)
    elif args.cmd == "aggregate-main":
        write_aggregate_table(args.summary, args.output)
    elif args.cmd == "llm-explore":
        run_llm_explore(args)
    elif args.cmd == "cbli":
        run_cbli(args)
    elif args.cmd == "aggregate-table1":
        aggregate_table1(args)
    elif args.cmd == "compile-paper":
        compile_paper(args)
    else:
        raise ValueError(args.cmd)


if __name__ == "__main__":
    main()
