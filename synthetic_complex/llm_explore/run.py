from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import pickle
import random
import re
import threading
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from scipy import sparse


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT.parent / "data/mydataset.0.pickle.gz"
DEFAULT_RESULTS = ROOT / "results"
DEFAULT_MODEL = Path("Qwen/Qwen2.5-7B-Instruct")
DEFAULT_EMBEDDING_MODEL = Path("sentence-transformers/bert-base-nli-mean-tokens")
TABLE_METHOD_ORDER = [
    ("LinUCB", "bandit-only", "linucb_base"),
    ("SpannerGreedy", "bandit-only", "spanner_greedy"),
    ("SquareCB", "bandit-only", "squarecb_base"),
    ("NeuralTS", "bandit-only", "neural_ts_base"),
    ("LLM-as-policy", "LLM-only", "llm_argmax"),
    ("CORRAL-LLM", "LLM+bandit", "chen"),
    ("LLM-Explore", "LLM+bandit", "llm_explore"),
    ("CBLI", "LLM+bandit", "cbli"),
    ("SPICE(Ours)", "LLM+bandit", "spice"),
]


class PickledMyDataset(torch.utils.data.Dataset):
    """Compatibility target for pickles created from notebook-local MyDataset."""

    def __len__(self) -> int:
        return int(len(self.ys))

    def __getitem__(self, index: int):
        return self.Xs[index], self.text_contents[index], self.ys[index]


class DatasetUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "__main__" and name == "MyDataset":
            return PickledMyDataset
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            return super().find_class(module, name)


@dataclass
class SyntheticData:
    xs: torch.Tensor
    texts: list[str]
    ys: list[list[int]]
    label_names: list[str]
    label_embeddings: torch.Tensor

    @property
    def n_actions(self) -> int:
        return len(self.label_names)

    def labels_for(self, sample_id: int) -> list[int]:
        return [int(v) for v in self.ys[int(sample_id)]]


def subset_data(data: SyntheticData, n: int) -> SyntheticData:
    n = min(int(n), len(data.texts))
    return SyntheticData(
        xs=data.xs[:n],
        texts=data.texts[:n],
        ys=data.ys[:n],
        label_names=data.label_names,
        label_embeddings=data.label_embeddings,
    )


def load_dataset(path: Path = DEFAULT_DATASET) -> SyntheticData:
    with gzip.open(path, "rb") as handle:
        dataset = DatasetUnpickler(handle).load()
    entries = sorted(
        ((name, int(payload[0]), np.asarray(payload[1], dtype=np.float32)) for name, payload in dataset.labelfeats.items()),
        key=lambda item: item[1],
    )
    label_names = [name for name, _, _ in entries]
    label_embeddings = torch.tensor(np.stack([vec for _, _, vec in entries]), dtype=torch.float32)
    return SyntheticData(
        xs=torch.as_tensor(dataset.Xs, dtype=torch.float32),
        texts=[str(x) for x in dataset.text_contents],
        ys=[[int(v) for v in row] for row in dataset.ys],
        label_names=label_names,
        label_embeddings=label_embeddings,
    )


def normalize_label(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).replace("_", " ").strip().lower())


def normalize_keywords(keywords: Iterable[str], max_keywords: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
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


def parse_keyword_array(text: str, max_keywords: int) -> tuple[list[str], bool, str]:
    raw = text.strip()
    candidates = [raw]
    match = re.search(r"\[[\s\S]*?\]", raw)
    if match:
        candidates.insert(0, match.group(0))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        if isinstance(parsed, list):
            keywords = normalize_keywords([str(x) for x in parsed], max_keywords)
            if keywords:
                return keywords, True, "json"
        if isinstance(parsed, dict):
            for value in parsed.values():
                if isinstance(value, list):
                    keywords = normalize_keywords([str(x) for x in value], max_keywords)
                    if keywords:
                        return keywords, True, "json_dict"
    quoted = re.findall(r'"([^"]{2,80})"', raw)
    keywords = normalize_keywords(quoted, max_keywords)
    if keywords:
        return keywords, True, "quoted_regex"
    return [], False, "fallback"


def heuristic_keywords(context: str, labels: Sequence[str], max_keywords: int) -> list[str]:
    text = context.lower()
    scores = []
    for label in labels:
        words = normalize_label(label).split()
        scores.append(sum(1 for word in words if word in text))
    order = np.argsort(-np.asarray(scores))
    keywords = [labels[int(i)].replace("_", " ") for i in order if scores[int(i)] > 0]
    if not keywords:
        keywords = [
            word
            for word, _ in sorted(
                {w: text.count(w) for w in re.findall(r"[A-Za-z][A-Za-z_-]{2,}", text)}.items(),
                key=lambda kv: (-kv[1], kv[0]),
            )
        ]
    return normalize_keywords(keywords, max_keywords)


def prompt_for_context(context: str, labels: Sequence[str], max_context_chars: int) -> str:
    context = re.sub(r"\s+", " ", context).strip()
    if len(context) > max_context_chars:
        context = context[:max_context_chars]
    choices = ", ".join(label.replace("_", " ") for label in labels)
    return (
        "You are an expert in weather-based decision making.\n"
        f"Allowed actions: {choices}.\n"
        "Given the weather description, output a JSON array of 5-10 concise action-relevant "
        "keywords or action phrases, ordered from most to least useful for selecting the correct action. "
        "Use the allowed action phrase when it is clearly appropriate. Output only the JSON array.\n\n"
        f"Weather description: {context}"
    )


def chat_messages_for_context(context: str, labels: Sequence[str], max_context_chars: int) -> list[dict]:
    return [
        {"role": "system", "content": "You output only valid JSON arrays."},
        {"role": "user", "content": prompt_for_context(context, labels, max_context_chars)},
    ]


def load_api_site_config(path: Path) -> list[dict]:
    if path is None:
        raise ValueError("--api-sites is required when --backend api")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        config = yaml.safe_load(text)
    else:
        config = json.loads(text)
    if not isinstance(config, dict) or not isinstance(config.get("sites"), list):
        raise ValueError("API site config must contain a top-level 'sites' list")
    defaults = dict(config.get("defaults", {}))
    sites = []
    for idx, site in enumerate(config["sites"]):
        if not isinstance(site, dict):
            raise ValueError(f"site {idx} must be a mapping")
        merged = dict(defaults)
        merged.update(site)
        merged.setdefault("name", f"site{idx}")
        merged.setdefault("interval_seconds", 10.0)
        merged.setdefault("jitter_fraction", 0.2)
        merged.setdefault("timeout_seconds", 60.0)
        merged.setdefault("max_retries_per_sample", 5)
        merged.setdefault("circuit_breaker_seconds", 3600.0)
        merged.setdefault("retry_wait_seconds", 15.0)
        merged.setdefault("alert_after_consecutive_failures", 10)
        merged.setdefault("alert_cooldown_seconds", 900.0)
        merged.setdefault("temperature", 0.0)
        merged.setdefault("extra_headers", {})
        merged.setdefault("extra_body", {})
        if not merged.get("mock", False):
            if not merged.get("model"):
                raise ValueError(f"site {idx} is missing model")
            if not (
                merged.get("base_url")
                or merged.get("chat_completions_url")
                or merged.get("messages_url")
                or merged.get("generate_content_url")
            ):
                raise ValueError(
                    f"site {idx} is missing base_url, chat_completions_url, messages_url, or generate_content_url"
                )
        sites.append(merged)
    return sites


def selected_api_site_indices(raw: Sequence[str] | None, n_sites: int) -> list[int]:
    if not raw or raw == ["all"]:
        return list(range(n_sites))
    out = []
    for value in raw:
        idx = int(value)
        if idx < 0 or idx >= n_sites:
            raise ValueError(f"api site index out of range: {idx}")
        out.append(idx)
    return sorted(set(out))


def safe_site_name(site: dict, idx: int) -> str:
    raw = f"{idx}_{site.get('name', f'site{idx}')}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


def api_log_paths(hint_dir: Path, site: dict, idx: int) -> tuple[Path, Path]:
    name = safe_site_name(site, idx)
    return hint_dir / f"api_success_{name}.jsonl", hint_dir / f"api_attempts_{name}.jsonl"


def read_api_success_rows(hint_dir: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    for path in sorted(hint_dir.glob("api_success_*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                rows[int(item["sample_id"])] = item
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def api_chat_completion(site: dict, messages: list[dict], max_tokens: int) -> tuple[str, dict | None]:
    if site.get("mock", False):
        # Test-only local path: keeps the API scheduler and resume behavior testable
        # without touching any external service.
        user = next((m["content"] for m in messages if m.get("role") == "user"), "")
        labels_match = re.search(r"Allowed actions:\s*(.*?)\.\n", user)
        context_match = re.search(r"Weather description:\s*([\s\S]*)", user)
        labels = [v.strip() for v in labels_match.group(1).split(",")] if labels_match else []
        context = context_match.group(1) if context_match else user
        return json.dumps(heuristic_keywords(context, labels, 10)), None

    import requests

    protocol = str(site.get("protocol", "openai")).lower()
    headers = {"Content-Type": "application/json"}
    api_key = site.get("api_key")
    api_key_env = site.get("api_key_env")
    if api_key_env:
        api_key = os.environ.get(str(api_key_env))
        if not api_key:
            raise RuntimeError(f"missing API key environment variable: {api_key_env}")
    if protocol == "anthropic":
        if api_key:
            headers["x-api-key"] = api_key
        headers.setdefault("anthropic-version", str(site.get("anthropic_version", "2023-06-01")))
    elif protocol == "gemini":
        if api_key:
            headers["x-goog-api-key"] = api_key
    elif api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    headers.update(site.get("extra_headers", {}))

    if protocol == "anthropic":
        url = site.get("messages_url") or f"{str(site['base_url']).rstrip('/')}/messages"
        system_parts = [str(m.get("content", "")) for m in messages if m.get("role") == "system" and m.get("content")]
        user_messages = []
        for message in messages:
            role = message.get("role")
            if role == "system":
                continue
            user_messages.append({"role": role or "user", "content": str(message.get("content", ""))})
        payload = {
            "model": site["model"],
            "messages": user_messages,
            "max_tokens": int(max_tokens),
            "temperature": float(site.get("temperature", 0.0)),
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        payload.update(site.get("extra_body", {}))
        response = requests.post(url, headers=headers, json=payload, timeout=float(site.get("timeout_seconds", 60.0)))
        if response.status_code < 200 or response.status_code >= 300:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
        data = response.json()
        parts: list[str] = []
        thinking_chars = 0
        for block in data.get("content") or []:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "text":
                parts.append(str(block.get("text", "")))
            elif block_type in {"thinking", "redacted_thinking"}:
                thinking_chars += len(str(block.get("thinking") or block.get("text") or block.get("data") or ""))
        content = "".join(parts).strip()
        if not content:
            raise RuntimeError(f"Anthropic response did not contain text content: {data}")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
        if usage is not None:
            usage = dict(usage)
            usage["thinking_chars"] = thinking_chars
        return content, usage

    if protocol == "gemini":
        url = site.get("generate_content_url") or f"{str(site['base_url']).rstrip('/')}/models/{site['model']}:generateContent"
        system_parts = [str(m.get("content", "")) for m in messages if m.get("role") == "system" and m.get("content")]
        contents = []
        for message in messages:
            role = message.get("role")
            if role == "system":
                continue
            gemini_role = "model" if role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": str(message.get("content", ""))}]})
        generation_config = {
            "temperature": float(site.get("temperature", 0.0)),
            "maxOutputTokens": int(max_tokens),
        }
        extra_body = dict(site.get("extra_body", {}))
        extra_generation_config = extra_body.pop("generationConfig", None)
        if isinstance(extra_generation_config, dict):
            generation_config.update(extra_generation_config)
        payload = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        payload.update(extra_body)
        response = requests.post(url, headers=headers, json=payload, timeout=float(site.get("timeout_seconds", 60.0)))
        if response.status_code < 200 or response.status_code >= 300:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"missing candidates in Gemini response: {data}")
        candidate = candidates[0]
        parts = ((candidate.get("content") or {}).get("parts") or [])
        text_parts: list[str] = []
        thinking_chars = 0
        thought_parts = 0
        thought_signature_parts = 0
        for part in parts:
            if not isinstance(part, dict):
                continue
            if "thoughtSignature" in part:
                thought_signature_parts += 1
            text = str(part.get("text", ""))
            if part.get("thought") is True:
                thought_parts += 1
                thinking_chars += len(text)
                continue
            if text:
                text_parts.append(text)
        content = "".join(text_parts).strip()
        if not content:
            raise RuntimeError(f"Gemini response did not contain text content: {data}")
        usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else None
        if usage is not None:
            usage = dict(usage)
            usage["finish_reason"] = candidate.get("finishReason")
            usage["thinking_chars"] = thinking_chars
            usage["thought_parts"] = thought_parts
            usage["thought_signature_parts"] = thought_signature_parts
        return content, usage

    url = site.get("chat_completions_url") or f"{str(site['base_url']).rstrip('/')}/chat/completions"
    payload = {
        "model": site["model"],
        "messages": messages,
        "temperature": float(site.get("temperature", 0.0)),
        "max_tokens": int(max_tokens),
        "stream": bool(site.get("stream", False)),
    }
    payload.update(site.get("extra_body", {}))
    response = requests.post(url, headers=headers, json=payload, timeout=float(site.get("timeout_seconds", 60.0)))
    if response.status_code < 200 or response.status_code >= 300:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
    if response.text.lstrip().startswith("data:"):
        return parse_sse_chat_response(response.text), None
    data = response.json()
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"missing choices in response: {data}")
    choice = choices[0]
    if isinstance(choice.get("message"), dict):
        return str(choice["message"].get("content", "")), usage
    if "text" in choice:
        return str(choice["text"]), usage
    raise RuntimeError(f"missing message content in response: {data}")


def parse_sse_chat_response(text: str) -> str:
    parts: list[str] = []
    final_message = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            data = json.loads(payload)
        except Exception:
            continue
        for choice in data.get("choices") or []:
            delta = choice.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if content:
                    parts.append(str(content))
            message = choice.get("message")
            if isinstance(message, dict) and message.get("content"):
                final_message = str(message["content"])
            text_value = choice.get("text")
            if text_value:
                parts.append(str(text_value))
    content = "".join(parts).strip() or final_message.strip()
    if not content:
        raise RuntimeError("SSE response did not contain message content")
    return content


def sleep_site_interval(site: dict, rng: random.Random, last_call_at: float | None) -> float:
    interval = float(site.get("interval_seconds", 10.0))
    jitter = max(float(site.get("jitter_fraction", 0.2)), 0.0)
    if last_call_at is not None and interval > 0:
        scale = rng.uniform(max(0.0, 1.0 - jitter), 1.0 + jitter)
        wait = max(0.0, last_call_at + interval * scale - time.monotonic())
        if wait > 0:
            time.sleep(wait)
    return time.monotonic()


def api_worker(
    idx: int,
    site: dict,
    data: SyntheticData,
    sample_ids: Sequence[int],
    args: argparse.Namespace,
    hint_dir: Path,
    print_lock: threading.Lock,
) -> None:
    success_path, attempts_path = api_log_paths(hint_dir, site, idx)
    existing = read_api_success_rows(hint_dir)
    rng = random.Random(int(args.seed) + idx * 9973)
    last_call_at: float | None = None
    max_retries_per_sample = int(site.get("max_retries_per_sample", 5))
    retry_wait_seconds = float(site.get("retry_wait_seconds", 15.0))
    alert_after_failures = int(site.get("alert_after_consecutive_failures", 10))
    alert_cooldown_seconds = float(site.get("alert_cooldown_seconds", 900.0))
    consecutive_failures = 0
    done = 0
    for sample_id in sample_ids:
        if sample_id in existing:
            continue
        retry = 0
        while True:
            last_call_at = sleep_site_interval(site, rng, last_call_at)
            started = datetime.now().isoformat(timespec="seconds")
            try:
                messages = chat_messages_for_context(data.texts[sample_id], data.label_names, args.max_context_chars)
                raw, usage = api_chat_completion(site, messages, args.max_tokens)
                keywords, ok, method = parse_keyword_array(raw, args.max_keywords)
                if not keywords:
                    raise RuntimeError("response did not contain a parseable non-empty JSON keyword array")
                row = {
                    "sample_id": int(sample_id),
                    "keywords": keywords,
                    "parse_success": bool(ok),
                    "parse_method": method,
                    "raw_output": raw.strip(),
                    "site": site.get("name", f"site{idx}"),
                    "site_index": idx,
                    "model": site.get("model", "mock"),
                    "protocol": str(site.get("protocol", "openai")),
                    "timestamp": started,
                    "retry_count": retry,
                }
                if usage is not None:
                    row["usage"] = usage
                append_jsonl(success_path, row)
                append_jsonl(attempts_path, dict(row, status="success"))
                consecutive_failures = 0
                done += 1
                if done % int(args.api_log_every) == 0:
                    with print_lock:
                        print(f"[api site={idx}:{site.get('name')}] completed {done} new rows", flush=True)
                break
            except Exception as exc:
                retry += 1
                consecutive_failures += 1
                reached_retry_limit = max_retries_per_sample > 0 and retry >= max_retries_per_sample
                error_row = {
                    "sample_id": int(sample_id),
                    "site": site.get("name", f"site{idx}"),
                    "site_index": idx,
                    "model": site.get("model", "mock"),
                    "timestamp": started,
                    "retry_count": retry,
                    "consecutive_failures": consecutive_failures,
                    "status": "failed_max_retries" if reached_retry_limit else "error",
                    "error": str(exc)[:1000],
                }
                append_jsonl(attempts_path, error_row)
                if reached_retry_limit:
                    with print_lock:
                        print(
                            f"[api site={idx}:{site.get('name')}] sample={sample_id} "
                            f"reached max_retries_per_sample={max_retries_per_sample}; "
                            "stopping this site worker",
                            flush=True,
                        )
                    return
                wait = retry_wait_seconds
                alert_triggered = alert_after_failures > 0 and consecutive_failures >= alert_after_failures
                if alert_triggered:
                    wait = alert_cooldown_seconds
                with print_lock:
                    print(
                        f"[api site={idx}:{site.get('name')}] sample={sample_id} retry={retry} "
                        f"consecutive_failures={consecutive_failures} wait={wait:.1f}s "
                        f"error={str(exc)[:160]}",
                        flush=True,
                    )
                    if alert_triggered:
                        print(
                            "\a"
                            f"[API ALERT site={idx}:{site.get('name')}] "
                            f"consecutive_failures={consecutive_failures} "
                            f"threshold={alert_after_failures} cooldown={wait:.1f}s "
                            f"sample={sample_id} "
                            f"latest_error={str(exc)[:240]}",
                            flush=True,
                        )
                if wait > 0:
                    time.sleep(wait)


def build_api_keyword_rows(args: argparse.Namespace, data: SyntheticData, limit: int, hint_dir: Path) -> list[dict]:
    sites = load_api_site_config(args.api_sites)
    selected = selected_api_site_indices(args.api_site_indices, len(sites))
    if args.api_finalize_only and args.api_generate_only:
        raise ValueError("--api-finalize-only and --api-generate-only cannot be used together")
    if not args.api_finalize_only:
        print_lock = threading.Lock()
        threads = []
        shard_mod = len(selected) if args.api_shard_over_selected else len(sites)
        for selected_pos, idx in enumerate(selected):
            site = sites[idx]
            shard_pos = selected_pos if args.api_shard_over_selected else idx
            shard_ids = [sid for sid in range(limit) if sid % shard_mod == shard_pos]
            thread = threading.Thread(
                target=api_worker,
                args=(idx, site, data, shard_ids, args, hint_dir, print_lock),
                daemon=False,
            )
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()
    if args.api_generate_only:
        return []

    rows_by_id = read_api_success_rows(hint_dir)
    missing = [sid for sid in range(limit) if sid not in rows_by_id]
    missing_path = hint_dir / "api_missing_sample_ids.txt"
    if missing:
        missing_path.write_text("\n".join(str(v) for v in missing) + "\n", encoding="utf-8")
        raise RuntimeError(
            f"API hint generation incomplete: {len(missing)} missing rows. "
            f"Missing sample ids written to {missing_path}"
        )
    if missing_path.exists():
        missing_path.unlink()
    return [rows_by_id[sid] for sid in range(limit)]


def build_hints(args: argparse.Namespace) -> None:
    data = load_dataset(args.dataset_path)
    limit = min(int(args.limit or len(data.texts)), len(data.texts))
    output_dir = Path(args.output_dir)
    hint_dir = output_dir / "hints"
    hint_dir.mkdir(parents=True, exist_ok=True)
    keywords_path = hint_dir / "llm_keywords.jsonl"
    hint_path = hint_dir / "hint_distributions.npz"
    quality_path = hint_dir / "hint_quality.csv"
    labels_path = hint_dir / "labels.txt"
    labels_path.write_text("\n".join(data.label_names) + "\n", encoding="utf-8")

    if keywords_path.exists() and not args.force:
        print(f"reuse {keywords_path}", flush=True)
    else:
        rows = []
        if args.backend == "qwen":
            from transformers import AutoTokenizer
            from vllm import LLM, SamplingParams

            tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True)
            llm_kwargs = {
                "model": str(args.model_path),
                "trust_remote_code": True,
                "tensor_parallel_size": args.tensor_parallel_size,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "max_model_len": args.max_model_len,
                "dtype": args.dtype,
            }
            if args.quantization:
                llm_kwargs["quantization"] = args.quantization
            llm = LLM(**llm_kwargs)
            sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=args.seed)

            def render(context: str) -> str:
                messages = chat_messages_for_context(context, data.label_names, args.max_context_chars)
                return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

            for start in range(0, limit, args.llm_batch_size):
                batch_ids = list(range(start, min(start + args.llm_batch_size, limit)))
                prompts = [render(data.texts[i]) for i in batch_ids]
                outputs = llm.generate(prompts, sampling, use_tqdm=args.use_tqdm)
                for sample_id, output in zip(batch_ids, outputs):
                    raw = output.outputs[0].text if output.outputs else ""
                    keywords, ok, method = parse_keyword_array(raw, args.max_keywords)
                    if not keywords:
                        keywords = heuristic_keywords(data.texts[sample_id], data.label_names, args.max_keywords)
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "keywords": keywords,
                            "parse_success": bool(ok),
                            "parse_method": method,
                            "raw_output": raw.strip(),
                        }
                    )
        elif args.backend == "api":
            rows = build_api_keyword_rows(args, data, limit, hint_dir)
            if args.api_generate_only:
                return
        else:
            for sample_id in range(limit):
                keywords = heuristic_keywords(data.texts[sample_id], data.label_names, args.max_keywords)
                rows.append(
                    {
                        "sample_id": sample_id,
                        "keywords": keywords,
                        "parse_success": True,
                        "parse_method": "heuristic",
                        "raw_output": json.dumps(keywords),
                    }
                )
        with keywords_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    from sentence_transformers import SentenceTransformer

    keyword_rows: dict[int, dict] = {}
    with keywords_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            sid = int(item["sample_id"])
            if sid < limit:
                keyword_rows[sid] = item

    model = SentenceTransformer(str(args.embedding_model))
    label_texts = [label.replace("_", " ") for label in data.label_names]
    label_embeddings = model.encode(
        label_texts,
        batch_size=args.embedding_batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)

    unique_keywords: list[str] = []
    seen: set[str] = set()
    for sample_id in range(limit):
        for keyword in keyword_rows.get(sample_id, {}).get("keywords", [])[: args.max_keywords]:
            key = normalize_label(keyword)
            if key and key not in seen:
                seen.add(key)
                unique_keywords.append(keyword)
    keyword_embeddings = {}
    if unique_keywords:
        encoded = model.encode(
            unique_keywords,
            batch_size=args.embedding_batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        keyword_embeddings = {normalize_label(keyword): encoded[i] for i, keyword in enumerate(unique_keywords)}

    indptr = [0]
    all_indices: list[int] = []
    all_data: list[float] = []
    quality_rows: list[dict] = []
    for sample_id in range(limit):
        score_accum: dict[int, float] = {}
        item = keyword_rows.get(sample_id, {})
        for keyword in item.get("keywords", [])[: args.max_keywords]:
            key = normalize_label(keyword)
            direct = {normalize_label(name): idx for idx, name in enumerate(label_texts)}.get(key)
            if direct is not None:
                score_accum[int(direct)] = score_accum.get(int(direct), 0.0) + args.exact_match_boost
            vec = keyword_embeddings.get(key)
            if vec is None:
                continue
            sims = label_embeddings @ vec
            top_k = min(args.hint_top_k, data.n_actions)
            top_idx = np.argpartition(-sims, top_k - 1)[:top_k]
            for idx in top_idx:
                score_accum[int(idx)] = score_accum.get(int(idx), 0.0) + float(sims[int(idx)])
        indices, probs = softmax_sparse(score_accum, args.tau)
        all_indices.extend(indices)
        all_data.extend(probs)
        indptr.append(len(all_indices))
        labels = set(data.labels_for(sample_id))
        quality_rows.append(hint_quality(sample_id, indices, probs, labels, item))

    matrix = sparse.csr_matrix(
        (
            np.asarray(all_data, dtype=np.float32),
            np.asarray(all_indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=(limit, data.n_actions),
        dtype=np.float32,
    )
    sparse.save_npz(hint_path, matrix)
    write_csv(quality_path, quality_rows)
    meta = {
        "dataset_path": str(args.dataset_path),
        "rows": limit,
        "num_actions": data.n_actions,
        "model_path": str(args.model_path),
        "embedding_model": str(args.embedding_model),
        "backend": args.backend,
        "hint_top_k": args.hint_top_k,
        "tau": args.tau,
        "max_keywords": args.max_keywords,
    }
    (hint_dir / "hint_distributions.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {hint_path}", flush=True)


def softmax_sparse(scores: dict[int, float], tau: float) -> tuple[list[int], list[float]]:
    if not scores:
        return [], []
    idx = np.asarray(sorted(scores), dtype=np.int32)
    vals = np.asarray([scores[int(i)] for i in idx], dtype=np.float64)
    scaled = vals / max(float(tau), 1e-12)
    scaled -= scaled.max()
    probs = np.exp(scaled)
    probs /= probs.sum()
    order = np.argsort(-probs)
    return idx[order].tolist(), probs[order].astype(np.float32).tolist()


def hint_quality(sample_id: int, indices: Sequence[int], probs: Sequence[float], labels: set[int], item: dict) -> dict:
    out = {
        "sample_id": sample_id,
        "parse_success": bool(item.get("parse_success", False)),
        "parse_method": item.get("parse_method", ""),
        "keyword_count": len(item.get("keywords", [])),
        "hint_sparsity": len(indices),
    }
    expected = 0.0
    for idx, prob in zip(indices, probs):
        if int(idx) in labels:
            expected += float(prob)
    out["expected_reward"] = expected
    for k in (1, 2, 3, 4):
        top = [int(v) for v in indices[:k]]
        hit = sum(1 for v in top if v in labels)
        out[f"precision_at_{k}"] = hit / float(k)
        out[f"recall_at_{k}"] = hit / float(max(len(labels), 1))
    return out


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_indices(n: int, seed: int, max_rounds: int | None) -> list[int]:
    indices = list(range(int(n)))
    random.Random(int(seed)).shuffle(indices)
    if max_rounds is not None:
        indices = indices[: int(max_rounds)]
    return indices


def collate_rows(batch):
    sample_ids, xs, ys = zip(*batch)
    max_len = max(len(y) for y in ys)
    padded = [list(y) + [-1] * (max_len - len(y)) for y in ys]
    return (
        torch.tensor(sample_ids, dtype=torch.long),
        torch.stack(xs),
        torch.tensor(padded, dtype=torch.long),
    )


class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, data: SyntheticData, indices: Sequence[int]):
        self.data = data
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        sample_id = int(self.indices[idx])
        return sample_id, self.data.xs[sample_id], self.data.ys[sample_id]


class EasyAcc:
    def __init__(self):
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0

    def add(self, value: float) -> None:
        self.n += 1
        self.sum += float(value)
        self.sumsq += float(value) * float(value)

    def mean(self) -> float:
        return self.sum / max(self.n, 1)


class Bilinear(torch.nn.Module):
    def __init__(self, dobs: int, daction: int, device: torch.device):
        super().__init__()
        self.W = torch.nn.Parameter(torch.zeros(dobs, daction, device=device))

    def forward(self, xs: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(xs, self.W), zs.T)


class RankOneDetset:
    def __init__(self, actions: torch.Tensor):
        self.actions = actions
        self.N, self.K, self.D = actions.shape
        self.device = actions.device
        eye = torch.eye(self.D, device=self.device)
        self.S = eye.unsqueeze(0).expand(self.N, -1, -1).clone()
        self.Sinv = self.S.clone()
        self.logdetfac = torch.zeros(self.N, device=self.device)

    def compute_phi(self, i: int):
        return self.Sinv[:, i, :], self.logdetfac

    def update_coord(self, i: int, fstar: torch.Tensor, astar: torch.Tensor) -> None:
        y = torch.gather(
            input=self.actions,
            dim=1,
            index=astar.reshape(self.N, 1, 1).expand(self.N, 1, self.D),
        ).squeeze(1)
        y = y / torch.exp(self.logdetfac).reshape(self.N, 1)
        u = y - self.S[:, :, i]
        sinvu = torch.bmm(self.Sinv, u.unsqueeze(2)).squeeze(2)
        vtop_sinv = self.Sinv[:, i, :]
        vtop_sinvu = sinvu[:, i].unsqueeze(1).unsqueeze(2)
        self.Sinv -= (1 / (1 + vtop_sinvu)) * torch.bmm(
            sinvu.unsqueeze(2),
            vtop_sinv.unsqueeze(1),
        )
        self.S[:, :, i] = y
        thislogdet = (torch.log(fstar.clamp_min(1e-12)) - self.logdetfac) / self.D
        scale = torch.exp(thislogdet).reshape(self.N, 1, 1)
        self.S /= scale
        self.Sinv *= scale
        self.logdetfac += thislogdet


class SpannerEG(torch.nn.Module):
    def __init__(self, actions: torch.Tensor, epsilon: float, tzero: float):
        super().__init__()
        self.epsilon = float(epsilon)
        self.tzero = float(tzero)
        self.t = 0
        with torch.no_grad():
            self.spanner = self._make_spanner(actions.unsqueeze(0))

    def _make_spanner(self, actions: torch.Tensor) -> torch.Tensor:
        c = 2.0
        n, _, d = actions.shape
        detset = RankOneDetset(actions)
        design = torch.zeros(n, d, device=actions.device, dtype=torch.long)
        for i in range(d):
            psi, _ = detset.compute_phi(i)
            dets = torch.abs(torch.bmm(actions, psi.unsqueeze(2))).squeeze(2)
            fstar, astar = torch.max(dets, dim=1)
            design[:, i] = astar
            detset.update_coord(i, fstar, astar)
        for _ in range(int(d * max(math.log(max(d, 2)), 1.0))):
            replaced = False
            for i in range(d):
                psi, logdetfac = detset.compute_phi(i)
                dets = torch.abs(torch.bmm(actions, psi.unsqueeze(2))).squeeze(2)
                fstar, astar = torch.max(dets, dim=1)
                if torch.any(fstar >= c * torch.exp(logdetfac)):
                    design[:, i] = astar
                    detset.update_coord(i, fstar, astar)
                    replaced = True
                    break
            if not replaced:
                break
        return design

    def sample(self, fhat: torch.Tensor) -> torch.Tensor:
        epsilon = self.epsilon * pow(self.tzero / (self.t + self.tzero), 1 / 3)
        self.t += 1
        exploit = torch.argmax(fhat, dim=1, keepdim=True)
        explore_index = torch.randint(
            low=0,
            high=self.spanner.shape[1],
            size=(fhat.shape[0], 1),
            device=fhat.device,
        )
        explore = torch.gather(
            self.spanner[0, :].expand(fhat.shape[0], -1),
            dim=1,
            index=explore_index,
        )
        should_explore = (torch.rand(size=(fhat.shape[0], 1), device=fhat.device) < epsilon).long()
        return (should_explore * (explore - exploit) + exploit).squeeze(1)


class CorralFastIGW:
    def __init__(self, eta: float, nalgos: int, min_prob: float, device: torch.device):
        self.min_prob = float(min_prob)
        self.eta = float(eta) / int(nalgos)
        self.invpalgo = torch.tensor([nalgos] * nalgos, dtype=torch.float32, device=device)

    def update(self, algo: torch.Tensor, invprop: torch.Tensor, reward: torch.Tensor) -> None:
        from scipy import optimize

        weightedlosses = self.eta * (-reward.squeeze(1)) * invprop.squeeze(1)
        newinv = torch.scatter(
            input=self.invpalgo,
            dim=0,
            index=algo,
            src=weightedlosses,
            reduce="add",
        )
        invp = newinv.detach().cpu().numpy()
        invp += 1.0 - invp.min()
        zlb, zub = 0.0, 1.0
        while (1 / (invp + zub)).sum() > 1:
            zlb, zub = zub, zub * 2
        root, res = optimize.brentq(
            lambda z: 1 - (1 / (invp + z)).sum(),
            zlb,
            zub,
            full_output=True,
        )
        if not res.converged:
            raise RuntimeError(f"CORRAL root did not converge: {res}")
        self.invpalgo = torch.tensor(invp + root, dtype=torch.float32, device=self.invpalgo.device)

    def sample_algo(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        probs = 1.0 / self.invpalgo
        probs = (1 - self.min_prob) * probs + self.min_prob / probs.numel()
        probs = probs / probs.sum()
        algo = torch.multinomial(probs.expand(n, -1), num_samples=1).squeeze(1)
        inv = torch.gather(self.invpalgo.expand(n, -1), 1, algo.unsqueeze(1))
        return algo, inv

    @staticmethod
    def sample(algo: torch.Tensor, lm_predicted: torch.Tensor, bandit_predicted: torch.Tensor) -> torch.Tensor:
        return algo * lm_predicted + (1 - algo) * bandit_predicted


class NeuralPairScorer(torch.nn.Module):
    def __init__(self, context_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(context_dim + action_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, xs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        batch, n_actions = xs.shape[0], actions.shape[0]
        x_rep = xs[:, None, :].expand(batch, n_actions, xs.shape[1])
        a_rep = actions[None, :, :].expand(batch, n_actions, actions.shape[1])
        pairs = torch.cat([x_rep, a_rep], dim=2).reshape(batch * n_actions, xs.shape[1] + actions.shape[1])
        return self.net(pairs).reshape(batch, n_actions)


def reward_for_actions(actions: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    return (ys == actions.reshape(-1, 1)).any(dim=1).float().reshape(-1, 1)


def squarecb_sample(scores: torch.Tensor, gamma: float, max_other_mass: float) -> torch.Tensor:
    best = torch.argmax(scores, dim=1)
    best_scores = torch.gather(scores, 1, best.reshape(-1, 1))
    gaps = (best_scores - scores).clamp_min(0.0)
    weights = 1.0 / (float(gamma) + gaps)
    weights.scatter_(1, best.reshape(-1, 1), 0.0)
    sums = weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    probs = weights / sums * float(max_other_mass)
    probs.scatter_(1, best.reshape(-1, 1), 1.0 - float(max_other_mass))
    return torch.multinomial(probs, num_samples=1).squeeze(1)


def build_actions(data: SyntheticData, device: torch.device, rank: int | None) -> torch.Tensor:
    zs = data.label_embeddings.to(device)
    if rank is not None and rank > 0:
        with torch.no_grad():
            u, s, _ = torch.linalg.svd(zs, full_matrices=False)
            k = min(int(rank), int(s.shape[0]))
            zs = u[:, :k] @ torch.diag(s[:k])
    return zs.float()


def dense_prior_from_hints(
    hints,
    sample_ids: Sequence[int],
    n_actions: int,
    *,
    prior_eps: float,
    prior_form: str = "log",
) -> tuple[np.ndarray, np.ndarray]:
    n = len(sample_ids)
    if prior_form == "log":
        prior = np.full((n, n_actions), math.log(prior_eps), dtype=np.float32)
    else:
        prior = np.zeros((n, n_actions), dtype=np.float32)
    support = np.zeros((n, n_actions), dtype=bool)
    for row_no, sample_id in enumerate(sample_ids):
        row = hints.getrow(int(sample_id))
        if row.nnz == 0:
            prior[row_no, :] = 0.0
            support[row_no, :] = True
            continue
        values = row.data.astype(np.float64)
        cols = row.indices.astype(np.int64)
        total = float(values.sum())
        if total <= 0:
            prior[row_no, :] = 0.0
            support[row_no, :] = True
            continue
        probs = values / total
        if prior_form == "log":
            prior[row_no, cols] = np.log(probs + prior_eps).astype(np.float32)
        elif prior_form == "prob":
            prior[row_no, cols] = probs.astype(np.float32)
        else:
            raise ValueError(prior_form)
        support[row_no, cols] = True
    if prior_form == "log":
        prior = prior - np.max(prior, axis=1, keepdims=True)
    return prior.astype(np.float32), support


def hint_top1(hints, sample_id: int, n_actions: int, rng: np.random.Generator) -> int:
    row = hints.getrow(int(sample_id))
    if row.nnz == 0:
        return int(rng.integers(0, n_actions))
    best = np.flatnonzero(row.data == row.data.max())
    pick = int(best[int(rng.integers(0, len(best)))])
    return int(row.indices[pick])


def pretrain_cbli_model(
    model: Bilinear,
    data: SyntheticData,
    actions: torch.Tensor,
    hints,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=args.cbli_pretrain_lr)
    xs_all = data.xs[: min(args.cbli_pretrain_samples, len(data.texts))].to(device)
    sample_ids = list(range(xs_all.shape[0]))
    dense = torch.zeros(xs_all.shape[0], data.n_actions, dtype=torch.float32, device=device)
    for i, sample_id in enumerate(sample_ids):
        row = hints.getrow(sample_id)
        if row.nnz:
            dense[i, torch.tensor(row.indices, dtype=torch.long, device=device)] = torch.tensor(
                row.data,
                dtype=torch.float32,
                device=device,
            )
    loss_fn = torch.nn.MSELoss()
    for _ in range(args.cbli_pretrain_epochs):
        perm = torch.randperm(xs_all.shape[0], device=device)
        for start in range(0, xs_all.shape[0], args.batch_size):
            idx = perm[start : start + args.batch_size]
            opt.zero_grad()
            logits = model(args.context_scale * xs_all[idx], actions)
            pred = torch.softmax(logits, dim=1)
            loss = loss_fn(pred, dense[idx])
            loss.backward()
            opt.step()


def effective_lambda(args: argparse.Namespace, total_seen: int, total_rounds: int) -> float:
    # Schedules follow Section 4.2 of the paper with C_sqrt = C_lin = lambda_0,
    # lambda_max = lambda_prior (= lambda_0) and lambda_min = lambda_final.
    lam_max = float(args.lambda_prior)
    lam_min = float(getattr(args, "lambda_final", 0.0))
    schedule = getattr(args, "lambda_schedule", "constant")
    if schedule == "constant":
        return lam_max
    t = max(int(total_seen), 1)
    horizon = max(int(total_rounds), 1)
    if schedule == "linear_decay":
        # lambda_t = clip(C_lin * (1 - t/T), lambda_min, lambda_max)
        value = lam_max * (1.0 - t / float(horizon))
    elif schedule == "sqrt_decay":
        # lambda_t = clip(C_sqrt / sqrt(t), lambda_min, lambda_max)
        value = lam_max / math.sqrt(t)
    elif schedule == "sqrt_decay_warmup":
        # Warm-up-calibrated sqrt schedule: stays ~lambda_0 for t <~ t0 then
        # decays as O(1/sqrt(t)). Equivalent to C_sqrt = lambda_0 * sqrt(t0).
        t0 = float(getattr(args, "lambda_sqrt_tzero", 1000.0))
        value = lam_max * math.sqrt(t0 / (t0 + t))
    elif schedule == "sqrt_decay_horizon":
        # Horizon-relative sqrt: lambda_t = lambda_0 * sqrt(1 - t/T), the sqrt
        # mirror of Linear-decay. Retains the prior longer (sqrt(x) >= x) and
        # fully removes it by the final round.
        progress = min(max(t / float(horizon), 0.0), 1.0)
        value = lam_max * math.sqrt(1.0 - progress)
    else:
        raise ValueError(f"unsupported lambda_schedule {schedule}")
    return float(min(lam_max, max(lam_min, value)))


def run_adaptive_method(
    method: str,
    data: SyntheticData,
    hints,
    args: argparse.Namespace,
    output_dir: Path,
    seed: int,
) -> dict:
    set_seed(seed)
    rng = np.random.default_rng(seed + 7919)
    device = resolve_device(args.device)
    actions = build_actions(data, device, args.rank)
    indices = make_indices(len(data.texts), seed, args.max_rounds)
    loader = torch.utils.data.DataLoader(
        IndexedDataset(data, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_rows,
    )
    learner_kind = {
        "linucb_base": "linucb",
        "spanner_greedy": "spanner_greedy",
        "squarecb_base": "squarecb",
        "neural_ts_base": "neural_ts",
        "spice": "linucb",
        "cbli": "linucb",
        "chen": "chen",
    }[method]

    model: Bilinear | None = None
    neural_model: NeuralPairScorer | None = None
    if learner_kind == "neural_ts":
        neural_model = NeuralPairScorer(data.xs.shape[1], actions.shape[1], args.neural_hidden_dim).to(device)
        opt = torch.optim.Adam(neural_model.parameters(), lr=args.neural_lr)
    else:
        model = Bilinear(data.xs.shape[1], actions.shape[1], device=device)
        if method == "cbli":
            pretrain_cbli_model(model, data, actions, hints, args, device)
        opt = torch.optim.Adam(model.parameters(), lr=args.init_lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda t: math.sqrt(args.tzero) / math.sqrt(args.tzero + t),
    )
    sampler = SpannerEG(actions=actions, epsilon=args.epsilon, tzero=args.epsilon_tzero)
    corral = (
        CorralFastIGW(eta=args.corral_eta, nalgos=2, min_prob=args.corral_min_prob, device=device)
        if method == "chen"
        else None
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    action_counts = torch.zeros(data.n_actions, dtype=torch.float32, device=device)
    rows: list[dict] = []
    total_reward = 0.0
    total_seen = 0
    start_time = time.time()

    for sample_ids, xs, ys in loader:
        xs = xs.to(device)
        ys = ys.to(device)
        sample_ids_list = [int(v) for v in sample_ids.tolist()]
        opt.zero_grad()
        if learner_kind == "neural_ts":
            assert neural_model is not None
            base_scores = neural_model(args.context_scale * xs, actions)
        else:
            assert model is not None
            base_scores = model(args.context_scale * xs, actions)
        select_scores = base_scores
        if method == "spice":
            prior_np, _ = dense_prior_from_hints(
                hints,
                sample_ids_list,
                data.n_actions,
                prior_eps=args.prior_eps,
                prior_form="log",
            )
            prior = torch.from_numpy(prior_np).to(device)
            lambda_now = effective_lambda(args, total_seen, len(loader.dataset))
            select_scores = base_scores + lambda_now * prior
        with torch.no_grad():
            if learner_kind == "spanner_greedy":
                sample = sampler.sample(select_scores)
            elif learner_kind == "linucb":
                ucb = args.linucb_alpha / torch.sqrt(action_counts + 1.0)
                sample = torch.argmax(select_scores + ucb.reshape(1, -1), dim=1)
                action_counts.scatter_add_(0, sample, torch.ones_like(sample, dtype=torch.float32))
            elif learner_kind == "squarecb":
                sample = squarecb_sample(select_scores, args.squarecb_gamma, args.squarecb_max_other_mass)
            elif learner_kind == "neural_ts":
                noise = args.neural_noise / math.sqrt(total_seen + 1.0)
                sample = torch.argmax(select_scores + noise * torch.randn_like(select_scores), dim=1)
            elif learner_kind == "chen":
                assert corral is not None
                bandit_sample = sampler.sample(base_scores)
                algo, invpalgo = corral.sample_algo(int(xs.shape[0]))
                lm = torch.tensor(
                    [hint_top1(hints, sid, data.n_actions, rng) for sid in sample_ids_list],
                    dtype=torch.long,
                    device=device,
                )
                sample = corral.sample(algo, lm, bandit_sample)
            else:
                raise ValueError(learner_kind)
            reward = reward_for_actions(sample, ys)
        sample_logits = torch.gather(base_scores, dim=1, index=sample.unsqueeze(1))
        loss = loss_fn(sample_logits, reward)
        loss.backward()
        opt.step()
        scheduler.step()
        if method == "chen":
            assert corral is not None
            corral.update(algo, invpalgo, reward)
        batch_reward = float(torch.sum(reward).item())
        for i, sid in enumerate(sample_ids_list):
            total_reward += float(reward[i].item())
            total_seen += 1
            rows.append(
                {
                    "round": total_seen,
                    "sample_id": sid,
                    "method": method,
                    "seed": seed,
                    "action": int(sample[i].detach().cpu().item()),
                    "labels": " ".join(str(v) for v in data.labels_for(sid)),
                    "reward": float(reward[i].item()),
                    "cumulative_reward": total_reward,
                    "avg_reward": total_reward / max(total_seen, 1),
                    "regret": total_seen - total_reward,
                    "loss": float(loss.detach().cpu().item()),
                }
            )
        if total_seen and total_seen % args.log_interval == 0:
            print(f"[{method} seed={seed}] t={total_seen} hit_rate={total_reward / total_seen:.4f}", flush=True)
    return write_run_result(
        output_dir,
        method,
        seed,
        rows,
        start_time,
        extra={
            "lambda_prior": args.lambda_prior,
            "lambda_schedule": getattr(args, "lambda_schedule", "constant"),
            "lambda_final": float(getattr(args, "lambda_final", 0.0)),
        },
    )


def run_llm_argmax(data: SyntheticData, hints, args: argparse.Namespace, output_dir: Path, seed: int) -> dict:
    rng = np.random.default_rng(seed + 991)
    indices = make_indices(len(data.texts), seed, args.max_rounds)
    rows = []
    total_reward = 0.0
    start_time = time.time()
    for round_no, sid in enumerate(indices, start=1):
        action = hint_top1(hints, sid, data.n_actions, rng)
        reward = 1.0 if action in set(data.labels_for(sid)) else 0.0
        total_reward += reward
        rows.append(
            {
                "round": round_no,
                "sample_id": sid,
                "method": "llm_argmax",
                "seed": seed,
                "action": action,
                "labels": " ".join(str(v) for v in data.labels_for(sid)),
                "reward": reward,
                "cumulative_reward": total_reward,
                "avg_reward": total_reward / round_no,
                "regret": round_no - total_reward,
            }
        )
    return write_run_result(output_dir, "llm_argmax", seed, rows, start_time)


def run_llm_explore(data: SyntheticData, hints, args: argparse.Namespace, output_dir: Path) -> list[dict]:
    max_k = max(args.llm_explore_ks)
    top, sizes = build_top_candidates(hints, max_k)
    out = []
    for k in args.llm_explore_ks:
        for seed in args.seeds:
            rng = np.random.default_rng(seed + 20260225 + 1009 * int(k))
            counts = np.zeros(data.n_actions, dtype=np.int64)
            reward_sums = np.zeros(data.n_actions, dtype=np.float64)
            indices = make_indices(len(data.texts), seed, args.max_rounds)
            rows = []
            total_reward = 0.0
            start_time = time.time()
            for round_no, sid in enumerate(indices, start=1):
                size = int(sizes[sid])
                if size <= 0:
                    action = int(rng.integers(0, data.n_actions))
                    candidate_count = 0
                else:
                    candidates = top[sid, : min(k, size)].astype(np.int64, copy=False)
                    action = choose_ucb1(candidates, counts, reward_sums, round_no - 1, rng)
                    candidate_count = len(candidates)
                reward = 1.0 if action in set(data.labels_for(sid)) else 0.0
                counts[action] += 1
                reward_sums[action] += reward
                total_reward += reward
                rows.append(
                    {
                        "round": round_no,
                        "sample_id": sid,
                        "method": f"llm_explore_k{k}",
                        "seed": seed,
                        "llm_explore_k": k,
                        "action": action,
                        "labels": " ".join(str(v) for v in data.labels_for(sid)),
                        "reward": reward,
                        "cumulative_reward": total_reward,
                        "avg_reward": total_reward / round_no,
                        "regret": round_no - total_reward,
                        "candidate_count": candidate_count,
                    }
                )
            out.append(write_run_result(output_dir, f"llm_explore_k{k}", seed, rows, start_time, extra={"llm_explore_k": k}))
    return out


def build_top_candidates(matrix, max_k: int) -> tuple[np.ndarray, np.ndarray]:
    top = np.full((matrix.shape[0], max_k), -1, dtype=np.int32)
    sizes = np.zeros(matrix.shape[0], dtype=np.int16)
    for row in range(matrix.shape[0]):
        start, end = int(matrix.indptr[row]), int(matrix.indptr[row + 1])
        if start == end:
            continue
        row_indices = matrix.indices[start:end]
        row_data = matrix.data[start:end]
        order = np.lexsort((row_indices, -row_data))
        take = min(max_k, int(order.shape[0]))
        top[row, :take] = row_indices[order[:take]].astype(np.int32, copy=False)
        sizes[row] = take
    return top, sizes


def choose_ucb1(candidates: np.ndarray, counts: np.ndarray, reward_sums: np.ndarray, total_pulls: int, rng) -> int:
    candidate_counts = counts[candidates]
    untried = candidates[candidate_counts == 0]
    if untried.size:
        return int(untried[int(rng.integers(0, untried.size))])
    means = reward_sums[candidates] / candidate_counts
    bonuses = np.sqrt((2.0 * math.log(max(total_pulls, 2))) / candidate_counts)
    scores = means + bonuses
    best = np.flatnonzero(scores == scores.max())
    return int(candidates[int(best[int(rng.integers(0, best.size))])])


def write_run_result(output_dir: Path, method: str, seed: int, rows: Sequence[dict], start_time: float, extra: dict | None = None) -> dict:
    rewards_dir = output_dir / "rewards"
    rewards_dir.mkdir(parents=True, exist_ok=True)
    path = rewards_dir / f"rewards_{method}_seed{seed}.csv"
    write_csv(path, rows)
    rounds = len(rows)
    cumulative = float(rows[-1]["cumulative_reward"]) if rows else 0.0
    result = {
        "run_id": f"{method}_seed{seed}",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "method": method,
        "seed": seed,
        "rounds": rounds,
        "cumulative_reward": cumulative,
        "avg_reward": cumulative / max(rounds, 1),
        "hit_rate": cumulative / max(rounds, 1),
        "regret": rounds - cumulative,
        "rewards_path": str(path),
        "elapsed_seconds": time.time() - start_time,
    }
    if extra:
        result.update(extra)
    meta_path = path.with_suffix(".json")
    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def run_methods(args: argparse.Namespace) -> None:
    data = load_dataset(args.dataset_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hints = sparse.load_npz(args.hints).tocsr()
    planned = min(int(args.max_rounds or len(data.texts)), len(data.texts))
    if hints.shape[0] < planned:
        raise ValueError(f"hint rows {hints.shape[0]} < planned rows {planned}")
    if hints.shape[0] < len(data.texts):
        data = subset_data(data, hints.shape[0])
    methods = args.methods or [method for _, _, method in TABLE_METHOD_ORDER]
    summary_rows = []
    for method in methods:
        if method == "llm_explore":
            summary_rows.extend(run_llm_explore(data, hints, args, output_dir))
            continue
        for seed in args.seeds:
            if method == "llm_argmax":
                summary_rows.append(run_llm_argmax(data, hints, args, output_dir, seed))
            else:
                summary_rows.append(run_adaptive_method(method, data, hints, args, output_dir, seed))
    existing = []
    summary_path = output_dir / "summary_per_seed.csv"
    if summary_path.exists() and args.append_summary:
        existing = read_csv(summary_path)
    write_csv(summary_path, existing + summary_rows)
    aggregate(args)


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def aggregate(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    rows = read_csv(output_dir / "summary_per_seed.csv")
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["method"], []).append(row)
    summary_rows = []
    for method, group in sorted(groups.items()):
        rewards = np.asarray([float(row["avg_reward"]) for row in group], dtype=np.float64)
        regrets = np.asarray([float(row["regret"]) for row in group], dtype=np.float64)
        summary_rows.append(
            {
                "method": method,
                "seeds": len(group),
                "rounds": int(float(group[0]["rounds"])) if group else 0,
                "avg_reward_mean": float(np.mean(rewards)),
                "avg_reward_std": float(np.std(rewards)),
                "hit_rate_mean": float(np.mean(rewards)),
                "hit_rate_std": float(np.std(rewards)),
                "regret_mean": float(np.mean(regrets)),
                "regret_std": float(np.std(regrets)),
            }
        )
    write_csv(output_dir / "summary.csv", summary_rows)
    summary_by_method = {row["method"]: row for row in summary_rows}
    best_llm_explore = None
    for row in summary_rows:
        if not row["method"].startswith("llm_explore_k"):
            continue
        k = int(row["method"].replace("llm_explore_k", ""))
        value = float(row["avg_reward_mean"])
        if best_llm_explore is None or value > float(best_llm_explore["avg_reward_mean"]):
            best_llm_explore = dict(row, selected_k=k)
    final_rows = []
    for label, family, method in TABLE_METHOD_ORDER:
        source_method = method
        row = summary_by_method.get(method)
        selected_k = ""
        if method == "llm_explore":
            row = best_llm_explore
            source_method = row["method"] if row else method
            selected_k = row.get("selected_k", "") if row else ""
        if row is None:
            final_rows.append(
                {
                    "label": label,
                    "family": family,
                    "method": method,
                    "source_method": source_method,
                    "selected_k": selected_k,
                    "seeds": 0,
                    "rounds": 0,
                    "avg_reward_mean": "nan",
                    "avg_reward_std": "nan",
                    "cell": "nan",
                }
            )
        else:
            mean = float(row["avg_reward_mean"])
            std = float(row["avg_reward_std"])
            final_rows.append(
                {
                    "label": label,
                    "family": family,
                    "method": method,
                    "source_method": source_method,
                    "selected_k": selected_k,
                    "seeds": row["seeds"],
                    "rounds": row["rounds"],
                    "avg_reward_mean": mean,
                    "avg_reward_std": std,
                    "cell": f"{mean:.4f}±{std:.4f}",
                }
            )
    write_csv(output_dir / "final_table.csv", final_rows)
    print(f"wrote {output_dir / 'final_table.csv'}", flush=True)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, required=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthetic dataset Table 1 experiment runner.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    build = sub.add_parser("build-hints")
    add_common_args(build)
    build.add_argument("--limit", type=int, default=None)
    build.add_argument("--backend", choices=["qwen", "heuristic", "api"], default="qwen")
    build.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    build.add_argument("--embedding-model", type=Path, default=DEFAULT_EMBEDDING_MODEL)
    build.add_argument("--seed", type=int, default=20260527)
    build.add_argument("--llm-batch-size", type=int, default=32)
    build.add_argument("--embedding-batch-size", type=int, default=128)
    build.add_argument("--max-keywords", type=int, default=10)
    build.add_argument("--max-context-chars", type=int, default=1800)
    build.add_argument("--tensor-parallel-size", type=int, default=1)
    build.add_argument("--gpu-memory-utilization", type=float, default=0.86)
    build.add_argument("--max-model-len", type=int, default=4096)
    build.add_argument("--max-tokens", type=int, default=96)
    build.add_argument("--dtype", default="float16")
    build.add_argument("--quantization", default=None)
    build.add_argument("--hint-top-k", type=int, default=4)
    build.add_argument("--tau", type=float, default=0.1)
    build.add_argument("--exact-match-boost", type=float, default=5.0)
    build.add_argument("--use-tqdm", action="store_true")
    build.add_argument("--force", action="store_true")
    build.add_argument("--api-sites", type=Path, default=None)
    build.add_argument("--api-site-indices", nargs="+", default=None, help="API site indices to run, or 'all'.")
    build.add_argument("--api-shard-over-selected", action="store_true")
    build.add_argument("--api-generate-only", action="store_true", help="Only call APIs and append success logs.")
    build.add_argument("--api-finalize-only", action="store_true", help="Only merge API success logs and build hints.")
    build.add_argument("--api-log-every", type=int, default=100, help="Progress interval per API site worker.")

    run = sub.add_parser("run")
    add_common_args(run)
    run.add_argument("--hints", type=Path, required=True)
    run.add_argument("--methods", nargs="+", choices=[m for _, _, m in TABLE_METHOD_ORDER], default=None)
    run.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    run.add_argument("--max-rounds", type=int, default=None)
    run.add_argument("--batch-size", type=int, default=32)
    run.add_argument("--device", default="auto")
    run.add_argument("--rank", type=int, default=50)
    run.add_argument("--init-lr", type=float, default=1 / 3)
    run.add_argument("--tzero", type=float, default=1000.0)
    run.add_argument("--epsilon", type=float, default=1.0)
    run.add_argument("--epsilon-tzero", type=float, default=10.0)
    run.add_argument("--context-scale", type=float, default=1e-4)
    run.add_argument("--linucb-alpha", type=float, default=0.25)
    run.add_argument("--squarecb-gamma", type=float, default=10.0)
    run.add_argument("--squarecb-max-other-mass", type=float, default=0.5)
    run.add_argument("--neural-hidden-dim", type=int, default=128)
    run.add_argument("--neural-lr", type=float, default=1e-3)
    run.add_argument("--neural-noise", type=float, default=0.1)
    run.add_argument("--lambda-prior", type=float, default=0.10)
    run.add_argument(
        "--lambda-schedule",
        choices=["constant", "linear_decay", "sqrt_decay", "sqrt_decay_warmup", "sqrt_decay_horizon"],
        default="constant",
    )
    run.add_argument("--lambda-final", type=float, default=1e-4)
    run.add_argument("--lambda-sqrt-tzero", type=float, default=1000.0)
    run.add_argument("--prior-eps", type=float, default=1e-8)
    run.add_argument("--corral-eta", type=float, default=0.05)
    run.add_argument("--corral-min-prob", type=float, default=0.2)
    run.add_argument("--cbli-pretrain-samples", type=int, default=2000)
    run.add_argument("--cbli-pretrain-epochs", type=int, default=20)
    run.add_argument("--cbli-pretrain-lr", type=float, default=1e-2)
    run.add_argument("--llm-explore-ks", nargs="+", type=int, default=[1, 2, 3, 4])
    run.add_argument("--log-interval", type=int, default=1000000)
    run.add_argument("--append-summary", action="store_true")

    aggregate_parser = sub.add_parser("aggregate")
    add_common_args(aggregate_parser)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "build-hints":
        build_hints(args)
    elif args.cmd == "run":
        run_methods(args)
    elif args.cmd == "aggregate":
        aggregate(args)
    else:
        raise ValueError(args.cmd)


if __name__ == "__main__":
    main()
