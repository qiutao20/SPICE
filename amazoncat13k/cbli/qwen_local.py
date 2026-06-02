# Copyright (c) 2024-present Royal Bank of Canada.
# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in
# the root directory of this source tree.

"""Local Qwen utilities for LLM-generated bandit priors.

The upstream reproduction code used hosted chat and embedding APIs.  This
module keeps the same conceptual interface while using a locally cached
Qwen2.5 model for both generation and text embeddings.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_QWEN_MODEL_PATH = (
    "Qwen/Qwen2.5-7B-Instruct"
)
DEFAULT_SEED = 20240513
EMBEDDING_SIZE = 64


def stable_int_hash(value: str, modulo: int = 2**31 - 1) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % modulo


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def is_local_qwen_model(model: str | None) -> bool:
    return (model or "").lower() in {"qwen", "local-qwen", "qwen2.5", "qwen2.5-7b"}


class JsonlPromptCache:
    """Append-only JSONL cache keyed by model settings and prompt text."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.records: dict[str, dict[str, Any]] = {}
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = record.get("key")
                if key:
                    self.records[key] = record

    @staticmethod
    def make_key(
        *,
        task: str,
        prompt: str,
        model_path: str,
        seed: int,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
    ) -> str:
        payload = {
            "task": task,
            "prompt": prompt,
            "model_path": model_path,
            "seed": seed,
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        return self.records.get(key)

    def put(self, record: dict[str, Any]) -> None:
        key = record["key"]
        self.records[key] = record
        if self.path is None:
            return
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


class LocalQwen:
    """Lazy single-GPU Qwen loader with chat completion and embeddings."""

    def __init__(self, model_path: str = DEFAULT_QWEN_MODEL_PATH):
        self.model_path = model_path
        self._tokenizer = None
        self._model = None
        self._device = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Local Qwen model not found: {self.model_path}")

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self._device == "cuda" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
            local_files_only=True,
        )
        self._model.to(self._device)
        self._model.eval()
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

    @property
    def tokenizer(self):
        self._load()
        return self._tokenizer

    @property
    def model(self):
        self._load()
        return self._model

    @property
    def device(self) -> str:
        self._load()
        return self._device

    def complete(
        self,
        prompt: str,
        *,
        seed: int = DEFAULT_SEED,
        temperature: float = 0.5,
        top_p: float = 0.9,
        max_new_tokens: int = 512,
    ) -> str:
        import torch

        set_global_seed(seed)
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
        do_sample = temperature is not None and temperature > 0.0
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            generation_kwargs["temperature"] = temperature
            generation_kwargs["top_p"] = top_p
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                **generation_kwargs,
            )
        new_tokens = generated_ids[0, inputs.input_ids.shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def embed_texts(
        self,
        texts: list[str],
        *,
        embedding_size: int = EMBEDDING_SIZE,
        projection_seed: int = 13,
        batch_size: int = 8,
    ) -> list[list[float]]:
        import torch

        self._load()
        if not texts:
            return []

        hidden_size = int(self.model.config.hidden_size)
        rng = np.random.default_rng(projection_seed)
        projection = rng.normal(
            0.0, 1.0 / np.sqrt(embedding_size), size=(hidden_size, embedding_size)
        ).astype(np.float32)

        all_embeddings: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(self.device)
            with torch.inference_mode():
                outputs = self.model(**inputs, output_hidden_states=True)
                hidden = outputs.hidden_states[-1].float()
                mask = inputs.attention_mask.unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            projected = pooled.cpu().numpy().astype(np.float32).dot(projection)
            norms = np.linalg.norm(projected, axis=1, keepdims=True)
            projected = projected / np.maximum(norms, 1e-12)
            all_embeddings.extend(projected.astype(float).tolist())
        return all_embeddings


_LOCAL_QWEN: LocalQwen | None = None


def get_local_qwen(model_path: str = DEFAULT_QWEN_MODEL_PATH) -> LocalQwen:
    global _LOCAL_QWEN
    if _LOCAL_QWEN is None or _LOCAL_QWEN.model_path != model_path:
        _LOCAL_QWEN = LocalQwen(model_path)
    return _LOCAL_QWEN


def complete_with_cache(
    prompt: str,
    *,
    task: str,
    cache: JsonlPromptCache | None,
    model_path: str = DEFAULT_QWEN_MODEL_PATH,
    seed: int = DEFAULT_SEED,
    temperature: float = 0.5,
    top_p: float = 0.9,
    max_new_tokens: int = 512,
    parsed: Any | None = None,
    force: bool = False,
) -> dict[str, Any]:
    key = JsonlPromptCache.make_key(
        task=task,
        prompt=prompt,
        model_path=model_path,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
    )
    if cache is not None and not force:
        cached = cache.get(key)
        if cached is not None:
            return cached
    output = get_local_qwen(model_path).complete(
        prompt,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
    )
    record = {
        "key": key,
        "task": task,
        "prompt": prompt,
        "output": output,
        "parsed": parsed,
        "seed": seed,
        "temperature": temperature,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens,
        "model_path": model_path,
    }
    if cache is not None:
        cache.put(record)
    return record


def update_cached_parse(cache: JsonlPromptCache | None, record: dict[str, Any], parsed: Any) -> None:
    record["parsed"] = parsed
    if cache is None or cache.path is None:
        return
    # Keep the append-only audit trail while ensuring in-memory resume sees the
    # latest parse.
    cache.put(record)


def write_embedding_csv(path: str | Path, ids: list[int], embeddings: list[list[float]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        for row_id, embedding in zip(ids, embeddings):
            writer.writerow([row_id] + [f"{float(v):.10f}" for v in embedding])


def ensure_offline_api_keys_not_required() -> None:
    """Make API-key assumptions explicit in logs and fail only for Qwen setup."""

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
