from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Iterable, List, Optional

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from data_utils import load_dataset_or_synthetic

PROMPT = """You are an expert cloze completion assistant.
Infer keywords that help identify the missing entity marked by ____ in the sentence.
Return only a JSON array of 5-10 concise words or phrases. Do not include explanation.

Sentence: {context}
"""


def context_text(pre: object, post: object, max_chars: Optional[int]) -> str:
    text = f"{pre} ____ {post}".strip()
    if max_chars is not None and max_chars > 0 and len(text) > max_chars:
        half = max_chars // 2
        text = f"{text[:half]} ... {text[-half:]}"
    return text


def dedupe(items: Iterable[str], limit: Optional[int]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for item in items:
        value = re.sub(r"\s+", " ", str(item)).strip().strip("` ")
        if not value:
            continue
        key = value.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(value)
        if limit is not None and len(out) >= limit:
            break
    return out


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


def parse_keywords(text: str, max_keywords: Optional[int]) -> tuple[List[str], bool]:
    raw = strip_code_fence(text)
    candidates = [raw]
    array = first_json_array(raw)
    if array and array != raw:
        candidates.insert(0, array)
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return dedupe([x for x in parsed if isinstance(x, (str, int, float))], max_keywords), True
    quoted = []
    for match in re.finditer(r'''"([^"\n]+)"|'([^'\n]+)' ''', raw, flags=re.VERBOSE):
        quoted.append(match.group(1) or match.group(2))
    values = dedupe(quoted, max_keywords)
    return values, bool(values)


def batched(values: List[int], size: int) -> Iterable[List[int]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def existing_ids(path: Path) -> set[int]:
    done: set[int] = set()
    if not path.exists() or path.stat().st_size == 0:
        return done
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(int(json.loads(line)["sample_id"]))
            except Exception:
                continue
    return done


class VllmKeywordGenerator:
    def __init__(self, args: argparse.Namespace):
        from vllm import LLM, SamplingParams

        quantization = None if args.quantization.lower() in {"", "none", "null"} else args.quantization
        llm_kwargs = {
            "model": args.model_path,
            "trust_remote_code": True,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "quantization": quantization,
            "tensor_parallel_size": args.tensor_parallel_size,
        }
        if args.max_model_len:
            llm_kwargs["max_model_len"] = args.max_model_len
        self.llm = LLM(**llm_kwargs)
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

    def generate(self, prompts: List[str]) -> List[str]:
        rendered = [self._chat(prompt) for prompt in prompts]
        outputs = self.llm.generate(rendered, self.params, use_tqdm=False)
        return [item.outputs[0].text.strip() for item in outputs]


class TransformersKeywordGenerator:
    def __init__(self, args: argparse.Namespace):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_tokens = args.max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype="auto",
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if not torch.cuda.is_available():
            self.model.to("cpu")
        self.model.eval()

    def _chat(self, prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def generate(self, prompts: List[str]) -> List[str]:
        rendered = [self._chat(prompt) for prompt in prompts]
        inputs = self.tokenizer(rendered, padding=True, truncation=True, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output_ids[:, inputs["input_ids"].shape[1] :]
        return self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def make_generator(args: argparse.Namespace):
    if args.backend == "vllm":
        return VllmKeywordGenerator(args)
    if args.backend == "transformers":
        return TransformersKeywordGenerator(args)
    raise ValueError(f"unknown backend: {args.backend}")


def write_status(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LLM keyword hints for threshold5000")
    parser.add_argument("--dataset-path", default="../data/mydataset.5000.pickle.gz")
    parser.add_argument("--output", default="hints/llm_keywords.jsonl")
    parser.add_argument("--model-path", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    parser.add_argument("--quantization", default="none")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--max-context-chars", type=int, default=3000)
    parser.add_argument("--max-keywords", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--start-sample", type=int, default=0)
    parser.add_argument("--end-sample", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    status_path = output.with_suffix(".status.json")

    dataset = load_dataset_or_synthetic(args.dataset_path, synthetic=args.synthetic)
    total_available = len(dataset)
    start_sample = max(0, int(args.start_sample))
    end_sample = total_available if args.end_sample is None else min(int(args.end_sample), total_available)
    if end_sample < start_sample:
        raise ValueError(f"--end-sample ({end_sample}) must be >= --start-sample ({start_sample})")
    if args.max_samples is not None:
        end_sample = min(end_sample, start_sample + int(args.max_samples))
    target_ids = list(range(start_sample, end_sample))
    done = existing_ids(output) if args.resume else set()
    pending = [sample_id for sample_id in target_ids if sample_id not in done]

    write_status(status_path, {
        "state": "starting",
        "dataset_path": args.dataset_path,
        "output": str(output),
        "start_sample": start_sample,
        "end_sample": end_sample,
        "target_samples": len(target_ids),
        "already_done": len(done),
        "pending": len(pending),
        "model_path": args.model_path,
        "backend": args.backend,
        "updated_at": time.strftime("%F %T"),
    })

    generator = make_generator(args)
    mode = "a" if args.resume else "w"
    completed_now = 0
    parse_success_now = 0
    start = time.time()
    with output.open(mode, encoding="utf-8") as handle:
        for batch_ids in batched(pending, args.batch_size):
            prompts: List[str] = []
            contexts: List[str] = []
            for sample_id in batch_ids:
                _, _, pre, post, _ = dataset[int(sample_id)]
                ctx = context_text(pre, post, args.max_context_chars)
                contexts.append(ctx)
                prompts.append(PROMPT.format(context=ctx))
            raw_outputs = generator.generate(prompts)
            for sample_id, ctx, raw in zip(batch_ids, contexts, raw_outputs):
                keywords, parsed = parse_keywords(raw, args.max_keywords)
                ok = bool(parsed and keywords)
                parse_success_now += int(ok)
                handle.write(json.dumps({
                    "sample_id": int(sample_id),
                    "keywords": keywords,
                    "parse_success": ok,
                    "raw_output": raw,
                }, ensure_ascii=False) + "\n")
            handle.flush()
            completed_now += len(batch_ids)
            elapsed = max(time.time() - start, 1e-9)
            done_total = len(done) + completed_now
            rate = completed_now / elapsed
            remaining = max(len(target_ids) - done_total, 0)
            write_status(status_path, {
                "state": "running" if remaining else "complete",
                "dataset_path": args.dataset_path,
                "output": str(output),
                "start_sample": start_sample,
                "end_sample": end_sample,
                "target_samples": len(target_ids),
                "done_total": done_total,
                "completed_this_run": completed_now,
                "parse_success_this_run": parse_success_now,
                "pending_remaining": remaining,
                "samples_per_second_this_run": rate,
                "eta_seconds": remaining / rate if rate > 0 else None,
                "updated_at": time.strftime("%F %T"),
            })
            print(f"llm_keywords {done_total}/{len(target_ids)} | this_run={completed_now} | rate={rate:.2f}/s", flush=True)


if __name__ == "__main__":
    main()
