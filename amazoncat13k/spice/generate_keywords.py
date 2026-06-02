from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common import append_manifest, ensure_online_samples, load_config, normalize_keywords


PROMPT_TEMPLATE = """Given this product description, what product categories does it likely
belong to? List 5-10 category keywords or phrases. Output only a JSON
array of strings, no explanation.

Product description: "{context}"
"""


def parse_keywords(text: str, *, max_keywords: int) -> tuple[list[str], bool, str]:
    raw = text.strip()
    candidates = [raw]
    match = re.search(r"\[[\s\S]*?\]", raw)
    if match:
        candidates.append(match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, list):
                keywords = normalize_keywords([str(x) for x in parsed], max_keywords=max_keywords)
                if keywords:
                    return keywords, True, "json"
            if isinstance(parsed, dict):
                for value in parsed.values():
                    if isinstance(value, list):
                        keywords = normalize_keywords([str(x) for x in value], max_keywords=max_keywords)
                        if keywords:
                            return keywords, True, "json_dict"
        except Exception:
            pass

    quoted = re.findall(r'"([^"]{2,80})"', raw)
    keywords = normalize_keywords(quoted, max_keywords=max_keywords)
    if keywords:
        return keywords, True, "quoted_regex"
    return [], False, "fallback"


def make_prompt(context: str, *, max_context_chars: int) -> str:
    context = re.sub(r"\s+", " ", context).strip()
    if len(context) > max_context_chars:
        context = context[:max_context_chars]
    return PROMPT_TEMPLATE.format(context=context.replace('"', '\\"'))


def heuristic_keywords(context: str, fallback: list[str], *, max_keywords: int) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z&/-]{2,}", context.lower())
    stop = {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "from",
        "are",
        "you",
        "your",
        "includes",
        "product",
        "book",
        "new",
    }
    counts: dict[str, int] = {}
    for word in words:
        if word in stop:
            continue
        counts[word] = counts.get(word, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    keywords = [word for word, _ in ranked[:max_keywords]]
    if not keywords:
        keywords = fallback[:max_keywords]
    return normalize_keywords(keywords, max_keywords=max_keywords)


def load_existing_ids(path: Path) -> set[int]:
    ids: set[int] = set()
    if not path.exists():
        return ids
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            try:
                ids.add(int(json.loads(line)["sample_id"]))
            except Exception:
                continue
    return ids


def run_qwen(samples, args, config):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    def render_prompt(context: str) -> str:
        prompt = make_prompt(context, max_context_chars=args.max_context_chars)
        messages = [
            {"role": "system", "content": "You output only valid JSON arrays."},
            {"role": "user", "content": prompt},
        ]
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return prompt

    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        dtype=args.dtype,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=args.seed)
    fallback = list(config["hint"].get("parse_fallback_keywords", []))

    for start in range(0, len(samples), args.batch_size):
        batch = samples[start : start + args.batch_size]
        prompts = [render_prompt(sample.context) for sample in batch]
        outputs = llm.generate(prompts, sampling, use_tqdm=True)
        for sample, output in zip(batch, outputs):
            text = output.outputs[0].text if output.outputs else ""
            keywords, parse_success, parse_method = parse_keywords(text, max_keywords=args.max_keywords)
            if not keywords:
                keywords = heuristic_keywords(sample.context, fallback, max_keywords=args.max_keywords)
            yield {
                "sample_id": sample.sample_id,
                "uid": sample.uid,
                "keywords": keywords,
                "parse_success": bool(parse_success),
                "parse_method": parse_method,
                "raw_output": text.strip(),
            }


def run_heuristic(samples, args, config):
    fallback = list(config["hint"].get("parse_fallback_keywords", []))
    for sample in samples:
        keywords = heuristic_keywords(sample.context, fallback, max_keywords=args.max_keywords)
        yield {
            "sample_id": sample.sample_id,
            "uid": sample.uid,
            "keywords": keywords,
            "parse_success": True,
            "parse_method": "heuristic",
            "raw_output": json.dumps(keywords),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--samples", default="../data/online_samples.jsonl")
    parser.add_argument("--output", default="llm_hint/llm_keywords.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--backend", choices=["qwen", "heuristic"], default="qwen")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-keywords", type=int, default=None)
    parser.add_argument("--max-context-chars", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.86)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = load_config(args.config)
    args.model_path = args.model_path or config["paths"]["qwen_model"]
    args.batch_size = args.batch_size or int(config["hint"]["llm_batch_size"])
    args.max_keywords = args.max_keywords or int(config["hint"]["max_keywords"])
    args.max_context_chars = args.max_context_chars or int(config["samples"]["max_context_chars"])
    limit = args.limit or int(config["samples"]["num_rounds"])

    samples = ensure_online_samples(config, args.samples, limit=limit)
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must be in [0, num_shards)")
    if args.num_shards > 1:
        samples = [sample for idx, sample in enumerate(samples) if idx % args.num_shards == args.shard_index]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = load_existing_ids(out_path) if args.resume else set()
    pending = [sample for sample in samples if sample.sample_id not in done_ids]
    mode = "a" if args.resume and out_path.exists() else "w"

    generator = run_qwen(pending, args, config) if args.backend == "qwen" else run_heuristic(pending, args, config)
    with open(out_path, mode, encoding="utf-8") as handle:
        for row in generator:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
    append_manifest(out_path, kind="keywords", note=f"{args.backend}, limit={limit}")


if __name__ == "__main__":
    main()
