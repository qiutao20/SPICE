from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wiki10_common import (  # noqa: E402
    DEFAULT_HINT_DIR,
    DEFAULT_RESULTS,
    dataset_raw_sample_id,
    filter_summary_fields,
    label_names,
    load_dataset_for_args,
    load_hint_matrix_for_dataset,
    make_indices,
    positive_labels,
    read_csv,
    reward_for_action,
    to_numpy,
    write_csv,
)


METHOD = "cbli_direct_pref"
DEFAULT_QWEN = Path("Qwen/Qwen2.5-7B-Instruct")


def truncate_context(text: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    half = max_chars // 2
    return f"{text[:half]} ... {text[-half:]}"


def project_features(x: np.ndarray, *, feature_dim: int, seed: int, normalize: bool, bias: bool) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if 0 < int(feature_dim) < x.shape[1]:
        rng = np.random.default_rng(seed)
        proj = rng.normal(
            0.0,
            1.0 / np.sqrt(float(feature_dim)),
            size=(x.shape[1], feature_dim),
        ).astype(np.float32)
        x = x @ proj
    if normalize:
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    if bias:
        x = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float32)], axis=1)
    return np.ascontiguousarray(x, dtype=np.float32)


def candidate_ids_for_row(
    hint_matrix,
    sample_id: int,
    candidate_count: int,
) -> list[int]:
    row = hint_matrix.getrow(int(sample_id))
    if row.nnz == 0:
        return []
    order = np.argsort(row.data)[::-1]
    out = []
    for i in order:
        label_id = int(row.indices[i])
        out.append(label_id)
        if len(out) >= int(candidate_count):
            break
    return out


def cbli_prompt(context: str, candidates: Sequence[str]) -> str:
    numbered = "\n".join(f"{i}. {name}" for i, name in enumerate(candidates))
    return (
        "You are an expert Wiki10-31K multi-label article tagging judge.\n"
        "Score each candidate tag by how relevant it is for the article.\n"
        "Use integer scores from 0 to 100. Multiple tags may be relevant.\n"
        "Return only a JSON array of numbers in the same order as the candidates.\n\n"
        f"Article:\n{context}\n\nCandidates:\n{numbered}\n\nJSON scores:"
    )


def parse_score_array(raw: str, n_candidates: int) -> tuple[bool, list[float]]:
    def fit(values: Sequence[float]) -> list[float]:
        out = [float(v) for v in values[:n_candidates]]
        out.extend([0.0] * (n_candidates - len(out)))
        return out

    text = raw.strip()
    decoder = json.JSONDecoder()
    for start, ch in enumerate(text):
        if ch not in "[{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list) and 0 < len(parsed) <= n_candidates:
            try:
                return True, fit([float(v) for v in parsed])
            except (TypeError, ValueError):
                continue
        if isinstance(parsed, dict):
            values = []
            ok = True
            for i in range(n_candidates):
                value = parsed.get(str(i), parsed.get(i))
                if value is None:
                    ok = False
                    break
                try:
                    values.append(float(value))
                except (TypeError, ValueError):
                    ok = False
                    break
            if ok:
                return True, fit(values)
    nums = re.findall(r"(?<![\w.-])(?:100|[0-9]{1,2})(?:\.0+)?(?![\w.-])", text)
    if 0 < len(nums) <= n_candidates:
        return True, fit([float(v) for v in nums])
    return False, [0.0] * n_candidates


def normalize_scores(values: Sequence[float]) -> list[float]:
    clipped = np.clip(np.asarray(values, dtype=np.float64), 0.0, 100.0)
    total = float(clipped.sum())
    if total <= 1e-12:
        return [1.0 / len(clipped) for _ in clipped]
    return (clipped / total).astype(float).tolist()


class BatchedQwenGenerator:
    def __init__(self, model_path: Path, *, batch_size: int, max_new_tokens: int):
        from transformers import AutoModelForCausalLM, AutoTokenizer, logging

        logging.set_verbosity_error()
        self.batch_size = int(batch_size)
        self.max_new_tokens = int(max_new_tokens)
        self.backend = "hf"
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            local_files_only=True,
        )
        self.tokenizer.padding_side = "left"
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_path),
                torch_dtype=dtype,
                trust_remote_code=True,
                local_files_only=True,
            )
        except ImportError as exc:
            if "optimum" not in str(exc).lower():
                raise
            self._init_vllm(model_path)
            return
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _init_vllm(self, model_path: Path) -> None:
        from vllm import LLM, SamplingParams

        self.backend = "vllm"
        quantization = "gptq" if "GPTQ" in str(model_path).upper() else None
        self.llm = LLM(
            model=str(model_path),
            trust_remote_code=True,
            gpu_memory_utilization=0.75,
            tensor_parallel_size=1,
            quantization=quantization,
            max_model_len=4096,
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.params = SamplingParams(temperature=0.0, max_tokens=self.max_new_tokens)

    def _chat(self, prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def generate(self, prompts: Sequence[str]) -> list[str]:
        outputs: list[str] = []
        for start in range(0, len(prompts), self.batch_size):
            batch_prompts = prompts[start : start + self.batch_size]
            texts = [self._chat(p) for p in batch_prompts]
            if self.backend == "vllm":
                generated = self.llm.generate(texts, self.params, use_tqdm=False)
                outputs.extend([item.outputs[0].text.strip() for item in generated])
                continue
            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(self.device)
            input_len = int(inputs.input_ids.shape[1])
            with torch.inference_mode():
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            for row in generated:
                outputs.append(self.tokenizer.decode(row[input_len:], skip_special_tokens=True).strip())
        return outputs


def aggregate_summary(summary_path: Path, output_path: Path) -> None:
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


def build_pretrain_sequence(dataset, hints, args: argparse.Namespace) -> list[int]:
    sequence = []
    rng = np.random.default_rng(args.pretrain_seed)
    attempts = 0
    while len(sequence) < args.pretrain_samples and attempts < max(1000, args.pretrain_samples * 50):
        sample_id = int(rng.integers(0, len(dataset)))
        attempts += 1
        if candidate_ids_for_row(hints, dataset_raw_sample_id(dataset, sample_id), args.candidate_count):
            sequence.append(sample_id)
    if len(sequence) >= args.pretrain_samples:
        return sequence
    nonempty = [
        sample_id
        for sample_id in range(len(dataset))
        if candidate_ids_for_row(hints, dataset_raw_sample_id(dataset, sample_id), args.candidate_count)
    ]
    if not nonempty:
        raise RuntimeError("No candidate rows are available for CBLI pretraining")
    cursor = 0
    while len(sequence) < args.pretrain_samples:
        sequence.append(nonempty[cursor % len(nonempty)])
        cursor += 1
    return sequence


def load_cache(cache_path: Path) -> dict[str, dict]:
    cached: dict[str, dict] = {}
    if not cache_path.exists():
        return cached
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            cached[row["key"]] = row
    return cached


def ensure_preferences(dataset, hints, names: list[str], sequence: list[int], args: argparse.Namespace, cache_path: Path) -> dict[int, dict]:
    cached = load_cache(cache_path)
    needed: list[tuple[str, int, list[int], list[str], str]] = []
    prefs: dict[int, dict] = {}
    for sample_id in sorted(set(sequence)):
        raw_sample_id = dataset_raw_sample_id(dataset, sample_id)
        cands = candidate_ids_for_row(hints, raw_sample_id, args.candidate_count)
        key = json.dumps(
            {"sample_id": raw_sample_id, "candidates": cands, "model": str(args.model_path)},
            sort_keys=True,
        )
        row = cached.get(key)
        if row and row.get("parse_success"):
            prefs[sample_id] = row
            continue
        cand_names = [names[cid] for cid in cands]
        prompt = cbli_prompt(
            truncate_context(dataset.text_contents[sample_id], args.max_context_chars),
            cand_names,
        )
        needed.append((key, sample_id, cands, cand_names, prompt))
    if args.limit_new_prompts is not None:
        needed = needed[: int(args.limit_new_prompts)]
    if not needed:
        return prefs
    generator = BatchedQwenGenerator(
        Path(args.model_path),
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    raw_outputs = generator.generate([item[-1] for item in needed])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as handle:
        for (key, sample_id, cands, cand_names, _), raw in zip(needed, raw_outputs):
            ok, scores = parse_score_array(raw, len(cands))
            row = {
                "key": key,
                "sample_id": sample_id,
                "candidate_ids": cands,
                "candidate_labels": cand_names,
                "raw_scores": scores,
                "normalized_scores": normalize_scores(scores),
                "raw_output": raw,
                "parse_success": ok,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if ok:
                prefs[sample_id] = row
    return prefs


def pretrain_from_preferences(dataset, sequence: list[int], prefs: dict[int, dict], args: argparse.Namespace):
    x = project_features(
        to_numpy(dataset.Xs, dtype=np.float32),
        feature_dim=args.feature_dim,
        seed=args.projection_seed,
        normalize=not args.no_normalize,
        bias=not args.no_bias,
    )
    n_arms = len(dataset.labelfeats)
    n_features = x.shape[1]
    a = np.array([args.ridge * np.eye(n_features) for _ in range(n_arms)], dtype=np.float64)
    a_inv = np.array([(1.0 / args.ridge) * np.eye(n_features) for _ in range(n_arms)], dtype=np.float64)
    b = np.zeros((n_arms, n_features), dtype=np.float64)
    theta = np.zeros((n_arms, n_features), dtype=np.float64)
    diag_inv = np.diagonal(a_inv, axis1=1, axis2=2).copy()
    used = 0
    for sample_id in sequence:
        pref = prefs.get(int(sample_id))
        if not pref:
            continue
        cands = np.asarray(pref["candidate_ids"], dtype=np.int64)
        rewards = np.asarray(pref["normalized_scores"], dtype=np.float64)
        if cands.size == 0:
            continue
        context = x[int(sample_id)].astype(np.float64, copy=False)
        scores = theta[cands] @ context
        if args.alpha != 0.0:
            scores += float(args.alpha) * np.sqrt(np.maximum(diag_inv[cands] @ (context * context), 0.0))
        local = int(np.argmax(scores))
        action = int(cands[local])
        reward = float(rewards[local])
        a[action] += np.outer(context, context)
        b[action] += reward * context
        inv = a_inv[action]
        denom = 1.0 + context.dot(inv).dot(context)
        a_inv[action] = inv - np.outer(inv.dot(context), context.dot(inv)) / denom
        theta[action] = a_inv[action].dot(b[action])
        diag_inv[action] = np.diag(a_inv[action])
        used += 1
    return x, a, a_inv, b, used


def run(args: argparse.Namespace) -> None:
    dataset = load_dataset_for_args(args)
    hints = load_hint_matrix_for_dataset(args.hint_distribution, dataset)
    names = label_names(dataset)
    labels = positive_labels(dataset)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_path or output_dir / "direct_preference_cache.jsonl")

    sequence = build_pretrain_sequence(dataset, hints, args)
    prefs = ensure_preferences(dataset, hints, names, sequence, args, cache_path)
    (output_dir / "cache_stats.json").write_text(
        json.dumps(
            {
                "pretrain_samples": args.pretrain_samples,
                "unique_samples_in_sequence": len(set(sequence)),
                "preference_rows_available": len(prefs),
                "cache_path": str(cache_path),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if args.generate_only:
        return
    if not prefs:
        raise RuntimeError("No parseable preference rows")

    x, a, a_inv, b, used = pretrain_from_preferences(dataset, sequence, prefs, args)
    summary_rows = []
    for seed in args.seeds:
        a_s, a_inv_s, b_s = a.copy(), a_inv.copy(), b.copy()
        theta_s = np.einsum("aij,aj->ai", a_inv_s, b_s)
        diag_s = np.diagonal(a_inv_s, axis1=1, axis2=2).copy()
        indices = make_indices(
            len(dataset),
            seed=seed,
            max_rounds=args.max_rounds,
            shuffle=not args.no_shuffle,
        )
        total_reward = 0.0
        oracle_total = 0.0
        for sample_id in indices:
            context = x[int(sample_id)].astype(np.float64, copy=False)
            scores = theta_s @ context
            if args.alpha != 0.0:
                scores += float(args.alpha) * np.sqrt(np.maximum(diag_s @ (context * context), 0.0))
            action = int(np.argmax(scores))
            reward = reward_for_action(action, labels[int(sample_id)])
            total_reward += reward
            oracle_total += 1.0 if labels[int(sample_id)] else 0.0
            a_s[action] += np.outer(context, context)
            b_s[action] += reward * context
            inv = a_inv_s[action]
            denom = 1.0 + context.dot(inv).dot(context)
            a_inv_s[action] = inv - np.outer(inv.dot(context), context.dot(inv)) / denom
            theta_s[action] = a_inv_s[action].dot(b_s[action])
            diag_s[action] = np.diag(a_inv_s[action])
        row = {
            "run_id": f"{METHOD}_seed{seed}",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "dataset": "Wiki10-642",
            "method": METHOD,
            "seed": seed,
            "rounds": len(indices),
            "cumulative_reward": total_reward,
            "oracle_cumulative_reward": oracle_total,
            "final_cumulative_average_reward": total_reward / max(len(indices), 1),
            "final_hit_rate": total_reward / max(len(indices), 1),
            "regret": oracle_total - total_reward,
            "pretrain_used": used,
            **filter_summary_fields(dataset),
        }
        summary_rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    write_csv(output_dir / "summary.csv", summary_rows)
    aggregate_summary(output_dir / "summary.csv", output_dir / "final_table.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Wiki10-642 CBLI direct-preference baseline.")
    parser.add_argument("--dataset-path", type=Path, default=Path(__file__).resolve().parents[2] / "data/mydataset.50.pickle.gz")
    parser.add_argument("--hint-distribution", type=Path, default=DEFAULT_HINT_DIR / "hint_distributions.npz")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_QWEN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS / "cbli")
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--pretrain-samples", type=int, default=2000)
    parser.add_argument("--pretrain-seed", type=int, default=20240513)
    parser.add_argument("--candidate-count", type=int, default=8)
    parser.add_argument("--limit-new-prompts", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--max-context-chars", type=int, default=3000)
    parser.add_argument("--feature-dim", type=int, default=256)
    parser.add_argument("--projection-seed", type=int, default=20240513)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--no-bias", action="store_true")
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--drop-label-names", default="")
    parser.add_argument("--drop-label-ids", default="")
    parser.add_argument("--drop-empty-filtered-labels", action="store_true")
    parser.add_argument("--generate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
