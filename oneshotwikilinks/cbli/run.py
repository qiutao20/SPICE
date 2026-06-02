from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from run_oneshotwikilinks import (
    load_pickled_dataset,
    project_features,
    replay_one_seed,
    to_numpy,
    write_summary,
)


DEFAULT_DATASET = Path(
    "../data/mydataset.5000.pickle.gz"
)
DEFAULT_HINTS = Path(
    "llm_hint/hint_distributions.npz"
)
DEFAULT_MODEL = Path("Qwen/Qwen2.5-7B-Instruct")


@dataclass
class DirectPreferenceRow:
    sample_id: int
    candidate_ids: list[int]
    candidate_labels: list[str]
    raw_scores: list[float]
    normalized_scores: list[float]
    raw_output: str
    parse_success: bool


def label_names(dataset) -> list[str]:
    by_id = {int(label_id): name for name, (label_id, _) in dataset.labelfeats.items()}
    return [by_id[i].replace("_", " ") for i in range(len(by_id))]


def context_text(pre: str, post: str) -> str:
    return f"{pre} ____ {post}".strip()


def candidate_ids_for_row(hint_matrix, sample_id: int, candidate_count: int) -> list[int]:
    row = hint_matrix.getrow(int(sample_id))
    if row.nnz == 0:
        return []
    keep = min(int(candidate_count), int(row.nnz))
    order = np.argsort(row.data)[::-1][:keep]
    return [int(row.indices[i]) for i in order]


def make_pretrain_sequence(
    hint_matrix,
    *,
    dataset_size: int,
    pretrain_samples: int,
    candidate_count: int,
    seed: int,
) -> list[int]:
    rng = np.random.default_rng(seed)
    sequence: list[int] = []
    attempts = 0
    max_attempts = max(pretrain_samples * 50, 1000)
    while len(sequence) < pretrain_samples and attempts < max_attempts:
        sample_id = int(rng.integers(0, dataset_size))
        attempts += 1
        if candidate_ids_for_row(hint_matrix, sample_id, candidate_count):
            sequence.append(sample_id)
    if len(sequence) < pretrain_samples:
        raise RuntimeError(
            f"Only found {len(sequence)} samples with nonempty candidates after {attempts} attempts"
        )
    return sequence


def normalize_scores(scores: Sequence[float]) -> list[float]:
    clipped = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 100.0)
    total = float(clipped.sum())
    if total <= 1e-12:
        return [1.0 / len(clipped) for _ in clipped]
    return (clipped / total).astype(float).tolist()


def prompt_for_preference(context: str, candidates: Sequence[str]) -> str:
    numbered = "\n".join(f"{i}. {name}" for i, name in enumerate(candidates))
    return (
        "You are an expert Wikipedia entity cloze completion judge.\n"
        "A sentence contains a blank marked as ____.\n"
        "Score each candidate entity by how likely it exactly fills the blank.\n"
        "Use integer scores from 0 to 100, where 100 means the best exact entity and 0 means unrelated.\n"
        "Return only a JSON array of numbers in the same order as the candidates. No explanation.\n\n"
        f"Sentence:\n{context}\n\n"
        f"Candidates:\n{numbered}\n\n"
        "JSON scores:"
    )


def parse_score_array(raw: str, n_candidates: int) -> tuple[bool, list[float]]:
    def fit_length(values: Sequence[float]) -> list[float]:
        if len(values) >= n_candidates:
            return [float(x) for x in values[:n_candidates]]
        return [float(x) for x in values] + [0.0] * (n_candidates - len(values))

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
                return True, fit_length([float(x) for x in parsed])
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
                return True, values
    numbers = re.findall(r"(?<![\w.-])(?:100|[0-9]{1,2})(?:\\.0+)?(?![\w.-])", text)
    if 0 < len(numbers) <= n_candidates:
        return True, fit_length([float(x) for x in numbers])
    return False, [0.0 for _ in range(n_candidates)]


def cache_key(sample_id: int, candidate_ids: Sequence[int], model_path: Path) -> str:
    payload = {
        "sample_id": int(sample_id),
        "candidate_ids": list(map(int, candidate_ids)),
        "model_path": str(model_path),
        "task": "oneshotwikilinks-direct-preference-v1",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def load_cache(path: Path) -> dict[str, DirectPreferenceRow]:
    rows: dict[str, DirectPreferenceRow] = {}
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            ok, raw_scores = parse_score_array(item["raw_output"], len(item["candidate_ids"]))
            normalized = normalize_scores(raw_scores)
            rows[item["key"]] = DirectPreferenceRow(
                sample_id=int(item["sample_id"]),
                candidate_ids=[int(x) for x in item["candidate_ids"]],
                candidate_labels=[str(x) for x in item["candidate_labels"]],
                raw_scores=raw_scores,
                normalized_scores=normalized,
                raw_output=str(item["raw_output"]),
                parse_success=ok,
            )
    return rows


class BatchedQwenGenerator:
    def __init__(self, model_path: Path, *, batch_size: int, max_new_tokens: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, logging

        logging.set_verbosity_error()

        self.torch = torch
        self.batch_size = int(batch_size)
        self.max_new_tokens = int(max_new_tokens)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), trust_remote_code=True, local_files_only=True
        )
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
            local_files_only=True,
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, prompts: Sequence[str]) -> list[str]:
        outputs: list[str] = []
        for start in range(0, len(prompts), self.batch_size):
            batch_prompts = prompts[start : start + self.batch_size]
            chat_texts = [
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for prompt in batch_prompts
            ]
            inputs = self.tokenizer(
                chat_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(self.device)
            input_len = int(inputs.input_ids.shape[1])
            with self.torch.inference_mode():
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            for row in generated:
                outputs.append(
                    self.tokenizer.decode(row[input_len:], skip_special_tokens=True).strip()
                )
        return outputs


def ensure_direct_preferences(
    *,
    dataset,
    hint_matrix,
    sample_ids: Sequence[int],
    names: Sequence[str],
    candidate_count: int,
    cache_path: Path,
    model_path: Path,
    batch_size: int,
    max_new_tokens: int,
    limit_new: int | None,
) -> dict[int, DirectPreferenceRow]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached_by_key = load_cache(cache_path)
    needed: list[tuple[str, int, list[int], list[str], str]] = []
    rows_by_sample: dict[int, DirectPreferenceRow] = {}

    for sample_id in sorted(set(map(int, sample_ids))):
        candidate_ids = candidate_ids_for_row(hint_matrix, sample_id, candidate_count)
        if not candidate_ids:
            continue
        key = cache_key(sample_id, candidate_ids, model_path)
        cached = cached_by_key.get(key)
        if cached is not None and cached.parse_success:
            rows_by_sample[sample_id] = cached
            continue
        _, _, pre, post, _ = dataset[sample_id]
        candidate_labels = [names[cid] for cid in candidate_ids]
        prompt = prompt_for_preference(context_text(str(pre), str(post)), candidate_labels)
        needed.append((key, sample_id, candidate_ids, candidate_labels, prompt))

    if limit_new is not None:
        needed = needed[: int(limit_new)]
    if needed:
        generator = BatchedQwenGenerator(
            model_path, batch_size=batch_size, max_new_tokens=max_new_tokens
        )
        prompts = [item[-1] for item in needed]
        raw_outputs = generator.generate(prompts)
        with cache_path.open("a", encoding="utf-8") as handle:
            for (key, sample_id, candidate_ids, candidate_labels, _), raw in zip(needed, raw_outputs):
                ok, raw_scores = parse_score_array(raw, len(candidate_ids))
                normalized = normalize_scores(raw_scores)
                payload = {
                    "key": key,
                    "sample_id": sample_id,
                    "candidate_ids": candidate_ids,
                    "candidate_labels": candidate_labels,
                    "raw_scores": raw_scores,
                    "normalized_scores": normalized,
                    "raw_output": raw,
                    "parse_success": ok,
                }
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                if ok:
                    rows_by_sample[sample_id] = DirectPreferenceRow(
                        sample_id=sample_id,
                        candidate_ids=candidate_ids,
                        candidate_labels=candidate_labels,
                        raw_scores=raw_scores,
                        normalized_scores=normalized,
                        raw_output=raw,
                        parse_success=ok,
                    )
    return rows_by_sample


def pretrain_linucb_from_direct_preferences(
    *,
    x: np.ndarray,
    n_arms: int,
    sequence: Sequence[int],
    prefs_by_sample: dict[int, DirectPreferenceRow],
    alpha: float,
    ridge: float,
    covariance: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    n_features = int(x.shape[1])
    a = np.array([float(ridge) * np.eye(n_features) for _ in range(n_arms)], dtype=np.float64)
    a_inv = np.array([(1.0 / float(ridge)) * np.eye(n_features) for _ in range(n_arms)], dtype=np.float64)
    b = np.zeros((n_arms, n_features), dtype=np.float64)
    theta = np.zeros((n_arms, n_features), dtype=np.float64)
    diag_inv = np.diagonal(a_inv, axis1=1, axis2=2).copy() if covariance == "diagonal" else None

    used = 0
    total_reward = 0.0
    chosen_counts: dict[int, int] = {}
    for sample_id in sequence:
        pref = prefs_by_sample.get(int(sample_id))
        if pref is None or not pref.parse_success:
            continue
        candidate_ids = np.asarray(pref.candidate_ids, dtype=np.int64)
        rewards = np.asarray(pref.normalized_scores, dtype=np.float64)
        context = x[int(sample_id)].astype(np.float64, copy=False)
        scores = theta[candidate_ids] @ context
        if alpha != 0.0:
            if covariance == "diagonal":
                assert diag_inv is not None
                variance = diag_inv[candidate_ids] @ (context * context)
            else:
                variance = np.einsum("i,aij,j->a", context, a_inv[candidate_ids], context)
            scores = scores + float(alpha) * np.sqrt(np.maximum(variance, 0.0))
        local_action = int(np.argmax(scores))
        action = int(candidate_ids[local_action])
        reward = float(rewards[local_action])
        total_reward += reward
        used += 1
        chosen_counts[action] = chosen_counts.get(action, 0) + 1

        a[action] += np.outer(context, context)
        b[action] += reward * context
        inv = a_inv[action]
        denom = 1.0 + context.dot(inv).dot(context)
        a_inv[action] = inv - np.outer(inv.dot(context), context.dot(inv)) / denom
        theta[action] = a_inv[action].dot(b[action])
        if diag_inv is not None:
            diag_inv[action] = np.diag(a_inv[action])

    stats = {
        "pretrain_requested": len(sequence),
        "pretrain_used": used,
        "pretrain_average_direct_reward": total_reward / max(used, 1),
        "pretrain_unique_chosen_arms": len(chosen_counts),
    }
    return a, a_inv, b, stats


def write_pretrain_stats(path: Path, stats: dict) -> None:
    path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")


def rewrite_method_name(output_dir: Path, method_name: str) -> None:
    summary_path = output_dir / "summary.csv"
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
            fieldnames = handle.seek(0) or list(rows[0].keys()) if rows else []
        for row in rows:
            row["method"] = method_name
        if rows:
            with summary_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

    final_path = output_dir / "final_table.csv"
    if final_path.exists():
        with final_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
            fieldnames = handle.seek(0) or list(rows[0].keys()) if rows else []
        for row in rows:
            row["method"] = method_name
        if rows:
            with final_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

    json_path = output_dir / "summary.json"
    if json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        for row in payload.get("runs", []):
            row["method"] = method_name
        if isinstance(payload.get("table"), dict):
            payload["table"]["method"] = method_name
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Candidate-restricted direct-preference Jump baseline for OneShotWikiLinks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--hint-distribution", type=Path, default=DEFAULT_HINTS)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/oneshotwikilinks_jump_direct_pref"))
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--pretrain-samples", type=int, default=2000)
    parser.add_argument("--pretrain-seed", type=int, default=20240513)
    parser.add_argument("--candidate-count", type=int, default=8)
    parser.add_argument("--limit-new-prompts", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--feature-dim", type=int, default=256)
    parser.add_argument("--projection-seed", type=int, default=20240513)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--no-bias", action="store_true")
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--covariance", choices=["full", "diagonal"], default="diagonal")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--write-rounds", action="store_true")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--method-name", default="jump_direct_pref")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.cache_path or (args.output_dir / "direct_preference_cache.jsonl")

    from scipy import sparse

    dataset = load_pickled_dataset(args.dataset_path)
    hint_matrix = sparse.load_npz(args.hint_distribution).tocsr()
    names = label_names(dataset)
    sequence = make_pretrain_sequence(
        hint_matrix,
        dataset_size=len(dataset),
        pretrain_samples=args.pretrain_samples,
        candidate_count=args.candidate_count,
        seed=args.pretrain_seed,
    )
    prefs_by_sample = ensure_direct_preferences(
        dataset=dataset,
        hint_matrix=hint_matrix,
        sample_ids=sequence,
        names=names,
        candidate_count=args.candidate_count,
        cache_path=cache_path,
        model_path=args.model_path,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        limit_new=args.limit_new_prompts,
    )
    cache_stats = {
        "pretrain_samples": args.pretrain_samples,
        "unique_samples_in_sequence": len(set(sequence)),
        "preference_rows_available": len(prefs_by_sample),
        "cache_path": str(cache_path),
    }
    write_pretrain_stats(args.output_dir / "cache_stats.json", cache_stats)
    print(json.dumps(cache_stats, ensure_ascii=False), flush=True)
    if args.generate_only:
        return
    if not prefs_by_sample:
        raise RuntimeError("No parseable direct-preference rows are available for pretraining")

    raw_x = to_numpy(dataset.Xs, dtype=np.float32)
    labels = to_numpy(dataset.ys, dtype=np.int64)
    x = project_features(
        raw_x,
        feature_dim=args.feature_dim,
        seed=args.projection_seed,
        normalize=not args.no_normalize,
        bias=not args.no_bias,
    )
    a, a_inv, b, pretrain_stats = pretrain_linucb_from_direct_preferences(
        x=x,
        n_arms=len(names),
        sequence=sequence,
        prefs_by_sample=prefs_by_sample,
        alpha=args.alpha,
        ridge=args.ridge,
        covariance=args.covariance,
    )
    run_config = vars(args).copy()
    run_config.update(
        {
            "dataset_path": str(args.dataset_path),
            "hint_distribution": str(args.hint_distribution),
            "model_path": str(args.model_path),
            "output_dir": str(args.output_dir),
            "cache_path": str(cache_path),
            "pretrain_stats": pretrain_stats,
        }
    )
    write_pretrain_stats(args.output_dir / "pretrain_stats.json", pretrain_stats)

    results = []
    for seed in args.seeds:
        result = replay_one_seed(
            seed=int(seed),
            x=x,
            labels=labels,
            a=a,
            a_inv=a_inv,
            b=b,
            alpha=args.alpha,
            output_dir=args.output_dir,
            max_rounds=args.max_rounds,
            shuffle=not args.no_shuffle,
            covariance=args.covariance,
            write_rounds=args.write_rounds,
        )
        results.append(result)
        print(
            json.dumps(
                {
                    "seed": result.seed,
                    "rounds": result.rounds,
                    "final_cumulative_average_reward": result.final_cumulative_average_reward,
                    "regret": result.regret,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    table = write_summary(args.output_dir, results, run_config)
    rewrite_method_name(args.output_dir, args.method_name)
    table["method"] = args.method_name
    print(json.dumps(table, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
