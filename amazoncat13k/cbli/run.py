from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from data_utils import (
    load_pickled_dataset,
    project_features,
    to_numpy,
)


DEFAULT_DATASET = Path("../data/mydataset.0.pickle.gz")
DEFAULT_HINTS = Path("llm_hint/hint_distributions.npz")
DEFAULT_RAW_LABELS = Path("../data/Yf.txt")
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


@dataclass
class ReplayResult:
    seed: int
    rounds: int
    cumulative_reward: float
    final_cumulative_average_reward: float
    regret: float
    rewards_path: str


def label_names(dataset) -> list[str]:
    return [name.replace("_", " ") for name, _ in sorted(
        ((name, int(payload[0])) for name, payload in dataset.labelfeats.items()),
        key=lambda item: item[1],
    )]


def load_raw_label_names(path: Path) -> list[str]:
    with path.open("r", encoding="ISO-8859-1") as handle:
        return [line.strip() for line in handle]


def build_raw_to_dataset_label(dataset, raw_label_names: Sequence[str]) -> np.ndarray:
    raw_to_dataset = np.full(len(raw_label_names), -1, dtype=np.int64)
    for raw_id, label in enumerate(raw_label_names):
        payload = dataset.labelfeats.get(label)
        if payload is not None:
            raw_to_dataset[raw_id] = int(payload[0])

    missing = int((raw_to_dataset < 0).sum())
    if missing:
        examples = [
            raw_label_names[i]
            for i in np.flatnonzero(raw_to_dataset < 0)[:5].astype(int).tolist()
        ]
        raise RuntimeError(
            f"{missing} raw labels are missing from dataset.labelfeats; examples={examples}"
        )
    return raw_to_dataset


def remap_hint_columns(hint_matrix, raw_to_dataset: np.ndarray, n_actions: int):
    """Convert hint columns from Yf.txt raw label ids into pickle label ids."""
    from scipy import sparse

    coo = hint_matrix.tocoo()
    if int(coo.shape[1]) != int(raw_to_dataset.shape[0]):
        raise ValueError(
            f"Hint columns {coo.shape[1]} != raw label count {raw_to_dataset.shape[0]}"
        )
    mapped_cols = raw_to_dataset[coo.col.astype(np.int64, copy=False)]
    if np.any(mapped_cols < 0):
        raise RuntimeError("Hint matrix contains raw label ids without a dataset-label mapping")
    remapped = sparse.csr_matrix(
        (
            coo.data.astype(np.float32, copy=False),
            (coo.row.astype(np.int64, copy=False), mapped_cols.astype(np.int64, copy=False)),
        ),
        shape=(coo.shape[0], int(n_actions)),
        dtype=np.float32,
    )
    remapped.sum_duplicates()
    return remapped


def context_text(title: str, content: str) -> str:
    text = "\n".join(part.strip() for part in [str(title), str(content)] if part)
    return text if text else "(empty sample text)"


class HintIndex:
    def __init__(self, hint_matrix, candidate_count: int):
        from scipy import sparse

        if not sparse.isspmatrix_csr(hint_matrix):
            hint_matrix = hint_matrix.tocsr()
        self.matrix = hint_matrix
        self.indptr = hint_matrix.indptr
        self.indices = hint_matrix.indices
        self.data = hint_matrix.data
        self.candidate_count = int(candidate_count)

    def get(self, sample_id: int) -> tuple[list[int], list[float]]:
        start = int(self.indptr[int(sample_id)])
        end = int(self.indptr[int(sample_id) + 1])
        if start == end:
            return [], []
        row_data = np.asarray(self.data[start:end], dtype=np.float64)
        row_ids = np.asarray(self.indices[start:end], dtype=np.int64)
        keep = min(self.candidate_count, int(row_data.shape[0]))
        if keep <= 0:
            return [], []
        order = np.argpartition(row_data, -keep)[-keep:]
        order = order[np.argsort(row_data[order])[::-1]]
        return row_ids[order].astype(int).tolist(), row_data[order].astype(float).tolist()


def make_pretrain_sequence(
    hint_index: HintIndex,
    *,
    dataset_size: int,
    pretrain_samples: int,
    seed: int,
) -> list[int]:
    rng = np.random.default_rng(seed)
    sequence: list[int] = []
    attempts = 0
    max_attempts = max(pretrain_samples * 50, 1000)
    while len(sequence) < pretrain_samples and attempts < max_attempts:
        sample_id = int(rng.integers(0, dataset_size))
        attempts += 1
        if hint_index.get(sample_id)[0]:
            sequence.append(sample_id)
    if len(sequence) < pretrain_samples:
        raise RuntimeError(
            f"Only found {len(sequence)} samples with candidates after {attempts} attempts"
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
        "You are an expert category assignment judge for Amazon product descriptions.\n"
        "Given a title and content, score each candidate label by how likely it is a relevant Amazon category.\n"
        "Use integer scores from 0 to 100.\n"
        "Return only a JSON array of numbers in the same order as candidates.\n\n"
        f"Context:\n{context}\n\nCandidates:\n{numbered}\n\nJSON scores:"
    )


def parse_score_array(raw: str, n_candidates: int) -> tuple[bool, list[float]]:
    def fit_length(values: Sequence[float]) -> list[float]:
        if len(values) >= n_candidates:
            return [float(x) for x in values[:n_candidates]]
        out = [float(x) for x in values]
        out.extend([0.0] * (n_candidates - len(values)))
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
    numbers = re.findall(r"(?<![\\w.-])(?:100|[0-9]{1,2})(?:\\.0+)?(?![\\w.-])", text)
    if 0 < len(numbers) <= n_candidates:
        return True, fit_length([float(x) for x in numbers])
    return False, [0.0 for _ in range(n_candidates)]


def cache_key(sample_id: int, candidate_ids: Sequence[int], model_path: Path) -> str:
    payload = {
        "sample_id": int(sample_id),
        "candidate_ids": list(map(int, candidate_ids)),
        "model_path": str(model_path),
        "task": "amazoncat-direct-preference-v2-remapped-labels",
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
                outputs.append(self.tokenizer.decode(row[input_len:], skip_special_tokens=True).strip())
        return outputs


def ensure_direct_preferences(
    *,
    dataset,
    hint_index: HintIndex,
    sample_ids: Sequence[int],
    names: Sequence[str],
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

    titles = getattr(dataset, "text_titles", ["" for _ in range(len(dataset))])
    contents = getattr(dataset, "text_contents", ["" for _ in range(len(dataset))])

    for sample_id in sorted(set(map(int, sample_ids))):
        candidate_ids, _ = hint_index.get(sample_id)
        if not candidate_ids:
            continue
        key = cache_key(sample_id, candidate_ids, model_path)
        cached = cached_by_key.get(key)
        if cached is not None and cached.parse_success:
            rows_by_sample[sample_id] = cached
            continue
        title = titles[sample_id]
        content = contents[sample_id]
        candidate_labels = [names[cid] for cid in candidate_ids]
        prompt = prompt_for_preference(context_text(str(title), str(content)), candidate_labels)
        needed.append((key, sample_id, candidate_ids, candidate_labels, prompt))

    if limit_new is not None:
        needed = needed[: int(limit_new)]
    if not needed:
        return rows_by_sample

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
    sequence: Sequence[int],
    prefs_by_sample: dict[int, DirectPreferenceRow],
    hint_index: HintIndex,
    n_arms: int,
    alpha: float,
    ridge: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    n_features = int(x.shape[1])
    a_inv = np.full((n_arms, n_features), 1.0 / float(ridge), dtype=np.float64)
    b = np.zeros((n_arms, n_features), dtype=np.float64)
    theta = np.zeros((n_arms, n_features), dtype=np.float64)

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
            variance = np.sum((context * context) * a_inv[candidate_ids], axis=1)
            scores = scores + float(alpha) * np.sqrt(np.maximum(variance, 0.0))

        local_action = int(np.argmax(scores))
        action = int(candidate_ids[local_action])
        reward = float(rewards[local_action])

        total_reward += reward
        used += 1
        chosen_counts[action] = chosen_counts.get(action, 0) + 1

        context2 = context * context
        a_inv_action = a_inv[action]
        denom = 1.0 + float(np.dot(context2, a_inv_action))
        a_inv[action] = a_inv_action - (a_inv_action * a_inv_action) * context2 / denom
        b[action] += reward * context
        theta[action] = a_inv[action] * b[action]

    return (
        a_inv,
        b,
        theta,
        {
            "pretrain_requested": len(sequence),
            "pretrain_used": used,
            "pretrain_average_direct_reward": total_reward / max(used, 1),
            "pretrain_unique_chosen_arms": len(chosen_counts),
        },
    )


def make_indices(dataset_size: int, *, seed: int, max_rounds: int | None, shuffle: bool) -> np.ndarray:
    indices = list(range(dataset_size))
    if shuffle:
        rng = np.random.RandomState(seed)
        rng.shuffle(indices)
    if max_rounds is not None:
        indices = indices[: int(max_rounds)]
    return np.asarray(indices, dtype=np.int64)


def replay_one_seed(
    *,
    seed: int,
    x: np.ndarray,
    labels: Sequence[Sequence[int]],
    hint_index: HintIndex,
    a_inv: np.ndarray,
    b: np.ndarray,
    theta: np.ndarray,
    alpha: float,
    output_dir: Path,
    max_rounds: int | None,
    shuffle: bool,
    write_rounds: bool,
) -> ReplayResult:
    indices = make_indices(len(labels), seed=seed, max_rounds=max_rounds, shuffle=shuffle)
    a_inv = a_inv.copy()
    b = b.copy()
    theta = theta.copy()

    rewards_path = output_dir / f"rewards_jump_amazoncat_seed{seed}.csv"
    reward_rows: list[dict] = []
    total_reward = 0.0

    fieldnames = [
        "round",
        "sample_id",
        "action",
        "reward",
        "cumulative_reward",
        "cumulative_average_reward",
        "regret",
    ]

    def flush_rows() -> None:
        nonlocal reward_rows
        if not write_rounds or not reward_rows:
            return
        exists = rewards_path.exists()
        with rewards_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            writer.writerows(reward_rows)
        reward_rows = []

    if write_rounds and rewards_path.exists():
        rewards_path.unlink()

    for round_no, sample_id in enumerate(indices.tolist(), start=1):
        candidate_ids, _ = hint_index.get(int(sample_id))
        if not candidate_ids:
            continue
        context = x[int(sample_id)].astype(np.float64, copy=False)
        candidate_ids_np = np.asarray(candidate_ids, dtype=np.int64)
        scores = theta[candidate_ids_np] @ context
        if alpha != 0.0:
            variance = np.sum((context * context) * a_inv[candidate_ids_np], axis=1)
            scores = scores + float(alpha) * np.sqrt(np.maximum(variance, 0.0))
        local_action = int(np.argmax(scores))
        action = int(candidate_ids_np[local_action])

        label_list = labels[int(sample_id)]
        reward = 1.0 if action in label_list else 0.0
        total_reward += reward

        context2 = context * context
        a_inv_action = a_inv[action]
        denom = 1.0 + float(np.dot(context2, a_inv_action))
        a_inv[action] = a_inv_action - (a_inv_action * a_inv_action) * context2 / denom
        b[action] += reward * context
        theta[action] = a_inv[action] * b[action]

        if write_rounds:
            reward_rows.append(
                {
                    "round": round_no,
                    "sample_id": sample_id,
                    "action": action,
                    "reward": reward,
                    "cumulative_reward": total_reward,
                    "cumulative_average_reward": total_reward / round_no,
                    "regret": round_no - total_reward,
                }
            )
            if len(reward_rows) >= 10000:
                flush_rows()

    flush_rows()
    rounds = int(indices.shape[0])
    return ReplayResult(
        seed=seed,
        rounds=rounds,
        cumulative_reward=total_reward,
        final_cumulative_average_reward=total_reward / max(rounds, 1),
        regret=rounds - total_reward,
        rewards_path=str(rewards_path) if write_rounds else "",
    )


def write_summary(output_dir: Path, rows: list[ReplayResult], config: dict, method_name: str) -> dict:
    timestamp = datetime.now().isoformat(timespec="seconds")
    summary_rows = []
    for row in rows:
        summary_rows.append(
            {
                "run_id": f"{method_name}_seed{row.seed}",
                "timestamp": timestamp,
                "method": method_name,
                "seed": row.seed,
                "rounds": row.rounds,
                "cumulative_reward": row.cumulative_reward,
                "final_cumulative_average_reward": row.final_cumulative_average_reward,
                "final_hit_rate": row.final_cumulative_average_reward,
                "regret": row.regret,
                "rewards_path": row.rewards_path,
            }
        )

    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    rewards = np.asarray([row.final_cumulative_average_reward for row in rows], dtype=np.float64)
    regrets = np.asarray([row.regret for row in rows], dtype=np.float64)
    table = {
        "method": method_name,
        "runs": len(rows),
        "final_cumulative_average_reward_mean": float(np.mean(rewards)),
        "final_cumulative_average_reward_std": float(np.std(rewards)),
        "final_cumulative_average_reward_stderr": float(np.std(rewards) / np.sqrt(max(len(rows), 1))),
        "hit_rate_mean": float(np.mean(rewards)),
        "hit_rate_std": float(np.std(rewards)),
        "hit_rate_stderr": float(np.std(rewards) / np.sqrt(max(len(rows), 1))),
        "regret_mean": float(np.mean(regrets)),
        "regret_std": float(np.std(regrets)),
    }
    with (output_dir / "final_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table.keys()))
        writer.writeheader()
        writer.writerow(table)

    payload = {"config": config, "runs": summary_rows, "table": table}
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return table


def write_stats(path: Path, stats: dict) -> None:
    path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Candidate-restricted direct-preference Jump baseline for AmazonCat-13K.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--hint-distribution", type=Path, default=DEFAULT_HINTS)
    parser.add_argument("--raw-labels-path", type=Path, default=DEFAULT_RAW_LABELS)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/amazoncat_jump_direct_pref"))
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
    parser.add_argument("--method-name", default="jump_amazoncat_direct_pref")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from scipy import sparse

    if args.covariance != "diagonal":
        raise ValueError("Only diagonal covariance is supported for AmazonCat due to action-space scale.")

    dataset = load_pickled_dataset(args.dataset_path)
    names = label_names(dataset)
    raw_label_names = load_raw_label_names(args.raw_labels_path)
    raw_to_dataset = build_raw_to_dataset_label(dataset, raw_label_names)

    hint_matrix = sparse.load_npz(args.hint_distribution).tocsr()
    if int(hint_matrix.shape[0]) != len(dataset):
        raise ValueError(
            f"Hint rows {hint_matrix.shape[0]} != dataset rows {len(dataset)}"
        )
    hint_matrix = remap_hint_columns(hint_matrix, raw_to_dataset, n_actions=len(names))

    hint_index = HintIndex(hint_matrix, candidate_count=args.candidate_count)
    sequence = make_pretrain_sequence(
        hint_index,
        dataset_size=len(dataset),
        pretrain_samples=args.pretrain_samples,
        seed=args.pretrain_seed,
    )
    cache_path = args.cache_path or (args.output_dir / "direct_preference_cache.jsonl")
    prefs_by_sample = ensure_direct_preferences(
        dataset=dataset,
        hint_index=hint_index,
        sample_ids=sequence,
        names=names,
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
    write_stats(args.output_dir / "cache_stats.json", cache_stats)
    print(json.dumps(cache_stats, ensure_ascii=False), flush=True)
    if args.generate_only:
        return
    if not prefs_by_sample:
        raise RuntimeError("No parseable direct-preference rows are available for pretraining")

    raw_x = to_numpy(dataset.Xs, dtype=np.float32)
    labels = dataset.ys
    x = project_features(
        raw_x,
        feature_dim=args.feature_dim,
        seed=args.projection_seed,
        normalize=not args.no_normalize,
        bias=not args.no_bias,
    )

    a_inv, b, theta, pretrain_stats = pretrain_linucb_from_direct_preferences(
        x=x,
        sequence=sequence,
        prefs_by_sample=prefs_by_sample,
        hint_index=hint_index,
        n_arms=len(names),
        alpha=args.alpha,
        ridge=args.ridge,
    )
    run_config = vars(args).copy()
    run_config.update(
        {
            "dataset_path": str(args.dataset_path),
            "hint_distribution": str(args.hint_distribution),
            "raw_labels_path": str(args.raw_labels_path),
            "hint_label_space": "raw Yf.txt columns remapped to dataset.labelfeats ids",
            "model_path": str(args.model_path),
            "output_dir": str(args.output_dir),
            "cache_path": str(cache_path),
            "pretrain_stats": pretrain_stats,
            "n_actions": len(names),
        }
    )
    write_stats(args.output_dir / "pretrain_stats.json", pretrain_stats)

    results: list[ReplayResult] = []
    for seed in args.seeds:
        result = replay_one_seed(
            seed=int(seed),
            x=x,
            labels=labels,
            hint_index=hint_index,
            a_inv=a_inv,
            b=b,
            theta=theta,
            alpha=args.alpha,
            output_dir=args.output_dir,
            max_rounds=args.max_rounds,
            shuffle=not args.no_shuffle,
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

    table = write_summary(args.output_dir, results, run_config, args.method_name)
    print(json.dumps(table, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
