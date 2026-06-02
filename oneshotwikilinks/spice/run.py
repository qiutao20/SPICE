from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from chen import CorralFastIGW
from data_utils import (
    IndexedDataset,
    label_embeddings,
    load_dataset_or_synthetic,
    make_indices,
)
from hints import (
    hint_prior_from_distribution,
    load_sparse_hint_matrix,
    oracle_distribution,
    sparse_rows_to_dense,
)
from our import add_hint_prior
from spanner import Bilinear, SpannerEG


METHODS = ("linucb_llm",)

METHOD_CONFIGS = {"linucb_llm": ("linucb", "llm")}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: Optional[str]) -> dict:
    if not path:
        return {}
    if not Path(path).exists():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    try:
        import yaml

        return yaml.safe_load(text) or {}
    except ImportError:
        result: dict = {}
        current: Optional[dict] = None
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            if not raw_line.startswith(" ") and line.endswith(":"):
                key = line[:-1].strip()
                result[key] = {}
                current = result[key]
                continue
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            target = current if raw_line.startswith(" ") and current is not None else result
            value = value.strip()
            if value.lower() in {"null", "none"}:
                parsed = None
            elif value.lower() in {"true", "false"}:
                parsed = value.lower() == "true"
            else:
                try:
                    parsed = int(value)
                except ValueError:
                    try:
                        parsed = float(value)
                    except ValueError:
                        parsed = value.strip("\"'")
            target[key.strip()] = parsed
        return result


def normalize_config(config: dict) -> dict:
    flat = {}
    for section in ("data", "bandit", "hints", "chen", "output"):
        value = config.get(section, {})
        if isinstance(value, dict):
            flat.update(value)
    flat.update({k: v for k, v in config.items() if not isinstance(v, dict)})
    return flat


def build_actions(dataset, device: torch.device, rank: Optional[int]) -> torch.Tensor:
    actions = label_embeddings(dataset).to(device)
    if rank is not None and int(rank) > 0 and int(rank) < actions.shape[1]:
        with torch.no_grad():
            u, s, _ = torch.linalg.svd(actions, full_matrices=False)
            actions = u[:, : int(rank)] @ torch.diag(s[: int(rank)])
    return actions.contiguous()


def load_chen_predictions(path: Optional[str]) -> Dict[int, int]:
    if not path:
        return {}
    preds: Dict[int, int] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = int(row["sample_id"])
            label_id = row.get("label_id", row.get("prediction_label_id"))
            if label_id is None:
                raise ValueError(f"Chen prediction row lacks label_id: {row}")
            preds[sample_id] = int(label_id)
    return preds


def chen_labels_from_cache(
    sample_ids: List[int],
    bandit_sample: torch.Tensor,
    *,
    prediction_cache: Dict[int, int],
    hint_dense: Optional[torch.Tensor],
) -> torch.Tensor:
    if prediction_cache:
        labels = [
            prediction_cache.get(int(sample_id), int(fallback))
            for sample_id, fallback in zip(sample_ids, bandit_sample.detach().cpu().tolist())
        ]
        return torch.tensor(labels, dtype=torch.long, device=bandit_sample.device)
    if hint_dense is not None:
        has_hint = hint_dense.sum(dim=1) > 0
        labels = torch.argmax(hint_dense, dim=1)
        return torch.where(has_hint, labels, bandit_sample)
    raise ValueError(
        "method=chen needs --chen-predictions or --hint-distribution for hint-argmax fallback"
    )


def dense_hint_for_batch(
    *,
    hint_kind: str,
    hint_matrix,
    sample_ids: List[int],
    ys: torch.Tensor,
    num_labels: int,
    device: torch.device,
    random_prior_state: Optional[dict] = None,
) -> Optional[torch.Tensor]:
    if hint_kind == "oracle":
        return oracle_distribution(ys, num_labels)
    if hint_kind in {"llm", "bm25"} and hint_matrix is not None:
        return sparse_rows_to_dense(
            hint_matrix, sample_ids, num_labels=num_labels, device=device
        )
    if hint_kind == "random" and random_prior_state is not None:
        n_rows = len(sample_ids)
        size = int(random_prior_state["random_hint_size"])
        size = min(size, num_labels)
        rng = random_prior_state["rng"]
        out = np.zeros((n_rows, num_labels), dtype=np.float32)
        for i in range(n_rows):
            picked = rng.choice(num_labels, size=size, replace=False)
            out[i, picked] = 1.0 / size
        return torch.from_numpy(out).to(device)
    return None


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
        pairs = torch.cat([x_rep, a_rep], dim=2).reshape(
            batch * n_actions, xs.shape[1] + actions.shape[1]
        )
        return self.net(pairs).reshape(batch, n_actions)


def squarecb_sample(scores: torch.Tensor, gamma: float, max_other_mass: float) -> torch.Tensor:
    best = torch.argmax(scores, dim=1)
    best_scores = torch.gather(scores, 1, best.reshape(-1, 1))
    gaps = (best_scores - scores).clamp_min(0.0)
    weights = 1.0 / (float(gamma) + gaps)
    weights.scatter_(1, best.reshape(-1, 1), 0.0)
    sums = weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    other_mass = torch.full_like(sums, float(max_other_mass))
    probs = weights / sums * other_mass
    probs.scatter_(1, best.reshape(-1, 1), 1.0 - float(max_other_mass))
    return torch.multinomial(probs, num_samples=1).squeeze(1)


def static_sample_from_hint_matrix(
    *,
    hint_matrix,
    sample_ids: List[int],
    method: str,
    num_labels: int,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Pick an action for each sample directly from the LLM hint distribution.

    No bandit learning. Used for `llm_argmax` and `llm_sample` baselines.
    Empty rows fall back to a uniform random action over the action space.
    """
    out = np.zeros(len(sample_ids), dtype=np.int64)
    for i, sid in enumerate(sample_ids):
        row = hint_matrix.getrow(int(sid))
        valid_mass = row.nnz > 0 and float(row.data.astype(np.float64).sum()) > 0
        if not valid_mass:
            out[i] = int(rng.integers(0, num_labels))
            continue
        if method == "llm_argmax":
            local = int(np.argmax(row.data))
            out[i] = int(row.indices[local])
        elif method == "llm_sample":
            data = row.data.astype(np.float64)
            probs = data / float(data.sum())
            cdf = np.cumsum(probs)
            r = rng.random()
            idx = int(np.searchsorted(cdf, r, side="right"))
            idx = min(idx, len(row.indices) - 1)
            out[i] = int(row.indices[idx])
        else:
            raise ValueError(f"unsupported static method {method}")
    return torch.from_numpy(out).to(device)


def write_reward_csv(path: Path, rows: List[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def update_summary(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    if path.exists() and path.stat().st_size > 0:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows = [old for old in rows if old.get("run_id") != row["run_id"]]
    rows.append({k: str(v) for k, v in row.items()})
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerows(rows)


def safe_name(value: float) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def default_run_id(args, hint_meta: Optional[dict] = None) -> str:
    if args.run_name:
        return f"{args.run_name}_seed{args.seed}"
    hint_meta = hint_meta or {}
    learner_kind, hint_kind = METHOD_CONFIGS[args.method]
    if learner_kind in {"linucb", "squarecb", "neural_ts"}:
        bits = [args.method]
        if hint_kind != "none":
            bits.append(f"lam{safe_name(args.lambda_hint)}")
        if hint_kind == "random":
            bits.append(f"size{int(args.random_hint_size)}")
        bits.append(f"seed{args.seed}")
        return "_".join(bits)
    if args.method in {"our", "bm25_prior", "oracle_prior", "random_prior"}:
        bits = [args.method, f"lam{safe_name(args.lambda_hint)}"]
        if args.method == "our":
            if hint_meta.get("top_k", "") != "":
                bits.append(f"k{hint_meta['top_k']}")
            if hint_meta.get("tau", "") != "":
                bits.append(f"tau{safe_name(hint_meta['tau'])}")
            if hint_meta.get("max_keywords", "") != "":
                bits.append(f"n{hint_meta['max_keywords']}")
        if args.method == "random_prior":
            bits.append(f"size{int(args.random_hint_size)}")
        bits.append(f"seed{args.seed}")
        return "_".join(bits)
    return f"{args.method}_seed{args.seed}"


def maybe_load_hint_meta(path: Optional[str]) -> dict:
    if not path:
        return {}
    meta_path = Path(path).with_suffix(".meta.json")
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def run(args) -> dict:
    set_seed(args.seed)
    learner_kind, hint_kind = METHOD_CONFIGS[args.method]
    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    dataset = load_dataset_or_synthetic(
        args.dataset_path,
        synthetic=args.synthetic,
        seed=args.seed,
        synthetic_samples=args.synthetic_samples,
        synthetic_labels=args.synthetic_labels,
    )
    indices = make_indices(
        len(dataset),
        max_samples=args.max_rounds,
        seed=args.seed,
        shuffle=not args.no_shuffle,
    )
    indexed = IndexedDataset(dataset, indices)
    loader = torch.utils.data.DataLoader(
        indexed, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    actions = build_actions(dataset, device=device, rank=args.rank)
    num_labels = int(actions.shape[0])
    sampler = (
        SpannerEG(actions=actions, epsilon=args.epsilon, tzero=args.epsilon_tzero)
        if learner_kind in {"spanner_greedy", "chen"}
        else None
    )
    model: Optional[Bilinear] = None
    neural_model: Optional[NeuralPairScorer] = None
    opt = None
    scheduler = None
    log_loss = torch.nn.BCEWithLogitsLoss()
    action_counts = torch.zeros(num_labels, device=device)

    hint_matrix = None
    hint_path = args.bm25_hint_distribution if hint_kind == "bm25" else args.hint_distribution
    needs_hint_matrix = hint_kind in {"llm", "bm25"} or (
        args.method == "chen" and not args.chen_predictions
    )
    if needs_hint_matrix and hint_path:
        hint_matrix = load_sparse_hint_matrix(hint_path)
    if hint_kind in {"llm", "bm25"} and hint_matrix is None and args.method != "chen":
        flag = "--bm25-hint-distribution" if hint_kind == "bm25" else "--hint-distribution"
        raise ValueError(f"method={args.method} requires {flag}")
    if args.method in {"llm_argmax", "llm_sample"} and hint_matrix is None:
        raise ValueError(f"method={args.method} requires --hint-distribution")

    random_prior_state = None
    if hint_kind == "random":
        random_prior_state = {
            "random_hint_size": int(args.random_hint_size),
            "rng": np.random.default_rng(args.seed + 7919),
        }

    static_rng = None
    if args.method in {"llm_argmax", "llm_sample"}:
        static_rng = np.random.default_rng(args.seed + 991)

    chen_predictions = load_chen_predictions(args.chen_predictions)
    corral = None

    total_reward = 0.0
    round_no = 0
    reward_rows: List[dict] = []

    for batch in loader:
        sample_ids, Xs, ys, _, _, _ = batch
        sample_ids_list = [int(x) for x in sample_ids.tolist()]
        Xs = Xs.to(device)
        ys = ys.to(device, dtype=torch.long)

        is_static = learner_kind == "static"

        if model is None and neural_model is None and not is_static:
            if learner_kind == "neural_ts":
                neural_model = NeuralPairScorer(
                    context_dim=Xs.shape[1],
                    action_dim=actions.shape[1],
                    hidden_dim=args.neural_hidden_dim,
                ).to(device)
                opt = torch.optim.Adam(neural_model.parameters(), lr=args.neural_lr)
            else:
                model = Bilinear(dobs=Xs.shape[1], daction=actions.shape[1], device=device)
                opt = torch.optim.Adam(model.parameters(), lr=args.init_lr)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lr_lambda=lambda t: math.sqrt(args.tzero) / math.sqrt(args.tzero + t),
            )
            if learner_kind == "chen":
                corral = CorralFastIGW(
                    eta=args.corral_eta,
                    nalgos=2,
                    min_prob=args.corral_min_prob,
                    device=device,
                )

        if is_static:
            assert hint_matrix is not None
            sample = static_sample_from_hint_matrix(
                hint_matrix=hint_matrix,
                sample_ids=sample_ids_list,
                method=args.method,
                num_labels=num_labels,
                rng=static_rng,
                device=device,
            )
            with torch.no_grad():
                reward = (sample == ys).float().unsqueeze(1)
            loss = torch.tensor(0.0, device=device)
        else:
            assert opt is not None and scheduler is not None
            opt.zero_grad()
            if learner_kind == "neural_ts":
                assert neural_model is not None
                base_scores = neural_model(args.context_scale * Xs, actions)
            else:
                assert model is not None
                base_scores = model(args.context_scale * Xs, actions)
            hint_dense = dense_hint_for_batch(
                hint_kind=hint_kind,
                hint_matrix=hint_matrix,
                sample_ids=sample_ids_list,
                ys=ys,
                num_labels=num_labels,
                device=device,
                random_prior_state=random_prior_state,
            )

            with torch.no_grad():
                if hint_kind in {"llm", "bm25", "oracle", "random"} and learner_kind != "chen":
                    assert hint_dense is not None
                    select_scores = add_hint_prior(
                        base_scores,
                        hint_dense,
                        lambda_hint=args.lambda_hint,
                        epsilon_prior=args.epsilon_prior,
                    )
                else:
                    select_scores = base_scores

                if learner_kind == "spanner_greedy":
                    assert sampler is not None
                    sample = sampler.sample(select_scores)
                elif learner_kind == "linucb":
                    ucb = args.linucb_alpha / torch.sqrt(action_counts + 1.0)
                    sample = torch.argmax(select_scores + ucb.reshape(1, -1), dim=1)
                elif learner_kind == "squarecb":
                    sample = squarecb_sample(
                        select_scores,
                        gamma=args.squarecb_gamma,
                        max_other_mass=args.squarecb_max_other_mass,
                    )
                elif learner_kind == "neural_ts":
                    scale = args.neural_noise / math.sqrt(round_no + 1.0)
                    sample = torch.argmax(select_scores + scale * torch.randn_like(select_scores), dim=1)
                elif learner_kind == "chen":
                    assert sampler is not None
                    bandit_sample = sampler.sample(base_scores)
                    assert corral is not None
                    algo, invpalgo = corral.sample_algo(int(ys.shape[0]))
                    lm_labels = chen_labels_from_cache(
                        sample_ids_list,
                        bandit_sample,
                        prediction_cache=chen_predictions,
                        hint_dense=hint_dense,
                    )
                    sample = corral.sample(algo, lm_labels, bandit_sample)
                else:
                    raise ValueError(f"unsupported learner {learner_kind}")

                reward = (sample == ys).float().unsqueeze(1)
                if learner_kind == "linucb":
                    action_counts.scatter_add_(
                        0, sample, torch.ones_like(sample, dtype=torch.float32)
                    )

            sample_logits = torch.gather(base_scores, dim=1, index=sample.unsqueeze(1))
            loss = log_loss(sample_logits, reward)
            loss.backward()
            opt.step()
            scheduler.step()

        if learner_kind == "chen":
            assert corral is not None
            corral.update(algo, invpalgo, reward)

        rewards = reward.squeeze(1).detach().cpu().tolist()
        actions_taken = sample.detach().cpu().tolist()
        labels = ys.detach().cpu().tolist()
        losses = [float(loss.detach().cpu().item())] * len(rewards)
        for sample_id, action, label, r, loss_value in zip(
            sample_ids_list, actions_taken, labels, rewards, losses
        ):
            round_no += 1
            total_reward += float(r)
            reward_rows.append(
                {
                    "round": round_no,
                    "sample_id": sample_id,
                    "action": int(action),
                    "label": int(label),
                    "reward": float(r),
                    "cumulative_reward": total_reward,
                    "cumulative_average_reward": total_reward / round_no,
                    "regret": round_no - total_reward,
                    "loss": loss_value,
                }
            )

    if not reward_rows:
        raise ValueError("No rounds were executed")

    hint_meta = maybe_load_hint_meta(hint_path)
    run_id = default_run_id(args, hint_meta)
    output_dir = Path(args.output_dir)
    rewards_path = output_dir / f"rewards_{run_id}.csv"
    write_reward_csv(rewards_path, reward_rows)

    summary = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "method": args.method,
        "learner": learner_kind,
        "hint_kind": hint_kind,
        "seed": args.seed,
        "rounds": round_no,
        "cumulative_reward": total_reward,
        "final_cumulative_average_reward": total_reward / round_no,
        "final_hit_rate": total_reward / round_no,
        "regret": round_no - total_reward,
        "lambda_hint": args.lambda_hint,
        "epsilon_prior": args.epsilon_prior,
        "rank": args.rank,
        "batch_size": args.batch_size,
        "init_lr": args.init_lr,
        "tzero": args.tzero,
        "epsilon": args.epsilon,
        "epsilon_tzero": args.epsilon_tzero,
        "context_scale": args.context_scale,
        "random_hint_size": args.random_hint_size,
        "linucb_alpha": args.linucb_alpha,
        "squarecb_gamma": args.squarecb_gamma,
        "squarecb_max_other_mass": args.squarecb_max_other_mass,
        "neural_hidden_dim": args.neural_hidden_dim,
        "neural_lr": args.neural_lr,
        "neural_noise": args.neural_noise,
        "top_k": hint_meta.get("top_k", ""),
        "tau": hint_meta.get("tau", ""),
        "max_keywords": hint_meta.get("max_keywords", ""),
        "rewards_path": str(rewards_path),
    }
    if not args.no_update_summary:
        update_summary(output_dir / "summary.csv", summary)
    return summary


def parse_args(argv: Optional[Iterable[str]] = None):
    parser = argparse.ArgumentParser(description="Run oneshot wikilinks bandit experiments")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--method", choices=METHODS, default=None)
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--synthetic-samples", type=int, default=None)
    parser.add_argument("--synthetic-labels", type=int, default=None)
    parser.add_argument("--hint-distribution", default=None)
    parser.add_argument("--bm25-hint-distribution", default=None)
    parser.add_argument("--chen-predictions", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--init-lr", type=float, default=None)
    parser.add_argument("--tzero", type=float, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--epsilon-tzero", type=float, default=None)
    parser.add_argument("--context-scale", type=float, default=None)
    parser.add_argument("--lambda-hint", type=float, default=None)
    parser.add_argument("--epsilon-prior", type=float, default=None)
    parser.add_argument("--corral-eta", type=float, default=None)
    parser.add_argument("--corral-min-prob", type=float, default=None)
    parser.add_argument("--random-hint-size", type=int, default=None)
    parser.add_argument("--linucb-alpha", type=float, default=None)
    parser.add_argument("--squarecb-gamma", type=float, default=None)
    parser.add_argument("--squarecb-max-other-mass", type=float, default=None)
    parser.add_argument("--neural-hidden-dim", type=int, default=None)
    parser.add_argument("--neural-lr", type=float, default=None)
    parser.add_argument("--neural-noise", type=float, default=None)
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--no-update-summary", action="store_true")
    raw = parser.parse_args(argv)

    defaults = {
        "method": "linucb_llm",
        "dataset_path": "../data/mydataset.5000.pickle.gz",
        "run_name": None,
        "synthetic": False,
        "synthetic_samples": 256,
        "synthetic_labels": 32,
        "hint_distribution": None,
        "bm25_hint_distribution": None,
        "chen_predictions": None,
        "output_dir": "results",
        "seed": 1,
        "max_rounds": None,
        "batch_size": 32,
        "device": "auto",
        "rank": 50,
        "init_lr": 0.33,
        "tzero": 100000.0,
        "epsilon": 1.0,
        "epsilon_tzero": 10.0,
        "context_scale": 1e-4,
        "lambda_hint": 0.1,
        "epsilon_prior": 1e-8,
        "corral_eta": 0.05,
        "corral_min_prob": 0.2,
        "random_hint_size": 100,
        "linucb_alpha": 0.25,
        "legacy_linucb_alpha": None,
        "squarecb_gamma": 10.0,
        "squarecb_max_other_mass": 0.5,
        "neural_hidden_dim": 128,
        "neural_lr": 1e-3,
        "neural_noise": 0.1,
        "no_shuffle": False,
        "no_update_summary": False,
    }
    config = normalize_config(load_config(raw.config))
    defaults.update({k: v for k, v in config.items() if k in defaults})
    for key, value in vars(raw).items():
        if value is not None:
            defaults[key] = value
    if raw.linucb_alpha is not None:
        defaults["legacy_linucb_alpha"] = None
    return argparse.Namespace(**defaults)


def main(argv: Optional[Iterable[str]] = None):
    args = parse_args(argv)
    if args.legacy_linucb_alpha is None or args.legacy_linucb_alpha == args.linucb_alpha:
        print(json.dumps(run(args), indent=2, ensure_ascii=False))
        return

    legacy_args = argparse.Namespace(**vars(args))
    legacy_args.linucb_alpha = args.legacy_linucb_alpha
    legacy_args.output_dir = Path(args.output_dir) / "legacy_alpha"
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        summaries = list(pool.map(run, (args, legacy_args)))
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
