from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common import append_manifest, load_config, load_labels


METHODS = {"our"}

METHOD_CONFIGS = {
    "our": ("linucb", "llm"),
}


class MyDataset(torch.utils.data.Dataset):
    """Compatibility shim for pickles created with MyDataset in __main__."""

    def __len__(self):
        return self.Xs.shape[0]

    def __getitem__(self, index):
        return self.Xs[index], self.text_titles[index], self.text_contents[index], self.ys[index]


class IndexedChenDataset(torch.utils.data.Dataset):
    def __init__(self, base, limit: int | None = None):
        self.base = base
        self.limit = min(limit, len(base)) if limit is not None else len(base)

    def __len__(self):
        return self.limit

    def __getitem__(self, index):
        xs = self.base.Xs[index]
        ys = self.base.ys[index]
        return int(index), xs, ys


def collate_indexed(batch):
    indices, xs, ys = zip(*batch)
    max_len = max(len(y) for y in ys)
    padded = [list(y) + [-1] * (max_len - len(y)) for y in ys]
    return (
        torch.tensor(indices, dtype=torch.long),
        torch.stack(xs),
        torch.tensor(padded, dtype=torch.long),
    )


def load_chen_module(path: str):
    spec = importlib.util.spec_from_file_location("chen_bandit_original", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import Chen bandit code from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_chen_dataset(path: str):
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)


def build_raw_to_chen(dataset, labels: list[str]) -> np.ndarray:
    raw_to_chen = np.full(len(labels), -1, dtype=np.int64)
    for raw_id, label in enumerate(labels):
        if label in dataset.labelfeats:
            raw_to_chen[raw_id] = int(dataset.labelfeats[label][0])
    missing = int((raw_to_chen < 0).sum())
    if missing:
        raise RuntimeError(f"{missing} raw labels are missing from Chen labelfeats")
    return raw_to_chen


def reward_for_actions(actions: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    return (ys == actions.reshape(-1, 1)).any(dim=1).float().reshape(-1, 1)


def easy_add(acc, value: float):
    acc += torch.tensor(float(value))


def acc_mean_float(acc) -> float:
    value = acc.mean()
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def sparse_prior_batch(
    *,
    prior_kind: str,
    indices_np: np.ndarray,
    ys: torch.Tensor,
    hints,
    raw_to_chen: np.ndarray,
    n_actions: int,
    rng: np.random.Generator,
    random_size: int,
    prior_eps: float,
    prior_form: str,
    hint_top_m: int | None,
    hint_threshold: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(indices_np)
    if prior_kind == "none":
        return np.zeros((n, n_actions), dtype=np.float32), np.zeros((n, n_actions), dtype=bool)

    if prior_form == "log":
        prior = np.full((n, n_actions), math.log(prior_eps), dtype=np.float32)
    else:
        prior = np.zeros((n, n_actions), dtype=np.float32)
    support = np.zeros((n, n_actions), dtype=bool)

    if prior_kind == "random":
        size = min(random_size, n_actions)
        for i in range(n):
            picked = rng.choice(n_actions, size=size, replace=False)
            if prior_form == "log":
                prior[i, picked] = math.log(1.0 / size + prior_eps)
            elif prior_form == "sqrt":
                prior[i, picked] = math.sqrt(1.0 / size)
            else:
                prior[i, picked] = 1.0 if prior_form in {"binary", "fixed_bonus"} else 1.0 / size
            support[i, picked] = True
    elif prior_kind == "oracle":
        ys_np = ys.detach().cpu().numpy()
        for i in range(n):
            valid = ys_np[i][ys_np[i] >= 0].astype(np.int64)
            if len(valid) == 0:
                prior[i, :] = 0.0
                support[i, :] = True
                continue
            if prior_form == "log":
                prior[i, valid] = math.log(1.0 / len(valid) + prior_eps)
            elif prior_form == "sqrt":
                prior[i, valid] = math.sqrt(1.0 / len(valid))
            else:
                prior[i, valid] = 1.0 if prior_form in {"binary", "fixed_bonus"} else 1.0 / len(valid)
            support[i, valid] = True
    elif prior_kind in {"llm", "bm25"}:
        for i, sample_idx in enumerate(indices_np):
            row = hints.getrow(int(sample_idx))
            if row.nnz == 0:
                prior[i, :] = 0.0
                support[i, :] = True
                continue
            mapped = raw_to_chen[row.indices]
            keep = mapped >= 0
            if not np.any(keep):
                prior[i, :] = 0.0
                support[i, :] = True
                continue
            mapped = mapped[keep]
            values = row.data[keep].astype(np.float64)
            if hint_threshold is not None and hint_threshold > 0:
                threshold_keep = values >= hint_threshold
                mapped = mapped[threshold_keep]
                values = values[threshold_keep]
            if hint_top_m is not None and hint_top_m > 0 and len(values) > hint_top_m:
                top = np.argpartition(-values, hint_top_m - 1)[:hint_top_m]
                mapped = mapped[top]
                values = values[top]
            if len(values) == 0:
                prior[i, :] = 0.0
                support[i, :] = True
                continue
            total = float(values.sum())
            if total <= 0:
                prior[i, :] = 0.0
                support[i, :] = True
                continue
            probs = values / total
            if prior_form == "log":
                prior[i, mapped] = np.log(probs + prior_eps).astype(np.float32)
            elif prior_form == "prob":
                prior[i, mapped] = probs.astype(np.float32)
            elif prior_form == "sqrt":
                prior[i, mapped] = np.sqrt(probs).astype(np.float32)
            elif prior_form in {"binary", "fixed_bonus"}:
                prior[i, mapped] = 1.0
            else:
                raise ValueError(f"unsupported prior_form {prior_form}")
            support[i, mapped] = True
    else:
        raise ValueError(prior_kind)

    if prior_form == "log":
        row_max = np.max(prior, axis=1, keepdims=True)
        prior = prior - row_max
    return prior.astype(np.float32), support


def effective_lambda(args, total_seen: int, total_rounds: int) -> float:
    if args.lambda_schedule == "constant":
        return float(args.lambda_prior)
    progress = min(max(total_seen / float(max(total_rounds, 1)), 0.0), 1.0)
    if args.lambda_schedule == "linear_decay":
        return float(args.lambda_final + (args.lambda_prior - args.lambda_final) * (1.0 - progress))
    if args.lambda_schedule == "sqrt_decay":
        return float(args.lambda_final + (args.lambda_prior - args.lambda_final) * math.sqrt(1.0 - progress))
    raise ValueError(f"unsupported lambda_schedule {args.lambda_schedule}")


def mask_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid_rows = mask.any(dim=1, keepdim=True)
    safe_mask = torch.where(valid_rows, mask, torch.ones_like(mask))
    return logits.masked_fill(~safe_mask, -1.0e9)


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


def learn_online(args, config: dict) -> tuple[dict, list[dict]]:
    if args.method not in METHODS:
        raise ValueError(f"unsupported method {args.method}")
    _, prior_kind = METHOD_CONFIGS[args.method]
    learner_kind = args.base_learner

    chen = load_chen_module(config["paths"].get("chen_bandit", str(Path(config["paths"]["chen_repo"]) / "bandit.py")))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed + 7919)
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")

    dataset = load_chen_dataset(config["paths"]["chen_pickle"])
    labels = load_labels(config["paths"]["labels"])
    raw_to_chen = build_raw_to_chen(dataset, labels)
    hint_path = None
    if prior_kind == "llm":
        hint_path = args.hints
    elif prior_kind == "bm25":
        hint_path = args.bm25_hints
    hints = sparse.load_npz(hint_path).tocsr() if hint_path else None
    planned_rows = min(int(args.rounds), len(dataset)) if args.rounds else len(dataset)
    if hints is not None and hints.shape[0] < planned_rows:
        raise RuntimeError(f"hint rows {hints.shape[0]} < planned run rows {planned_rows}")

    labelfeatsdict = {n: v for n, v in dataset.labelfeats.values()}
    labelfeats = [torch.tensor(labelfeatsdict[n]).float().unsqueeze(0) for n in range(len(labelfeatsdict))]
    zs = torch.cat(labelfeats, dim=0).to(device)

    if args.rank is not None:
        with torch.no_grad():
            u, s, _ = torch.linalg.svd(zs, full_matrices=False)
            zs = u[:, : args.rank] @ torch.diag(s[: args.rank])

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    limit = args.rounds if args.rounds and args.rounds < len(dataset) else None
    loader = torch.utils.data.DataLoader(
        IndexedChenDataset(dataset, limit=limit),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate_indexed,
        num_workers=0,
    )

    model = None
    neural_model = None
    log_loss = torch.nn.BCEWithLogitsLoss()
    avreward = chen.EasyAcc()
    avrewardsincelast = chen.EasyAcc()
    avreward_list = []
    avrewardsincelast_list = []
    avreward_steps = []
    rows: list[dict] = []
    total_reward = 0.0
    total_seen = 0
    action_counts = None
    changed_total = 0.0
    support_total = 0.0
    base_support_total = 0.0
    start_time = time.time()

    for bno, (indices, xs, ys) in enumerate(loader):
        xs = xs.to(device)
        ys = ys.to(device)
        indices_np = indices.numpy()

        if model is None and neural_model is None:
            if learner_kind == "neural_ts":
                neural_model = NeuralPairScorer(
                    context_dim=xs.shape[1],
                    action_dim=zs.shape[1],
                    hidden_dim=args.neural_hidden_dim,
                ).to(device)
                opt = torch.optim.Adam(neural_model.parameters(), lr=args.neural_lr)
            else:
                model = chen.Bilinear(dobs=xs.shape[1], daction=zs.shape[1], naction=zs.shape[0], device=device)
                opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.initlr)
            if learner_kind == "spanner_greedy":
                sampler = chen.SpannerEG(actions=zs, epsilon=args.epsilon, tzero=args.epsilontzero)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lr_lambda=lambda t: math.sqrt(args.tzero) / math.sqrt(args.tzero + t),
            )
            action_counts = torch.zeros(zs.shape[0], device=device)

        opt.zero_grad()
        if learner_kind == "neural_ts":
            assert neural_model is not None
            base_logit = neural_model(0.0001 * xs, zs)
        else:
            assert model is not None
            base_logit = model.forward(0.0001 * xs, zs)

        with torch.no_grad():
            prior_np, support_np = sparse_prior_batch(
                prior_kind=prior_kind,
                indices_np=indices_np,
                ys=ys,
                hints=hints,
                raw_to_chen=raw_to_chen,
                n_actions=zs.shape[0],
                rng=rng,
                random_size=args.random_hint_size,
                prior_eps=args.prior_eps,
                prior_form=args.prior_form,
                hint_top_m=args.hint_top_m,
                hint_threshold=args.hint_threshold,
            )
            prior = torch.from_numpy(prior_np).to(device)
            support_mask = torch.from_numpy(support_np).to(device)
            lambda_now = effective_lambda(args, total_seen, len(loader.dataset))
            fused_logit = base_logit + lambda_now * prior
            select_logit = fused_logit
            if args.candidate_mode == "hint_support":
                select_logit = mask_logits(fused_logit, support_mask)
            elif args.candidate_mode == "hint_support_base":
                select_logit = mask_logits(base_logit, support_mask)
            elif args.candidate_mode == "base_topm_rerank":
                k = min(args.base_top_m, base_logit.shape[1])
                top_idx = torch.topk(base_logit, k=k, dim=1).indices
                top_mask = torch.zeros_like(support_mask)
                top_mask.scatter_(1, top_idx, True)
                select_logit = mask_logits(fused_logit, top_mask)
            elif args.candidate_mode != "all":
                raise ValueError(f"unsupported candidate_mode {args.candidate_mode}")
            base_top1 = torch.argmax(base_logit, dim=1)
            select_top1 = torch.argmax(select_logit, dim=1)
            if learner_kind == "spanner_greedy":
                sample = sampler.sample(select_logit)
            elif learner_kind == "linucb":
                assert action_counts is not None
                ucb = args.linucb_alpha / torch.sqrt(action_counts + 1.0)
                sample = torch.argmax(select_logit + ucb.reshape(1, -1), dim=1)
            elif learner_kind == "squarecb":
                sample = squarecb_sample(
                    select_logit,
                    gamma=args.squarecb_gamma,
                    max_other_mass=args.squarecb_max_other_mass,
                )
            elif learner_kind == "neural_ts":
                scale = args.neural_noise / math.sqrt(total_seen + 1.0)
                sample = torch.argmax(select_logit + scale * torch.randn_like(select_logit), dim=1)
            else:
                raise ValueError(f"unsupported learner {learner_kind}")
            reward = reward_for_actions(sample, ys)
            if learner_kind == "linucb":
                assert action_counts is not None
                action_counts.scatter_add_(0, sample, torch.ones_like(sample, dtype=torch.float32))

        sample_logit = torch.gather(input=base_logit, index=sample.unsqueeze(1), dim=1)
        loss = log_loss(sample_logit, reward)
        loss.backward()
        opt.step()
        scheduler.step()

        with torch.no_grad():
            n = int(sample.shape[0])
            batch_reward = float(torch.sum(reward).item())
            batch_mean = float(torch.mean(reward).item())
            easy_add(avreward, batch_mean)
            easy_add(avrewardsincelast, batch_mean)
            total_reward += batch_reward
            total_seen += n

            sample_np = sample.detach().cpu().numpy()
            base_np = base_top1.detach().cpu().numpy()
            select_np = select_top1.detach().cpu().numpy()
            changed_total += float(np.sum(select_np != base_np))
            if support_np.size:
                support_total += float(np.sum(support_np[np.arange(n), sample_np]))
                base_support_total += float(np.sum(support_np[np.arange(n), base_np]))

        if bno % args.log_interval == 0:
            print(
                f"[{args.run_name} seed={args.seed}] "
                f"t={total_seen} hit_rate={total_reward / max(total_seen, 1):.6f}",
                flush=True,
            )
            avreward_list.append(acc_mean_float(avreward))
            avrewardsincelast_list.append(acc_mean_float(avrewardsincelast))
            avreward_steps.append(int(avreward.n))
            rows.append(
                {
                    "t": total_seen,
                    "sample_id": "",
                    "method": args.run_name,
                    "seed": args.seed,
                    "action": "",
                    "reward": batch_mean,
                    "cumulative_reward": int(total_reward),
                    "regret": int(total_seen - total_reward),
                    "hit_rate": total_reward / max(total_seen, 1),
                    "prob_action": "",
                    "alpha": "",
                    "eta": "",
                    "lambda_prior": args.lambda_prior,
                    "lambda_effective": lambda_now,
                    "prior_form": args.prior_form,
                    "candidate_mode": args.candidate_mode,
                    "update_logit": args.update_logit,
                    "hint_top_m": args.hint_top_m if args.hint_top_m is not None else "",
                    "hint_threshold": args.hint_threshold if args.hint_threshold is not None else "",
                    "prior_changed_action_rate": changed_total / max(total_seen, 1),
                    "chosen_action_in_hint_support": support_total / max(total_seen, 1),
                    "base_top1_in_hint_support": base_support_total / max(total_seen, 1),
                }
            )
            avrewardsincelast = chen.EasyAcc()

    avreward_list.append(acc_mean_float(avreward))
    avrewardsincelast_list.append(acc_mean_float(avrewardsincelast))
    avreward_steps.append(int(avreward.n))
    final_row = {
        "t": total_seen,
        "sample_id": "",
        "method": args.run_name,
        "seed": args.seed,
        "action": "",
        "reward": "",
        "cumulative_reward": int(total_reward),
        "regret": int(total_seen - total_reward),
        "hit_rate": total_reward / max(total_seen, 1),
        "prob_action": "",
        "alpha": "",
        "eta": "",
        "lambda_prior": args.lambda_prior,
        "lambda_effective": effective_lambda(args, total_seen, len(loader.dataset)),
        "prior_form": args.prior_form,
        "candidate_mode": args.candidate_mode,
        "update_logit": args.update_logit,
        "hint_top_m": args.hint_top_m if args.hint_top_m is not None else "",
        "hint_threshold": args.hint_threshold if args.hint_threshold is not None else "",
        "prior_changed_action_rate": changed_total / max(total_seen, 1),
        "chosen_action_in_hint_support": support_total / max(total_seen, 1),
        "base_top1_in_hint_support": base_support_total / max(total_seen, 1),
    }
    if not rows or rows[-1]["t"] != total_seen:
        rows.append(final_row)
    else:
        rows[-1] = final_row

    results = {
        "method": args.run_name,
        "base_method": args.method,
        "learner": learner_kind,
        "prior_kind": prior_kind,
        "hint_path": str(hint_path) if hint_path else "",
        "seed": args.seed,
        "steps": avreward_steps,
        "avreward_bandit": avreward_list,
        "avrewardsincelast_bandit": avrewardsincelast_list,
        "total_seen": total_seen,
        "total_reward": total_reward,
        "hit_rate_exact": total_reward / max(total_seen, 1),
        "prior_changed_action_rate": changed_total / max(total_seen, 1),
        "chosen_action_in_hint_support": support_total / max(total_seen, 1),
        "base_top1_in_hint_support": base_support_total / max(total_seen, 1),
        "lambda_prior": args.lambda_prior,
        "lambda_schedule": args.lambda_schedule,
        "lambda_final": args.lambda_final,
        "prior_form": args.prior_form,
        "candidate_mode": args.candidate_mode,
        "update_logit": args.update_logit,
        "hint_top_m": args.hint_top_m,
        "hint_threshold": args.hint_threshold,
        "base_top_m": args.base_top_m,
        "linucb_alpha": args.linucb_alpha,
        "squarecb_gamma": args.squarecb_gamma,
        "squarecb_max_other_mass": args.squarecb_max_other_mass,
        "neural_hidden_dim": args.neural_hidden_dim,
        "neural_lr": args.neural_lr,
        "neural_noise": args.neural_noise,
        "prior_eps": args.prior_eps,
        "total_times": time.time() - start_time,
        "method_note": f"Chen bandit.py Bilinear with {learner_kind} and a sparse hint prior on action-selection logits.",
    }
    return results, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--hints", default="llm_hint/hint_distributions.npz")
    parser.add_argument("--bm25-hints", default="llm_hint/bm25_hint_distributions.npz")
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument(
        "--base-learner",
        choices=("linucb", "spanner_greedy"),
        help="Run one learner at the requested lambda. By default, compare both learners at both lambdas.",
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--lambda-prior", type=float, default=None)
    parser.add_argument("--prior-eps", type=float, default=None)
    parser.add_argument("--random-hint-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--initlr", type=float, default=None)
    parser.add_argument("--tzero", type=float, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--epsilontzero", type=float, default=None)
    parser.add_argument("--linucb-alpha", type=float, default=None)
    parser.add_argument("--squarecb-gamma", type=float, default=None)
    parser.add_argument("--squarecb-max-other-mass", type=float, default=None)
    parser.add_argument("--neural-hidden-dim", type=int, default=None)
    parser.add_argument("--neural-lr", type=float, default=None)
    parser.add_argument("--neural-noise", type=float, default=None)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--prior-form", choices=["log", "prob", "sqrt", "binary", "fixed_bonus"], default="log")
    parser.add_argument("--hint-top-m", type=int, default=None)
    parser.add_argument("--hint-threshold", type=float, default=None)
    parser.add_argument(
        "--candidate-mode",
        choices=["all", "hint_support", "hint_support_base", "base_topm_rerank"],
        default="all",
    )
    parser.add_argument("--base-top-m", type=int, default=100)
    parser.add_argument("--update-logit", choices=["base"], default="base")
    parser.add_argument("--lambda-schedule", choices=["constant", "linear_decay", "sqrt_decay"], default="constant")
    parser.add_argument("--lambda-final", type=float, default=0.0)
    parser.add_argument("--cuda", action="store_true", default=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    chen_cfg = config.get("spanner_greedy", {})
    args.lambda_prior = float(args.lambda_prior if args.lambda_prior is not None else chen_cfg.get("lambda_prior", 0.10))
    args.prior_eps = float(args.prior_eps if args.prior_eps is not None else chen_cfg.get("prior_eps", 1e-8))
    args.random_hint_size = int(
        args.random_hint_size if args.random_hint_size is not None else config["hint"].get("random_hint_size", 100)
    )
    args.batch_size = int(args.batch_size if args.batch_size is not None else chen_cfg.get("batch_size", 32))
    args.rank = int(args.rank if args.rank is not None else chen_cfg.get("rank", 50))
    args.initlr = float(args.initlr if args.initlr is not None else chen_cfg.get("initlr", 1 / 3))
    args.tzero = float(args.tzero if args.tzero is not None else chen_cfg.get("tzero", 1000))
    args.epsilon = float(args.epsilon if args.epsilon is not None else chen_cfg.get("epsilon", 1.0))
    args.epsilontzero = float(
        args.epsilontzero if args.epsilontzero is not None else chen_cfg.get("epsilontzero", 10)
    )
    args.linucb_alpha = float(args.linucb_alpha if args.linucb_alpha is not None else chen_cfg.get("linucb_alpha", 0.25))
    args.squarecb_gamma = float(
        args.squarecb_gamma if args.squarecb_gamma is not None else chen_cfg.get("squarecb_gamma", 10.0)
    )
    args.squarecb_max_other_mass = float(
        args.squarecb_max_other_mass
        if args.squarecb_max_other_mass is not None
        else chen_cfg.get("squarecb_max_other_mass", 0.5)
    )
    args.neural_hidden_dim = int(
        args.neural_hidden_dim if args.neural_hidden_dim is not None else chen_cfg.get("neural_hidden_dim", 128)
    )
    args.neural_lr = float(args.neural_lr if args.neural_lr is not None else chen_cfg.get("neural_lr", 1e-3))
    args.neural_noise = float(
        args.neural_noise if args.neural_noise is not None else chen_cfg.get("neural_noise", 0.1)
    )
    if args.base_learner is not None:
        args.run_name = args.run_name or default_run_name(args)
        save_results(args, *learn_online(args, config))
        return

    args.base_learner = METHOD_CONFIGS[args.method][0]
    spanner_args = companion_run(args, "spanner_greedy", base_learner="spanner_greedy")
    legacy_lambda = float(chen_cfg.get("legacy_lambda_prior", 0.05))
    legacy_linucb = companion_run(args, "legacy", lambda_prior=legacy_lambda)
    legacy_spanner = companion_run(spanner_args, "legacy", lambda_prior=legacy_lambda)
    run_settings = (args, legacy_spanner, spanner_args, legacy_linucb)
    for run_args in run_settings:
        run_args.run_name = run_args.run_name or default_run_name(run_args)

    failures = []
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        runs = {pool.submit(learn_online, run_args, config): run_args for run_args in run_settings}
        for future in as_completed(runs):
            run_args = runs[future]
            try:
                save_results(run_args, *future.result())
            except Exception as exc:
                failures.append((run_args.run_name, exc))
    if failures:
        details = ", ".join(f"{name}: {exc}" for name, exc in failures)
        raise RuntimeError(f"SPICE run failed for {details}") from failures[0][1]


def companion_run(args: argparse.Namespace, suffix: str, **overrides) -> argparse.Namespace:
    run_args = argparse.Namespace(**(vars(args) | overrides))
    if args.run_name or suffix == "legacy":
        run_args.run_name = f"{args.run_name or default_run_name(run_args)}_{suffix}"
    for option in ("output", "output_json"):
        value = getattr(run_args, option)
        if value:
            output = Path(value)
            setattr(run_args, option, str(output.with_stem(f"{output.stem}_{suffix}")))
    return run_args


def default_run_name(args: argparse.Namespace) -> str:
    if args.base_learner == "spanner_greedy":
        return args.method
    return f"{args.method}_{args.base_learner}"


def save_results(args: argparse.Namespace, results: dict, rows: list[dict]) -> None:
    lambda_tag = str(args.lambda_prior).replace(".", "p").replace("-", "m")
    default_stem = args.run_name
    if not args.output and METHOD_CONFIGS[args.method][1] != "none":
        default_stem = f"{args.run_name}_lam{lambda_tag}_{args.prior_form}_{args.lambda_schedule}"
    out = Path(args.output or f"results/main/rewards_{default_stem}_seed{args.seed}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    pd.DataFrame(rows).to_csv(out, index=False)
    meta = Path(args.output_json or out.with_suffix(".json"))
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(results, indent=2), encoding="utf-8")
    append_manifest(out, kind="contextual_hint_rewards", note=f"{args.method}, seed={args.seed}")
    append_manifest(meta, kind="contextual_hint_metadata", note=f"{args.method}, seed={args.seed}")


if __name__ == "__main__":
    main()
