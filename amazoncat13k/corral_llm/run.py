from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common import append_manifest, load_config, load_labels


class MyDataset(torch.utils.data.Dataset):
    """Compatibility shim for pickles created with MyDataset in __main__."""

    def __len__(self):
        return self.Xs.shape[0]

    def __getitem__(self, index):
        return self.Xs[index], self.text_titles[index], self.text_contents[index], self.ys[index]


class IndexedChenDataset(torch.utils.data.Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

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
    spec = importlib.util.spec_from_file_location("chen_corral_original", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import Chen code from {path}")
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


def build_or_load_top1_cache(hints_path: str, cache_path: str, raw_to_chen: np.ndarray) -> np.ndarray:
    cache = Path(cache_path)
    if cache.exists():
        return np.load(cache)
    hints = sparse.load_npz(hints_path).tocsr()
    out = np.zeros(hints.shape[0], dtype=np.int64)
    for i in range(hints.shape[0]):
        start, end = hints.indptr[i], hints.indptr[i + 1]
        if start == end:
            continue
        local = int(np.argmax(hints.data[start:end]))
        raw_action = int(hints.indices[start + local])
        out[i] = raw_to_chen[raw_action]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    append_manifest(cache, kind="chen_top1_cache", note="Qwen hint top-1 mapped to Chen action ids")
    return out


def reward_for_actions(actions: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    return (ys == actions.reshape(-1, 1)).any(dim=1).float().reshape(-1, 1)


def easy_add(acc, value: float):
    acc += torch.tensor(float(value))


def learn_online_chen(args, config: dict) -> dict:
    chen = load_chen_module(config["paths"]["chen_corral_clip"])
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")

    dataset = load_chen_dataset(config["paths"]["chen_pickle"])
    labels = load_labels(config["paths"]["labels"])
    raw_to_chen = build_raw_to_chen(dataset, labels)
    top1_chen = build_or_load_top1_cache(args.hints, args.top1_cache, raw_to_chen)
    if len(top1_chen) < len(dataset):
        raise RuntimeError(f"top1 cache has {len(top1_chen)} rows, dataset has {len(dataset)}")

    labelfeatsdict = {n: v for n, v in dataset.labelfeats.values()}
    labelfeats = [torch.tensor(labelfeatsdict[n]).float().unsqueeze(0) for n in range(len(labelfeatsdict))]
    zs = torch.cat(labelfeats, dim=0).to(device)

    if args.rank is not None:
        with torch.no_grad():
            u, s, _ = torch.linalg.svd(zs, full_matrices=False)
            zs = u[:, : args.rank] @ torch.diag(s[: args.rank])

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(
        IndexedChenDataset(dataset),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate_indexed,
        num_workers=0,
    )

    model = None
    log_loss = torch.nn.BCEWithLogitsLoss()
    avreward_bandit = chen.EasyAcc()
    avrewardsincelast_bandit = chen.EasyAcc()
    avreward_corral = chen.EasyAcc()
    avrewardsincelast_corral = chen.EasyAcc()
    algo_sincelast_corral = chen.EasyAcc()
    avreward_bandit_list = []
    avrewardsincelast_bandit_list = []
    avreward_corral_list = []
    avrewardsincelast_corral_list = []
    algo_corral_list = []
    avreward_steps = []
    total_reward_corral = 0.0
    total_reward_bandit = 0.0
    total_seen = 0
    num_llms = 0.0
    start_time = time.time()

    for bno, (indices, xs, ys) in enumerate(loader):
        xs = xs.to(device)
        ys = ys.to(device)
        indices_np = indices.numpy()

        if model is None:
            model = chen.Bilinear(dobs=xs.shape[1], daction=zs.shape[1], naction=zs.shape[0], device=device)
            bandit_sampler = chen.SpannerEG(actions=zs, epsilon=args.epsilon, tzero=args.epsilontzero)
            opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.initlr)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lr_lambda=lambda t: math.sqrt(args.tzero) / math.sqrt(args.tzero + t),
            )
            corral_sampler = chen.CorralFastIGW(eta=args.corral_eta, nalgos=2, min_prob=args.min_prob, device=device)

        opt.zero_grad()
        bandit_logit = model.forward(0.0001 * xs, zs)

        with torch.no_grad():
            bandit_sample = bandit_sampler.sample(bandit_logit)
            n = bandit_sample.shape[0]
            algo, invpalgo = corral_sampler.sample_algo(n)
            lm_predicted_labels = torch.from_numpy(top1_chen[indices_np]).long().to(device)
            num_llms += torch.sum(algo.float()).item()
            corral_sample = corral_sampler.sample(algo, invpalgo, lm_predicted_labels, bandit_sample)
            reward = reward_for_actions(corral_sample, ys)

        sample_logit = torch.gather(input=bandit_logit, index=corral_sample.unsqueeze(1), dim=1)
        loss = log_loss(sample_logit, reward)
        loss.backward()
        opt.step()
        scheduler.step()

        with torch.no_grad():
            bandit_reward = reward_for_actions(bandit_sample, ys)
            bandit_mean = float(torch.mean(bandit_reward).item())
            corral_mean = float(torch.mean(reward).item())
            easy_add(avreward_bandit, bandit_mean)
            easy_add(avrewardsincelast_bandit, bandit_mean)
            easy_add(avreward_corral, corral_mean)
            easy_add(avrewardsincelast_corral, corral_mean)
            easy_add(algo_sincelast_corral, float(torch.mean(algo.float()).item()))
            corral_sampler.update(algo, invpalgo, reward)

            total_reward_bandit += float(torch.sum(bandit_reward).item())
            total_reward_corral += float(torch.sum(reward).item())
            total_seen += n

        if bno % args.log_interval == 0:
            avreward_bandit_list.append(float(avreward_bandit.mean().item()))
            avrewardsincelast_bandit_list.append(float(avrewardsincelast_bandit.mean().item()))
            avreward_corral_list.append(float(avreward_corral.mean().item()))
            avrewardsincelast_corral_list.append(float(avrewardsincelast_corral.mean().item()))
            algo_corral_list.append(float(algo_sincelast_corral.mean().item()))
            avreward_steps.append(int(avreward_bandit.n))
            avrewardsincelast_bandit = chen.EasyAcc()
            avrewardsincelast_corral = chen.EasyAcc()
            algo_sincelast_corral = chen.EasyAcc()

    avreward_bandit_list.append(float(avreward_bandit.mean().item()))
    avrewardsincelast_bandit_list.append(float(avrewardsincelast_bandit.mean().item()))
    avreward_corral_list.append(float(avreward_corral.mean().item()))
    avrewardsincelast_corral_list.append(float(avrewardsincelast_corral.mean().item()))
    algo_corral_list.append(float(algo_sincelast_corral.mean().item()))
    avreward_steps.append(int(avreward_bandit.n))

    return {
        "steps": avreward_steps,
        "avreward_bandit": avreward_bandit_list,
        "avrewardsincelast_bandit": avrewardsincelast_bandit_list,
        "avreward_corral": avreward_corral_list,
        "avrewardsincelast_corral": avrewardsincelast_corral_list,
        "algo_corral": algo_corral_list,
        "num_llms": num_llms,
        "total_seen": total_seen,
        "total_reward_bandit": total_reward_bandit,
        "total_reward_corral": total_reward_corral,
        "hit_rate_corral_exact": total_reward_corral / max(total_seen, 1),
        "hit_rate_bandit_exact": total_reward_bandit / max(total_seen, 1),
        "total_times": time.time() - start_time,
        "method_note": "Chen Corral/Bilinear/SpannerEG update logic with Qwen hint top-1 as the LLM arm.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--hints", default="llm_hint/hint_distributions.npz")
    parser.add_argument("--top1-cache", default="llm_hint/chen_top1.npy")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--min-prob", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rank", type=int, default=50)
    parser.add_argument("--initlr", type=float, default=1 / 3)
    parser.add_argument("--tzero", type=float, default=1000)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--epsilontzero", type=float, default=10)
    parser.add_argument("--corral-eta", type=float, default=0.05)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--cuda", action="store_true", default=True)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    results = learn_online_chen(args, config)
    out = Path(
        args.output_json
        or f"results/chen/min_prob_{args.min_prob}/seed_{args.seed}/results.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    append_manifest(out, kind="chen_results", note=f"seed={args.seed}")


if __name__ == "__main__":
    main()
