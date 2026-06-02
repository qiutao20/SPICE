# AmazonCat-13K

Expected local data files:

```text
data/mydataset.0.pickle.gz
data/online_samples.jsonl
data/Yf.txt
data/trn.json.gz
```

Download raw data from the Extreme Classification Repository or the Hugging Face mirror listed in the root README, then rebuild the processed pickle/online stream with the original preprocessing.

Main commands, run from each algorithm folder:

```bash
# Bandit-only methods
cd linucb && python run.py --config config.yaml --method linucb_base --seed 1
cd spanner_greedy && python run.py --config config.yaml --method spanner_greedy --seed 1
cd squarecb && python run.py --config config.yaml --method squarecb_base --seed 1
cd neural_ts && python run.py --config config.yaml --method neural_ts_base --seed 1

# LLM/CORRAL/CBLI baselines
cd llm_as_policy && python run.py --ks 1 --no-reward-csv
cd llm_explore && python run.py --no-reward-csv
cd corral_llm && python run.py --config config.yaml --seed 1
cd cbli && python run.py --dataset-path ../data/mydataset.0.pickle.gz --hint-distribution llm_hint/hint_distributions.npz --raw-labels-path ../data/Yf.txt
```

## SPICE

SPICE defaults to `Qwen/Qwen2.5-7B-Instruct`, `bert-base-nli-mean-tokens`, `k=10`,
and LinUCB with `alpha=0.25` and `lambda=0.10`. The default run compares
LinUCB and SpannerGreedy at `lambda=0.10` and `lambda=0.05`.

```bash
cd spice
python generate_keywords.py --config config.yaml
python build_hints.py --config config.yaml
python run.py --config config.yaml --method our --seed 1
```

The AmazonCat bandit runners keep only the minimal Chen et al. learner file
needed by each method.
