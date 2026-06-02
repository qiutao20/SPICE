# OneShotWikiLinks

Expected local data file:

```text
data/mydataset.5000.pickle.gz
```

The dataset is derived from WikiLinks. See the root README for the WikiLinks source page. The processed pickle is not included because it is GB-scale.

Main commands, run from each algorithm folder:

```bash
# Bandit-only methods
cd linucb && python run.py --config config.yaml --method linucb_base --seed 1 --output-dir results
cd spanner_greedy && python run.py --config config.yaml --method spanner_greedy --seed 1 --output-dir results
cd squarecb && python run.py --config config.yaml --method squarecb_base --seed 1 --output-dir results
cd neural_ts && python run.py --config config.yaml --method neural_ts_base --seed 1 --output-dir results

# LLM/CORRAL/CBLI baselines
cd llm_as_policy && python run.py --dataset oneshotwikilinks --ks 1 --no-reward-csv
cd llm_explore && python run.py --dataset oneshotwikilinks --no-reward-csv
cd corral_llm && python run.py --config config.yaml --method chen --seed 1 --hint-distribution llm_hint/hint_distributions.npz --output-dir results
cd cbli && python run.py --dataset-path ../data/mydataset.5000.pickle.gz --hint-distribution llm_hint/hint_distributions.npz
```

## SPICE

SPICE defaults to `Qwen/Qwen2.5-7B-Instruct`,
`bert-base-nli-mean-tokens`, `k=10`, and LinUCB with `alpha=0.25`
and `lambda=0.10`, with a prior floor of `1e-8`. The default run also compares `alpha=50.0`.

```bash
cd spice
python generate_keywords.py --dataset-path ../data/mydataset.5000.pickle.gz --output llm_hint/llm_keywords.jsonl
python build_hints.py --dataset-path ../data/mydataset.5000.pickle.gz --keywords llm_hint/llm_keywords.jsonl --output llm_hint/hint_distributions.npz
python run.py --config config.yaml --method linucb_llm --seed 1 --hint-distribution llm_hint/hint_distributions.npz --output-dir results
```

Full table entries average five seeds. Loop over `--seed 1` through `--seed 5`.
