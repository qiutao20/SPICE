# Wiki10-642

Expected local data file:

```text
data/mydataset.50.pickle.gz
```

This is the filtered Wiki10-31K derivative used in the paper: labels with at least 50 occurrences are retained, and six generic tags are removed. Raw Wiki10-31K is linked in the root README.

Run commands, from each algorithm folder:

```bash
cd linucb && python run.py --dataset-path ../data/mydataset.50.pickle.gz --output-dir results --seed 1 --drop-label-names wikipedia,wiki,reference,article,encyclopedia,definition --drop-empty-filtered-labels
cd spanner_greedy && python run.py --dataset-path ../data/mydataset.50.pickle.gz --output-dir results --seed 1 --drop-label-names wikipedia,wiki,reference,article,encyclopedia,definition --drop-empty-filtered-labels
cd squarecb && python run.py --dataset-path ../data/mydataset.50.pickle.gz --output-dir results --seed 1 --drop-label-names wikipedia,wiki,reference,article,encyclopedia,definition --drop-empty-filtered-labels
cd neural_ts && python run.py --dataset-path ../data/mydataset.50.pickle.gz --output-dir results --seed 1 --drop-label-names wikipedia,wiki,reference,article,encyclopedia,definition --drop-empty-filtered-labels
cd corral_llm && python run.py --dataset-path ../data/mydataset.50.pickle.gz --hint-distribution llm_hint/hint_distributions.npz --output-dir results --seed 1 --rank 300 --batch-size 1 --drop-label-names wikipedia,wiki,reference,article,encyclopedia,definition --drop-empty-filtered-labels
cd llm_as_policy && python run.py --dataset-path ../data/mydataset.50.pickle.gz --hint-distribution llm_hint/hint_distributions.npz --output-dir results --seed 1 --drop-label-names wikipedia,wiki,reference,article,encyclopedia,definition --drop-empty-filtered-labels
cd llm_explore && python run.py --dataset-path ../data/mydataset.50.pickle.gz --hint-distribution llm_hint/hint_distributions.npz --output-dir results --drop-label-names wikipedia,wiki,reference,article,encyclopedia,definition --drop-empty-filtered-labels
cd cbli && python run.py --dataset-path ../data/mydataset.50.pickle.gz --hint-distribution llm_hint/hint_distributions.npz --output-dir results --drop-label-names wikipedia,wiki,reference,article,encyclopedia,definition --drop-empty-filtered-labels
```

## SPICE

SPICE defaults to `Qwen/Qwen2.5-7B-Instruct`, `bert-base-nli-mean-tokens`,
`k=10`, and hybrid LinUCB with `alpha=0.25` and `lambda=0.10`.
The default run also compares `alpha=0.10`.

```bash
cd spice
python wiki10_pipeline.py generate-keywords --output llm_hint/llm_keywords.jsonl
python wiki10_pipeline.py build-hints --keywords llm_hint/llm_keywords.jsonl --output llm_hint/hint_distributions.npz --quality-output llm_hint/hint_quality.csv
python run.py --dataset-path ../data/mydataset.50.pickle.gz --hint-distribution llm_hint/hint_distributions.npz --output-dir results --seed 1 --drop-label-names wikipedia,wiki,reference,article,encyclopedia,definition --drop-empty-filtered-labels
```
