# Synthetic-Base

Expected local data file:

```text
data/mydataset.0.pickle.gz
```

Each algorithm folder contains a standalone `run.py`.

SPICE defaults to `Qwen/Qwen2.5-7B-Instruct`,
`bert-base-nli-mean-tokens`, `k=4`, LinUCB `alpha=0.25`, and `lambda=0.10`.
The four-action benchmark caps retrieval at four candidates.

Run the SPICE commands from `spice/`.

```bash
python run.py build-hints --output-dir results
python run.py run --output-dir results --hints results/hints/hint_distributions.npz --methods spice --seeds 1 2 3 4 5
```

Replace `spice` with:

```text
linucb_base spanner_greedy squarecb_base neural_ts_base llm_argmax chen llm_explore cbli
```

Use `--backend heuristic` for a smoke check or
`--backend api --api-sites api_sites.example.yaml` for an API-backed run.
