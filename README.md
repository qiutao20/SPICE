# SPICE: Enhancing Contextual Bandits with Semantic Priors from Large Language Models

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#running)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-ee4c2c.svg)](#running)
[![Bandit](https://img.shields.io/badge/Task-Contextual%20Bandits-6f42c1.svg)](#datasets)
[![LLM](https://img.shields.io/badge/LLM-Qwen-green.svg)](#running)

This repository contains the source code for **SPICE**,
**S**emantic **P**rior **I**njection for **C**ontextual Bandit
**E**nhancement.

SPICE integrates semantic priors from large language models into contextual
bandit learners while preserving their original online update rules. The paper
evaluates SPICE on three real-world benchmarks and two synthetic environments,
covering bandit-only, LLM-only, and LLM-integrated baselines.

## Structure

Each dataset has one folder. Each algorithm has its own subfolder and can be
run from that subfolder.

```text
amazoncat13k/
oneshotwikilinks/
wiki10_642/
synthetic_base/
synthetic_complex/
```

Algorithm folders:

```text
linucb/
spanner_greedy/
squarecb/
neural_ts/
llm_as_policy/
corral_llm/
llm_explore/
cbli/
spice/
```

* ## Datasets

  - AmazonCat-13K : https://huggingface.co/datasets/pietrolesci/amazoncat-13k
  - Wiki10-31K  : https://cometa.ujaen.es/datasets/Wiki10-31K
  - Oneshotwikilinks: https://www.iesl.cs.umass.edu/data/data-wiki-links

  Due to the large file size, the datasets are not included in this repository. Please download them from the original dataset links provided above. For data preprocessing, please follow the procedure in [Chen et al.](https://github.com/dchen48/DMwithLLM).

## Running

See each dataset README for expected data filenames and commands. Typical
dependencies are listed in `requirements.txt`. LLM-based methods also require
local or API access to the configured Qwen/LLM model.

For quick smoke checks, add small limits such as `--max-rounds 128`,
`ROUNDS=128`, or `--seeds 1`. Full table reproduction uses five seeds and the
full dataset streams.
