# AmazonCat-13K

## Download

- Hugging Face: https://huggingface.co/datasets/pietrolesci/amazoncat-13k
- Extreme Classification Repository: http://manikvarma.org/downloads/XC/XMLRepository.html

## Expected Local Files

```text
data/mydataset.0.pickle.gz
data/online_samples.jsonl
data/Yf.txt
data/trn.json.gz
```

## Preprocessing

Follow the data preparation procedure from
[Chen et al. (DMwithLLM)](https://github.com/dchen48/DMwithLLM):

1. Download and unzip the raw AmazonCat-13K files (`trn.json.gz` and `Yf.txt`).
2. Follow `make_data.py` in `DMwithLLM` to encode document contexts (concatenated
   title and content embeddings via Sentence Transformer, 1536-dim) and label
   names (768-dim Sentence Transformer embeddings) into `mydataset.0.pickle.gz`.
3. Export the aligned online sample stream to `online_samples.jsonl` and place
   the files under `data/`.
