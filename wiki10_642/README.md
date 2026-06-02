# Wiki10-642

## Download

- Wiki10-31K: https://cometa.ujaen.es/datasets/Wiki10-31K
- Extreme Classification Repository: http://manikvarma.org/downloads/XC/XMLRepository.html

## Expected Local File

```text
data/mydataset.50.pickle.gz
```

## Preprocessing

Follow the same Sentence Transformer feature extraction format as
[Chen et al. (DMwithLLM)](https://github.com/dchen48/DMwithLLM):

1. Download and extract the raw Wiki10-31K dataset.
2. Retain labels with at least 50 occurrences and encode document contexts and
   label names with the Sentence Transformer to build `mydataset.50.pickle.gz`.
3. Remove samples whose remaining label set is empty, producing the Wiki10-642 benchmark.
4. Place `mydataset.50.pickle.gz` under `data/`.
