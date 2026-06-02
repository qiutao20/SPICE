# OneShotWikiLinks

## Download

- Original WikiLinks page: https://www.iesl.cs.umass.edu/data/data-wiki-links
- Kaggle mirror: https://www.kaggle.com/generall/oneshotwikilinks

## Expected Local File

```text
data/mydataset.5000.pickle.gz
```

## Preprocessing

Follow the data preparation procedure from
[Chen et al. (DMwithLLM)](https://github.com/dchen48/DMwithLLM):

1. Download and unzip the archive to obtain `shuffled_dedup_entities.tsv`.
2. Compute entity frequencies:
   ```bash
   cut -f1 shuffled_dedup_entities.tsv | sort -S50% | uniq -c | sort -S10% -k1rn > entityfreq.gz
   ```
3. Follow `make_data.py` in `DMwithLLM` to retain entities with at least 5,000
   occurrences and encode contexts (concatenated preceding and following text
   phrases via Sentence Transformer, 1536-dim) and entity labels (768-dim) into
   `mydataset.5000.pickle.gz`.
4. Place `mydataset.5000.pickle.gz` under `data/`.
