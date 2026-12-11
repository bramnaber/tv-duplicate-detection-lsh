# Scalable product duplicate detection with LSH

Assignment for Text Mining and Recommender Systems. Finds duplicate TVs among 1,624 products from four web shops, using weighted MinHash and LSH (implemented from scratch in `src/lsh.py`) to select candidate pairs and a logistic regression to decide which are duplicates. Evaluated with 50 bootstraps.

## Code structure

| File | Purpose |
|---|---|
| `src/settings.py` | Number of hashes (240) and bootstraps (50) |
| `src/preprocessing.py` | Load data, clean titles, IDF weights, weighted Jaccard |
| `src/features.py` | Brand, model codes, spec numbers, measure tokens, pair features |
| `src/lsh.py` | (Weighted) MinHash signatures and LSH banding |
| `src/matching.py` | Rules, classifier, threshold, clustering |
| `src/evaluation.py` | Bootstrap split and PQ, PC, F1*, F1 |
| `main.py` | Runs everything for every bootstrap and (b, r) → `results/test_results.csv` |
| `error_analysis.py` | Error counts at b = 120, r = 2 → `results/errors.csv` |
| `paper_numbers.py`, `plots.py` | Tables and figure for the paper |

## How to run

```
pip install -r requirements.txt
python main.py            # ~15 min
python error_analysis.py
python paper_numbers.py
python plots.py
```

Run from the repository root; the data is in `data/TVs-all-merged.json`.
