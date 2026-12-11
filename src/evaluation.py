from itertools import combinations

import numpy as np


def bootstrap_split(n, seed):
    """Draw n products with replacement. Train = the unique drawn products, test = all other products."""
    rng = np.random.default_rng(seed)
    train = np.unique(rng.integers(0, n, size=n))
    test = np.setdiff1d(np.arange(n), train)
    return train, test


def true_pairs(df, idx):
    """All pairs (i, j) with i < j within idx that share the same model_id."""
    pairs = set()
    for _, group in df.loc[idx].groupby("model_id"):
        pairs.update(combinations(sorted(group.index), 2))
    return pairs


def divide(a, b):
    """a / b, or 0 when b is 0."""
    if b == 0:
        return 0
    return a / b


def lsh_metrics(candidates, dups, n_products):
    """Pair quality, pair completeness, F1* and fraction of comparisons."""
    total_pairs = n_products * (n_products - 1) // 2
    found = len(candidates & dups)

    pq = divide(found, len(candidates))
    pc = divide(found, len(dups))
    f1_star = divide(2 * pq * pc, pq + pc)
    fraction = divide(len(candidates), total_pairs)

    return {"PQ": pq, "PC": pc, "F1*": f1_star, "fraction": fraction}


def f1_score(predicted, dups):
    """F1 over all pairs: duplicates missed by LSH count as false negatives."""
    tp = len(predicted & dups)
    fp = len(predicted - dups)
    fn = len(dups - predicted)

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    return divide(2 * precision * recall, precision + recall)
