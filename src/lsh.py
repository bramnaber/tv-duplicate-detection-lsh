from itertools import combinations

import numpy as np

PRIME = 2_147_483_647


def build_vocab(token_sets):
    """Give every distinct token a number: {'46inch': 0, 'led': 1, ...}."""
    vocab = {}
    for s in token_sets:
        for token in sorted(s):
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def hash_functions(n, seed):
    """n random hash functions h(x) = (a * x + b) % PRIME, given by their a and b."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, PRIME, size=n)
    b = rng.integers(0, PRIME, size=n)
    return a, b


def minhash_signatures(token_sets, vocab, n, seed):
    """Return an array of shape (number of sets, n): one signature per row."""
    a, b = hash_functions(n, seed)

    signatures = np.empty((len(token_sets), n), dtype=np.int64)
    for row, s in enumerate(token_sets):
        x = np.array([vocab[token] for token in s])
        for i in range(n):
            hashes = (a[i] * x + b[i]) % PRIME
            signatures[row, i] = hashes.min()
    return signatures


def weighted_minhash_signatures(token_sets, vocab, weights, n, seed):
    """Like minhash_signatures, but tokens win with probability proportional to their weight.

    Each entry is the number of the winning token.
    """
    a, b = hash_functions(n, seed)

    signatures = np.empty((len(token_sets), n), dtype=np.int64)
    for row, s in enumerate(token_sets):
        x = np.array([vocab[token] for token in s])
        w = np.array([weights.get(token, 0) for token in s])
        for i in range(n):
            hashes = (a[i] * x + b[i]) % PRIME
            u = (hashes + 1) / (PRIME + 1)
            with np.errstate(divide="ignore"):
                scores = -np.log(u) / w
            winner = np.argmin(scores)
            signatures[row, i] = x[winner]
    return signatures


def lsh_candidates(signatures, idx, b, r):
    """Candidate pairs (i, j) with i < j: products in idx that share a bucket in at least one band."""
    candidates = set()
    for band in range(b):
        start = band * r
        end = start + r

        buckets = {}
        for product in idx:
            key = tuple(signatures[product, start:end])
            if key not in buckets:
                buckets[key] = []
            buckets[key].append(product)

        for products in buckets.values():
            if len(products) >= 2:
                candidates.update(combinations(sorted(products), 2))
    return candidates
