from itertools import combinations

from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.linear_model import LogisticRegression

from .evaluation import f1_score
from .features import pair_features
from .preprocessing import weighted_jaccard

THRESHOLDS = [t / 100 for t in range(1, 100)]
FAR = 2


def apply_rules(candidates, shops, brands, same_shop=True, different_brand=True):
    """Drop candidate pairs that can never be duplicates: same shop, or a different known brand."""
    kept = set()
    for i, j in candidates:
        if same_shop and shops[i] == shops[j]:
            continue
        if different_brand and brands[i] is not None and brands[j] is not None and brands[i] != brands[j]:
            continue
        kept.add((i, j))
    return kept


def candidate_similarities(candidates, sets, weights):
    """Exact weighted Jaccard for every candidate pair: {(i, j): similarity}."""
    return {(i, j): weighted_jaccard(sets[i], sets[j], weights) for i, j in candidates}


def threshold_match(similarities, t):
    """Predict as duplicate every pair with similarity >= t."""
    return {pair for pair, s in similarities.items() if s >= t}


def connected_groups(pairs):
    """Split the products into groups that are linked to each other by the given pairs."""
    neighbours = {}
    for i, j in pairs:
        neighbours.setdefault(i, []).append(j)
        neighbours.setdefault(j, []).append(i)

    groups = []
    seen = set()
    for start in neighbours:
        if start in seen:
            continue
        group = [start]
        seen.add(start)
        for product in group:
            for other in neighbours[product]:
                if other not in seen:
                    seen.add(other)
                    group.append(other)
        groups.append(sorted(group))
    return groups


def cluster_match(scores, t):
    """Complete-linkage clustering with distance 1 - score; predict every pair inside a cluster.
    Pairs with a score below t, and pairs without a score because LSH did not offer them, get distance FAR,
    so they never end up in one cluster."""
    close = {}
    for pair, s in scores.items():
        if s >= t:
            close[pair] = s

    predicted = set()
    for group in connected_groups(list(close)):
        pairs = list(combinations(group, 2))
        distances = []
        for pair in pairs:
            if pair in close:
                distances.append(1 - close[pair])
            else:
                distances.append(FAR)

        tree = linkage(distances, method="complete")
        labels = fcluster(tree, 1 - t, criterion="distance")
        cluster_of = dict(zip(group, labels))
        for i, j in pairs:
            if cluster_of[i] == cluster_of[j]:
                predicted.add((i, j))
    return predicted


def tune_threshold(scores, dups, match=threshold_match):
    """Try every threshold and return the one with the highest F1."""
    best_t, best_f1 = None, -1
    for t in THRESHOLDS:
        predicted = match(scores, t)
        f1 = f1_score(predicted, dups)
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return best_t, best_f1


def feature_table(candidates, sets, weights, number_weights, info):
    """The sorted candidate pairs and one row of pair features per pair."""
    pairs = sorted(candidates)
    X = []
    for i, j in pairs:
        X.append(pair_features(i, j, sets, weights, number_weights, info))
    return pairs, X


def classifier_scores(candidates, dups, sets, weights, number_weights, info):
    """Fit a logistic regression on the candidate pairs (label: duplicate or not).
    Returns the probability of duplicate for every candidate pair, and the fitted model."""
    pairs, X = feature_table(candidates, sets, weights, number_weights, info)
    y = [pair in dups for pair in pairs]
    n_dups = sum(y)
    if n_dups == 0 or n_dups == len(y):
        return {}, None

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    probabilities = model.predict_proba(X)
    duplicate_probability = probabilities[:, 1]
    return dict(zip(pairs, duplicate_probability)), model


def predict_scores(model, candidates, sets, weights, number_weights, info):
    """Probability of duplicate for every candidate pair, from a model fitted earlier (on train)."""
    if model is None or not candidates:
        return {}
    pairs, X = feature_table(candidates, sets, weights, number_weights, info)
    probabilities = model.predict_proba(X)
    duplicate_probability = probabilities[:, 1]
    return dict(zip(pairs, duplicate_probability))
