import re

import pandas as pd

from src.evaluation import bootstrap_split, true_pairs
from src.features import measure_tokens, product_info
from src.lsh import build_vocab, lsh_candidates, weighted_minhash_signatures
from src.matching import apply_rules, classifier_scores, predict_scores, threshold_match, tune_threshold
from src.preprocessing import idf_weights, load_products, word_tokens
from src.settings import N, N_BOOTSTRAPS

B, R = 120, 2

df = load_products()
titles = list(df["clean_title"])
info = product_info(titles, df["features"])
sets = [word_tokens(t) for t in titles]
lsh_sets = []
for s, values in zip(sets, info["measurements"]):
    lsh_sets.append(s | measure_tokens(values))
vocab = build_vocab(lsh_sets)
shops = list(df["shop"])
model_ids = list(df["model_id"])


def same_id_written_differently(i, j):
    """True if the two model IDs are equal after removing punctuation, or one is the start of the other.
    Only used to describe the errors; the F1 is always computed with the model IDs as given."""
    a = re.sub(r'[^a-z0-9]', '', model_ids[i].lower())
    b = re.sub(r'[^a-z0-9]', '', model_ids[j].lower())
    return a.startswith(b) or b.startswith(a)


rows = []
for seed in range(N_BOOTSTRAPS):
    train, test = bootstrap_split(len(df), seed)
    train_dups = true_pairs(df, train)
    test_dups = true_pairs(df, test)

    train_weights = idf_weights([lsh_sets[i] for i in train])
    test_weights = idf_weights([lsh_sets[i] for i in test])
    train_number_weights = idf_weights([info["numbers"][i] for i in train])
    test_number_weights = idf_weights([info["numbers"][i] for i in test])
    train_signatures = weighted_minhash_signatures(lsh_sets, vocab, train_weights, N, seed)
    test_signatures = weighted_minhash_signatures(lsh_sets, vocab, test_weights, N, seed)

    train_offered = lsh_candidates(train_signatures, train, B, R)
    train_candidates = apply_rules(train_offered, df["shop"], info["brand"])
    test_offered = lsh_candidates(test_signatures, test, B, R)
    test_candidates = apply_rules(test_offered, df["shop"], info["brand"])

    train_probs, model = classifier_scores(train_candidates, train_dups, sets, train_weights,
                                           train_number_weights, info)
    test_probs = predict_scores(model, test_candidates, sets, test_weights, test_number_weights, info)
    t, _ = tune_threshold(train_probs, train_dups, threshold_match)
    predicted = threshold_match(test_probs, t)

    row = {"seed": seed, "duplicates": len(test_dups), "predicted": len(predicted),
           "correct": len(predicted & test_dups),
           "wrong: same product, model ID written differently": 0, "wrong: other": 0,
           "missed: same shop": 0, "missed: not offered by LSH": 0,
           "missed: no model code in one title": 0, "missed: other": 0}
    for i, j in predicted - test_dups:
        if same_id_written_differently(i, j):
            row["wrong: same product, model ID written differently"] += 1
        else:
            row["wrong: other"] += 1
    for i, j in test_dups - predicted:
        if shops[i] == shops[j]:
            row["missed: same shop"] += 1
        elif (i, j) not in test_offered:
            row["missed: not offered by LSH"] += 1
        elif not info["codes"][i] or not info["codes"][j]:
            row["missed: no model code in one title"] += 1
        else:
            row["missed: other"] += 1
    rows.append(row)

errors = pd.DataFrame(rows)
errors.to_csv("results/errors.csv", index=False)
print(f"mean per bootstrap test set (b = {B}, r = {R}):")
print(errors.drop(columns="seed").mean().round(1).to_string())
