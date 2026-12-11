import pandas as pd

from src.evaluation import bootstrap_split, f1_score, lsh_metrics, true_pairs
from src.features import measure_tokens, product_info
from src.lsh import build_vocab, lsh_candidates, minhash_signatures, weighted_minhash_signatures
from src.matching import (apply_rules, candidate_similarities, classifier_scores, cluster_match, predict_scores,
                          threshold_match, tune_threshold)
from src.preprocessing import idf_weights, load_products, model_words, word_tokens
from src.settings import N, N_BOOTSTRAPS

BAND_ROWS = []
for b in range(1, N + 1):
    if N % b == 0:
        BAND_ROWS.append((b, N // b))
RULES = {
    "no rules": {"same_shop": False, "different_brand": False},
    "shop + brand": {"same_shop": True, "different_brand": True},
}

SETTINGS = []
for rule_name in RULES:
    for b, r in BAND_ROWS:
        SETTINGS.append((rule_name, b, r))

df = load_products()
titles = list(df["clean_title"])
info = product_info(titles, df["features"])
sets = [word_tokens(t) for t in titles]
lsh_sets = []
for s, values in zip(sets, info["measurements"]):
    lsh_sets.append(s | measure_tokens(values))
vocab = build_vocab(lsh_sets)
baseline_sets = [model_words(s) for s in sets]
baseline_vocab = build_vocab(baseline_sets)


def candidates_for(signatures, idx, b, r, rules):
    """LSH candidate pairs within idx (b bands of r rows of the signatures), after the chosen rules."""
    candidates = lsh_candidates(signatures, idx, b, r)
    return apply_rules(candidates, df["shop"], info["brand"], rules["same_shop"], rules["different_brand"])


def test_f1(train_scores, test_scores, train_dups, test_dups, match):
    """Choose the threshold on train, then compute F1 on test with that threshold."""
    t, _ = tune_threshold(train_scores, train_dups, match)
    return f1_score(match(test_scores, t), test_dups)


results = []
for seed in range(N_BOOTSTRAPS):
    train, test = bootstrap_split(len(df), seed)
    train_dups = true_pairs(df, train)
    test_dups = true_pairs(df, test)

    print(f"seed {seed}: test size {len(test)}, duplicate pairs in test {len(test_dups)}")
    train_weights = idf_weights([lsh_sets[i] for i in train])
    test_weights = idf_weights([lsh_sets[i] for i in test])
    train_number_weights = idf_weights([info["numbers"][i] for i in train])
    test_number_weights = idf_weights([info["numbers"][i] for i in test])
    train_signatures = weighted_minhash_signatures(lsh_sets, vocab, train_weights, N, seed)
    test_signatures = weighted_minhash_signatures(lsh_sets, vocab, test_weights, N, seed)
    baseline_signatures = minhash_signatures(baseline_sets, baseline_vocab, N, seed)

    for rule_name, b, r in SETTINGS:
        rules = RULES[rule_name]
        train_candidates = candidates_for(train_signatures, train, b, r, rules)
        test_candidates = candidates_for(test_signatures, test, b, r, rules)

        train_sims = candidate_similarities(train_candidates, sets, train_weights)
        train_probs, model = classifier_scores(train_candidates, train_dups, sets, train_weights,
                                               train_number_weights, info)

        test_sims = candidate_similarities(test_candidates, sets, test_weights)
        test_probs = predict_scores(model, test_candidates, sets, test_weights, test_number_weights, info)

        row = {"seed": seed, "rules": rule_name, "b": b, "r": r}
        row.update(lsh_metrics(test_candidates, test_dups, len(test)))
        row["F1 jaccard"] = test_f1(train_sims, test_sims, train_dups, test_dups, threshold_match)
        row["F1 logistic"] = test_f1(train_probs, test_probs, train_dups, test_dups, threshold_match)
        row["F1 cluster logistic"] = test_f1(train_probs, test_probs, train_dups, test_dups, cluster_match)

        baseline_candidates = candidates_for(baseline_signatures, test, b, r, rules)
        baseline_metrics = lsh_metrics(baseline_candidates, test_dups, len(test))
        for name, value in baseline_metrics.items():
            row[f"baseline {name}"] = value
        results.append(row)

results = pd.DataFrame(results)
results.to_csv("results/test_results.csv", index=False)
summary = results.groupby(["rules", "b", "r"]).mean(numeric_only=True).drop(columns=["seed"])
print(summary.round(4).to_string())
