import pandas as pd

from src.evaluation import true_pairs
from src.preprocessing import load_products

POINTS = [(48, 5), (60, 4), (80, 3), (120, 2), (240, 1)]
F1 = "F1 logistic"
TARGETS = [0.70, 0.75, 0.80]


def title(text):
    print("\n" + text)
    print("-" * len(text))


def mean_and_sd(rows, column):
    """Mean and standard deviation over the bootstraps, as text: '0.812 (0.024)'."""
    return f"{rows[column].mean():.3f} ({rows[column].std():.3f})"


def table_at_points(results):
    """One line per (b, r) in POINTS: percentage of comparisons and the mean (sd) of every measure."""
    lines = []
    for b, r in POINTS:
        rows = results[(results["b"] == b) & (results["r"] == r)]
        if len(rows) == 0:
            continue
        lines.append({
            "b": b, "r": r, "bootstraps": len(rows), "comparisons %": round(100 * rows["fraction"].mean(), 3),
            "PQ": mean_and_sd(rows, "PQ"), "PC": mean_and_sd(rows, "PC"), "F1*": mean_and_sd(rows, "F1*"),
            "F1": mean_and_sd(rows, F1),
        })
    return pd.DataFrame(lines).to_string(index=False)


def comparisons_needed(results, column, target, fraction="fraction"):
    """Smallest mean percentage of comparisons of a (b, r) setting whose mean of column reaches the target."""
    curve = results.groupby(["b", "r"])[[fraction, column]].mean()
    reached = curve[curve[column] >= target]
    if len(reached) == 0:
        return "not reached"
    return f"{100 * reached[fraction].min():.3f}%"


title("1. Data")
df = load_products()
dups = true_pairs(df, range(len(df)))
same_shop = 0
for i, j in dups:
    if df["shop"][i] == df["shop"][j]:
        same_shop += 1
print("products:", len(df))
print("products per shop:", df["shop"].value_counts().to_dict())
print("different model IDs:", df["model_id"].nunique())
print("duplicate pairs:", len(dups), "of which within one shop:", same_shop)
print("all pairs:", len(df) * (len(df) - 1) // 2)

results = pd.read_csv("results/test_results.csv")
main = results[results["rules"] == "shop + brand"]

title("2. Our method, test sets, rules shop + brand: mean (sd) over the bootstraps")
print(table_at_points(main))

title("3. Percentage of comparisons needed (smallest setting whose mean reaches the target)")
lines = []
for target in TARGETS:
    lines.append({"target": f"F1 >= {target}", "comparisons": comparisons_needed(main, F1, target)})
for target in [0.80, 0.90]:
    lines.append({"target": f"PC >= {target}", "comparisons": comparisons_needed(main, "PC", target)})
print(pd.DataFrame(lines).to_string(index=False))
print("highest mean F1:", round(main.groupby(["b", "r"])[F1].mean().max(), 3))

title("4. Effect of the rules")
for rule_name in ["no rules", "shop + brand"]:
    print(rule_name)
    print(table_at_points(results[results["rules"] == rule_name]))

title("5. Decision step at fixed candidates (rules shop + brand): mean F1")
names = {"F1 jaccard": "Jaccard + threshold", F1: "classifier + threshold",
         "F1 cluster logistic": "classifier + clustering"}
lines = []
for b, r in POINTS:
    rows = main[(main["b"] == b) & (main["r"] == r)]
    line = {"b": b, "r": r}
    for column, name in names.items():
        line[name] = round(rows[column].mean(), 3)
    lines.append(line)
print(pd.DataFrame(lines).to_string(index=False))

title("6. Remaining errors (error_analysis.py): mean per test set")
errors = pd.read_csv("results/errors.csv")
print(errors.drop(columns="seed").mean().round(1).to_string())

title("7. Baseline LSH input (title model words, plain MinHash), test sets, rules shop + brand")
lines = []
for b, r in POINTS:
    rows = main[(main["b"] == b) & (main["r"] == r)]
    lines.append({
        "b": b, "r": r, "comparisons %": round(100 * rows["baseline fraction"].mean(), 3),
        "PQ": mean_and_sd(rows, "baseline PQ"), "PC": mean_and_sd(rows, "baseline PC"),
        "F1*": mean_and_sd(rows, "baseline F1*"),
    })
print(pd.DataFrame(lines).to_string(index=False))

print("\npercentage of comparisons needed (smallest setting whose mean reaches the target):")
lines = []
for target in [0.80, 0.90]:
    lines.append({
        "target": f"PC >= {target}", "our method": comparisons_needed(main, "PC", target),
        "baseline": comparisons_needed(main, "baseline PC", target, "baseline fraction"),
    })
print(pd.DataFrame(lines).to_string(index=False))
