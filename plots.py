import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#00a888"


def lsh_lines(measure):
    """The two lines of an LSH panel, each as (y column, x column, label, color, marker)."""
    return [(measure, "fraction", "our method", BLUE, "o"),
            (f"baseline {measure}", "baseline fraction", "baseline: model words, plain MinHash", GREEN, "^")]


PANELS = [
    ("Pair quality", lsh_lines("PQ")),
    ("Pair completeness", lsh_lines("PC")),
    ("F1*", lsh_lines("F1*")),
    ("F1 (after matching)", [("F1 logistic", "fraction", "our method", BLUE, "o"),
                             ("F1 jaccard", "fraction", "baseline: Jaccard + threshold", ORANGE, "s")]),
]


def plain_number(x, position):
    """Axis label like 0.001 instead of 10^-3."""
    return f"{x:g}"


results = pd.read_csv("results/test_results.csv")
results = results[results["rules"] == "shop + brand"]
curve = results.groupby(["b", "r"]).mean(numeric_only=True)

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e"})
fig, axes = plt.subplots(2, 2, figsize=(4.8, 3.6), sharex=True)

for ax, (title, lines) in zip(axes.flat, PANELS):
    for y, x, label, color, marker in lines:
        points = curve[curve[x] > 0].sort_values(x)
        ax.plot(points[x], points[y], color=color, marker=marker, markersize=3, linewidth=1.5, label=label)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_ylim(0, 1)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(plain_number))
    ax.grid(color="#e5e4df", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)

handles = {}
for ax in axes.flat:
    for handle, label in zip(*ax.get_legend_handles_labels()):
        handles[label] = handle
for ax in axes[1]:
    ax.set_xlabel("Fraction of comparisons")
fig.legend(handles.values(), handles.keys(), frameon=False, fontsize=8, loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig("results/curves.png", dpi=200)
fig.savefig("results/curves.pdf")
