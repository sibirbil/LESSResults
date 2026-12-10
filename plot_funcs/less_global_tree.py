"""Plots LESS-B with its default global learner (an XGBoost forest of 25 trees
per iteration) against LESS-B with a single depth-8 tree per iteration
(logs/results_less_tree8_n100_200) to plots/less_global/less_single_vs_rf.png.

Each line is the mean test MSE over the 4 outer folds, scaled by the mean MSE
of all methods of the main table on that problem (the scaling of Table D.5).

    PYTHONPATH=. python plot_funcs/less_global_tree.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

from script_funcs.anova_many_to_one import load_observations
from src.names import display_name

TREE8 = os.environ.get("LESS_TREE8", "logs/results_less_tree8_n100_200")
OUT = "plots/less_global/less_single_vs_rf.png"

plt.rcParams.update(
    {
        "font.size": 18,
        "axes.titlesize": 20,
        "axes.labelsize": 18,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
    }
)

if __name__ == "__main__":
    df = load_observations("all")
    scale = df.groupby("problem")["mse"].mean()
    default = df[df["model"] == "LESS-B"].groupby("problem")["mse"].mean() / scale
    single = {}
    for problem in scale.index:
        folds = json.load(open(os.path.join(TREE8, f"{problem}.json")))["LESS-B"]
        assert len(folds) == 4, problem
        single[problem] = np.mean(list(folds.values())) / scale[problem]
    problems = sorted(scale.index, key=display_name)
    x = np.arange(len(problems))

    fig, ax = plt.subplots(figsize=(16, 6.5))
    ax.plot(x, [default[p] for p in problems], marker="o", ms=8, lw=2.5, color="#1f77b4",
            label="LESS-B, global forest of 25 trees (default)")
    ax.plot(x, [single[p] for p in problems], marker="s", ms=8, lw=2.5, color="#d62728",
            label="LESS-B, global single tree of depth 8")
    ax.set_xticks(x)
    ax.set_xticklabels([display_name(p) for p in problems], rotation=45, ha="right")
    ax.set_ylabel("Scaled MSE")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False)
    ax.grid(True, ls="--", lw=0.5, c="k", alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"{len(problems)} problems -> {OUT}")
