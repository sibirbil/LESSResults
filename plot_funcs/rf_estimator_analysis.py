"""Plots RF's test MSE against its number of trees (logs/rf_trees, written by
script_funcs/rf_trees.py) to plots/rf_trees/<PROBLEM>_rf_trees.png, one figure
per problem at 100, 200, ..., 2500 trees. Each shows the mean test MSE over the
4 outer folds (line) and its standard deviation over the folds (band), at depth
8. Problems with folds still missing are left out.

    PYTHONPATH=. python plot_funcs/rf_estimator_analysis.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from config import N_OUT_CV
from src.names import display_name
from src.resultdirs import RF_TREES

sns.set_theme(style="whitegrid", color_codes=True)
sns.set_style("ticks")

SMALL_SIZE = 18
MEDIUM_SIZE = 20
BIGGER_SIZE = 24
plt.rc("font", size=SMALL_SIZE)
plt.rc("axes", titlesize=MEDIUM_SIZE)
plt.rc("axes", labelsize=MEDIUM_SIZE)
plt.rc("xtick", labelsize=SMALL_SIZE)
plt.rc("ytick", labelsize=SMALL_SIZE)
plt.rc("legend", fontsize=SMALL_SIZE)
plt.rc("figure", titlesize=BIGGER_SIZE)

SAVE_DIR = "plots/rf_trees"
COLOUR = "#1f77b4"
STEPS = list(range(100, 2501, 100))


def load():
    """{problem: (trees, mean MSE, std MSE)} for the problems with every fold."""
    out = {}
    for f in os.listdir(RF_TREES):
        if not f.endswith(".json"):
            continue
        folds = list(json.load(open(os.path.join(RF_TREES, f)))["mse"].values())
        if len(folds) < N_OUT_CV:
            continue
        trees = sorted(int(k) for k in folds[0])
        mse = np.array([[fold[str(k)] for k in trees] for fold in folds])
        out[f[:-5]] = (trees, mse.mean(axis=0), mse.std(axis=0, ddof=1))
    return dict(sorted(out.items(), key=lambda kv: display_name(kv[0])))


def plot(problem, trees, mean, std):
    idx = np.isin(trees, STEPS)
    trees, mean, std = np.asarray(trees)[idx], mean[idx], std[idx]
    fig, ax = plt.subplots(figsize=(18.0, 5.5))
    ax.plot(trees, mean, color=COLOUR, lw=2.5, marker="o", ms=7)
    ax.fill_between(trees, mean - std, mean + std, color=COLOUR, alpha=0.2, lw=0)
    ax.set_xticks(STEPS)
    ax.set_xlim(50, 2550)
    ax.set_title(f"{display_name(problem)}: RF, depth 8, mean $\\pm$ std over {N_OUT_CV} folds", fontsize=16)
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("Test MSE")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
    ax.grid(True, "major", ls="--", lw=0.5, c="k", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(SAVE_DIR, f"{problem}_rf_trees.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    results = load()
    print(f"{len(results)} problems:", ", ".join(display_name(p) for p in results))
    os.makedirs(SAVE_DIR, exist_ok=True)
    for problem, (trees, mean, std) in results.items():
        plot(problem, trees, mean, std)
    print(f"{len(results)} figures in {SAVE_DIR}")
