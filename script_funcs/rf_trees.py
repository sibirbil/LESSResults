"""How RF's test MSE changes with its number of trees, at depth 8.

One 2500-tree forest (sklearn defaults, max_depth=8) is fitted on each of the
4 outer folds of the main comparison, inside the same pipeline as main.py
(features and target standardised on the training part), with no inner CV. Its
first k trees are scored on the fold's test part for every k in TREES, and the
MSE is averaged over the folds. A forest's trees are independent draws, and
sklearn seeds them in order from random_state, so the first k trees are exactly
the forest a separate n_estimators=k fit would give: one fit covers every k,
and k = 100 and 200 give the RF scores of the main comparison on the folds
where it selected depth 8. Results go to logs/rf_trees/, one file per problem,
resumed by fold.

    PYTHONPATH=. python script_funcs/rf_trees.py [--problems CASP ENERGY]
    PYTHONPATH=. python script_funcs/rf_trees.py --summary
"""

import argparse
import json
import os
import time

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA_PATH, N_OUT_CV, RANDOM_STATE
from src.problems import ALL_PROBLEMS, ROW_IDENTITY, row_identity_groups
from src.resultdirs import RF_TREES

# 100, 200, ..., 2500 trees, plus 50 and 250.
TREES = sorted([50, 250] + list(range(100, 2501, 100)))
MAX_DEPTH = 8
OUT_DIR = RF_TREES


def prefix_mse(model, X_test, y_test):
    """Test MSE of the forest's first k trees, for every k in TREES."""
    scaler, forest = model.regressor_
    X_test = scaler.transform(X_test)
    total, out = np.zeros(len(X_test)), {}
    for i, tree in enumerate(forest.estimators_, start=1):
        total += tree.predict(X_test)
        if i in TREES:
            # The trees predict the standardised target.
            pred = model.transformer_.inverse_transform((total / i).reshape(-1, 1))
            out[str(i)] = float(np.mean((pred.ravel() - y_test) ** 2))
    return out


def run(problem_name):
    path = os.path.join(OUT_DIR, f"{problem_name}.json")
    res = json.load(open(path)) if os.path.exists(path) else {
        "protocol": {"max_depth": MAX_DEPTH, "trees": TREES,
                     "random_state": RANDOM_STATE, "n_out_cv": N_OUT_CV,
                     "pipeline": "as main.py: StandardScaler on the features "
                                 "and on the target"},
        "mse": {}, "fit_seconds": {}}
    problem, group_spec = ALL_PROBLEMS[problem_name]
    X, y = problem(DATA_PATH)
    groups = (None if group_spec is None else row_identity_groups(X)
              if group_spec is ROW_IDENTITY else group_spec(DATA_PATH))
    # Same outer split as main.py.
    outer = (GroupKFold(n_splits=N_OUT_CV) if groups is not None
             else KFold(n_splits=N_OUT_CV, shuffle=True, random_state=RANDOM_STATE))
    for fold, (tr, te) in enumerate(outer.split(X, y, groups=groups), start=1):
        if str(fold) in res["mse"]:
            continue
        forest = RandomForestRegressor(n_estimators=max(TREES), max_depth=MAX_DEPTH,
                                       n_jobs=-1, random_state=RANDOM_STATE)
        # Same pipeline as main.py.
        model = TransformedTargetRegressor(
            regressor=Pipeline([("scaler", StandardScaler()), ("regressor", forest)]),
            transformer=StandardScaler())
        start = time.perf_counter()
        model.fit(X[tr], y[tr])
        res["fit_seconds"][str(fold)] = time.perf_counter() - start
        res["mse"][str(fold)] = prefix_mse(model, X[te], y[te])
        # All the trees together must give the fitted model's own score.
        assert np.isclose(res["mse"][str(fold)][str(max(TREES))],
                          np.mean((model.predict(X[te]) - y[te]) ** 2))
        print(problem_name, fold, res["mse"][str(fold)], flush=True)
        tmp = f"{path}.tmp"
        json.dump(res, open(tmp, "w"), indent=2)
        os.replace(tmp, path)


def summary():
    """Mean test MSE over the folds at each k, as % change from 2500 trees.
    One row per k, one column per problem (folds done in the header)."""
    names = sorted(f[:-5] for f in os.listdir(OUT_DIR) if f.endswith(".json"))
    pct = {}
    for name in names:
        folds = json.load(open(os.path.join(OUT_DIR, f"{name}.json")))["mse"].values()
        mean = {k: np.mean([f[str(k)] for f in folds]) for k in TREES}
        pct[name] = {k: 100 * (mean[k] / mean[max(TREES)] - 1) for k in TREES}
        pct[name]["n"] = len(folds)
    print(f"{'trees':>6}" + "".join(f"{n[:7]:>9}" for n in names))
    print(f"{'folds':>6}" + "".join(f"{pct[n]['n']:>9}" for n in names))
    for k in TREES:
        print(f"{k:>6}" + "".join(f"{pct[n][k]:>+8.2f}%" for n in names))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", nargs="+", default=list(ALL_PROBLEMS))
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if not args.summary:
        for p in args.problems:
            run(p)
    summary()
