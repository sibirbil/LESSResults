"""A single depth-8 regression tree as LESS's global model, in place of the
package default (a 25-tree xgboost random forest). main.py --less-global tree8.
"""
from xgboost import XGBRegressor

from config import RANDOM_STATE


def tree8():
    # One boosting round at learning rate 1 is one plain tree. tree_method,
    # min_child_weight and reg_lambda are those of LESS's local 'tree'.
    # Single-threaded like the other cells.
    return XGBRegressor(n_estimators=1, learning_rate=1.0, max_depth=8,
                        tree_method="hist", min_child_weight=2.0, reg_lambda=0.0,
                        n_jobs=1, random_state=RANDOM_STATE, verbosity=0)
