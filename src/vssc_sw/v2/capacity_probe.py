"""Capacity-probe model factory (stage 50, DEC-080).

The boosted arm is the frozen ``make_model`` boosting form with exactly one
change: ``n_estimators`` multiplied by ``BOOST_FACTOR``. Learning rate, depth,
leaf count and subsampling are copied from ``make_model`` so the probe isolates
the round count the user asked to raise - anything else changing together
would make the comparison uninterpretable. Random Forest is deliberately not
offered here: DEC-080 records why (stage 33's capacity reference already
covers tree capacity, and a tripled RF arm triples the slowest block).
"""
from __future__ import annotations

from ..config import tree_device
from .models import SEED

BOOST_FACTOR = 3
#: frozen round counts in ``make_model`` (models.py), restated for the contract tests
FROZEN_ROUNDS = {"lightgbm": 600, "xgboost": 500}


def make_capacity_model(name: str, seed: int = SEED):
    """Frozen boosting hyperparameters with the round count multiplied by three."""
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=FROZEN_ROUNDS[name] * BOOST_FACTOR,
                             learning_rate=0.05, num_leaves=31,
                             subsample=0.8, colsample_bytree=0.8, random_state=seed,
                             n_jobs=-1, verbosity=-1)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=FROZEN_ROUNDS[name] * BOOST_FACTOR,
                            learning_rate=0.05, max_depth=6,
                            subsample=0.8, colsample_bytree=0.8, random_state=seed,
                            n_jobs=-1, tree_method="hist", device=tree_device())
    raise ValueError(f"capacity probe covers boosting forms only, got {name!r}")
