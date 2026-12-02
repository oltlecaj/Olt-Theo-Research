"""
models.py — model factories reading E0's frozen hyperparameters.

Every experiment from E1 onward builds models through here so nothing re-tunes
per config (Stage 4 decision: tune once on the designated config, freeze).
Parameters are indexed by (feature_set, task, model).
"""
from __future__ import annotations

import json
from pathlib import Path

from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingRegressor)
from sklearn.svm import SVC, SVR
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

SEED = 42
_PATH = Path(__file__).parent / "frozen_params.json"

if not _PATH.exists():
    raise RuntimeError("frozen_params.json missing — run e0_tuning.py first.")
FROZEN = json.loads(_PATH.read_text())


def params(feature_set: str, task: str, model: str) -> dict:
    p = FROZEN["results"][feature_set][task][model]["params"]
    return {k.split("__")[-1]: v for k, v in p.items()}


def rf_clf(fs, task):
    return RandomForestClassifier(class_weight="balanced", random_state=SEED,
                                  n_jobs=-1, **params(fs, task, "RF"))


def svm_clf(fs, task, probability=True):
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", SVC(kernel="rbf", class_weight="balanced",
                                 probability=probability, random_state=SEED,
                                 **params(fs, task, "SVM")))])


def rf_reg(fs):
    return RandomForestRegressor(random_state=SEED, n_jobs=-1,
                                 **params(fs, "distance", "RF"))


def hgb_reg(fs):
    return HistGradientBoostingRegressor(l2_regularization=1.0, random_state=SEED,
                                         **params(fs, "distance", "HGB"))


def svr_reg(fs):
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("reg", SVR(kernel="rbf", epsilon=0.02,
                                 **params(fs, "distance", "SVR")))])
