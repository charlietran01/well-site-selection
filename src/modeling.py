"""Productivity models compared under random and spatial cross-validation.

Target: log of first-12-month BOE. Features: only what is known before drilling (location, play,
target formation, completed-interval length, depth, completion year). Initial-potential tests and
early production are deliberately excluded because they are measured after the well is drilled.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .data import CATEGORICAL, NUMERIC


def _prep(scale=True):
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


class PlayMedian:
    """Baseline: predict the median log-BOE of the well's play (what a type curve would give)."""

    def fit(self, X, y):
        self.m = pd.Series(y, index=X.index).groupby(X["play"]).median()
        self.g = float(np.median(y))
        return self

    def predict(self, X):
        return X["play"].map(self.m).fillna(self.g).to_numpy()


def make_models():
    return {
        "Play median (baseline)": PlayMedian(),
        "Ridge regression": make_pipeline(_prep(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "k-nearest neighbours (location only)": make_pipeline(
            ColumnTransformer([("xy", StandardScaler(), ["lat", "lon"])]),
            KNeighborsRegressor(n_neighbors=15, weights="distance")),
        "Random forest": make_pipeline(_prep(scale=False), RandomForestRegressor(
            n_estimators=400, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=C.SEED)),
        "Gradient boosting (LightGBM)": make_pipeline(_prep(scale=False), LGBMRegressor(
            n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=C.SEED, verbose=-1)),
        "Neural network (MLP)": make_pipeline(_prep(), MLPRegressor(
            hidden_layer_sizes=(128, 64, 32), alpha=1e-3, learning_rate_init=1e-3,
            early_stopping=True, validation_fraction=0.15, max_iter=500, random_state=C.SEED)),
    }


def _scores(y, p):
    resid = y - p
    return {
        "r2_log": 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        "rmse_log": float(np.sqrt((resid ** 2).mean())),
        # median absolute percentage error on the BOE scale
        "median_ape_pct": float(np.median(np.abs(np.expm1(-resid))) * 100),
        "spearman": float(spearmanr(y, p).statistic),
    }


def cross_validate(d: pd.DataFrame, blocks):
    X = d[NUMERIC + CATEGORICAL]
    y = np.log(d["boe_12m"].to_numpy())
    splitters = {
        "random": KFold(C.N_FOLDS, shuffle=True, random_state=C.SEED).split(X),
        "spatial": GroupKFold(C.N_FOLDS).split(X, groups=blocks),
    }
    rows, oof = [], {}
    for scheme, splits in splitters.items():
        splits = list(splits)
        for name, model in make_models().items():
            pred = np.zeros(len(y))
            for tr, te in splits:
                model.fit(X.iloc[tr], y[tr])
                pred[te] = model.predict(X.iloc[te])
            rows.append({"cv": scheme, "model": name, **_scores(y, pred)})
            oof[(scheme, name)] = pred
            print(f"  {scheme:7s} {name:38s} R2(log)={rows[-1]['r2_log']:.3f}")
    return pd.DataFrame(rows), oof


def permutation_importance_grouped(model, d, n_repeats=5, seed=C.SEED):
    """Drop in R^2 (log scale) when one input group is shuffled. Pass held-out wells as `d`."""
    rng = np.random.default_rng(seed)
    X = d[NUMERIC + CATEGORICAL].copy()
    y = np.log(d["boe_12m"].to_numpy())
    base = _scores(y, model.predict(X))["r2_log"]
    groups = {"location (lat/lon)": ["lat", "lon"], "completed interval length": ["lateral_ft"],
              "depth": ["depth_top_ft"], "play": ["play"], "target formation": ["formation"],
              "completion year": ["completion_year"]}
    out = []
    for g, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            for c in cols:
                Xp[c] = X[c].to_numpy()[perm]
            drops.append(base - _scores(y, model.predict(Xp))["r2_log"])
        out.append({"feature": g, "r2_drop": float(np.mean(drops)), "sd": float(np.std(drops))})
    return pd.DataFrame(out).sort_values("r2_drop", ascending=False)
