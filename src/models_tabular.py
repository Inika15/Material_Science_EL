"""Tabular models (Phase D): RandomForest, XGBoost, monotone-constrained XGBoost, physics-guided residual XGBoost.

Every hyper-parameter search uses GroupKFold on the material tuple (`meta["material"]`) - never random KFold.
"""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from xgboost import XGBRegressor

from baselines import FatemiSocieItohBaseline, LogLinearPhysicsBaseline

# Load-severity features: more severe loading must never predict longer life (-1). Material properties stay free (0).
LOAD_SEVERITY = ["axial_amp", "shear_amp", "eq_amp_vm", "eq_amp_chord", "cp_normal_amp", "cp_shear_amp",
                 "eq_amp_norm", "eq_amp_norm_ts", "cp_shear_norm", "fs_like", "nonprop",
                 # added after the coherent load-scaling stress test exposed leaks through these two:
                 "path_len", "cp_normal_max"]
# Features that scale linearly with load amplitude (used for the *coherent* load-scaling stress test)
# (mean strain/stress is held fixed: its effect on life is sign-dependent, so it cannot be monotone)
AMPLITUDE_SCALED = ["axial_amp", "shear_amp", "eq_amp_vm", "eq_amp_chord", "path_len",
                    "cp_normal_amp", "cp_shear_amp", "cp_normal_max", "eq_amp_norm", "eq_amp_norm_ts", "cp_shear_norm"]

DEFAULT_XGB = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                   min_child_weight=2, reg_lambda=1.0, tree_method="hist", n_jobs=1, random_state=0)
DEFAULT_RF = dict(n_estimators=400, max_depth=None, min_samples_leaf=2, max_features=0.5, n_jobs=1, random_state=0)

XGB_GRID = dict(max_depth=[3, 5], learning_rate=[0.03, 0.08], n_estimators=[300, 600], min_child_weight=[1, 3])
RF_GRID = dict(max_depth=[8, 16, None], min_samples_leaf=[1, 3, 5], max_features=[0.5, 1.0])


def mono_tuple(features, constrained=LOAD_SEVERITY):
    return tuple(-1 if f in constrained else 0 for f in features)


def make_rf(params=None):
    return RandomForestRegressor(**{**DEFAULT_RF, **(params or {})})


def make_xgb(params=None):
    return XGBRegressor(**{**DEFAULT_XGB, **(params or {})})


def make_xgb_mono(features, params=None):
    return XGBRegressor(**{**DEFAULT_XGB, **(params or {})}, monotone_constraints=mono_tuple(features))


class PGResidualXGB(BaseEstimator, RegressorMixin):
    """y_hat = y_physics(x) + f_residual(x). The residual model is monotone-constrained in load severity, and the
    physics baseline is monotone decreasing in load, so the sum never predicts longer life under coherently
    higher load."""

    def __init__(self, features=None, baseline: str = "fs_itoh", mode: str = "strain", xgb_params=None, monotone=True):
        self.features, self.baseline, self.mode, self.xgb_params, self.monotone = features, baseline, mode, xgb_params, monotone

    def _base(self):
        return FatemiSocieItohBaseline(mode=self.mode) if self.baseline == "fs_itoh" else LogLinearPhysicsBaseline()

    def fit(self, X, y):
        feats = list(self.features) if self.features is not None else list(X.columns)
        self.features_ = feats
        self.base_ = self._base().fit(X[feats], y)
        r = np.asarray(y, float) - self.base_.predict(X[feats])
        self.res_ = (make_xgb_mono(feats, self.xgb_params) if self.monotone else make_xgb(self.xgb_params)).fit(X[feats], r)
        return self

    def predict(self, X):
        X = X[self.features_]
        return self.base_.predict(X) + self.res_.predict(X)

    def physics_only(self, X):
        return self.base_.predict(X[self.features_])


def group_cv_splits(groups, n_splits=5):
    groups = np.asarray(groups)
    k = len(np.unique(groups))
    cv = LeaveOneGroupOut() if k <= n_splits else GroupKFold(n_splits=n_splits)
    return cv


def grouped_cv_rmse(estimator, X, y, groups, n_splits=5) -> float:
    y = np.asarray(y, float)
    pred = np.zeros(len(y))
    for tr, va in group_cv_splits(groups, n_splits).split(X, y, groups):
        pred[va] = clone(estimator).fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def tune(make, grid: dict, X, y, groups, n_splits=5):
    """Exhaustive grid search scored by material-grouped CV RMSE (log10 decades). Returns (best_params, table)."""
    keys = list(grid)
    rows = []
    for vals in itertools.product(*[grid[k] for k in keys]):
        p = dict(zip(keys, vals))
        rows.append({**p, "cv_rmse": grouped_cv_rmse(make(p), X, y, groups, n_splits)})
    rows.sort(key=lambda r: r["cv_rmse"])
    best = {k: rows[0][k] for k in keys}
    return best, rows


def select_baseline(X, y, groups, mode, n_splits=5):
    """Choose the physics anchor by material-grouped CV (train data only)."""
    scores = {"fs_itoh": grouped_cv_rmse(FatemiSocieItohBaseline(mode=mode), X, y, groups, n_splits),
              "loglinear": grouped_cv_rmse(LogLinearPhysicsBaseline(), X, y, groups, n_splits)}
    return min(scores, key=scores.get), scores
