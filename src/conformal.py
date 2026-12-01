"""Conformal uncertainty (Phase F). Target coverage 1-alpha (default 0.90).

 NaiveSplitConformal   random ROW split calibration (rows of one alloy are correlated -> not exchangeable across alloys)
 LOMOSplitConformal    calibration residuals from leave-material-out / GroupKFold(material) out-of-fold predictions
 LOMOCQR               conformalised quantile regression, scores from out-of-material folds (+ one-sided 95% lower bound)
All three return (lo, hi, point) in log10(Nf); CQR also returns the one-sided lower safe-life bound.
"""
from __future__ import annotations

import numpy as np
from xgboost import XGBRegressor

from models_tabular import DEFAULT_XGB, group_cv_splits, make_xgb, mono_tuple


def conformal_quantile(scores, alpha: float) -> float:
    """Finite-sample (1-alpha) conformal quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(s[min(k, n) - 1]) if k <= n else float("inf")


def _qxgb(tau, features, params=None, mono=True):
    p = {**DEFAULT_XGB, "n_estimators": 300, "max_depth": 3, **(params or {})}
    kw = dict(objective="reg:quantileerror", quantile_alpha=tau)
    if mono:
        kw["monotone_constraints"] = mono_tuple(features)
    return XGBRegressor(**p, **kw)


class NaiveSplitConformal:
    def __init__(self, alpha=0.10, params=None, seed=0):
        self.alpha, self.params, self.seed = alpha, params, seed

    def fit(self, X, y, groups=None):
        y = np.asarray(y, float)
        idx = np.random.default_rng(self.seed).permutation(len(y))
        cut = int(0.8 * len(y))
        tr, ca = idx[:cut], idx[cut:]
        self.model_ = make_xgb(self.params).fit(X.iloc[tr], y[tr])
        self.q_ = conformal_quantile(np.abs(y[ca] - self.model_.predict(X.iloc[ca])), self.alpha)
        return self

    def predict_interval(self, X):
        p = self.model_.predict(X)
        return p - self.q_, p + self.q_, p


class LOMOSplitConformal:
    def __init__(self, alpha=0.10, params=None, n_splits=8, model_factory=None):
        self.alpha, self.params, self.n_splits = alpha, params, n_splits
        self.model_factory = model_factory or (lambda: make_xgb(params))

    def fit(self, X, y, groups):
        y = np.asarray(y, float)
        oof = np.zeros(len(y))
        for tr, va in group_cv_splits(groups, self.n_splits).split(X, y, groups):
            oof[va] = self.model_factory().fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
        self.q_ = conformal_quantile(np.abs(y - oof), self.alpha)
        self.model_ = self.model_factory().fit(X, y)
        return self

    def predict_interval(self, X):
        p = self.model_.predict(X)
        return p - self.q_, p + self.q_, p


class LOMOCQR:
    """CQR with out-of-material conformity scores E_i = max(q_lo - y, y - q_hi)."""

    def __init__(self, alpha=0.10, params=None, n_splits=8, tau_lo=0.05, tau_hi=0.95, mono=True):
        self.alpha, self.params, self.n_splits, self.tau_lo, self.tau_hi, self.mono = alpha, params, n_splits, tau_lo, tau_hi, mono

    def fit(self, X, y, groups):
        y = np.asarray(y, float)
        feats = list(X.columns)
        lo_oof, hi_oof = np.zeros(len(y)), np.zeros(len(y))
        for tr, va in group_cv_splits(groups, self.n_splits).split(X, y, groups):
            lo_oof[va] = _qxgb(self.tau_lo, feats, self.params, self.mono).fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
            hi_oof[va] = _qxgb(self.tau_hi, feats, self.params, self.mono).fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
        self.Q_ = conformal_quantile(np.maximum(lo_oof - y, y - hi_oof), self.alpha)       # two-sided 90% interval
        self.Q_lower_ = conformal_quantile(lo_oof - y, 0.05)                               # one-sided 95% lower bound
        self.lo_ = _qxgb(self.tau_lo, feats, self.params, self.mono).fit(X, y)
        self.hi_ = _qxgb(self.tau_hi, feats, self.params, self.mono).fit(X, y)
        self.features_ = feats
        return self

    def predict_interval(self, X):
        ql, qh = self.lo_.predict(X[self.features_]), self.hi_.predict(X[self.features_])
        lo, hi = ql - self.Q_, qh + self.Q_
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return lo, hi, (ql + qh) / 2

    def lower_bound_95(self, X):
        """One-sided: P(log Nf >= bound) >= 95% (marginal over alloys). Design life N_safe = 10**bound."""
        return self.lo_.predict(X[self.features_]) - self.Q_lower_
