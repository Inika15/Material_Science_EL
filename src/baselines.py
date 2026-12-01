"""Classical analytical baselines (Phase C). Both are fit on TRAIN rows only.

LogLinearPhysicsBaseline     generalised Basquin / Coffin-Manson: log10 Nf = a + b*log10(eq_amp_norm) + c*log10(TS/YS) + d*nu
FatemiSocieItohBaseline      log10 Nf = a + b*log10( gamma_a * (1 + k*sigma_n,max/TS) * (1 + alpha*nonprop) )
                             (critical-plane Fatemi-Socie damage with Itoh-style non-proportional factor)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, lsq_linear
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler

EPS = 1e-12


class LogLinearPhysicsBaseline(BaseEstimator, RegressorMixin):
    def __init__(self, ridge_alpha: float = 1.0):
        self.ridge_alpha = ridge_alpha

    @staticmethod
    def _Z(X):
        return np.c_[np.log10(np.clip(X["eq_amp_norm"].to_numpy(float), EPS, None)),
                     -np.log10(np.clip(X["YS_TS"].to_numpy(float), EPS, None)),   # log10(TS/YS)
                     X["nu"].to_numpy(float)]

    def fit(self, X, y):
        """Ridge least squares on standardised inputs with the Basquin exponent constrained <= 0
        (more load can never mean more life, so the physics anchor is monotone by construction)."""
        Z = self._Z(X)
        self.sc_ = StandardScaler().fit(Z)
        Zs, y = self.sc_.transform(Z), np.asarray(y, float)
        self.y_mean_ = y.mean()
        A = np.vstack([Zs, np.sqrt(self.ridge_alpha) * np.eye(Zs.shape[1])])
        b = np.r_[y - self.y_mean_, np.zeros(Zs.shape[1])]
        lo = np.array([-np.inf, -np.inf, -np.inf]); hi = np.array([0.0, np.inf, np.inf])
        self.coef_ = lsq_linear(A, b, bounds=(lo, hi)).x
        return self

    def predict(self, X):
        return self.y_mean_ + self.sc_.transform(self._Z(X)) @ self.coef_


class FatemiSocieItohBaseline(BaseEstimator, RegressorMixin):
    """`mode` decides the stress proxy for the normal term (strain: E*eps_n,max capped at TS; stress: sigma_n,max)."""

    def __init__(self, mode: str = "strain", n_starts: int = 6, seed: int = 0):
        self.mode, self.n_starts, self.seed = mode, n_starts, seed

    def _terms(self, X):
        cps = np.clip(X["cp_shear_norm"].to_numpy(float), EPS, None)
        TS = X["TS"].to_numpy(float)
        sn = X["cp_normal_max"].to_numpy(float)
        S = sn * X["E"].to_numpy(float) * 1000.0 / TS if self.mode == "strain" else sn / TS
        return cps, np.clip(S, -1.0, 1.0), X["nonprop"].to_numpy(float)

    def _f(self, th, cps, S, npr):
        a, b, k, al = th
        arg = cps * np.clip(1 + k * S, 1e-3, None) * (1 + al * npr)
        return a + b * np.log10(np.clip(arg, EPS, None))

    def fit(self, X, y):
        cps, S, npr = self._terms(X)
        y = np.asarray(y, float)
        rng = np.random.default_rng(self.seed)
        lo, hi = [-20, -10, 0.0, 0.0], [20, -0.05, 10.0, 5.0]
        best = None
        for i in range(self.n_starts):
            x0 = [y.mean(), -2 + rng.normal(0, .5), rng.uniform(0, 2), rng.uniform(0, 1)]
            x0 = np.clip(x0, np.add(lo, 1e-6), np.subtract(hi, 1e-6))
            r = least_squares(lambda t: self._f(t, cps, S, npr) - y, x0, bounds=(lo, hi))
            if best is None or r.cost < best.cost:
                best = r
        self.theta_ = best.x
        self.a_, self.b_, self.k_FS_, self.alpha_NP_ = self.theta_
        return self

    def predict(self, X):
        return self._f(self.theta_, *self._terms(X))
