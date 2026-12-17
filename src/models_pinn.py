"""Physics-regularised neural network (PI-MLP) on the engineered features (Phase H).

Not a PINN in the strict sense (there is no governing PDE here); physics enters in two ways:

1. HARD monotonicity by construction. The prediction is
        y_hat(x) = a(F) - m(L, F)
   where L are the load-severity features (same set as Mono-XGB) and F the rest (material properties, mean load,
   phase, ...). m has non-negative weights on L in its first layer, non-negative weights afterwards and increasing
   activations, so m is non-decreasing in every L and y_hat is non-increasing: more load can never give longer life.
   Amplitude features enter through log1p(x / s), an increasing map, so the guarantee holds in the raw units.

2. SOFT slope bound in the loss. The local life-load slope along a coherent scaling c of every amplitude feature,
        S(x) = d log10 Nf / d log10 c = ln(10) * sum_j x_j * d y_hat / d x_j,
   is penalised outside a physical band (strain: Coffin-Manson to Basquin, -15 <= S <= -1.2; stress: Basquin,
   -30 <= S <= -3), at the training points and at load-scaled copies (x0.6, x1.6) so extrapolation stays sensible.

Variants (for the ablation): plain MLP (no physics), MLP + monotone, PI-MLP (monotone + slope penalty).
Ensembles of `n_seeds` networks are averaged (an average of non-increasing functions is non-increasing).
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from models_tabular import AMPLITUDE_SCALED, LOAD_SEVERITY

SLOPE_BAND = {"strain": (-15.0, -1.2), "stress": (-30.0, -3.0)}
SLOPE_DIR = AMPLITUDE_SCALED + ["fs_like"]          # features that grow ~linearly when every load amplitude is scaled
LN10 = float(np.log(10.0))


class _Net(nn.Module):
    def __init__(self, n_free, n_load, monotone=True, h=(64, 32), hm=(32, 32)):
        super().__init__()
        self.monotone = monotone
        if monotone:
            self.free = nn.Sequential(nn.Linear(n_free, h[0]), nn.SiLU(), nn.Linear(h[0], h[1]), nn.SiLU(), nn.Linear(h[1], 1))
            # raw weights start negative so softplus(raw) is small: avoids saturating tanh at initialisation
            self.wl = nn.Parameter(torch.randn(hm[0], n_load) * 0.5 - 3.0)   # -> softplus >= 0
            self.wf = nn.Linear(n_free, hm[0])
            self.w2 = nn.Parameter(torch.randn(hm[1], hm[0]) * 0.5 - 3.0)
            self.b2 = nn.Parameter(torch.zeros(hm[1]))
            self.w3 = nn.Parameter(torch.randn(1, hm[1]) * 0.5 - 2.0)
        else:
            self.mlp = nn.Sequential(nn.Linear(n_free + n_load, h[0]), nn.SiLU(), nn.Linear(h[0], h[1]), nn.SiLU(),
                                     nn.Linear(h[1], 1))

    def forward(self, zf, zl):
        if not self.monotone:
            return self.mlp(torch.cat([zf, zl], 1)).squeeze(1)
        sp = nn.functional.softplus

        def act(u):   # half convex, half concave increasing units: monotone, non-saturating (constrained monotone NN)
            h = u.shape[1] // 2
            return torch.cat([sp(u[:, :h]), -sp(-u[:, h:])], 1)

        u = act(zl @ sp(self.wl).T + self.wf(zf))
        u = act(u @ sp(self.w2).T + self.b2)
        m = (u @ sp(self.w3).T).squeeze(1)
        return self.free(zf).squeeze(1) - m


class PIMLP:
    """sklearn-like regressor on a feature DataFrame. variant: 'plain' | 'mono' | 'pi'."""

    def __init__(self, features, mode="strain", variant="pi", lam_slope=1.0, n_seeds=5, max_epochs=1500, patience=120,
                 lr=3e-3, weight_decay=1e-4, val_frac=0.15, anchor=None, res_bound=None, net_exclude=()):
        self.features, self.mode, self.variant = list(features), mode, variant
        self.anchor, self.res_bound, self.net_exclude = anchor, res_bound, tuple(net_exclude)      # anchor="loglinear": learn a residual on the Basquin law
        self.lam_slope, self.n_seeds, self.max_epochs, self.patience = lam_slope, n_seeds, max_epochs, patience
        self.lr, self.weight_decay, self.val_frac = lr, weight_decay, val_frac

    # ---------------------------------------------------------------- input transform (differentiable, increasing)
    def _prep(self, X):
        f = self.features
        self.load_idx_ = [i for i, c in enumerate(f) if c in LOAD_SEVERITY]
        self.free_idx_ = [i for i, c in enumerate(f) if c not in LOAD_SEVERITY and c not in self.net_exclude]
        self.logt_ = np.array([c in LOAD_SEVERITY and c != "nonprop" for c in f])
        self.dir_ = torch.tensor([c in SLOPE_DIR for c in f], dtype=torch.float32)
        A = X[f].to_numpy(float)
        s = np.ones(len(f))
        for j in np.where(self.logt_)[0]:
            pos = np.abs(A[:, j][A[:, j] != 0])
            s[j] = np.median(pos) if len(pos) else 1.0
        self.s_ = s
        Z = self._z_np(A)
        self.mu_, self.sd_ = Z.mean(0), Z.std(0) + 1e-9

    def _z_np(self, A):
        Z = A.copy()
        Z[:, self.logt_] = np.sign(A[:, self.logt_]) * np.log1p(np.abs(A[:, self.logt_]) / self.s_[self.logt_])
        return Z

    def _z(self, Xr):                                   # torch version (keeps the graph to raw inputs)
        s = torch.tensor(self.s_, dtype=torch.float32)
        lt = torch.tensor(self.logt_)
        z = torch.where(lt, torch.sign(Xr) * torch.log1p(torch.abs(Xr) / s), Xr)
        z = (z - torch.tensor(self.mu_, dtype=torch.float32)) / torch.tensor(self.sd_, dtype=torch.float32)
        return torch.clamp(z, -5.0, 5.0)                 # non-decreasing, so monotonicity is preserved

    def _anchor_t(self, Xr):
        """Generalised Basquin anchor (LogLinearPhysicsBaseline) re-implemented in torch so its slope is differentiable.
        Its amplitude exponent is constrained <= 0, so the anchor is itself non-increasing in load."""
        f = self.features
        e = torch.clamp(Xr[:, f.index("eq_amp_norm")], min=1e-12)
        r = torch.clamp(Xr[:, f.index("YS_TS")], min=1e-12)
        Z = torch.stack([torch.log10(e), -torch.log10(r), Xr[:, f.index("nu")]], 1)
        b = self.base_
        Zs = (Z - torch.tensor(b.sc_.mean_, dtype=torch.float32)) / torch.tensor(b.sc_.scale_, dtype=torch.float32)
        return b.y_mean_ + Zs @ torch.tensor(b.coef_, dtype=torch.float32)

    def _forward(self, net, Xr):
        z = self._z(Xr)
        out = net(z[:, self.free_idx_], z[:, self.load_idx_])
        if self.anchor is None:
            return self.ymu_ + self.ysd_ * out
        r = self.res_bound * torch.tanh(out / self.res_bound) if self.res_bound else out * self.rsd_
        return self._anchor_t(Xr) + r

    def _clip(self, y):
        return np.clip(y, self.ylo_, self.yhi_)          # life range seen in training +/- 1 decade (non-decreasing)

    def _slope(self, net, Xr):
        Xr = Xr.clone().requires_grad_(True)
        y = self._forward(net, Xr)
        g, = torch.autograd.grad(y.sum(), Xr, create_graph=True)
        return LN10 * (g * Xr * self.dir_).sum(1)

    def _slope_penalty(self, net, Xr):
        lo, hi = SLOPE_BAND[self.mode]
        pen = 0.0
        for c in (1.0, 0.6, 1.6):
            Xs = Xr * (1 + (c - 1) * self.dir_)        # scale only the amplitude features
            S = self._slope(net, Xs)
            pen = pen + (torch.relu(S - hi) ** 2 + torch.relu(lo - S) ** 2).mean()
        return pen / 3

    # ---------------------------------------------------------------- training
    def _train_one(self, Xr, y, tr, va, seed, net=None, epochs=None, target=None, lr=None):
        torch.manual_seed(seed)
        if net is None:
            net = _Net(len(self.free_idx_), len(self.load_idx_), monotone=self.variant != "plain")
        opt = torch.optim.Adam(net.parameters(), lr=lr or self.lr, weight_decay=self.weight_decay)
        yt = torch.tensor(y, dtype=torch.float32)
        best, best_state, bad = np.inf, copy.deepcopy(net.state_dict()), 0
        for ep in range(epochs or self.max_epochs):
            net.train(); opt.zero_grad()
            loss = ((self._forward(net, Xr[tr]) - yt[tr]) ** 2).mean()
            if target is not None:                       # few-shot fine-tuning: source and target sets weigh equally
                loss = loss + ((self._forward(net, Xr[target]) - yt[target]) ** 2).mean()
            if self.variant == "pi" and self.lam_slope > 0:
                loss = loss + self.lam_slope * self._slope_penalty(net, Xr[tr])
            loss.backward(); opt.step()
            if va is None:
                continue
            net.eval()
            with torch.no_grad():
                v = float(((self._forward(net, Xr[va]) - yt[va]) ** 2).mean())
            if v < best - 1e-5:
                best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if va is not None:
            net.load_state_dict(best_state)
        net.eval()
        return net

    def physics_only(self, X):
        Xr = torch.tensor(X[self.features].to_numpy(float), dtype=torch.float32)
        with torch.no_grad():
            return self._anchor_t(Xr).numpy() if self.anchor else np.full(len(X), self.ymu_)

    def fit(self, X, y, groups=None):
        self._prep(X)
        y = np.asarray(y, float)
        self.ymu_, self.ysd_ = float(y.mean()), float(y.std())
        self.ylo_, self.yhi_ = float(y.min() - 1), float(y.max() + 1)
        Xr = torch.tensor(X[self.features].to_numpy(float), dtype=torch.float32)
        if self.anchor is not None:
            from baselines import LogLinearPhysicsBaseline
            self.base_ = LogLinearPhysicsBaseline().fit(X[self.features], y)
            self.rsd_ = float(np.std(y - self.base_.predict(X[self.features])))
        groups = np.asarray(groups) if groups is not None else np.arange(len(y)) % 7
        u = np.unique(groups)
        self.nets_ = []
        for seed in range(self.n_seeds):
            rng = np.random.default_rng(seed)
            vm = set(rng.choice(u, size=max(1, int(round(self.val_frac * len(u)))), replace=False))
            va = np.array([i for i, gg in enumerate(groups) if gg in vm])
            tr = np.array([i for i, gg in enumerate(groups) if gg not in vm])
            self.nets_.append(self._train_one(Xr, y, tr, va, seed))
        self.X_fit_, self.y_fit_ = Xr, y
        return self

    def fine_tune(self, X_target, y_target, epochs=150, lr=1e-3):
        """Few-shot adaptation: continue training every ensemble member on (source data + the k target tests)."""
        new = copy.copy(self)
        Xt = torch.tensor(X_target[self.features].to_numpy(float), dtype=torch.float32)
        Xa = torch.cat([self.X_fit_, Xt]); ya = np.r_[self.y_fit_, np.asarray(y_target, float)]
        src, tgt = np.arange(len(self.y_fit_)), np.arange(len(self.y_fit_), len(ya))
        new.nets_ = [self._train_one(Xa, ya, src, None, seed, net=copy.deepcopy(n), epochs=epochs, target=tgt, lr=lr)
                     for seed, n in enumerate(self.nets_)]
        return new

    def predict(self, X):
        Xr = torch.tensor(X[self.features].to_numpy(float), dtype=torch.float32)
        with torch.no_grad():
            return self._clip(np.mean([self._forward(n, Xr).numpy() for n in self.nets_], 0))

    def local_slope(self, X):
        """d log10 Nf / d log10(load scale) at each row (ensemble mean) - shown in the app as a physics check."""
        Xr = torch.tensor(X[self.features].to_numpy(float), dtype=torch.float32)
        return np.mean([self._slope(n, Xr).detach().numpy() for n in self.nets_], 0)
