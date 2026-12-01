"""End-to-end deep-learning baselines on the raw 241x2 cyclic loops (Phase D, the Chen et al. 2024 paradigm).

  cnn     1D-CNN with CIRCULAR padding (one cycle is periodic) + MLP on [E, TS, YS, nu]
  bilstm  BiLSTM + attention pooling over the (stride-subsampled) cycle + properties
  hybrid  1D-CNN + the tabular physics features (fusion)

Trained only on train rows; early stopping on validation MATERIALS held out of train (grouped, never random rows).
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import QuantileTransformer, StandardScaler

torch.set_num_threads(1)


class CNN1D(nn.Module):
    def __init__(self, n_props=4, n_tab=0, ch=(24, 48, 64), drop=0.15):
        super().__init__()
        layers, c_in = [], 2
        for c in ch:
            layers += [nn.Conv1d(c_in, c, 5, padding=2, padding_mode="circular"), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(2)]
            c_in = c
        self.conv = nn.Sequential(*layers)
        self.side = nn.Sequential(nn.Linear(n_props + n_tab, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * ch[-1] + 32, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))

    def forward(self, seq, side):                       # seq: (B, T, 2)
        h = self.conv(seq.transpose(1, 2))
        h = torch.cat([h.mean(-1), h.amax(-1), self.side(side)], 1)
        return self.head(h).squeeze(-1)


class BiLSTMAttn(nn.Module):
    def __init__(self, n_props=4, n_tab=0, hid=32, drop=0.15):
        super().__init__()
        self.rnn = nn.LSTM(2, hid, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hid, 1)
        self.side = nn.Sequential(nn.Linear(n_props + n_tab, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * hid + 32, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))

    def forward(self, seq, side):
        h, _ = self.rnn(seq)
        w = torch.softmax(self.att(h), 1)
        return self.head(torch.cat([(w * h).sum(1), self.side(side)], 1)).squeeze(-1)


def _val_materials(groups_train, frac=0.15, seed=0):
    u = np.unique(groups_train)
    rng = np.random.default_rng(seed)
    k = max(1, int(round(frac * len(u))))
    return set(rng.choice(u, size=k, replace=False))


def fit_predict_sequence(arch, seq, props, y, groups, train_idx, test_idx, tab=None, seeds=(0,),
                         max_epochs=120, patience=15, lr=2e-3, batch=64, stride=1):
    """Train on `train_idx` (early stop on held-out train MATERIALS), predict `test_idx`. Returns mean over seeds."""
    seq = np.asarray(seq, np.float32)[:, ::stride]
    s_scale = float(seq[train_idx].std()) + 1e-9
    seq = seq / s_scale
    side_parts = [StandardScaler().fit(props[train_idx]).transform(props)]
    if tab is not None:
        side_parts.append(QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0)
                          .fit(tab[train_idx]).transform(tab))
    side = np.concatenate(side_parts, 1).astype(np.float32)
    ymu, ysd = y[train_idx].mean(), y[train_idx].std()
    yn = ((y - ymu) / ysd).astype(np.float32)
    preds = []
    for seed in seeds:
        torch.manual_seed(seed)
        vm = _val_materials(groups[train_idx], seed=seed)
        va = np.array([i for i in train_idx if groups[i] in vm])
        tr = np.array([i for i in train_idx if groups[i] not in vm])
        net = (CNN1D if arch in ("cnn", "hybrid") else BiLSTMAttn)(n_props=props.shape[1], n_tab=0 if tab is None else tab.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
        T = lambda a, i: torch.from_numpy(a[i])
        best, best_state, bad = np.inf, None, 0
        rng = np.random.default_rng(seed)
        for ep in range(max_epochs):
            net.train()
            order = rng.permutation(tr)
            for b in range(0, len(order), batch):
                ib = order[b:b + batch]
                if len(ib) < 2:
                    continue
                opt.zero_grad()
                loss = nn.functional.smooth_l1_loss(net(T(seq, ib), T(side, ib)), T(yn, ib), beta=0.5)
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = float(nn.functional.mse_loss(net(T(seq, va), T(side, va)), T(yn, va)))
            if v < best - 1e-5:
                best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            preds.append(net(T(seq, test_idx), T(side, test_idx)).numpy() * ysd + ymu)
    return np.mean(preds, 0)
