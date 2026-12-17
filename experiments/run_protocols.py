"""Phase G: the two evaluation protocols used in the literature, run on the same models so the comparison is fair.

(A) Random-row K-fold (the protocol of the dataset paper and of most single-material studies): 5-fold, 3 repeats.
    Tests of the same alloy fall in both train and test, so this measures interpolation, not generalisation.
(B) Few-shot leave-one-material-out (the transfer-learning setting): the held-out alloy contributes k = 1, 3 or 5
    calibration tests; the rest of its tests are the evaluation set (identical across k and against zero-shot).
      - offset: zero-shot LOMO prediction + mean residual on the k calibration tests (no retraining; any model)
      - retrain: tree model refit with the k target tests added to the training data
All hyper-parameters are the fixed defaults used everywhere else; nothing is tuned on the evaluation rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from common import *  # noqa
from baselines import FatemiSocieItohBaseline, LogLinearPhysicsBaseline
from metrics import point_metrics
from models_sequence import fit_predict_sequence
from models_tabular import PGResidualXGB, make_rf, make_xgb, make_xgb_mono, select_baseline

RAND_MODELS = ["Basquin_Baseline", "FatemiSocie_Itoh_Fit", "RandomForest", "XGBoost", "XGB_Monotonic", "PG_Residual_XGB",
               "1D_CNN_Raw", "BiLSTM_Raw"]
REPEATS = (0,) if FAST else (0, 1, 2)
KS = (1, 3, 5)
POOL, MIN_EVAL = max(KS), 3          # alloys need >= POOL + MIN_EVAL tests to enter the few-shot study
DRAWS = 2 if FAST else 5


# ------------------------------------------------------------------ (A) random-row K-fold
def random_kfold(mode):
    df, feats = load_all(mode)
    s = load_sequences(mode)
    g, y, X = df["material"].to_numpy(), df[TARGET].to_numpy(), df[feats]
    rows, preds = [], []
    for rep in REPEATS:
        P = {m: np.zeros(len(df)) for m in RAND_MODELS}
        for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=rep).split(X)):
            with Timer(f"[{mode}] random 5-fold, repeat {rep}, fold {f + 1}/5"):
                Xtr, ytr, Xte = X.iloc[tr], y[tr], X.iloc[te]
                P["Basquin_Baseline"][te] = LogLinearPhysicsBaseline().fit(Xtr, ytr).predict(Xte)
                P["FatemiSocie_Itoh_Fit"][te] = FatemiSocieItohBaseline(mode).fit(Xtr, ytr).predict(Xte)
                P["RandomForest"][te] = make_rf().fit(Xtr, ytr).predict(Xte)
                P["XGBoost"][te] = make_xgb().fit(Xtr, ytr).predict(Xte)
                P["XGB_Monotonic"][te] = make_xgb_mono(feats).fit(Xtr, ytr).predict(Xte)
                b, _ = select_baseline(Xtr, ytr, g[tr], mode, n_splits=5)
                P["PG_Residual_XGB"][te] = PGResidualXGB(feats, b, mode).fit(Xtr, ytr).predict(Xte)
                for name, arch, kw in [("1D_CNN_Raw", "cnn", {}), ("BiLSTM_Raw", "bilstm", {"stride": 4})]:
                    P[name][te] = fit_predict_sequence(arch, s["seq_norm"], s["props"], s["y"], g, tr, te, seeds=(rep,),
                                                       max_epochs=10 if FAST else 60, patience=10, **kw)
        for m in RAND_MODELS:
            rows.append({"mode": mode, "protocol": "random 5-fold", "repeat": rep, "model": m, **point_metrics(y, P[m])})
        preds.append(pd.DataFrame({"mode": mode, "repeat": rep, "load": df["load"], "material_name": df["material_name"],
                                   "y_true": y, **P}))
    return pd.DataFrame(rows), pd.concat(preds)


# ------------------------------------------------------------------ (B) few-shot LOMO
def few_shot(mode):
    df, feats = load_all(mode)
    lomo = pd.read_csv(f"{RESULTS}/lomo_predictions_{mode}.csv")
    assert (lomo["load"].to_numpy() == df["load"].to_numpy()).all(), "run the lomo stage first"
    g, y, X = df["material"].to_numpy(), df[TARGET].to_numpy(), df[feats]
    zero_models = [c for c in lomo.columns if c not in ("load", "material_name", "loading_type", "family", "y_true")]
    retrain = {"XGBoost": lambda: make_xgb(), "XGB_Monotonic": lambda: make_xgb_mono(feats)}
    mats = [m for m in pd.unique(g) if (g == m).sum() >= POOL + MIN_EVAL]
    recs = []                                     # one record per (draw, alloy, k, model, variant): eval predictions
    for d in range(DRAWS):
        for mat in mats:
            idx = np.where(g == mat)[0]
            perm = np.random.default_rng(1000 * d + int(idx[0])).permutation(idx)
            pool, ev = perm[:POOL], perm[POOL:]
            others = np.where(g != mat)[0]
            for m in zero_models:
                recs.append((d, mat, 0, m, "zero-shot", ev, lomo[m].to_numpy()[ev]))
            for k in KS:
                cal = pool[:k]
                for m in zero_models:
                    z = lomo[m].to_numpy()
                    recs.append((d, mat, k, m, "offset", ev, z[ev] + np.mean(y[cal] - z[cal])))
                tr = np.concatenate([others, cal])
                for m, make in retrain.items():
                    recs.append((d, mat, k, m, "retrain", ev, make().fit(X.iloc[tr], y[tr]).predict(X.iloc[ev])))
        print(f"[{mode}] few-shot draw {d + 1}/{DRAWS} done ({len(mats)} alloys)", flush=True)
    rows = []
    keys = sorted({(r[2], r[3], r[4]) for r in recs})
    for k, m, v in keys:
        per_draw = []
        for d in range(DRAWS):
            sel = [r for r in recs if r[0] == d and r[2] == k and r[3] == m and r[4] == v]
            ev = np.concatenate([r[5] for r in sel])
            per_draw.append(point_metrics(y[ev], np.concatenate([r[6] for r in sel])))
        mean = {key: float(np.mean([p[key] for p in per_draw])) for key in per_draw[0]}
        std = {f"{key}_sd": float(np.std([p[key] for p in per_draw])) for key in per_draw[0] if key != "n"}
        rows.append({"mode": mode, "k_target_tests": k, "model": m, "variant": v, "n_alloys": len(mats), **mean, **std})
    return pd.DataFrame(rows)


def main():
    a, ap, b = [], [], []
    for mode in ("strain", "stress"):
        r, p = random_kfold(mode)
        a.append(r); ap.append(p)
        b.append(few_shot(mode))
    A = pd.concat(a)
    A.to_csv(f"{RESULTS}/protocol_random_kfold_by_repeat.csv", index=False)
    pd.concat(ap).to_csv(f"{RESULTS}/protocol_random_kfold_predictions.csv", index=False)
    met = [c for c in A.columns if c not in ("mode", "protocol", "repeat", "model", "n")]
    S = A.groupby(["mode", "model"])[met].agg(["mean", "std"])
    S.columns = [f"{c}_{s}" for c, s in S.columns]
    S.reset_index().to_csv(f"{RESULTS}/protocol_random_kfold_summary.csv", index=False)
    B = pd.concat(b)
    B.to_csv(f"{RESULTS}/protocol_fewshot_lomo.csv", index=False)
    print(S.round(3).to_string())
    print(B[B.variant != "zero-shot"].pivot_table(index=["mode", "model", "variant"], columns="k_target_tests",
                                                  values="Factor_of_2 (%)").round(1).to_string())


if __name__ == "__main__":
    main()
