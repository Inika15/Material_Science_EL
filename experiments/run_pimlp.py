"""Phase H: physics-regularised network (PI-MLP) and its blend with Mono-XGB, under every protocol.

Configuration fixed BEFORE this run from material-grouped CV on the official TRAINING set only (no test alloy seen):
  PI-MLP   : monotone-by-construction network + slope penalty (lambda = 1), raw E/TS/YS/nu not fed to the network
             (strength-normalised features carry the material), 3-network ensemble, clamped inputs/outputs.
  Mono-Blend: 0.75 * Mono-XGB + 0.25 * PI-MLP (an average of two non-increasing models is non-increasing).
  Ablation : MLP_Plain (no physics) and MLP_Mono (monotone, no slope penalty), same inputs.
Results are APPENDED to the existing result tables (official, monotonicity, LOMO, random 5-fold, few-shot), so the
other models do not have to be re-run. Run after: benchmark, lomo, protocols.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from common import *  # noqa
from metrics import evaluate_predictions, point_metrics
from models_pinn import PIMLP
from models_tabular import make_xgb_mono
from run_benchmark import monotonicity_test
from run_protocols import DRAWS, KS, MIN_EVAL, POOL, REPEATS

EXCL = ("E", "TS", "YS", "nu")
W_NN = 0.25
SEEDS_N = 2 if FAST else 3
NEW = ["MLP_Plain", "MLP_Mono", "PI_MLP", "Mono_Blend"]


def nn(feats, mode, variant="pi", n=SEEDS_N):
    return PIMLP(feats, mode, variant, n_seeds=n, net_exclude=EXCL, max_epochs=300 if FAST else 1500)


class Blend:
    def __init__(self, a, b, w=W_NN):
        self.a, self.b, self.w = a, b, w

    def predict(self, X):
        return (1 - self.w) * self.a.predict(X) + self.w * self.b.predict(X)


def upsert(path, df, keys):
    """Replace rows with the same key values, keep everything else."""
    if os.path.exists(path):
        old = pd.read_csv(path)
        k = old[keys].astype(str).agg("|".join, axis=1).isin(df[keys].astype(str).agg("|".join, axis=1))
        df = pd.concat([old[~k], df], ignore_index=True)
    df.to_csv(path, index=False)


# ------------------------------------------------------------------ official split + monotonicity + app bundle
def official(mode):
    from load_processed import load_split
    d = load_split(mode)
    X, y, Xt, yt = d.X_train, np.asarray(d.y_train, float), d.X_test, np.asarray(d.y_test, float)
    g, feats = d.meta_train["material"].to_numpy(), d.features
    tuned = json.load(open(f"{RESULTS}/hyperparameters_{mode}.json"))["tuned"]["XGB_Monotonic"]
    mono_xgb = make_xgb_mono(feats, tuned).fit(X, y)
    M = {}
    with Timer(f"[{mode}] official split: PI-MLP + ablation"):
        for name, var in [("MLP_Plain", "plain"), ("MLP_Mono", "mono"), ("PI_MLP", "pi")]:
            M[name] = nn(feats, mode, var, n=5).fit(X, y, g)
    M["Mono_Blend"] = Blend(mono_xgb, M["PI_MLP"])
    pr = pd.read_csv(f"{RESULTS}/predictions_official.csv")
    rows = []
    for name, m in M.items():
        p = m.predict(Xt)
        pr.loc[pr["mode"] == mode, name] = p
        rows.append(evaluate_predictions(yt, p, d.meta_test, model=name).assign(mode=mode))
    pr.to_csv(f"{RESULTS}/predictions_official.csv", index=False)
    cols = ["mode", "model", "slice", "n", "RMSE_log", "MAE_log", "R2", "Factor_of_2 (%)", "Factor_of_3 (%)", "Non_Conservative_Over2x (%)"]
    upsert(f"{RESULTS}/benchmark_summary.csv", pd.concat(rows)[cols], ["mode", "model", "slice"])
    pool = pd.concat([X, Xt]).reset_index(drop=True)
    mono = [dict(r, mode=mode) for r in monotonicity_test(
        {"PI_MLP": M["PI_MLP"], "Mono_Blend": M["Mono_Blend"], "MLP_Plain (unconstrained, for contrast)": M["MLP_Plain"]}, pool, feats)]
    upsert(f"{RESULTS}/monotonicity_test.csv", pd.DataFrame(mono), ["mode", "model", "sweep"])
    # slope check: share of test points whose learned life-load slope lies in the physical band
    S = M["PI_MLP"].local_slope(Xt)
    Sp = M["MLP_Plain"].local_slope(Xt)
    from models_pinn import SLOPE_BAND
    lo, hi = SLOPE_BAND[mode]
    save_json({"band": [lo, hi], "PI_MLP_in_band_%": float(100 * np.mean((S >= lo) & (S <= hi))),
               "PI_MLP_slope_median": float(np.median(S)), "MLP_Plain_in_band_%": float(100 * np.mean((Sp >= lo) & (Sp <= hi))),
               "MLP_Plain_slope_median": float(np.median(Sp)), "MLP_Plain_positive_slope_%": float(100 * np.mean(Sp > 0))},
              f"pimlp_slope_check_{mode}.json")
    b = joblib.load(f"{MODELS}/{mode}_bundle.joblib")
    b["pimlp"] = M["PI_MLP"]
    b["blend_w"] = W_NN
    joblib.dump(b, f"{MODELS}/{mode}_bundle.joblib", compress=3)


# ------------------------------------------------------------------ LOMO (+ few-shot from the same fold models)
def lomo_and_fewshot(mode):
    df, feats = load_all(mode)
    g, y, X = df["material"].to_numpy(), df[TARGET].to_numpy(), df[feats]
    lm = pd.read_csv(f"{RESULTS}/lomo_predictions_{mode}.csv")
    assert (lm["load"].to_numpy() == df["load"].to_numpy()).all()
    P = {n: np.zeros(len(df)) for n in NEW}
    fold = {}
    for k_, mat in enumerate(pd.unique(g)):
        te, tr = np.where(g == mat)[0], np.where(g != mat)[0]
        with Timer(f"[{mode}] LOMO {k_ + 1}/{df.material.nunique()} {df.material_name[te[0]]}"):
            for name, var in [("MLP_Plain", "plain"), ("MLP_Mono", "mono"), ("PI_MLP", "pi")]:
                m = nn(feats, mode, var).fit(X.iloc[tr], y[tr], g[tr])
                P[name][te] = m.predict(X.iloc[te])
                if name == "PI_MLP":
                    fold[mat] = m
    P["Mono_Blend"] = (1 - W_NN) * lm["XGB_Monotonic"].to_numpy() + W_NN * P["PI_MLP"]
    for n in NEW:
        lm[n] = P[n]
    lm.to_csv(f"{RESULTS}/lomo_predictions_{mode}.csv", index=False)
    ov = pd.read_csv(f"{RESULTS}/lomo_{mode}_overall.csv")
    new_ov = pd.DataFrame([{"model": n, **point_metrics(y, P[n])} for n in NEW])
    pd.concat([ov[~ov.model.isin(NEW)], new_ov], ignore_index=True).to_csv(f"{RESULTS}/lomo_{mode}_overall.csv", index=False)

    # few-shot: identical draws / calibration / evaluation sets as run_protocols.few_shot
    mats = [m for m in pd.unique(g) if (g == m).sum() >= POOL + MIN_EVAL]
    recs = []
    for d_ in range(DRAWS):
        for mat in mats:
            idx = np.where(g == mat)[0]
            perm = np.random.default_rng(1000 * d_ + int(idx[0])).permutation(idx)
            pool, ev = perm[:POOL], perm[POOL:]
            others = np.where(g != mat)[0]
            for n in ("PI_MLP", "Mono_Blend"):
                recs.append((d_, 0, n, "zero-shot", ev, P[n][ev]))
            for k in KS:
                cal = pool[:k]
                for n in ("PI_MLP", "Mono_Blend"):
                    recs.append((d_, k, n, "offset", ev, P[n][ev] + np.mean(y[cal] - P[n][cal])))
                ft = fold[mat].fine_tune(X.iloc[cal], y[cal], epochs=60 if FAST else 150).predict(X.iloc[ev])
                xr = make_xgb_mono(feats).fit(X.iloc[np.r_[others, cal]], y[np.r_[others, cal]]).predict(X.iloc[ev])
                recs.append((d_, k, "PI_MLP", "retrain", ev, ft))
                recs.append((d_, k, "Mono_Blend", "retrain", ev, (1 - W_NN) * xr + W_NN * ft))
        print(f"[{mode}] few-shot draw {d_ + 1}/{DRAWS} done", flush=True)
    rows = []
    for k, n, v in sorted({(r[1], r[2], r[3]) for r in recs}):
        per = []
        for d_ in range(DRAWS):
            sel = [r for r in recs if r[0] == d_ and r[1] == k and r[2] == n and r[3] == v]
            ev = np.concatenate([r[4] for r in sel])
            per.append(point_metrics(y[ev], np.concatenate([r[5] for r in sel])))
        rows.append({"mode": mode, "k_target_tests": k, "model": n, "variant": v, "n_alloys": len(mats),
                     **{q: float(np.mean([p[q] for p in per])) for q in per[0]},
                     **{f"{q}_sd": float(np.std([p[q] for p in per])) for q in per[0] if q != "n"}})
    upsert(f"{RESULTS}/protocol_fewshot_lomo.csv", pd.DataFrame(rows), ["mode", "k_target_tests", "model", "variant"])


# ------------------------------------------------------------------ random 5-fold
def random_kfold(mode):
    df, feats = load_all(mode)
    g, y, X = df["material"].to_numpy(), df[TARGET].to_numpy(), df[feats]
    rp = pd.read_csv(f"{RESULTS}/protocol_random_kfold_predictions.csv")
    rows = []
    for rep in REPEATS:
        p = np.zeros(len(df))
        for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=rep).split(X)):
            with Timer(f"[{mode}] random 5-fold rep {rep} fold {f + 1}/5"):
                p[te] = nn(feats, mode).fit(X.iloc[tr], y[tr], g[tr]).predict(X.iloc[te])
        q = rp[(rp["mode"] == mode) & (rp.repeat == rep)]
        assert (q["load"].to_numpy() == df["load"].to_numpy()).all()
        blend = (1 - W_NN) * q["XGB_Monotonic"].to_numpy() + W_NN * p
        rows += [{"mode": mode, "protocol": "random 5-fold", "repeat": rep, "model": "PI_MLP", **point_metrics(y, p)},
                 {"mode": mode, "protocol": "random 5-fold", "repeat": rep, "model": "Mono_Blend", **point_metrics(y, blend)}]
    upsert(f"{RESULTS}/protocol_random_kfold_by_repeat.csv", pd.DataFrame(rows), ["mode", "repeat", "model"])


def main():
    for mode in ("strain", "stress"):
        official(mode)
        lomo_and_fewshot(mode)
        random_kfold(mode)
    for mode in ("strain", "stress"):
        print(pd.read_csv(f"{RESULTS}/lomo_{mode}_overall.csv")[["model", "RMSE_log", "Factor_of_2 (%)"]].round(3).to_string())


if __name__ == "__main__":
    main()
