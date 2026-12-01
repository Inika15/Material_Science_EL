"""Phase F: conformal coverage audit. Official split + full LOMO (every alloy is the unseen alloy once)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import *  # noqa
from conformal import LOMOCQR, LOMOSplitConformal, NaiveSplitConformal
from metrics import evaluate_intervals, interval_metrics

ALPHA = 0.10


def methods():
    return {"Naive_Split_Conformal": NaiveSplitConformal(ALPHA), "LOMO_Split_Conformal": LOMOSplitConformal(ALPHA),
            "LOMO_CQR": LOMOCQR(ALPHA)}


def fit_all(X, y, g, Xte):
    res = {}
    for name, C in methods().items():
        C.fit(X, y, g)
        lo, hi, pt = C.predict_interval(Xte)
        lb = C.lower_bound_95(Xte) if hasattr(C, "lower_bound_95") else lo   # two-sided lo is ~95% one-sided if symmetric
        res[name] = (lo, hi, pt, lb)
    return res


def official(mode, rows):
    d = load_split(mode)
    g = d.meta_train["material"].to_numpy()
    with Timer(f"[{mode}] conformal on official split"):
        res = fit_all(d.X_train, d.y_train, g, d.X_test)
    for name, (lo, hi, pt, lb) in res.items():
        t = evaluate_intervals(d.y_test, lo, hi, d.meta_test, lower_bound=lb, model=name)
        rows.append(t.assign(mode=mode, scope="official_test"))


def lomo(mode, rows):
    df, feats = load_all(mode)
    g, y, X = df["material"].to_numpy(), df[TARGET].to_numpy(), df[feats]
    store = {n: {k: np.zeros(len(df)) for k in ("lo", "hi", "pt", "lb")} for n in methods()}
    for k, mat in enumerate(pd.unique(g)):
        te, tr = np.where(g == mat)[0], np.where(g != mat)[0]
        with Timer(f"[{mode}] conformal LOMO {k + 1}/{df.material.nunique()} held-out = {df.material_name[te[0]]}"):
            res = fit_all(X.iloc[tr], y[tr], g[tr], X.iloc[te])
        for n, (lo, hi, pt, lb) in res.items():
            for key, v in zip(("lo", "hi", "pt", "lb"), (lo, hi, pt, lb)):
                store[n][key][te] = v
    recs = []
    for n, s in store.items():
        rec = df[["load", "material_name", "loading_type"]].assign(method=n, y_true=y, **s)
        recs.append(rec)
        pooled = interval_metrics(y, s["lo"], s["hi"], s["lb"])
        per_mat = pd.DataFrame([{"material_name": m, **interval_metrics(y[idx], s["lo"][idx], s["hi"][idx], s["lb"][idx])}
                                for m, idx in rec.groupby("material_name").indices.items()])
        rows.append(pd.DataFrame([{
            "method": n, "slice": "LOMO pooled (all alloys)", **pooled,
            "macro_mean_coverage_per_alloy (%)": per_mat["Empirical_Coverage (%)"].mean(),
            "alloys_with_coverage>=90% (of N)": f"{int((per_mat['Empirical_Coverage (%)'] >= 90).sum())}/{len(per_mat)}",
            "worst_alloy_coverage (%)": per_mat["Empirical_Coverage (%)"].min(),
            "worst_alloy": per_mat.loc[per_mat["Empirical_Coverage (%)"].idxmin(), "material_name"]}]).assign(mode=mode, scope="LOMO"))
        per_mat.assign(method=n, mode=mode).to_csv(f"{RESULTS}/conformal_lomo_per_alloy_{mode}_{n}.csv", index=False)
    pd.concat(recs).to_csv(f"{RESULTS}/conformal_lomo_rows_{mode}.csv", index=False)


def main():
    rows = []
    for mode in ("strain", "stress"):
        official(mode, rows)
        lomo(mode, rows)
    a = pd.concat(rows)
    a.to_csv(f"{RESULTS}/conformal_coverage_audit.csv", index=False)
    cols = ["mode", "scope", "method", "slice", "n", "Empirical_Coverage (%)", "Mean_Interval_Width_log", "Median_Life_Ratio",
            "Lower_Bound_Safety_Rate (%)"]
    print(a[a.slice.isin(["all_test", "held-out material", "LOMO pooled (all alloys)"])][cols].round(2).to_string())


if __name__ == "__main__":
    main()
