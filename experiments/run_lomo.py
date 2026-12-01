"""Phase E: Leave-One-Material-Out over ALL materials (34 strain, 8 stress), grouped by alloy family and loading type.
Hyper-parameters are FIXED a-priori (no tuning on the held-out alloy), so nothing about the held-out material leaks."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import *  # noqa
from baselines import FatemiSocieItohBaseline, LogLinearPhysicsBaseline
from metrics import evaluate_predictions, point_metrics
from models_sequence import fit_predict_sequence
from models_tabular import PGResidualXGB, make_rf, make_xgb, make_xgb_mono, select_baseline

MODELS = ["Basquin_Baseline", "FatemiSocie_Itoh_Fit", "RandomForest", "XGBoost", "XGB_Monotonic", "PG_Residual_XGB",
          "1D_CNN_Raw", "BiLSTM_Raw"]


def lomo_mode(mode):
    df, feats = load_all(mode)
    s = load_sequences(mode)
    assert (s["load"] == df["load"].to_numpy()).all()
    g, y, X = df["material"].to_numpy(), df[TARGET].to_numpy(), df[feats]
    P = {m: np.zeros(len(df)) for m in MODELS}
    for k, mat in enumerate(pd.unique(g)):
        te = np.where(g == mat)[0]
        tr = np.where(g != mat)[0]
        with Timer(f"[{mode}] LOMO {k + 1}/{df.material.nunique()}  held-out = {df.material_name[te[0]]} (n={len(te)})"):
            Xtr, ytr, Xte = X.iloc[tr], y[tr], X.iloc[te]
            P["Basquin_Baseline"][te] = LogLinearPhysicsBaseline().fit(Xtr, ytr).predict(Xte)
            P["FatemiSocie_Itoh_Fit"][te] = FatemiSocieItohBaseline(mode).fit(Xtr, ytr).predict(Xte)
            P["RandomForest"][te] = make_rf().fit(Xtr, ytr).predict(Xte)
            P["XGBoost"][te] = make_xgb().fit(Xtr, ytr).predict(Xte)
            P["XGB_Monotonic"][te] = make_xgb_mono(feats).fit(Xtr, ytr).predict(Xte)
            b, _ = select_baseline(Xtr, ytr, g[tr], mode, n_splits=5)          # physics anchor chosen inside the fold
            P["PG_Residual_XGB"][te] = PGResidualXGB(feats, b, mode).fit(Xtr, ytr).predict(Xte)
            for name, arch, kw in [("1D_CNN_Raw", "cnn", {}), ("BiLSTM_Raw", "bilstm", {"stride": 4})]:
                P[name][te] = fit_predict_sequence(arch, s["seq_norm"], s["props"], s["y"], g, tr, te, seeds=(0,),
                                                   max_epochs=10 if FAST else 60, patience=10, **kw)
    out = df[["load", "material_name", "loading_type"]].copy()
    out["family"] = out.material_name.map(FAMILY)
    out["y_true"] = y
    for m in MODELS:
        out[m] = P[m]
    out.to_csv(f"{RESULTS}/lomo_predictions_{mode}.csv", index=False)
    return out


def summarise(out, mode):
    by_mat, by_fam, by_lt, overall = [], [], [], []
    for m in MODELS:
        for name, grp in out.groupby("material_name"):
            by_mat.append({"material_name": name, "family": FAMILY[name], "model": m, **point_metrics(grp.y_true, grp[m])})
        for name, grp in out.groupby("family"):
            by_fam.append({"family": name, "n_materials": grp.material_name.nunique(), "model": m, **point_metrics(grp.y_true, grp[m])})
        for name, grp in out.groupby("loading_type"):
            by_lt.append({"loading_type": name, "model": m, **point_metrics(grp.y_true, grp[m])})
        overall.append({"model": m, **point_metrics(out.y_true, out[m]),
                        "macro_mean_RMSE_over_materials": float(np.mean([r["RMSE_log"] for r in by_mat if r["model"] == m])),
                        "macro_mean_Factor_of_2 (%)": float(np.mean([r["Factor_of_2 (%)"] for r in by_mat if r["model"] == m]))})
    pd.DataFrame(by_mat).to_csv(f"{RESULTS}/lomo_{mode}_by_material.csv", index=False)
    pd.DataFrame(by_fam).to_csv(f"{RESULTS}/lomo_{mode}_by_family.csv", index=False)
    pd.DataFrame(by_lt).to_csv(f"{RESULTS}/lomo_{mode}_by_loading_type.csv", index=False)
    pd.DataFrame(overall).to_csv(f"{RESULTS}/lomo_{mode}_overall.csv", index=False)
    return pd.DataFrame(by_mat), pd.DataFrame(by_fam), pd.DataFrame(overall)


def plots(by_mat, by_fam, mode):
    show = ["Basquin_Baseline", "FatemiSocie_Itoh_Fit", "XGBoost", "XGB_Monotonic", "PG_Residual_XGB", "1D_CNN_Raw"]
    fam = by_fam.pivot(index="family", columns="model", values="Factor_of_2 (%)")[show]
    ax = fam.plot.bar(figsize=(11, 5), width=0.85)
    ax.set_ylabel("Factor-of-2 hit rate (%) in LOMO"); ax.set_xlabel("")
    ax.set_title(f"{mode}-controlled: leave-one-material-out accuracy by alloy family")
    ax.axhline(50, color="grey", lw=.6, ls=":"); plt.xticks(rotation=25, ha="right"); plt.tight_layout()
    plt.savefig(f"{FIGS}/lomo_{mode}_family_factor2.png", dpi=300); plt.close()
    hm = by_mat.pivot(index="material_name", columns="model", values="RMSE_log")[MODELS]
    hm = hm.loc[hm["PG_Residual_XGB"].sort_values().index]
    fig, ax = plt.subplots(figsize=(10, 0.28 * len(hm) + 2))
    im = ax.imshow(hm.values, aspect="auto", cmap="viridis_r", vmin=0, vmax=1.2)
    ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, rotation=40, ha="right")
    ax.set_yticks(range(len(hm))); ax.set_yticklabels(hm.index, fontsize=8)
    plt.colorbar(im, label="RMSE (decades of Nf)"); ax.set_title(f"{mode}: per-alloy LOMO RMSE")
    plt.tight_layout(); plt.savefig(f"{FIGS}/lomo_{mode}_heatmap.png", dpi=300); plt.close()


def main():
    for mode in ("strain", "stress"):
        out = lomo_mode(mode)
        bm, bf, ov = summarise(out, mode)
        plots(bm, bf, mode)
        print(ov.round(3).to_string())


if __name__ == "__main__":
    main()
