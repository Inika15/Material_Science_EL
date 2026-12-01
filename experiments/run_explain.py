"""Phase G: SHAP (global + regime-stratified), non-proportionality interaction audit, feature-group ablation."""
from __future__ import annotations

import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import GroupKFold

from common import *  # noqa
from explainability import FEATURE_GROUPS, NONPROP_GROUP, SHEAR_GROUP, group_share, regime_table, tree_shap
from metrics import point_metrics, slice_masks
from models_tabular import make_xgb_mono


def _mean_verdict(t, c, tol=0.02):
    if np.isnan(t) or np.isnan(c):
        return "n/a (one sign absent)"
    if abs(c - t) < tol:
        return f"inconclusive (difference < {tol} decades)"
    return "yes" if t < c else "NO"


def shap_section(mode="strain"):
    df, feats = load_all(mode)
    b = joblib.load(f"{MODELS}/{mode}_bundle.joblib")
    X, lt = df[feats], df["loading_type"]
    out = []
    for label, est in [("XGB_Monotonic", b["xgb_mono"]), ("PG_Residual_XGB (residual correction only)", b["pg"].res_)]:
        sv, ev = tree_shap(est, X)
        tag = label.split(" ")[0]
        plt.figure(); shap.summary_plot(sv, X, show=False, max_display=15); plt.title(f"{mode}: SHAP - {label}", fontsize=9)
        plt.tight_layout(); plt.savefig(f"{FIGS}/shap_beeswarm_{mode}_{tag}.png", dpi=300); plt.close("all")
        tbl = regime_table(sv, X, lt)
        tbl.to_csv(f"{RESULTS}/shap_by_loading_type_{mode}_{tag}.csv")
        top = tbl.mean(1).sort_values(ascending=False).head(12).index
        fig, ax = plt.subplots(figsize=(9, 5)); im = ax.imshow(tbl.loc[top].values, aspect="auto", cmap="magma_r")
        ax.set_xticks(range(tbl.shape[1])); ax.set_xticklabels(tbl.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(top))); ax.set_yticklabels(top); plt.colorbar(im, label="mean |SHAP| (decades)")
        ax.set_title(f"{mode}: regime-specific attribution - {label}", fontsize=9); plt.tight_layout()
        plt.savefig(f"{FIGS}/shap_regimes_{mode}_{tag}.png", dpi=300); plt.close("all")
        if tag == "XGB_Monotonic":
            sv_main, X_main = sv, X
            # dependence of nonprop coloured by YS/TS and by E
            for colour in ("YS_TS", "E"):
                plt.figure(figsize=(6, 4.5))
                shap.dependence_plot("nonprop", sv, X, interaction_index=colour, show=False)
                plt.tight_layout(); plt.savefig(f"{FIGS}/shap_dependence_nonprop_by_{colour}_{mode}.png", dpi=300); plt.close("all")
        out.append((label, tbl))
    # ---- measured mechanistic checks on XGB_Monotonic ----
    tbl = out[0][1]
    sh, npg = group_share(tbl, SHEAR_GROUP), group_share(tbl, NONPROP_GROUP)
    checks = []
    gt = lambda x, y: ("yes" if x > y else "NO") if (x is not None and y is not None and not np.isnan(x) and not np.isnan(y)) else "n/a (regime absent)"
    checks.append({"check": "Shear/critical-plane group share of attribution: torsion vs uniaxial",
                   "value_A": sh.get("torsion"), "value_B": sh.get("uniaxial"), "A vs B": "torsion vs uniaxial",
                   "textbook expectation": "higher in torsion", "observed": gt(sh.get("torsion"), sh.get("uniaxial"))})
    nar = group_share(tbl, ["shear_amp", "shear_axial_ratio"])
    checks.append({"check": "[post-hoc, narrower] share of shear_amp + shear_axial_ratio only: torsion vs uniaxial",
                   "value_A": nar.get("torsion"), "value_B": nar.get("uniaxial"), "A vs B": "torsion vs uniaxial",
                   "textbook expectation": "higher in torsion", "observed": gt(nar.get("torsion"), nar.get("uniaxial"))})
    for k in ("out-of-phase 90", "complex non-proportional"):
        checks.append({"check": f"Non-proportionality group share: {k} vs proportional", "value_A": npg.get(k),
                       "value_B": npg.get("proportional"), "A vs B": f"{k} vs proportional",
                       "textbook expectation": "higher out-of-phase", "observed": gt(npg.get(k), npg.get("proportional"))})
    # tensile mean-strain/stress penalty: mean SHAP of axial_mean for positive vs negative mean
    sv = sv_main
    am = X_main["axial_mean"].to_numpy()
    j = list(X_main.columns).index("axial_mean")
    pos, neg = am > 0, am < 0
    checks.append({"check": "Mean-load effect (SHAP of axial_mean, decades): tensile mean vs compressive mean",
                   "value_A": float(sv[pos, j].mean()) if pos.any() else np.nan, "value_B": float(sv[neg, j].mean()) if neg.any() else np.nan,
                   "A vs B": f"tensile mean (n={int(pos.sum())}) vs compressive mean (n={int(neg.sum())})",
                   "textbook expectation": "tensile mean shortens life (negative SHAP)",
                   "observed": _mean_verdict(sv[pos, j].mean() if pos.any() else np.nan, sv[neg, j].mean() if neg.any() else np.nan)})
    # non-proportional hardening sensitivity by alloy family (at highly non-proportional paths)
    jn = list(X_main.columns).index("nonprop")
    hi = (X_main["nonprop"] > 0.6).to_numpy()
    fam = df["material_name"].map(FAMILY)
    fam_tbl = pd.DataFrame({"family": fam[hi], "SHAP_nonprop": sv[hi, jn]}).groupby("family")["SHAP_nonprop"].agg(["mean", "count"])
    fam_tbl.to_csv(f"{RESULTS}/shap_nonprop_by_family_{mode}.csv")
    pd.DataFrame(checks).to_csv(f"{RESULTS}/shap_mechanistic_checks_{mode}.csv", index=False)
    print(pd.DataFrame(checks).round(3).to_string()); print(fam_tbl.round(3))


def ablation(mode="strain"):
    """Drop one physics pillar at a time; XGB_Monotonic with its tuned parameters; official split AND pooled grouped CV."""
    d = load_split(mode)
    hp = json.load(open(f"{RESULTS}/hyperparameters_{mode}.json"))["tuned"]["XGB_Monotonic"]
    df, feats = load_all(mode)
    rows = []
    variants = {"Full (all features)": []} | {f"Minus {k}": v for k, v in FEATURE_GROUPS.items()}
    for name, drop in variants.items():
        keep = [f for f in feats if f not in drop]
        pr = make_xgb_mono(keep, hp).fit(d.X_train[keep], d.y_train).predict(d.X_test[keep])
        masks = slice_masks(d.meta_test.reset_index(drop=True))
        # grouped CV over ALL materials (8 folds): a less noisy, many-alloy estimate
        y, g = df[TARGET].to_numpy(), df["material"].to_numpy()
        oof = np.zeros(len(y))
        for tr, va in GroupKFold(8).split(df, y, g):
            oof[va] = make_xgb_mono(keep, hp).fit(df.iloc[tr][keep], y[tr]).predict(df.iloc[va][keep])
        row = {"variant": name, "n_features": len(keep)}
        for sl in ("all_test", "held-out material", "held-out loading"):
            q = point_metrics(d.y_test[masks[sl]], pr[masks[sl]])
            row[f"RMSE[{sl}]"], row[f"Fo2[{sl}] (%)"] = q["RMSE_log"], q["Factor_of_2 (%)"]
        q = point_metrics(y, oof)
        row["RMSE[grouped-CV, all alloys]"], row["Fo2[grouped-CV, all alloys] (%)"] = q["RMSE_log"], q["Factor_of_2 (%)"]
        rows.append(row)
    t = pd.DataFrame(rows)
    base = t.iloc[0]
    for c in [c for c in t.columns if c.startswith(("RMSE", "Fo2"))]:
        t[f"d{c}"] = t[c] - base[c]
    t.to_csv(f"{RESULTS}/feature_group_ablation_{mode}.csv", index=False)
    print(t.round(3).T.to_string())


def main():
    for mode in ("strain", "stress"):
        shap_section(mode)
        ablation(mode)


if __name__ == "__main__":
    import json  # noqa
    main()
