"""LaTeX table bodies for the IEEE paper, generated from results/ so no number is typed by hand.
    python experiments/make_paper_tables.py <template.tex> <out.tex>
The template contains markers %%NAME%% that are replaced by the generated LaTeX."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import *  # noqa
from metrics import point_metrics

NICE = {"Basquin_Baseline": "Basquin (log-linear)", "FatemiSocie_Itoh_Fit": "Fatemi--Socie + Itoh",
        "RandomForest": "Random forest", "XGBoost": "XGBoost", "XGB_Monotonic": "\\textbf{Mono-XGB (ours)}",
        "PG_Residual_XGB": "\\textbf{PG-Residual (ours)}", "1D_CNN_Raw": "1D-CNN (raw path)", "BiLSTM_Raw": "BiLSTM (raw path)",
        "PI_MLP": "\\textbf{PI-MLP (ours)}", "Mono_Blend": "\\textbf{Mono-Blend (ours)}",
        "MLP_Plain": "MLP, no physics", "MLP_Mono": "MLP + monotone"}
ORDER = ["FatemiSocie_Itoh_Fit", "Basquin_Baseline", "BiLSTM_Raw", "1D_CNN_Raw", "RandomForest", "XGBoost",
         "PG_Residual_XGB", "XGB_Monotonic", "PI_MLP", "Mono_Blend"]
F15, F2, F3, NC = "Factor_of_1.5 (%)", "Factor_of_2 (%)", "Factor_of_3 (%)", "Non_Conservative_Over2x (%)"


def bold_best(rows, cols, higher, fmts=None):
    """rows: list of dicts {name, col: value}; returns formatted cell strings with the best value per column in bold."""
    out = [[r["name"]] for r in rows]
    fmts = fmts or [r"{:.3f}" if "RMSE" in c or "MAE" in c or c == "R2" else r"{:.1f}" for c in cols]
    for c, hi, fmt in zip(cols, higher, fmts):
        vals = np.array([r[c] for r in rows], float)
        best = np.nanmax(vals) if hi else np.nanmin(vals)
        for i, v in enumerate(vals):
            s = fmt.format(v)
            out[i].append(f"\\textbf{{{s}}}" if np.isclose(v, best) else s)
    return " \\\\\n".join(" & ".join(r) for r in out) + " \\\\"


def official_rows(mode):
    pr = pd.read_csv(f"{RESULTS}/predictions_official.csv"); pr = pr[pr["mode"] == mode]
    rows = []
    for m in ORDER:
        q = point_metrics(pr.y_true, pr[m])
        rows.append({"name": NICE[m], **q})
    return rows


def lomo_rows(mode):
    lm = pd.read_csv(f"{RESULTS}/lomo_predictions_{mode}.csv")
    return [{"name": NICE[m], **point_metrics(lm.y_true, lm[m])} for m in ORDER]


def random_rows(mode):
    rk = pd.read_csv(f"{RESULTS}/protocol_random_kfold_by_repeat.csv"); rk = rk[rk["mode"] == mode]
    rows = []
    for m in ORDER:
        r = rk[rk.model == m]
        rows.append({"name": NICE[m], **{c: r[c].mean() for c in ("RMSE_log", "MAE_log", "R2", F15, F2, F3)},
                     "R2_sd": r["R2"].std(), "RMSE_sd": r["RMSE_log"].std()})
    return rows


def T_random():
    rows = random_rows("strain")
    body = bold_best(rows, ["RMSE_log", "MAE_log", "R2", F15, F2, F3], [False, False, True, True, True, True])
    return body


def T_official():
    rows = official_rows("strain")
    return bold_best(rows, ["RMSE_log", "MAE_log", "R2", F15, F2, F3, NC], [False, False, True, True, True, True, False])


def T_lomo():
    s, t = lomo_rows("strain"), lomo_rows("stress")
    rows = [{"name": a["name"], "sR": a["RMSE_log"], "sF15": a[F15], "sF2": a[F2], "tR": b["RMSE_log"], "tF2": b[F2]}
            for a, b in zip(s, t)]
    return bold_best(rows, ["sR", "sF15", "sF2", "tR", "tF2"], [False, True, True, False, True],
                     fmts=["{:.3f}", "{:.1f}", "{:.1f}", "{:.3f}", "{:.1f}"])


def T_fewshot():
    fs = pd.read_csv(f"{RESULTS}/protocol_fewshot_lomo.csv"); fs = fs[fs["mode"] == "strain"]
    spec = [("FatemiSocie_Itoh_Fit", "offset", "Fatemi--Socie + Itoh, offset"),
            ("1D_CNN_Raw", "offset", "1D-CNN, offset"),
            ("RandomForest", "offset", "Random forest, offset"),
            ("XGBoost", "retrain", "XGBoost, retrain"),
            ("PG_Residual_XGB", "offset", "\\textbf{PG-Residual (ours), offset}"),
            ("XGB_Monotonic", "offset", "\\textbf{Mono-XGB (ours), offset}"),
            ("XGB_Monotonic", "retrain", "\\textbf{Mono-XGB (ours), retrain}"),
            ("PI_MLP", "retrain", "\\textbf{PI-MLP (ours), fine-tune}"),
            ("Mono_Blend", "retrain", "\\textbf{Mono-Blend (ours), retrain}")]
    rows = []
    for m, v, name in spec:
        z = fs[(fs.model == m) & (fs.variant == "zero-shot")].iloc[0]
        r = {"name": name, "k0": z[F2]}
        for k in (1, 3, 5):
            q = fs[(fs.model == m) & (fs.variant == v) & (fs.k_target_tests == k)].iloc[0]
            r[f"k{k}"] = q[F2]
        q5 = fs[(fs.model == m) & (fs.variant == v) & (fs.k_target_tests == 5)].iloc[0]
        r["rmse5"] = q5["RMSE_log"]
        rows.append(r)
    return bold_best(rows, ["k0", "k1", "k3", "k5", "rmse5"], [True, True, True, True, False],
                     fmts=["{:.1f}"] * 4 + ["{:.3f}"])


def T_conformal():
    ca = pd.read_csv(f"{RESULTS}/conformal_coverage_audit.csv")
    names = {"Naive_Split_Conformal": "Random-row split conformal", "LOMO_Split_Conformal": "Material-grouped split conformal",
             "LOMO_CQR": "\\textbf{Material-grouped CQR (ours)}"}
    lines = []
    for mode in ("strain", "stress"):
        for m, nm in names.items():
            r = ca[(ca["mode"] == mode) & (ca.method == m) & (ca.scope == "LOMO")].iloc[0]
            lines.append(f"{mode.capitalize()} & {nm} & {r['Empirical_Coverage (%)']:.1f} & {r['alloys_with_coverage>=90% (of N)']}"
                         f" & {r['Median_Life_Ratio']:.1f} & {r['Lower_Bound_Safety_Rate (%)']:.1f} \\\\")
        if mode == "strain":
            lines.append("\\midrule")
    return "\n".join(lines)


def T_mono():
    m = pd.read_csv(f"{RESULTS}/monotonicity_test.csv")
    names = {"XGB_Monotonic": "\\textbf{Mono-XGB (ours)}", "PG_Residual_XGB": "\\textbf{PG-Residual (ours)}",
             "PI_MLP": "\\textbf{PI-MLP (ours)}", "Mono_Blend": "\\textbf{Mono-Blend (ours)}",
             "MLP_Plain (unconstrained, for contrast)": "MLP, no physics",
             "XGBoost (unconstrained, for contrast)": "XGBoost (unconstrained)",
             "RandomForest (unconstrained, for contrast)": "Random forest"}
    lines = []
    for k, nm in names.items():
        v = {(r["mode"], r.sweep): r["violation_rate (%)"] for _, r in m[m.model == k].iterrows()}
        lines.append(f"{nm} & {v[('strain', 'eq_amp_chord only')]:.0f} & {v[('strain', 'coherent amplitude scaling')]:.0f}"
                     f" & {v[('stress', 'eq_amp_chord only')]:.0f} & {v[('stress', 'coherent amplitude scaling')]:.0f} \\\\")
    return "\n".join(lines)


def T_pimlp():
    """Ablation of the physics terms in the network: official split and LOMO, both control modes, plus physics checks."""
    pr = pd.read_csv(f"{RESULTS}/predictions_official.csv")
    mono = pd.read_csv(f"{RESULTS}/monotonicity_test.csv")
    import json
    sl = {m: json.load(open(f"{RESULTS}/pimlp_slope_check_{m}.json")) for m in ("strain", "stress")}
    spec = [("MLP_Plain", "MLP, no physics"), ("MLP_Mono", "+ monotone by construction"),
            ("PI_MLP", "\\textbf{+ slope penalty (PI-MLP)}"), ("XGB_Monotonic", "Mono-XGB (reference)"),
            ("Mono_Blend", "\\textbf{Mono-Blend}")]
    rows = []
    for m, nm in spec:
        r = {"name": nm}
        for mode, t in (("strain", "s"), ("stress", "t")):
            p = pr[pr["mode"] == mode]
            r[f"{t}O"] = point_metrics(p.y_true, p[m])[F2]
            lm = pd.read_csv(f"{RESULTS}/lomo_predictions_{mode}.csv")
            r[f"{t}L"] = point_metrics(lm.y_true, lm[m])["RMSE_log"]
            r[f"{t}LF"] = point_metrics(lm.y_true, lm[m])[F2]
        rows.append(r)
    body = bold_best(rows, ["sO", "sL", "sLF", "tO", "tL", "tLF"], [True, False, True, True, False, True],
                     fmts=["{:.1f}", "{:.3f}", "{:.1f}", "{:.1f}", "{:.3f}", "{:.1f}"])
    v = mono[mono.sweep == "coherent amplitude scaling"].groupby("model")["violation_rate (%)"].max()
    foot = (f"% physics checks: MLP no-physics coherent-scaling violations {v.get('MLP_Plain (unconstrained, for contrast)', np.nan):.0f}%; "
            f"PI-MLP {v.get('PI_MLP', np.nan):.0f}%; slope in band strain {sl['strain']['PI_MLP_in_band_%']:.0f}% / "
            f"stress {sl['stress']['PI_MLP_in_band_%']:.0f}%")
    return body + "\n" + foot


def T_cleaning():
    c = pd.read_csv(f"{RESULTS}/cleaning_ablation_pooled.csv")
    lines = []
    for _, r in c.iterrows():
        rows_lbl = {"all rows of affected alloys": "affected alloys", "only the corrupted rows": "corrupted tests"}[r['rows']]
        lines.append(f"{r['mode'].capitalize()} & {rows_lbl} & {int(r.n)} & {r['RMSE clean']:.3f} & {r['RMSE uncleaned']:.3f} & "
                     f"{r.dRMSE:+.3f} [{r['dRMSE 95% CI low']:+.2f}, {r['dRMSE 95% CI high']:+.2f}] \\\\")
    return "\n".join(lines)


def T_dataset():
    out = []
    for mode in ("strain", "stress"):
        d = pd.read_csv(f"{find_processed_dir()}/{mode}_all.csv")
        lt = d.loading_type.value_counts()
        out.append(dict(mode=mode, n=len(d), alloys=d.material_name.nunique(), lo=d.log_nf.min(), hi=d.log_nf.max(), lt=lt))
    keys = ["uniaxial", "torsion", "proportional", "out-of-phase 90", "out-of-phase (other angle)", "complex non-proportional"]
    lab = ["Uniaxial", "Pure torsion", "Proportional", "90\\textdegree{} out-of-phase", "Other phase angle", "Complex non-proportional"]
    lines = [f"Tests & {out[0]['n']} & {out[1]['n']} \\\\", f"Alloys & {out[0]['alloys']} & {out[1]['alloys']} \\\\",
             f"$\\log_{{10}}N_f$ range & {out[0]['lo']:.2f}--{out[0]['hi']:.2f} & {out[1]['lo']:.2f}--{out[1]['hi']:.2f} \\\\", "\\midrule"]
    for k, l in zip(keys, lab):
        lines.append(f"{l} & {out[0]['lt'].get(k, 0)} & {out[1]['lt'].get(k, 0)} \\\\")
    return "\n".join(lines)


def T_audit():
    a = pd.read_csv(f"{RESULTS}/data_audit_summary.csv")
    nm = {"pi/2 triangle-amplitude fix": "Triangle-wave amplitude inflated by $\\pi/2$",
          "percent->absolute": "Strain stored in percent, not absolute",
          "copied-path rescaled to file-name amplitude": "Path copied from another test (rescaled)",
          "dropped": "Unrecoverable file (removed)"}
    lines = []
    for fx in nm:
        s = a[(a.fix == fx) & (a["mode"] == "strain")].n_files.sum(); t = a[(a.fix == fx) & (a["mode"] == "stress")].n_files.sum()
        lines.append(f"{nm[fx]} & {s} & {t} & {s + t} \\\\")
    lines.append(f"\\midrule\n\\textbf{{Total}} & {a[a['mode'] == 'strain'].n_files.sum()} & {a[a['mode'] == 'stress'].n_files.sum()}"
                 f" & \\textbf{{{a.n_files.sum()}}} \\\\")
    return "\n".join(lines)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    tex = open(src, encoding="utf8").read()
    for name, fn in [("T_RANDOM", T_random), ("T_OFFICIAL", T_official), ("T_LOMO", T_lomo), ("T_FEWSHOT", T_fewshot),
                     ("T_CONFORMAL", T_conformal), ("T_PIMLP", T_pimlp), ("T_MONO", T_mono), ("T_CLEANING", T_cleaning), ("T_DATASET", T_dataset),
                     ("T_AUDIT", T_audit)]:
        if f"%%{name}%%" in tex:
            tex = tex.replace(f"%%{name}%%", fn())
    open(dst, "w", encoding="utf8").write(tex)
    left = [w for w in tex.split() if w.startswith("%%T_")]
    print("wrote", dst, "| unfilled markers:", left)
