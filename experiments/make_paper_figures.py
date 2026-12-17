"""Publication figures + LaTeX table numbers for the IEEE paper. Every number is read from results/ or the processed
data; nothing is typed in by hand.   python experiments/make_paper_figures.py <out_dir>"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import *  # noqa
from metrics import LOG2, LOG15, point_metrics

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "paper_figures")
os.makedirs(OUT, exist_ok=True)

# ---------- IEEE-friendly style: serif text matching Times, 8 pt, thin lines, colour-blind-safe palette
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
COL1, COL2 = 3.45, 7.16                      # IEEE single / double column width (inches)
OK = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00", "purple": "#CC79A7",
      "sky": "#56B4E9", "yellow": "#F0E442", "black": "#000000", "grey": "#999999"}
NICE = {"Basquin_Baseline": "Basquin (log-linear)", "FatemiSocie_Itoh_Fit": "Fatemi-Socie + Itoh",
        "RandomForest": "Random forest", "XGBoost": "XGBoost", "XGB_Monotonic": "Mono-XGB (ours)",
        "PG_Residual_XGB": "PG-Residual (ours)", "1D_CNN_Raw": "1D-CNN (raw path)", "BiLSTM_Raw": "BiLSTM (raw path)",
        "Hybrid_CNN_Physics (extra)": "Hybrid CNN+features", "PI_MLP": "PI-MLP (ours)", "Mono_Blend": "Mono-Blend (ours)"}
MCOL = {"Basquin_Baseline": OK["grey"], "FatemiSocie_Itoh_Fit": OK["black"], "RandomForest": OK["sky"],
        "XGBoost": OK["orange"], "XGB_Monotonic": OK["blue"], "PG_Residual_XGB": OK["green"],
        "1D_CNN_Raw": OK["purple"], "BiLSTM_Raw": OK["red"], "PI_MLP": "#882255", "Mono_Blend": "#332288"}
ORDER = ["FatemiSocie_Itoh_Fit", "Basquin_Baseline", "BiLSTM_Raw", "1D_CNN_Raw", "RandomForest", "XGBoost",
         "PG_Residual_XGB", "XGB_Monotonic", "PI_MLP", "Mono_Blend"]


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=400)
    plt.close(fig)
    print("wrote", name)


def band_metrics(y, p):
    q = point_metrics(y, p)
    return q


# ================================================================== Fig. 2: real loading paths from the dataset
def fig_paths():
    df, _ = load_all("strain")
    s = load_sequences("strain")
    types = ["uniaxial", "torsion", "proportional", "out-of-phase 90", "out-of-phase (other angle)", "complex non-proportional"]
    titles = ["Uniaxial", "Pure torsion", "Proportional", "90° out-of-phase", "Other phase angle", "Complex non-prop."]
    fig, axs = plt.subplots(2, 3, figsize=(COL1, 2.35))
    for ax, t, ttl in zip(axs.flat, types, titles):
        cand = df.index[df.loading_type == t]
        i = cand[len(cand) // 2]                                   # a representative (median-index) test, not cherry-picked
        p = s["seq"][i] * 100.0                                    # strain in %
        ax.plot(p[:, 0], p[:, 1] / np.sqrt(3), color=OK["blue"], lw=0.9)
        ax.plot(p[0, 0], p[0, 1] / np.sqrt(3), "o", ms=2.2, color=OK["red"])
        m = max(np.abs(p[:, 0]).max(), np.abs(p[:, 1] / np.sqrt(3)).max()) * 1.15
        ax.set_xlim(-m, m); ax.set_ylim(-m, m); ax.set_aspect("equal")
        ax.axhline(0, color=OK["grey"], lw=0.3); ax.axvline(0, color=OK["grey"], lw=0.3)
        ax.set_title(ttl, pad=2); ax.tick_params(length=2, pad=1, labelsize=6)
        ax.locator_params(nbins=3)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\gamma/\sqrt{3}$ (%)", labelpad=1)
    for ax in axs[1]:
        ax.set_xlabel(r"$\varepsilon$ (%)", labelpad=1)
    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.5)
    save(fig, "fig2_loading_paths")


# ================================================================== Fig. 3: parity plot, official hold-out (strain)
def fig_parity():
    pr = pd.read_csv(f"{RESULTS}/predictions_official.csv")
    d = pr[pr["mode"] == "strain"]
    fig, axs = plt.subplots(1, 2, figsize=(COL1, 1.85), sharey=True)
    for ax, m in zip(axs, ["XGB_Monotonic", "1D_CNN_Raw"]):
        lim = [d.y_true.min() - 0.35, d.y_true.max() + 0.35]
        ax.plot(lim, lim, color="k", lw=0.7)
        for k, ls in [(LOG2, "--"), (LOG15, ":")]:
            ax.plot(lim, [lim[0] + k, lim[1] + k], color=OK["grey"], lw=0.6, ls=ls)
            ax.plot(lim, [lim[0] - k, lim[1] - k], color=OK["grey"], lw=0.6, ls=ls)
        for reason, mk, c, lab in [("held-out material", "o", OK["blue"], "unseen alloy"),
                                   ("held-out loading", "^", OK["orange"], "unseen phase angle"),
                                   ("both", "s", OK["red"], "both")]:
            q = d[d.test_reason == reason]
            ax.scatter(q.y_true, q[m], s=9, marker=mk, facecolor="none", edgecolor=c, lw=0.7, label=lab)
        q = point_metrics(d.y_true, d[m])
        ax.text(0.04, 0.96, f"RMSE = {q['RMSE_log']:.3f}\n$R^2$ = {q['R2']:.3f}\n2× band: {q['Factor_of_2 (%)']:.1f}%",
                transform=ax.transAxes, va="top", fontsize=6.5)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_title(NICE[m], pad=2); ax.set_xlabel(r"measured $\log_{10}N_f$")
    axs[0].set_ylabel(r"predicted $\log_{10}N_f$")
    axs[1].legend(loc="lower right", handletextpad=0.1, borderaxespad=0.1, fontsize=6)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    save(fig, "fig3_parity_official")


# ================================================================== Fig. 4: same models, three protocols
def protocol_table():
    rk = pd.read_csv(f"{RESULTS}/protocol_random_kfold_by_repeat.csv")
    bs = pd.read_csv(f"{RESULTS}/benchmark_summary.csv")
    off = {}
    for mode in ("strain", "stress"):
        pr = pd.read_csv(f"{RESULTS}/predictions_official.csv"); pr = pr[pr["mode"] == mode]
        lm = pd.read_csv(f"{RESULTS}/lomo_predictions_{mode}.csv")
        for m in ORDER:
            r = rk[(rk["mode"] == mode) & (rk.model == m)]
            off[(mode, m)] = {
                "random": {k: r[k].mean() for k in ("RMSE_log", "MAE_log", "R2", "Factor_of_1.5 (%)", "Factor_of_2 (%)", "Factor_of_3 (%)")},
                "random_sd": {k: r[k].std() for k in ("RMSE_log", "R2", "Factor_of_2 (%)")},
                "official": point_metrics(pr.y_true, pr[m]),
                "lomo": point_metrics(lm.y_true, lm[m]),
            }
    return off


def fig_protocols(T):
    fig, ax = plt.subplots(figsize=(COL2, 1.6))
    prot = [("random", "Random 5-fold (interpolation)", "////"), ("official", "Official hold-out (unseen alloy + phase)", ""),
            ("lomo", "Leave-one-material-out (34 unseen alloys)", "....")]
    x = np.arange(len(ORDER)); w = 0.27
    for j, (key, lab, hatch) in enumerate(prot):
        v = [T[("strain", m)][key]["Factor_of_2 (%)"] for m in ORDER]
        bars = ax.bar(x + (j - 1) * w, v, w, color=[MCOL[m] for m in ORDER], alpha=[0.45, 0.8, 1.0][j],
                      edgecolor="k", lw=0.4, hatch=hatch, label=lab)
        for b_, val in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, val + 1, f"{val:.0f}", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(x); ax.set_xticklabels([NICE[m].replace(" (", "\n(").replace(" + ", "\n+ ") for m in ORDER], linespacing=0.95)
    ax.set_ylabel("predictions within 2× (%)"); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="white", edgecolor="k", hatch=h, label=l) for _, l, h in prot], ncol=3,
              loc="upper left", fontsize=6.5, handlelength=1.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, "fig4_protocols")


# ================================================================== Fig. 5: few-shot calibration on an unseen alloy
def fig_fewshot():
    fs = pd.read_csv(f"{RESULTS}/protocol_fewshot_lomo.csv")
    fig, axs = plt.subplots(1, 2, figsize=(COL1, 2.3), sharey=False)
    lines = [("Mono_Blend", "retrain", "-", "P", "Mono-Blend, retrain (ours)"),
             ("XGB_Monotonic", "retrain", "-", "o", "Mono-XGB, retrain (ours)"),
             ("PI_MLP", "retrain", "-", "^", "PI-MLP, fine-tune (ours)"),
             ("XGB_Monotonic", "offset", "--", "o", "Mono-XGB, offset (ours)"),
             ("RandomForest", "offset", "--", "s", "Random forest, offset"),
             ("1D_CNN_Raw", "offset", "--", "v", "1D-CNN, offset"),
             ("FatemiSocie_Itoh_Fit", "offset", "--", "D", "Fatemi-Socie, offset")]
    for ax, mode in zip(axs, ("strain", "stress")):
        for m, var, ls, mk, lab in lines:
            z = fs[(fs["mode"] == mode) & (fs.model == m) & (fs.variant == "zero-shot")]
            q = fs[(fs["mode"] == mode) & (fs.model == m) & (fs.variant == var)].sort_values("k_target_tests")
            k = np.r_[0, q.k_target_tests]; y = np.r_[z["Factor_of_2 (%)"].iloc[0], q["Factor_of_2 (%)"]]
            e = np.r_[z["Factor_of_2 (%)_sd"].iloc[0], q["Factor_of_2 (%)_sd"]]
            ax.errorbar(k, y, yerr=e, color=MCOL[m], ls=ls, marker=mk, ms=3.2, lw=0.9, capsize=1.5, elinewidth=0.5, label=lab,
                        mfc=MCOL[m] if var == "retrain" or m != "XGB_Monotonic" else "white", mew=0.8)
        n = int(fs[fs["mode"] == mode].n_alloys.iloc[0])
        ax.set_title(f"{mode}-controlled ({n} alloys)", pad=2)
        ax.set_xticks([0, 1, 3, 5]); ax.set_xlabel("tests of the new alloy, $k$")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("within 2× on its other tests (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=6, columnspacing=0.8, frameon=False)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.29, 1, 1))
    save(fig, "fig5_fewshot")


# ================================================================== Fig. 6: per-alloy conformal coverage (strain LOMO)
def fig_coverage():
    a = pd.read_csv(f"{RESULTS}/conformal_lomo_per_alloy_strain_LOMO_CQR.csv")
    nv = pd.read_csv(f"{RESULTS}/conformal_lomo_per_alloy_strain_Naive_Split_Conformal.csv").set_index("material_name")
    a = a.sort_values("Empirical_Coverage (%)", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(COL2, 1.5))
    x = np.arange(len(a))
    ax.vlines(x, nv.loc[a.material_name, "Empirical_Coverage (%)"], a["Empirical_Coverage (%)"], color=OK["grey"], lw=0.5)
    ax.plot(x, nv.loc[a.material_name, "Empirical_Coverage (%)"], "x", ms=3.5, color=OK["red"], mew=0.8,
            label="random-row calibration (naive)")
    ax.plot(x, a["Empirical_Coverage (%)"], "o", ms=3.2, color=OK["blue"], label="material-grouped CQR (ours)")
    ax.axhline(90, color="k", lw=0.6, ls="--"); ax.text(len(a) - 0.5, 91.5, "90% target", ha="right", fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels(a.material_name, rotation=60, ha="right", fontsize=5.8)
    ax.set_ylabel("coverage on unseen alloy (%)"); ax.set_ylim(0, 105); ax.set_xlim(-0.7, len(a) - 0.3)
    ax.legend(loc="lower left", fontsize=6.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, "fig6_coverage_per_alloy")


# ================================================================== Fig. 7: eps-N envelope for the unseen alloy S460N
def fig_envelope():
    from inference import FatigueEngine
    E = FatigueEngine()
    props = E.presets["strain"]["S460N"]
    df, _ = load_all("strain")
    obs = df[(df.material_name == "S460N")]
    fig, axs = plt.subplots(1, 2, figsize=(COL1, 1.9), sharey=True, sharex=True)
    for ax, (tpl, ratio, ph, c, ttl, lt) in zip(axs, [
            ("Uniaxial", 0.0, 0, OK["blue"], "(a) uniaxial", "uniaxial"),
            ("Out-of-Phase Ellipse", 1.0, 90, OK["red"], r"(b) 90° out-of-phase, $\gamma_a=\varepsilon_a$", None)]):
        sn = E.sn_envelope("strain", props, tpl, (0.0015, 0.012), ratio, ph, n=40, compare=("pimlp",))
        ax.fill_betweenx(sn.axial_amp * 100, 10 ** sn.lo90, 10 ** sn.hi90, color=c, alpha=0.18, lw=0, label="90% interval")
        ax.plot(10 ** sn.log_nf, sn.axial_amp * 100, color=c, lw=1.2, label="PG-Residual (trees)")
        if "log_nf_pimlp" in sn:
            ax.plot(10 ** sn.log_nf_pimlp, sn.axial_amp * 100, color=MCOL["PI_MLP"], lw=1.0, ls="-.", label="PI-MLP (network)")
        ax.plot(10 ** sn.lb95, sn.axial_amp * 100, color="k", lw=0.8, ls="--", label="95% safe life")
        if lt:
            u = obs[obs.loading_type == lt]
            ax.plot(10 ** u.log_nf, u.axial_amp * 100, "o", ms=3.2, mfc="white", mec="k", mew=0.7, label="S460N tests")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(ttl, pad=2); ax.set_xlabel(r"cycles to failure $N_f$")
        ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    axs[0].yaxis.set_major_locator(FixedLocator([0.2, 0.3, 0.5, 1.0]))
    axs[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axs[0].yaxis.set_minor_formatter(NullFormatter())
    axs[0].set_ylabel(r"axial strain amplitude $\varepsilon_a$ (%)")
    axs[0].legend(fontsize=5.6, loc="upper right", handlelength=1.4)
    fig.tight_layout(pad=0.3, w_pad=0.5)
    save(fig, "fig7_envelope_S460N")


# ================================================================== Fig. 8: SHAP feature importance (strain, Mono-XGB)
def fig_shap():
    d = pd.read_csv(f"{RESULTS}/shap_by_loading_type_strain_XGB_Monotonic.csv").set_index("Unnamed: 0")
    imp = d.mean(1).sort_values(ascending=True).tail(10)
    group = {"E": "material", "TS": "material", "YS": "material", "nu": "material", "YS_TS": "material",
             "eq_amp_norm": "strength-normalised", "eq_amp_norm_ts": "strength-normalised", "cp_shear_norm": "strength-normalised",
             "fs_like": "critical plane", "cp_normal_amp": "critical plane", "cp_shear_amp": "critical plane", "cp_normal_max": "critical plane",
             "nonprop": "non-proportionality", "phase_deg": "non-proportionality", "path_len": "non-proportionality",
             "path_len_ratio": "non-proportionality"}
    gc = {"material": OK["grey"], "strength-normalised": OK["blue"], "critical plane": OK["orange"],
          "non-proportionality": OK["green"], "amplitude": OK["purple"]}
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    cols = [gc[group.get(f, "amplitude")] for f in imp.index]
    ax.barh(range(len(imp)), imp.values, color=cols, edgecolor="k", lw=0.3)
    label = {"fs_like": r"Fatemi-Socie term $FS$", "eq_amp_vm": "von Mises amplitude", "YS_TS": r"strength ratio $\sigma_y/\sigma_u$",
             "eq_amp_norm": r"amplitude / yield, $E a_{eq}/\sigma_y$", "eq_amp_norm_ts": r"amplitude / UTS, $E a_{eq}/\sigma_u$",
             "path_len": "path length", "path_len_ratio": "path-length ratio", "phase_deg": "phase angle",
             "cp_normal_max": r"max. normal strain $\varepsilon^{*}_{n,\max}$", "cp_shear_amp": r"critical-plane shear $\gamma_a^{*}$",
             "cp_normal_amp": "critical-plane normal amplitude", "cp_shear_norm": "normalised critical-plane shear",
             "eq_amp_chord": r"equivalent amplitude $a_{eq}$", "nonprop": r"non-proportionality $\lambda$",
             "E": r"elastic modulus $E$", "TS": r"tensile strength $\sigma_u$", "YS": r"yield strength $\sigma_y$",
             "nu": r"Poisson's ratio $\nu$"}
    ax.set_yticks(range(len(imp))); ax.set_yticklabels([label.get(f, f.replace("_", " ")) for f in imp.index], fontsize=6.5)
    ax.set_xlabel(r"mean $|$SHAP$|$ (decades of $N_f$)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=g) for g, c in gc.items()], fontsize=5.8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, "fig8_shap_importance")


def numbers(T):
    """All numbers the LaTeX tables use, dumped once so the paper can be audited against results/."""
    out = {f"{mode}|{m}|{k}": v for (mode, m), d in T.items() for k, v in d.items()}
    fs = pd.read_csv(f"{RESULTS}/protocol_fewshot_lomo.csv")
    out["fewshot"] = fs.round(4).to_dict("records")
    with open(os.path.join(OUT, "paper_numbers.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    which = sys.argv[2:] or ["paths", "parity", "coverage", "envelope", "shap", "protocols", "fewshot"]
    if "paths" in which: fig_paths()
    if "parity" in which: fig_parity()
    if "coverage" in which: fig_coverage()
    if "envelope" in which: fig_envelope()
    if "shap" in which: fig_shap()
    if "protocols" in which:
        T = protocol_table(); fig_protocols(T); numbers(T)
    if "fewshot" in which: fig_fewshot()
