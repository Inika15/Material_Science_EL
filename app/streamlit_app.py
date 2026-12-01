"""Digital Fatigue Lab - interactive demonstrator.   Run:  streamlit run app/streamlit_app.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from inference import FatigueEngine
from mechanics import TEMPLATES, make_path, parse_custom_csv

RES = os.path.join(ROOT, "results")
st.set_page_config(page_title="Digital Fatigue Lab", layout="wide")


@st.cache_resource(show_spinner="Loading models ...")
def engine():
    return FatigueEngine()


def read_res(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


E = engine()
st.title("Digital Fatigue Lab")
st.caption("Physics-guided, uncertainty-aware multiaxial fatigue-life prediction (research demonstrator - not for design certification).")

# ------------------------------------------------------------------ sidebar: material + control mode
with st.sidebar:
    st.header("Material & control mode")
    mode = st.radio("Control mode", ["strain", "stress"], format_func=lambda m: "Strain LCF (primary)" if m == "strain" else "Stress HCF (secondary)")
    names = list(E.presets[mode]) + ["Custom alloy"]
    choice = st.selectbox("Alloy preset (from the dataset)", names)
    base = E.presets[mode].get(choice, {"E": 200.0, "TS": 600.0, "YS": 400.0, "nu": 0.3})
    c1, c2 = st.columns(2)
    props = {"E": c1.number_input("E (GPa)", 10.0, 500.0, float(base["E"])), "TS": c2.number_input("TS (MPa)", 50.0, 3000.0, float(base["TS"])),
             "YS": c1.number_input("YS (MPa)", 30.0, 3000.0, float(base["YS"])), "nu": c2.number_input("nu", 0.2, 0.45, float(base["nu"]))}
    b = E.b[mode]
    if choice in b["train_materials"] or choice == "Custom alloy":
        st.caption("This alloy was in the training data." if choice != "Custom alloy" else "Custom alloy: treated as unseen.")
    else:
        st.success(f"{choice} was NEVER seen in training (held-out alloy).")
    st.divider()
    st.header("Loading path")
    up = st.file_uploader("Custom 241 x 2 CSV (axial, shear)", type="csv")
    template = st.selectbox("Template", TEMPLATES, disabled=up is not None)
    unit = "strain" if mode == "strain" else "MPa"
    a_def, b_def = (0.004, 0.006) if mode == "strain" else (250.0, 150.0)
    fmt = "%.4f" if mode == "strain" else "%.1f"
    a_amp = st.number_input(f"Axial amplitude ({unit})", 0.0, 1.0 if mode == "strain" else 3000.0, a_def, format=fmt)
    b_amp = st.number_input(f"Shear amplitude ({unit})", 0.0, 1.0 if mode == "strain" else 3000.0, b_def, format=fmt)
    phase = st.slider("Phase angle (deg, out-of-phase ellipse)", 0, 180, 90)

if up is not None:
    try:
        path = parse_custom_csv(pd.read_csv(up, header=None))
    except Exception as e:  # noqa
        st.error(f"Could not read the CSV: {e}"); st.stop()
else:
    path = make_path(template, a_amp, b_amp, phase)

t1, t2, t3, t4 = st.tabs(["1 - Life & safe-life predictor", "2 - eps-N / S-N envelope", "3 - Benchmark explorer", "4 - Dataset integrity audit"])

# ------------------------------------------------------------------ tab 1
with t1:
    if np.ptp(path[:, 0]) + np.ptp(path[:, 1]) == 0:
        st.warning("Loading path has zero amplitude."); st.stop()
    r = E.predict(mode, props, path, with_shap=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted life  N_f", f"{r['Nf']:,.0f} cycles", f"log10 = {r['log_nf']:.2f}", delta_color="off")
    m2.metric("90% conformal interval", f"{r['Nf_lo90']:,.0f} - {r['Nf_hi90']:,.0f}", f"x{10 ** (r['hi90'] - r['lo90']):.0f} wide", delta_color="off")
    m3.metric("95% safe design life", f"{r['Nf_safe95']:,.0f} cycles", "one-sided lower bound", delta_color="off")
    if r["out_of_domain"]:
        st.warning("Outside the training range for: " + ", ".join(r["out_of_domain"]) + " - treat the prediction as an extrapolation.")
    st.caption("Intervals have ~90% (lower bound ~95%) coverage *on average over unseen alloys* in leave-one-material-out testing. "
               "That is a marginal guarantee, not a guarantee for this particular alloy. See tab 3 for the audit.")
    a, bcol = st.columns(2)
    with a:
        fig = go.Figure(go.Scatter(x=path[:, 0], y=path[:, 1], mode="lines+markers", marker=dict(size=3, color=np.arange(len(path)), colorscale="Viridis"),
                                   line=dict(width=1)))
        fig.update_layout(title="Cyclic loading trajectory (one cycle, colour = time)", xaxis_title=f"axial {unit}", yaxis_title=f"shear {unit}",
                          height=380, yaxis_scaleanchor=None)
        st.plotly_chart(fig, use_container_width=True)
    with bcol:
        th, s_amp = r["theta"], r["shear_amp"]
        fig = go.Figure(go.Barpolar(r=s_amp, theta=th, width=2, marker=dict(color=s_amp, colorscale="Turbo"), name="shear amp"))
        fig.add_trace(go.Scatterpolar(r=[0, s_amp.max() * 1.05], theta=[r["theta_star"]] * 2, mode="lines", line=dict(color="red", width=3), name="theta*"))
        fig.update_layout(title=f"Critical-plane rose: failure plane theta* = {r['theta_star']:.0f} deg", height=380,
                          polar=dict(sector=[0, 180], angularaxis=dict(direction="counterclockwise")), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Why this prediction? (SHAP of the learned correction)")
    st.caption(f"Physics anchor ({b['baseline']}) predicts log10 N_f = {r['physics_log_nf']:.2f}; the monotone XGBoost residual adds the corrections below.")
    ex = shap.Explanation(values=r["shap"], base_values=r["shap_base"], data=r["X"].iloc[0].to_numpy(), feature_names=list(r["X"].columns))
    fig = plt.figure(); shap.plots.waterfall(ex, max_display=10, show=False); st.pyplot(fig, bbox_inches="tight"); plt.close("all")
    with st.expander("All 25-26 engineered features for this path"):
        st.dataframe(r["X"].T.rename(columns={0: "value"}))

# ------------------------------------------------------------------ tab 2
with t2:
    st.markdown("Sweeps the axial amplitude over 30 points with the shear/axial ratio and phase of the current path template.")
    lo_d, hi_d = (0.001, 0.02) if mode == "strain" else (150.0, 700.0)
    c1, c2, c3 = st.columns(3)
    a_lo = c1.number_input("Amplitude from", 0.0, 3000.0, lo_d, format=fmt, key="alo")
    a_hi = c2.number_input("Amplitude to", 0.0, 3000.0, hi_d, format=fmt, key="ahi")
    ratio = c3.number_input("shear / axial ratio", 0.0, 20.0, float(b_amp / a_amp) if a_amp > 0 else 0.0)
    tpl = template if up is None else "In-Phase Proportional"
    if tpl == "Pure Torsion":
        st.info("Pure torsion has no axial component: sweeping the shear amplitude instead via ratio 1.")
    if a_lo > 0 and a_hi > a_lo:
        import time
        t0 = time.perf_counter(); sn = E.sn_envelope(mode, props, tpl, (a_lo, a_hi), ratio, phase); dt = time.perf_counter() - t0
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=10 ** sn.lo90, y=sn.axial_amp, mode="lines", line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=10 ** sn.hi90, y=sn.axial_amp, mode="lines", fill="tonextx", line=dict(width=0), name="90% conformal band",
                                 fillcolor="rgba(70,130,180,0.3)"))
        fig.add_trace(go.Scatter(x=10 ** sn.lb95, y=sn.axial_amp, mode="lines", line=dict(color="crimson", dash="dash"), name="95% safe life"))
        fig.add_trace(go.Scatter(x=10 ** sn.log_nf, y=sn.axial_amp, mode="lines", line=dict(color="black", width=3), name="prediction"))
        fig.update_layout(xaxis=dict(type="log", title="cycles to failure N_f"), yaxis=dict(type="log", title=f"axial amplitude ({unit})"),
                          title=("eps-N" if mode == "strain" else "S-N") + f" curve and safe-life envelope  ({dt * 1000:.0f} ms)", height=520)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("The prediction (physics anchor + monotone residual) and the band (monotone quantile models + conformal correction) "
                   "are separate models; the point can sit near the band edge. The fixed-mean monotonicity guarantee holds when the path has no mean load.")
    else:
        st.warning("Choose 0 < from < to.")

# ------------------------------------------------------------------ tab 3
with t3:
    bs, pr = read_res("benchmark_summary.csv"), read_res("predictions_official.csv")
    if bs is None:
        st.info("Run `python experiments/run_all.py` first to create results/.")
    else:
        st.subheader("Official double hold-out: unseen alloy + unseen phase angles")
        piv = bs[bs.slice.isin(["all_test", "held-out material", "held-out loading"]) & (bs["mode"] == mode)] \
            .pivot(index="model", columns="slice", values="Factor_of_2 (%)").round(1)
        st.dataframe(piv)
        models = [c for c in pr.columns if c not in ("load", "material_name", "loading_type", "test_reason", "y_true", "mode")]
        pick = st.multiselect("Models", models, default=[m for m in ["FatemiSocie_Itoh_Fit", "1D_CNN_Raw", "PG_Residual_XGB"] if m in models])
        d = pr[pr["mode"] == mode]
        fig = go.Figure()
        lim = [d.y_true.min() - .3, d.y_true.max() + .3]
        for k, c in [(0, "grey"), (np.log10(2), "grey"), (-np.log10(2), "grey")]:
            fig.add_trace(go.Scatter(x=lim, y=[lim[0] + k, lim[1] + k], mode="lines", line=dict(color=c, dash="solid" if k == 0 else "dot"), showlegend=False))
        for m in pick:
            fig.add_trace(go.Scatter(x=d.y_true, y=d[m], mode="markers", name=m, text=d.material_name + " | " + d.loading_type))
        fig.update_layout(xaxis_title="measured log10 N_f", yaxis_title="predicted log10 N_f", height=520, title="Held-out tests (dotted = factor-of-2 band)")
        st.plotly_chart(fig, use_container_width=True)
        lm = read_res(f"lomo_{mode}_predictions.csv") if False else read_res(f"lomo_predictions_{mode}.csv")
        if lm is not None:
            st.subheader(f"Leave-one-material-out over all {lm.material_name.nunique()} alloys ({mode}-controlled)")
            pick2 = st.multiselect("LOMO models", [c for c in lm.columns if c not in ("load", "material_name", "loading_type", "family", "y_true")],
                                   default=["FatemiSocie_Itoh_Fit", "1D_CNN_Raw", "PG_Residual_XGB"], key="lomo")
            fig = go.Figure()
            lim = [lm.y_true.min() - .3, lm.y_true.max() + .3]
            for k in (0, np.log10(2), -np.log10(2)):
                fig.add_trace(go.Scatter(x=lim, y=[lim[0] + k, lim[1] + k], mode="lines", line=dict(color="grey", dash="solid" if k == 0 else "dot"), showlegend=False))
            for m in pick2:
                fig.add_trace(go.Scatter(x=lm.y_true, y=lm[m], mode="markers", name=m, marker=dict(size=4), text=lm.material_name + " | " + lm.family))
            fig.update_layout(xaxis_title="measured log10 N_f", yaxis_title="predicted (alloy unseen)", height=520)
            st.plotly_chart(fig, use_container_width=True)
        ca = read_res("conformal_coverage_audit.csv")
        if ca is not None:
            st.subheader("Conformal coverage audit (target 90%)")
            st.dataframe(ca[(ca["mode"] == mode) & ca.slice.isin(["all_test", "held-out material", "LOMO pooled (all alloys)"])]
                         [["scope", "method", "slice", "n", "Empirical_Coverage (%)", "Mean_Interval_Width_log", "Median_Life_Ratio", "Lower_Bound_Safety_Rate (%)"]].round(2))

# ------------------------------------------------------------------ tab 4
with t4:
    log = read_res("../processed/data_cleaning_log.csv") if False else pd.read_csv(os.path.join(ROOT, "processed", "data_cleaning_log.csv"))
    st.subheader(f"{len(log)} files corrected or dropped in the Materials Cloud release")
    fx = st.multiselect("Fix type", sorted(log.fix.unique()), default=sorted(log.fix.unique()))
    st.dataframe(log[log.fix.isin(fx)], use_container_width=True)
    mag = read_res("data_audit_corruption_magnitude.csv")
    if mag is not None:
        st.write("Measured size of the corruption (recreated by inverting each fix):")
        st.dataframe(mag.groupby(["mode", "fix"]).agg(files=("load", "size"), amplitude_inflation=("eq_amp_chord_dirty/clean", "mean")).round(3))
    for n, cap in [("cleaning_ablation_pooled.csv", "Effect on model accuracy (leave-one-alloy-out on the affected alloys)")]:
        d = read_res(n)
        if d is not None:
            st.write(cap); st.dataframe(d.round(3))
