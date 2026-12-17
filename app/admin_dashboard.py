"""Digital Fatigue Lab — Admin Dashboard.
Working admin UI with the flat retro-modern aesthetic (muted earthy palette).
Run:  streamlit run app/admin_dashboard.py

Functionality matches app/streamlit_app.py; only the look changes.
"""
import html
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

from inference import POINT_MODELS, FatigueEngine
from mechanics import TEMPLATES, make_path, parse_custom_csv

RES = os.path.join(ROOT, "results")

st.set_page_config(page_title="Admin — Digital Fatigue Lab", page_icon="▋", layout="wide")

# ============================================================================
# DESIGN TOKENS — Flat retro-modern, muted earthy palette
# ============================================================================
INK = "#333333"
MUTED = "#8a8f8e"
BG = "#f6f1f0"
SIDEBAR = "#3e4442"
SIDEBAR_DIV = "#525a58"
SIDEBAR_TXT = "#e8e3e2"
SAGE = "#a8c0c0"
TERRACOTTA = "#a64632"
DUSTYTEAL = "#5a9696"
OLIVE = "#b9cc55"
PLUM = "#725c82"
CHARCOAL = "#3a3d3c"
INACTIVE = "#d5dbdb"

CSS = (
    "<style>"
    "@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700&family=Source+Code+Pro:wght@400;500&display=swap');"
    ":root{"
    "--ink:" + INK + "; --muted:" + MUTED + "; --bg:" + BG + "; --sidebar:" + SIDEBAR + ";"
    "--sidebar-div:" + SIDEBAR_DIV + "; --sidebar-txt:" + SIDEBAR_TXT + "; --sage:" + SAGE + ";"
    "--terracotta:" + TERRACOTTA + "; --dustyteal:" + DUSTYTEAL + "; --olive:" + OLIVE + ";"
    "--plum:" + PLUM + "; --charcoal:" + CHARCOAL + "; --inactive:" + INACTIVE + ";"
    "}"
    "html, body, [data-testid=\"stAppViewContainer\"], [data-testid=\"stMainBlockContainer\"] {"
    "  background: var(--bg) !important; color: var(--ink) !important;"
    "  font-family: 'Montserrat', system-ui, sans-serif !important; font-size: 14px;"
    "}"
    "[data-testid=\"stHeader\"] { background: transparent; border-bottom: 1px solid var(--sidebar-div); height: 48px; }"
    "[data-testid=\"stToolbar\"] { visibility: hidden; height: 0; }"
    "[data-testid=\"stDecoration\"] { visibility: hidden; height: 0; }"
    "#MainMenu { visibility: hidden; } footer { visibility: hidden; }"
    "[data-testid=\"stSidebarNav\"] { display: none; }"
    "[data-testid=\"stSidebar\"] {"
    "  background: var(--sidebar) !important; color: var(--sidebar-txt) !important;"
    "  border-right: 1px solid var(--sidebar-div); width: 260px !important; padding-top: 0;"
    "}"
    "[data-testid=\"stSidebar\"] * { color: var(--sidebar-txt) !important; font-family: 'Montserrat', sans-serif !important; }"
    "[data-testid=\"stSidebar\"] h1,[data-testid=\"stSidebar\"] h2,[data-testid=\"stSidebar\"] h3,"
    "[data-testid=\"stSidebar\"] h4,[data-testid=\"stSidebar\"] p,[data-testid=\"stSidebar\"] span,"
    "[data-testid=\"stSidebar\"] label { color: var(--sidebar-txt) !important; }"
    ".sb-brand { padding: 20px 18px 14px; border-bottom: 1px solid var(--sidebar-div); }"
    ".sb-label { font-size: 10px; letter-spacing: 0.18em; text-transform: uppercase; font-weight: 700; opacity: 0.8; margin-bottom: 16px; display: block; }"
    ".sb-user { padding: 0 18px 16px; border-bottom: 1px solid var(--sidebar-div); }"
    ".avatar { width: 44px; height: 44px; border-radius: 50%; background: var(--sidebar-div); display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 16px; color: var(--sidebar-txt); margin-bottom: 10px; }"
    ".sb-name { font-size: 13px; font-weight: 700; line-height: 1.2; display: block; margin-bottom: 3px; }"
    ".sb-role { font-size: 10px; opacity: 0.6; display: block; }"
    ".sb-nav-section { font-size: 9px; letter-spacing: 0.2em; text-transform: uppercase; font-weight: 700; opacity: 0.5; padding: 14px 18px 8px; border-bottom: 1px solid var(--sidebar-div); }"
    ".sb-nav-item { display: flex; align-items: center; padding: 12px 18px; border-bottom: 1px solid var(--sidebar-div); font-size: 13px; font-weight: 400; cursor: pointer; }"
    ".sb-nav-item .icon { width: 16px; height: 16px; border-radius: 50%; background: var(--sidebar-div); display: flex; align-items: center; justify-content: center; font-size: 9px; color: var(--sidebar-txt); margin-right: 14px; flex-shrink: 0; }"
    ".sb-nav-item .chevron { margin-left: auto; font-size: 11px; opacity: 0.5; }"
    ".sb-nav-item.active { background: #4a5250; color: #fff; }"
    ".sb-nav-item.active .icon { background: #fff; color: var(--sidebar); }"
    ".main-wrap { padding: 24px 32px; max-width: none; }"
    ".page-title { font-size: 19px; font-weight: 700; letter-spacing: -0.01em; color: var(--ink); margin: 0 0 4px; }"
    ".page-sub { font-size: 12px; color: var(--muted); margin-bottom: 26px; font-weight: 400; }"
    ".section-kicker { font-size: 9px; letter-spacing: 0.2em; text-transform: uppercase; font-weight: 700; color: var(--ink); opacity: 0.6; margin: 0 0 8px; }"
    ".kpi-row { display: flex; gap: 12px; margin-bottom: 30px; }"
    ".kpi-card { flex: 1; background: var(--sage); border-radius: 0; padding: 16px 18px; border: none; box-shadow: none; }"
    ".kpi-label { font-size: 10px; letter-spacing: 0.14em; text-transform: uppercase; font-weight: 600; color: var(--ink); text-align: center; margin-bottom: 5px; }"
    ".kpi-value { font-family: 'Source Code Pro', monospace; font-size: 26px; font-weight: 700; color: var(--ink); text-align: center; line-height: 1.1; margin-bottom: 2px; }"
    ".kpi-sub { font-size: 9.5px; color: var(--ink); text-align: center; opacity: 0.75; font-weight: 400; }"
    ".panel { background: var(--bg); border: 1px solid var(--sidebar-div); border-radius: 0; box-shadow: none; margin-bottom: 18px; display: flex; flex-direction: column; }"
    ".panel-head { background: var(--sage); color: var(--ink); padding: 11px 16px; display: flex; align-items: center; justify-content: space-between; border-radius: 0; border-bottom: 1px solid var(--sidebar-div); }"
    ".panel-head .title { font-size: 13px; font-weight: 700; letter-spacing: 0.04em; }"
    ".panel-util { display: flex; gap: 10px; }"
    ".panel-util .icon { width: 15px; height: 15px; background: var(--ink); display: flex; align-items: center; justify-content: center; font-size: 9px; color: #fff; cursor: pointer; line-height: 1; }"
    ".panel-body { flex: 1; background: var(--bg); padding: 18px; overflow: auto; border-radius: 0; }"
    "[data-testid=\"stTabs\"] [data-baseweb=\"tab-list\"] { gap: 0; border-bottom: 1px solid var(--sidebar-div); background: transparent; }"
    "[data-testid=\"stTabs\"] button[data-baseweb=\"tab\"] { font-family: 'Montserrat', sans-serif; text-transform: uppercase; letter-spacing: 0.12em; font-size: 11px; font-weight: 600; color: var(--muted); padding: 12px 16px; border-radius: 0 !important; background: transparent; border: none; border-bottom: 2px solid transparent; }"
    "[data-testid=\"stTabs\"] button[data-baseweb=\"tab\"][aria-selected=\"true\"] { color: var(--ink); border-bottom: 2px solid var(--ink); }"
    "[data-testid=\"stTabs\"] [data-baseweb=\"tab-highlight\"] { display: none; }"
    "[data-testid=\"stDataFrame\"],[data-testid=\"stPlotlyChart\"],[data-testid=\"stImage\"] { border: 1px solid var(--sidebar-div); border-radius: 0; background: #fff; }"
    "[data-testid=\"stExpander\"] details { border: 1px solid var(--sidebar-div); border-radius: 0; background: #fff; }"
    "[data-testid=\"stExpander\"] summary { font-weight: 600; color: var(--ink); font-family: 'Montserrat', sans-serif; }"
    "[data-testid=\"stBaseButton-primary\"],[data-testid=\"stBaseButton-secondary\"] { border-radius: 0 !important; font-family: 'Montserrat', sans-serif !important; font-weight: 600 !important; border: 1px solid var(--sidebar-div) !important; background: #fff !important; color: var(--ink) !important; }"
    "[data-testid=\"stBaseButton-primary\"]:hover,[data-testid=\"stBaseButton-secondary\"]:hover { border-color: var(--terracotta) !important; }"
    ".stSelectbox,[data-baseweb=\"select\"] > div { border-radius: 0 !important; }"
    ".stRadio label,[data-testid=\"stRadio\"] label { font-family: 'Montserrat', sans-serif; font-size: 13px; color: var(--ink); }"
    ".muted-txt { color: var(--muted); font-size: 11px; }"
    ".chart-note { font-size: 11px; color: var(--muted); margin: 4px 0 12px; line-height: 1.5; }"
    "</style>"
)
st.markdown(CSS, unsafe_allow_html=True)


def esc(t):
    return html.escape(str(t))


def fmt_n(x):
    return f"{x:,.0f}" if x < 1e9 else f"{x:.2e}"


def kpi_card(label, value, unit_txt="", sub=""):
    parts = [
        '<div class="kpi-card">',
        '<div class="kpi-label">' + esc(label) + "</div>",
        '<div class="kpi-value">' + esc(value) + "</div>",
    ]
    if unit_txt:
        parts.append('<div class="kpi-sub">' + esc(unit_txt) + "</div>")
    if sub:
        parts.append('<div class="kpi-sub">' + esc(sub) + "</div>")
    parts.append("</div>")
    return "".join(parts)


def panel(title, body_html, util=True):
    util_html = ""
    if util:
        util_html = (
            '<div class="panel-util">'
            '<div class="icon">−</div>'
            '<div class="icon">⚙</div>'
            '<div class="icon">×</div>'
            "</div>"
        )
    return (
        '<div class="panel">'
        '<div class="panel-head"><div class="title">' + esc(title) + "</div>" + util_html + "</div>"
        '<div class="panel-body">' + body_html + "</div>"
        "</div>"
    )


# --------------------------------------------------------------------------- engine + data
@st.cache_resource(show_spinner="Loading models ...")
def engine():
    return FatigueEngine()


def read_res(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


E = engine()
if not E.b:
    st.error("No trained models found in `models/`. Run `python experiments/run_all.py --stages benchmark` first.")
    st.stop()

# --------------------------------------------------------------------------- sidebar controls
with st.sidebar:
    st.markdown(
        '<div class="sb-brand"><span class="sb-label">ADMIN PANEL</span></div>', unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sb-user">'
        '<div class="avatar">A</div>'
        '<span class="sb-name">Admin Operator</span>'
        '<span class="sb-role">Fatigue Lab — System Admin</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sb-nav-section">Overview</div>', unsafe_allow_html=True)

    if "admin_nav" not in st.session_state:
        st.session_state.admin_nav = "Dashboard"

    def _set_nav(name):
        st.session_state.admin_nav = name

    nav_groups = [
        ("Overview", [("1", "Dashboard"), ("2", "Test Runs"), ("3", "Materials"), ("4", "Models")]),
        ("System", [("5", "Data Integrity"), ("6", "Settings"), ("7", "Logs")]),
    ]

    for _group, items in nav_groups:
        for num, label in items:
            active = st.session_state.admin_nav == label
            cls = "sb-nav-item active" if active else "sb-nav-item"
            st.markdown(
                '<div class="' + cls + '">'
                '<div class="icon">' + esc(num) + "</div>"
                '<span>' + esc(label) + "</span>"
                '<span class="chevron">›</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            if st.button(label, key="nav_" + label, use_container_width=True):
                _set_nav(label)

    st.divider()
    st.markdown('<div class="sb-nav-section">Controls</div>', unsafe_allow_html=True)

    mode = st.radio("Control mode", ["strain", "stress"], horizontal=True,
                    format_func=lambda m: "Strain LCF (primary)" if m == "strain" else "Stress HCF (secondary)")
    names = list(E.presets[mode]) + ["Custom alloy"]
    choice = st.selectbox("Alloy preset", names)
    base = E.presets[mode].get(choice, {"E": 200.0, "TS": 600.0, "YS": 400.0, "nu": 0.3})
    c1, c2 = st.columns(2)
    props = {
        "E": c1.number_input("E (GPa)", 10.0, 500.0, float(base["E"])),
        "TS": c2.number_input("TS (MPa)", 50.0, 3000.0, float(base["TS"])),
        "YS": c1.number_input("YS (MPa)", 30.0, 3000.0, float(base["YS"])),
        "nu": c2.number_input("nu", 0.2, 0.45, float(base["nu"])),
    }
    unseen = not (choice in E.b[mode]["train_materials"] or choice == "Custom alloy")
    if choice == "Custom alloy":
        st.caption("Custom alloy: treated as unseen.")
    elif unseen:
        st.caption(choice + " was never seen in training.")
    else:
        st.caption(choice + " was in the training data.")

    st.divider()
    up = st.file_uploader("Custom 241 x 2 CSV (axial, shear)", type="csv",
                          help="Two numeric columns, no header: axial then shear. Overrides template.")
    template = st.selectbox("Template", TEMPLATES, disabled=up is not None)
    unit = "strain" if mode == "strain" else "MPa"
    a_def, b_def = (0.004, 0.006) if mode == "strain" else (250.0, 150.0)
    fmt = "%.4f" if mode == "strain" else "%.1f"
    a_amp = st.number_input(f"Axial amplitude ({unit})", 0.0, 1.0 if mode == "strain" else 3000.0, a_def, format=fmt)
    b_amp = st.number_input(f"Shear amplitude ({unit})", 0.0, 1.0 if mode == "strain" else 3000.0, b_def, format=fmt)
    phase = st.slider("Phase angle (deg)", 0, 180, 90)

    st.divider()
    avail = E.available_models(mode)
    model = st.radio("Point model", avail, format_func=lambda k: POINT_MODELS[k])
    if len(avail) == 1:
        st.caption("PI-MLP not trained yet: run `python experiments/run_all.py --stages pimlp`.")

# --------------------------------------------------------------------------- compute
if up is not None:
    try:
        path = parse_custom_csv(pd.read_csv(up, header=None))
    except Exception as e:  # noqa
        st.error("Could not read the CSV: " + str(e)); st.stop()
else:
    path = make_path(template, a_amp, b_amp, phase)

zero_amp = np.ptp(path[:, 0]) + np.ptp(path[:, 1]) == 0
r = None if zero_amp else E.predict(mode, props, path, with_shap=True, model=model)

# --------------------------------------------------------------------------- shell
st.markdown('<div class="main-wrap">', unsafe_allow_html=True)
st.markdown('<div class="page-title">' + esc(st.session_state.admin_nav) + "</div>", unsafe_allow_html=True)
st.markdown(
    '<div class="page-sub">Digital Fatigue Lab · Material testing and prediction overview</div>',
    unsafe_allow_html=True,
)

# KPI row — only on Dashboard view
if st.session_state.admin_nav == "Dashboard":
    kpis = []
    if r is not None:
        kpis = [
            ("Predicted N<sub>f</sub>", fmt_n(r["Nf"]), "cycles", "log₁₀ N<sub>f</sub> = " + f"{r['log_nf']:.2f}"),
            ("90% interval", fmt_n(r["Nf_lo90"]) + " – " + fmt_n(r["Nf_hi90"]), "cycles", "x" + f"{10 ** (r['hi90'] - r['lo90']):.0f}" + " wide"),
            ("95% safe life", fmt_n(r["Nf_safe95"]), "cycles", "one-sided lower bound"),
            ("Failure plane", f"{r['theta_star']:.0f}°", "critical plane", "θ* from critical-plane rose"),
            ("Physics anchor", "log₁₀ " + f"{r['physics_log_nf']:.2f}", "", str(E.b[mode]["baseline"])),
            ("Out-of-domain", str(len(r["out_of_domain"])), "flags", ", ".join(r["out_of_domain"]) or "none"),
        ]
    else:
        kpis = [
            ("Predicted N<sub>f</sub>", "—", "cycles", ""),
            ("90% interval", "—", "cycles", ""),
            ("95% safe life", "—", "cycles", ""),
            ("Failure plane", "—", "", ""),
            ("Physics anchor", "—", "", ""),
            ("Out-of-domain", "0", "flags", ""),
        ]
    kpi_html = '<div class="kpi-row">' + "".join(kpi_card(*k) for k in kpis) + "</div>"
    st.markdown(kpi_html, unsafe_allow_html=True)

# Live readout + main tabs (Dashboard only)
if st.session_state.admin_nav == "Dashboard":
    t1, t2, t3, t4 = st.tabs([
        "01 · Life & safe-life predictor",
        "02 · ε-N / S-N envelope",
        "03 · Benchmark explorer",
        "04 · Dataset integrity audit",
    ])

    # ------------------------------ tab 1: predictor
    with t1:
        if r is None:
            st.markdown(
                panel(
                    "Live readout · predicted life",
                    '<div class="muted-txt">Loading path has zero amplitude. Increase axial or shear amplitude.</div>',
                ),
                unsafe_allow_html=True,
            )
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(
                    panel(
                        "Predicted life N<sub>f</sub>",
                        '<div class="kpi-value">' + fmt_n(r["Nf"]) + "</div>"
                        '<div class="muted-txt">log₁₀ N<sub>f</sub> = ' + f"{r['log_nf']:.2f}" + "</div>"
                        '<div class="muted-txt">Most likely number of cycles until a crack forms and the specimen fails.</div>',
                    ),
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    panel(
                        "90% conformal interval",
                        '<div class="kpi-value">' + fmt_n(r["Nf_lo90"]) + " – " + fmt_n(r["Nf_hi90"]) + "</div>"
                        '<div class="muted-txt">x' + f"{10 ** (r['hi90'] - r['lo90']):.0f}" + " wide</div>"
                        '<div class="muted-txt">Range that holds the true life about 9 times in 10 for an unseen alloy.</div>',
                    ),
                    unsafe_allow_html=True,
                )
            with c3:
                st.markdown(
                    panel(
                        "95% safe design life",
                        '<div class="kpi-value">' + fmt_n(r["Nf_safe95"]) + "</div>"
                        '<div class="muted-txt">one-sided lower bound</div>'
                        '<div class="muted-txt">Conservative life: about 95% of real tests last at least this long.</div>',
                    ),
                    unsafe_allow_html=True,
                )

            if "pimlp_log_nf" in r:
                lo_s, hi_s = r["slope_band"]
                in_band = lo_s <= r["pimlp_slope"] <= hi_s
                st.markdown('<div class="section-kicker">Model cross-check</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="muted-txt">The same path through the two physics-constrained models. Close agreement is reassuring; '
                    'a gap of more than ~0.3 decades means the alloy or path is hard to predict.</div>',
                    unsafe_allow_html=True,
                )
                k1, k2, k3 = st.columns(3)
                with k1:
                    st.markdown(
                        panel(
                            "PG-Residual (trees)",
                            '<div class="kpi-value">' + fmt_n(10 ** r["pg_log_nf"]) + "</div>"
                            '<div class="muted-txt">log₁₀ = ' + f"{r['pg_log_nf']:.2f}" + "</div>"
                            '<div class="muted-txt">Physics anchor plus a monotone XGBoost correction.</div>',
                        ),
                        unsafe_allow_html=True,
                    )
                with k2:
                    st.markdown(
                        panel(
                            "PI-MLP (network)",
                            '<div class="kpi-value">' + fmt_n(10 ** r["pimlp_log_nf"]) + "</div>"
                            '<div class="muted-txt">log₁₀ = ' + f"{r['pimlp_log_nf']:.2f}" + "</div>"
                            '<div class="muted-txt">Monotone-by-construction network with a slope penalty.</div>',
                        ),
                        unsafe_allow_html=True,
                    )
                with k3:
                    st.markdown(
                        panel(
                            "Local life-load slope",
                            '<div class="kpi-value">' + f"{r['pimlp_slope']:.2f}" + "</div>"
                            '<div class="muted-txt">physical band ' + f"{lo_s:g}" + " to " + f"{hi_s:g}" + "</div>"
                            '<div class="muted-txt">' + ("Inside the physical band." if in_band else "Outside the band: treat with caution.") + "</div>",
                        ),
                        unsafe_allow_html=True,
                    )

            if r["out_of_domain"]:
                st.warning("Outside the training range for: " + ", ".join(r["out_of_domain"]) + " — treat the prediction as an extrapolation.")

            st.markdown('<div class="section-kicker">Loading path & critical plane</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="muted-txt">Left: the path traced in one cycle. Right: shear amplitude on every candidate plane; '
                'the highlighted spoke is the predicted failure plane.</div>',
                unsafe_allow_html=True,
            )
            a, bcol = st.columns(2)
            with a:
                fig = go.Figure(go.Scatter(
                    x=path[:, 0], y=path[:, 1], mode="lines",
                    line=dict(width=2, color=TERRACOTTA),
                    hovertemplate="axial %{x:.4g}<br>shear %{y:.4g}<extra></extra>"))
                fig.update_layout(
                    title="Cyclic loading trajectory (one cycle)", xaxis_title="axial " + unit, yaxis_title="shear " + unit,
                    height=360, margin=dict(l=10, r=10, t=30, b=8),
                    plot_bgcolor="#fff", paper_bgcolor="#fff",
                    font=dict(family="Montserrat", size=11, color=INK),
                    xaxis=dict(gridcolor=INACTIVE, linecolor=CHARCOAL, tickcolor=MUTED, zeroline=False),
                    yaxis=dict(gridcolor=INACTIVE, linecolor=CHARCOAL, tickcolor=MUTED, zeroline=False),
                )
                st.plotly_chart(fig, width="stretch", theme=None)
            with bcol:
                th, s_amp = r["theta"], r["shear_amp"]
                fig = go.Figure(go.Barpolar(r=s_amp, theta=th, width=2,
                    marker=dict(color=s_amp, colorscale=[[0, DUSTYTEAL], [0.5, OLIVE], [1, PLUM]], line=dict(width=0)),
                    name="shear amp"))
                fig.add_trace(go.Scatterpolar(
                    r=[0, s_amp.max() * 1.05], theta=[r["theta_star"]] * 2, mode="lines",
                    line=dict(color=TERRACOTTA, width=3), name="theta*"))
                fig.update_layout(
                    title="Critical-plane rose: failure plane θ* = " + f"{r['theta_star']:.0f}°", height=360, margin=dict(l=10, r=10, t=30, b=8),
                    polar=dict(sector=[0, 180], angularaxis=dict(direction="counterclockwise"),
                               radialaxis=dict(gridcolor=INACTIVE, linecolor=CHARCOAL, tickcolor=MUTED),
                               angularaxis_gridcolor=INACTIVE),
                    showlegend=False,
                    plot_bgcolor="#fff", paper_bgcolor="#fff",
                    font=dict(family="Montserrat", size=11, color=INK),
                )
                st.plotly_chart(fig, width="stretch", theme=None)

            st.markdown('<div class="section-kicker">Why this prediction?</div>', unsafe_allow_html=True)
            b = E.b[mode]
            st.markdown(
                '<div class="muted-txt">Physics anchor (' + esc(str(b["baseline"])) + ') predicts log₁₀ N<sub>f</sub> = '
                + f"{r['physics_log_nf']:.2f}" + '; the monotone XGBoost residual adds the corrections below. '
                'Red bars push the life up, blue bars push it down.</div>',
                unsafe_allow_html=True,
            )
            ex = shap.Explanation(
                values=r["shap"], base_values=r["shap_base"],
                data=r["X"].iloc[0].to_numpy(), feature_names=list(r["X"].columns),
            )
            with plt.rc_context({}):
                fig = plt.figure(figsize=(6, 3.2))
                shap.plots.waterfall(ex, max_display=10, show=False)
                for t in plt.gcf().findobj(matplotlib.text.Text):
                    t.set_color(INK)
                st.pyplot(fig, clear_figure=True)
            with st.expander("All engineered features for this path"):
                st.dataframe(r["X"].T.rename(columns={0: "value"}), width="stretch", hide_index=False)

    # ------------------------------ tab 2: envelope
    with t2:
        st.markdown('<div class="section-kicker">ε-N / S-N curve and safe-life envelope</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="muted-txt">Sweeps the axial amplitude over 30 points with the shear/axial ratio and phase of the current path template.</div>',
            unsafe_allow_html=True,
        )
        lo_d, hi_d = (0.001, 0.02) if mode == "strain" else (150.0, 700.0)
        c1, c2, c3 = st.columns(3)
        a_lo = c1.number_input("Amplitude from", 0.0, 3000.0, lo_d, format=fmt, key="ad_alo")
        a_hi = c2.number_input("Amplitude to", 0.0, 3000.0, hi_d, format=fmt, key="ad_ahi")
        ratio = c3.number_input("shear / axial ratio", 0.0, 20.0, float(b_amp / a_amp) if a_amp > 0 else 0.0, key="ad_ratio")
        if a_lo > 0 and a_hi > a_lo:
            sn = E.sn_envelope(mode, props, template, (a_lo, a_hi), ratio, phase, model=model)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=10 ** sn.lo90, y=sn.axial_amp, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=10 ** sn.hi90, y=sn.axial_amp, mode="lines", fill="tonextx", line=dict(width=0),
                                     name="90% band", fillcolor="rgba(168,192,192,0.2)"))
            fig.add_trace(go.Scatter(x=10 ** sn.lb95, y=sn.axial_amp, mode="lines", line=dict(color=TERRACOTTA, dash="dash", width=2), name="95% safe life"))
            fig.add_trace(go.Scatter(x=10 ** sn.log_nf, y=sn.axial_amp, mode="lines", line=dict(color=INK, width=3), name="Prediction"))
            fig.update_layout(
                xaxis=dict(type="log", title="cycles to failure N<sub>f</sub>", gridcolor=INACTIVE, linecolor=CHARCOAL, tickcolor=MUTED),
                yaxis=dict(type="log", title="axial amplitude (" + unit + ")", gridcolor=INACTIVE, linecolor=CHARCOAL, tickcolor=MUTED),
                height=520, margin=dict(l=10, r=10, t=8, b=8),
                plot_bgcolor="#fff", paper_bgcolor="#fff",
                font=dict(family="Montserrat", size=11, color=INK),
                legend=dict(x=0.99, xanchor="right", y=0.99, bgcolor="rgba(255,255,255,.7)", bordercolor=INACTIVE, borderwidth=1),
            )
            st.plotly_chart(fig, width="stretch", theme=None)
            st.download_button(
                "Download envelope data",
                sn.assign(Nf=10 ** sn.log_nf, Nf_lo90=10 ** sn.lo90, Nf_hi90=10 ** sn.hi90,
                          Nf_safe95=10 ** sn.lb95).to_csv(index=False).encode(),
                file_name=f"{'eN' if mode == 'strain' else 'SN'}_envelope.csv", mime="text/csv",
            )
        else:
            st.info("Choose 0 < from < to.")

    # ------------------------------ tab 3: benchmark explorer
    with t3:
        bs, pr = read_res("benchmark_summary.csv"), read_res("predictions_official.csv")
        st.markdown('<div class="section-kicker">Official double hold-out: unseen alloy + unseen phase angles</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="muted-txt">Factor-of-2 (%) = share of tests predicted within a factor of 2 of the measured life. Higher is better.</div>',
            unsafe_allow_html=True,
        )
        if bs is None:
            st.info("Run `python experiments/run_all.py` first to create results/.")
        else:
            piv = bs[bs.slice.isin(["all_test", "held-out material", "held-out loading"]) & (bs["mode"] == mode)] \
                .pivot(index="model", columns="slice", values="Factor_of_2 (%)").round(1)
            st.dataframe(
                piv.sort_values(piv.columns[0], ascending=False), width="stretch", hide_index=False,
                column_config={c: st.column_config.NumberColumn(c, format="%.1f%%") for c in piv.columns},
            )

        st.markdown('<div class="section-kicker">Held-out tests — parity plot</div>', unsafe_allow_html=True)
        if pr is None:
            st.info("Run `python experiments/run_all.py` first.")
        else:
            models_cols = [c for c in pr.columns if c not in ("load", "material_name", "loading_type", "test_reason", "y_true", "mode")]
            pick = st.multiselect("Models", models_cols,
                                  default=[m for m in ["FatemiSocie_Itoh_Fit", "1D_CNN_Raw", "PG_Residual_XGB", "PI_MLP"] if m in models_cols],
                                  label_visibility="collapsed")
            d = pr[pr["mode"] == mode]
            lim = [d.y_true.min() - .3, d.y_true.max() + .3]
            fig = go.Figure()
            for k in (0, np.log10(2), -np.log10(2)):
                fig.add_trace(go.Scatter(x=lim, y=[lim[0] + k, lim[1] + k], mode="lines",
                                         line=dict(color=INACTIVE, dash="solid" if k == 0 else "dot"), showlegend=False, hoverinfo="skip"))
            for m in pick:
                fig.add_trace(go.Scatter(x=d.y_true, y=d[m], mode="markers", name=m,
                                         marker=dict(size=7, line=dict(width=0.5, color=INACTIVE)),
                                         text=d.material_name + " | " + d.loading_type))
            fig.update_layout(
                xaxis_title="measured log₁₀ N<sub>f</sub>", yaxis_title="predicted log₁₀ N<sub>f</sub>",
                title="Dotted lines = factor-of-2 band", height=520, margin=dict(l=10, r=10, t=30, b=8),
                plot_bgcolor="#fff", paper_bgcolor="#fff",
                font=dict(family="Montserrat", size=11, color=INK),
                xaxis=dict(gridcolor=INACTIVE, linecolor=CHARCOAL, tickcolor=MUTED),
                yaxis=dict(gridcolor=INACTIVE, linecolor=CHARCOAL, tickcolor=MUTED),
                legend=dict(bgcolor="rgba(255,255,255,.7)", bordercolor=INACTIVE, borderwidth=1),
            )
            st.plotly_chart(fig, width="stretch", theme=None)

    # ------------------------------ tab 4: dataset integrity audit
    with t4:
        log = pd.read_csv(os.path.join(ROOT, "processed", "data_cleaning_log.csv"))
        st.markdown('<div class="section-kicker">Data integrity audit</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="muted-txt">' + str(len(log)) + ' files corrected or dropped in the Materials Cloud release — every fix is traceable.</div>',
            unsafe_allow_html=True,
        )
        counts = log.fix.value_counts()
        cols = st.columns(min(len(counts), 4))
        for i, (k, v) in enumerate(counts.items()):
            cols[i % len(cols)].metric(esc(k.title()), v)
        fx = st.multiselect("Fix type", sorted(log.fix.unique()), default=sorted(log.fix.unique()),
                            help="Filter the cleaning log by fix type.", label_visibility="collapsed")
        st.dataframe(log[log.fix.isin(fx)], width="stretch", hide_index=True)

        mag = read_res("data_audit_corruption_magnitude.csv")
        if mag is not None:
            st.markdown('<div class="section-kicker">Measured size of the corruption</div>', unsafe_allow_html=True)
            st.markdown('<div class="muted-txt">Recreated by inverting each fix.</div>', unsafe_allow_html=True)
            st.dataframe(
                mag.groupby(["mode", "fix"]).agg(files=("load", "size"),
                                                 amplitude_inflation=("eq_amp_chord_dirty/clean", "mean")).round(3),
                width="stretch",
            )
        d = read_res("cleaning_ablation_pooled.csv")
        if d is not None:
            st.markdown('<div class="section-kicker">Effect on model accuracy</div>', unsafe_allow_html=True)
            st.markdown('<div class="muted-txt">Leave-one-alloy-out on the affected alloys.</div>', unsafe_allow_html=True)
            st.dataframe(d.round(3), width="stretch", hide_index=True)

# Non-dashboard nav views — placeholders that keep the shell
else:
    st.markdown(
        panel(
            "Coming soon",
            '<div class="muted-txt">The "' + esc(st.session_state.admin_nav) + '" view is not implemented in this admin build. '
            'Use Dashboard for live predictions, benchmark charts, and the data-integrity audit.</div>',
        ),
        unsafe_allow_html=True,
    )

st.markdown("</div>", unsafe_allow_html=True)  # close main-wrap
