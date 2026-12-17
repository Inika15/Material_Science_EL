"""Digital Fatigue Lab - interactive demonstrator.   Run:  streamlit run app/streamlit_app.py"""
import html
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import shap
import streamlit as st

from inference import POINT_MODELS, FatigueEngine
from mechanics import TEMPLATES, make_path, parse_custom_csv

RES = os.path.join(ROOT, "results")
st.set_page_config(page_title="Digital Fatigue Lab", page_icon="⚙", layout="wide")

# ================================================================== design tokens
# A restrained engineering-tool look: flat graphite surfaces, one accent, 4-6 px corners, an 8 px spacing grid,
# and colour used only where it carries meaning (accent = action/selection, amber = caution, red = safe-life bound).
INK, MUTED, BG, PANEL = "#e6e8eb", "#8a919c", "#111317", "#181b20"
ACCENT, ORANGE, GREEN, RED = "#4f8cf7", "#e69f00", "#3fb27f", "#e5534b"
GRID = "#252a31"
PATH_SCALE = "Viridis"                                       # perceptually uniform, colour-blind safe
REF_LINE = "rgba(200,205,215,0.40)"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root{
  --bg:#111317; --panel:#181b20; --panel-2:#1e2228; --panel-3:#252a31;
  --border:#2a2f37; --border-2:#3a404a;
  --ink:#e6e8eb; --ink-2:#b4bac3; --muted:#8a919c;
  --accent:#4f8cf7; --accent-hover:#6a9ef9; --accent-press:#3a74d8;
  --ok:#3fb27f; --warn:#d9a33d; --bad:#e5534b;
  --r-sm:4px; --r-md:6px;
  --mono:'IBM Plex Mono',ui-monospace,SFMono-Regular,Menlo,monospace;
}

/* ---------- canvas & type ---------- */
.stApp{background:var(--bg); color:var(--ink); font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;
  font-feature-settings:'tnum' 1,'cv11' 1;}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stMainBlockContainer"]{padding-top:2rem; padding-bottom:4rem; max-width:1280px;}
h1,h2,h3,h4{font-family:'Inter',system-ui,sans-serif !important; letter-spacing:-.011em; color:var(--ink);}
[data-testid="stCaptionContainer"], .stCaption{color:var(--muted) !important;}
code{font-family:var(--mono) !important; font-size:.85em;}
.num{font-family:var(--mono); font-variant-numeric:tabular-nums;}

/* ---------- page header ---------- */
.page-kicker{color:var(--muted); font-size:.8rem; font-weight:500; margin:0 0 .25rem;}
h1.page-title{font-size:1.75rem !important; font-weight:600 !important; line-height:1.25 !important; margin:0 0 .5rem !important; padding:0 !important; letter-spacing:-.02em;}
.page-sub{color:var(--ink-2); font-size:.95rem; line-height:1.55; max-width:42rem; margin:0 0 1rem;}
.page-sub b{color:var(--ink); font-weight:600;}

/* ---------- panels ---------- */
.card{background:var(--panel); border:1px solid var(--border); border-radius:var(--r-md); padding:14px 16px; height:100%;
  transition:border-color .15s ease;}
.card:hover{border-color:var(--border-2);}
.card .label{color:var(--muted); font-size:.8rem; font-weight:500; margin-bottom:6px;}
.card .big{font-family:var(--mono); font-weight:500; font-size:1.6rem; line-height:1.15; color:var(--ink); letter-spacing:-.01em;}
.card .unit{font-family:'Inter',sans-serif; color:var(--muted); font-size:.85rem; font-weight:400; margin-left:6px; white-space:nowrap;}
.card .sub{font-family:var(--mono); font-size:.78rem; color:var(--ink-2); margin-top:4px;}
.card .hint{color:var(--muted); font-size:.82rem; line-height:1.5; margin-top:8px; padding-top:8px; border-top:1px solid var(--border);}

.readout{padding:16px 18px;}
.readout .head{display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px;}
.readout .big{font-size:2.25rem; overflow-wrap:anywhere;}
.readout-row{display:flex; justify-content:space-between; gap:16px; padding:7px 0; border-top:1px solid var(--border); font-size:.86rem;}
.readout-row:first-of-type{margin-top:12px;}
.readout-row span:first-child{color:var(--ink-2);}
.readout-row span:last-child{font-family:var(--mono); color:var(--ink); text-align:right;}
.ok-mark{color:var(--ok);} .warn-mark{color:var(--warn);}

.chip{display:inline-flex; align-items:center; gap:6px; padding:2px 8px; border-radius:var(--r-sm); font-size:.76rem; line-height:1.6;
  background:var(--panel-2); border:1px solid var(--border); color:var(--ink-2); margin:6px 6px 0 0;}
.chip.warn{border-color:rgba(217,163,61,.5); color:#e8c27a; background:rgba(217,163,61,.08);}
.chip.model{border-color:rgba(79,140,247,.45); color:#a9c6fb; background:rgba(79,140,247,.08); margin:0;}
.dot{width:7px; height:7px; border-radius:50%; display:inline-block; flex:none; background:var(--muted);}
.dot.ok{background:var(--ok);} .dot.warn{background:var(--warn);}

.section-h{margin:28px 0 2px; padding-top:16px; border-top:1px solid var(--border);}
.section-h h3{margin:0; font-size:1.05rem; font-weight:600;}
.note{border:1px solid var(--border); border-left:3px solid var(--accent); padding:8px 12px; background:var(--panel);
  border-radius:var(--r-sm); color:var(--ink-2); font-size:.86rem; line-height:1.55; margin:8px 0 16px;}
.note.warn{border-left-color:var(--warn);}

/* ---------- buttons: real hover / press / focus feedback ---------- */
.stButton button, .stDownloadButton button, [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"]{
  border-radius:var(--r-md) !important; padding:7px 14px !important; min-height:36px; font-weight:500 !important; font-size:.9rem !important;
  transition:background-color .12s ease, border-color .12s ease, box-shadow .12s ease, transform .06s ease !important;
  user-select:none;
}
[data-testid="stBaseButton-primary"]{
  background:var(--accent) !important; border:1px solid #3d76dc !important; color:#fff !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.16), 0 1px 2px rgba(0,0,0,.45) !important;
}
[data-testid="stBaseButton-primary"]:hover{background:var(--accent-hover) !important; border-color:#4f8cf7 !important;}
[data-testid="stBaseButton-secondary"]{
  background:var(--panel-2) !important; border:1px solid var(--border-2) !important; color:var(--ink) !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.04), 0 1px 2px rgba(0,0,0,.4) !important;
}
[data-testid="stBaseButton-secondary"]:hover{background:var(--panel-3) !important; border-color:#4a515c !important; color:#fff !important;}
[data-testid="stBaseButton-primary"]:active{background:var(--accent-press) !important; transform:translateY(1px);
  box-shadow:inset 0 2px 4px rgba(0,0,0,.35) !important;}
[data-testid="stBaseButton-secondary"]:active{background:#1a1d22 !important; transform:translateY(1px);
  box-shadow:inset 0 2px 4px rgba(0,0,0,.45) !important;}
[data-testid="stBaseButton-primary"]:focus-visible, [data-testid="stBaseButton-secondary"]:focus-visible{
  outline:2px solid rgba(79,140,247,.75) !important; outline-offset:2px;}
[data-testid="stBaseButton-primary"]:disabled, [data-testid="stBaseButton-secondary"]:disabled{
  opacity:.45; transform:none; box-shadow:none !important; cursor:not-allowed;}

/* number-input steppers and the upload button get the same pressed feel */
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"]{transition:background-color .1s ease;}
[data-testid="stNumberInputStepDown"]:hover, [data-testid="stNumberInputStepUp"]:hover{background:var(--panel-3) !important;}
[data-testid="stNumberInputStepDown"]:active, [data-testid="stNumberInputStepUp"]:active{background:#15181c !important;
  box-shadow:inset 0 2px 3px rgba(0,0,0,.45);}

/* ---------- inputs ---------- */
[data-baseweb="select"] > div, [data-baseweb="input"], [data-testid="stNumberInputContainer"]{border-radius:var(--r-sm) !important;
  transition:border-color .12s ease, box-shadow .12s ease;}
[data-baseweb="select"] > div:hover, [data-baseweb="input"]:hover{border-color:var(--border-2) !important;}
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"]:focus-within{border-color:var(--accent) !important;
  box-shadow:0 0 0 3px rgba(79,140,247,.18);}
[data-testid="stFileUploaderDropzone"]{border-radius:var(--r-md); background:var(--panel-2); border:1px dashed var(--border-2);
  transition:border-color .12s ease, background-color .12s ease;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--accent); background:#1c2129;}

/* multiselect tags: tinted, not filled */
[data-baseweb="tag"]{background:rgba(79,140,247,.14) !important; border:1px solid rgba(79,140,247,.35); border-radius:var(--r-sm) !important;}
[data-baseweb="tag"] span{color:#c9dafc !important;}
[data-baseweb="tag"] svg{fill:#9fbcf5 !important;}

/* ---------- tabs (Streamlit 1.68 renders them as div[role=tab]) ---------- */
[role="tablist"]{gap:4px; border-bottom:1px solid var(--border); flex-wrap:wrap;}
[data-testid="stTab"]{padding:8px 12px !important; border-radius:var(--r-sm) var(--r-sm) 0 0; color:var(--muted);
  transition:color .12s ease, background-color .12s ease; cursor:pointer;}
[data-testid="stTab"] p{font-size:.9rem !important; font-weight:500;}
[data-testid="stTab"]:hover{color:var(--ink); background:var(--panel);}
[data-testid="stTab"][aria-selected="true"]{color:var(--ink);}
[data-testid="stTab"]:focus-visible{outline:2px solid rgba(79,140,247,.75); outline-offset:-2px;}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:#15181c; border-right:1px solid var(--border);}
[data-testid="stSidebar"] .wordmark{font-weight:600; font-size:1rem; margin:0 0 2px;}
[data-testid="stSidebar"] .wordmark-sub{color:var(--muted); font-size:.78rem; margin:0 0 18px;}
[data-testid="stSidebar"] .side-h{color:var(--muted); font-size:.72rem; font-weight:600; text-transform:uppercase; letter-spacing:.06em;
  margin:6px 0 8px;}
[data-testid="stSidebar"] label p{font-size:.85rem; color:var(--ink-2);}
[data-testid="stSidebar"] hr{border-color:var(--border); margin:18px 0 14px;}

/* ---------- data ---------- */
[data-testid="stExpander"] details{border-radius:var(--r-md); border:1px solid var(--border); background:var(--panel);}
[data-testid="stExpander"] summary:hover{background:var(--panel-2);}
[data-testid="stExpander"] summary p{font-weight:500;}
[data-testid="stDataFrame"]{border-radius:var(--r-md); overflow:hidden; border:1px solid var(--border);}
[data-testid="stPlotlyChart"]{border:1px solid var(--border); border-radius:var(--r-md); background:var(--panel); padding:4px;}
[data-testid="stImage"], [data-testid="stPyplot"]{border-radius:var(--r-md);}
[data-testid="stAlert"]{border-radius:var(--r-md);}
</style>
"""

pio.templates["lab"] = go.layout.Template(layout=dict(
    paper_bgcolor=PANEL, plot_bgcolor=PANEL,
    font=dict(family="Inter, system-ui, sans-serif", color="#c9ced6", size=12),
    title=dict(font=dict(family="Inter, system-ui, sans-serif", size=14, color=INK), x=0.01, xanchor="left"),
    colorway=[ACCENT, ORANGE, GREEN, "#cc79a7", "#56b4e9", "#d55e00", "#f0e442", "#a0a7b2"],
    xaxis=dict(gridcolor=GRID, zerolinecolor="#30363f", linecolor="#3a404a", tickfont=dict(color=MUTED), ticks="outside", tickcolor="#3a404a"),
    yaxis=dict(gridcolor=GRID, zerolinecolor="#30363f", linecolor="#3a404a", tickfont=dict(color=MUTED), ticks="outside", tickcolor="#3a404a"),
    polar=dict(bgcolor=PANEL, radialaxis=dict(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED)),
               angularaxis=dict(gridcolor=GRID, linecolor="#3a404a", tickfont=dict(color=MUTED))),
    legend=dict(bgcolor="rgba(24,27,32,0.9)", bordercolor="#2a2f37", borderwidth=1, font=dict(color=INK, size=12)),
    hoverlabel=dict(bgcolor="#1e2228", bordercolor="#3a404a", font=dict(family="IBM Plex Mono, monospace", color=INK, size=12)),
    margin=dict(l=12, r=12, t=48, b=12),
))
pio.templates.default = "plotly_dark+lab"

MPL_DARK = {"figure.facecolor": PANEL, "axes.facecolor": PANEL, "savefig.facecolor": PANEL, "text.color": INK,
            "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#3a404a", "grid.color": GRID,
            "font.family": "sans-serif"}


def chart(fig, **kw):
    st.plotly_chart(fig, width="stretch", theme=None, **kw)


def ui(markup):
    st.markdown(markup, unsafe_allow_html=True)


def section(title, sub=None):
    ui(f'<div class="section-h"><h3>{title}</h3></div>')
    if sub:
        st.caption(sub)


def card(label, value, unit="", sub="", hint=""):
    return (f'<div class="card"><div class="label">{label}</div>'
            f'<div class="big">{value}<span class="unit">{unit}</span></div>'
            + (f'<div class="sub">{sub}</div>' if sub else "") + (f'<div class="hint">{hint}</div>' if hint else "") + "</div>")


def note(text, warn=False):
    ui(f'<div class="note{" warn" if warn else ""}">{text}</div>')


def fmt_n(x):
    return f"{x:,.0f}" if x < 1e9 else f"{x:.2e}"


@st.cache_resource(show_spinner="Loading models ...")
def engine():
    return FatigueEngine()


def read_res(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


ui(CSS)
E = engine()
if not E.b:
    st.error("No trained models found in `models/`. Run `FAST=1 python experiments/run_all.py --stages benchmark` "
             "(a few minutes, demo quality) or without FAST=1 for the full models.")
    st.stop()
# ------------------------------------------------------------------ sidebar: material + control mode + loading path
with st.sidebar:
    ui('<div class="wordmark">Digital Fatigue Lab</div><div class="wordmark-sub">Multiaxial fatigue life, physics-constrained</div>')
    ui('<div class="side-h">Material and control mode</div>')
    mode = st.radio("Control mode", ["strain", "stress"], horizontal=True,
                    format_func=lambda m: "Strain LCF (primary)" if m == "strain" else "Stress HCF (secondary)",
                    help="Strain-controlled low-cycle fatigue is the main, well-supported model. Stress-controlled high-cycle "
                         "fatigue has only 7 training alloys, so treat its results as indicative.")
    names = list(E.presets[mode]) + ["Custom alloy"]
    choice = st.selectbox("Alloy preset (from the dataset)", names,
                          help="Pick an alloy from the dataset to fill in its properties, or choose 'Custom alloy' and type your own.")
    base = E.presets[mode].get(choice, {"E": 200.0, "TS": 600.0, "YS": 400.0, "nu": 0.3})
    c1, c2 = st.columns(2)
    props = {"E": c1.number_input("E (GPa)", 10.0, 500.0, float(base["E"]), format="%.1f", help="Young's modulus"),
             "TS": c2.number_input("TS (MPa)", 50.0, 3000.0, float(base["TS"]), format="%.0f", help="Ultimate tensile strength"),
             "YS": c1.number_input("YS (MPa)", 30.0, 3000.0, float(base["YS"]), format="%.0f", help="Yield strength"),
             "nu": c2.number_input("nu", 0.2, 0.45, float(base["nu"]), help="Poisson's ratio")}
    b = E.b[mode]
    unseen = not (choice in b["train_materials"] or choice == "Custom alloy")
    if choice == "Custom alloy":
        seen_msg = "Custom alloy: treated as unseen."
    elif unseen:
        seen_msg = f"{choice} was NEVER seen in training (held-out alloy)."
    else:
        seen_msg = "This alloy was in the training data."
    ui(f'<div class="chip"><span class="dot{" warn" if unseen else " ok"}"></span>{html.escape(seen_msg)}</div>')

    st.divider()
    ui('<div class="side-h">Loading path</div>')
    up = st.file_uploader("Custom 241 x 2 CSV (axial, shear)", type="csv",
                          help="Optional. Two numeric columns, no header: axial then shear, one loading cycle. "
                               "Other lengths are resampled to 241 points. Overrides the template below.")
    template = st.selectbox("Template", TEMPLATES, disabled=up is not None,
                            help="Idealised one-cycle loading shapes in the axial-shear plane.")
    unit = "strain" if mode == "strain" else "MPa"
    a_def, b_def = (0.004, 0.006) if mode == "strain" else (250.0, 150.0)
    fmt = "%.4f" if mode == "strain" else "%.1f"
    a_amp = st.number_input(f"Axial amplitude ({unit})", 0.0, 1.0 if mode == "strain" else 3000.0, a_def, format=fmt,
                            help="Half the peak-to-peak axial value. Not used by Pure Torsion.")
    b_amp = st.number_input(f"Shear amplitude ({unit})", 0.0, 1.0 if mode == "strain" else 3000.0, b_def, format=fmt,
                            help="Half the peak-to-peak shear value (engineering shear strain in strain mode). Not used by Uniaxial.")
    phase = st.slider("Phase angle (deg, out-of-phase ellipse)", 0, 180, 90,
                      help="Lag between shear and axial signals. Only the Out-of-Phase Ellipse template uses it; "
                           "90 deg is the most non-proportional (circular) path.")
    st.divider()
    ui('<div class="side-h">Prediction model</div>')
    avail = E.available_models(mode)
    model = st.radio("Point model", avail, format_func=lambda k: POINT_MODELS[k],
                     help="PG-Residual: physics anchor + monotone XGBoost correction (default). "
                          "PI-MLP: a small network that can never predict a longer life for a heavier load, trained with a "
                          "penalty that keeps its life-load slope physical; its curves are smooth. "
                          "Mono-Blend: 75% monotone XGBoost + 25% PI-MLP, the most accurate on unseen alloys in testing. "
                          "The intervals and safe life come from the same conformal models in all three cases.")
    if len(avail) == 1:
        st.caption("PI-MLP not trained yet: run `python experiments/run_all.py --stages pimlp`.")
    st.caption("Research demonstrator, not for design certification.")

if up is not None:
    try:
        path = parse_custom_csv(pd.read_csv(up, header=None))
    except Exception as e:  # noqa
        st.error(f"Could not read the CSV: {e}"); st.stop()
else:
    path = make_path(template, a_amp, b_amp, phase)

path_name = "Custom CSV upload" if up is not None else template
zero_amp = np.ptp(path[:, 0]) + np.ptp(path[:, 1]) == 0
r = None if zero_amp else E.predict(mode, props, path, with_shap=True, model=model)

# ------------------------------------------------------------------ page header
h_left, h_right = st.columns([1.45, 1], gap="large")
with h_left:
    ui('<p class="page-kicker">Research demonstrator · not for design certification</p>'
       '<h1 class="page-title">Multiaxial fatigue life prediction</h1>'
       '<p class="page-sub">Choose an alloy and a loading path on the left. The tool returns the <b>predicted cycles to failure</b>, '
       'a <b>90% conformal interval</b>, a <b>95% safe design life</b> and the reasons behind the number.</p>')
    path_csv = pd.DataFrame(path).to_csv(header=False, index=False).encode()
    if r is not None:
        summary = pd.DataFrame([{"mode": mode, "alloy": choice, **props, "loading_path": path_name,
                                 "axial_amp": a_amp, "shear_amp": b_amp, "phase_deg": phase,
                                 "Nf_pred": r["Nf"], "log10_Nf": r["log_nf"], "Nf_lo90": r["Nf_lo90"], "Nf_hi90": r["Nf_hi90"],
                                 "Nf_safe95": r["Nf_safe95"], "physics_log10_Nf": r["physics_log_nf"], "point_model": POINT_MODELS[model],
                                 "pimlp_log10_Nf": r.get("pimlp_log_nf"), "pimlp_slope": r.get("pimlp_slope"),
                                 "out_of_domain": ";".join(r["out_of_domain"])}])
        summary = pd.concat([summary, r["X"].add_prefix("feat_")], axis=1)
    ctas = st.container(horizontal=True, gap="small")
    ctas.download_button("Download prediction", summary.to_csv(index=False).encode() if r is not None else b"",
                       file_name="fatigue_prediction.csv", mime="text/csv", type="primary", disabled=r is None,
                       width="content", help="Inputs, predicted life, intervals and all engineered features as one CSV row.")
    ctas.download_button("Export loading path", path_csv, file_name="loading_path_241x2.csv", mime="text/csv",
                       width="content", help="The current 241 x 2 path (axial, shear). Re-upload it later as a custom CSV.")

with h_right:
    if r is None:
        ui(card("Predicted life · N_f", "—", hint="The loading path has zero amplitude. Increase the axial or shear amplitude."))
    else:
        chips = "".join(f'<span class="chip">{html.escape(t)}</span>' for t in
                        ["Strain LCF" if mode == "strain" else "Stress HCF", choice, path_name])
        ood = (f'<div class="chip warn"><span class="dot warn"></span>Extrapolating: '
               f'{html.escape(", ".join(r["out_of_domain"]))}</div>') if r["out_of_domain"] else ""
        ui(f'<div class="card readout"><div class="head"><span class="label" style="margin:0">Predicted life</span>'
           f'<span class="chip model">{html.escape(POINT_MODELS[model].split(" (")[0])}</span></div>'
           f'<div class="big">{fmt_n(r["Nf"])}<span class="unit">cycles</span></div>'
           f'<div class="sub">log10 N_f = {r["log_nf"]:.2f}</div>'
           f'<div class="readout-row"><span>90% interval</span><span>{fmt_n(r["Nf_lo90"])} – {fmt_n(r["Nf_hi90"])}</span></div>'
           f'<div class="readout-row"><span>95% safe design life</span><span>{fmt_n(r["Nf_safe95"])}</span></div>'
           f'<div class="readout-row"><span>Physics anchor ({html.escape(str(b["baseline"]))})</span><span>log10 {r["physics_log_nf"]:.2f}</span></div>'
           + (f'<div class="readout-row"><span>PI-MLP slope d log N_f / d log load</span><span>{r["pimlp_slope"]:.2f} '
              f'{'<span class="ok-mark">in band</span>' if r["slope_band"][0] <= r["pimlp_slope"] <= r["slope_band"][1] else '<span class="warn-mark">out of band</span>'}</span></div>' if "pimlp_slope" in r else "")
           +
           f'<div style="margin-top:8px">{chips}{ood}</div></div>')

st.write("")
if zero_amp:
    st.warning("Loading path has zero amplitude."); st.stop()

t1, t2, t3, t4 = st.tabs(["Life prediction", "ε-N / S-N envelope", "Benchmarks", "Data audit"])

# ------------------------------------------------------------------ tab 1
with t1:
    m1, m2, m3 = st.columns(3)
    m1.html(card("Predicted life N_f", fmt_n(r["Nf"]), "cycles", f"log10 = {r['log_nf']:.2f}",
                 "Most likely number of cycles until a crack forms and the specimen fails."))
    m2.html(card("90% conformal interval", f"{fmt_n(r['Nf_lo90'])} – {fmt_n(r['Nf_hi90'])}", "", f"x{10 ** (r['hi90'] - r['lo90']):.0f} wide",
                 "Range that holds the true life about 9 times in 10 for an unseen alloy."))
    m3.html(card("95% safe design life", fmt_n(r["Nf_safe95"]), "cycles", "one-sided lower bound",
                 "Conservative life: about 95% of real tests last at least this long."))
    if "pimlp_log_nf" in r:
        lo_s, hi_s = r["slope_band"]
        in_band = lo_s <= r["pimlp_slope"] <= hi_s
        section("Model cross-check", "The same path through the two physics-constrained models. Close agreement is reassuring; "
                                         "a gap of more than ~0.3 decades means the alloy or path is hard to predict.")
        k1, k2, k3 = st.columns(3)
        k1.html(card("PG-Residual (trees)", fmt_n(10 ** r["pg_log_nf"]), "cycles", f"log10 = {r['pg_log_nf']:.2f}",
                     "Physics anchor plus a monotone XGBoost correction."))
        k2.html(card("PI-MLP (network)", fmt_n(10 ** r["pimlp_log_nf"]), "cycles", f"log10 = {r['pimlp_log_nf']:.2f}",
                     "Monotone-by-construction network with a slope penalty in its loss."))
        k3.html(card("Local life-load slope", f"{r['pimlp_slope']:.2f}", "", f"physical band {lo_s:g} to {hi_s:g}",
                     "How many decades of life are lost per decade of extra load, at this point. "
                     + ("Inside the physical band." if in_band else "Outside the band: treat with caution.")))
    if r["out_of_domain"]:
        st.warning("Outside the training range for: " + ", ".join(r["out_of_domain"]) + " - treat the prediction as an extrapolation.")
    note("Intervals have ~90% (lower bound ~95%) coverage <i>on average over unseen alloys</i> in leave-one-material-out testing. "
         "That is a marginal guarantee, not a guarantee for this particular alloy. See the Benchmarks tab for the audit.")

    section("Loading path & critical plane", "Left: the path traced in one cycle. Right: shear amplitude on every candidate plane; "
                                                  "the highlighted spoke is the predicted failure plane.")
    a, bcol = st.columns(2)
    with a:
        fig = go.Figure(go.Scatter(x=path[:, 0], y=path[:, 1], mode="lines+markers",
                                   marker=dict(size=4, color=np.arange(len(path)), colorscale=PATH_SCALE,
                                               colorbar=dict(title=dict(text="time", font=dict(color=MUTED)), thickness=8, outlinewidth=0, tickfont=dict(color=MUTED))),
                                   line=dict(width=1.2, color="rgba(200,205,215,0.35)"),
                                   hovertemplate="axial %{x:.4g}<br>shear %{y:.4g}<extra></extra>"))
        fig.update_layout(title="Cyclic loading trajectory (one cycle, colour = time)", xaxis_title=f"axial {unit}", yaxis_title=f"shear {unit}",
                          height=400, yaxis_scaleanchor=None)
        chart(fig)
    with bcol:
        th, s_amp = r["theta"], r["shear_amp"]
        fig = go.Figure(go.Barpolar(r=s_amp, theta=th, width=2, marker=dict(color=s_amp, colorscale=PATH_SCALE, line=dict(width=0)), name="shear amp"))
        fig.add_trace(go.Scatterpolar(r=[0, s_amp.max() * 1.05], theta=[r["theta_star"]] * 2, mode="lines",
                                      line=dict(color=ORANGE, width=3), name="theta*"))
        fig.update_layout(title=f"Critical-plane rose: failure plane θ* = {r['theta_star']:.0f}°", height=400,
                          polar=dict(sector=[0, 180], angularaxis=dict(direction="counterclockwise")), showlegend=False)
        chart(fig)

    section("Why this prediction?", f"SHAP of the learned correction. Physics anchor ({b['baseline']}) predicts log10 N_f = "
                                         f"{r['physics_log_nf']:.2f}; the monotone XGBoost residual adds the corrections below. "
                                         "Red bars push the life up, blue bars push it down."
                                         + ("" if model == "pg" else " (Shown for PG-Residual: SHAP explains the tree model, "
                                                                     "not the network you selected.)"))
    ex = shap.Explanation(values=r["shap"], base_values=r["shap_base"], data=r["X"].iloc[0].to_numpy(), feature_names=list(r["X"].columns))
    with plt.rc_context(MPL_DARK):
        fig = plt.figure(); shap.plots.waterfall(ex, max_display=10, show=False)
        for t in plt.gcf().findobj(matplotlib.text.Text):      # shap hard-codes some dark labels: lift them for the dark canvas
            if sum(matplotlib.colors.to_rgb(t.get_color())) < 0.6:
                t.set_color(INK)
        st.pyplot(fig); plt.close("all")
    with st.expander("All 25-26 engineered features for this path"):
        st.dataframe(r["X"].T.rename(columns={0: "value"}), width="stretch")

# ------------------------------------------------------------------ tab 2
with t2:
    section("ε-N / S-N curve and safe-life envelope",
            "Sweeps the axial amplitude over 30 points with the shear/axial ratio and phase of the current path template.")
    lo_d, hi_d = (0.001, 0.02) if mode == "strain" else (150.0, 700.0)
    c1, c2, c3 = st.columns(3)
    a_lo = c1.number_input("Amplitude from", 0.0, 3000.0, lo_d, format=fmt, key="alo", help=f"Smallest axial amplitude in the sweep ({unit}).")
    a_hi = c2.number_input("Amplitude to", 0.0, 3000.0, hi_d, format=fmt, key="ahi", help=f"Largest axial amplitude in the sweep ({unit}).")
    ratio = c3.number_input("shear / axial ratio", 0.0, 20.0, float(b_amp / a_amp) if a_amp > 0 else 0.0,
                            help="Shear amplitude divided by axial amplitude, held fixed along the sweep. Defaults to the sidebar path.")
    tpl = template if up is None else "In-Phase Proportional"
    if up is not None:
        note("A custom CSV is loaded, so the sweep uses the In-Phase Proportional template.")
    if tpl == "Pure Torsion":
        st.info("Pure torsion has no axial component: sweeping the shear amplitude instead via ratio 1.")
    if a_lo > 0 and a_hi > a_lo:
        t0 = time.perf_counter(); sn = E.sn_envelope(mode, props, tpl, (a_lo, a_hi), ratio, phase, model=model,
                                                      compare=tuple(k for k in avail if k != model)); dt = time.perf_counter() - t0
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=10 ** sn.lo90, y=sn.axial_amp, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=10 ** sn.hi90, y=sn.axial_amp, mode="lines", fill="tonextx", line=dict(width=0), name="90% conformal band",
                                 fillcolor="rgba(79,140,247,0.22)"))
        fig.add_trace(go.Scatter(x=10 ** sn.lb95, y=sn.axial_amp, mode="lines", line=dict(color=RED, dash="dash", width=2), name="95% safe life"))
        for k, col in zip([k for k in avail if f"log_nf_{k}" in sn], [ORANGE, GREEN]):
            fig.add_trace(go.Scatter(x=10 ** sn[f"log_nf_{k}"], y=sn.axial_amp, mode="lines", line=dict(color=col, width=1.6, dash="dot"),
                                     name=POINT_MODELS[k].split(" (")[0] + " (compare)", visible="legendonly" if k == "blend" else True))
        fig.add_trace(go.Scatter(x=10 ** sn.log_nf, y=sn.axial_amp, mode="lines", line=dict(color=INK, width=3),
                                 name=f"prediction: {POINT_MODELS[model].split(' (')[0]}"))
        fig.update_layout(xaxis=dict(type="log", title="cycles to failure N_f"), yaxis=dict(type="log", title=f"axial amplitude ({unit})"),
                          title=("ε-N" if mode == "strain" else "S-N") + f" curve and safe-life envelope  ({dt * 1000:.0f} ms)", height=540,
                          legend=dict(x=0.99, xanchor="right", y=0.99))
        chart(fig)
        st.download_button("Download envelope data", sn.assign(Nf=10 ** sn.log_nf, Nf_lo90=10 ** sn.lo90, Nf_hi90=10 ** sn.hi90,
                                                               Nf_safe95=10 ** sn.lb95).to_csv(index=False).encode(),
                           file_name=f"{'eN' if mode == 'strain' else 'SN'}_envelope.csv", mime="text/csv", type="secondary")
        if len(avail) > 1:
            note("Dotted lines: the other point models on the same sweep. The tree models step; the PI-MLP network is smooth, "
                 "because its slope is learned and kept inside a physical band. Click a legend entry to show or hide it.")
        note("The point prediction and the band (monotone quantile models + conformal correction) "
             "are separate models; the point can sit near the band edge. The fixed-mean monotonicity guarantee holds when the path has no mean load.")
    else:
        st.warning("Choose 0 < from < to.")

# ------------------------------------------------------------------ tab 3
with t3:
    bs, pr = read_res("benchmark_summary.csv"), read_res("predictions_official.csv")
    if bs is None:
        st.info("Run `python experiments/run_all.py` first to create results/.")
    else:
        section("Official double hold-out: unseen alloy + unseen phase angles",
                "Factor-of-2 (%) = share of tests predicted within a factor of 2 of the measured life. Higher is better.")
        piv = bs[bs.slice.isin(["all_test", "held-out material", "held-out loading"]) & (bs["mode"] == mode)] \
            .pivot(index="model", columns="slice", values="Factor_of_2 (%)").round(1)
        st.dataframe(piv.sort_values(piv.columns[0], ascending=False), width="stretch",
                     column_config={c: st.column_config.ProgressColumn(c, format="%.1f%%", min_value=0, max_value=100) for c in piv.columns})
        models = [c for c in pr.columns if c not in ("load", "material_name", "loading_type", "test_reason", "y_true", "mode")]
        pick = st.multiselect("Models", models, default=[m for m in ["FatemiSocie_Itoh_Fit", "1D_CNN_Raw", "PG_Residual_XGB", "PI_MLP"] if m in models],
                              help="Add or remove models to compare on the parity plot.")
        d = pr[pr["mode"] == mode]
        fig = go.Figure()
        lim = [d.y_true.min() - .3, d.y_true.max() + .3]
        for k in (0, np.log10(2), -np.log10(2)):
            fig.add_trace(go.Scatter(x=lim, y=[lim[0] + k, lim[1] + k], mode="lines", line=dict(color=REF_LINE, dash="solid" if k == 0 else "dot"),
                                     showlegend=False, hoverinfo="skip"))
        for m in pick:
            fig.add_trace(go.Scatter(x=d.y_true, y=d[m], mode="markers", name=m, marker=dict(size=7, line=dict(width=0.5, color=PANEL)),
                                     text=d.material_name + " | " + d.loading_type))
        fig.update_layout(xaxis_title="measured log10 N_f", yaxis_title="predicted log10 N_f", height=540, title="Held-out tests (dotted = factor-of-2 band)")
        chart(fig)
        lm = read_res(f"lomo_predictions_{mode}.csv")
        if lm is not None:
            section(f"Leave-one-material-out over all {lm.material_name.nunique()} alloys ({mode}-controlled)",
                    "Each alloy is predicted by models that never saw it: the honest estimate for a new material.")
            lomo_models = [c for c in lm.columns if c not in ("load", "material_name", "loading_type", "family", "y_true")]
            pick2 = st.multiselect("LOMO models", lomo_models,
                                   default=[m for m in ["FatemiSocie_Itoh_Fit", "PG_Residual_XGB", "Mono_Blend"] if m in lomo_models], key="lomo")
            fig = go.Figure()
            lim = [lm.y_true.min() - .3, lm.y_true.max() + .3]
            for k in (0, np.log10(2), -np.log10(2)):
                fig.add_trace(go.Scatter(x=lim, y=[lim[0] + k, lim[1] + k], mode="lines", line=dict(color=REF_LINE, dash="solid" if k == 0 else "dot"),
                                         showlegend=False, hoverinfo="skip"))
            for m in pick2:
                fig.add_trace(go.Scatter(x=lm.y_true, y=lm[m], mode="markers", name=m, marker=dict(size=5, opacity=.8), text=lm.material_name + " | " + lm.family))
            fig.update_layout(xaxis_title="measured log10 N_f", yaxis_title="predicted (alloy unseen)", height=540)
            chart(fig)
        ca = read_res("conformal_coverage_audit.csv")
        if ca is not None:
            section("Conformal coverage audit (target 90%)",
                    "Empirical coverage close to 90% means the intervals are honest; the life ratio shows how wide they are.")
            st.dataframe(ca[(ca["mode"] == mode) & ca.slice.isin(["all_test", "held-out material", "LOMO pooled (all alloys)"])]
                         [["scope", "method", "slice", "n", "Empirical_Coverage (%)", "Mean_Interval_Width_log", "Median_Life_Ratio", "Lower_Bound_Safety_Rate (%)"]].round(2),
                         width="stretch", hide_index=True)

# ------------------------------------------------------------------ tab 4
with t4:
    log = pd.read_csv(os.path.join(ROOT, "processed", "data_cleaning_log.csv"))
    section(f"{len(log)} files corrected or dropped in the Materials Cloud release",
            "Every fix applied to the raw dataset before training, so the cleaning is fully traceable.")
    counts = log.fix.value_counts()
    cols = st.columns(min(len(counts), 4))
    for i, (k, v) in enumerate(counts.items()):
        cols[i % len(cols)].html(card(k, v, "files"))
    fx = st.multiselect("Fix type", sorted(log.fix.unique()), default=sorted(log.fix.unique()), help="Filter the log by fix type.")
    st.dataframe(log[log.fix.isin(fx)], width="stretch", hide_index=True)
    mag = read_res("data_audit_corruption_magnitude.csv")
    if mag is not None:
        section("Measured size of the corruption", "Recreated by inverting each fix.")
        st.dataframe(mag.groupby(["mode", "fix"]).agg(files=("load", "size"), amplitude_inflation=("eq_amp_chord_dirty/clean", "mean")).round(3),
                     width="stretch")
    for n, cap in [("cleaning_ablation_pooled.csv", "Effect on model accuracy (leave-one-alloy-out on the affected alloys)")]:
        d = read_res(n)
        if d is not None:
            section(cap)
            st.dataframe(d.round(3), width="stretch", hide_index=True)
