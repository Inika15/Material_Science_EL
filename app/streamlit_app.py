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
st.set_page_config(page_title="Digital Fatigue Lab", page_icon="✦", layout="wide")

# ================================================================== design tokens
INK, MUTED, BG = "#eef1f8", "#8b93a8", "#07080d"
MAGENTA, BLUE, CYAN, LIME = "#ff2e88", "#2e63ff", "#25e0ff", "#c6ff3d"
CHROME = ["#ffffff", "#eaeefb", "#b7c0d8", "#818ca9", "#5f6a89"]
GRID = "rgba(183,192,216,0.09)"
NEON_SCALE = [[0, BLUE], [0.5, CYAN], [1, MAGENTA]]          # replaces Viridis / Turbo
REF_LINE = "rgba(183,192,216,0.45)"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root{
  --bg:#07080d; --ink:#eef1f8; --muted:#8b93a8;
  --magenta:#ff2e88; --blue:#2e63ff; --cyan:#25e0ff; --lime:#c6ff3d;
  --chrome:linear-gradient(180deg,#ffffff 0%,#eaeefb 22%,#b7c0d8 48%,#818ca9 70%,#5f6a89 86%,#b7c0d8 100%);
  --metal-border:linear-gradient(135deg,rgba(255,255,255,.55),rgba(129,140,169,.18) 30%,rgba(234,238,251,.40) 55%,rgba(95,106,137,.15) 80%,rgba(255,255,255,.30));
  --glass:rgba(14,17,27,.72);
}

/* ---------- canvas: deep space + lit-from-within mesh + grain ---------- */
.stApp{background:var(--bg); color:var(--ink); font-family:'Inter',system-ui,sans-serif;}
.stApp::before{
  content:""; position:fixed; inset:-20%; z-index:0; pointer-events:none;
  background:
    radial-gradient(38% 34% at 12% 8%, rgba(46,99,255,.42), transparent 70%),
    radial-gradient(30% 30% at 88% 14%, rgba(255,46,136,.30), transparent 72%),
    radial-gradient(34% 30% at 72% 92%, rgba(37,224,255,.22), transparent 70%),
    radial-gradient(26% 24% at 30% 70%, rgba(46,99,255,.20), transparent 70%);
  filter:blur(60px);
}
.stApp::after{
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none; opacity:.07; mix-blend-mode:overlay;
  background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='220' height='220'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='3' stitchTiles='stitch'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>");
}
[data-testid="stAppViewContainer"], [data-testid="stSidebar"], [data-testid="stHeader"]{position:relative; z-index:1;}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stMainBlockContainer"]{padding-top:2.2rem; max-width:1320px;}

/* ---------- type ---------- */
h1,h2,h3,h4,[data-testid="stHeadingWithActionElements"]{font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.01em; color:var(--ink);}
p,li,label,[data-testid="stMarkdownContainer"]{font-family:'Inter',sans-serif;}
[data-testid="stCaptionContainer"], .stCaption{color:var(--muted) !important;}
code{font-family:'JetBrains Mono',monospace !important;}

.chrome{
  background:var(--chrome); -webkit-background-clip:text; background-clip:text; color:transparent;
  filter:drop-shadow(0 1px 0 rgba(255,255,255,.35)) drop-shadow(0 -1px 0 rgba(0,0,0,.55)) drop-shadow(0 10px 28px rgba(46,99,255,.28));
}
.mono{font-family:'JetBrains Mono',monospace; text-transform:uppercase; letter-spacing:.16em; font-size:.72rem;}
.eyebrow{display:inline-flex; align-items:center; gap:.6rem; color:var(--cyan); padding:.38rem .85rem .38rem .7rem;
  border-radius:999px; background:rgba(37,224,255,.06); border:1px solid rgba(37,224,255,.22);}
.dot{width:8px; height:8px; border-radius:50%; background:var(--lime); box-shadow:0 0 10px var(--lime), 0 0 2px #fff inset; display:inline-block;}
.dot.off{background:#5f6a89; box-shadow:none;}
.spark{color:var(--magenta); text-shadow:0 0 12px rgba(255,46,136,.8);}

/* ---------- hero ---------- */
.wordmark{font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.05rem; letter-spacing:.02em; display:flex; align-items:center; gap:.5rem; margin-bottom:1.6rem;}
.hero-h{font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:clamp(2.3rem,4.6vw,3.9rem); line-height:1.02; letter-spacing:-.035em; margin:.9rem 0 1rem;}
.hero-h.chrome{background-size:100% 1.02em; background-repeat:repeat-y;}   /* polish each line, not the block */
.hero-sub{color:#c3c9d8; font-size:1.04rem; line-height:1.6; max-width:40rem; margin:0 0 1.4rem;}
.hero-sub b{color:var(--ink); font-weight:600;}

/* ---------- brushed-metal glass cards ---------- */
.card{
  position:relative; border-radius:18px; padding:1.15rem 1.25rem; border:1px solid transparent;
  background:linear-gradient(var(--glass),var(--glass)) padding-box, var(--metal-border) border-box;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.10), 0 18px 50px -24px rgba(0,0,0,.8);
  backdrop-filter:blur(14px); height:100%;
}
.card .label{color:var(--muted); margin-bottom:.45rem;}
.card .big{font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:2.1rem; line-height:1.05; letter-spacing:-.02em;}
.card .unit{color:var(--muted); font-family:'Inter'; font-size:.9rem; font-weight:500; margin-left:.25rem;}
.card .hint{color:var(--muted); font-size:.85rem; line-height:1.5; margin-top:.55rem;}
.card .sub{font-family:'JetBrains Mono',monospace; font-size:.78rem; color:#c3c9d8; margin-top:.35rem;}
.card h4{font-size:1.05rem; margin:.35rem 0 .3rem; font-weight:600;}
.tag{font-family:'JetBrains Mono',monospace; font-size:.7rem; letter-spacing:.16em; color:var(--magenta);}
.card .unit{white-space:nowrap; display:inline-block;}
.readout .big{font-size:clamp(2.1rem,3.4vw,2.9rem); overflow-wrap:anywhere;}
.eyebrow{white-space:nowrap; max-width:100%; overflow:hidden; text-overflow:ellipsis;}
.readout-row{display:flex; justify-content:space-between; gap:1rem; padding:.55rem 0; border-top:1px solid rgba(183,192,216,.12); font-size:.9rem;}
.readout-row span:first-child{color:var(--muted);} .readout-row span:last-child{font-family:'JetBrains Mono',monospace; color:var(--ink); text-align:right;}
.chip{display:inline-flex; align-items:center; gap:.45rem; padding:.3rem .7rem; border-radius:999px; font-size:.78rem;
  background:rgba(255,255,255,.04); border:1px solid rgba(183,192,216,.18); color:#c3c9d8; margin:.2rem .3rem 0 0;}
.section-h{display:flex; align-items:baseline; gap:.8rem; margin:1.6rem 0 .2rem;}
.section-h h3{margin:0; font-size:1.35rem; font-weight:600;}
.note{border-left:2px solid var(--cyan); padding:.55rem .9rem; background:rgba(37,224,255,.05); border-radius:0 10px 10px 0; color:#c3c9d8; font-size:.88rem; line-height:1.55; margin:.6rem 0 1rem;}
.note.warn{border-left-color:var(--magenta); background:rgba(255,46,136,.07);}

/* ---------- aero pill buttons ---------- */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"]{
  border-radius:999px !important; padding:.62rem 1.35rem !important; font-family:'Inter',sans-serif !important; font-weight:600 !important;
  position:relative; overflow:hidden; transition:transform .15s ease, box-shadow .2s ease;
}
[data-testid="stBaseButton-primary"]{
  color:#fff !important; border:1px solid rgba(255,255,255,.28) !important;
  background:linear-gradient(100deg,#ff2e88 0%,#c13cff 48%,#2e63ff 100%) !important;
  box-shadow:0 0 0 1px rgba(255,46,136,.25), 0 10px 32px -6px rgba(255,46,136,.55), 0 6px 26px -8px rgba(46,99,255,.6), inset 0 -6px 14px rgba(0,0,0,.18) !important;
}
[data-testid="stBaseButton-primary"]::before, [data-testid="stBaseButton-secondary"]::before{
  content:""; position:absolute; left:10%; right:10%; top:2px; height:44%; border-radius:999px; pointer-events:none;
  background:linear-gradient(180deg,rgba(255,255,255,.55),rgba(255,255,255,0));
}
[data-testid="stBaseButton-secondary"]{
  color:var(--ink) !important; border:1px solid rgba(234,238,251,.28) !important;
  background:linear-gradient(180deg,rgba(234,238,251,.16),rgba(129,140,169,.06)) !important; backdrop-filter:blur(10px);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.25), 0 8px 24px -12px rgba(0,0,0,.8) !important;
}
[data-testid="stBaseButton-secondary"]::before{opacity:.45;}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-secondary"]:hover{transform:translateY(-1px);}
[data-testid="stBaseButton-primary"]:hover{box-shadow:0 0 0 1px rgba(255,46,136,.4), 0 14px 40px -6px rgba(255,46,136,.7), 0 8px 30px -8px rgba(46,99,255,.75) !important;}

/* ---------- tabs ---------- */
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:.4rem; border-bottom:1px solid rgba(183,192,216,.14); flex-wrap:wrap;}
[data-testid="stTabs"] button[data-baseweb="tab"]{
  font-family:'JetBrains Mono',monospace; text-transform:uppercase; letter-spacing:.14em; font-size:.74rem; color:var(--muted);
  padding:.7rem .95rem; border-radius:12px 12px 0 0; background:transparent;
}
[data-testid="stTabs"] button[data-baseweb="tab"] p{font-family:'JetBrains Mono',monospace; font-size:.74rem;}
[data-testid="stTabs"] button[aria-selected="true"]{color:var(--ink); background:linear-gradient(180deg,rgba(234,238,251,.08),transparent);}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--magenta),var(--blue)); height:2px; box-shadow:0 0 12px rgba(255,46,136,.7);}
[data-testid="stTabs"] [data-baseweb="tab-border"]{display:none;}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(16,19,29,.92),rgba(9,10,16,.94)); border-right:1px solid rgba(183,192,216,.12);}
[data-testid="stSidebar"] .side-h{display:flex; align-items:center; gap:.6rem; margin:.6rem 0 .5rem;}
[data-testid="stSidebar"] .side-h h3{font-family:'Space Grotesk',sans-serif; font-size:1.05rem; margin:0; font-weight:600;}
[data-testid="stSidebar"] label p{font-size:.86rem; color:#c3c9d8;}
[data-testid="stSidebar"] hr{border-color:rgba(183,192,216,.12);}

/* ---------- widgets / data ---------- */
[data-testid="stExpander"] details{border-radius:14px; border:1px solid rgba(183,192,216,.16); background:rgba(14,17,27,.55);}
[data-testid="stExpander"] summary p{font-family:'Space Grotesk',sans-serif; font-weight:600;}
[data-testid="stDataFrame"]{border-radius:14px; overflow:hidden; border:1px solid rgba(183,192,216,.14);}
[data-testid="stPlotlyChart"], [data-testid="stImage"]{border-radius:18px;}
[data-testid="stFileUploaderDropzone"]{border-radius:14px; background:rgba(255,255,255,.02); border:1px dashed rgba(183,192,216,.28);}
[data-baseweb="select"] > div, [data-baseweb="input"]{border-radius:10px !important;}
</style>
"""

pio.templates["chrome"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.015)",
    font=dict(family="Inter, sans-serif", color=INK, size=13),
    title=dict(font=dict(family="Space Grotesk, sans-serif", size=17, color=INK), x=0.01, xanchor="left"),
    colorway=[CYAN, MAGENTA, BLUE, LIME, CHROME[2], "#ff9e3d", "#9b7bff", "#3dffb4"],
    xaxis=dict(gridcolor=GRID, zerolinecolor="rgba(183,192,216,0.22)", linecolor="rgba(183,192,216,0.25)", tickfont=dict(color=MUTED)),
    yaxis=dict(gridcolor=GRID, zerolinecolor="rgba(183,192,216,0.22)", linecolor="rgba(183,192,216,0.25)", tickfont=dict(color=MUTED)),
    polar=dict(bgcolor="rgba(255,255,255,0.015)", radialaxis=dict(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED)),
               angularaxis=dict(gridcolor=GRID, linecolor="rgba(183,192,216,0.25)", tickfont=dict(color=MUTED))),
    legend=dict(bgcolor="rgba(7,8,13,0.6)", bordercolor="rgba(183,192,216,0.18)", borderwidth=1, font=dict(color=INK)),
    hoverlabel=dict(bgcolor="#10131d", bordercolor=CYAN, font=dict(family="JetBrains Mono, monospace", color=INK)),
    margin=dict(l=12, r=12, t=58, b=12),
))
pio.templates.default = "plotly_dark+chrome"

MPL_DARK = {"figure.facecolor": "#0b0d15", "axes.facecolor": "#0b0d15", "savefig.facecolor": "#0b0d15", "text.color": INK,
            "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#3a4157", "grid.color": "#1c2130",
            "font.family": "sans-serif"}


def chart(fig, **kw):
    st.plotly_chart(fig, width="stretch", theme=None, **kw)


def ui(markup):
    st.markdown(markup, unsafe_allow_html=True)


def section(tag, title, sub=None):
    ui(f'<div class="section-h"><span class="tag">{tag}</span><h3>{title}</h3></div>')
    if sub:
        st.caption(sub)


def card(label, value, unit="", sub="", hint=""):
    return (f'<div class="card"><div class="label mono">{label}</div>'
            f'<div class="big chrome">{value}<span class="unit">{unit}</span></div>'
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
    ui('<div class="wordmark"><span class="spark">✦</span><span class="chrome">Digital Fatigue Lab</span></div>')
    ui('<div class="side-h"><span class="tag">01</span><h3>Material &amp; control mode</h3></div>')
    mode = st.radio("Control mode", ["strain", "stress"], horizontal=True,
                    format_func=lambda m: "Strain LCF (primary)" if m == "strain" else "Stress HCF (secondary)",
                    help="Strain-controlled low-cycle fatigue is the main, well-supported model. Stress-controlled high-cycle "
                         "fatigue has only 7 training alloys, so treat its results as indicative.")
    names = list(E.presets[mode]) + ["Custom alloy"]
    choice = st.selectbox("Alloy preset (from the dataset)", names,
                          help="Pick an alloy from the dataset to fill in its properties, or choose 'Custom alloy' and type your own.")
    base = E.presets[mode].get(choice, {"E": 200.0, "TS": 600.0, "YS": 400.0, "nu": 0.3})
    c1, c2 = st.columns(2)
    props = {"E": c1.number_input("E (GPa)", 10.0, 500.0, float(base["E"]), help="Young's modulus"),
             "TS": c2.number_input("TS (MPa)", 50.0, 3000.0, float(base["TS"]), help="Ultimate tensile strength"),
             "YS": c1.number_input("YS (MPa)", 30.0, 3000.0, float(base["YS"]), help="Yield strength"),
             "nu": c2.number_input("nu", 0.2, 0.45, float(base["nu"]), help="Poisson's ratio")}
    b = E.b[mode]
    unseen = not (choice in b["train_materials"] or choice == "Custom alloy")
    if choice == "Custom alloy":
        seen_msg = "Custom alloy: treated as unseen."
    elif unseen:
        seen_msg = f"{choice} was NEVER seen in training (held-out alloy)."
    else:
        seen_msg = "This alloy was in the training data."
    ui(f'<div class="chip"><span class="dot{"" if unseen else " off"}"></span>{html.escape(seen_msg)}</div>')

    st.divider()
    ui('<div class="side-h"><span class="tag">02</span><h3>Loading path</h3></div>')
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
    ui('<div class="side-h"><span class="tag">03</span><h3>Prediction model</h3></div>')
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

# ------------------------------------------------------------------ hero
h_left, h_right = st.columns([1.45, 1], gap="large")
with h_left:
    ui('<span class="eyebrow mono"><span class="dot"></span>Physics-guided · uncertainty-aware</span>'
       '<h1 class="hero-h chrome">Predict fatigue life<br>under multiaxial loading.</h1>'
       '<p class="hero-sub">Choose an alloy and a loading path in the sidebar. The lab returns the <b>predicted cycles to failure</b>, '
       'a <b>90% conformal interval</b>, a <b>95% safe design life</b> and the reasons behind the number, '
       f'from <b>{html.escape(POINT_MODELS[model])}</b>.</p>')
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
                        ["Strain LCF" if mode == "strain" else "Stress HCF", choice, path_name, POINT_MODELS[model].split(" (")[0]])
        ood = (f'<div class="chip" style="border-color:rgba(255,46,136,.45);color:#ffb3d3">Extrapolating: '
               f'{html.escape(", ".join(r["out_of_domain"]))}</div>') if r["out_of_domain"] else ""
        ui(f'<div class="card readout"><div class="label mono"><span class="spark">✦</span> Live readout · predicted life</div>'
           f'<div class="big chrome">{fmt_n(r["Nf"])}<span class="unit">cycles</span></div>'
           f'<div class="sub">log10 N_f = {r["log_nf"]:.2f}</div><div style="height:.8rem"></div>'
           f'<div class="readout-row"><span>90% interval</span><span>{fmt_n(r["Nf_lo90"])} – {fmt_n(r["Nf_hi90"])}</span></div>'
           f'<div class="readout-row"><span>95% safe design life</span><span>{fmt_n(r["Nf_safe95"])}</span></div>'
           f'<div class="readout-row"><span>Physics anchor ({html.escape(str(b["baseline"]))})</span><span>log10 {r["physics_log_nf"]:.2f}</span></div>'
           + (f'<div class="readout-row"><span>PI-MLP slope d log N_f / d log load</span><span>{r["pimlp_slope"]:.2f} '
              f'{"✓" if r["slope_band"][0] <= r["pimlp_slope"] <= r["slope_band"][1] else "⚠"}</span></div>' if "pimlp_slope" in r else "")
           +
           f'<div style="margin-top:.6rem">{chips}{ood}</div></div>')

st.write("")
if zero_amp:
    st.warning("Loading path has zero amplitude."); st.stop()

t1, t2, t3, t4 = st.tabs(["01 · Life & safe-life predictor", "02 · ε-N / S-N envelope", "03 · Benchmark explorer", "04 · Dataset integrity audit"])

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
        section("✦", "Model cross-check", "The same path through the two physics-constrained models. Close agreement is reassuring; "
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
         "That is a marginal guarantee, not a guarantee for this particular alloy. See tab 03 for the audit.")

    section("A", "Loading path & critical plane", "Left: the path traced in one cycle. Right: shear amplitude on every candidate plane; "
                                                  "the highlighted spoke is the predicted failure plane.")
    a, bcol = st.columns(2)
    with a:
        fig = go.Figure(go.Scatter(x=path[:, 0], y=path[:, 1], mode="lines+markers",
                                   marker=dict(size=4, color=np.arange(len(path)), colorscale=NEON_SCALE,
                                               colorbar=dict(title=dict(text="time", font=dict(color=MUTED)), thickness=8, outlinewidth=0, tickfont=dict(color=MUTED))),
                                   line=dict(width=1.2, color="rgba(234,238,251,0.35)"),
                                   hovertemplate="axial %{x:.4g}<br>shear %{y:.4g}<extra></extra>"))
        fig.update_layout(title="Cyclic loading trajectory (one cycle, colour = time)", xaxis_title=f"axial {unit}", yaxis_title=f"shear {unit}",
                          height=400, yaxis_scaleanchor=None)
        chart(fig)
    with bcol:
        th, s_amp = r["theta"], r["shear_amp"]
        fig = go.Figure(go.Barpolar(r=s_amp, theta=th, width=2, marker=dict(color=s_amp, colorscale=NEON_SCALE, line=dict(width=0)), name="shear amp"))
        fig.add_trace(go.Scatterpolar(r=[0, s_amp.max() * 1.05], theta=[r["theta_star"]] * 2, mode="lines",
                                      line=dict(color=LIME, width=3), name="theta*"))
        fig.update_layout(title=f"Critical-plane rose: failure plane θ* = {r['theta_star']:.0f}°", height=400,
                          polar=dict(sector=[0, 180], angularaxis=dict(direction="counterclockwise")), showlegend=False)
        chart(fig)

    section("B", "Why this prediction?", f"SHAP of the learned correction. Physics anchor ({b['baseline']}) predicts log10 N_f = "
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
    section("C", "ε-N / S-N curve and safe-life envelope",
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
                                 fillcolor="rgba(46,99,255,0.28)"))
        fig.add_trace(go.Scatter(x=10 ** sn.lb95, y=sn.axial_amp, mode="lines", line=dict(color=MAGENTA, dash="dash", width=2), name="95% safe life"))
        for k, col in zip([k for k in avail if f"log_nf_{k}" in sn], [CYAN, LIME]):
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
        section("D", "Official double hold-out: unseen alloy + unseen phase angles",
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
            fig.add_trace(go.Scatter(x=d.y_true, y=d[m], mode="markers", name=m, marker=dict(size=7, line=dict(width=0.5, color=BG)),
                                     text=d.material_name + " | " + d.loading_type))
        fig.update_layout(xaxis_title="measured log10 N_f", yaxis_title="predicted log10 N_f", height=540, title="Held-out tests (dotted = factor-of-2 band)")
        chart(fig)
        lm = read_res(f"lomo_predictions_{mode}.csv")
        if lm is not None:
            section("E", f"Leave-one-material-out over all {lm.material_name.nunique()} alloys ({mode}-controlled)",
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
            section("F", "Conformal coverage audit (target 90%)",
                    "Empirical coverage close to 90% means the intervals are honest; the life ratio shows how wide they are.")
            st.dataframe(ca[(ca["mode"] == mode) & ca.slice.isin(["all_test", "held-out material", "LOMO pooled (all alloys)"])]
                         [["scope", "method", "slice", "n", "Empirical_Coverage (%)", "Mean_Interval_Width_log", "Median_Life_Ratio", "Lower_Bound_Safety_Rate (%)"]].round(2),
                         width="stretch", hide_index=True)

# ------------------------------------------------------------------ tab 4
with t4:
    log = pd.read_csv(os.path.join(ROOT, "processed", "data_cleaning_log.csv"))
    section("G", f"{len(log)} files corrected or dropped in the Materials Cloud release",
            "Every fix applied to the raw dataset before training, so the cleaning is fully traceable.")
    counts = log.fix.value_counts()
    cols = st.columns(min(len(counts), 4))
    for i, (k, v) in enumerate(counts.items()):
        cols[i % len(cols)].html(card(k, v, "files"))
    fx = st.multiselect("Fix type", sorted(log.fix.unique()), default=sorted(log.fix.unique()), help="Filter the log by fix type.")
    st.dataframe(log[log.fix.isin(fx)], width="stretch", hide_index=True)
    mag = read_res("data_audit_corruption_magnitude.csv")
    if mag is not None:
        section("H", "Measured size of the corruption", "Recreated by inverting each fix.")
        st.dataframe(mag.groupby(["mode", "fix"]).agg(files=("load", "size"), amplitude_inflation=("eq_amp_chord_dirty/clean", "mean")).round(3),
                     width="stretch")
    for n, cap in [("cleaning_ablation_pooled.csv", "Effect on model accuracy (leave-one-alloy-out on the affected alloys)")]:
        d = read_res(n)
        if d is not None:
            section("I", cap)
            st.dataframe(d.round(3), width="stretch", hide_index=True)
