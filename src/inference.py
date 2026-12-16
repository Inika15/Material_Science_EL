"""Inference engine shared by the Streamlit app and the acceptance tests."""
from __future__ import annotations

import os
import time

import joblib
import numpy as np
import pandas as pd

from explainability import tree_shap
from load_processed import find_processed_dir
from mechanics import critical_plane_profile, feature_row, make_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
PRIORITY = ["S460N", "AISI 316L", "7075", "TC4"]
# point-prediction models the app can switch between; intervals always come from the LOMO-CQR models
POINT_MODELS = {"pg": "Physics-guided XGBoost (PG-Residual)",
                "pimlp": "Physics-regularised network (PI-MLP)",
                "blend": "Mono-Blend (0.75 Mono-XGB + 0.25 PI-MLP)"}


class FatigueEngine:
    def __init__(self, models_dir: str = MODELS):
        self.b = {m: joblib.load(os.path.join(models_dir, f"{m}_bundle.joblib")) for m in ("strain", "stress")
                  if os.path.exists(os.path.join(models_dir, f"{m}_bundle.joblib"))}
        p = find_processed_dir()
        self.presets, self.ranges = {}, {}
        for m in self.b:
            allr = pd.read_csv(os.path.join(p, f"{m}_all.csv"))
            pre = allr.drop_duplicates("material_name").set_index("material_name")[["E", "TS", "YS", "nu"]]
            order = [x for x in PRIORITY if x in pre.index] + sorted(x for x in pre.index if x not in PRIORITY)
            self.presets[m] = pre.loc[order].to_dict("index")
            tr = allr[allr.split == "train"][self.b[m]["features"]]
            self.ranges[m] = (tr.min(), tr.max())
        self._expl = {}

    def available_models(self, mode):
        return [k for k in POINT_MODELS if k == "pg" or "pimlp" in self.b[mode]]

    def _point(self, mode, X, model):
        b = self.b[mode]
        if model == "pimlp":
            return b["pimlp"].predict(X)
        if model == "blend":
            w = b.get("blend_w", 0.25)
            return (1 - w) * b["xgb_mono"].predict(X) + w * b["pimlp"].predict(X)
        return b["pg"].predict(X)

    def predict(self, mode, props, path, with_shap=False, model="pg"):
        b = self.b[mode]
        X = feature_row(path, props, mode, b["features"])
        pt = float(self._point(mode, X, model)[0])
        lo, hi, _ = b["cqr"].predict_interval(X)
        lb = float(b["cqr"].lower_bound_95(X)[0])
        lo, hi = float(lo[0]), float(hi[0])
        out = {"X": X, "log_nf": pt, "Nf": 10 ** pt, "lo90": lo, "hi90": hi, "Nf_lo90": 10 ** lo, "Nf_hi90": 10 ** hi,
               "log_lb95": lb, "Nf_safe95": 10 ** lb, "physics_log_nf": float(b["pg"].physics_only(X)[0]),
               "model": model, "pg_log_nf": float(b["pg"].predict(X)[0])}
        if "pimlp" in b:                                  # physics check: local life-load slope of the network
            from models_pinn import SLOPE_BAND
            out["pimlp_log_nf"] = float(b["pimlp"].predict(X)[0])
            out["pimlp_slope"] = float(b["pimlp"].local_slope(X)[0])
            out["slope_band"] = SLOPE_BAND[mode]
        lo_r, hi_r = self.ranges[mode]
        out["out_of_domain"] = [f for f in ("eq_amp_norm", "eq_amp_chord", "nonprop") if not (lo_r[f] <= X[f].iloc[0] <= hi_r[f])]
        th, s_amp, n_amp, th_star = critical_plane_profile(path, mode)
        out.update(theta=th, shear_amp=s_amp, normal_amp=n_amp, theta_star=th_star)
        if with_shap:
            sv, ev = tree_shap(b["pg"].res_, X)
            out["shap"], out["shap_base"] = sv[0], ev + out["physics_log_nf"]
        return out

    def sn_envelope(self, mode, props, template, a_range, ratio, phase_deg, n=30, model="pg", compare=()):
        """Sweep the axial amplitude over a_range (shear scales with `ratio`=b/a), 30 points, one batched model call."""
        b = self.b[mode]
        amps = np.geomspace(a_range[0], a_range[1], n)
        X = pd.concat([feature_row(make_path(template, a, a * ratio, phase_deg), props, mode, b["features"]) for a in amps],
                      ignore_index=True)
        pt = self._point(mode, X, model)
        lo, hi, _ = b["cqr"].predict_interval(X)
        lb = b["cqr"].lower_bound_95(X)
        df = pd.DataFrame({"axial_amp": amps, "eq_amp_chord": X["eq_amp_chord"], "log_nf": pt, "lo90": lo, "hi90": hi, "lb95": lb})
        for m in compare:                                 # extra point-model curves, e.g. to compare smooth vs stepwise
            if m != model and m in self.available_models(mode):
                df[f"log_nf_{m}"] = self._point(mode, X, m)
        return df

    def timed(self, mode, props, path, model="pg"):
        t = time.perf_counter(); self.predict(mode, props, path, model=model)
        return (time.perf_counter() - t) * 1000
