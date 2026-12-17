"""FastAPI backend for the Fatigue Life Prediction Web Workbench.

Run:
    python app/server.py
or:
    uvicorn app.server:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import io
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from inference import POINT_MODELS, FatigueEngine  # noqa: E402
from mechanics import TEMPLATES, make_path, parse_custom_csv  # noqa: E402

RES = os.path.join(ROOT, "results")
PROC = os.path.join(ROOT, "processed")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

app = FastAPI(title="Multiaxial Fatigue Life Workbench", version="2.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_ENGINE: FatigueEngine | None = None


def get_engine() -> FatigueEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = FatigueEngine()
    return _ENGINE


class PredictRequest(BaseModel):
    mode: str = Field("strain", pattern="^(strain|stress)$")
    alloy: str = "S460N"
    E: float = Field(..., gt=0)
    TS: float = Field(..., gt=0)
    YS: float = Field(..., gt=0)
    nu: float = Field(..., gt=0, lt=0.5)
    template: str = "Out-of-Phase Ellipse"
    axial_amp: float = Field(0.004, ge=0)
    shear_amp: float = Field(0.006, ge=0)
    phase_deg: float = Field(90.0, ge=0, le=180)
    model: str = "pg"
    custom_path: list[list[float]] | None = None


class EnvelopeRequest(BaseModel):
    mode: str = Field("strain", pattern="^(strain|stress)$")
    E: float = Field(..., gt=0)
    TS: float = Field(..., gt=0)
    YS: float = Field(..., gt=0)
    nu: float = Field(..., gt=0, lt=0.5)
    template: str = "Out-of-Phase Ellipse"
    a_lo: float = Field(..., gt=0)
    a_hi: float = Field(..., gt=0)
    ratio: float = Field(1.5, ge=0)
    phase_deg: float = Field(90.0, ge=0, le=180)
    model: str = "pg"
    n: int = Field(30, ge=10, le=80)


def _read_csv_records(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path)
    return df.replace({np.nan: None}).to_dict(orient="records")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/metadata")
def metadata():
    eng = get_engine()
    modes_info: dict[str, Any] = {}
    for m in ("strain", "stress"):
        if m not in eng.b:
            continue
        b = eng.b[m]
        modes_info[m] = {
            "presets": eng.presets[m],
            "preset_order": list(eng.presets[m].keys()),
            "train_materials": sorted(list(b["train_materials"])),
            "baseline": str(b["baseline"]),
            "features": b["features"],
            "available_models": [
                {"id": k, "label": POINT_MODELS[k]} for k in eng.available_models(m)
            ],
        }
    return {
        "modes": modes_info,
        "templates": TEMPLATES,
    }


@app.post("/api/parse-csv")
async def parse_csv_endpoint(file: UploadFile = File(...)):
    try:
        raw = await file.read()
        df = pd.read_csv(io.BytesIO(raw), header=None)
        path = parse_custom_csv(df)
        return {
            "filename": file.filename,
            "n_points": int(len(path)),
            "axial_amp": float((path[:, 0].max() - path[:, 0].min()) / 2.0),
            "shear_amp": float((path[:, 1].max() - path[:, 1].min()) / 2.0),
            "path": path.tolist(),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc


@app.post("/api/predict")
def predict(req: PredictRequest):
    eng = get_engine()
    if req.mode not in eng.b:
        raise HTTPException(status_code=404, detail=f"Model bundle for '{req.mode}' not found.")

    props = {"E": req.E, "TS": req.TS, "YS": req.YS, "nu": req.nu}
    if req.custom_path is not None:
        path = np.asarray(req.custom_path, dtype=float)
        if path.ndim != 2 or path.shape[1] != 2 or len(path) < 3:
            raise HTTPException(status_code=400, detail="Custom path must be an (N, 2) array.")
    else:
        if req.template not in TEMPLATES:
            raise HTTPException(status_code=400, detail=f"Unknown template '{req.template}'.")
        path = make_path(req.template, req.axial_amp, req.shear_amp, req.phase_deg)

    if float(np.ptp(path[:, 0]) + np.ptp(path[:, 1])) == 0.0:
        raise HTTPException(status_code=400, detail="Loading path has zero amplitude.")

    t0 = time.perf_counter()
    res = eng.predict(req.mode, props, path, with_shap=True, model=req.model)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    feat_names = list(res["X"].columns)
    feat_vals = res["X"].iloc[0].to_numpy(float).tolist()
    shap_vals = np.asarray(res["shap"], dtype=float).tolist()

    b = eng.b[req.mode]
    is_custom = req.alloy == "Custom alloy"
    in_train = req.alloy in b["train_materials"]

    return {
        "latency_ms": round(latency_ms, 2),
        "mode": req.mode,
        "alloy": req.alloy,
        "alloy_status": "custom" if is_custom else ("train" if in_train else "held-out"),
        "baseline_name": str(b["baseline"]),
        "Nf": float(res["Nf"]),
        "log_nf": float(res["log_nf"]),
        "Nf_lo90": float(res["Nf_lo90"]),
        "Nf_hi90": float(res["Nf_hi90"]),
        "lo90": float(res["lo90"]),
        "hi90": float(res["hi90"]),
        "Nf_safe95": float(res["Nf_safe95"]),
        "log_lb95": float(res["log_lb95"]),
        "physics_log_nf": float(res["physics_log_nf"]),
        "physics_nf": float(10 ** res["physics_log_nf"]),
        "pg_log_nf": float(res["pg_log_nf"]),
        "pimlp_log_nf": float(res["pimlp_log_nf"]) if "pimlp_log_nf" in res else None,
        "pimlp_slope": float(res["pimlp_slope"]) if "pimlp_slope" in res else None,
        "slope_band": list(res["slope_band"]) if "slope_band" in res else None,
        "out_of_domain": res["out_of_domain"],
        "path": path.tolist(),
        "theta": np.asarray(res["theta"], dtype=float).tolist(),
        "shear_amp_profile": np.asarray(res["shear_amp"], dtype=float).tolist(),
        "normal_amp_profile": np.asarray(res["normal_amp"], dtype=float).tolist(),
        "theta_star": float(res["theta_star"]),
        "features": [
            {"name": n, "value": v, "shap": s}
            for n, v, s in zip(feat_names, feat_vals, shap_vals)
        ],
        "shap_base": float(res["shap_base"]),
    }


@app.post("/api/envelope")
def envelope(req: EnvelopeRequest):
    eng = get_engine()
    if req.mode not in eng.b:
        raise HTTPException(status_code=404, detail=f"Model bundle for '{req.mode}' not found.")
    if req.a_hi <= req.a_lo:
        raise HTTPException(status_code=400, detail="Upper amplitude must be greater than lower amplitude.")

    props = {"E": req.E, "TS": req.TS, "YS": req.YS, "nu": req.nu}
    avail = eng.available_models(req.mode)
    t0 = time.perf_counter()
    sn = eng.sn_envelope(
        req.mode,
        props,
        req.template,
        (req.a_lo, req.a_hi),
        req.ratio,
        req.phase_deg,
        n=req.n,
        model=req.model,
        compare=tuple(k for k in avail if k != req.model),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "latency_ms": round(dt_ms, 2),
        "rows": sn.replace({np.nan: None}).to_dict(orient="records"),
    }


@app.get("/api/benchmarks")
def benchmarks(mode: str = "strain"):
    bs = _read_csv_records(os.path.join(RES, "benchmark_summary.csv"))
    pr = _read_csv_records(os.path.join(RES, "predictions_official.csv"))
    lm = _read_csv_records(os.path.join(RES, f"lomo_predictions_{mode}.csv"))
    lomo_overall = _read_csv_records(os.path.join(RES, f"lomo_{mode}_overall.csv"))
    ca = _read_csv_records(os.path.join(RES, "conformal_coverage_audit.csv"))
    mono = _read_csv_records(os.path.join(RES, "monotonicity_test.csv"))
    feat_ablation = _read_csv_records(os.path.join(RES, f"feature_group_ablation_{mode}.csv"))

    return JSONResponse(
        {
            "benchmark_summary": [r for r in bs if r.get("mode") == mode],
            "predictions_official": [r for r in pr if r.get("mode") == mode],
            "lomo_predictions": lm,
            "lomo_overall": lomo_overall,
            "conformal_audit": [r for r in ca if r.get("mode") == mode],
            "monotonicity_test": [r for r in mono if r.get("mode") == mode],
            "feature_ablation": feat_ablation,
        }
    )


@app.get("/api/audit")
def audit():
    log = _read_csv_records(os.path.join(PROC, "data_cleaning_log.csv"))
    mag = _read_csv_records(os.path.join(RES, "data_audit_corruption_magnitude.csv"))
    ab_pooled = _read_csv_records(os.path.join(RES, "cleaning_ablation_pooled.csv"))
    ab_official = _read_csv_records(os.path.join(RES, "cleaning_ablation_official_split.csv"))
    return {
        "cleaning_log": log,
        "corruption_magnitude": mag,
        "ablation_pooled": ab_pooled,
        "ablation_official": ab_official,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False, app_dir=os.path.dirname(__file__))
