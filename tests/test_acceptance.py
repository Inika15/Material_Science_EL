"""Acceptance gates for Phase 2. Run after `python experiments/run_all.py`:   pytest -q tests/"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
R = os.path.join(ROOT, "results")
from load_processed import ID_COLS, load_split  # noqa: E402

needs = lambda f: pytest.mark.skipif(not os.path.exists(os.path.join(R, f)), reason=f"{f} not generated yet")


@pytest.mark.parametrize("mode", ["strain", "stress"])
def test_gate1_zero_leakage(mode):
    d = load_split(mode)
    unseen = d.meta_test[d.meta_test.test_reason != "held-out loading"]
    assert set(d.meta_train["material"]).isdisjoint(set(unseen["material"]))
    assert not set(ID_COLS) & set(d.X_train.columns) and not set(ID_COLS) & set(d.features)
    assert d.summary["held_out_loading_type"] not in set(d.meta_train.loading_type)


@needs("monotonicity_test.csv")
def test_gate2_monotonicity():
    m = pd.read_csv(os.path.join(R, "monotonicity_test.csv"))
    c = m[m.model.isin(["XGB_Monotonic", "PG_Residual_XGB"])]
    assert len(c) == 8 and (c["violation_rate (%)"] == 0).all(), c


@needs("benchmark_summary.csv")
def test_gate3_benchmark_table():
    b = pd.read_csv(os.path.join(R, "benchmark_summary.csv"))
    need = {"Basquin_Baseline", "FatemiSocie_Itoh_Fit", "RandomForest", "XGBoost", "XGB_Monotonic", "PG_Residual_XGB", "1D_CNN_Raw", "BiLSTM_Raw"}
    for mode in ("strain", "stress"):
        s = b[b["mode"] == mode]
        assert need <= set(s.model), need - set(s.model)
        assert {"all_test", "held-out material", "held-out loading"} <= set(s.slice)


@needs("lomo_strain_by_material.csv")
def test_gate4_lomo():
    t = pd.read_csv(os.path.join(R, "lomo_strain_by_material.csv"))
    assert t.material_name.nunique() == 34
    assert os.path.exists(os.path.join(R, "figures", "lomo_strain_family_factor2.png"))
    assert pd.read_csv(os.path.join(R, "lomo_stress_by_material.csv")).material_name.nunique() == 8


@needs("conformal_coverage_audit.csv")
def test_gate5_conformal_audit_exists_and_complete():
    a = pd.read_csv(os.path.join(R, "conformal_coverage_audit.csv"))
    assert {"Naive_Split_Conformal", "LOMO_Split_Conformal", "LOMO_CQR"} <= set(a.method)
    assert {"official_test", "LOMO"} <= set(a.scope)


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "models", "strain_bundle.joblib")), reason="models not trained")
def test_gate6_app_smoke_and_latency():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "app", "streamlit_app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    from inference import FatigueEngine
    from mechanics import make_path
    E = FatigueEngine()
    props = E.presets["strain"]["S460N"]
    path = make_path("Out-of-Phase Ellipse", 0.004, 0.006, 90)
    E.predict("strain", props, path)                                   # warm-up
    t = sorted(E.timed("strain", props, path) for _ in range(20))
    t0 = time.perf_counter(); E.sn_envelope("strain", props, "Out-of-Phase Ellipse", (0.001, 0.02), 1.5, 90); sweep = time.perf_counter() - t0
    with open(os.path.join(R, "gate6_latency.json"), "w") as fh:
        json.dump({"predict_ms_median": float(np.median(t)), "predict_ms_p95": t[18], "sn_sweep_30pts_s": sweep}, fh, indent=2)
    assert np.median(t) < 200 and sweep < 1.0, (np.median(t), sweep)


@pytest.mark.parametrize("mode", ["strain", "stress"])
def test_pimlp_monotone_by_construction(mode):
    """Even a briefly trained PI-MLP must never predict a longer life when every load amplitude is scaled up together,
    nor when any single load-severity feature is increased: the guarantee comes from the architecture, not the data."""
    pytest.importorskip("torch")
    from models_pinn import PIMLP
    from models_tabular import LOAD_SEVERITY
    d = load_split(mode)
    m = PIMLP(d.features, mode, "pi", n_seeds=1, max_epochs=40, net_exclude=("E", "TS", "YS", "nu")).fit(
        d.X_train, d.y_train, d.meta_train["material"].to_numpy())
    base = pd.concat([d.X_train, d.X_test]).sample(60, random_state=0).reset_index(drop=True)
    for cols in [[c for c in d.features if c in LOAD_SEVERITY]] + [[c] for c in d.features if c in LOAD_SEVERITY]:
        prev = None
        for s in np.geomspace(0.5, 2.0, 8):
            X = base.copy(); X[cols] = X[cols] * s
            p = m.predict(X)
            if prev is not None:
                assert (p <= prev + 1e-6).all(), (cols, s)
            prev = p


@needs("monotonicity_test.csv")
def test_pimlp_and_blend_monotone_in_results():
    m = pd.read_csv(os.path.join(R, "monotonicity_test.csv"))
    c = m[m.model.isin(["PI_MLP", "Mono_Blend"])]
    if c.empty:
        pytest.skip("run_pimlp stage not run yet")
    assert len(c) == 4 * c["mode"].nunique() and (c["violation_rate (%)"] == 0).all(), c
