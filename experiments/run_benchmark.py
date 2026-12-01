"""Phases B-D on the official double-hold-out split: all 8 models (+ hybrid), strain (main) and stress (secondary).
Also: zero-leakage check (gate 1), monotonicity stress test (gate 2), saved models for the app."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from common import *  # noqa
from baselines import FatemiSocieItohBaseline, LogLinearPhysicsBaseline
from conformal import LOMOCQR
from metrics import evaluate_predictions
from models_sequence import fit_predict_sequence
from models_tabular import (AMPLITUDE_SCALED, LOAD_SEVERITY, PGResidualXGB, RF_GRID, XGB_GRID, make_rf, make_xgb,
                            make_xgb_mono, select_baseline, tune)


def leakage_checks(d, mode):
    tr_mat, te = set(d.meta_train["material"]), d.meta_test
    unseen = te[te.test_reason != "held-out loading"]
    ok_material = tr_mat.isdisjoint(set(unseen["material"]))
    ok_ids = not (set(ID_COLS) & set(d.features)) and not (set(ID_COLS) & set(d.X_train.columns))
    ok_loading = not set(d.meta_train.loading_type) & {d.summary["held_out_loading_type"]}
    assert ok_material, f"{mode}: held-out material appears in train"
    assert ok_ids, f"{mode}: identifier column used as feature"
    assert ok_loading, f"{mode}: held-out loading type appears in train"
    return {"mode": mode, "unseen_materials_disjoint_from_train": ok_material, "no_ID_COLS_in_features": ok_ids,
            "held_out_loading_absent_from_train": ok_loading, "n_features": len(d.features)}


def monotonicity_test(models: dict, X_pool: pd.DataFrame, features, n_cases=100, seed=0):
    """(a) plan sweep: scale ONLY eq_amp_chord x0.5..x2.0; (b) coherent sweep: scale every amplitude-type feature together."""
    rng = np.random.default_rng(seed)
    base = X_pool.iloc[rng.choice(len(X_pool), n_cases, replace=len(X_pool) < n_cases)].reset_index(drop=True)
    scales = np.geomspace(0.5, 2.0, 21)
    out = []
    for name, m in models.items():
        for sweep, cols in [("eq_amp_chord only", ["eq_amp_chord"]),
                            ("coherent amplitude scaling", [c for c in AMPLITUDE_SCALED if c in features])]:
            preds = np.zeros((n_cases, len(scales)))
            for j, s in enumerate(scales):
                Xs = base.copy()
                Xs[cols] = Xs[cols] * s
                preds[:, j] = m.predict(Xs[features])
            viol = (np.diff(preds, axis=1) > 1e-9).any(axis=1)         # life increased with load somewhere
            out.append({"model": name, "sweep": sweep, "n_cases": n_cases,
                        "violating_cases": int(viol.sum()), "violation_rate (%)": float(100 * viol.mean())})
    return out


def run_mode(mode, rows, preds_out, gates, mono_rows):
    d = load_split(mode)
    gates.append(leakage_checks(d, mode))
    X, y, Xt, yt = d.X_train, d.y_train, d.X_test, d.y_test
    g = d.meta_train["material"].to_numpy()
    feats = d.features
    P = {}
    with Timer(f"[{mode}] analytical baselines"):
        P["Basquin_Baseline"] = LogLinearPhysicsBaseline().fit(X, y).predict(Xt)
        fs = FatemiSocieItohBaseline(mode).fit(X, y)
        P["FatemiSocie_Itoh_Fit"] = fs.predict(Xt)
        save_json({"a": fs.a_, "b": fs.b_, "k_FS": fs.k_FS_, "alpha_NP": fs.alpha_NP_}, f"fs_itoh_params_{mode}.json")
    xg = dict(XGB_GRID) if not FAST else {"max_depth": [3], "learning_rate": [0.05], "n_estimators": [200]}
    rfg = dict(RF_GRID) if not FAST else {"max_depth": [8], "min_samples_leaf": [3], "max_features": [0.5]}
    tuned = {}
    with Timer(f"[{mode}] tune + fit RandomForest / XGBoost / XGB_Monotonic (GroupKFold on material)"):
        tuned["RandomForest"], t1 = tune(make_rf, rfg, X, y, g)
        tuned["XGBoost"], t2 = tune(make_xgb, xg, X, y, g)
        tuned["XGB_Monotonic"], t3 = tune(lambda p: make_xgb_mono(feats, p), xg, X, y, g)
        models = {"RandomForest": make_rf(tuned["RandomForest"]).fit(X, y),
                  "XGBoost": make_xgb(tuned["XGBoost"]).fit(X, y),
                  "XGB_Monotonic": make_xgb_mono(feats, tuned["XGB_Monotonic"]).fit(X, y)}
    with Timer(f"[{mode}] tune + fit PG_Residual_XGB"):
        base_name, base_cv = select_baseline(X, y, g, mode)
        tuned["PG_Residual_XGB"], t4 = tune(lambda p: PGResidualXGB(feats, base_name, mode, p), xg, X, y, g)
        models["PG_Residual_XGB"] = PGResidualXGB(feats, base_name, mode, tuned["PG_Residual_XGB"]).fit(X, y)
    pd.concat([pd.DataFrame(t).assign(model=n, mode=mode) for n, t in
               [("RandomForest", t1), ("XGBoost", t2), ("XGB_Monotonic", t3), ("PG_Residual_XGB", t4)]]
              ).to_csv(f"{RESULTS}/tuning_{mode}.csv", index=False)
    save_json({"tuned": tuned, "pg_baseline": base_name, "pg_baseline_cv_rmse": base_cv}, f"hyperparameters_{mode}.json")
    for n, m in models.items():
        P[n] = m.predict(Xt)
    # --- sequence models ---
    s = load_sequences(mode)
    allm = pd.read_csv(f"{find_processed_dir()}/{mode}_all.csv")
    assert (allm["load"].to_numpy() == s["load"]).all()
    grp = allm["material"].to_numpy()
    tr_i, te_i = np.where(s["split"] == "train")[0], np.where(s["split"] == "test")[0]
    assert (allm.loc[te_i, "load"].to_numpy() == d.meta_test["load"].to_numpy()).all()
    tab = allm[feats].to_numpy(float)
    for name, arch, kw in [("1D_CNN_Raw", "cnn", dict()), ("BiLSTM_Raw", "bilstm", dict(stride=4)),
                           ("Hybrid_CNN_Physics (extra)", "hybrid", dict(tab=tab))]:
        with Timer(f"[{mode}] {name}"):
            P[name] = fit_predict_sequence(arch, s["seq_norm"], s["props"], s["y"], grp, tr_i, te_i,
                                           seeds=SEEDS, max_epochs=EPOCHS, **kw)
    for n, p in P.items():
        rows.append(evaluate_predictions(yt, p, d.meta_test, model=n).assign(mode=mode))
    preds_out.append(pd.concat([d.meta_test[["load", "material_name", "loading_type", "test_reason"]].reset_index(drop=True),
                                pd.DataFrame({"y_true": yt}), pd.DataFrame(P)], axis=1).assign(mode=mode))
    # --- monotonicity (gate 2) ---
    pool = pd.concat([X, Xt]).reset_index(drop=True)
    mono_rows += [dict(r, mode=mode) for r in monotonicity_test(
        {"XGB_Monotonic": models["XGB_Monotonic"], "PG_Residual_XGB": models["PG_Residual_XGB"],
         "XGBoost (unconstrained, for contrast)": models["XGBoost"], "RandomForest (unconstrained, for contrast)": models["RandomForest"]},
        pool, feats)]
    # --- artefacts for the app ---
    with Timer(f"[{mode}] fit LOMO-CQR on train + save models"):
        cqr = LOMOCQR().fit(X, y, g)
    joblib.dump({"pg": models["PG_Residual_XGB"], "xgb_mono": models["XGB_Monotonic"], "cqr": cqr, "features": feats,
                 "mode": mode, "baseline": base_name, "train_materials": sorted(set(d.meta_train.material_name)),
                 "y_range": [float(y.min()), float(y.max())]}, f"{MODELS}/{mode}_bundle.joblib", compress=3)


def main():
    rows, preds, gates, mono = [], [], [], []
    for mode in ("strain", "stress"):
        run_mode(mode, rows, preds, gates, mono)
    bs = pd.concat(rows)[["mode", "model", "slice", "n", "RMSE_log", "MAE_log", "R2", "Factor_of_2 (%)", "Factor_of_3 (%)",
                          "Non_Conservative_Over2x (%)"]]
    bs.to_csv(f"{RESULTS}/benchmark_summary.csv", index=False)
    pd.concat(preds).to_csv(f"{RESULTS}/predictions_official.csv", index=False)
    pd.DataFrame(mono).to_csv(f"{RESULTS}/monotonicity_test.csv", index=False)
    save_json(gates, "gate1_leakage_checks.json")
    print(bs[bs.slice.isin(["all_test", "held-out material", "held-out loading"])].round(3).to_string())
    print(pd.DataFrame(mono).to_string())


if __name__ == "__main__":
    main()
