"""Unified fatigue-evaluation metrics (Phase B).

All errors are in log10(Nf) ("decades"). Every model is scored by `evaluate_predictions`, which
reports the same metrics on the same slices: all_test / held-out material / held-out loading /
each loading type.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LOG2 = float(np.log10(2.0))
LOG3 = float(np.log10(3.0))
LOG15 = float(np.log10(1.5))   # the tighter band most single-material papers report


def point_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    n = len(y)
    if n == 0:
        return {"n": 0}
    e = p - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "n": n,
        "RMSE_log": float(np.sqrt(np.mean(e ** 2))),
        "MAE_log": float(np.mean(np.abs(e))),
        "R2": float(1 - (e ** 2).sum() / ss_tot) if n > 1 and ss_tot > 0 else np.nan,
        "Factor_of_1.5 (%)": float(100 * np.mean(np.abs(e) <= LOG15)),
        "Factor_of_2 (%)": float(100 * np.mean(np.abs(e) <= LOG2)),
        "Factor_of_3 (%)": float(100 * np.mean(np.abs(e) <= LOG3)),
        # dangerous side: predicted life more than 2x the true life
        "Non_Conservative_Over2x (%)": float(100 * np.mean(e > LOG2)),
    }


def slice_masks(meta: pd.DataFrame) -> dict:
    """Boolean masks for the reporting slices (those that the metadata supports)."""
    m = {"all_test": np.ones(len(meta), bool)}
    if "test_reason" in meta:
        tr = meta["test_reason"].to_numpy()
        m["held-out material"] = np.isin(tr, ["held-out material", "both"])
        m["held-out loading"] = np.isin(tr, ["held-out loading", "both"])
    if "loading_type" in meta:
        lt = meta["loading_type"].to_numpy()
        for t in pd.unique(lt):
            m[f"loading_type: {t}"] = lt == t
    return m


def evaluate_predictions(y_true_log, y_pred_log, meta_test: pd.DataFrame, model: str | None = None) -> pd.DataFrame:
    y, p = np.asarray(y_true_log, float), np.asarray(y_pred_log, float)
    rows = []
    for name, mask in slice_masks(meta_test.reset_index(drop=True)).items():
        r = {"slice": name, **point_metrics(y[mask], p[mask])}
        if model is not None:
            r = {"model": model, **r}
        rows.append(r)
    return pd.DataFrame(rows)


def interval_metrics(y, lo, hi, lower_bound=None) -> dict:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    if len(y) == 0:
        return {"n": 0}
    w = hi - lo
    out = {
        "n": len(y),
        "Empirical_Coverage (%)": float(100 * np.mean((y >= lo) & (y <= hi))),
        "Mean_Interval_Width_log": float(w.mean()),
        "Median_Life_Ratio": float(np.median(10.0 ** w)),
    }
    lb = lo if lower_bound is None else np.asarray(lower_bound, float)
    out["Lower_Bound_Safety_Rate (%)"] = float(100 * np.mean(y >= lb))  # true Nf >= Nf,lower
    return out


def evaluate_intervals(y, lo, hi, meta_test: pd.DataFrame, lower_bound=None, model: str | None = None) -> pd.DataFrame:
    y = np.asarray(y, float)
    lb = None if lower_bound is None else np.asarray(lower_bound, float)
    rows = []
    for name, mask in slice_masks(meta_test.reset_index(drop=True)).items():
        r = {"slice": name, **interval_metrics(y[mask], np.asarray(lo)[mask], np.asarray(hi)[mask],
                                               None if lb is None else lb[mask])}
        if model is not None:
            r = {"method": model, **r}
        rows.append(r)
    return pd.DataFrame(rows)
