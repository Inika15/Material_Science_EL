"""Mechanistic validation (Phase G): TreeSHAP + physics ablations. Findings are *measured*, never assumed."""
from __future__ import annotations

import numpy as np
import pandas as pd

SHEAR_GROUP = ["shear_amp", "cp_shear_amp", "cp_shear_norm", "fs_like", "shear_axial_ratio"]
NONPROP_GROUP = ["nonprop", "phase_deg", "path_len_ratio", "n_rev_axial", "n_rev_shear"]
FEATURE_GROUPS = {
    "Critical-plane features": ["cp_normal_amp", "cp_shear_amp", "cp_normal_max", "cp_shear_norm", "fs_like"],
    "Non-proportionality & path geometry": ["nonprop", "phase_deg", "path_len", "n_rev_axial", "n_rev_shear", "path_len_ratio"],
    "Strength normalisation": ["eq_amp_norm", "eq_amp_norm_ts", "cp_shear_norm", "YS_TS"],
}


def tree_shap(xgb_model, X: pd.DataFrame):
    """Exact TreeSHAP values (n, p) and the expected value. Uses shap.TreeExplainer, falls back to XGBoost's own
    pred_contribs (the same algorithm) if the installed shap/xgboost pair disagrees."""
    try:
        import shap
        ex = shap.TreeExplainer(xgb_model)
        return np.asarray(ex.shap_values(X)), float(np.ravel(ex.expected_value)[0])
    except Exception:
        import xgboost as xgb
        c = xgb_model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        return c[:, :-1], float(c[0, -1])


def regime_table(sv: np.ndarray, X: pd.DataFrame, loading_type: pd.Series) -> pd.DataFrame:
    """Mean |SHAP| per feature for each loading regime (rows = features)."""
    a = pd.DataFrame(np.abs(sv), columns=X.columns)
    return a.groupby(loading_type.to_numpy()).mean().T


def group_share(tbl: pd.DataFrame, feats) -> pd.Series:
    """Share of total mean|SHAP| carried by a feature group, per regime."""
    return tbl.loc[[f for f in feats if f in tbl.index]].sum() / tbl.sum()
