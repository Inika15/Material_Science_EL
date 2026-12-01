"""Loading-path templates, critical-plane profile and feature extraction for the Digital Fatigue Lab.

The features are computed with the SAME code (`features.path_features`) used to build processed/*.csv, so a path built
in the app is described exactly like a dataset row. Templates are idealised (the dataset's own box / butterfly / cross
paths may differ in detail)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import Sample
from features import THETAS, path_features

N_PTS = 241
TEMPLATES = ["Uniaxial", "Pure Torsion", "In-Phase Proportional", "Out-of-Phase Ellipse", "Box Path", "Butterfly", "Cross"]


def _polyline(vertices, n=N_PTS):
    v = np.asarray(vertices, float)
    seg = np.linalg.norm(np.diff(v, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    u = np.linspace(0, s[-1], n)
    return np.c_[np.interp(u, s, v[:, 0]), np.interp(u, s, v[:, 1])]


def make_path(template: str, a: float, b: float, phase_deg: float = 90.0, n: int = N_PTS) -> np.ndarray:
    """One loading cycle, shape (n, 2) = [axial, shear]. a = axial amplitude, b = shear amplitude."""
    t = np.linspace(0, 2 * np.pi, n)
    if template == "Uniaxial":
        return np.c_[a * np.sin(t), np.zeros(n)]
    if template == "Pure Torsion":
        return np.c_[np.zeros(n), b * np.sin(t)]
    if template == "In-Phase Proportional":
        return np.c_[a * np.sin(t), b * np.sin(t)]
    if template == "Out-of-Phase Ellipse":
        return np.c_[a * np.sin(t), b * np.sin(t - np.deg2rad(phase_deg))]
    if template == "Box Path":
        return _polyline([(a, b), (-a, b), (-a, -b), (a, -b), (a, b)], n)
    if template == "Butterfly":
        return np.c_[a * np.sin(t), b * np.sin(2 * t)]
    if template == "Cross":
        return _polyline([(0, 0), (a, 0), (-a, 0), (0, 0), (0, b), (0, -b), (0, 0)], n)
    raise ValueError(template)


def parse_custom_csv(df: pd.DataFrame) -> np.ndarray:
    a = df.select_dtypes("number").dropna(axis=1, how="all").to_numpy(float)
    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError("need two numeric columns: axial, shear")
    a = a[:, :2]
    if len(a) != N_PTS:                                     # resample to 241 points by arc index
        x = np.linspace(0, 1, len(a)); xn = np.linspace(0, 1, N_PTS)
        a = np.c_[np.interp(xn, x, a[:, 0]), np.interp(xn, x, a[:, 1])]
    return a


def feature_row(path: np.ndarray, props: dict, mode: str, features: list) -> pd.DataFrame:
    """props = {E (GPa), TS, YS (MPa), nu}. Returns a 1-row DataFrame in the model's feature order."""
    s = Sample("custom", "", mode, props["E"], props["TS"], props["YS"], props["nu"], float("nan"), np.asarray(path, float))
    f = path_features(s)
    f.update({"E": props["E"], "TS": props["TS"], "YS": props["YS"], "nu": props["nu"], "YS_TS": props["YS"] / props["TS"]})
    return pd.DataFrame([{k: float(f[k]) for k in features}])


def critical_plane_profile(path: np.ndarray, mode: str):
    """Shear and normal amplitude on every candidate plane (0-178 deg, step 2) - same formulas as features.py."""
    x, y = path[:, 0], path[:, 1]
    c, s = np.cos(THETAS)[:, None], np.sin(THETAS)[:, None]
    if mode == "strain":
        exx, eyy, gxy = x[None, :], -0.5 * x[None, :], y[None, :]
        n = exx * c ** 2 + eyy * s ** 2 + gxy * s * c
        sh = -2 * (exx - eyy) * s * c + gxy * (c ** 2 - s ** 2)
    else:
        n = x[None, :] * c ** 2 + 2 * y[None, :] * s * c
        sh = -x[None, :] * s * c + y[None, :] * (c ** 2 - s ** 2)
    n_amp, s_amp = (n.max(1) - n.min(1)) / 2, (sh.max(1) - sh.min(1)) / 2
    i = int(np.argmax(s_amp))
    return np.rad2deg(THETAS), s_amp, n_amp, float(np.rad2deg(THETAS[i]))
