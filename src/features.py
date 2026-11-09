"""
Physics-informed features extracted from a multiaxial loading path.

Why not feed the raw 241x2 series to RF/XGBoost? Tree models can't learn rotation-
invariant quantities like "equivalent amplitude" or "how non-proportional is the path"
from raw time samples with ~900 rows. So we compute the quantities fatigue theory
says matter (syllabus Unit I: stress amplitude, mean stress, loading type) and let
the model weigh them.

Strain-controlled path: x = axial strain eps, y = shear strain gamma (engineering).
Stress-controlled path: x = axial stress sigma, y = shear stress tau (MPa).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import Sample, material_id

THETAS = np.deg2rad(np.arange(0, 180, 2.0))  # candidate critical planes


def _amp(v):  # half range
    return (v.max() - v.min()) / 2.0


def _mean(v):
    return (v.max() + v.min()) / 2.0


def _reversals(v, tol):
    d = np.diff(v)
    d = d[np.abs(d) > tol]
    return int(np.sum(np.sign(d[1:]) != np.sign(d[:-1]))) if len(d) > 1 else 0


def _longest_chord_half(P):
    """Minimum-circumscribed-like equivalent amplitude: half of the longest chord of the
    path in the von Mises-scaled plane (a standard way to define amplitude for
    non-proportional paths)."""
    d = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    return d.max() / 2.0


def _nonproportionality(P):
    """0 = proportional (straight-line path), 1 = circular path (90 deg out-of-phase,
    equal scaled amplitudes). Ratio of minor/major principal axis of the path."""
    Q = P - P.mean(0)
    ev = np.linalg.eigvalsh(np.cov(Q.T) + 1e-30 * np.eye(2))
    return float(np.sqrt(max(ev[0], 0) / max(ev[1], 1e-30)))


def _phase_deg(x, y):
    """Phase lag between channels from their first Fourier harmonic."""
    fx, fy = np.fft.rfft(x - x.mean())[1], np.fft.rfft(y - y.mean())[1]
    if abs(fx) < 1e-12 or abs(fy) < 1e-12:
        return 0.0  # uniaxial or pure torsion: phase undefined, treat as 0
    ph = np.degrees(np.angle(fy) - np.angle(fx))
    ph = (ph + 180) % 360 - 180
    return float(abs(ph))


def _critical_plane_strain(eps, gam, nu_eff):
    """Normal and shear strain on planes at angle theta for a thin-walled tube
    (eps_xx = eps, eps_yy = -nu*eps, gamma_xy = gam). Returns max over planes of the
    normal-strain amplitude and of the shear-strain amplitude."""
    c, s = np.cos(THETAS)[:, None], np.sin(THETAS)[:, None]
    exx, eyy = eps[None, :], -nu_eff * eps[None, :]
    gxy = gam[None, :]
    en = exx * c**2 + eyy * s**2 + gxy * s * c
    gn = -2 * (exx - eyy) * s * c + gxy * (c**2 - s**2)
    en_a = (en.max(1) - en.min(1)) / 2
    gn_a = (gn.max(1) - gn.min(1)) / 2
    i = int(np.argmax(gn_a))
    return en_a.max(), gn_a.max(), en.max(1)[i]  # last: max normal strain on max-shear plane


def _critical_plane_stress(sig, tau):
    c, s = np.cos(THETAS)[:, None], np.sin(THETAS)[:, None]
    sn = sig[None, :] * c**2 + 2 * tau[None, :] * s * c
    tn = -sig[None, :] * s * c + tau[None, :] * (c**2 - s**2)
    sn_a = (sn.max(1) - sn.min(1)) / 2
    tn_a = (tn.max(1) - tn.min(1)) / 2
    i = int(np.argmax(tn_a))
    return sn_a.max(), tn_a.max(), sn.max(1)[i]


def path_features(s: Sample) -> dict:
    x, y = s.path[:, 0], s.path[:, 1]
    strain = s.mode == "strain"
    k = np.sqrt(3.0)
    # von Mises scaling: strain plane (eps, gamma/sqrt3); stress plane (sigma, sqrt3*tau)
    P = np.c_[x, y / k] if strain else np.c_[x, y * k]

    xa, ya, xm, ym = _amp(x), _amp(y), _mean(x), _mean(y)
    f = {
        "axial_amp": xa, "shear_amp": ya, "axial_mean": xm, "shear_mean": ym,
        "shear_axial_ratio": ya / xa if xa > 1e-12 else 10.0,  # cap pure torsion
        "eq_amp_vm": np.sqrt(xa**2 + (ya / k) ** 2) if strain else np.sqrt(xa**2 + 3 * ya**2),
        "eq_amp_chord": _longest_chord_half(P),
        "nonprop": _nonproportionality(P),
        "phase_deg": _phase_deg(x, y),
        "path_len": float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))),
        "n_rev_axial": _reversals(x, 1e-9 * max(1, abs(x).max())),
        "n_rev_shear": _reversals(y, 1e-9 * max(1, abs(y).max())),
    }
    # path length relative to a proportional path with the same amplitude (=4*amp)
    f["path_len_ratio"] = f["path_len"] / (4 * f["eq_amp_chord"] + 1e-30)

    E_mpa = s.E * 1000.0
    if strain:
        cp_n, cp_s, cp_nmax = _critical_plane_strain(x, y, nu_eff=0.5)  # plastic incompressibility
        f.update({"cp_normal_amp": cp_n, "cp_shear_amp": cp_s, "cp_normal_max": cp_nmax})
        # pseudo-stress: amplitude * E normalized by strength (puts all alloys on one scale)
        f["eq_amp_norm"] = f["eq_amp_chord"] * E_mpa / s.YS
        f["eq_amp_norm_ts"] = f["eq_amp_chord"] * E_mpa / s.TS
        f["cp_shear_norm"] = cp_s * E_mpa / s.YS
        # Fatemi-Socie-like term with a stress proxy (elastic estimate, capped at TS)
        f["fs_like"] = cp_s * (1 + 0.5 * min(cp_nmax * E_mpa, s.TS) / s.YS)
    else:
        cp_n, cp_s, cp_nmax = _critical_plane_stress(x, y)
        f.update({"cp_normal_amp": cp_n, "cp_shear_amp": cp_s, "cp_normal_max": cp_nmax})
        f["eq_amp_norm"] = f["eq_amp_chord"] / s.YS
        f["eq_amp_norm_ts"] = f["eq_amp_chord"] / s.TS
        f["cp_shear_norm"] = cp_s / s.YS
        f["fs_like"] = cp_s / s.YS * (1 + 0.5 * cp_nmax / s.YS)
        f["mean_stress_norm"] = xm / s.TS
    return f


MATERIAL_COLS = ["E", "TS", "YS", "nu", "YS_TS"]


def build_table(samples: list[Sample]) -> pd.DataFrame:
    rows = []
    for s in samples:
        r = {"load": s.load, "mode": s.mode, "material": material_id(s),
             "E": s.E, "TS": s.TS, "YS": s.YS, "nu": s.nu, "YS_TS": s.YS / s.TS,
             "log_nf": s.log_nf}
        r.update(path_features(s))
        rows.append(r)
    return pd.DataFrame(rows)


def feature_columns(df: pd.DataFrame) -> list[str]:
    drop = {"load", "mode", "material", "log_nf"}
    return [c for c in df.columns if c not in drop and df[c].notna().all()]
