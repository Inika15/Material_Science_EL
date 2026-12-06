"""Phase C: data-cleaning impact. Re-creates the UNCLEANED data from the cleaned arrays by inverting the logged fixes
(pi/2 triangle-wave inflation x pi/2; SNCM630 percent units x 100), recomputes every feature from the corrupted
path with the project's own feature code, and compares models trained/evaluated on dirty vs clean data.
Not reconstructable without the raw files (and therefore excluded): the 4 'copied-path' rows and the 2 dropped rows."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import *  # noqa
from data import Sample
from features import path_features
from metrics import LOG2, point_metrics
from models_tabular import make_xgb

INVERT = {"pi/2 triangle-amplitude fix": np.pi / 2, "percent->absolute": 100.0}
# cp_normal_max (and fs_like, built from it) takes the normal strain on the max-shear plane; when two planes tie for
# max shear (e.g. symmetric paths), np.argmax's pick depends on the last-bit rounding of the numpy/BLAS build.
TIE_SENSITIVE = {"cp_normal_max", "fs_like"}
ATOL = 1e-6  # near-zero features (e.g. nonprop of a straight path) come out as ~1e-8 noise that differs by build


def _matches(f, row, cols):
    cols = [c for c in cols if c in f]
    return np.allclose([f[c] for c in cols], row[cols].to_numpy(float), rtol=1e-5, atol=ATOL)


def build_dirty(mode):
    df, feats = load_all(mode)
    s = load_sequences(mode)
    assert (s["load"] == df["load"].to_numpy()).all()
    log = pd.read_csv(f"{find_processed_dir()}/data_cleaning_log.csv")
    log = log[log["mode"] == mode].set_index("load")["fix"]
    Xd, affected, fixtype = df[feats].copy(), np.zeros(len(df), bool), np.array([""] * len(df), dtype=object)
    # sanity: recomputing features from the cleaned path must reproduce the shipped table
    for i in np.random.default_rng(0).choice(len(df), 12, replace=False):
        r = df.iloc[i]
        f = path_features(Sample(r["load"], "", mode, r.E, r.TS, r.YS, r.nu, r.log_nf, s["seq"][i].astype(float)))
        assert _matches(f, r, [c for c in feats if c not in TIE_SENSITIVE]), \
            "feature recomputation does not reproduce processed/*.csv"
    infl = []
    for i, r in df.iterrows():
        fx = log.get(r["load"])
        if fx in INVERT:
            # every row we corrupt must recompute exactly (tie-sensitive columns included), so dirty-vs-clean
            # differences come only from the inverted fix, not from platform rounding
            fc = path_features(Sample(r["load"], "", mode, r.E, r.TS, r.YS, r.nu, r.log_nf, s["seq"][i].astype(float)))
            assert _matches(fc, r, feats), f"clean features of {r['load']} do not reproduce processed/*.csv"
            f = path_features(Sample(r["load"], "", mode, r.E, r.TS, r.YS, r.nu, r.log_nf, s["seq"][i].astype(float) * INVERT[fx]))
            Xd.loc[i, [c for c in feats if c in f]] = [f[c] for c in feats if c in f]
            affected[i], fixtype[i] = True, fx
            infl.append({"mode": mode, "load": r["load"], "material_name": r["material_name"], "fix": fx,
                         "eq_amp_chord_dirty/clean": f["eq_amp_chord"] / df.loc[i, "eq_amp_chord"],
                         "log10_error_in_eq_amp_norm": float(np.log10(f["eq_amp_norm"] / df.loc[i, "eq_amp_norm"]))})
    return df, feats, Xd, affected, fixtype, pd.DataFrame(infl)


def m(y, p):
    q = point_metrics(y, p)
    return q["RMSE_log"], q["Factor_of_2 (%)"], q["Non_Conservative_Over2x (%)"]


def main():
    summary, per_alloy, boot_rows, audit = [], [], [], []
    for mode in ("strain", "stress"):
        df, feats, Xd, aff, fixtype, infl = build_dirty(mode)
        audit.append(infl)
        y, g = df[TARGET].to_numpy(), df["material"].to_numpy()
        Xc = df[feats]
        tr = (df["split"] == "train").to_numpy()
        # (1) official split: effect of dirty training data / fully uncleaned pipeline on the SAME held-out test
        mc = make_xgb().fit(Xc[tr], y[tr])
        md = make_xgb().fit(Xd[tr], y[tr])
        te = ~tr
        for label, pred in [("clean train -> clean test", mc.predict(Xc[te])),
                            ("dirty train -> clean test", md.predict(Xc[te])),
                            ("dirty train -> dirty test (uncleaned pipeline)", md.predict(Xd[te]))]:
            r, f2, ov = m(y[te], pred)
            summary.append({"mode": mode, "experiment": "official split, all test rows", "setting": label, "n": int(te.sum()),
                            "RMSE_log": r, "Factor_of_2 (%)": f2, "Non_Conservative_Over2x (%)": ov})
        # (2) LOMO on each affected alloy
        bad_mats = pd.unique(df.loc[aff, "material_name"])
        pooled = {k: [] for k in ("y", "c", "dt", "dd", "aff")}
        for name in bad_mats:
            te = (df["material_name"] == name).to_numpy()
            trn = ~te
            mc2, md2 = make_xgb().fit(Xc[trn], y[trn]), make_xgb().fit(Xd[trn], y[trn])
            p_c, p_dt, p_dd = mc2.predict(Xc[te]), md2.predict(Xc[te]), md2.predict(Xd[te])
            p_in = mc2.predict(Xd[te])                      # clean model, corrupted inputs only
            a = aff[te]
            for sub, mask in [("all rows of alloy", np.ones(te.sum(), bool)), ("only the corrupted rows", a)]:
                row = {"mode": mode, "material_name": name, "rows": sub, "n": int(mask.sum())}
                for lab, p in [("clean", p_c), ("dirty-train", p_dt), ("uncleaned pipeline", p_dd), ("corrupted inputs only", p_in)]:
                    r, f2, ov = m(y[te][mask], p[mask])
                    row.update({f"RMSE[{lab}]": r, f"Fo2[{lab}]": f2})
                row["dRMSE[uncleaned-clean]"] = row["RMSE[uncleaned pipeline]"] - row["RMSE[clean]"]
                row["dFo2[uncleaned-clean] (pp)"] = row["Fo2[uncleaned pipeline]"] - row["Fo2[clean]"]
                per_alloy.append(row)
            pooled["y"].append(y[te]); pooled["c"].append(p_c); pooled["dd"].append(p_dd); pooled["aff"].append(a)
        # pooled over affected alloys, with a bootstrap CI on the RMSE increase
        Y, C, D, A = (np.concatenate(pooled[k]) for k in ("y", "c", "dd", "aff"))
        rng = np.random.default_rng(0)
        for sub, mask in [("all rows of affected alloys", np.ones(len(Y), bool)), ("only the corrupted rows", A)]:
            yy, cc, dd = Y[mask], C[mask], D[mask]
            d_rmse = np.sqrt(np.mean((dd - yy) ** 2)) - np.sqrt(np.mean((cc - yy) ** 2))
            bs = []
            for _ in range(500):
                i = rng.integers(0, len(yy), len(yy))
                bs.append(np.sqrt(np.mean((dd[i] - yy[i]) ** 2)) - np.sqrt(np.mean((cc[i] - yy[i]) ** 2)))
            boot_rows.append({"mode": mode, "affected alloys": ", ".join(bad_mats), "rows": sub, "n": int(mask.sum()),
                              "RMSE clean": float(np.sqrt(np.mean((cc - yy) ** 2))),
                              "RMSE uncleaned": float(np.sqrt(np.mean((dd - yy) ** 2))), "dRMSE": float(d_rmse),
                              "dRMSE 95% CI low": float(np.percentile(bs, 2.5)), "dRMSE 95% CI high": float(np.percentile(bs, 97.5)),
                              "Fo2 clean (%)": float(100 * np.mean(np.abs(cc - yy) <= LOG2)),
                              "Fo2 uncleaned (%)": float(100 * np.mean(np.abs(dd - yy) <= LOG2))})
    pd.DataFrame(summary).to_csv(f"{RESULTS}/cleaning_ablation_official_split.csv", index=False)
    pd.DataFrame(per_alloy).to_csv(f"{RESULTS}/cleaning_ablation_by_alloy.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(f"{RESULTS}/cleaning_ablation_pooled.csv", index=False)
    a = pd.concat(audit)
    a.to_csv(f"{RESULTS}/data_audit_corruption_magnitude.csv", index=False)
    log = pd.read_csv(f"{find_processed_dir()}/data_cleaning_log.csv")
    log.groupby(["mode", "fix"]).size().rename("n_files").reset_index().to_csv(f"{RESULTS}/data_audit_summary.csv", index=False)
    print(pd.DataFrame(summary).round(3).to_string()); print(pd.DataFrame(boot_rows).round(3).to_string())
    print(a.groupby(["mode", "fix"]).agg(n=("load", "size"), amp_ratio=("eq_amp_chord_dirty/clean", "mean")).round(3))


if __name__ == "__main__":
    main()
