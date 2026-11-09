"""
Preprocess the multiaxial fatigue dataset and create the hold-out split.
No model training happens here.

    python src/prepare_data.py                       # finds the data by itself
    python src/prepare_data.py --data "<dataset folder>" --out processed

On Kaggle the raw data is found anywhere under /kaggle/input, and output goes to
<project>/processed if writable, otherwise /kaggle/working/processed.

Split rule (per control mode, strain and stress are kept separate because one is in
strain units and the other in MPa):
    TEST  = every sample of ONE held-out material  +  every sample of ONE held-out
            loading type (from any material)
    TRAIN = everything else
So the test set asks two questions at once:
    1. Can the model predict a material it has never seen?
    2. Can it predict a loading path shape it has never seen?
`test_reason` records why each test row is in the test set, so the two can be
scored separately later.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from data import PROJECT_ROOT, find_data_dir, load_dataset  # noqa: E402
from features import build_table  # noqa: E402


def default_out_dir() -> str:
    target = os.path.join(PROJECT_ROOT, "processed")
    probe = target if os.path.isdir(target) else PROJECT_ROOT
    if os.access(probe, os.W_OK):
        return target
    if os.path.isdir("/kaggle/working"):  # project attached as a read-only Kaggle input
        return "/kaggle/working/processed"
    return os.path.join(os.getcwd(), "processed")


def _markdown(t: pd.DataFrame) -> str:
    try:
        return t.to_markdown()
    except ImportError:  # 'tabulate' not installed
        return "```\n" + t.to_string() + "\n```"

DEFAULT_HOLDOUT = {
    # mode: (material name, loading type)
    "strain": ("S460N", "out-of-phase (other angle)"),
    "stress": ("LY12CZ", "out-of-phase (other angle)"),
}

LOADING_TYPES = [
    "uniaxial",                     # tension-compression only
    "torsion",                      # shear only
    "proportional",                 # both channels, in phase (straight-line path)
    "out-of-phase 90",              # 90 deg phase shift (circle/ellipse)
    "out-of-phase (other angle)",   # 22.5, 30, 45, 60 deg... phase shift
    "complex non-proportional",     # box, butterfly, cross, step paths, etc.
]


def loading_type(r) -> str:
    ax, sh = r.axial_amp > 1e-12, r.shear_amp > 1e-12
    if ax and not sh:
        return "uniaxial"
    if sh and not ax:
        return "torsion"
    if r.nonprop < 0.05:
        return "proportional"
    simple = r.n_rev_axial <= 2 and r.n_rev_shear <= 2  # one sinusoid-like cycle per channel
    if simple and abs(r.phase_deg - 90) < 5:
        return "out-of-phase 90"
    if simple:
        return "out-of-phase (other angle)"
    return "complex non-proportional"


def material_name(load: str) -> str:
    head = load.split("-")[0].strip()
    if re.match(r"^C[AS]\d", head):        # files like CA20S50P0.csv carry no alloy name
        return "CA-series steel"
    if load.startswith("5% chrome"):
        return "5%Cr work roll steel"
    return head


def main(data_dir: str | None = None, out: str | None = None, holdout: dict | None = None):
    data_dir = find_data_dir(data_dir)
    out = out or default_out_dir()
    holdout = holdout or DEFAULT_HOLDOUT
    print("data  :", data_dir)
    print("output:", out)
    os.makedirs(out, exist_ok=True)
    samples = load_dataset(data_dir)
    df = build_table(samples)
    # one readable name per material id (most common file prefix within the group)
    df["material_name"] = df["load"].map(material_name)
    df["material_name"] = df.groupby("material")["material_name"].transform(
        lambda s: s.value_counts().index[0])
    df["loading_type"] = df.apply(loading_type, axis=1)

    summary = {}
    for mode in ("strain", "stress"):
        mat, lt = holdout[mode]
        d = df[df["mode"] == mode].copy()
        if mat not in set(d["material_name"]):
            raise SystemExit(f"{mode}: material '{mat}' not found; options: "
                             f"{sorted(d.material_name.unique())}")
        is_mat, is_lt = d["material_name"].eq(mat), d["loading_type"].eq(lt)
        d["split"] = np.where(is_mat | is_lt, "test", "train")
        d["test_reason"] = np.select(
            [is_mat & is_lt, is_mat, is_lt], ["both", "held-out material", "held-out loading"], "train")

        meta = ["load", "material_name", "material", "loading_type", "split", "test_reason"]
        feats = [c for c in d.columns if c not in meta + ["mode", "log_nf"] and d[c].notna().all()]
        d = d[meta + feats + ["log_nf"]]
        d.to_csv(os.path.join(out, f"{mode}_all.csv"), index=False)
        d[d.split == "train"].to_csv(os.path.join(out, f"{mode}_train.csv"), index=False)
        d[d.split == "test"].to_csv(os.path.join(out, f"{mode}_test.csv"), index=False)

        # raw sequences for sequence models (1D-CNN / LSTM), same order as {mode}_all.csv
        S = {s.load: s for s in samples if s.mode == mode}
        seq = np.stack([S[n].path for n in d["load"]])                  # (n, 241, 2)
        props = d[["E", "TS", "YS", "nu"]].to_numpy(float)
        if mode == "strain":   # pseudo-stress / yield: puts all alloys on one scale
            seq_norm = seq * (props[:, 0] * 1000 / props[:, 2])[:, None, None]
        else:                  # stress / yield
            seq_norm = seq / props[:, 2][:, None, None]
        np.savez_compressed(os.path.join(out, f"{mode}_sequences.npz"),
                            seq=seq, seq_norm=seq_norm, props=props,
                            prop_names=np.array(["E_GPa", "TS_MPa", "YS_MPa", "nu"]),
                            y=d["log_nf"].to_numpy(), split=d["split"].to_numpy().astype(str),
                            load=d["load"].to_numpy().astype(str))

        tr, te = d[d.split == "train"], d[d.split == "test"]
        summary[mode] = {
            "held_out_material": mat, "held_out_loading_type": lt,
            "n_total": int(len(d)), "n_train": int(len(tr)), "n_test": int(len(te)),
            "test_fraction": round(len(te) / len(d), 3),
            "test_breakdown": te["test_reason"].value_counts().to_dict(),
            "n_materials_train": int(tr.material.nunique()),
            "feature_columns": feats,
            "train_loading_types": tr["loading_type"].value_counts().to_dict(),
            "test_loading_types": te["loading_type"].value_counts().to_dict(),
            "log_nf_range_train": [round(tr.log_nf.min(), 3), round(tr.log_nf.max(), 3)],
            "log_nf_range_test": [round(te.log_nf.min(), 3), round(te.log_nf.max(), 3)],
        }
        print(f"[{mode}] train={len(tr)} test={len(te)} ({summary[mode]['test_breakdown']})")

    pd.DataFrame(load_dataset.fixes, columns=["mode", "load", "fix"]).to_csv(
        os.path.join(out, "data_cleaning_log.csv"), index=False)
    # overview tables: material x loading type counts
    with open(os.path.join(out, "material_loading_counts.md"), "w") as f:
        for mode in ("strain", "stress"):
            t = pd.crosstab(df[df["mode"] == mode]["material_name"],
                            df[df["mode"] == mode]["loading_type"], margins=True)
            f.write(f"\n### {mode}-controlled\n\n{_markdown(t)}\n")
    with open(os.path.join(out, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("saved to", os.path.abspath(out))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="raw dataset folder (auto-detected if omitted)")
    ap.add_argument("--out", default=None, help="output folder (default: <project>/processed)")
    ap.add_argument("--strain-material", default=DEFAULT_HOLDOUT["strain"][0])
    ap.add_argument("--strain-loading", default=DEFAULT_HOLDOUT["strain"][1], choices=LOADING_TYPES)
    ap.add_argument("--stress-material", default=DEFAULT_HOLDOUT["stress"][0])
    ap.add_argument("--stress-loading", default=DEFAULT_HOLDOUT["stress"][1], choices=LOADING_TYPES)
    a = ap.parse_args()
    main(a.data, a.out, {"strain": (a.strain_material, a.strain_loading),
                         "stress": (a.stress_material, a.stress_loading)})
