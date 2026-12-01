"""Shared helpers for the experiment scripts. Run everything from the repo root: python experiments/run_all.py"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
MODELS = os.path.join(ROOT, "models")
for _d in (RESULTS, FIGS, MODELS):
    os.makedirs(_d, exist_ok=True)

FAST = os.environ.get("FAST") == "1"          # smoke-test mode: tiny grids / few epochs
SEEDS = (0,) if FAST else (0, 1, 2)
EPOCHS = 8 if FAST else 120

from load_processed import ID_COLS, TARGET, find_processed_dir, load_sequences, load_split  # noqa: E402

# Alloy family of every material_name in the dataset (assignment by metallurgy; CA-series steel and CP are
# best-guess labels from the names and are flagged in the README).
FAMILY = {
    **{m: "Carbon / low-alloy steel" for m in ["1045HR", "16MnR", "45mild", "CA-series steel", "E235", "E355", "HRB335",
                                                 "mild", "q235b", "S45C", "S460N", "SNCM630", "30CrMnSiA", "SM45C",
                                                 "5%Cr work roll steel"]},
    **{m: "Stainless steel" for m in ["1Cr18Ni9T", "304SS", "AISI 316L", "S347", "X5CrNi", "410"]},
    **{m: "Aluminium alloy" for m in ["2024", "6061", "7075", "Al5083", "PA38", "2198", "6082", "LY12CZ"]},
    **{m: "Titanium alloy" for m in ["BT9", "CP", "pureTi", "TC4"]},
    **{m: "Magnesium alloy" for m in ["AZ31B", "AZ61A", "ZK60"]},
    **{m: "Ni / Co superalloy" for m in ["GH4169", "Haynes188", "inconel718"]},
    "CuZn37": "Brass (CuZn37)",
}


def load_all(mode: str):
    """All rows of a mode (train+test) with ids; returns (df, feature_list)."""
    p = find_processed_dir()
    with open(os.path.join(p, "split_summary.json")) as f:
        feats = json.load(f)[mode]["feature_columns"]
    return pd.read_csv(os.path.join(p, f"{mode}_all.csv")), feats


def save_json(obj, name):
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


class Timer:
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {self.label} ...", flush=True)
        return self

    def __exit__(self, *a):
        print(f"    done in {time.time() - self.t:.1f}s", flush=True)
