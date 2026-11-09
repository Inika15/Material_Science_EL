"""
One-line access to the preprocessed train/test split, for notebooks and training code.

    import sys; sys.path.append("src")            # or the path to this folder
    from load_processed import load_split, load_sequences

    d = load_split("strain")                       # or "stress"
    d.X_train, d.y_train, d.X_test, d.y_test       # features only; IDs are kept apart
    d.meta_test["test_reason"]                     # 'held-out material' / 'held-out loading' / 'both'

    s = load_sequences("strain")                   # raw paths for 1D-CNN / LSTM
    s["seq_norm"][s["split"] == "train"]           # (n, 241, 2)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ID_COLS = ["load", "material_name", "material", "loading_type", "split", "test_reason"]
TARGET = "log_nf"


def find_processed_dir(explicit: str | None = None) -> str:
    marker = "split_summary.json"
    cands = [explicit, os.environ.get("FATIGUE_PROCESSED"),
             "/kaggle/working/processed", os.path.join(PROJECT_ROOT, "processed")]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, marker)):
            return c
    if os.path.isdir("/kaggle/input"):
        for root, _d, files in os.walk("/kaggle/input"):
            if marker in files and "strain_train.csv" in files:
                return root
    raise FileNotFoundError("processed/ not found; run `python src/prepare_data.py` first.")


@dataclass
class Split:
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    meta_train: pd.DataFrame
    meta_test: pd.DataFrame
    features: list
    summary: dict


def load_split(mode: str = "strain", processed_dir: str | None = None) -> Split:
    assert mode in ("strain", "stress"), "mode must be 'strain' or 'stress'"
    p = find_processed_dir(processed_dir)
    with open(os.path.join(p, "split_summary.json")) as f:
        summary = json.load(f)[mode]
    tr = pd.read_csv(os.path.join(p, f"{mode}_train.csv"))
    te = pd.read_csv(os.path.join(p, f"{mode}_test.csv"))
    feats = summary["feature_columns"]
    return Split(tr[feats], tr[TARGET].to_numpy(), te[feats], te[TARGET].to_numpy(),
                 tr[ID_COLS], te[ID_COLS], feats, summary)


def load_sequences(mode: str = "strain", processed_dir: str | None = None) -> dict:
    p = find_processed_dir(processed_dir)
    z = np.load(os.path.join(p, f"{mode}_sequences.npz"))
    return {k: z[k] for k in z.files}
