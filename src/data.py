"""
Data loading for the Materials Cloud "Deep Learning Dataset for Metal Multiaxial
Fatigue Life Prediction".

Folder layout expected (DATA_DIR):
    data_all_strain-controlled.csv     label file: load, E, TS, YS, nu, Nf(log10)
    data_all_stress-controlled.csv
    All data_Strain/<load>.csv         241 x 2 time series: axial, shear
    All data_Stress/<load>.csv

Each loading-path file is one cycle sampled at 241 points:
    column 0 = axial strain (or axial stress, MPa)
    column 1 = shear strain (or shear stress, MPa)
Label Nf(label) is already log10(cycles to failure).
"""
from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

LABEL_FILES = {
    "strain": ("data_all_strain-controlled.csv", "All data_Strain"),
    "stress": ("data_all_stress-controlled.csv", "All data_Stress"),
}


@dataclass
class Sample:
    load: str        # name in the label file
    file: str        # matched path
    mode: str        # "strain" | "stress"
    E: float         # GPa
    TS: float        # MPa, tensile strength
    YS: float        # MPa, yield strength
    nu: float        # Poisson's ratio
    log_nf: float    # log10(Nf)
    path: np.ndarray # (241, 2)


MARKER = "data_all_strain-controlled.csv"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_data_dir(explicit: str | None = None) -> str:
    """Locate the raw dataset folder (the one holding data_all_*.csv and the two
    'All data_*' folders). Search order:
      1. --data argument   2. FATIGUE_DATA environment variable
      3. ./data, the project folder, its parent (the layout on your laptop)
      4. anywhere under /kaggle/input (Kaggle nests uploads unpredictably)"""
    cands = [explicit, os.environ.get("FATIGUE_DATA"),
             os.path.join(PROJECT_ROOT, "data"), PROJECT_ROOT,
             os.path.dirname(PROJECT_ROOT), os.getcwd()]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, MARKER)):
            return c
    for base in ("/kaggle/input", os.path.join(PROJECT_ROOT, "data")):
        if os.path.isdir(base):
            for root, _dirs, files in os.walk(base):
                if MARKER in files:
                    return root
    if explicit:
        raise FileNotFoundError(f"'{explicit}' does not contain {MARKER}")
    raise FileNotFoundError(
        f"Could not find the dataset ({MARKER}). Pass --data <folder>, set FATIGUE_DATA, "
        "or on Kaggle add the dataset via 'Add Input'.")


def _to_float(x) -> float:
    # label file contains values like "73. 4"
    return float(str(x).replace(" ", ""))


def _read_path(fp: str) -> np.ndarray:
    a = pd.read_csv(fp, header=None)
    a = a.dropna(axis=1, how="all")
    # a few files carry a stray third column (comments/scale); only the first two are the path
    return a.iloc[:, :2].astype(float).to_numpy()


def _match(name: str, files: list[str], fileset: set[str]) -> str | None:
    """Resolve a label-file name to an actual file name (dataset has a few naming slips)."""
    name = name.strip()
    for cand in (name, name + ".csv"):
        if cand in fileset:
            return cand
    # 6082-T6-P5B5.csv  ->  6082-T6-1-P5B5.csv  (match on unique specimen number P<n>)
    m = re.match(r"(6082-T6)-P(\d+)", name)
    if m:
        hits = [f for f in files if f.startswith(m.group(1)) and re.search(rf"-P{m.group(2)}[A-Z]", f)]
        if len(hits) == 1:
            return hits[0]
    close = difflib.get_close_matches(name, files, n=1, cutoff=0.92)
    return close[0] if close else None


def _nominal_numbers(name: str) -> list[float]:
    stem = re.sub(r"(csv)?\.csv$", "", name)
    return [float(v) for v in re.findall(r"(?<![A-Za-z])(\d+\.\d+|\d+)", stem)]


# --- data-quality corrections (found during EDA; see README "Data cleaning") ---
DROP = {
    # constant line, not a load cycle
    "5% chrome work roll steel-2-850.csv",
    # shear amplitude 0.0933 is ~50x its siblings (ASN2a family ~0.002-0.005): typo in source
    "PA38-T6-ASN2a-0.0019-0.0933.csv",
}
PERCENT_UNITS = {"SNCM630-R01.csv", "SNCM630-R02.csv", "SNCM630-R03.csv"}  # stored in %
# File holds a sibling specimen's path (copy-paste slip in the source). The file name gives
# the true (axial, shear) amplitudes; each channel is rescaled to match it.
RESCALE_TO = {
    "7075-T651-1-254.csv": (254.0, 0.0),            # contained the 327 MPa path
    "2198-T8-1-275csv.csv": (275.0, 0.0),           # contained the 327 MPa path
    "SM45C-bt-309-134-0.csv": (309.0, 134.0),       # contained the 372/93 path
    "CuZn37-NPR-0.0067-0.0111.csv": (0.0067, 0.0111),  # contained the 0.0057/0.0098 path
}


def clean_path(load: str, path: np.ndarray) -> tuple[np.ndarray | None, str | None]:
    """Returns (corrected path or None to drop, description of fix or None)."""
    if load in DROP:
        return None, "dropped"
    if load in PERCENT_UNITS:
        return path / 100.0, "percent->absolute"
    if load in RESCALE_TO:
        amps = (path.max(0) - path.min(0)) / 2
        tgt = np.array(RESCALE_TO[load])
        scale = np.where(amps > 1e-12, tgt / np.where(amps > 1e-12, amps, 1), 1.0)
        return path * scale, "copied-path rescaled to file-name amplitude"
    # Triangle-wave files generated with peak = (pi/2) x nominal amplitude (rate-matched
    # to a sine instead of amplitude-matched). Detect: every non-zero channel amplitude
    # equals pi/2 x a number in the file name.
    amps = (path.max(0) - path.min(0)) / 2
    nums = [n for n in _nominal_numbers(load) if n > 0]
    nz = [a for a in amps if a > 1e-12]
    if nz and nums and all(any(np.isclose(a, n * np.pi / 2, rtol=0.01) for n in nums) for a in nz):
        return path / (np.pi / 2), "pi/2 triangle-amplitude fix"
    return path, None


def load_dataset(data_dir: str, verbose: bool = True, clean: bool = True) -> list[Sample]:
    samples: list[Sample] = []
    fixes: list[tuple[str, str, str]] = []
    for mode, (label_file, folder) in LABEL_FILES.items():
        lab = pd.read_csv(os.path.join(data_dir, label_file), encoding="latin1")
        lab.columns = ["load", "E", "TS", "YS", "nu", "_blank", "log_nf"]
        files = sorted(os.listdir(os.path.join(data_dir, folder)))
        fileset = set(files)
        used, unmatched, fuzzy = set(), [], []
        for _, r in lab.iterrows():
            f = _match(str(r["load"]), files, fileset)
            if f is None or f in used:
                unmatched.append(r["load"])
                continue
            if f not in (str(r["load"]).strip(), str(r["load"]).strip() + ".csv"):
                fuzzy.append((r["load"], f))
            used.add(f)
            load = str(r["load"]).strip()
            path = _read_path(os.path.join(data_dir, folder, f))
            if clean:
                path, fix = clean_path(load, path)
                if fix:
                    fixes.append((mode, load, fix))
                if path is None:
                    continue
            samples.append(Sample(
                load=load, file=os.path.join(folder, f), mode=mode,
                E=_to_float(r["E"]), TS=_to_float(r["TS"]), YS=_to_float(r["YS"]),
                nu=_to_float(r["nu"]), log_nf=float(r["log_nf"]), path=path,
            ))
        if verbose:
            print(f"[{mode}] labels={len(lab)} matched={len(lab) - len(unmatched)} "
                  f"(renamed={len(fuzzy)}) unmatched={unmatched}")
    if verbose and clean:
        from collections import Counter
        print("cleaning:", dict(Counter(f[2] for f in fixes)))
    load_dataset.fixes = fixes
    return samples


def material_id(s: Sample) -> str:
    """Group key for leave-material-out validation.
    File prefixes are inconsistent (e.g. 'CA20S50P0.csv' has no material prefix), so the
    material is identified by its property tuple, which is unique per material/condition."""
    return f"{s.mode}|{s.E:g}|{s.TS:g}|{s.YS:g}|{s.nu:g}"
