# Topic 24: AI-Based Prediction of Material Failure Under Cyclic Loading

Dataset: *A Deep Learning Dataset for Metal Multiaxial Fatigue Life Prediction*
(Materials Cloud, CC BY 4.0). 1,167 tests on 42 metals, each with a one-cycle
loading path (241 points × [axial, shear]) and the target **log10(Nf)**, i.e. cycles to failure.

## Folder layout

```
fatigue_project/
  src/
    data.py            load label files + loading-path CSVs, match names, fix data errors
    features.py        physics-based features from each loading path
    prepare_data.py    builds the processed dataset and the train/test split (no training)
    load_processed.py  load_split("strain") -> X_train, y_train, X_test, y_test
  notebooks/
    kaggle_quickstart.ipynb   set-up + checks on Kaggle (no training)
  processed/           ready-to-train outputs, committed so teammates can start at once
  requirements.txt
```

## Quick start for teammates

The `processed/` folder is in the repo, so you can start working straight away:

```python
import sys; sys.path.append("src")
from load_processed import load_split
d = load_split("strain")          # d.X_train, d.y_train, d.X_test, d.y_test
```

`load_split` returns feature columns only, so the ID columns can't leak into a model.
`d.meta_test` holds the IDs and `test_reason` for scoring the two test groups separately.

## Running on Kaggle

1. **Raw data (once per team):** on Kaggle go to *Datasets → New Dataset* and upload the raw
   folder (`data_all_*.csv`, `All data_Strain/`, `All data_Stress/`) or the zip. Credit the
   source: it is CC BY 4.0.
2. **New notebook:** *File → Import Notebook* → `notebooks/kaggle_quickstart.ipynb`, then
   *Add Input* → your dataset.
3. **Code:** either turn *Settings → Internet* on and set `REPO_URL` in the first cell (a private
   repo needs a token in the URL), or upload the repo as a second Kaggle dataset and add it as an input.
4. **Run all.** The notebook finds the raw data anywhere under `/kaggle/input` and writes
   `processed/` (to `/kaggle/working/processed` if the code folder is read-only). It then runs checks.

Every package used here comes pre-installed on Kaggle. Nothing needs `pip install`.

## Re-creating `processed/` locally

```
pip install -r requirements.txt
python src/prepare_data.py
```

The script looks for the raw data in `./data`, in the project folder and in its parent, so on
your laptop it finds the dataset folder by itself. Otherwise pass `--data "<folder>"` or set
the `FATIGUE_DATA` environment variable. Output goes to `processed/` unless you pass `--out`.

## Train/test split

Strain-controlled and stress-controlled tests are kept as **separate datasets**: one is
measured in strain (dimensionless) and the other in stress (MPa).

TEST = all tests of **one held-out material** + all tests of **one held-out loading type**.
TRAIN = everything else. The model never sees that alloy or that path shape during training.

| | Held-out material | Held-out loading type | Train | Test |
|---|---|---|---|---|
| Strain-controlled | S460N structural steel (39 tests, all 6 loading types) | out-of-phase at intermediate angles (22.5°–60°) | 827 | 86 (9.4%) |
| Stress-controlled | LY12CZ aluminium (14 tests) | out-of-phase at intermediate angles | 210 | 42 (16.7%) |

The `test_reason` column (`held-out material` / `held-out loading` / `both`) lets you
score the two generalisation questions separately. To change the hold-out, pass e.g.
`--strain-material E355 --strain-loading torsion`.

Loading types (assigned automatically from the path in `prepare_data.py`):
`uniaxial`, `torsion`, `proportional`, `out-of-phase 90`, `out-of-phase (other angle)`,
`complex non-proportional` (box, butterfly, cross, step paths).

## Files in `processed/`

| File | What it is |
|---|---|
| `strain_train.csv`, `strain_test.csv` | Tabular features + `log_nf` target (for Linear / RF / XGBoost) |
| `strain_all.csv` | Same, all rows, with a `split` column |
| `strain_sequences.npz` | Raw paths for sequence models (1D-CNN / LSTM): `seq` (n,241,2), `seq_norm` (strength-normalised), `props` (E, TS, YS, ν), `y`, `split`, `load`. Row order matches `strain_all.csv` |
| `stress_*` | Same for stress-controlled tests |
| `split_summary.json` | Counts, loading-type mix, label ranges, feature list |
| `material_loading_counts.md` | Material × loading-type table |
| `data_cleaning_log.csv` | Every file that was corrected or dropped |

Columns `load`, `material_name`, `material`, `loading_type`, `split` and `test_reason` are
identifiers. **Do not use them as model inputs.** All remaining columns except `log_nf` are features.

## Features (per test)

* **Material:** E, TS (tensile strength), YS (yield strength), ν, YS/TS
* **Amplitude and mean:** axial and shear amplitude and mean, shear/axial ratio
* **Equivalent amplitude:** von Mises (`eq_amp_vm`), and the longest-chord equivalent for
  non-proportional paths (`eq_amp_chord`)
* **Non-proportionality:** `nonprop` (0 = straight-line path, 1 = circle), `phase_deg`,
  path length, number of reversals
* **Critical plane:** largest normal and shear strain/stress amplitude over all planes,
  plus a Fatemi–Socie-style term (`fs_like`)
* **Strength-normalised:** amplitude × E / YS (strain) or amplitude / YS (stress). This puts
  aluminium, steel and titanium on one scale.

## Data cleaning (all logged in `data_cleaning_log.csv`)

1. **36 files with triangle waveforms** had peaks at exactly π/2 × the amplitude given in the
   filename (GH4169, CuZn37 NPR3/NPR4, and 5%Cr roll steel series 1–2). This looks like a
   generation bug that matched the sine's peak *rate* instead of its amplitude. These were
   rescaled by 2/π.
2. **SNCM630-R01–R03** were stored in %. They were divided by 100.
3. **4 files contained a neighbouring specimen's path** (7075-T651-1-254, 2198-T8-1-275,
   SM45C-bt-309-134-0, CuZn37-NPR-0.0067-0.0111). They were rescaled to the filename amplitudes.
4. **2 files were dropped:** one constant line (5%Cr steel-2-850) and one shear amplitude
   about 50× its siblings (PA38-T6-ASN2a-0.0019-0.0933).
5. **45 stress-file names** in the label CSV did not match the folder (6082-T6, 2198-T8). They are
   matched automatically.

Final: 913 strain-controlled + 252 stress-controlled = 1,165 tests.
