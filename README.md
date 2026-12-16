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

---

# Phase 2: physics-guided, uncertainty-aware fatigue prediction

Reproduce everything: `python experiments/run_all.py` (about 45 to 60 min on one CPU core; `FAST=1` for a smoke test).
Tests: `pytest -q tests/` (10 checks). App: `streamlit run app/streamlit_app.py`.
All numbers below come from `results/*.csv`; nothing is hand-typed into the app.

## Headline results (read these first)

**1. The official split flatters every model.** The held-out alloy (S460N) is an easy steel. Leave-one-material-out (LOMO)
over all 34 strain alloys is the honest estimate (factor-of-2 hit rate, pooled):

| Model | Official split | LOMO (34 alloys) |
|---|---|---|
| RandomForest | 86.0% | 59.6% |
| XGB_Monotonic | 89.5% | 57.4% |
| PG_Residual_XGB | 80.2% | 51.9% |
| 1D_CNN_Raw | 64.0% | 44.8% |
| BiLSTM_Raw | 64.0% | 43.5% |
| Basquin baseline | 50.0% | 43.3% |
| Fatemi-Socie + Itoh fit | 32.6% | 38.9% |

**2. Engineered physics features beat end-to-end deep learning on raw loops** in both settings. This is the supported claim.
**3. The physics-guided residual model is not the most accurate.** It is only the safest on the official strain test
(4.7% non-conservative over-prediction by more than 2x). It is worse than plain XGBoost in LOMO.
**4. Stress-controlled data (7 training alloys) is too small for any model**: every model is 25 to 50% within factor-of-2.
Treat it as a secondary, cautionary result. Lowest LOMO RMSE there is the Fatemi-Socie fit (0.60).
**5. The classical Fatemi-Socie + Itoh fit finds no non-proportional hardening** in strain (fitted alpha_NP is about 0).

## Monotonicity (gate 2)
The plan's test (sweep `eq_amp_chord` only) passes, but a stricter test (scale all amplitude features together, mean held fixed)
initially failed (48% / 23% violations). Constraints were extended to `path_len` and `cp_normal_max`, and the Basquin amplitude
exponent is bounded <= 0. Now XGB_Monotonic and PG_Residual_XGB show 0% violations under both sweeps in strain and stress;
unconstrained RF/XGBoost violate in 28 to 99% of cases (`results/monotonicity_test.csv`).
Scope: monotone in load amplitude at fixed mean load; mean strain/stress is deliberately unconstrained.

## Conformal uncertainty (target 90% coverage; `results/conformal_coverage_audit.csv`)
Pooled coverage over all alloys, each held out in turn:

| Method | Strain coverage | Strain median life ratio (hi/lo) | Stress coverage |
|---|---|---|---|
| Naive split (random rows) | 68.3% | 5x | 73.4% |
| LOMO split conformal | 88.5% | 19x | 90.5% |
| LOMO-CQR | 89.6% | 26x | 86.9% |

* Random-row calibration clearly **under-covers on unseen alloys** (68%), which supports calibrating by material.
  On the single S460N test it looked fine (89.5%), which is why that split alone is misleading.
* The LOMO methods get near 90% **on average**, but per alloy it varies widely: LOMO-CQR reaches >=90% on 20 of 34 alloys
  (worst: CuZn37 at 52%); LOMO split on 23 of 34 (worst: inconel718 at 25%). The guarantee is marginal over alloys, not per alloy.
* Intervals are wide (median hi/lo life ratio about 19 to 26x). They are honest rather than sharp; the app says so.
* The "95% safe life" is a one-sided CQR lower bound: 95.3% safe in strain LOMO, 91.7% in stress LOMO (below nominal).

## Data cleaning impact (`results/cleaning_ablation_*.csv`)
Uncleaned data was rebuilt by inverting the logged fixes and recomputing features with this repo's code (pi/2 inflation:
amplitude x1.571; percent units: x100). Not reconstructable and excluded: the 4 copied-path rows and 2 dropped rows.
On alloys with corrupted files (strain LOMO), RMSE rises by 0.14 decades (95% bootstrap CI 0.07 to 0.21); on the corrupted rows
alone by 0.38. Stress: not distinguishable from zero. Official-split change is within noise (n=86). Factor-of-2 did not fall,
because those alloys are predicted poorly either way.

## Mechanistic checks (`results/shap_mechanistic_checks_*.csv`, `feature_group_ablation_*.csv`)
Measured, not assumed:
* Non-proportionality features carry more attribution for out-of-phase paths than proportional ones (yes, both modes).
* Shear/critical-plane share is **not** higher for torsion than uniaxial (also with a narrower post-hoc definition).
  Critical-plane shear is intrinsic to uniaxial loading too, so this check is weak.
* Tensile-vs-compressive mean effect: inconclusive in strain (17 vs 6 rows); consistent with textbook in stress (-0.079 vs +0.079 decades).
* No meaningful difference in non-proportional sensitivity between alloy families.
* Removing strength-normalised features hurts most (grouped-CV factor-of-2 62.5% to 56.6%).

## Physics-regularised network (PI-MLP) and Mono-Blend (`experiments/run_pimlp.py`, stage `pimlp`)
`src/models_pinn.py`: a small network on the engineered features (no PDE, so not a PINN in the strict sense).
* **Monotone by construction**: y = g(free features) - m(load features), with non-negative weights on the load path, so a
  heavier load can never predict a longer life (0% violations in both sweeps, strain and stress).
* **Slope penalty** in the loss keeps d log Nf / d log(load scale) in a physical band (strain -15 to -1.2, stress -30 to -3),
  checked at the data and at load-scaled copies (x0.6, x1.6).
* **Mono-Blend** = 0.75 Mono-XGB + 0.25 PI-MLP (still monotone). All settings were fixed by material-grouped CV on the
  official training set before any test result was computed.

| Strain | Official within 2x | LOMO RMSE | LOMO within 2x | Few-shot k=5 (retrain) |
|---|---|---|---|---|
| Mono-XGB | 86.0% | 0.414 | 58.4% | 80.0% |
| PI-MLP | 58.1% | 0.438 | 55.3% | 73.8% (fine-tune) |
| Mono-Blend | 83.7% | 0.400 | 59.9% | **81.6%** |
| MLP without physics (ablation) | 65.1% | 0.391 | 62.3% | - |

Honest reading: the physics terms cost the network accuracy and the slope penalty adds nothing measurable beyond monotonicity;
their value is the guarantee and smooth curves. The blend helps on unseen alloys and in few-shot use, and loses ~2 points on
the interpolation-type splits. For stress the monotone network is unstable on two alloys (LOMO RMSE 1.0).
The app's sidebar "Prediction model" switches between PG-Residual, PI-MLP and Mono-Blend.

## Limitations
* LOMO hyper-parameters are fixed, not tuned on the held-out alloy. Official-split tuning used material-grouped CV on train only.
* Alloy families in `experiments/common.py` are assigned from names; "CA-series steel" and "CP" are best guesses.
* The app's models are trained on the official train split only (S460N is genuinely unseen there). Path templates are idealised.
* Research demonstrator, not for design certification.

## Provenance notes
* Dataset: Chen, Bai, Zhou, Yang, *Scientific Data* 11, 1027 (2024); Materials Cloud DOI 10.24435/materialscloud:wt-98
  (versions v1 to v3). Check that your copy is the latest, since some issues found here may be fixed upstream.
* The 45 entries in the cleaning log (36 + 4 + 3 + 2) are separate from the 45 renamed stress files.
* Related work to cite: the dataset authors' own multi-view network (arXiv 2405.07507).
