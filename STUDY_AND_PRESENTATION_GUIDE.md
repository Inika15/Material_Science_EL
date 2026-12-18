# Complete Study & Presentation Guide
## AI-Based Prediction of Material Failure Under Cyclic Loading
**For:** Tomorrow's Mechanical Engineering Faculty Presentation  
**Goal:** Understand every single part of this project—from the physics of metal cracking to the exact math and AI choices—so you can explain it naturally and defeat the *"anything with AI is the same"* criticism.

---

# PART 1: Understand the Entire Project from Scratch (Plain English)

### 1.1 What is the real-world mechanical problem?
Imagine a metal drive shaft in a car or a turbine shaft in a jet engine. It doesn't just get pulled straight back and forth. It gets **pulled/bent (axial load)** AND **twisted (shear load)** at the exact same time, repeatedly, millions of times.
* **In-Phase (Proportional) Loading:** You pull and twist at the exact same rhythm—both hit their maximum at the same moment and hit zero at the same moment. Inside the metal, the direction of maximum stress stays **fixed** at one angle.
* **Out-of-Phase (Non-Proportional) Loading:** You pull first, and *slightly later* you twist (for example, a 90° phase lag). Inside the metal, the direction of maximum stress **rotates continuously** during every single cycle.
  * *Why does rotation kill metal faster?* Inside a metal crystal, atoms slide along specific planes called **slip systems**. When the stress direction stays fixed, only one set of slip planes moves back and forth. When the stress direction rotates, **multiple intersecting slip planes activate one after another**. Dislocations crash into each other and tangle up. The metal hardens locally and cracks much faster—sometimes **5× to 10× sooner** than in-phase loading at the exact same load size.

### 1.2 Why can't existing methods solve this easily?
1. **Lab Testing:** Putting a metal rod in a hydraulic machine and shaking it until it breaks takes **weeks to months** per alloy.
2. **Classical Textbook Formulas (Fatemi–Socie, Coffin–Manson, Basquin):** Require alloy-specific cyclic constants ($k$, $\alpha$) that aren't in handbooks for new alloys.
3. **Standard "Black-Box" AI:** Most AI papers split data randomly 80/20, which leaks the alloy identity between train and test. Worse, unconstrained AI can predict that **higher stress gives longer life**.

### 1.3 What our project actually built (in 4 simple ideas)
1. **Forensic audit of a 2024 *Nature Scientific Data* dataset:** Found and fixed **45 corrupted records** (36 triangle-wave files inflated by $\pi/2 \approx 1.57\times$, 3 stored in `%`, 4 swapped paths, 2 anomalies).
2. **25 continuum-mechanics features** per cycle instead of raw coordinates.
3. **Monotonicity constraints:** Higher load can **never** predict longer life (`0.0%` violations vs. `34%–96%` in standard XGBoost).
4. **Honest safety bounds (`LOMO-CQR`):** Outputs a **95% Safe Design Life** calibrated specifically for **unseen metals**.

---

# PART 2: Multi-Paper Literature & Novelty Comparison

| Approach / Reference | What They Do | Why It Falls Short (The Gap) | How **Our Project** Improves On It |
| :--- | :--- | :--- | :--- |
| **1. Basquin (1910) & Coffin–Manson (1953/54)** | Classic log-linear laws linking load amplitude to $\log_{10} N_f$. | Ignores rotating principal axes & non-proportional hardening. On unseen `S460N` steel, hits only **38.5% Factor-of-2**. | Used as our **Physics Baseline**; we beat it by **+39.5% overall** (`89.5%` vs `50.0%`). |
| **2. Fatemi & Socie (1988) + Itoh et al. (1995)** | Critical-plane shear + normal stress ($k$) + non-proportional factor ($\alpha \cdot f_{\text{NP}}$). | Constants $k, \alpha$ don't transfer across different metals. Fitted across 33 metals and tested on `S460N`, gets only **28.2% Factor-of-2**. | Needs **zero cyclic constants**—only tensile properties ($E, TS, YS, \nu$)—and hits **84.6% Factor-of-2** on `S460N`. |
| **3. Chen, Bai, Zhou & Yang (2024)** *Nature Scientific Data* | Published the 1,167-test Materials Cloud dataset & benchmarked raw deep learning. | Contains **45 undetected data bugs** ($\pi/2$ inflation, `%` units); raw 1D-CNN/BiLSTM overfits on ~900 tests (**64.0% Factor-of-2** on strict split). | **Audited & fixed all 45 bugs** (`RMSE` drops `1.102 → 0.717` on corrupted rows) and beat raw CNN/LSTM by **+25.5%**. |
| **4. CNN / LSTM Sequence Models** | Feed raw `241×2` time-series curves into 1D-CNN or BiLSTM. | Cannot learn rotational invariance from small data (~900 rows). On unseen `S460N`, `BiLSTM_Raw` drops to **48.7% Factor-of-2**. | Rotation-invariant critical-plane & longest-chord features achieve **84.6%** on `S460N` and **94.0%** on unseen angles. |
| **5. Standard ML (`XGBoost` / `RandomForest`)** | Train tree ensembles without physics constraints. | **Violates physics!** Unconstrained `XGBoost` predicted *longer* life at *higher* load in **34%–96%** of cases. | `XGB_Monotonic` enforces $\partial N_f / \partial \text{load} \le 0$: **0.0% violations**, higher accuracy (**89.5%** vs **84.9%**). |
| **6. Zhou et al. (2023) & Halamka et al. (2023)** | Physics-guided ANNs / hybrid PINNs enforcing monotonic slopes. | Point predictions only—no calibrated safety bounds for structural design. | Adds **LOMO-CQR** to output a **95% Safe Design Life** alongside the point prediction. |
| **7. Naive Split Conformal Prediction** | Adds error bars assuming all rows are exchangeable (i.i.d.). | **Fails on new alloys!** Coverage drops to **68.3%** across 34 unseen alloys (*Barber et al., 2023*). | **LOMO-CQR** (*Romano et al., 2019* adapted to material groups) restores coverage to **89.6% pooled / 90.7% macro**. |

---

# PART 3: Detailed Step-by-Step Methodology

1. **Data Curation & Regime Separation (`src/data.py`):** Strain-controlled LCF (913 tests, 34 alloys) kept separate from stress-controlled HCF (252 tests, 8 alloys). All 45 source bugs logged in `processed/data_cleaning_log.csv`.
2. **25 Continuum-Mechanics Features (`src/features.py`):**
   * *Material (5):* `E`, `TS`, `YS`, `nu`, `YS_TS`.
   * *Load Size (6):* `axial_amp`, `shear_amp`, `axial_mean`, `shear_mean`, `shear_axial_ratio`, `eq_amp_vm`.
   * *Path Shape & Non-Proportionality (7):* `eq_amp_chord` (*Papadopoulos, 1998*), `nonprop` ($0$ to $1$), `phase_deg`, `path_len`, `path_len_ratio`, `n_rev_axial`, `n_rev_shear`.
   * *Critical-Plane 0°–178° Sweep (4 — Fatemi & Socie, 1988):* `cp_shear_amp`, `cp_normal_amp`, `cp_normal_max`, `fs_like`.
   * *Strength Normalization (3 strain / 4 stress):* `eq_amp_norm`, `eq_amp_norm_ts`, `cp_shear_norm` (+ `mean_stress_norm` in stress mode).
3. **Zero-Leakage Validation (`src/prepare_data.py`):** Official double hold-out (`S460N` steel + `22.5°–60°` angles) + full **34-alloy Leave-One-Material-Out (LOMO)** sweep. ID columns strictly excluded (`test_gate1_zero_leakage`).
4. **Physics-Constrained & Residual Models (`src/models_tabular.py`):** `XGB_Monotonic` (strict `-1` monotonicity on all load-severity features) and `PG_Residual_XGB` (Basquin anchor + monotonic residual XGBoost), benchmarked against `Basquin_Baseline`, `FatemiSocie_Itoh_Fit`, `1D_CNN_Raw`, and `BiLSTM_Raw`.
5. **Material-Grouped Conformal Uncertainty (`src/conformal.py`):** `LOMO-CQR` calibrates quantile residuals across out-of-material CV folds to guarantee ~90% coverage and a 95% Safe Design Life on unseen alloys.
6. **SHAP & Web Workbench (`src/explainability.py`, `app/server.py`):** Verifies physical feature attributions and serves the 5-tab HTML/FastAPI workbench at `http://127.0.0.1:8000`.

---

# PART 4: Spoken Presentation Script

1. **Opening:** *"Good morning, professors. In Phase 1, a fair question was raised: why isn't this just another generic AI model? Today I'll show you why generic AI and classical equations both fail when predicting fatigue life on a brand-new metal, and how embedding continuum mechanics into our pipeline solves those failures."*
2. **Literature Review:** *"Classical Fatemi–Socie + Itoh equations get only 28.2% Factor-of-2 on unseen `S460N` steel because their empirical constants don't transfer across alloys. Raw deep learning (1D-CNN / BiLSTM, as in Chen et al., Nature Scientific Data 2024) gets only 48.7%–59.0% on `S460N` because ~900 tests aren't enough to learn rotational invariance from raw curves. And during our audit of that 2024 dataset, we discovered 45 unreported bugs—including 36 triangle-wave files inflated by $\pi/2$."*
3. **Methodology:** *"We separate LCF strain and HCF stress regimes, compute 25 continuum-mechanics features (0°–180° critical plane sweep, longest-chord amplitude, non-proportionality index, and yield-strength normalization), enforce strict zero-leakage hold-outs (`S460N` + 22.5°–60° angles + 34-alloy LOMO), apply monotonicity constraints so higher load never predicts longer life, and use `LOMO-CQR` for 95% safe-life bounds."*
4. **Testing & Results:** *"On the official hold-out, `XGB_Monotonic` hits **89.5% Factor-of-2** (`R² = 0.948`), **84.6% on unseen `S460N`**, **94.0% on unseen angles**, and **0.0% physics violations**—versus 34%–96% violations in unconstrained XGBoost. And `LOMO-CQR` restores uncertainty coverage from 68.3% (naive conformal) to **89.6% pooled / 90.7% macro** across all 34 alloys."*
5. **Conclusion & Journal Scope:** *"Because of the 45-file forensic audit, the physics-constrained proof against raw deep learning and classical criteria under LOMO, and solving cross-alloy conformal coverage collapse, this work has strong scope for **International Journal of Fatigue**, **Engineering Fracture Mechanics**, or **Materials & Design**."*
