"""Fast unit tests. They need only the committed processed/ folder, no trained models."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from conformal import conformal_quantile  # noqa: E402
from data import clean_path  # noqa: E402
from mechanics import feature_row, make_path  # noqa: E402
from metrics import LOG2, point_metrics  # noqa: E402

PROPS = {"E": 200.0, "TS": 600.0, "YS": 400.0, "nu": 0.3}


def test_pi_over_2_triangle_fix_rescales_amplitude():
    a = 0.005
    path = np.c_[np.linspace(-a * np.pi / 2, a * np.pi / 2, 241), np.zeros(241)]
    fixed, fix = clean_path("CuZn37-NPR3-0.0050-0.0000.csv", path)
    assert fix == "pi/2 triangle-amplitude fix"
    assert np.isclose((fixed[:, 0].max() - fixed[:, 0].min()) / 2, a)


def test_clean_path_leaves_normal_file_alone():
    path = make_path("Uniaxial", 300.0, 0.0)
    out, fix = clean_path("S460N-uniaxial-300.csv", path)
    assert fix is None and np.array_equal(out, path)


def test_conformal_quantile_is_finite_sample_corrected():
    scores = np.arange(1, 11)                       # n=10, alpha=0.1 -> k=ceil(11*0.9)=10
    assert conformal_quantile(scores, 0.10) == 10
    assert conformal_quantile(scores, 0.01) == float("inf")   # too few points for 99%


def test_point_metrics_factor_of_2_and_sign_of_error():
    y = np.zeros(4)
    p = np.array([0.0, LOG2 * 0.9, LOG2 * 1.5, -LOG2 * 1.5])
    m = point_metrics(y, p)
    assert m["Factor_of_2 (%)"] == 50.0
    assert m["Non_Conservative_Over2x (%)"] == 25.0     # only the +1.5*log2 case over-predicts life


@pytest.mark.parametrize("mode", ["strain", "stress"])
def test_features_invariant_to_path_sign_flip(mode):
    f1 = feature_row(make_path("Out-of-Phase Ellipse", 0.004, 0.006, 60), PROPS, mode, ["eq_amp_chord", "nonprop", "cp_shear_amp"])
    f2 = feature_row(-make_path("Out-of-Phase Ellipse", 0.004, 0.006, 60), PROPS, mode, ["eq_amp_chord", "nonprop", "cp_shear_amp"])
    np.testing.assert_allclose(f1.to_numpy(), f2.to_numpy(), rtol=1e-6)


def test_nonproportionality_orders_paths():
    cols = ["nonprop"]
    prop = feature_row(make_path("In-Phase Proportional", 0.004, 0.006), PROPS, "strain", cols).iloc[0, 0]
    circ = feature_row(make_path("Out-of-Phase Ellipse", 0.004, 0.004 * 3 ** 0.5, 90), PROPS, "strain", cols).iloc[0, 0]
    assert prop < 0.05 and circ > 0.9
