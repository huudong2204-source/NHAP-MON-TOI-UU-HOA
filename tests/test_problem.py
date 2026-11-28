"""Unit tests verifying exact analytical formulas, leakage-free splits, Pareto dominance, and HV."""

from __future__ import annotations

import numpy as np

from src.data_utils import load_digits_bundle
from src.metrics_utils import compute_best_so_far, hypervolume_2d, is_pareto_efficient, select_knee_point
from src.models import CompactMLP, analytical_flops, analytical_macs, analytical_param_count


def test_analytical_parameter_and_mac_formulas() -> None:
    for h1 in (16, 32, 64, 128, 256):
        for h2 in (0, 16, 32, 64, 128):
            m = CompactMLP(h1=h1, h2=h2, dropout=0.1, d_in=64, n_classes=10)
            p_exact = analytical_param_count(h1, h2, d_in=64, n_classes=10)
            macs = analytical_macs(h1, h2, d_in=64, n_classes=10)
            flops = analytical_flops(h1, h2, d_in=64, n_classes=10)

            assert m.count_parameters() == p_exact
            # Collinearity identity: P(h1, h2) - C_MAC(h1, h2) == h1 + h2 + 10
            assert p_exact - macs == h1 + h2 + 10
            assert flops == 2 * macs + h1 + h2


def test_leakage_free_dataset_split() -> None:
    b = load_digits_bundle(test_size=0.20, n_splits=5, split_seed=42)
    assert len(b.X_dev) + len(b.X_test) == 1797
    assert len(b.X_test) == 360
    assert len(b.folds) == 5
    # Verify zero NaNs even with constant border pixels (0, 32, 39)
    assert np.all(np.isfinite(b.X_dev_scaled))
    assert np.all(np.isfinite(b.X_test_scaled))
    for fold in b.folds:
        assert np.all(np.isfinite(fold.X_train))
        assert np.all(np.isfinite(fold.X_val))


def test_pareto_and_hypervolume() -> None:
    pts = np.array([[0.05, 0.5], [0.02, 0.9], [0.06, 0.7], [0.03, 0.6]])
    mask = is_pareto_efficient(pts)
    assert mask.tolist() == [True, True, False, True]

    # Exact HV of single point (0.10, 0.50) w.r.t. ref (0.20, 1.05) = 0.10 * 0.55 = 0.055
    hv = hypervolume_2d(np.array([[0.10, 0.50]]), ref_point=(0.20, 1.05))
    assert np.isclose(hv, 0.055)

    # Best-so-far feasibility filter
    bsf = compute_best_so_far([0.01, 0.08, 0.05, 0.02], [False, True, True, False], infeasible_fill=0.25)
    assert np.allclose(bsf, [0.25, 0.08, 0.05, 0.05])

    knee = select_knee_point(pts[mask])
    assert knee in (0, 1, 2)
