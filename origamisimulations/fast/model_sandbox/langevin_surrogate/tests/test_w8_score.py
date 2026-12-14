from types import SimpleNamespace

import numpy as np
import pytest

from model_sandbox.langevin_surrogate.w8_score import (
    aggregate_rows,
    geometry_metrics,
    size_bins,
    stability_metrics,
)


def topology(*, angle_type: str = "axis-angle-near") -> SimpleNamespace:
    return SimpleNamespace(
        configuration=SimpleNamespace(
            box=np.asarray([20.0, 20.0, 20.0, 0.0, 0.0, 0.0])
        ),
        bonds=SimpleNamespace(
            N=2,
            group=np.asarray([[0, 1], [1, 2]], dtype=np.int64),
        ),
        angles=SimpleNamespace(
            N=1,
            group=np.asarray([[0, 1, 2]], dtype=np.int64),
            types=[angle_type],
            typeid=np.asarray([0], dtype=np.int64),
        ),
    )


def test_geometry_metrics_preserve_short_bond_and_angle_tails() -> None:
    target = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    observed = np.asarray(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.6, np.sqrt(3.0) / 2.0, 0.0]]
    )

    metrics = geometry_metrics(topology(), observed, target)

    assert metrics["bond_count"] == 2
    assert metrics["bonds_below_0p15_nm"] == 1
    assert metrics["bonds_below_0p05_nm"] == 0
    assert metrics["bond_length_min_nm"] == pytest.approx(0.1)
    assert metrics["bond_length_abs_error_nm_max"] == pytest.approx(0.9)
    assert metrics["angle_abs_error_deg_mean"] == pytest.approx(60.0)
    assert metrics["collinear_angle_count"] == 1
    assert metrics["collinear_below_170_count"] == 1
    assert metrics["collinear_below_170_fraction"] == 1.0
    assert metrics["target_collinear_below_170_count"] == 0


def test_geometry_metrics_handles_design_without_collinear_angles() -> None:
    positions = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
    )
    metrics = geometry_metrics(
        topology(angle_type="p-b-p-angle"), positions, positions
    )
    assert metrics["angle_abs_error_deg_max"] == 0.0
    assert metrics["collinear_angle_count"] == 0
    assert metrics["collinear_min_deg"] is None


def test_geometry_metrics_use_minimum_image_for_cycle_cut_edges() -> None:
    positions = np.asarray(
        [[9.8, 0.0, 0.0], [-9.8, 0.0, 0.0], [-8.8, 0.0, 0.0]]
    )
    metrics = geometry_metrics(topology(), positions, positions)
    assert metrics["bond_length_min_nm"] == pytest.approx(0.4)
    assert metrics["bond_length_abs_error_nm_max"] == 0.0
    assert metrics["angle_abs_error_deg_max"] == 0.0


def test_stability_metrics_uses_exact_checkpoint_lags_and_trailing_window() -> None:
    target = np.zeros((2, 3), dtype=np.float64)
    positions = {
        step: np.full((2, 3), index * 0.1, dtype=np.float64)
        for index, step in enumerate((50_000, 100_000, 150_000, 200_000, 250_000))
    }

    metrics = stability_metrics(250_000, positions, target)

    assert metrics["lag_50k_rmsd_nm"] == pytest.approx(np.sqrt(3.0) * 0.1)
    assert metrics["lag_200k_rmsd_nm"] == pytest.approx(np.sqrt(3.0) * 0.4)
    assert metrics["target_rmsd_change_over_200k_nm"] == pytest.approx(
        np.sqrt(3.0) * 0.4
    )
    assert metrics["endpoint_to_trailing_200k_mean_rmsd_nm"] == pytest.approx(
        np.sqrt(3.0) * 0.2
    )
    assert metrics["trailing_200k_rmsf_rms_nm"] == pytest.approx(
        np.sqrt(3.0) * np.sqrt(0.02)
    )


def test_size_bins_retain_four_designs_per_bin() -> None:
    panel = [
        {"design_id": f"design-{index:02d}", "nodes": str(index)}
        for index in range(1, 13)
    ]
    bins = size_bins(list(reversed(panel)))
    assert list(bins.values()).count("small") == 4
    assert list(bins.values()).count("medium") == 4
    assert list(bins.values()).count("large") == 4
    assert bins["design-01"] == "small"
    assert bins["design-12"] == "large"


def test_aggregate_rows_retains_small_and_adverse_effects() -> None:
    rows = [
        {
            "design_id": "a",
            "seed": 42,
            "nodes": 10,
            "group_id": "source-a",
            "size_bin": "small",
            "effect_nm": 0.05,
        },
        {
            "design_id": "b",
            "seed": 42,
            "nodes": 20,
            "group_id": "source-b",
            "size_bin": "large",
            "effect_nm": -0.02,
        },
    ]
    aggregate = aggregate_rows(
        rows,
        table_family="paired_stop",
        condition_field=None,
        bootstrap_samples=200,
        bootstrap_seed=7,
    )
    overall = next(
        row
        for row in aggregate
        if row["stratum_type"] == "overall" and row["metric"] == "effect_nm"
    )
    assert overall["mean"] == pytest.approx(0.015)
    assert overall["minimum"] == -0.02
    assert overall["maximum"] == 0.05
