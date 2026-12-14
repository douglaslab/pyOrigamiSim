from __future__ import annotations

import csv

import numpy as np
import pytest

from model_sandbox.langevin_surrogate.reference_targets import (
    ALL_SEEDS,
    EXPECTED_DESIGNS,
    CoordinateMoments,
    index_panel,
    partition_for_seed,
)


def test_coordinate_moments_returns_ensemble_mean_and_rmsf() -> None:
    moments = CoordinateMoments.empty(2)
    moments.add(np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    moments.add(np.asarray([[0.0, 2.0, 0.0], [3.0, 0.0, 0.0]]))
    mean, rmsf = moments.mean_rmsf()
    np.testing.assert_allclose(mean, [[0.0, 1.0, 0.0], [2.0, 0.0, 0.0]])
    np.testing.assert_allclose(rmsf, [1.0, 1.0])


def test_reference_panel_requires_all_design_seed_cells(tmp_path) -> None:
    path = tmp_path / "panel.tsv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("design", "seed", "source_summary"),
            delimiter="\t",
        )
        writer.writeheader()
        for design in EXPECTED_DESIGNS:
            for seed in ALL_SEEDS:
                writer.writerow(
                    {
                        "design": design,
                        "seed": seed,
                        "source_summary": f"/{design}/{seed}.json",
                    }
                )
    indexed = index_panel(path)
    assert set(indexed) == set(EXPECTED_DESIGNS)
    assert set(indexed[EXPECTED_DESIGNS[0]]) == set(ALL_SEEDS)

    rows = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly seeds"):
        index_panel(path)


def test_seed_partition_is_explicit() -> None:
    assert partition_for_seed(42) == "fit"
    assert partition_for_seed(47) == "fit"
    assert partition_for_seed(48) == "check"
    assert partition_for_seed(53) == "check"
    with pytest.raises(ValueError, match="unexpected seed"):
        partition_for_seed(54)
