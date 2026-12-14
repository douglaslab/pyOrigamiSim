from __future__ import annotations

import csv
from pathlib import Path

import pytest

from model_sandbox.langevin_surrogate.prepare_generated_dataset import (
    read_dispatch,
)


FIELDS = [
    "worker_rank",
    "selection_rank",
    "simulation_seed",
    "design_id",
    "family",
    "expected_lattice",
    "file_sha256",
    "canonical_json_sha256",
]


def write_dispatch(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def row(rank: int, *, seed: int = 42) -> dict[str, object]:
    return {
        "worker_rank": (rank - 1) % 4,
        "selection_rank": rank,
        "simulation_seed": seed,
        "design_id": f"design_{rank}",
        "family": "generated",
        "expected_lattice": "square" if rank % 2 else "honeycomb",
        "file_sha256": f"{rank:064x}",
        "canonical_json_sha256": f"{rank + 100:064x}",
    }


def test_read_dispatch_sorts_and_validates_exact_set(tmp_path: Path) -> None:
    path = tmp_path / "dispatch.tsv"
    write_dispatch(path, [row(2), row(1)])
    observed = read_dispatch(path, expected_records=2)
    assert [int(value["selection_rank"]) for value in observed] == [1, 2]


def test_read_dispatch_rejects_non_seed_42(tmp_path: Path) -> None:
    path = tmp_path / "dispatch.tsv"
    write_dispatch(path, [row(1, seed=43)])
    with pytest.raises(ValueError, match="invalid generated identity"):
        read_dispatch(path, expected_records=1)


def test_read_dispatch_rejects_rank_gap(tmp_path: Path) -> None:
    path = tmp_path / "dispatch.tsv"
    write_dispatch(path, [row(2)])
    with pytest.raises(ValueError, match="invalid or duplicate selection rank"):
        read_dispatch(path, expected_records=1)
