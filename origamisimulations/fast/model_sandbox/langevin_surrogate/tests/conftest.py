from __future__ import annotations

from pathlib import Path

import gsd.hoomd
import pytest

from model_sandbox.minimizer_surrogate.tests.conftest import (
    _frame,
    _initial_positions,
)


@pytest.fixture()
def init_gsd(tmp_path: Path) -> Path:
    path = tmp_path / "toy_CG3B_init.gsd"
    with gsd.hoomd.open(str(path), mode="w") as trajectory:
        trajectory.append(_frame(_initial_positions(), 0))
    return path


@pytest.fixture()
def phase1_gsd(tmp_path: Path) -> Path:
    initial = _initial_positions()
    first = initial.copy()
    first[2:, 2] += 0.05
    final = first.copy()
    final[2:, 2] += 0.2
    final[4:, 2] += 0.3
    path = tmp_path / "toy_phase_1.gsd"
    with gsd.hoomd.open(str(path), mode="w") as trajectory:
        trajectory.append(_frame(first, 10_000))
        trajectory.append(_frame(final, 120_000))
    return path
