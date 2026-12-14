from __future__ import annotations

import copy
from pathlib import Path

import gsd.hoomd
import numpy as np
import pytest


def _frame(positions: np.ndarray, step: int) -> gsd.hoomd.Frame:
    frame = gsd.hoomd.Frame()
    frame.configuration.step = step
    frame.configuration.box = [50.0, 50.0, 50.0, 0.0, 0.0, 0.0]
    frame.particles.N = 6
    frame.particles.types = [
        "phosphate.0.-1",
        "base.0.0",
        "base.0.1",
    ]
    frame.particles.typeid = np.asarray([0, 1, 0, 2, 0, 1], dtype=np.uint32)
    frame.particles.position = np.asarray(positions, dtype=np.float32)
    frame.particles.image = np.zeros((6, 3), dtype=np.int32)
    frame.particles.charge = np.asarray([-1, 0, -1, 0, -1, 0], dtype=np.float32)
    frame.particles.diameter = np.asarray(
        [0.6, 0.3, 0.6, 0.3, 0.6, 0.3], dtype=np.float32
    )
    frame.particles.mass = np.ones(6, dtype=np.float32)

    frame.bonds.N = 5
    frame.bonds.types = ["p-b", "b-b-near"]
    frame.bonds.typeid = np.asarray([0, 0, 0, 1, 1], dtype=np.uint32)
    frame.bonds.group = np.asarray(
        [[0, 1], [2, 3], [4, 5], [1, 3], [3, 5]], dtype=np.uint32
    )

    frame.angles.N = 2
    frame.angles.types = ["axis-angle-near"]
    frame.angles.typeid = np.zeros(2, dtype=np.uint32)
    frame.angles.group = np.asarray([[1, 3, 5], [0, 1, 3]], dtype=np.uint32)

    frame.dihedrals.N = 1
    frame.dihedrals.types = ["backbone-dihedral-near"]
    frame.dihedrals.typeid = np.zeros(1, dtype=np.uint32)
    frame.dihedrals.group = np.asarray([[0, 1, 3, 4]], dtype=np.uint32)
    return frame


def _initial_positions() -> np.ndarray:
    return np.asarray(
        [
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.5, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.5, 0.0],
            [2.0, 0.0, 0.0],
        ],
        dtype=np.float32,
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
    first_periodic = initial.copy()
    first_periodic[2:, 2] += 0.05
    final = first_periodic.copy()
    final[2:, 2] += 0.2
    final[4:, 2] += 0.3
    path = tmp_path / "toy_phase_1.gsd"
    with gsd.hoomd.open(str(path), mode="w") as trajectory:
        trajectory.append(_frame(first_periodic, 10_000))
        trajectory.append(_frame(final, 120_000))
    return path


@pytest.fixture()
def initial_frame(init_gsd: Path):
    with gsd.hoomd.open(str(init_gsd), mode="r") as trajectory:
        return copy.deepcopy(trajectory[0])
