"""Principal-frame rigid-body inertia reproduces the design coordinates."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
if str(SIMULATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATOR_ROOT))

from origamitools.mathtools import rigid_body_principal_frame  # noqa: E402
from origamisimulations.validation import collect_problems  # noqa: E402


def _rotate(quaternion, vectors):
    w, x, y, z = quaternion
    matrix = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return vectors @ matrix.T


@pytest.mark.parametrize("seed", range(8))
def test_placed_body_reproduces_design_coordinates(seed):
    rng = np.random.default_rng(seed)
    sites = rng.normal(size=(40, 3)) * np.array([6.0, 2.0, 0.7])
    sites = _rotate(rng.normal(size=4) / 2.0, sites)  # arbitrary shear-free mix
    sites -= sites.mean(axis=0)

    moments, quaternion, body = rigid_body_principal_frame(sites)

    assert np.linalg.norm(quaternion) == pytest.approx(1.0)
    assert np.allclose(_rotate(quaternion, body), sites, atol=1e-10)
    # The tensor is diagonal in the body frame, with the returned moments.
    tensor = (np.sum(body**2) * np.eye(3) - body.T @ body) / len(body)
    assert np.allclose(tensor, np.diag(moments), atol=1e-10)
    assert np.all(np.diff(moments) >= 0)


def test_collinear_body_has_one_zero_moment():
    sites = np.array([[-1.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]])
    moments, _quaternion, _body = rigid_body_principal_frame(sites)
    assert moments[0] == pytest.approx(0.0, abs=1e-12)
    assert moments[1] == pytest.approx(2.0 / 3.0)


def test_principal_inertia_refuses_saved_poses():
    args = {"rb": "minimize", "cg": "minimize", "rb_inertia": "principal",
            "rb_init_poses": "poses.gsd"}
    problems = collect_problems(
        args, ["--rb-inertia", "principal", "--rb-init-poses", "poses.gsd"])
    assert any("--rb-inertia principal" in message for message in problems)
