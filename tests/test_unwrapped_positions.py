"""Box sizing measures a structure from unwrapped coordinates."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
if str(SIMULATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATOR_ROOT))

from origamisimulations.simulations import unwrapped_positions  # noqa: E402


def _snapshot(position, image, box=(10.0, 20.0, 30.0, 0.0, 0.0, 0.0)):
    return types.SimpleNamespace(
        particles=types.SimpleNamespace(
            position=np.asarray(position, dtype=np.float32),
            image=np.asarray(image, dtype=np.int32)),
        configuration=types.SimpleNamespace(box=list(box)))


def test_zero_images_return_positions_bit_for_bit():
    position = np.array([[1.25, -2.5, 3.0], [4.0, 5.5, -6.75]], dtype=np.float32)
    result = unwrapped_positions(_snapshot(position, np.zeros((2, 3))))
    assert result.dtype == position.dtype
    assert np.array_equal(result, position)


def test_structure_split_across_a_boundary_keeps_its_true_span():
    # Two beads 1 nm apart straddling the +x face of a 10 nm box.
    snapshot = _snapshot([[4.5, 0.0, 0.0], [-4.5, 0.0, 0.0]],
                         [[0, 0, 0], [1, 0, 0]])
    result = unwrapped_positions(snapshot)
    assert np.ptp(result[:, 0]) == pytest.approx(1.0)
    assert np.ptp(snapshot.particles.position[:, 0]) == pytest.approx(9.0)


def test_triclinic_box_is_refused():
    snapshot = _snapshot([[0.0, 0.0, 0.0]], [[1, 0, 0]],
                         box=(10.0, 10.0, 10.0, 0.1, 0.0, 0.0))
    with pytest.raises(RuntimeError, match="orthorhombic"):
        unwrapped_positions(snapshot)
