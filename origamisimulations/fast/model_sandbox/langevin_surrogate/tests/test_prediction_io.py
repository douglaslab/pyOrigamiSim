from __future__ import annotations

from pathlib import Path

import gsd.hoomd
import numpy as np

from model_sandbox.langevin_surrogate.prediction_io import write_prediction_gsd
from model_sandbox.minimizer_surrogate.data import unwrap_positions


def test_prediction_gsd_round_trips_images_and_topology(
    init_gsd: Path,
    tmp_path: Path,
) -> None:
    with gsd.hoomd.open(str(init_gsd), mode="r") as trajectory:
        frame = trajectory[0]
    positions = np.asarray(frame.particles.position, dtype=np.float64)
    positions[:, 0] += np.linspace(-75.0, 75.0, len(positions))
    path = tmp_path / "prediction.gsd"
    write_prediction_gsd(path, topology_frame=frame, positions=positions)
    with gsd.hoomd.open(str(path), mode="r") as trajectory:
        assert len(trajectory) == 1
        prediction = trajectory[0]
    np.testing.assert_allclose(unwrap_positions(prediction), positions, atol=1e-5)
    np.testing.assert_array_equal(prediction.bonds.group, frame.bonds.group)
    np.testing.assert_array_equal(prediction.angles.group, frame.angles.group)
