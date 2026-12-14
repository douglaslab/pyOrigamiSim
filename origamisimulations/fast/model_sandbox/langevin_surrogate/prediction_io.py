"""Serialize canonical surrogate coordinates as native CG3B GSD starts."""

from __future__ import annotations

import copy
from pathlib import Path

import gsd.hoomd
import numpy as np

from .coordinates import box_matrix


def wrap_with_images(
    positions: np.ndarray,
    box: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Wrap Cartesian coordinates into HOOMD's centered triclinic box."""

    values = np.asarray(positions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("prediction coordinates must be finite [N, 3]")
    matrix = box_matrix(box)
    inverse = np.linalg.inv(matrix)
    fractional = values @ inverse.T
    images = np.floor(fractional + 0.5).astype(np.int64)
    wrapped = values - images @ matrix.T
    wrapped_fractional = wrapped @ inverse.T
    tolerance = 2e-6
    if np.any(wrapped_fractional < -0.5 - tolerance) or np.any(
        wrapped_fractional >= 0.5 + tolerance
    ):
        raise ValueError("failed to wrap prediction into the centered box")
    reconstructed = wrapped + images @ matrix.T
    if not np.allclose(reconstructed, values, atol=2e-6, rtol=2e-6):
        raise ValueError("wrapped prediction does not reconstruct exactly")
    if np.any(images < np.iinfo(np.int32).min) or np.any(
        images > np.iinfo(np.int32).max
    ):
        raise ValueError("prediction image flag exceeds GSD int32 range")
    return wrapped.astype(np.float32), images.astype(np.int32)


def write_prediction_gsd(
    path: Path,
    *,
    topology_frame,
    positions: np.ndarray,
) -> None:
    """Write one coordinate frame while preserving native particle topology."""

    if int(topology_frame.particles.N) != len(positions):
        raise ValueError("prediction and topology particle counts differ")
    frame = copy.deepcopy(topology_frame)
    wrapped, images = wrap_with_images(
        positions, np.asarray(frame.configuration.box, dtype=np.float64)
    )
    frame.particles.position = wrapped
    frame.particles.image = images
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gsd.hoomd.open(str(temporary), mode="w") as trajectory:
        trajectory.append(frame)
    temporary.replace(path)
