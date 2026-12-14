"""Leakage-safe scalar compaction baseline for the phase-2 target.

The baseline predicts one positive scalar, ``Rg(mean) / Rg(phase1)``, from
graph-level quantities available at the terminal-Langevin boundary.  It then
isotropically rescales the true phase-1 minimum about its centroid.  A fixed
ridge solve keeps this deliberately smaller than the learned B/C arms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .data import TerminalExample, identity_training_weights


FEATURE_NAMES = (
    "log_particles",
    "log_directed_edges",
    "base_fraction",
    "input_rg_nm",
    "phase1_rg_nm",
    "phase1_to_input_rg_ratio",
    "mean_charge",
    "mean_diameter",
    "mean_mass",
)


def radius_of_gyration(positions: np.ndarray) -> float:
    values = np.asarray(positions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) == 0:
        raise ValueError("Rg positions must be nonempty [N, 3]")
    centered = values - values.mean(axis=0, keepdims=True)
    rg = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
    if not np.isfinite(rg) or rg <= 0:
        raise ValueError("Rg must be finite and positive")
    return rg


def compaction_features(example: TerminalExample) -> np.ndarray:
    example.validate()
    minimum = example.targets.minimum_nm
    if minimum is None:
        raise ValueError("compaction baseline requires the true phase-1 minimum")
    positions = example.graph.positions.numpy()
    minimum_positions = minimum.numpy()
    input_rg = radius_of_gyration(positions)
    phase1_rg = radius_of_gyration(minimum_positions)
    scalars = example.graph.node_scalar.numpy()
    return np.asarray(
        [
            np.log1p(len(positions)),
            np.log1p(example.graph.edge_index.shape[1]),
            float(np.mean(example.graph.particle_is_base.numpy())),
            input_rg,
            phase1_rg,
            phase1_rg / input_rg,
            float(np.mean(scalars[:, 0])),
            float(np.mean(scalars[:, 1])),
            float(np.mean(scalars[:, 2])),
        ],
        dtype=np.float64,
    )


def target_rg_ratio(example: TerminalExample) -> float:
    minimum = example.targets.minimum_nm
    if minimum is None:
        raise ValueError("compaction baseline requires the true phase-1 minimum")
    return radius_of_gyration(example.targets.mean_nm.numpy()) / radius_of_gyration(
        minimum.numpy()
    )


@dataclass(frozen=True)
class CompactionBaseline:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    coefficients: np.ndarray
    ridge_alpha: float

    def __post_init__(self) -> None:
        features = len(FEATURE_NAMES)
        if self.feature_mean.shape != (features,):
            raise ValueError("compaction feature mean has wrong shape")
        if self.feature_scale.shape != (features,) or np.any(self.feature_scale <= 0):
            raise ValueError("compaction feature scale is invalid")
        if self.coefficients.shape != (features + 1,):
            raise ValueError("compaction coefficients have wrong shape")
        if self.ridge_alpha < 0:
            raise ValueError("compaction ridge alpha must be nonnegative")

    def predict_ratio(self, example: TerminalExample) -> float:
        standardized = (
            compaction_features(example) - self.feature_mean
        ) / self.feature_scale
        log_ratio = float(self.coefficients[0] + standardized @ self.coefficients[1:])
        ratio = float(np.exp(np.clip(log_ratio, -20.0, 20.0)))
        if not np.isfinite(ratio):
            raise ValueError("compaction baseline predicted a non-finite ratio")
        return ratio

    def predict_positions(self, example: TerminalExample) -> np.ndarray:
        minimum = example.targets.minimum_nm
        if minimum is None:
            raise ValueError("compaction baseline requires the true phase-1 minimum")
        positions = minimum.numpy().astype(np.float64)
        center = positions.mean(axis=0, keepdims=True)
        return center + self.predict_ratio(example) * (positions - center)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "origamisim.cg3b_scalar_compaction_baseline/v1",
            "feature_names": list(FEATURE_NAMES),
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "coefficients_intercept_then_features": self.coefficients.tolist(),
            "target": "log(Rg(phase2_mean) / Rg(true_phase1_minimum))",
            "prediction": "isotropic_rescaling_of_true_phase1_minimum",
            "ridge_alpha": self.ridge_alpha,
        }


def fit_compaction_baseline(
    examples: Sequence[TerminalExample],
    records: Sequence[Mapping[str, object]],
    *,
    ridge_alpha: float = 1e-3,
) -> CompactionBaseline:
    if len(examples) != len(records) or not examples:
        raise ValueError("compaction examples and records must align")
    return fit_compaction_baseline_statistics(
        np.stack([compaction_features(example) for example in examples]),
        np.asarray(
            [target_rg_ratio(example) for example in examples], dtype=np.float64
        ),
        records,
        ridge_alpha=ridge_alpha,
    )


def fit_compaction_baseline_statistics(
    features: np.ndarray,
    target_ratios: np.ndarray,
    records: Sequence[Mapping[str, object]],
    *,
    ridge_alpha: float = 1e-3,
) -> CompactionBaseline:
    """Fit from small precomputed statistics without retaining graph caches."""

    features = np.asarray(features, dtype=np.float64)
    target_ratios = np.asarray(target_ratios, dtype=np.float64)
    if features.shape != (len(records), len(FEATURE_NAMES)) or not records:
        raise ValueError("compaction statistics and records must align")
    if target_ratios.shape != (len(records),) or np.any(target_ratios <= 0):
        raise ValueError("compaction target ratios must be positive and aligned")
    if not np.isfinite(features).all() or not np.isfinite(target_ratios).all():
        raise ValueError("compaction statistics must be finite")
    if ridge_alpha < 0:
        raise ValueError("compaction ridge alpha must be nonnegative")
    target = np.log(target_ratios)
    record_weights = identity_training_weights(records)
    weights = np.asarray(
        [
            record_weights[(str(record["design_id"]), int(record["seed"]))]
            for record in records
        ],
        dtype=np.float64,
    )
    weight_sum = float(np.sum(weights))
    feature_mean = np.sum(features * weights[:, None], axis=0) / weight_sum
    variance = np.sum(
        (features - feature_mean) ** 2 * weights[:, None], axis=0
    ) / weight_sum
    feature_scale = np.sqrt(variance)
    feature_scale[feature_scale < 1e-12] = 1.0
    standardized = (features - feature_mean) / feature_scale
    design = np.column_stack((np.ones(len(features)), standardized))
    weighted_design = design * weights[:, None]
    penalty = np.eye(design.shape[1], dtype=np.float64) * ridge_alpha
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(
        design.T @ weighted_design + penalty,
        design.T @ (weights * target),
    )
    return CompactionBaseline(
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        coefficients=coefficients,
        ridge_alpha=ridge_alpha,
    )
