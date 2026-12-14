from __future__ import annotations

import math

import pytest
import torch

from model_sandbox.langevin_surrogate.model import TerminalPrediction
from model_sandbox.langevin_surrogate.reference_calibration import (
    ResidualTemplate,
    apply_residual_calibration,
    load_template,
    save_template,
)


def rotation_z(angle: float) -> torch.Tensor:
    return torch.tensor(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )


def test_residual_calibration_is_rigid_equivariant(tmp_path):
    generator = torch.Generator().manual_seed(7)
    nodes = 12
    reference = torch.randn(nodes, 3, generator=generator)
    base_mean = torch.randn(nodes, 3, generator=generator)
    base_minimum = torch.randn(nodes, 3, generator=generator)
    base_rmsf = torch.rand(nodes, generator=generator)
    mean_residual = torch.randn(nodes, 3, generator=generator) * 0.1
    minimum_residual = torch.randn(nodes, 3, generator=generator) * 0.1
    rmsf_residual = torch.randn(nodes, generator=generator) * 0.01
    template = ResidualTemplate(
        design="fixed_design",
        reference_input_nm=reference,
        mean_residual_nm=mean_residual,
        minimum_residual_nm=minimum_residual,
        rmsf_residual_nm=rmsf_residual,
    )
    path = tmp_path / "template.npz"
    save_template(path, template)
    template = load_template(path)

    rotation = rotation_z(0.71)
    translation = torch.tensor([2.0, -3.0, 0.5])
    current = reference @ rotation + translation
    base = TerminalPrediction(
        mean_nm=base_mean @ rotation + translation,
        minimum_nm=base_minimum @ rotation + translation,
        rmsf_nm=base_rmsf,
    )
    calibrated, input_rmsd = apply_residual_calibration(
        template,
        design="fixed_design",
        current_input_nm=current,
        base_prediction=base,
        input_tolerance_nm=1e-5,
    )
    assert input_rmsd < 1e-6
    torch.testing.assert_close(
        calibrated.mean_nm,
        (base_mean + mean_residual) @ rotation + translation,
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        calibrated.minimum_nm,
        (base_minimum + minimum_residual) @ rotation + translation,
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        calibrated.rmsf_nm,
        base_rmsf + rmsf_residual,
        atol=1e-6,
        rtol=1e-6,
    )


def test_residual_calibration_rejects_nonrigid_input():
    reference = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
    )
    zeros = torch.zeros_like(reference)
    template = ResidualTemplate(
        design="fixed_design",
        reference_input_nm=reference,
        mean_residual_nm=zeros,
        minimum_residual_nm=zeros,
        rmsf_residual_nm=torch.zeros(len(reference)),
    )
    deformed = reference.clone()
    deformed[1, 0] += 0.1
    base = TerminalPrediction(
        mean_nm=zeros,
        minimum_nm=zeros,
        rmsf_nm=torch.zeros(len(reference)),
    )
    with pytest.raises(ValueError, match="input differs"):
        apply_residual_calibration(
            template,
            design="fixed_design",
            current_input_nm=deformed,
            base_prediction=base,
            input_tolerance_nm=1e-4,
        )
