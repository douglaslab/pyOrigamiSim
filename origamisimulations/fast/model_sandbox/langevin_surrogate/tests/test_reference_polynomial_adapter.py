from __future__ import annotations

import numpy as np
import pytest
import torch

from model_sandbox.langevin_surrogate.reference_polynomial_adapter import (
    apply_polynomial_adapter,
    expected_coefficient_count,
    fit_polynomial_template,
    load_template,
    numpy_monomials,
    polynomial_exponents,
    save_template,
)


def synthetic_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(31)
    reference_input = rng.normal(size=(500, 3)) * np.array([1.5, 3.0, 8.0])
    base = reference_input + 0.03 * rng.normal(size=reference_input.shape)
    centered = base - base.mean(axis=0, keepdims=True)
    eigenvalues, basis = np.linalg.eigh(centered.T @ centered / len(centered))
    scales = np.sqrt(eigenvalues)
    body = (centered @ basis) / scales[None, :]
    exponents = polynomial_exponents(4)
    design = numpy_monomials(body, exponents)
    design -= design.mean(axis=0, keepdims=True)
    coefficients = rng.normal(scale=0.01, size=(len(exponents), 3))
    target = base + (design @ coefficients) @ basis.T
    return reference_input, base, target


def test_quartic_template_fits_and_rotates_equivariantly(tmp_path) -> None:
    reference_input, base, target = synthetic_case()
    template = fit_polynomial_template(
        design="toy",
        reference_input_nm=reference_input,
        base_prediction_nm=base,
        target_nm=target,
        degree=4,
    )
    assert template.residual_coefficients_nm.numel() == 102
    assert expected_coefficient_count(4) == 102

    path = tmp_path / "template.npz"
    save_template(path, template)
    template = load_template(path)
    input_tensor = torch.from_numpy(reference_input).float()
    base_tensor = torch.from_numpy(base).float()
    adapted, input_rmsd, base_rmsd = apply_polynomial_adapter(
        template,
        design="toy",
        current_input_nm=input_tensor,
        base_prediction_nm=base_tensor,
        input_tolerance_nm=1e-4,
        base_tolerance_nm=1e-4,
    )
    np.testing.assert_allclose(adapted.numpy(), target, atol=2e-5, rtol=2e-5)
    assert input_rmsd < 1e-5
    assert base_rmsd < 1e-5

    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    translation = torch.tensor([[2.0, -4.0, 7.0]], dtype=torch.float32)
    rotated, rotated_input_rmsd, rotated_base_rmsd = apply_polynomial_adapter(
        template,
        design="toy",
        current_input_nm=input_tensor @ rotation.T + translation,
        base_prediction_nm=base_tensor @ rotation.T + translation,
        input_tolerance_nm=1e-4,
        base_tolerance_nm=1e-4,
    )
    torch.testing.assert_close(
        rotated,
        adapted @ rotation.T + translation,
        atol=2e-5,
        rtol=2e-5,
    )
    assert rotated_input_rmsd < 1e-5
    assert rotated_base_rmsd < 1e-5


def test_polynomial_template_rejects_identity_and_base_changes() -> None:
    reference_input, base, target = synthetic_case()
    template = fit_polynomial_template(
        design="toy",
        reference_input_nm=reference_input,
        base_prediction_nm=base,
        target_nm=target,
        degree=4,
    )
    input_tensor = torch.from_numpy(reference_input).float()
    base_tensor = torch.from_numpy(base).float()
    changed_input = input_tensor.clone()
    changed_input[0, 0] += 0.1
    with pytest.raises(ValueError, match="input differs"):
        apply_polynomial_adapter(
            template,
            design="toy",
            current_input_nm=changed_input,
            base_prediction_nm=base_tensor,
            input_tolerance_nm=1e-4,
            base_tolerance_nm=1e-4,
        )

    changed_base = base_tensor.clone()
    changed_base[0, 1] += 0.1
    with pytest.raises(ValueError, match="base prediction differs"):
        apply_polynomial_adapter(
            template,
            design="toy",
            current_input_nm=input_tensor,
            base_prediction_nm=changed_base,
            input_tolerance_nm=1e-4,
            base_tolerance_nm=1e-4,
        )
