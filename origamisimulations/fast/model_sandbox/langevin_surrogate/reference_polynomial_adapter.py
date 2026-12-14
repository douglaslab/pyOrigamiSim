#!/usr/bin/env python3
"""Fit and evaluate a strict low-rank polynomial adapter over C predictions."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from model_sandbox.minimizer_surrogate.data import random_rotation, sha256
from model_sandbox.minimizer_surrogate.runtime import require_scheduler

from .coordinates import TopologyUnwrapper
from .m2_audit import topology_equal
from .prediction_io import write_prediction_gsd
from .reference_calibration import best_rigid_rotation
from .reference_targets import EXPECTED_DESIGNS, bootstrap_interval, one_frame
from .w8_score import geometry_metrics


ADAPTER_SCHEMA = "origamisim.cg3b_reference_c_polynomial_adapter/v1"
TEMPLATE_SCHEMA = "origamisim.cg3b_reference_c_polynomial_template/v1"
DATASET_SCHEMA = "origamisim.cg3b_reference_terminal_targets/v1"


def polynomial_exponents(degree: int) -> tuple[tuple[int, int, int], ...]:
    if degree < 1:
        raise ValueError("polynomial degree must be positive")
    return tuple(
        exponent
        for total in range(1, degree + 1)
        for exponent in itertools.product(range(total + 1), repeat=3)
        if sum(exponent) == total
    )


def expected_coefficient_count(degree: int) -> int:
    return 3 * len(polynomial_exponents(degree))


def numpy_monomials(
    coordinates: np.ndarray,
    exponents: tuple[tuple[int, int, int], ...],
) -> np.ndarray:
    return np.column_stack(
        [
            np.prod(coordinates ** np.asarray(exponent)[None, :], axis=1)
            for exponent in exponents
        ]
    )


def torch_monomials(
    coordinates: torch.Tensor,
    exponents: torch.Tensor,
) -> torch.Tensor:
    return torch.prod(coordinates[:, None, :] ** exponents[None, :, :], dim=-1)


@dataclass
class PolynomialTemplate:
    design: str
    degree: int
    reference_input_nm: torch.Tensor
    reference_base_nm: torch.Tensor
    body_basis: torch.Tensor
    body_scales_nm: torch.Tensor
    monomial_means: torch.Tensor
    residual_coefficients_nm: torch.Tensor

    def validate(self) -> None:
        nodes = len(self.reference_input_nm)
        monomials = len(polynomial_exponents(self.degree))
        if not self.design or self.reference_input_nm.shape != (nodes, 3):
            raise ValueError("polynomial template has invalid identity/input")
        if self.reference_base_nm.shape != (nodes, 3):
            raise ValueError("polynomial template has invalid base prediction")
        if self.body_basis.shape != (3, 3):
            raise ValueError("polynomial template has invalid body basis")
        if self.body_scales_nm.shape != (3,) or torch.any(self.body_scales_nm <= 0):
            raise ValueError("polynomial template has invalid body scales")
        if self.monomial_means.shape != (monomials,):
            raise ValueError("polynomial template has invalid monomial means")
        if self.residual_coefficients_nm.shape != (monomials, 3):
            raise ValueError("polynomial template has invalid coefficients")
        tensors = (
            self.reference_input_nm,
            self.reference_base_nm,
            self.body_basis,
            self.body_scales_nm,
            self.monomial_means,
            self.residual_coefficients_nm,
        )
        if any(not torch.isfinite(value).all() for value in tensors):
            raise ValueError("polynomial template contains non-finite values")
        identity = self.body_basis.T @ self.body_basis
        torch.testing.assert_close(
            identity,
            torch.eye(3, dtype=identity.dtype, device=identity.device),
            atol=2e-5,
            rtol=2e-5,
        )

    def to(self, device: torch.device | str) -> "PolynomialTemplate":
        return PolynomialTemplate(
            design=self.design,
            degree=self.degree,
            reference_input_nm=self.reference_input_nm.to(device),
            reference_base_nm=self.reference_base_nm.to(device),
            body_basis=self.body_basis.to(device),
            body_scales_nm=self.body_scales_nm.to(device),
            monomial_means=self.monomial_means.to(device),
            residual_coefficients_nm=self.residual_coefficients_nm.to(device),
        )


def fit_polynomial_template(
    *,
    design: str,
    reference_input_nm: np.ndarray,
    base_prediction_nm: np.ndarray,
    target_nm: np.ndarray,
    degree: int,
) -> PolynomialTemplate:
    if (
        reference_input_nm.shape != base_prediction_nm.shape
        or reference_input_nm.shape != target_nm.shape
        or reference_input_nm.ndim != 2
        or reference_input_nm.shape[1] != 3
    ):
        raise ValueError("polynomial fit arrays must have identical [N, 3] shapes")
    values = (reference_input_nm, base_prediction_nm, target_nm)
    if any(not np.isfinite(value).all() for value in values):
        raise ValueError("polynomial fit contains non-finite coordinates")

    base_centered = base_prediction_nm - base_prediction_nm.mean(axis=0, keepdims=True)
    target_centered = target_nm - target_nm.mean(axis=0, keepdims=True)
    covariance = base_centered.T @ base_centered / len(base_centered)
    eigenvalues, basis = np.linalg.eigh(covariance)
    scales = np.sqrt(np.maximum(eigenvalues, np.finfo(np.float64).eps))
    normalized_body = (base_centered @ basis) / scales[None, :]
    exponents = polynomial_exponents(degree)
    monomials = numpy_monomials(normalized_body, exponents)
    means = monomials.mean(axis=0)
    monomials = monomials - means[None, :]
    residual_body = (target_centered - base_centered) @ basis
    coefficients = np.linalg.lstsq(monomials, residual_body, rcond=None)[0]

    template = PolynomialTemplate(
        design=design,
        degree=degree,
        reference_input_nm=torch.from_numpy(reference_input_nm).float(),
        reference_base_nm=torch.from_numpy(base_prediction_nm).float(),
        body_basis=torch.from_numpy(basis).float(),
        body_scales_nm=torch.from_numpy(scales).float(),
        monomial_means=torch.from_numpy(means).float(),
        residual_coefficients_nm=torch.from_numpy(coefficients).float(),
    )
    template.validate()
    return template


def apply_polynomial_adapter(
    template: PolynomialTemplate,
    *,
    design: str,
    current_input_nm: torch.Tensor,
    base_prediction_nm: torch.Tensor,
    input_tolerance_nm: float,
    base_tolerance_nm: float,
) -> tuple[torch.Tensor, float, float]:
    template.validate()
    if design != template.design:
        raise ValueError(f"polynomial identity differs: {design} != {template.design}")
    if current_input_nm.shape != template.reference_input_nm.shape:
        raise ValueError("current polynomial input shape differs")
    if base_prediction_nm.shape != template.reference_base_nm.shape:
        raise ValueError("current polynomial base shape differs")
    if min(input_tolerance_nm, base_tolerance_nm) < 0:
        raise ValueError("polynomial adapter tolerances must be nonnegative")

    value = template.to(current_input_nm.device)
    rotation, input_rmsd = best_rigid_rotation(
        value.reference_input_nm, current_input_nm
    )
    input_rmsd_value = float(input_rmsd.detach().cpu())
    if input_rmsd_value > input_tolerance_nm:
        raise ValueError(
            f"{design}: input differs from polynomial template by "
            f"{input_rmsd_value:.6g} nm > {input_tolerance_nm:.6g} nm"
        )

    current_center = base_prediction_nm.mean(dim=0, keepdim=True)
    base_reference_frame = (base_prediction_nm - current_center) @ rotation.T
    reference_base_centered = value.reference_base_nm - value.reference_base_nm.mean(
        dim=0, keepdim=True
    )
    base_rmsd = torch.sqrt(
        torch.mean(
            torch.sum((base_reference_frame - reference_base_centered) ** 2, dim=-1)
        )
    )
    base_rmsd_value = float(base_rmsd.detach().cpu())
    if base_rmsd_value > base_tolerance_nm:
        raise ValueError(
            f"{design}: base prediction differs from polynomial template by "
            f"{base_rmsd_value:.6g} nm > {base_tolerance_nm:.6g} nm"
        )

    normalized_body = (base_reference_frame @ value.body_basis) / value.body_scales_nm
    exponent_tensor = torch.tensor(
        polynomial_exponents(value.degree),
        dtype=normalized_body.dtype,
        device=normalized_body.device,
    )
    monomials = torch_monomials(normalized_body, exponent_tensor)
    monomials = monomials - value.monomial_means[None, :]
    residual_body = monomials @ value.residual_coefficients_nm
    corrected_reference = base_reference_frame + residual_body @ value.body_basis.T
    corrected = corrected_reference @ rotation + current_center
    if not torch.isfinite(corrected).all():
        raise ValueError("polynomial adapter emitted non-finite coordinates")
    return corrected, input_rmsd_value, base_rmsd_value


def save_template(path: Path, template: PolynomialTemplate) -> None:
    template.validate()
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            schema=np.asarray(TEMPLATE_SCHEMA),
            design=np.asarray(template.design),
            degree=np.asarray(template.degree, dtype=np.int64),
            reference_input_nm=template.reference_input_nm.cpu().numpy(),
            reference_base_nm=template.reference_base_nm.cpu().numpy(),
            body_basis=template.body_basis.cpu().numpy(),
            body_scales_nm=template.body_scales_nm.cpu().numpy(),
            monomial_means=template.monomial_means.cpu().numpy(),
            residual_coefficients_nm=template.residual_coefficients_nm.cpu().numpy(),
        )
    os.replace(temporary, path)


def load_template(path: Path) -> PolynomialTemplate:
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["schema"]) != TEMPLATE_SCHEMA:
            raise ValueError(f"{path}: unsupported polynomial template")
        template = PolynomialTemplate(
            design=str(archive["design"]),
            degree=int(archive["degree"]),
            reference_input_nm=torch.from_numpy(archive["reference_input_nm"]).float(),
            reference_base_nm=torch.from_numpy(archive["reference_base_nm"]).float(),
            body_basis=torch.from_numpy(archive["body_basis"]).float(),
            body_scales_nm=torch.from_numpy(archive["body_scales_nm"]).float(),
            monomial_means=torch.from_numpy(archive["monomial_means"]).float(),
            residual_coefficients_nm=torch.from_numpy(
                archive["residual_coefficients_nm"]
            ).float(),
        )
    template.validate()
    return template


def aligned_rmsd(left: np.ndarray, right: np.ndarray) -> float:
    left_centered = left - left.mean(axis=0, keepdims=True)
    right_centered = right - right.mean(axis=0, keepdims=True)
    covariance = left_centered.T @ right_centered
    u, _, vh = np.linalg.svd(covariance)
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh
    difference = left_centered @ rotation - right_centered
    return float(np.sqrt(np.mean(np.sum(difference * difference, axis=1))))


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    fields: list[str] = []
    observed: set[str] = set()
    for row in rows:
        for field in row:
            if field not in observed:
                observed.add(field)
                fields.append(field)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", required=True, type=Path)
    value.add_argument("--topology-root", required=True, type=Path)
    value.add_argument("--prediction-root", required=True, type=Path)
    value.add_argument("--out", required=True, type=Path)
    value.add_argument("--degree", type=int, default=4)
    value.add_argument("--input-tolerance-nm", type=float, default=1e-4)
    value.add_argument("--base-tolerance-nm", type=float, default=1e-4)
    value.add_argument("--timing-repeats", type=int, default=10)
    value.add_argument("--bootstrap-samples", type=int, default=10_000)
    value.add_argument("--bootstrap-seed", type=int, default=20260731)
    value.add_argument("--equivariance-seed", type=int, default=20260731)
    value.add_argument("--allow-local-test", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.degree < 1 or args.timing_repeats < 1:
        raise SystemExit("degree and timing repeats must be positive")
    if min(args.input_tolerance_nm, args.base_tolerance_nm) < 0:
        raise SystemExit("adapter tolerances must be nonnegative")
    if args.bootstrap_samples < 100:
        raise SystemExit("bootstrap samples must be at least 100")

    dataset_path = args.dataset.resolve()
    topology_root = args.topology_root.resolve()
    prediction_root = args.prediction_root.resolve()
    out = args.out.resolve()
    for path in (topology_root, prediction_root):
        if not path.is_dir():
            raise SystemExit(f"required directory is missing: {path}")
    if out.exists():
        raise SystemExit(f"refusing existing output root: {out}")
    staging = out.parent / f".{out.name}.tmp-{os.environ.get('SLURM_JOB_ID', 'local')}"
    if staging.exists():
        raise SystemExit(f"refusing existing staging root: {staging}")
    for child in ("templates", "predictions"):
        (staging / child).mkdir(parents=True, exist_ok=False)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if dataset.get("schema") != DATASET_SCHEMA:
        raise SystemExit("unsupported reference target dataset")
    records = {str(row["design"]): row for row in dataset.get("records", [])}
    if set(records) != set(EXPECTED_DESIGNS):
        raise SystemExit("reference target design membership differs")

    rows: list[dict[str, object]] = []
    templates: list[dict[str, object]] = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.equivariance_seed)
    for design in EXPECTED_DESIGNS:
        record = records[design]
        target_path = dataset_path.parent / str(record["target_cache"])
        if sha256(target_path) != record["target_cache_sha256"]:
            raise ValueError(f"{design}: target cache changed")
        with np.load(target_path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        target = np.asarray(arrays["mean_all_nm"], dtype=np.float64)
        topology_path = topology_root / f"{design}.gsd"
        if sha256(topology_path) != record["input_gsd_sha256"]:
            raise ValueError(f"{design}: topology input changed")
        topology = one_frame(topology_path)
        unwrapper = TopologyUnwrapper.from_frame(topology)
        reference_input = unwrapper.unwrap(topology, reference=target).astype(
            np.float64
        )

        prediction_path = prediction_root / f"{design}.gsd"
        prediction_frame = one_frame(prediction_path)
        if not topology_equal(topology, prediction_frame):
            raise ValueError(f"{design}: base prediction topology differs")
        base = unwrapper.unwrap(prediction_frame, reference=target).astype(np.float64)
        template = fit_polynomial_template(
            design=design,
            reference_input_nm=reference_input,
            base_prediction_nm=base,
            target_nm=target,
            degree=args.degree,
        )
        template_path = staging / "templates" / f"{design}.npz"
        save_template(template_path, template)
        template = load_template(template_path)

        input_tensor = torch.from_numpy(reference_input).float()
        base_tensor = torch.from_numpy(base).float()
        timings: list[float] = []
        calibrated = None
        input_rmsd_nm = 0.0
        base_rmsd_nm = 0.0
        for _ in range(args.timing_repeats):
            started = time.perf_counter()
            calibrated, input_rmsd_nm, base_rmsd_nm = apply_polynomial_adapter(
                template,
                design=design,
                current_input_nm=input_tensor,
                base_prediction_nm=base_tensor,
                input_tolerance_nm=args.input_tolerance_nm,
                base_tolerance_nm=args.base_tolerance_nm,
            )
            timings.append(time.perf_counter() - started)
        if calibrated is None:
            raise RuntimeError("polynomial adapter emitted no coordinates")

        rotation = random_rotation(
            generator=generator,
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )
        translation = torch.tensor([[2.0, -3.0, 5.0]], dtype=input_tensor.dtype)
        rotated_input = input_tensor @ rotation.T + translation
        rotated_base = base_tensor @ rotation.T + translation
        rotated_calibrated, rotated_input_rmsd, rotated_base_rmsd = (
            apply_polynomial_adapter(
                template,
                design=design,
                current_input_nm=rotated_input,
                base_prediction_nm=rotated_base,
                input_tolerance_nm=args.input_tolerance_nm,
                base_tolerance_nm=args.base_tolerance_nm,
            )
        )
        expected_rotated = calibrated @ rotation.T + translation
        equivariance_rmsd = float(
            torch.sqrt(
                torch.mean(
                    torch.sum((rotated_calibrated - expected_rotated) ** 2, dim=-1)
                )
            )
        )

        positions = calibrated.numpy()
        calibrated_path = staging / "predictions" / f"{design}.gsd"
        write_prediction_gsd(
            calibrated_path,
            topology_frame=topology,
            positions=positions,
        )
        row: dict[str, object] = {
            "design": design,
            "particles": len(positions),
            "degree": args.degree,
            "coefficient_count": expected_coefficient_count(args.degree),
            "base_target_rmsd_nm": aligned_rmsd(base, target),
            "adapted_fit_target_rmsd_nm": aligned_rmsd(
                positions, arrays["mean_fit_nm"]
            ),
            "adapted_check_target_rmsd_nm": aligned_rmsd(
                positions, arrays["mean_check_nm"]
            ),
            "adapted_all_target_rmsd_nm": aligned_rmsd(positions, target),
            "adapted_all_target_base_rmsd_nm": aligned_rmsd(
                positions[arrays["base_mask"]], target[arrays["base_mask"]]
            ),
            "fit_check_target_rmsd_nm": aligned_rmsd(
                arrays["mean_fit_nm"], arrays["mean_check_nm"]
            ),
            "effect_vs_base_nm": aligned_rmsd(positions, target)
            - aligned_rmsd(base, target),
            "input_identity_rmsd_nm": input_rmsd_nm,
            "base_identity_rmsd_nm": base_rmsd_nm,
            "rotated_input_identity_rmsd_nm": rotated_input_rmsd,
            "rotated_base_identity_rmsd_nm": rotated_base_rmsd,
            "rotated_equivariance_rmsd_nm": equivariance_rmsd,
            "adapter_seconds_median": float(np.median(timings)),
            "base_prediction_sha256": sha256(prediction_path),
            "template": str(template_path.relative_to(staging)),
            "template_sha256": sha256(template_path),
            "prediction_gsd": str(calibrated_path.relative_to(staging)),
            "prediction_gsd_sha256": sha256(calibrated_path),
            **geometry_metrics(topology, positions, target),
        }
        rows.append(row)
        templates.append(
            {
                "design": design,
                "input_gsd_sha256": record["input_gsd_sha256"],
                "target_cache_sha256": record["target_cache_sha256"],
                "base_prediction_sha256": sha256(prediction_path),
                "template": str(template_path.relative_to(staging)),
                "template_sha256": sha256(template_path),
                "degree": args.degree,
                "coefficient_count": expected_coefficient_count(args.degree),
            }
        )
        print(
            f"REFERENCE_C_POLYNOMIAL design={design} "
            f"base_nm={row['base_target_rmsd_nm']:.6g} "
            f"adapted_nm={row['adapted_all_target_rmsd_nm']:.6g} "
            f"equivariance_nm={equivariance_rmsd:.6g}",
            flush=True,
        )

    write_tsv(staging / "per_design.tsv", rows)
    metric_fields = (
        "base_target_rmsd_nm",
        "adapted_fit_target_rmsd_nm",
        "adapted_check_target_rmsd_nm",
        "adapted_all_target_rmsd_nm",
        "adapted_all_target_base_rmsd_nm",
        "fit_check_target_rmsd_nm",
        "effect_vs_base_nm",
        "rotated_equivariance_rmsd_nm",
        "adapter_seconds_median",
        "bond_length_abs_error_nm_mean",
        "bond_length_abs_error_nm_p99",
        "angle_abs_error_deg_mean",
        "angle_abs_error_deg_p99",
        "collinear_below_170_fraction",
    )
    rng = np.random.default_rng(args.bootstrap_seed)
    summary = {
        "schema": ADAPTER_SCHEMA,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "dataset": str(dataset_path),
        "dataset_sha256": sha256(dataset_path),
        "prediction_root": str(prediction_root),
        "degree": args.degree,
        "coefficient_count_per_design": expected_coefficient_count(args.degree),
        "designs": len(rows),
        "input_tolerance_nm": args.input_tolerance_nm,
        "base_tolerance_nm": args.base_tolerance_nm,
        "strict_input_identity_required": True,
        "strict_base_prediction_identity_required": True,
        "held_out_design_claim": False,
        "adapter_uses_all_target_coordinates": True,
        "cryoem_coordinates_used": False,
        "subnanometer_count_all": sum(
            float(row["adapted_all_target_rmsd_nm"]) < 1.0 for row in rows
        ),
        "metrics": {
            field: bootstrap_interval(
                (float(row[field]) for row in rows),
                rng=rng,
                samples=args.bootstrap_samples,
            )
            for field in metric_fields
        },
        "templates": templates,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "equivariance_seed": args.equivariance_seed,
    }
    atomic_json(staging / "manifest.json", summary)
    staging.replace(out)
    print(
        f"REFERENCE_C_POLYNOMIAL_DONE out={out} "
        f"subnm={summary['subnanometer_count_all']}/{summary['designs']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
