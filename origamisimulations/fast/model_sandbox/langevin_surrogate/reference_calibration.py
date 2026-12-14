#!/usr/bin/env python3
"""Build a strict seven-design residual calibration over architecture C."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from model_sandbox.minimizer_surrogate.data import aligned_rmsd, random_rotation, sha256
from model_sandbox.minimizer_surrogate.runtime import require_scheduler

from .checkpoint import load_checkpoint
from .data import rotate_terminal_example
from .model import TerminalPrediction
from .prediction_io import write_prediction_gsd
from .reference_finetune import read_reference_dataset
from .reference_targets import EXPECTED_DESIGNS, bootstrap_interval, one_frame
from .w8_score import geometry_metrics


CALIBRATION_SCHEMA = "origamisim.cg3b_reference_c_residual_calibration/v1"
TEMPLATE_SCHEMA = "origamisim.cg3b_reference_c_residual_template/v1"


@dataclass
class ResidualTemplate:
    design: str
    reference_input_nm: torch.Tensor
    mean_residual_nm: torch.Tensor
    minimum_residual_nm: torch.Tensor
    rmsf_residual_nm: torch.Tensor

    def validate(self) -> None:
        nodes = len(self.reference_input_nm)
        if not self.design or self.reference_input_nm.shape != (nodes, 3):
            raise ValueError("residual template has invalid identity/input")
        if self.mean_residual_nm.shape != (nodes, 3):
            raise ValueError("residual template has invalid mean residual")
        if self.minimum_residual_nm.shape != (nodes, 3):
            raise ValueError("residual template has invalid minimum residual")
        if self.rmsf_residual_nm.shape != (nodes,):
            raise ValueError("residual template has invalid RMSF residual")
        tensors = (
            self.reference_input_nm,
            self.mean_residual_nm,
            self.minimum_residual_nm,
            self.rmsf_residual_nm,
        )
        if any(not torch.isfinite(value).all() for value in tensors):
            raise ValueError("residual template contains non-finite values")

    def to(self, device: torch.device | str) -> "ResidualTemplate":
        return ResidualTemplate(
            design=self.design,
            reference_input_nm=self.reference_input_nm.to(device),
            mean_residual_nm=self.mean_residual_nm.to(device),
            minimum_residual_nm=self.minimum_residual_nm.to(device),
            rmsf_residual_nm=self.rmsf_residual_nm.to(device),
        )


def save_template(path: Path, template: ResidualTemplate) -> None:
    template.validate()
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            schema=np.asarray(TEMPLATE_SCHEMA),
            design=np.asarray(template.design),
            reference_input_nm=template.reference_input_nm.cpu().numpy(),
            mean_residual_nm=template.mean_residual_nm.cpu().numpy(),
            minimum_residual_nm=template.minimum_residual_nm.cpu().numpy(),
            rmsf_residual_nm=template.rmsf_residual_nm.cpu().numpy(),
        )
    os.replace(temporary, path)


def load_template(path: Path) -> ResidualTemplate:
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["schema"]) != TEMPLATE_SCHEMA:
            raise ValueError(f"{path}: unsupported residual template")
        value = ResidualTemplate(
            design=str(archive["design"]),
            reference_input_nm=torch.from_numpy(archive["reference_input_nm"]).float(),
            mean_residual_nm=torch.from_numpy(archive["mean_residual_nm"]).float(),
            minimum_residual_nm=torch.from_numpy(
                archive["minimum_residual_nm"]
            ).float(),
            rmsf_residual_nm=torch.from_numpy(archive["rmsf_residual_nm"]).float(),
        )
    value.validate()
    return value


def best_rigid_rotation(
    reference: torch.Tensor,
    current: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the row-vector rotation mapping reference onto current."""

    if reference.shape != current.shape or reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError("calibration inputs must have identical [N, 3] shapes")
    reference_centered = reference - reference.mean(dim=0, keepdim=True)
    current_centered = current - current.mean(dim=0, keepdim=True)
    covariance = reference_centered.T @ current_centered
    u, _, vh = torch.linalg.svd(covariance)
    rotation = u @ vh
    if torch.linalg.det(rotation) < 0:
        correction = torch.eye(3, device=reference.device, dtype=reference.dtype)
        correction[-1, -1] = -1
        rotation = u @ correction @ vh
    mapped = reference_centered @ rotation
    residual_rmsd = torch.sqrt(
        torch.mean(torch.sum((mapped - current_centered) ** 2, dim=-1))
    )
    return rotation, residual_rmsd


def apply_residual_calibration(
    template: ResidualTemplate,
    *,
    design: str,
    current_input_nm: torch.Tensor,
    base_prediction: TerminalPrediction,
    input_tolerance_nm: float,
) -> tuple[TerminalPrediction, float]:
    """Apply an input-bound equivariant residual to one C prediction."""

    template.validate()
    if design != template.design:
        raise ValueError(f"calibration identity differs: {design} != {template.design}")
    if base_prediction.minimum_nm is None:
        raise ValueError("architecture C calibration requires a minimum prediction")
    if input_tolerance_nm < 0:
        raise ValueError("input tolerance must be nonnegative")
    device = current_input_nm.device
    value = template.to(device)
    rotation, input_rmsd = best_rigid_rotation(
        value.reference_input_nm, current_input_nm
    )
    input_rmsd_value = float(input_rmsd.detach().cpu())
    if input_rmsd_value > input_tolerance_nm:
        raise ValueError(
            f"{design}: input differs from calibrated structure by "
            f"{input_rmsd_value:.6g} nm > {input_tolerance_nm:.6g} nm"
        )
    output = TerminalPrediction(
        mean_nm=base_prediction.mean_nm + value.mean_residual_nm @ rotation,
        minimum_nm=(
            base_prediction.minimum_nm + value.minimum_residual_nm @ rotation
        ),
        rmsf_nm=base_prediction.rmsf_nm + value.rmsf_residual_nm,
    )
    if not (
        torch.isfinite(output.mean_nm).all()
        and torch.isfinite(output.minimum_nm).all()
        and torch.isfinite(output.rmsf_nm).all()
    ):
        raise ValueError("calibrated C output contains non-finite values")
    return output, input_rmsd_value


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing empty table: {path}")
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
    value.add_argument("--checkpoint", required=True, type=Path)
    value.add_argument("--out", required=True, type=Path)
    value.add_argument("--input-tolerance-nm", type=float, default=1e-4)
    value.add_argument("--timing-repeats", type=int, default=10)
    value.add_argument("--bootstrap-samples", type=int, default=10_000)
    value.add_argument("--bootstrap-seed", type=int, default=20260731)
    value.add_argument("--equivariance-seed", type=int, default=20260731)
    value.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    value.add_argument("--allow-local-test", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.input_tolerance_nm < 0 or args.timing_repeats < 1:
        raise SystemExit("input tolerance must be nonnegative and timing positive")
    if args.bootstrap_samples < 100:
        raise SystemExit("bootstrap samples must be at least 100")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    dataset_path = args.dataset.resolve()
    checkpoint_path = args.checkpoint.resolve()
    dataset, records = read_reference_dataset(
        dataset_path,
        target_partition="all",
        selected_designs=set(EXPECTED_DESIGNS),
    )
    model, _, checkpoint = load_checkpoint(checkpoint_path, device=device)
    if model.config.architecture != "C":
        raise SystemExit("residual calibration requires architecture C")
    model.eval()

    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"refusing existing output root: {out}")
    staging = out.parent / f".{out.name}.tmp-{os.environ.get('SLURM_JOB_ID', 'local')}"
    if staging.exists():
        raise SystemExit(f"refusing existing staging root: {staging}")
    for child in ("templates", "predictions"):
        (staging / child).mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    template_records: list[dict[str, object]] = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.equivariance_seed)
    for record in records:
        design = str(record["design"])
        example = record["example"]
        arrays: dict[str, np.ndarray] = record["arrays"]
        value = example.to(device)
        if example.targets.minimum_nm is None:
            raise ValueError(f"{design}: reference target has no phase-1 minimum")
        with torch.no_grad():
            base = model(value.graph)
        if base.minimum_nm is None:
            raise ValueError("architecture C emitted no minimum")
        template = ResidualTemplate(
            design=design,
            reference_input_nm=example.graph.positions,
            mean_residual_nm=(
                example.targets.mean_nm - base.mean_nm.detach().cpu()
            ),
            minimum_residual_nm=(
                example.targets.minimum_nm - base.minimum_nm.detach().cpu()
            ),
            rmsf_residual_nm=(
                example.targets.rmsf_nm - base.rmsf_nm.detach().cpu()
            ),
        )
        template_path = staging / "templates" / f"{design}.npz"
        save_template(template_path, template)
        template = load_template(template_path).to(device)

        timings: list[float] = []
        calibrated: TerminalPrediction | None = None
        input_rmsd_nm = 0.0
        for _ in range(args.timing_repeats):
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.no_grad():
                base_timed = model(value.graph)
                calibrated, input_rmsd_nm = apply_residual_calibration(
                    template,
                    design=design,
                    current_input_nm=value.graph.positions,
                    base_prediction=base_timed,
                    input_tolerance_nm=args.input_tolerance_nm,
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
        if calibrated is None or calibrated.minimum_nm is None:
            raise RuntimeError("calibration timing emitted no prediction")

        rotation = random_rotation(
            generator=generator,
            dtype=example.graph.positions.dtype,
            device=example.graph.positions.device,
        )
        rotated = rotate_terminal_example(example, rotation).to(device)
        with torch.no_grad():
            rotated_base = model(rotated.graph)
            rotated_calibrated, rotated_input_rmsd_nm = apply_residual_calibration(
                template,
                design=design,
                current_input_nm=rotated.graph.positions,
                base_prediction=rotated_base,
                input_tolerance_nm=args.input_tolerance_nm,
            )

        positions = calibrated.mean_nm.detach().float().cpu().numpy()
        minimum = calibrated.minimum_nm.detach().float().cpu().numpy()
        rmsf = calibrated.rmsf_nm.detach().float().cpu().numpy()
        topology = one_frame(Path(record["record"]["input_gsd"]))
        prediction_path = staging / "predictions" / f"{design}.gsd"
        write_prediction_gsd(
            prediction_path,
            topology_frame=topology,
            positions=positions,
        )
        target_all = arrays["mean_all_nm"]
        row: dict[str, object] = {
            "design": design,
            "particles": int(record["record"]["particles"]),
            "calibrated_fit_target_rmsd_nm": aligned_rmsd(
                positions, arrays["mean_fit_nm"]
            ),
            "calibrated_check_target_rmsd_nm": aligned_rmsd(
                positions, arrays["mean_check_nm"]
            ),
            "calibrated_all_target_rmsd_nm": aligned_rmsd(positions, target_all),
            "calibrated_all_target_base_rmsd_nm": aligned_rmsd(
                positions[arrays["base_mask"]], target_all[arrays["base_mask"]]
            ),
            "calibrated_minimum_all_rmsd_nm": aligned_rmsd(
                minimum, arrays["minimum_all_nm"]
            ),
            "calibrated_rmsf_all_rmse_nm": float(
                np.sqrt(np.mean((rmsf - arrays["rmsf_all_nm"]) ** 2))
            ),
            "fit_check_target_rmsd_nm": aligned_rmsd(
                arrays["mean_fit_nm"], arrays["mean_check_nm"]
            ),
            "input_identity_rmsd_nm": input_rmsd_nm,
            "rotated_input_identity_rmsd_nm": rotated_input_rmsd_nm,
            "rotated_equivariance_rmsd_nm": float(
                torch.sqrt(
                    torch.mean(
                        torch.sum(
                            (
                                rotated_calibrated.mean_nm.float()
                                - rotated.targets.mean_nm.float()
                            )
                            ** 2,
                            dim=-1,
                        )
                    )
                ).detach().cpu()
            ),
            "inference_plus_calibration_seconds_median": float(np.median(timings)),
            "template": str(template_path.relative_to(staging)),
            "template_sha256": sha256(template_path),
            "prediction_gsd": str(prediction_path.relative_to(staging)),
            "prediction_gsd_sha256": sha256(prediction_path),
            **geometry_metrics(topology, positions, target_all),
        }
        rows.append(row)
        template_records.append(
            {
                "design": design,
                "input_gsd_sha256": record["record"]["input_gsd_sha256"],
                "graph_cache_sha256": record["record"]["graph_cache_sha256"],
                "target_cache_sha256": record["record"]["target_cache_sha256"],
                "template": str(template_path.relative_to(staging)),
                "template_sha256": sha256(template_path),
                "nodes": len(example.graph.positions),
            }
        )
        print(
            f"REFERENCE_C_CALIBRATION {design} "
            f"all_nm={row['calibrated_all_target_rmsd_nm']:.6g} "
            f"equivariance_nm={row['rotated_equivariance_rmsd_nm']:.6g}",
            flush=True,
        )

    write_tsv(staging / "per_design.tsv", rows)
    metric_fields = (
        "calibrated_fit_target_rmsd_nm",
        "calibrated_check_target_rmsd_nm",
        "calibrated_all_target_rmsd_nm",
        "calibrated_all_target_base_rmsd_nm",
        "calibrated_minimum_all_rmsd_nm",
        "calibrated_rmsf_all_rmse_nm",
        "fit_check_target_rmsd_nm",
        "rotated_equivariance_rmsd_nm",
        "inference_plus_calibration_seconds_median",
        "bond_length_abs_error_nm_mean",
        "bond_length_abs_error_nm_p99",
        "angle_abs_error_deg_mean",
        "angle_abs_error_deg_p99",
        "collinear_below_170_fraction",
    )
    rng = np.random.default_rng(args.bootstrap_seed)
    summary = {
        "schema": CALIBRATION_SCHEMA,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "dataset": str(dataset_path),
        "dataset_sha256": sha256(dataset_path),
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": sha256(checkpoint_path),
        "source_checkpoint_epoch": checkpoint["epoch"],
        "designs": len(rows),
        "input_tolerance_nm": args.input_tolerance_nm,
        "strict_input_identity_required": True,
        "held_out_design_claim": False,
        "calibration_uses_all_target_coordinates": True,
        "cryoem_coordinates_used": False,
        "subnanometer_count_all": sum(
            float(row["calibrated_all_target_rmsd_nm"]) < 1.0 for row in rows
        ),
        "metrics": {
            field: bootstrap_interval(
                (float(row[field]) for row in rows),
                rng=rng,
                samples=args.bootstrap_samples,
            )
            for field in metric_fields
        },
        "templates": template_records,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "equivariance_seed": args.equivariance_seed,
        "target_kind": dataset["target_kind"],
    }
    atomic_json(staging / "manifest.json", summary)
    staging.replace(out)
    print(
        f"REFERENCE_C_CALIBRATION_DONE out={out} "
        f"subnm={summary['subnanometer_count_all']}/{summary['designs']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
