#!/usr/bin/env python3
"""Evaluate a terminal surrogate on held-out native-input identities."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time
from typing import Callable

import gsd.hoomd
import numpy as np
import torch

from model_sandbox.minimizer_surrogate.data import aligned_rmsd, sha256
from model_sandbox.minimizer_surrogate.runtime import require_scheduler

from .checkpoint import load_checkpoint
from .compaction import (
    compaction_features,
    fit_compaction_baseline_statistics,
    target_rg_ratio,
)
from .data import (
    NATIVE_INPUT_EVALUATION_UNIT,
    TARGET_POLICIES,
    TargetPolicy,
    load_terminal_cache,
    read_terminal_dataset,
    select_target_policy,
)
from .prediction_io import write_prediction_gsd
from .w8_score import geometry_metrics


GEOMETRY_FLOAT_FIELDS = (
    "bond_length_min_nm",
    "bond_length_abs_error_nm_mean",
    "bond_length_abs_error_nm_median",
    "bond_length_abs_error_nm_p95",
    "bond_length_abs_error_nm_p99",
    "bond_length_abs_error_nm_max",
    "angle_abs_error_deg_mean",
    "angle_abs_error_deg_median",
    "angle_abs_error_deg_p95",
    "angle_abs_error_deg_p99",
    "angle_abs_error_deg_max",
    "collinear_below_170_fraction",
)


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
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
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def prefixed_geometry(
    prefix: str,
    frame,
    positions: np.ndarray,
    target: np.ndarray,
) -> dict[str, object]:
    return {
        f"{prefix}_{key}": value
        for key, value in geometry_metrics(frame, positions, target).items()
    }


def save_prediction(
    path: Path,
    *,
    mean_nm: np.ndarray,
    rmsf_nm: np.ndarray,
    minimum_nm: np.ndarray | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = {"mean_nm": mean_nm, "rmsf_nm": rmsf_nm}
    if minimum_nm is not None:
        payload["minimum_nm"] = minimum_nm
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(temporary, path)


def collapse_by_native_input(
    rows: list[dict[str, object]], metric_fields: tuple[str, ...]
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["input_gsd_sha256"]), []).append(row)
    output: list[dict[str, object]] = []
    for identity, members in sorted(grouped.items()):
        output.append(
            {
                "input_gsd_sha256": identity,
                "design_records": len(members),
                "design_ids": ";".join(sorted(str(row["design_id"]) for row in members)),
                "group_ids": ";".join(sorted({str(row["group_id"]) for row in members})),
                "drift_verdicts": ";".join(
                    sorted({str(row["drift_verdict"]) for row in members})
                ),
                **{
                    field: float(np.mean([float(row[field]) for row in members]))
                    for field in metric_fields
                },
            }
        )
    return output


def bootstrap_interval(
    values: np.ndarray,
    *,
    statistic: Callable[[np.ndarray], float],
    rng: np.random.Generator,
    samples: int,
) -> dict[str, float | int]:
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("bootstrap input must be a finite nonempty vector")
    draws = rng.choice(values, size=(samples, len(values)), replace=True)
    estimates = np.asarray([statistic(draw) for draw in draws])
    return {
        "estimate": statistic(values),
        "ci95_low": float(np.quantile(estimates, 0.025)),
        "ci95_high": float(np.quantile(estimates, 0.975)),
        "median": float(np.median(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "n_unique_native_inputs": len(values),
        "bootstrap_samples": samples,
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", required=True, type=Path)
    value.add_argument("--checkpoint", required=True, type=Path)
    value.add_argument("--out", required=True, type=Path)
    value.add_argument("--target-policy", required=True, choices=TARGET_POLICIES)
    value.add_argument("--split", choices=("validation", "test"), default="test")
    value.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    value.add_argument("--timing-repeats", type=int, default=5)
    value.add_argument("--bootstrap-samples", type=int, default=10_000)
    value.add_argument("--bootstrap-seed", type=int, default=20260731)
    value.add_argument("--allow-local-test", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.timing_repeats < 1 or args.bootstrap_samples < 100:
        raise SystemExit("timing repeats must be positive and bootstrap samples >= 100")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")

    dataset_path = args.dataset.resolve()
    checkpoint_path = args.checkpoint.resolve()
    dataset = read_terminal_dataset(dataset_path)
    target_policy: TargetPolicy = args.target_policy
    records = select_target_policy(dataset, target_policy)
    selected = [record for record in records if record["split"] == args.split]
    training_records = [record for record in records if record["split"] == "train"]
    model, _, checkpoint = load_checkpoint(checkpoint_path, device=device)
    dataset_digest = sha256(dataset_path)
    if checkpoint["dataset_sha256"] != dataset_digest:
        raise SystemExit("checkpoint was trained from a different dataset manifest")
    if checkpoint["target_policy"] != target_policy:
        raise SystemExit("checkpoint and evaluation target policies differ")

    compaction_feature_rows: list[np.ndarray] = []
    compaction_target_ratios: list[float] = []
    for record in training_records:
        training_example = load_terminal_cache(
            dataset_path.parent / str(record["cache"])
        )
        compaction_feature_rows.append(compaction_features(training_example))
        compaction_target_ratios.append(target_rg_ratio(training_example))
    compaction = fit_compaction_baseline_statistics(
        np.stack(compaction_feature_rows),
        np.asarray(compaction_target_ratios, dtype=np.float64),
        training_records,
    )

    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    atomic_json(
        out / "compaction_baseline.json",
        compaction.to_dict()
        | {
            "training_records": len(training_records),
            "training_unique_native_inputs": len(
                {
                    str(record["input_gsd_sha256"])
                    for record in training_records
                }
            ),
            "target_policy": target_policy,
        },
    )
    rows: list[dict[str, object]] = []
    for index, record in enumerate(selected, start=1):
        example = load_terminal_cache(dataset_path.parent / str(record["cache"]))
        example_device = example.to(device)
        with torch.no_grad():
            prediction = model(example_device.graph)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings: list[float] = []
        for _ in range(args.timing_repeats):
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.no_grad():
                timed_prediction = model(example_device.graph)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
        prediction = timed_prediction

        graph = example.graph
        targets = example.targets
        if targets.minimum_nm is None:
            raise ValueError("terminal cache has no true phase-1 minimum")
        predicted_mean = prediction.mean_nm.detach().float().cpu().numpy()
        predicted_rmsf = prediction.rmsf_nm.detach().float().cpu().numpy()
        predicted_minimum = (
            None
            if prediction.minimum_nm is None
            else prediction.minimum_nm.detach().float().cpu().numpy()
        )
        mean_target = targets.mean_nm.numpy()
        minimum_target = targets.minimum_nm.numpy()
        input_positions = graph.positions.numpy()
        base = graph.particle_is_base.numpy()
        compaction_positions = compaction.predict_positions(example)
        compaction_ratio = compaction.predict_ratio(example)
        observed_rg_ratio = target_rg_ratio(example)
        input_path = Path(str(record["input_gsd"]))
        with gsd.hoomd.open(str(input_path), mode="r") as trajectory:
            if len(trajectory) != 1:
                raise ValueError(f"{input_path} is not a one-frame native input")
            frame = trajectory[0]
        if int(frame.particles.N) != len(input_positions):
            raise ValueError(f"{record['design_id']}: input topology/cache differ")

        prediction_stem = Path(str(record["cache"])).stem
        prediction_path = out / "predictions" / f"{prediction_stem}.npz"
        prediction_gsd = out / "predictions" / f"{prediction_stem}.gsd"
        save_prediction(
            prediction_path,
            mean_nm=predicted_mean,
            rmsf_nm=predicted_rmsf,
            minimum_nm=predicted_minimum,
        )
        write_prediction_gsd(
            prediction_gsd,
            topology_frame=frame,
            positions=predicted_mean,
        )
        row: dict[str, object] = {
            "design_id": record["design_id"],
            "seed": record["seed"],
            "group_id": record["group_id"],
            "split_group_id": record.get("split_group_id", ""),
            "input_gsd_sha256": record["input_gsd_sha256"],
            "drift_verdict": record["drift_verdict"],
            "particles": len(input_positions),
            "base_particles": int(np.sum(base)),
            "prediction_mean_rmsd_nm": aligned_rmsd(predicted_mean, mean_target),
            "frame0_mean_rmsd_nm": aligned_rmsd(input_positions, mean_target),
            "phase1_mean_rmsd_nm": aligned_rmsd(minimum_target, mean_target),
            "compaction_mean_rmsd_nm": aligned_rmsd(
                compaction_positions, mean_target
            ),
            "prediction_minus_frame0_mean_rmsd_nm": aligned_rmsd(
                predicted_mean, mean_target
            )
            - aligned_rmsd(input_positions, mean_target),
            "prediction_minus_phase1_mean_rmsd_nm": aligned_rmsd(
                predicted_mean, mean_target
            )
            - aligned_rmsd(minimum_target, mean_target),
            "compaction_minus_phase1_mean_rmsd_nm": aligned_rmsd(
                compaction_positions, mean_target
            )
            - aligned_rmsd(minimum_target, mean_target),
            "prediction_minus_compaction_mean_rmsd_nm": aligned_rmsd(
                predicted_mean, mean_target
            )
            - aligned_rmsd(compaction_positions, mean_target),
            "prediction_mean_base_rmsd_nm": aligned_rmsd(
                predicted_mean[base], mean_target[base]
            ),
            "frame0_mean_base_rmsd_nm": aligned_rmsd(
                input_positions[base], mean_target[base]
            ),
            "phase1_mean_base_rmsd_nm": aligned_rmsd(
                minimum_target[base], mean_target[base]
            ),
            "compaction_mean_base_rmsd_nm": aligned_rmsd(
                compaction_positions[base], mean_target[base]
            ),
            "compaction_predicted_rg_ratio": compaction_ratio,
            "compaction_target_rg_ratio": observed_rg_ratio,
            "compaction_rg_ratio_error": compaction_ratio - observed_rg_ratio,
            "rmsf_rmse_nm": float(
                np.sqrt(np.mean((predicted_rmsf - targets.rmsf_nm.numpy()) ** 2))
            ),
            "rmsf_mae_nm": float(
                np.mean(np.abs(predicted_rmsf - targets.rmsf_nm.numpy()))
            ),
            "target_rmsf_mean_nm": float(np.mean(targets.rmsf_nm.numpy())),
            "prediction_rmsf_mean_nm": float(np.mean(predicted_rmsf)),
            "inference_seconds_median": float(np.median(timings)),
            "inference_seconds_min": float(np.min(timings)),
            "prediction_cache": str(prediction_path.relative_to(out)),
            "prediction_cache_sha256": sha256(prediction_path),
            "prediction_gsd": str(prediction_gsd.relative_to(out)),
            "prediction_gsd_sha256": sha256(prediction_gsd),
            **prefixed_geometry(
                "prediction", frame, predicted_mean, mean_target
            ),
            **prefixed_geometry("frame0", frame, input_positions, mean_target),
            **prefixed_geometry("phase1", frame, minimum_target, mean_target),
            **prefixed_geometry(
                "compaction", frame, compaction_positions, mean_target
            ),
        }
        if predicted_minimum is not None:
            row.update(
                {
                    "aux_minimum_rmsd_nm": aligned_rmsd(
                        predicted_minimum, minimum_target
                    ),
                    "aux_minimum_base_rmsd_nm": aligned_rmsd(
                        predicted_minimum[base], minimum_target[base]
                    ),
                    **prefixed_geometry(
                        "aux_minimum", frame, predicted_minimum, minimum_target
                    ),
                }
            )
        rows.append(row)
        print(
            f"TERMINAL_EVAL {index}/{len(selected)} {record['design_id']} "
            f"prediction_nm={row['prediction_mean_rmsd_nm']:.6g} "
            f"phase1_nm={row['phase1_mean_rmsd_nm']:.6g}",
            flush=True,
        )

    write_csv(out / "per_record.csv", rows)
    metric_fields: list[str] = [
        "prediction_mean_rmsd_nm",
        "frame0_mean_rmsd_nm",
        "phase1_mean_rmsd_nm",
        "compaction_mean_rmsd_nm",
        "prediction_minus_frame0_mean_rmsd_nm",
        "prediction_minus_phase1_mean_rmsd_nm",
        "compaction_minus_phase1_mean_rmsd_nm",
        "prediction_minus_compaction_mean_rmsd_nm",
        "prediction_mean_base_rmsd_nm",
        "frame0_mean_base_rmsd_nm",
        "phase1_mean_base_rmsd_nm",
        "compaction_mean_base_rmsd_nm",
        "compaction_predicted_rg_ratio",
        "compaction_target_rg_ratio",
        "compaction_rg_ratio_error",
        "rmsf_rmse_nm",
        "rmsf_mae_nm",
        "target_rmsf_mean_nm",
        "prediction_rmsf_mean_nm",
        "inference_seconds_median",
    ]
    for prefix in ("prediction", "frame0", "phase1", "compaction"):
        metric_fields.extend(f"{prefix}_{field}" for field in GEOMETRY_FLOAT_FIELDS)
        metric_fields.extend(
            (
                f"{prefix}_bonds_below_0p15_nm",
                f"{prefix}_bonds_below_0p05_nm",
            )
        )
    if model.config.architecture == "C":
        metric_fields.extend(("aux_minimum_rmsd_nm", "aux_minimum_base_rmsd_nm"))
        metric_fields.extend(
            f"aux_minimum_{field}" for field in GEOMETRY_FLOAT_FIELDS
        )
        metric_fields.extend(
            ("aux_minimum_bonds_below_0p15_nm", "aux_minimum_bonds_below_0p05_nm")
        )
    metric_tuple = tuple(metric_fields)
    identities = collapse_by_native_input(rows, metric_tuple)
    write_csv(out / "per_native_input.csv", identities)

    rng = np.random.default_rng(args.bootstrap_seed)
    metrics = {
        field: bootstrap_interval(
            np.asarray([float(row[field]) for row in identities], dtype=np.float64),
            statistic=(
                lambda values: float(np.median(values))
                if field == "inference_seconds_median"
                else float(np.mean(values))
            ),
            rng=rng,
            samples=args.bootstrap_samples,
        )
        for field in metric_tuple
    }
    summary = {
        "schema": "origamisim.cg3b_terminal_surrogate_evaluation/v1",
        "architecture": model.config.architecture,
        "split": args.split,
        "target_policy": target_policy,
        "target_definition": dataset["target_definition"],
        "dataset": str(dataset_path),
        "dataset_sha256": dataset_digest,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"],
        "compaction_baseline": {
            "path": "compaction_baseline.json",
            "sha256": sha256(out / "compaction_baseline.json"),
            "fit_split": "train",
            "consumes": "true_phase1_minimum_and_pre_phase2_graph_features",
        },
        "device": str(device),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "bootstrap_seed": args.bootstrap_seed,
        "evaluation_unit": NATIVE_INPUT_EVALUATION_UNIT,
        "design_records": len(rows),
        "unique_native_inputs": len(identities),
        "cryo_em": {
            "designs_scored": 0,
            "reason": "no native-input identity in this M2 corpus is bound to an atomic reference",
        },
        "metrics": metrics,
    }
    atomic_json(out / "summary.json", summary)
    effect = metrics["prediction_minus_phase1_mean_rmsd_nm"]
    print(
        "paired prediction-minus-phase1 mean RMSD "
        f"{effect['estimate']:.6g} nm "
        f"(95% CI {effect['ci95_low']:.6g}, {effect['ci95_high']:.6g})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
