#!/usr/bin/env python3
"""Evaluate direct coordinate prediction against frame 0 on held-out designs."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time
from typing import Callable

import numpy as np
import torch

from .checkpoint import load_checkpoint
from .data import aligned_rmsd, load_graph_cache, sha256
from .runtime import require_scheduler
from .train import (
    NATIVE_INPUT_EVALUATION_UNIT,
    assert_no_group_leakage,
    read_dataset,
)


def bond_length_mae(
    positions: torch.Tensor,
    target: torch.Tensor,
    edge_index: torch.Tensor,
    edge_kind: torch.Tensor,
) -> float:
    mask = edge_kind == 0
    if not mask.any():
        return float("nan")
    receiver = edge_index[0, mask]
    sender = edge_index[1, mask]
    observed = torch.linalg.vector_norm(positions[receiver] - positions[sender], dim=-1)
    expected = torch.linalg.vector_norm(target[receiver] - target[sender], dim=-1)
    return float(torch.mean(torch.abs(observed - expected)).cpu())


def bootstrap_interval(
    values: np.ndarray,
    *,
    statistic: Callable[[np.ndarray], float],
    rng: np.random.Generator,
    samples: int,
) -> dict[str, float]:
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("bootstrap input must be a nonempty vector")
    estimates = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        draw = values[rng.integers(0, len(values), size=len(values))]
        estimates[index] = statistic(draw)
    return {
        "estimate": float(statistic(values)),
        "ci95_low": float(np.quantile(estimates, 0.025)),
        "ci95_high": float(np.quantile(estimates, 0.975)),
        "n_designs": int(len(values)),
        "bootstrap_samples": int(samples),
    }


def mean(value: np.ndarray) -> float:
    return float(np.mean(value))


def median(value: np.ndarray) -> float:
    return float(np.median(value))


def collapse_by_native_input(
    rows: list[dict[str, object]], metric_fields: tuple[str, ...]
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["input_gsd_sha256"]), []).append(row)
    collapsed: list[dict[str, object]] = []
    for identity, members in sorted(grouped.items()):
        collapsed.append(
            {
                "input_gsd_sha256": identity,
                "design_records": len(members),
                "design_ids": ";".join(
                    sorted(str(row["design_id"]) for row in members)
                ),
                "group_ids": ";".join(
                    sorted({str(row["group_id"]) for row in members})
                ),
                **{
                    field: float(np.mean([float(row[field]) for row in members]))
                    for field in metric_fields
                },
            }
        )
    return collapsed


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="test",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260731)
    parser.add_argument("--allow-local-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.timing_repeats < 1 or args.bootstrap_samples < 100:
        raise SystemExit(
            "--timing-repeats must be positive and --bootstrap-samples >= 100"
        )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")

    dataset_path = args.dataset.resolve()
    checkpoint_path = args.checkpoint.resolve()
    dataset = read_dataset(dataset_path)
    records = dataset["records"]
    assert_no_group_leakage(records)
    selected = [row for row in records if row["split"] == args.split]
    if not selected:
        raise SystemExit(f"dataset has no {args.split} examples")
    model, _, checkpoint = load_checkpoint(checkpoint_path, device=device)
    dataset_digest = sha256(dataset_path)
    if checkpoint["dataset_sha256"] != dataset_digest:
        raise SystemExit("checkpoint was trained from a different dataset manifest")

    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for index, record in enumerate(selected, start=1):
        graph = load_graph_cache(dataset_path.parent / record["cache"]).to(device)
        if graph.target is None:
            raise ValueError(f"{graph.design_id} cache has no target")

        # One untimed warm-up includes lazy CUDA/kernel initialization.
        with torch.no_grad():
            prediction = model(graph)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings: list[float] = []
        for _ in range(args.timing_repeats):
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.no_grad():
                timed_prediction = model(graph)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
        prediction = timed_prediction

        base = graph.particle_is_base
        prediction_rmsd = aligned_rmsd(prediction, graph.target)
        identity_rmsd = aligned_rmsd(graph.positions, graph.target)
        row = {
            "design_id": graph.design_id,
            "group_id": record["group_id"],
            "input_gsd_sha256": record["input_gsd_sha256"],
            "particles": int(graph.positions.shape[0]),
            "base_particles": int(base.sum()),
            "prediction_rmsd_nm": prediction_rmsd,
            "identity_rmsd_nm": identity_rmsd,
            "rmsd_improvement_nm": identity_rmsd - prediction_rmsd,
            "prediction_base_rmsd_nm": aligned_rmsd(
                prediction[base], graph.target[base]
            ),
            "identity_base_rmsd_nm": aligned_rmsd(
                graph.positions[base], graph.target[base]
            ),
            "prediction_bond_length_mae_nm": bond_length_mae(
                prediction,
                graph.target,
                graph.edge_index,
                graph.edge_kind,
            ),
            "identity_bond_length_mae_nm": bond_length_mae(
                graph.positions,
                graph.target,
                graph.edge_index,
                graph.edge_kind,
            ),
            "inference_seconds_median": float(np.median(timings)),
            "inference_seconds_min": float(np.min(timings)),
        }
        rows.append(row)
        print(
            f"[{index}/{len(selected)}] {graph.design_id}: "
            f"identity={identity_rmsd:.6g} nm "
            f"prediction={prediction_rmsd:.6g} nm",
            flush=True,
        )

    fields = list(rows[0])
    temporary = out / "per_design.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, out / "per_design.csv")

    metric_fields = (
        "prediction_rmsd_nm",
        "identity_rmsd_nm",
        "rmsd_improvement_nm",
        "prediction_base_rmsd_nm",
        "identity_base_rmsd_nm",
        "prediction_bond_length_mae_nm",
        "identity_bond_length_mae_nm",
        "inference_seconds_median",
    )
    identities = collapse_by_native_input(rows, metric_fields)
    identity_fields = list(identities[0])
    identity_temporary = out / "per_native_input.csv.tmp"
    with identity_temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=identity_fields)
        writer.writeheader()
        writer.writerows(identities)
    os.replace(identity_temporary, out / "per_native_input.csv")

    rng = np.random.default_rng(args.bootstrap_seed)
    vectors = {
        key: np.asarray([float(row[key]) for row in identities], dtype=np.float64)
        for key in metric_fields
    }
    summary_metrics = {
        key: bootstrap_interval(
            values,
            statistic=(median if key == "inference_seconds_median" else mean),
            rng=rng,
            samples=args.bootstrap_samples,
        )
        for key, values in vectors.items()
    }
    summary = {
        "schema": "origamisim.cg3b_minimizer_surrogate_evaluation/v1",
        "split": args.split,
        "campaign_complete": dataset.get("campaign_complete"),
        "interim_dataset": dataset.get("interim_dataset"),
        "dataset": str(dataset_path),
        "dataset_sha256": dataset_digest,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"],
        "device": str(device),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "bootstrap_seed": args.bootstrap_seed,
        "evaluation_unit": NATIVE_INPUT_EVALUATION_UNIT,
        "design_records": len(rows),
        "unique_native_inputs": len(identities),
        "metrics": summary_metrics,
    }
    atomic_json(out / "summary.json", summary)
    improvement = summary_metrics["rmsd_improvement_nm"]
    print(
        "paired mean RMSD improvement "
        f"{improvement['estimate']:.6g} nm "
        f"(95% CI {improvement['ci95_low']:.6g}, "
        f"{improvement['ci95_high']:.6g})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
