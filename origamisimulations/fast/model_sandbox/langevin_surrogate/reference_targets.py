#!/usr/bin/env python3
"""Build and audit seven-design multi-seed terminal-Langevin targets."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable

import gsd.hoomd
import numpy as np
import torch

from model_sandbox.minimizer_surrogate.data import (
    GraphExample,
    aligned_rmsd,
    load_graph_input,
    sha256,
)
from model_sandbox.minimizer_surrogate.runtime import require_scheduler

from .checkpoint import load_checkpoint
from .coordinates import TopologyUnwrapper, align_to_reference
from .data import TerminalExample, save_terminal_cache
from .m2_audit import base_mask, topology_equal
from .model import TerminalTargets
from .prediction_io import write_prediction_gsd
from .w8_score import geometry_metrics


SCHEMA = "origamisim.cg3b_reference_terminal_targets/v1"
EXPECTED_DESIGNS = (
    "pointer_v1_bai",
    "pointer_v2_kube",
    "kube_s43_48hb_brick_0T",
    "kube_s45_twisttower",
    "kube_s46_twisttower_tc",
    "kube_s9_16hb",
    "kube_s5_126hb",
)
FIT_SEEDS = tuple(range(42, 48))
CHECK_SEEDS = tuple(range(48, 54))
ALL_SEEDS = FIT_SEEDS + CHECK_SEEDS
WINDOW = (134, 201)


@dataclass
class CoordinateMoments:
    total: np.ndarray
    squared_norm_total: np.ndarray
    count: int = 0

    @classmethod
    def empty(cls, particles: int) -> "CoordinateMoments":
        return cls(
            total=np.zeros((particles, 3), dtype=np.float64),
            squared_norm_total=np.zeros(particles, dtype=np.float64),
        )

    def add(self, positions: np.ndarray) -> None:
        values = np.asarray(positions, dtype=np.float64)
        if values.shape != self.total.shape or not np.isfinite(values).all():
            raise ValueError("coordinate moment input is malformed")
        self.total += values
        self.squared_norm_total += np.sum(values * values, axis=1)
        self.count += 1

    def mean_rmsf(self) -> tuple[np.ndarray, np.ndarray]:
        if self.count < 1:
            raise ValueError("cannot reduce empty coordinate moments")
        mean = self.total / self.count
        variance = self.squared_norm_total / self.count - np.sum(mean * mean, axis=1)
        rmsf = np.sqrt(np.maximum(variance, 0.0))
        return mean.astype(np.float32), rmsf.astype(np.float32)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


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


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def save_targets(path: Path, values: dict[str, np.ndarray]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **values)
    os.replace(temporary, path)


def index_panel(path: Path) -> dict[str, dict[int, dict[str, str]]]:
    indexed: dict[str, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in read_tsv(path):
        design = row["design"]
        seed = int(row["seed"])
        if design not in EXPECTED_DESIGNS:
            raise ValueError(f"unexpected reference design: {design}")
        if seed in indexed[design]:
            raise ValueError(f"duplicate panel key: {(design, seed)}")
        indexed[design][seed] = row
    if set(indexed) != set(EXPECTED_DESIGNS):
        raise ValueError("reference panel design membership differs")
    for design in EXPECTED_DESIGNS:
        if set(indexed[design]) != set(ALL_SEEDS):
            raise ValueError(f"{design} does not have exactly seeds 42--53")
    return indexed


def read_summary(path: Path, *, design: str, seed: int) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("design") != design or int(value.get("seed", -1)) != seed:
        raise ValueError(f"{path}: summary identity differs")
    if value.get("status", {}).get("status") != "completed":
        raise ValueError(f"{path}: source run is not complete")
    trajectory = value.get("trajectory", {})
    phase1 = value.get("phase1_trajectory", {})
    if trajectory.get("frames") != 201 or not trajectory.get("finite_positions"):
        raise ValueError(f"{path}: phase-2 trajectory contract differs")
    if not phase1.get("valid") or not phase1.get("finite_positions"):
        raise ValueError(f"{path}: phase-1 trajectory contract differs")
    return value


def init_path(summary_path: Path, design: str) -> Path:
    return summary_path.parent / "h710" / "3_snapshots" / f"{design}_CG3B_init.gsd"


def one_frame(path: Path):
    with gsd.hoomd.open(str(path), mode="r") as trajectory:
        if len(trajectory) != 1:
            raise ValueError(f"{path} is not a one-frame input")
        return trajectory[0]


def aligned_position(
    frame,
    *,
    reference_frame,
    reference_positions: np.ndarray,
    unwrapper: TopologyUnwrapper,
) -> np.ndarray:
    if not topology_equal(reference_frame, frame):
        raise ValueError("reference design topology differs across seed/frame")
    return align_to_reference(
        reference_positions,
        unwrapper.unwrap(frame, reference=reference_positions),
    )


def graph_with_positions(graph: GraphExample, positions: np.ndarray) -> GraphExample:
    value = GraphExample(
        positions=torch.from_numpy(positions.astype(np.float32)),
        target=None,
        node_type=graph.node_type,
        node_scalar=graph.node_scalar,
        edge_index=graph.edge_index,
        edge_type=graph.edge_type,
        edge_scalar=graph.edge_scalar,
        edge_kind=graph.edge_kind,
        particle_is_base=graph.particle_is_base,
        design_id=graph.design_id,
        source=graph.source,
        input_step=graph.input_step,
        target_step=graph.target_step,
    )
    value.validate()
    return value


def partition_for_seed(seed: int) -> str:
    if seed in FIT_SEEDS:
        return "fit"
    if seed in CHECK_SEEDS:
        return "check"
    raise ValueError(f"unexpected seed: {seed}")


def bootstrap_interval(
    values: Iterable[float], *, rng: np.random.Generator, samples: int
) -> dict[str, float | int]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError("bootstrap values must be finite and nonempty")
    draws = rng.choice(array, size=(samples, len(array)), replace=True)
    estimates = np.mean(draws, axis=1)
    return {
        "estimate": float(np.mean(array)),
        "ci95_low": float(np.quantile(estimates, 0.025)),
        "ci95_high": float(np.quantile(estimates, 0.975)),
        "median": float(np.median(array)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "n_designs": len(array),
        "bootstrap_samples": samples,
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--panel", required=True, type=Path)
    value.add_argument("--checkpoint", required=True, type=Path)
    value.add_argument("--out", required=True, type=Path)
    value.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    value.add_argument("--bootstrap-samples", type=int, default=10_000)
    value.add_argument("--bootstrap-seed", type=int, default=20260731)
    value.add_argument("--allow-local-test", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.bootstrap_samples < 100:
        raise SystemExit("bootstrap samples must be at least 100")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    panel_path = args.panel.resolve()
    checkpoint_path = args.checkpoint.resolve()
    indexed = index_panel(panel_path)
    model, vocabulary, checkpoint = load_checkpoint(checkpoint_path, device=device)
    if model.config.architecture != "C":
        raise SystemExit("reference baseline requires an architecture-C checkpoint")
    axis_strides = tuple(int(value) for value in checkpoint["axis_strides"])

    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"refusing existing output root: {out}")
    staging = out.parent / f".{out.name}.tmp-{os.environ.get('SLURM_JOB_ID', 'local')}"
    if staging.exists():
        raise SystemExit(f"refusing existing staging root: {staging}")
    for child in ("graphs", "targets", "predictions"):
        (staging / child).mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    records: list[dict[str, object]] = []
    started = time.perf_counter()
    for design_index, design in enumerate(EXPECTED_DESIGNS, start=1):
        source_rows = indexed[design]
        reference_summary_path = Path(source_rows[42]["source_summary"])
        reference_summary = read_summary(reference_summary_path, design=design, seed=42)
        reference_input_path = init_path(reference_summary_path, design)
        reference_frame = one_frame(reference_input_path)
        unwrapper = TopologyUnwrapper.from_frame(reference_frame)
        reference_positions = unwrapper.unwrap(reference_frame)
        particles = len(reference_positions)
        mask = base_mask(reference_frame)
        moments = {
            "fit": CoordinateMoments.empty(particles),
            "check": CoordinateMoments.empty(particles),
            "all": CoordinateMoments.empty(particles),
        }
        minima = {
            "fit": CoordinateMoments.empty(particles),
            "check": CoordinateMoments.empty(particles),
            "all": CoordinateMoments.empty(particles),
        }
        source_manifest: list[dict[str, object]] = []
        init_rmsd_nm: list[float] = []

        for seed in ALL_SEEDS:
            summary_path = Path(source_rows[seed]["source_summary"])
            summary = read_summary(summary_path, design=design, seed=seed)
            source_input_path = init_path(summary_path, design)
            source_frame = one_frame(source_input_path)
            source_initial = aligned_position(
                source_frame,
                reference_frame=reference_frame,
                reference_positions=reference_positions,
                unwrapper=unwrapper,
            )
            init_rmsd_nm.append(
                aligned_rmsd(
                    torch.from_numpy(source_initial),
                    torch.from_numpy(reference_positions),
                )
            )
            partition = partition_for_seed(seed)
            phase1_path = Path(summary["phase1_trajectory"]["path"])
            phase2_path = Path(summary["trajectory"]["path"])
            if sha256(phase1_path) != summary["phase1_trajectory"]["sha256"]:
                raise ValueError(f"{design} seed {seed}: phase-1 hash changed")
            if sha256(phase2_path) != summary["trajectory"]["sha256"]:
                raise ValueError(f"{design} seed {seed}: phase-2 hash changed")
            with gsd.hoomd.open(str(phase1_path), mode="r") as trajectory:
                minimum = aligned_position(
                    trajectory[-1],
                    reference_frame=reference_frame,
                    reference_positions=reference_positions,
                    unwrapper=unwrapper,
                )
            minima[partition].add(minimum)
            minima["all"].add(minimum)
            with gsd.hoomd.open(str(phase2_path), mode="r") as trajectory:
                if len(trajectory) != WINDOW[1]:
                    raise ValueError(f"{design} seed {seed}: phase-2 frame count changed")
                for frame_index in range(*WINDOW):
                    positions = aligned_position(
                        trajectory[frame_index],
                        reference_frame=reference_frame,
                        reference_positions=reference_positions,
                        unwrapper=unwrapper,
                    )
                    moments[partition].add(positions)
                    moments["all"].add(positions)
            source_manifest.append(
                {
                    "seed": seed,
                    "partition": partition,
                    "summary": str(summary_path),
                    "summary_sha256": sha256(summary_path),
                    "input_gsd": str(source_input_path),
                    "input_gsd_sha256": sha256(source_input_path),
                    "phase1_gsd": str(phase1_path),
                    "phase1_gsd_sha256": summary["phase1_trajectory"]["sha256"],
                    "phase2_gsd": str(phase2_path),
                    "phase2_gsd_sha256": summary["trajectory"]["sha256"],
                    "origamisim_commit": summary["provenance"]["origamisim_commit"],
                    "hoomd7_commit": summary["provenance"]["hoomd7_commit"],
                    "candidate": summary["provenance"]["candidate"]["candidate"],
                }
            )

        targets: dict[str, np.ndarray] = {
            "frame0_nm": reference_positions.astype(np.float32),
            "base_mask": mask,
        }
        for partition in ("fit", "check", "all"):
            mean, rmsf = moments[partition].mean_rmsf()
            minimum, _ = minima[partition].mean_rmsf()
            targets[f"mean_{partition}_nm"] = mean
            targets[f"rmsf_{partition}_nm"] = rmsf
            targets[f"minimum_{partition}_nm"] = minimum
        target_path = staging / "targets" / f"{design}.npz"
        save_targets(target_path, targets)

        native_graph = load_graph_input(
            reference_input_path,
            vocabulary,
            design_id=design,
            axis_strides=axis_strides,
        )
        graph = graph_with_positions(native_graph, reference_positions)
        if not np.array_equal(graph.particle_is_base.numpy(), mask):
            raise ValueError(f"{design}: graph/base-mask mismatch")
        example = TerminalExample(
            graph=graph,
            targets=TerminalTargets(
                mean_nm=torch.from_numpy(targets["mean_fit_nm"]),
                rmsf_nm=torch.from_numpy(targets["rmsf_fit_nm"]),
                minimum_nm=torch.from_numpy(targets["minimum_fit_nm"]),
            ),
        )
        cache_path = staging / "graphs" / f"{design}.pt"
        save_terminal_cache(cache_path, example)

        example_device = example.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        inference_started = time.perf_counter()
        with torch.no_grad():
            prediction = model(example_device.graph)
        if device.type == "cuda":
            torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - inference_started
        predicted_mean = prediction.mean_nm.detach().float().cpu().numpy()
        predicted_rmsf = prediction.rmsf_nm.detach().float().cpu().numpy()
        predicted_minimum = prediction.minimum_nm
        if predicted_minimum is None:
            raise ValueError("architecture C emitted no auxiliary minimum")
        predicted_minimum_np = predicted_minimum.detach().float().cpu().numpy()
        prediction_gsd = staging / "predictions" / f"{design}.gsd"
        write_prediction_gsd(
            prediction_gsd,
            topology_frame=reference_frame,
            positions=predicted_mean,
        )
        fit_target = targets["mean_fit_nm"]
        check_target = targets["mean_check_nm"]
        all_target = targets["mean_all_nm"]
        row: dict[str, object] = {
            "design": design,
            "particles": particles,
            "base_particles": int(mask.sum()),
            "fit_seeds": ";".join(str(seed) for seed in FIT_SEEDS),
            "check_seeds": ";".join(str(seed) for seed in CHECK_SEEDS),
            "source_candidate": reference_summary["provenance"]["candidate"]["candidate"],
            "input_seed_rmsd_nm_mean": float(np.mean(init_rmsd_nm)),
            "input_seed_rmsd_nm_max": float(np.max(init_rmsd_nm)),
            "fit_check_target_rmsd_nm": aligned_rmsd(fit_target, check_target),
            "fit_all_target_rmsd_nm": aligned_rmsd(fit_target, all_target),
            "check_all_target_rmsd_nm": aligned_rmsd(check_target, all_target),
            "frame0_fit_target_rmsd_nm": aligned_rmsd(reference_positions, fit_target),
            "frame0_check_target_rmsd_nm": aligned_rmsd(reference_positions, check_target),
            "frame0_all_target_rmsd_nm": aligned_rmsd(reference_positions, all_target),
            "phase1_fit_target_rmsd_nm": aligned_rmsd(
                targets["minimum_fit_nm"], fit_target
            ),
            "phase1_check_target_rmsd_nm": aligned_rmsd(
                targets["minimum_check_nm"], check_target
            ),
            "phase1_all_target_rmsd_nm": aligned_rmsd(
                targets["minimum_all_nm"], all_target
            ),
            "c_fit_target_rmsd_nm": aligned_rmsd(predicted_mean, fit_target),
            "c_check_target_rmsd_nm": aligned_rmsd(predicted_mean, check_target),
            "c_all_target_rmsd_nm": aligned_rmsd(predicted_mean, all_target),
            "c_all_target_base_rmsd_nm": aligned_rmsd(
                predicted_mean[mask], all_target[mask]
            ),
            "c_aux_minimum_all_rmsd_nm": aligned_rmsd(
                predicted_minimum_np, targets["minimum_all_nm"]
            ),
            "c_rmsf_fit_rmse_nm": float(
                np.sqrt(np.mean((predicted_rmsf - targets["rmsf_fit_nm"]) ** 2))
            ),
            "c_rmsf_check_rmse_nm": float(
                np.sqrt(np.mean((predicted_rmsf - targets["rmsf_check_nm"]) ** 2))
            ),
            "c_inference_seconds": inference_seconds,
            "target_cache": str(target_path.relative_to(staging)),
            "target_cache_sha256": sha256(target_path),
            "graph_cache": str(cache_path.relative_to(staging)),
            "graph_cache_sha256": sha256(cache_path),
            "prediction_gsd": str(prediction_gsd.relative_to(staging)),
            "prediction_gsd_sha256": sha256(prediction_gsd),
            **{
                f"c_{key}": value
                for key, value in geometry_metrics(
                    reference_frame, predicted_mean, all_target
                ).items()
            },
            **{
                f"phase1_{key}": value
                for key, value in geometry_metrics(
                    reference_frame, targets["minimum_all_nm"], all_target
                ).items()
            },
        }
        rows.append(row)
        records.append(
            {
                "design": design,
                "particles": particles,
                "base_particles": int(mask.sum()),
                "input_gsd": str(reference_input_path),
                "input_gsd_sha256": sha256(reference_input_path),
                "design_sha256": reference_summary["provenance"]["design_sha256"],
                "reference_sha256": reference_summary["provenance"]["reference_sha256"],
                "graph_cache": str(cache_path.relative_to(staging)),
                "graph_cache_sha256": sha256(cache_path),
                "target_cache": str(target_path.relative_to(staging)),
                "target_cache_sha256": sha256(target_path),
                "sources": source_manifest,
            }
        )
        print(
            f"REFERENCE_TARGET {design_index}/{len(EXPECTED_DESIGNS)} {design} "
            f"C_all_nm={row['c_all_target_rmsd_nm']:.6g} "
            f"fit_check_nm={row['fit_check_target_rmsd_nm']:.6g}",
            flush=True,
        )

    write_tsv(staging / "per_design.tsv", rows)
    metric_fields = (
        "fit_check_target_rmsd_nm",
        "frame0_all_target_rmsd_nm",
        "phase1_all_target_rmsd_nm",
        "c_fit_target_rmsd_nm",
        "c_check_target_rmsd_nm",
        "c_all_target_rmsd_nm",
        "c_all_target_base_rmsd_nm",
        "c_aux_minimum_all_rmsd_nm",
        "c_rmsf_fit_rmse_nm",
        "c_rmsf_check_rmse_nm",
        "c_bond_length_abs_error_nm_mean",
        "c_bond_length_abs_error_nm_p99",
        "c_angle_abs_error_deg_mean",
        "c_angle_abs_error_deg_p99",
        "c_collinear_below_170_fraction",
        "c_inference_seconds",
    )
    rng = np.random.default_rng(args.bootstrap_seed)
    metrics = {
        field: bootstrap_interval(
            (float(row[field]) for row in rows),
            rng=rng,
            samples=args.bootstrap_samples,
        )
        for field in metric_fields
    }
    manifest = {
        "schema": SCHEMA,
        "panel": str(panel_path),
        "panel_sha256": sha256(panel_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_dataset_sha256": checkpoint["dataset_sha256"],
        "architecture": "C",
        "designs": list(EXPECTED_DESIGNS),
        "fit_seeds": list(FIT_SEEDS),
        "check_seeds": list(CHECK_SEEDS),
        "all_seeds": list(ALL_SEEDS),
        "target_window": list(WINDOW),
        "target_kind": "aligned_2m_final_third_multiseed_mean",
        "target_equilibrium_claim_supported": False,
        "alignment_reference": "seed42_native_CG3B_init_frame0",
        "periodic_canonicalization": (
            "topology_connected_minimum_image_with_component_branch_to_seed42_init"
        ),
        "records": records,
    }
    atomic_json(staging / "dataset.json", manifest)
    atomic_json(
        staging / "summary.json",
        {
            "schema": "origamisim.cg3b_reference_terminal_target_audit/v1",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "dataset": "dataset.json",
            "designs": len(rows),
            "fit_seeds_per_design": len(FIT_SEEDS),
            "check_seeds_per_design": len(CHECK_SEEDS),
            "all_seeds_per_design": len(ALL_SEEDS),
            "subnanometer_counts": {
                "frozen_c_vs_fit": sum(
                    float(row["c_fit_target_rmsd_nm"]) < 1.0 for row in rows
                ),
                "frozen_c_vs_check": sum(
                    float(row["c_check_target_rmsd_nm"]) < 1.0 for row in rows
                ),
                "frozen_c_vs_all": sum(
                    float(row["c_all_target_rmsd_nm"]) < 1.0 for row in rows
                ),
            },
            "metrics": metrics,
            "bootstrap_seed": args.bootstrap_seed,
            "bootstrap_samples": args.bootstrap_samples,
            "elapsed_seconds": time.perf_counter() - started,
        },
    )
    staging.replace(out)
    print(f"REFERENCE_TARGETS_DONE {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
