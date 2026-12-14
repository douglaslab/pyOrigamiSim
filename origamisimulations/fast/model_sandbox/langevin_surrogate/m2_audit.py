"""Audit phase-2 equilibration windows and phase-1 waypoints.

Production execution is fail-closed outside Slurm. The audit reads existing
H710 trajectories; it never launches or modifies a simulation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any

import gsd.hoomd
import numpy as np

from model_sandbox.langevin_surrogate.coordinates import (
    TopologyUnwrapper,
    align_to_reference,
    displacement_cosine,
    rmsd,
)

FRAME_COUNT = 201
THIRD_WINDOWS = ((0, 67), (67, 134), (134, 201))
SIXTH_BOUNDARIES = (0, 33, 67, 100, 134, 167, 201)
CANDIDATE_WINDOWS = {
    "final_half": (100, 201),
    "final_third": (134, 201),
    "final_quarter": (150, 201),
    "final_sixth": (167, 201),
}
EXPECTED_SPLITS = {"train": 145, "validation": 31, "test": 31}
NUMERIC_METRICS = (
    "t1_t2_rmsd_nm",
    "t2_t3_rmsd_nm",
    "t1_t3_rmsd_nm",
    "base_t1_t2_rmsd_nm",
    "base_t2_t3_rmsd_nm",
    "base_t1_t3_rmsd_nm",
    "third_direction_cosine",
    "third_additivity",
    "late_direction_cosine",
    "final_third_final_sixth_rmsd_nm",
    "base_final_third_final_sixth_rmsd_nm",
    "tail_shift_null_p95_nm",
    "base_tail_shift_null_p95_nm",
    "tail_shift_to_null_p95",
    "base_tail_shift_to_null_p95",
    "target_mean_sampling_p95_nm",
    "base_target_mean_sampling_p95_nm",
    "linear_drift_nm_per_million_steps",
    "base_linear_drift_nm_per_million_steps",
    "final_third_rmsf_rms_nm",
    "final_third_rmsf_mean_nm",
    "final_third_rmsf_median_nm",
    "final_third_rmsf_p95_nm",
    "init_to_target_rmsd_nm",
    "phase1_to_target_rmsd_nm",
    "base_init_to_target_rmsd_nm",
    "base_phase1_to_target_rmsd_nm",
    "phase1_waypoint_improvement_nm",
    "base_phase1_waypoint_improvement_nm",
    "phase1_waypoint_ratio",
    "base_phase1_waypoint_ratio",
    "final_frame_to_target_rmsd_nm",
    "base_final_frame_to_target_rmsd_nm",
    "final_half_to_final_third_rmsd_nm",
    "final_quarter_to_final_third_rmsd_nm",
    "final_sixth_to_final_third_rmsd_nm",
)


def require_scheduler(*, allow_local_test: bool) -> None:
    if os.environ.get("SLURM_JOB_ID") or allow_local_test:
        return
    raise SystemExit(
        "refusing scientific analysis outside a scheduler allocation; "
        "--allow-local-test is only for synthetic tests"
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write an empty table: {path}")
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def topology_equal(reference, candidate) -> bool:
    if int(reference.particles.N) != int(candidate.particles.N):
        return False
    if list(reference.particles.types) != list(candidate.particles.types):
        return False
    if not np.array_equal(reference.particles.typeid, candidate.particles.typeid):
        return False
    for name in ("bonds", "angles", "dihedrals"):
        left = getattr(reference, name)
        right = getattr(candidate, name)
        if int(left.N) != int(right.N) or list(left.types) != list(right.types):
            return False
        if not np.array_equal(left.typeid, right.typeid):
            return False
        if not np.array_equal(left.group, right.group):
            return False
    return True


def base_mask(frame) -> np.ndarray:
    names = [str(value) for value in frame.particles.types]
    ids = np.asarray(frame.particles.typeid, dtype=np.int64)
    mask = np.asarray(
        [names[int(index)].split(".", 1)[0] == "base" for index in ids],
        dtype=np.bool_,
    )
    if not mask.any():
        raise ValueError("trajectory contains no base particles")
    return mask


def moving_block_indices(
    n_frames: int,
    sample_size: int,
    block_frames: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Circular moving-block sample indices."""

    if not 0 < block_frames <= n_frames or sample_size < 1:
        raise ValueError("invalid moving-block bootstrap dimensions")
    values: list[int] = []
    offsets = np.arange(block_frames, dtype=np.int64)
    while len(values) < sample_size:
        start = int(rng.integers(0, n_frames))
        values.extend(((start + offsets) % n_frames).tolist())
    return np.asarray(values[:sample_size], dtype=np.int64)


def temporal_uncertainty(
    window: np.ndarray,
    mask: np.ndarray,
    *,
    replicates: int,
    block_frames: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Estimate sampling uncertainty from linear-detrended residuals.

    Resampling the raw terminal window would let persistent drift inflate its
    own stationary null. Removing the per-coordinate linear trend keeps the
    observed target and tail shift unchanged while the bootstrap measures only
    the residual fluctuations around that trend.
    """

    target = window.mean(axis=0, dtype=np.float64)
    time = np.arange(len(window), dtype=np.float64)
    time -= time.mean()
    denominator = float(np.dot(time, time))
    centered = window.astype(np.float64) - target
    slope = np.tensordot(time, centered, axes=(0, 0)) / denominator
    stationary = window.astype(np.float64) - time[:, None, None] * slope
    mean_errors = np.empty(replicates, dtype=np.float64)
    base_mean_errors = np.empty(replicates, dtype=np.float64)
    tail_errors = np.empty(replicates, dtype=np.float64)
    base_tail_errors = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        full_indices = moving_block_indices(len(window), len(window), block_frames, rng)
        sample = stationary[full_indices].mean(axis=0, dtype=np.float64)
        mean_errors[index] = rmsd(sample, target)
        base_mean_errors[index] = rmsd(sample, target, mask)

        tail_indices = moving_block_indices(len(window), 34, block_frames, rng)
        tail = stationary[tail_indices].mean(axis=0, dtype=np.float64)
        tail_errors[index] = rmsd(tail, target)
        base_tail_errors[index] = rmsd(tail, target, mask)

    return {
        "target_mean_sampling_p95_nm": float(np.quantile(mean_errors, 0.95)),
        "base_target_mean_sampling_p95_nm": float(np.quantile(base_mean_errors, 0.95)),
        "tail_shift_null_p95_nm": float(np.quantile(tail_errors, 0.95)),
        "base_tail_shift_null_p95_nm": float(np.quantile(base_tail_errors, 0.95)),
    }


def classify_drift(third_additivity: float, tail_shift_to_null_p95: float) -> str:
    """Combine the independent additivity and detrended-noise diagnostics."""

    if third_additivity > 0.75 and tail_shift_to_null_p95 > 1.0:
        return "persistent_drift"
    if third_additivity <= 0.75 and tail_shift_to_null_p95 <= 1.0:
        return "diffusion_compatible"
    return "mixed_inconclusive"


def linear_drift(
    coordinates: np.ndarray,
    steps: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """RMS coordinate slope in nm per million steps."""

    if mask is not None:
        coordinates = coordinates[:, mask]
    times = (np.asarray(steps, dtype=np.float64) - float(np.mean(steps))) / 1e6
    denominator = float(np.dot(times, times))
    if denominator == 0:
        return 0.0
    centered = coordinates.astype(np.float64) - coordinates.mean(
        axis=0, dtype=np.float64
    )
    slopes = np.tensordot(times, centered, axes=(0, 0)) / denominator
    return float(np.sqrt(np.mean(np.sum(slopes**2, axis=1))))


def compute_window_metrics(
    aligned: np.ndarray,
    steps: np.ndarray,
    initial: np.ndarray,
    phase1: np.ndarray,
    mask: np.ndarray,
    *,
    temporal_replicates: int,
    temporal_block_frames: int,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    if aligned.shape[0] != FRAME_COUNT or aligned.ndim != 3:
        raise ValueError(f"expected [{FRAME_COUNT}, N, 3] aligned coordinates")
    if len(steps) != FRAME_COUNT:
        raise ValueError(f"expected {FRAME_COUNT} phase-2 steps")

    thirds = [
        aligned[start:stop].mean(axis=0, dtype=np.float64)
        for start, stop in THIRD_WINDOWS
    ]
    sixths = [
        aligned[start:stop].mean(axis=0, dtype=np.float64)
        for start, stop in zip(SIXTH_BOUNDARIES[:-1], SIXTH_BOUNDARIES[1:])
    ]
    candidate = {
        name: aligned[start:stop].mean(axis=0, dtype=np.float64)
        for name, (start, stop) in CANDIDATE_WINDOWS.items()
    }
    target = candidate["final_third"]
    final_sixth = candidate["final_sixth"]
    delta12 = thirds[1] - thirds[0]
    delta23 = thirds[2] - thirds[1]
    late_delta1 = sixths[4] - sixths[3]
    late_delta2 = sixths[5] - sixths[4]

    t12 = rmsd(thirds[0], thirds[1])
    t23 = rmsd(thirds[1], thirds[2])
    t13 = rmsd(thirds[0], thirds[2])
    bt12 = rmsd(thirds[0], thirds[1], mask)
    bt23 = rmsd(thirds[1], thirds[2], mask)
    bt13 = rmsd(thirds[0], thirds[2], mask)
    shift = rmsd(target, final_sixth)
    base_shift = rmsd(target, final_sixth, mask)

    uncertainty = temporal_uncertainty(
        aligned[CANDIDATE_WINDOWS["final_third"][0] :],
        mask,
        replicates=temporal_replicates,
        block_frames=temporal_block_frames,
        rng=rng,
    )
    tail_ratio = shift / max(uncertainty["tail_shift_null_p95_nm"], 1e-12)
    base_tail_ratio = base_shift / max(
        uncertainty["base_tail_shift_null_p95_nm"], 1e-12
    )

    third_additivity = t13 / max(t12 + t23, 1e-12)
    late_cosine = displacement_cosine(late_delta1, late_delta2)
    verdict = classify_drift(third_additivity, tail_ratio)

    deviations = aligned[134:].astype(np.float64) - target
    per_particle_rmsf = np.sqrt(np.mean(np.sum(deviations**2, axis=2), axis=0))
    init_rmsd = rmsd(initial, target)
    min_rmsd = rmsd(phase1, target)
    base_init_rmsd = rmsd(initial, target, mask)
    base_min_rmsd = rmsd(phase1, target, mask)

    metrics: dict[str, Any] = {
        "t1_t2_rmsd_nm": t12,
        "t2_t3_rmsd_nm": t23,
        "t1_t3_rmsd_nm": t13,
        "base_t1_t2_rmsd_nm": bt12,
        "base_t2_t3_rmsd_nm": bt23,
        "base_t1_t3_rmsd_nm": bt13,
        "third_direction_cosine": displacement_cosine(delta12, delta23),
        "third_additivity": third_additivity,
        "late_direction_cosine": late_cosine,
        "final_third_final_sixth_rmsd_nm": shift,
        "base_final_third_final_sixth_rmsd_nm": base_shift,
        **uncertainty,
        "tail_shift_to_null_p95": tail_ratio,
        "base_tail_shift_to_null_p95": base_tail_ratio,
        "linear_drift_nm_per_million_steps": linear_drift(aligned, steps),
        "base_linear_drift_nm_per_million_steps": linear_drift(aligned, steps, mask),
        "final_third_rmsf_rms_nm": float(np.sqrt(np.mean(per_particle_rmsf**2))),
        "final_third_rmsf_mean_nm": float(np.mean(per_particle_rmsf)),
        "final_third_rmsf_median_nm": float(np.median(per_particle_rmsf)),
        "final_third_rmsf_p95_nm": float(np.quantile(per_particle_rmsf, 0.95)),
        "init_to_target_rmsd_nm": init_rmsd,
        "phase1_to_target_rmsd_nm": min_rmsd,
        "base_init_to_target_rmsd_nm": base_init_rmsd,
        "base_phase1_to_target_rmsd_nm": base_min_rmsd,
        "phase1_waypoint_improvement_nm": init_rmsd - min_rmsd,
        "base_phase1_waypoint_improvement_nm": base_init_rmsd - base_min_rmsd,
        "phase1_waypoint_ratio": min_rmsd / max(init_rmsd, 1e-12),
        "base_phase1_waypoint_ratio": base_min_rmsd / max(base_init_rmsd, 1e-12),
        "final_frame_to_target_rmsd_nm": rmsd(aligned[-1], target),
        "base_final_frame_to_target_rmsd_nm": rmsd(aligned[-1], target, mask),
        "final_half_to_final_third_rmsd_nm": rmsd(candidate["final_half"], target),
        "final_quarter_to_final_third_rmsd_nm": rmsd(
            candidate["final_quarter"], target
        ),
        "final_sixth_to_final_third_rmsd_nm": shift,
        "drift_verdict": verdict,
    }
    return metrics, target.astype(np.float32), per_particle_rmsf.astype(np.float32)


def load_aligned_case(
    init_path: Path,
    phase1_path: Path,
    phase2_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    with gsd.hoomd.open(str(init_path), mode="r") as trajectory:
        if len(trajectory) != 1:
            raise ValueError(f"{init_path} must contain exactly one frame")
        init_frame = trajectory[0]
        if int(init_frame.configuration.step) != 0:
            raise ValueError(f"{init_path} is not at timestep zero")
        unwrapper = TopologyUnwrapper.from_frame(init_frame)
        initial = unwrapper.unwrap(init_frame)
        mask = base_mask(init_frame)

    with gsd.hoomd.open(str(phase1_path), mode="r") as trajectory:
        if len(trajectory) < 1:
            raise ValueError(f"{phase1_path} contains no frames")
        phase1_frame = trajectory[-1]
        phase1_step = int(phase1_frame.configuration.step)
        if not topology_equal(init_frame, phase1_frame):
            raise ValueError(f"{phase1_path} changes topology from the init frame")
        phase1 = align_to_reference(
            initial, unwrapper.unwrap(phase1_frame, reference=initial)
        )

    with gsd.hoomd.open(str(phase2_path), mode="r") as trajectory:
        if len(trajectory) != FRAME_COUNT:
            raise ValueError(
                f"{phase2_path} has {len(trajectory)} frames, expected {FRAME_COUNT}"
            )
        first = trajectory[0]
        last = trajectory[-1]
        if not topology_equal(init_frame, first) or not topology_equal(
            init_frame, last
        ):
            raise ValueError(f"{phase2_path} changes topology from the init frame")
        aligned = np.empty((FRAME_COUNT, len(initial), 3), dtype=np.float32)
        steps = np.empty(FRAME_COUNT, dtype=np.int64)
        expected_typeids = np.asarray(init_frame.particles.typeid)
        for index, frame in enumerate(trajectory):
            if int(frame.particles.N) != len(initial):
                raise ValueError(
                    f"{phase2_path} changes particle count at frame {index}"
                )
            if not np.array_equal(frame.particles.typeid, expected_typeids):
                raise ValueError(
                    f"{phase2_path} changes particle identity at frame {index}"
                )
            aligned[index] = align_to_reference(
                initial, unwrapper.unwrap(frame, reference=initial)
            ).astype(np.float32)
            steps[index] = int(frame.configuration.step)

    gaps = np.diff(steps)
    if np.any(gaps <= 0) or int(gaps.max()) > 10_000:
        raise ValueError(
            f"{phase2_path} does not have the recorded <=10,000-step cadence"
        )
    if int(steps[0]) - phase1_step not in range(1, 10_001):
        raise ValueError(f"{phase2_path} starts outside one dump interval")
    if int(steps[-1]) - phase1_step != 2_000_000:
        raise ValueError(f"{phase2_path} is not a 2,000,000-step phase-2 leg")
    return initial, phase1, aligned, steps, mask, phase1_step


def case_paths(campaign_root: Path, design: str, seed: int) -> dict[str, Path]:
    root = campaign_root / "runs" / f"{design}-seed{seed}" / "h710"
    return {
        "init": root / "3_snapshots" / f"{design}_CG3B_init.gsd",
        "phase1": root / "4_gsd" / f"{design}_phase_1.gsd",
        "phase2": root / "4_gsd" / f"{design}_phase_2.gsd",
    }


def discover_cases(
    campaign_root: Path,
    phase1_dataset: dict[str, Any],
    *,
    expected_summaries: int,
    expected_primary: int,
    expected_extension: int,
) -> list[dict[str, Any]]:
    primary_records = phase1_dataset.get("records", [])
    if len(primary_records) != expected_primary:
        raise ValueError(
            f"phase-1 dataset has {len(primary_records)} records, expected {expected_primary}"
        )
    split_counts = Counter(str(row["split"]) for row in primary_records)
    if expected_primary == 207 and dict(split_counts) != EXPECTED_SPLITS:
        raise ValueError(f"phase-1 split counts changed: {dict(split_counts)}")
    primary = {
        (str(row["design_id"]), int(row["seed"])): row for row in primary_records
    }
    if len(primary) != expected_primary:
        raise ValueError("phase-1 dataset contains duplicate design/seed keys")

    source_rows: dict[str, dict[str, str]] = {}
    manifest = campaign_root / "data" / "all_sources_manifest.tsv"
    with manifest.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            source_rows[str(row["design_id"])] = row

    summaries = sorted((campaign_root / "runs").glob("*-seed*/scientific_summary.json"))
    if len(summaries) != expected_summaries:
        raise ValueError(
            f"found {len(summaries)} summaries, expected {expected_summaries}"
        )
    cases: list[dict[str, Any]] = []
    for summary_path in summaries:
        summary = read_json(summary_path)
        phase2 = summary.get("phase2", {})
        if summary.get("outcome") != "pass" or phase2.get("valid") is not True:
            continue
        if int(phase2.get("frames", -1)) != FRAME_COUNT:
            raise ValueError(f"passing summary has wrong frame count: {summary_path}")
        design = str(summary["design"])
        seed = int(summary["seed"])
        key = (design, seed)
        primary_row = primary.get(key)
        source = source_rows.get(design, {})
        route = str(summary.get("protocol", {}).get("rb_executed_protocol", ""))
        paths = case_paths(campaign_root, design, seed)
        cases.append(
            {
                "design_id": design,
                "seed": seed,
                "cohort": "primary" if primary_row is not None else "route_extension",
                "split": "" if primary_row is None else str(primary_row["split"]),
                "group_id": (
                    str(source.get("primary_source_id", ""))
                    if primary_row is None
                    else str(primary_row["group_id"])
                ),
                "primary_source_id": str(source.get("primary_source_id", "")),
                "primary_repository": str(source.get("primary_repository", "")),
                "rb_executed_protocol": route,
                "expected_input_gsd_sha256": (
                    "" if primary_row is None else str(primary_row["input_gsd_sha256"])
                ),
                "expected_phase1_gsd_sha256": (
                    "" if primary_row is None else str(primary_row["phase1_gsd_sha256"])
                ),
                "summary": str(summary_path),
                "summary_sha256": sha256(summary_path),
                **{f"{name}_path": str(path) for name, path in paths.items()},
            }
        )

    counts = Counter(row["cohort"] for row in cases)
    if counts != Counter(primary=expected_primary, route_extension=expected_extension):
        raise ValueError(f"phase-2 cohort counts changed: {dict(counts)}")
    if any(
        row["rb_executed_protocol"] != "skip"
        for row in cases
        if row["cohort"] == "primary"
    ):
        raise ValueError("primary phase-2 cohort contains a non-skip route")
    return cases


def save_target(
    path: Path,
    *,
    target: np.ndarray,
    rmsf_nm: np.ndarray,
    base_particles: np.ndarray,
    phase2_steps: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            mean_nm=target,
            rmsf_nm=rmsf_nm,
            base_mask=base_particles,
            phase2_steps=phase2_steps,
            window_start=np.asarray(134, dtype=np.int64),
            window_stop=np.asarray(201, dtype=np.int64),
        )
    temporary.replace(path)


def analyze_case(
    case: dict[str, Any],
    target_root: Path,
    *,
    temporal_replicates: int,
    temporal_block_frames: int,
    bootstrap_seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    paths = {name: Path(case[f"{name}_path"]) for name in ("init", "phase1", "phase2")}
    for path in paths.values():
        if not path.is_file():
            raise ValueError(f"required trajectory is missing: {path}")
    input_sha = sha256(paths["init"])
    phase1_sha = sha256(paths["phase1"])
    phase2_sha = sha256(paths["phase2"])
    if (
        case["expected_input_gsd_sha256"]
        and input_sha != case["expected_input_gsd_sha256"]
    ):
        raise ValueError(
            f"{case['design_id']} init GSD hash differs from phase-1 dataset"
        )
    if (
        case["expected_phase1_gsd_sha256"]
        and phase1_sha != case["expected_phase1_gsd_sha256"]
    ):
        raise ValueError(
            f"{case['design_id']} phase-1 GSD hash differs from phase-1 dataset"
        )

    initial, phase1, aligned, steps, mask, phase1_step = load_aligned_case(
        paths["init"], paths["phase1"], paths["phase2"]
    )
    case_seed = bootstrap_seed ^ int(
        hashlib.sha256(
            f"{case['design_id']}:{case['seed']}".encode("utf-8")
        ).hexdigest()[:16],
        16,
    )
    metrics, target, rmsf_nm = compute_window_metrics(
        aligned,
        steps,
        initial,
        phase1,
        mask,
        temporal_replicates=temporal_replicates,
        temporal_block_frames=temporal_block_frames,
        rng=np.random.default_rng(case_seed),
    )
    target_relpath = Path("targets") / f"{case['design_id']}-seed{case['seed']}.npz"
    target_path = target_root / target_relpath
    save_target(
        target_path,
        target=target,
        rmsf_nm=rmsf_nm,
        base_particles=mask,
        phase2_steps=steps,
    )
    row = {
        "design_id": case["design_id"],
        "seed": case["seed"],
        "cohort": case["cohort"],
        "split": case["split"],
        "group_id": case["group_id"],
        "primary_source_id": case["primary_source_id"],
        "primary_repository": case["primary_repository"],
        "rb_executed_protocol": case["rb_executed_protocol"],
        "particles": len(initial),
        "base_particles": int(mask.sum()),
        "phase1_last_step": phase1_step,
        "phase2_first_step": int(steps[0]),
        "phase2_last_step": int(steps[-1]),
        "phase2_frames": len(steps),
        "input_gsd_sha256": input_sha,
        "phase1_gsd_sha256": phase1_sha,
        "phase2_gsd_sha256": phase2_sha,
        "summary_sha256": case["summary_sha256"],
        "target_cache": str(target_relpath),
        "target_cache_sha256": sha256(target_path),
        **metrics,
    }
    inventory = {
        "design_id": case["design_id"],
        "seed": case["seed"],
        "cohort": case["cohort"],
        "status": "pass",
        "error": "",
        "phase2_path": case["phase2_path"],
        "phase2_gsd_sha256": phase2_sha,
    }
    return row, inventory


def collapse_unique_inputs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["cohort"]), str(row["input_gsd_sha256"]))].append(row)
    units: list[dict[str, Any]] = []
    for (_, digest), values in sorted(grouped.items()):
        first = values[0]
        verdicts = [str(value["drift_verdict"]) for value in values]
        if "persistent_drift" in verdicts:
            verdict = "persistent_drift"
        elif all(value == "diffusion_compatible" for value in verdicts):
            verdict = "diffusion_compatible"
        else:
            verdict = "mixed_inconclusive"
        unit: dict[str, Any] = {
            "input_gsd_sha256": digest,
            "cohort": first["cohort"],
            "split": first["split"],
            "group_id": first["group_id"],
            "rb_executed_protocol": first["rb_executed_protocol"],
            "record_count": len(values),
            "design_ids": ",".join(sorted(str(value["design_id"]) for value in values)),
            "particles": float(
                np.mean([float(value["particles"]) for value in values])
            ),
            "base_particles": float(
                np.mean([float(value["base_particles"]) for value in values])
            ),
            "drift_verdict": verdict,
        }
        for metric in NUMERIC_METRICS:
            unit[metric] = float(np.mean([float(value[metric]) for value in values]))
        units.append(unit)
    return units


def bootstrap_metric(
    values: np.ndarray,
    *,
    replicates: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, float, float]:
    sampled = rng.choice(
        values,
        size=(replicates, len(values)),
        replace=True,
    )
    means = np.mean(sampled, axis=1, dtype=np.float64)
    return (
        float(np.mean(values)),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
        float(np.median(values)),
        float(np.min(values)),
        float(np.max(values)),
    )


def aggregate_units(
    units: list[dict[str, Any]],
    *,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> tuple[list[dict[str, Any]], tuple[float, float]]:
    primary = [row for row in units if row["cohort"] == "primary"]
    sizes = np.asarray([float(row["particles"]) for row in primary], dtype=np.float64)
    thresholds = tuple(float(value) for value in np.quantile(sizes, [1 / 3, 2 / 3]))
    for row in units:
        nodes = float(row["particles"])
        row["size_bin"] = (
            "small"
            if nodes <= thresholds[0]
            else "medium"
            if nodes <= thresholds[1]
            else "large"
        )

    strata: list[tuple[str, str, str, list[dict[str, Any]]]] = []
    for cohort in ("primary", "route_extension"):
        subset = [row for row in units if row["cohort"] == cohort]
        strata.append((cohort, "overall", "all", subset))
        for field in ("split", "group_id", "size_bin", "rb_executed_protocol"):
            for value in sorted({str(row[field]) for row in subset}):
                if value:
                    strata.append(
                        (
                            cohort,
                            field,
                            value,
                            [row for row in subset if str(row[field]) == value],
                        )
                    )

    output: list[dict[str, Any]] = []
    for cohort, stratum_type, stratum, values in strata:
        if not values:
            continue
        for metric_index, metric in enumerate(NUMERIC_METRICS):
            array = np.asarray([float(row[metric]) for row in values], dtype=np.float64)
            seed = bootstrap_seed ^ int(
                hashlib.sha256(
                    f"{cohort}:{stratum_type}:{stratum}:{metric_index}".encode()
                ).hexdigest()[:16],
                16,
            )
            mean, low, high, median, minimum, maximum = bootstrap_metric(
                array,
                replicates=bootstrap_replicates,
                rng=np.random.default_rng(seed),
            )
            output.append(
                {
                    "cohort": cohort,
                    "stratum_type": stratum_type,
                    "stratum": stratum,
                    "unique_inputs": len(values),
                    "metric": metric,
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "median": median,
                    "minimum": minimum,
                    "maximum": maximum,
                }
            )
    return output, thresholds


def overall_metrics(aggregate: list[dict[str, Any]], cohort: str) -> dict[str, Any]:
    return {
        str(row["metric"]): {
            "mean": row["mean"],
            "ci95": [row["ci95_low"], row["ci95_high"]],
            "median": row["median"],
            "range": [row["minimum"], row["maximum"]],
        }
        for row in aggregate
        if row["cohort"] == cohort
        and row["stratum_type"] == "overall"
        and row["stratum"] == "all"
    }


def make_summary(
    rows: list[dict[str, Any]],
    units: list[dict[str, Any]],
    aggregate: list[dict[str, Any]],
    *,
    size_thresholds: tuple[float, float],
    bootstrap_seed: int,
    bootstrap_replicates: int,
    temporal_replicates: int,
    temporal_block_frames: int,
) -> dict[str, Any]:
    cohort_summary: dict[str, Any] = {}
    for cohort in ("primary", "route_extension"):
        cohort_rows = [row for row in rows if row["cohort"] == cohort]
        cohort_units = [row for row in units if row["cohort"] == cohort]
        verdicts = Counter(str(row["drift_verdict"]) for row in cohort_units)
        cohort_summary[cohort] = {
            "records": len(cohort_rows),
            "unique_native_inputs": len(cohort_units),
            "drift_verdict_counts": dict(sorted(verdicts.items())),
            "metrics": overall_metrics(aggregate, cohort),
        }

    verdicts = cohort_summary["primary"]["drift_verdict_counts"]
    persistent = verdicts.get("persistent_drift", 0)
    mixed = verdicts.get("mixed_inconclusive", 0)
    equilibrium_supported = persistent == 0 and mixed == 0
    target_kind = (
        "aligned_post_equilibration_final_third_mean"
        if equilibrium_supported
        else "aligned_finite_horizon_terminal_final_third_mean"
    )
    return {
        "schema": "origamisim.cg3b_phase2_m2_audit/v3",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "windows": {
            "thirds": [list(value) for value in THIRD_WINDOWS],
            "sixth_boundaries": list(SIXTH_BOUNDARIES),
            "candidates": {
                key: list(value) for key, value in CANDIDATE_WINDOWS.items()
            },
        },
        "target_definition": {
            "kind": target_kind,
            "frames": [134, 201],
            "phase2_budget_steps": 2_000_000,
            "equilibrium_claim_supported": equilibrium_supported,
            "alignment_reference": "native_CG3B_init_frame_0",
            "periodic_canonicalization": (
                "topology_connected_minimum_image_with_component_branch_to_init"
            ),
            "fluctuation_auxiliary": "per_particle_rmsf_over_same_window",
        },
        "classification": {
            "temporal_null": "circular moving-block bootstrap of linear-detrended final-third residuals",
            "persistent_drift": "third additivity > 0.75 and tail shift > detrended stationary moving-block p95",
            "diffusion_compatible": "third additivity <= 0.75 and tail shift <= detrended stationary moving-block p95",
            "mixed_inconclusive": "the two diagnostics disagree",
        },
        "size_bin_particle_thresholds": list(size_thresholds),
        "bootstrap": {
            "design_seed": bootstrap_seed,
            "design_replicates": bootstrap_replicates,
            "temporal_replicates_per_record": temporal_replicates,
            "temporal_block_frames": temporal_block_frames,
        },
        "cohorts": cohort_summary,
    }


def write_markdown(
    path: Path, summary: dict[str, Any], units: list[dict[str, Any]]
) -> None:
    primary = summary["cohorts"]["primary"]
    metrics = primary["metrics"]
    persistent = sorted(
        (row for row in units if row["cohort"] == "primary"),
        key=lambda row: float(row["tail_shift_to_null_p95"]),
        reverse=True,
    )
    lines = [
        "# M2 phase-2 window and waypoint audit",
        "",
        f"Target: `{summary['target_definition']['kind']}`.",
        "",
        f"Primary records: {primary['records']}; unique native inputs: {primary['unique_native_inputs']}.",
        f"Drift verdicts: `{json.dumps(primary['drift_verdict_counts'], sort_keys=True)}`.",
        "",
        "## Primary aggregate measurements",
        "",
        "| Metric | Mean (95% design bootstrap CI) | Median | Range |",
        "|---|---:|---:|---:|",
    ]
    for metric in (
        "final_third_final_sixth_rmsd_nm",
        "linear_drift_nm_per_million_steps",
        "final_third_rmsf_rms_nm",
        "init_to_target_rmsd_nm",
        "phase1_to_target_rmsd_nm",
        "phase1_waypoint_improvement_nm",
        "final_frame_to_target_rmsd_nm",
    ):
        value = metrics[metric]
        lines.append(
            f"| `{metric}` | {value['mean']:.6f} ({value['ci95'][0]:.6f}–{value['ci95'][1]:.6f}) | "
            f"{value['median']:.6f} | {value['range'][0]:.6f}–{value['range'][1]:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Largest primary tail shifts",
            "",
            "| Native-input designs | Verdict | F3→F6 RMSD (nm) | stationary p95 (nm) | ratio | late cosine |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in persistent[:20]:
        lines.append(
            f"| {row['design_ids']} | {row['drift_verdict']} | "
            f"{float(row['final_third_final_sixth_rmsd_nm']):.6f} | "
            f"{float(row['tail_shift_null_p95_nm']):.6f} | "
            f"{float(row['tail_shift_to_null_p95']):.3f} | "
            f"{float(row['late_direction_cosine']):.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--campaign-root", type=Path, required=True)
    value.add_argument("--phase1-dataset", type=Path, required=True)
    value.add_argument("--out", type=Path, required=True)
    value.add_argument("--expected-summaries", type=int, default=383)
    value.add_argument("--expected-primary", type=int, default=207)
    value.add_argument("--expected-extension", type=int, default=66)
    value.add_argument("--bootstrap-seed", type=int, default=20260731)
    value.add_argument("--bootstrap-replicates", type=int, default=10_000)
    value.add_argument("--temporal-replicates", type=int, default=200)
    value.add_argument("--temporal-block-frames", type=int, default=10)
    value.add_argument("--allow-local-test", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require_scheduler(allow_local_test=args.allow_local_test)
    campaign_root = args.campaign_root.resolve()
    phase1_dataset_path = args.phase1_dataset.resolve()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"refusing existing output root: {out}")
    if args.bootstrap_replicates < 100 or args.temporal_replicates < 20:
        raise SystemExit("bootstrap replicate counts are too small for the audit")
    if not campaign_root.is_dir() or not phase1_dataset_path.is_file():
        raise SystemExit("campaign root or phase-1 dataset is missing")

    job_id = os.environ.get("SLURM_JOB_ID", "local-test")
    staging = out.parent / f".{out.name}.tmp-{job_id}"
    if staging.exists():
        raise SystemExit(f"refusing existing staging root: {staging}")
    staging.mkdir(parents=True)
    phase1_dataset = read_json(phase1_dataset_path)
    cases = discover_cases(
        campaign_root,
        phase1_dataset,
        expected_summaries=args.expected_summaries,
        expected_primary=args.expected_primary,
        expected_extension=args.expected_extension,
    )

    rows: list[dict[str, Any]] = []
    inventory: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        try:
            row, item = analyze_case(
                case,
                staging,
                temporal_replicates=args.temporal_replicates,
                temporal_block_frames=args.temporal_block_frames,
                bootstrap_seed=args.bootstrap_seed,
            )
            rows.append(row)
            inventory.append(item)
            print(
                f"M2_CASE {index}/{len(cases)} {case['cohort']} "
                f"{case['design_id']} {row['drift_verdict']} "
                f"shift_nm={row['final_third_final_sixth_rmsd_nm']:.6f}",
                flush=True,
            )
        except Exception as error:  # keep a complete exclusion ledger
            inventory.append(
                {
                    "design_id": case["design_id"],
                    "seed": case["seed"],
                    "cohort": case["cohort"],
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                    "phase2_path": case["phase2_path"],
                    "phase2_gsd_sha256": "",
                }
            )
    write_tsv(staging / "inventory.tsv", inventory)
    errors = [row for row in inventory if row["status"] != "pass"]
    if errors:
        write_json(staging / "failure.json", {"errors": errors})
        raise SystemExit(f"M2 audit failed closed on {len(errors)} trajectories")

    write_tsv(staging / "per_record.tsv", rows)
    units = collapse_unique_inputs(rows)
    aggregate, size_thresholds = aggregate_units(
        units,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
    )
    write_tsv(staging / "per_unique_input.tsv", units)
    write_tsv(staging / "aggregate_summary.tsv", aggregate)
    target_manifest = [
        {
            key: row[key]
            for key in (
                "design_id",
                "seed",
                "cohort",
                "split",
                "input_gsd_sha256",
                "phase1_gsd_sha256",
                "phase2_gsd_sha256",
                "target_cache",
                "target_cache_sha256",
                "drift_verdict",
            )
        }
        for row in rows
    ]
    write_tsv(staging / "target_manifest.tsv", target_manifest)
    summary = make_summary(
        rows,
        units,
        aggregate,
        size_thresholds=size_thresholds,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_replicates=args.bootstrap_replicates,
        temporal_replicates=args.temporal_replicates,
        temporal_block_frames=args.temporal_block_frames,
    )
    write_json(staging / "summary.json", summary)
    write_markdown(staging / "summary.md", summary, units)
    provenance = {
        "schema": "origamisim.cg3b_phase2_m2_provenance/v3",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "hostname": platform.node(),
        "python": sys.version,
        "numpy": np.__version__,
        "gsd": importlib.metadata.version("gsd"),
        "campaign_manifest": str(campaign_root / "data" / "all_sources_manifest.tsv"),
        "campaign_manifest_sha256": sha256(
            campaign_root / "data" / "all_sources_manifest.tsv"
        ),
        "phase1_dataset": str(phase1_dataset_path),
        "phase1_dataset_sha256": sha256(phase1_dataset_path),
        "audit_script_sha256": sha256(Path(__file__)),
        "arguments": vars(args)
        | {
            "campaign_root": str(args.campaign_root),
            "phase1_dataset": str(args.phase1_dataset),
            "out": str(args.out),
        },
    }
    write_json(staging / "provenance.json", provenance)
    (staging / "finished_at.txt").write_text(
        datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8"
    )
    staging.replace(out)
    print(f"M2_AUDIT_DONE {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
