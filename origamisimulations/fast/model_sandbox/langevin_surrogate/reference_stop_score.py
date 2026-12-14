#!/usr/bin/env python3
"""Score live terminal-Langevin response from seven calibrated C starts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import gsd.hoomd
import numpy as np

from .coordinates import TopologyUnwrapper, align_to_reference, rmsd
from .m2_audit import topology_equal
from .prediction_io import write_prediction_gsd
from .w8_score import (
    coordinate_metrics,
    geometry_metrics,
    load_trajectory,
    sha256,
    stability_metrics,
    trace_value,
)


SCHEMA = "origamisim.cg3b_reference_calibrated_stop_response/v1"
RUN_SCHEMA = "origamisim.cg3b_reference_calibrated_stop_screen/v1"
DATASET_SCHEMA = "origamisim.cg3b_reference_terminal_targets/v1"
MAX_STEPS = 2_000_000
EXPECTED_DESIGNS = (
    "pointer_v1_bai",
    "pointer_v2_kube",
    "kube_s43_48hb_brick_0T",
    "kube_s45_twisttower",
    "kube_s46_twisttower_tc",
    "kube_s9_16hb",
    "kube_s5_126hb",
)


def require_scheduler(*, allow_local_test: bool) -> None:
    if os.environ.get("SLURM_JOB_ID") or allow_local_test:
        return
    raise SystemExit(
        "refusing scientific analysis outside a scheduler allocation; "
        "--allow-local-test is only for synthetic tests"
    )


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return value


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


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


def one_frame(path: Path):
    with gsd.hoomd.open(str(path), mode="r") as trajectory:
        if len(trajectory) != 1:
            raise ValueError(f"{path} is not a one-frame structure")
        return trajectory[0]


def first_frame(path: Path):
    with gsd.hoomd.open(str(path), mode="r") as trajectory:
        if len(trajectory) == 0:
            raise ValueError(f"{path} is an empty trajectory")
        return trajectory[0]


def trajectory_topology_audit(reference: Any, candidate: Any) -> dict[str, int | None]:
    """Allow only a static dihedral-type relabeling irrelevant to the scorer.

    Coordinate unwrapping depends on connectivity, while the reported local
    geometry uses bond and angle groups/types.  The live simulator rebuilds
    one dihedral type ID in each of two designs from the canonical cadnano
    input.  Preserve that measured distinction, but reject every other
    topology change and require the trajectory itself to stay exact thereafter.
    """

    if int(reference.particles.N) != int(candidate.particles.N):
        raise ValueError("trajectory particle count differs from target topology")
    if list(reference.particles.types) != list(candidate.particles.types):
        raise ValueError("trajectory particle types differ from target topology")
    if not np.array_equal(reference.particles.typeid, candidate.particles.typeid):
        raise ValueError("trajectory particle type IDs differ from target topology")
    for name in ("bonds", "angles"):
        left = getattr(reference, name)
        right = getattr(candidate, name)
        if int(left.N) != int(right.N) or list(left.types) != list(right.types):
            raise ValueError(f"trajectory {name} table differs from target topology")
        if not np.array_equal(left.typeid, right.typeid) or not np.array_equal(
            left.group, right.group
        ):
            label = name.removesuffix("s")
            raise ValueError(f"trajectory {label} entries differ from target topology")

    left = reference.dihedrals
    right = candidate.dihedrals
    if int(left.N) != int(right.N) or list(left.types) != list(right.types):
        raise ValueError("trajectory dihedral table differs from target topology")
    if not np.array_equal(left.group, right.group):
        raise ValueError(
            "trajectory dihedral connectivity differs from target topology"
        )
    left_typeid = np.asarray(left.typeid, dtype=np.int64)
    right_typeid = np.asarray(right.typeid, dtype=np.int64)
    if left_typeid.shape != right_typeid.shape:
        raise ValueError("trajectory dihedral type-ID shape differs")
    mismatch = np.flatnonzero(left_typeid != right_typeid)
    if not len(mismatch):
        return {
            "dihedral_typeid_mismatch_count": 0,
            "dihedral_typeid_first_mismatch_index": None,
            "dihedral_typeid_first_reference_value": None,
            "dihedral_typeid_first_trajectory_value": None,
        }
    first = int(mismatch[0])
    return {
        "dihedral_typeid_mismatch_count": int(len(mismatch)),
        "dihedral_typeid_first_mismatch_index": first,
        "dihedral_typeid_first_reference_value": int(left_typeid[first]),
        "dihedral_typeid_first_trajectory_value": int(right_typeid[first]),
    }


def prefixed(prefix: str, values: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def bootstrap_interval(
    values: list[float], *, samples: int, seed: int
) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError("bootstrap values must be finite and nonempty")
    draws = np.random.default_rng(seed).choice(
        array, size=(samples, len(array)), replace=True
    )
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


def numeric_summary(
    rows: list[dict[str, object]], *, samples: int, seed: int
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get("status") != "completed":
            continue
        for field, value in row.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                grouped[field].append(float(value))
    return {
        field: bootstrap_interval(
            values,
            samples=samples,
            seed=seed
            ^ int.from_bytes(
                hashlib.sha256(field.encode("utf-8")).digest()[:8],
                byteorder="little",
                signed=False,
            ),
        )
        for field, values in grouped.items()
        if len(values) == len([row for row in rows if row.get("status") == "completed"])
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", required=True, type=Path)
    value.add_argument("--calibration-root", required=True, type=Path)
    value.add_argument("--run-root", required=True, type=Path)
    value.add_argument(
        "--topology-root",
        type=Path,
        help="optional staged directory containing DESIGN.gsd topology inputs",
    )
    value.add_argument("--out", required=True, type=Path)
    value.add_argument("--bootstrap-samples", type=int, default=10_000)
    value.add_argument("--bootstrap-seed", type=int, default=20260731)
    value.add_argument("--allow-local-test", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.bootstrap_samples < 100:
        raise SystemExit("bootstrap samples must be at least 100")
    dataset_path = args.dataset.resolve()
    calibration_root = args.calibration_root.resolve()
    run_root = args.run_root.resolve()
    topology_root = None if args.topology_root is None else args.topology_root.resolve()
    out = args.out.resolve()
    if topology_root is not None and not topology_root.is_dir():
        raise SystemExit(f"topology root is absent: {topology_root}")
    if out.exists():
        raise SystemExit(f"refusing existing output root: {out}")
    staging = out.parent / f".{out.name}.tmp-{os.environ.get('SLURM_JOB_ID', 'local')}"
    if staging.exists():
        raise SystemExit(f"refusing existing staging root: {staging}")
    predictions = staging / "predictions"
    predictions.mkdir(parents=True)

    dataset = read_json(dataset_path)
    if dataset.get("schema") != DATASET_SCHEMA:
        raise SystemExit("unsupported seven-design target dataset")
    records = {str(row["design"]): row for row in dataset.get("records", [])}
    if set(records) != set(EXPECTED_DESIGNS):
        raise SystemExit("reference dataset design membership differs")

    calibration_manifest_path = calibration_root / "manifest.json"
    calibration = read_json(calibration_manifest_path)
    if calibration.get("dataset_sha256") != sha256(dataset_path):
        raise SystemExit("calibration and target dataset differ")
    run_summary_path = run_root / "summary.json"
    run = read_json(run_summary_path)
    if run.get("schema") != RUN_SCHEMA:
        raise SystemExit("unsupported calibrated-stop run summary")
    if run.get("dataset_sha256") != sha256(dataset_path):
        raise SystemExit("calibrated-stop run and target dataset differ")
    if run.get("calibration_manifest_sha256") != sha256(calibration_manifest_path):
        raise SystemExit("calibrated-stop run and calibration artifact differ")
    measurements = {str(row["design"]): row for row in run.get("measurements", [])}
    if set(measurements) != set(EXPECTED_DESIGNS):
        raise SystemExit("calibrated-stop measurement membership differs")

    rows: list[dict[str, object]] = []
    for design in EXPECTED_DESIGNS:
        measurement = measurements[design]
        row: dict[str, object] = {
            "design": design,
            "seed": int(measurement["seed"]),
            "status": "completed" if measurement.get("completed") else "failed",
            "simulation_exit_code": int(measurement["simulation_exit_code"]),
            "wall_seconds": float(measurement["elapsed_seconds"]),
        }
        if not measurement.get("completed"):
            row["validation_error"] = str(measurement.get("validation_error", ""))
            rows.append(row)
            continue

        record = records[design]
        target_path = dataset_path.parent / str(record["target_cache"])
        if sha256(target_path) != record["target_cache_sha256"]:
            raise ValueError(f"{design}: target cache changed")
        with np.load(target_path, allow_pickle=False) as archive:
            target = np.asarray(archive["mean_all_nm"], dtype=np.float64)
            base_mask = np.asarray(archive["base_mask"], dtype=np.bool_)

        topology_path = (
            Path(record["input_gsd"])
            if topology_root is None
            else topology_root / f"{design}.gsd"
        )
        if sha256(topology_path) != record["input_gsd_sha256"]:
            raise ValueError(f"{design}: input GSD changed")
        topology = one_frame(topology_path)
        unwrapper = TopologyUnwrapper.from_frame(topology)

        start_path = Path(str(measurement["prediction_gsd"]))
        if sha256(start_path) != measurement["prediction_gsd_sha256"]:
            raise ValueError(f"{design}: calibrated start changed")
        start_frame = one_frame(start_path)
        if not topology_equal(topology, start_frame):
            raise ValueError(f"{design}: calibrated-start topology changed")
        start = align_to_reference(
            target, unwrapper.unwrap(start_frame, reference=target)
        )

        executed_steps = int(measurement["executed_steps"])
        trajectory_path = Path(str(measurement["phase2_gsd"]))
        if sha256(trajectory_path) != measurement["phase2_gsd_sha256"]:
            raise ValueError(f"{design}: terminal trajectory changed")
        trajectory_topology = first_frame(trajectory_path)
        topology_audit = trajectory_topology_audit(topology, trajectory_topology)
        positions_by_step, frames_by_step = load_trajectory(
            trajectory_path,
            target=target,
            topology_reference=trajectory_topology,
            unwrapper=unwrapper,
            expected_last_step=executed_steps,
        )
        endpoint = positions_by_step[executed_steps]
        endpoint_frame = frames_by_step[executed_steps]
        trace_path = Path(str(measurement["converge_trace"]))
        if sha256(trace_path) != measurement["converge_trace_sha256"]:
            raise ValueError(f"{design}: convergence trace changed")
        trace = read_json(trace_path)

        start_coordinates = coordinate_metrics(start, target, base_mask)
        endpoint_coordinates = coordinate_metrics(endpoint, target, base_mask)
        row.update(
            {
                "particles": len(target),
                "base_particles": int(base_mask.sum()),
                "executed_steps": executed_steps,
                "convergence_triggered": int(
                    measurement.get("converged_at") is not None
                ),
                "work_saved_fraction": 1.0 - executed_steps / MAX_STEPS,
                "langevin_seconds": float(measurement["langevin_seconds"]),
                "final_windowed_drift_nm": trace_value(trace, executed_steps),
                "start_to_stop_rmsd_nm": rmsd(start, endpoint),
                "start_to_stop_base_rmsd_nm": rmsd(start, endpoint, base_mask),
                "stop_minus_start_target_rmsd_nm": (
                    endpoint_coordinates["target_rmsd_nm"]
                    - start_coordinates["target_rmsd_nm"]
                ),
                "stop_minus_start_target_base_rmsd_nm": (
                    endpoint_coordinates["target_base_rmsd_nm"]
                    - start_coordinates["target_base_rmsd_nm"]
                ),
                **prefixed("start", start_coordinates),
                **prefixed("stop", endpoint_coordinates),
                **prefixed(
                    "start_geometry", geometry_metrics(start_frame, start, target)
                ),
                **prefixed(
                    "stop_geometry",
                    geometry_metrics(endpoint_frame, endpoint, target),
                ),
                **prefixed(
                    "stop_stability",
                    stability_metrics(executed_steps, positions_by_step, target),
                ),
                "terminal_gsd": str(trajectory_path),
                "terminal_gsd_sha256": measurement["phase2_gsd_sha256"],
                **prefixed("trajectory_topology", topology_audit),
            }
        )
        endpoint_path = predictions / f"{design}.gsd"
        write_prediction_gsd(
            endpoint_path,
            topology_frame=topology,
            positions=endpoint,
        )
        row["endpoint_prediction_gsd"] = str(endpoint_path)
        row["endpoint_prediction_gsd_sha256"] = sha256(endpoint_path)
        rows.append(row)
        print(
            f"REFERENCE_C_STOP {design} steps={executed_steps} "
            f"start_nm={start_coordinates['target_rmsd_nm']:.6g} "
            f"stop_nm={endpoint_coordinates['target_rmsd_nm']:.6g}",
            flush=True,
        )

    completed = [row for row in rows if row["status"] == "completed"]
    write_tsv(staging / "per_design.tsv", rows)
    summary = {
        "schema": SCHEMA,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "dataset": str(dataset_path),
        "dataset_sha256": sha256(dataset_path),
        "calibration_manifest": str(calibration_manifest_path),
        "calibration_manifest_sha256": sha256(calibration_manifest_path),
        "run_summary": str(run_summary_path),
        "run_summary_sha256": sha256(run_summary_path),
        "designs": len(EXPECTED_DESIGNS),
        "completed_designs": len(completed),
        "failed_designs": len(rows) - len(completed),
        "subnanometer_start_designs": sum(
            float(row["start_target_rmsd_nm"]) < 1.0 for row in completed
        ),
        "subnanometer_stop_designs": sum(
            float(row["stop_target_rmsd_nm"]) < 1.0 for row in completed
        ),
        "metrics": numeric_summary(
            rows, samples=args.bootstrap_samples, seed=args.bootstrap_seed
        ),
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "multi_seed_claim": False,
        "generalization_claim": False,
    }
    atomic_json(staging / "summary.json", summary)
    staging.replace(out)
    print(
        f"REFERENCE_C_STOP_DONE completed={len(completed)}/{len(rows)} "
        f"subnm={summary['subnanometer_stop_designs']}/{len(completed)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
