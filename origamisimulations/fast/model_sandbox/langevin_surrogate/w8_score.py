"""Score the one-seed W8 terminal-Langevin protocol response screen.

Production execution is fail-closed outside Slurm.  The scorer is read-only:
it validates the completed native-start arms, compares their checkpoints with
the M2 operational terminal mean, and writes a new analysis directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import gsd.hoomd
import numpy as np

from model_sandbox.langevin_surrogate.coordinates import (
    TopologyUnwrapper,
    align_to_reference,
    minimum_image,
    rmsd,
)
from model_sandbox.langevin_surrogate.m2_audit import topology_equal


FIXED_PREFIX_STEPS = (250_000, 500_000, 1_000_000, 2_000_000)
CHECK_PERIOD = 50_000
STABILITY_LAGS = (50_000, 200_000)
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_731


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


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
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
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def finite_distribution(values: np.ndarray, prefix: str) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError(f"{prefix} distribution must be finite and nonempty")
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_p95": float(np.quantile(values, 0.95)),
        f"{prefix}_p99": float(np.quantile(values, 0.99)),
        f"{prefix}_max": float(np.max(values)),
    }


def angle_degrees(
    positions: np.ndarray,
    groups: np.ndarray,
    box: np.ndarray,
) -> np.ndarray:
    positions = np.asarray(positions, dtype=np.float64)
    groups = np.asarray(groups, dtype=np.int64)
    if groups.ndim != 2 or groups.shape[1] != 3:
        raise ValueError("angle groups must have shape [M, 3]")
    first = minimum_image(
        positions[groups[:, 0]] - positions[groups[:, 1]], box
    )
    second = minimum_image(
        positions[groups[:, 2]] - positions[groups[:, 1]], box
    )
    denominator = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    if np.any(denominator <= 0):
        raise ValueError("cannot score an angle with a zero-length arm")
    cosine = np.sum(first * second, axis=1) / denominator
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def geometry_metrics(frame: Any, positions: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    """Return local geometry errors and physical tail diagnostics."""

    positions = np.asarray(positions, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if positions.shape != target.shape or positions.ndim != 2:
        raise ValueError("geometry coordinates must have identical [N, 3] shapes")

    bond_groups = np.asarray(frame.bonds.group, dtype=np.int64)
    if int(frame.bonds.N) != len(bond_groups) or len(bond_groups) == 0:
        raise ValueError("W8 geometry scoring requires at least one bond")
    box = np.asarray(frame.configuration.box, dtype=np.float64)
    observed_bonds = np.linalg.norm(
        minimum_image(
            positions[bond_groups[:, 0]] - positions[bond_groups[:, 1]], box
        ),
        axis=1,
    )
    target_bonds = np.linalg.norm(
        minimum_image(target[bond_groups[:, 0]] - target[bond_groups[:, 1]], box),
        axis=1,
    )
    bond_error = np.abs(observed_bonds - target_bonds)
    metrics: dict[str, Any] = {
        "bond_count": int(len(observed_bonds)),
        "bond_length_min_nm": float(np.min(observed_bonds)),
        "bonds_below_0p15_nm": int(np.sum(observed_bonds < 0.15)),
        "bonds_below_0p05_nm": int(np.sum(observed_bonds < 0.05)),
        **finite_distribution(bond_error, "bond_length_abs_error_nm"),
    }

    angle_groups = np.asarray(frame.angles.group, dtype=np.int64)
    if int(frame.angles.N) != len(angle_groups) or len(angle_groups) == 0:
        raise ValueError("W8 geometry scoring requires at least one angle")
    observed_angles = angle_degrees(positions, angle_groups, box)
    target_angles = angle_degrees(target, angle_groups, box)
    angle_error = np.abs(observed_angles - target_angles)
    metrics.update(
        {
            "angle_count": int(len(observed_angles)),
            **finite_distribution(angle_error, "angle_abs_error_deg"),
        }
    )

    angle_type_names = [str(value) for value in frame.angles.types]
    angle_type_ids = np.asarray(frame.angles.typeid, dtype=np.int64)
    if len(angle_type_ids) != len(observed_angles):
        raise ValueError("angle type IDs do not match the angle table")
    collinear = np.asarray(
        [angle_type_names[int(value)].startswith("axis-angle-near") for value in angle_type_ids],
        dtype=np.bool_,
    )
    if collinear.any():
        collinear_angles = observed_angles[collinear]
        target_collinear_angles = target_angles[collinear]
        broken = collinear_angles < 170.0
        metrics.update(
            {
                "collinear_angle_count": int(np.sum(collinear)),
                "collinear_below_170_count": int(np.sum(broken)),
                "collinear_below_170_fraction": float(np.mean(broken)),
                "collinear_min_deg": float(np.min(collinear_angles)),
                "target_collinear_below_170_count": int(
                    np.sum(target_collinear_angles < 170.0)
                ),
                "target_collinear_min_deg": float(np.min(target_collinear_angles)),
            }
        )
    else:
        metrics.update(
            {
                "collinear_angle_count": 0,
                "collinear_below_170_count": 0,
                "collinear_below_170_fraction": 0.0,
                "collinear_min_deg": None,
                "target_collinear_below_170_count": 0,
                "target_collinear_min_deg": None,
            }
        )
    return metrics


def coordinate_metrics(
    positions: np.ndarray,
    target: np.ndarray,
    base_mask: np.ndarray,
) -> dict[str, float]:
    return {
        "target_rmsd_nm": rmsd(positions, target),
        "target_base_rmsd_nm": rmsd(positions, target, base_mask),
    }


def stability_metrics(
    step: int,
    positions_by_step: dict[int, np.ndarray],
    target: np.ndarray,
) -> dict[str, float | None]:
    current = positions_by_step[step]
    output: dict[str, float | None] = {}
    for lag in STABILITY_LAGS:
        previous = positions_by_step.get(step - lag)
        label = f"lag_{lag // 1000}k"
        if previous is None:
            output[f"{label}_rmsd_nm"] = None
            output[f"target_rmsd_change_over_{lag // 1000}k_nm"] = None
        else:
            output[f"{label}_rmsd_nm"] = rmsd(current, previous)
            output[f"target_rmsd_change_over_{lag // 1000}k_nm"] = (
                rmsd(current, target) - rmsd(previous, target)
            )

    trailing_steps = [
        value
        for value in sorted(positions_by_step)
        if step - 200_000 <= value <= step
    ]
    if len(trailing_steps) == 5 and np.diff(trailing_steps).tolist() == [50_000] * 4:
        trailing = np.stack([positions_by_step[value] for value in trailing_steps])
        trailing_mean = trailing.mean(axis=0, dtype=np.float64)
        deviations = trailing.astype(np.float64) - trailing_mean
        output["endpoint_to_trailing_200k_mean_rmsd_nm"] = rmsd(
            current, trailing_mean
        )
        output["trailing_200k_rmsf_rms_nm"] = float(
            np.sqrt(np.mean(np.sum(deviations**2, axis=2)))
        )
    else:
        output["endpoint_to_trailing_200k_mean_rmsd_nm"] = None
        output["trailing_200k_rmsf_rms_nm"] = None
    return output


def load_trajectory(
    path: Path,
    *,
    target: np.ndarray,
    topology_reference: Any,
    unwrapper: TopologyUnwrapper,
    expected_last_step: int,
) -> tuple[dict[int, np.ndarray], dict[int, Any]]:
    positions: dict[int, np.ndarray] = {}
    frames: dict[int, Any] = {}
    with gsd.hoomd.open(str(path), mode="r") as trajectory:
        if len(trajectory) == 0:
            raise ValueError(f"trajectory is empty: {path}")
        for frame in trajectory:
            if not topology_equal(topology_reference, frame):
                raise ValueError(f"trajectory changes topology: {path}")
            step = int(frame.configuration.step)
            if step <= 0 or step % CHECK_PERIOD or step in positions:
                raise ValueError(f"trajectory has an invalid checkpoint step: {path}")
            unwrapped = unwrapper.unwrap(frame, reference=target)
            if unwrapped.shape != target.shape:
                raise ValueError(f"trajectory/target particle count differs: {path}")
            positions[step] = align_to_reference(target, unwrapped)
            frames[step] = frame
    ordered = sorted(positions)
    if ordered[-1] != expected_last_step or np.any(np.diff(ordered) != CHECK_PERIOD):
        raise ValueError(f"trajectory checkpoint grid is incomplete: {path}")
    return positions, frames


def size_bins(panel: list[dict[str, str]]) -> dict[str, str]:
    ordered = sorted(panel, key=lambda row: (int(row["nodes"]), row["design_id"]))
    if len(ordered) != 12:
        raise ValueError("W8 size stratification requires the frozen 12-design panel")
    labels = ("small",) * 4 + ("medium",) * 4 + ("large",) * 4
    return {row["design_id"]: label for row, label in zip(ordered, labels)}


def bootstrap_interval(
    values: np.ndarray,
    *,
    rng: np.random.Generator,
    samples: int,
) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("bootstrap input must be finite and nonempty")
    draws = rng.choice(values, size=(samples, len(values)), replace=True)
    estimates = np.mean(draws, axis=1, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "ci95_low": float(np.quantile(estimates, 0.025)),
        "ci95_high": float(np.quantile(estimates, 0.975)),
        "median": float(np.median(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def numeric_fields(rows: list[dict[str, Any]], excluded: set[str]) -> list[str]:
    fields: list[str] = []
    for field in rows[0]:
        if field in excluded:
            continue
        values = [row.get(field) for row in rows]
        present = [value for value in values if value is not None and value != ""]
        if present and all(
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            for value in present
        ):
            fields.append(field)
    return fields


def aggregate_rows(
    rows: list[dict[str, Any]],
    *,
    table_family: str,
    condition_field: str | None,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> list[dict[str, Any]]:
    excluded = {
        "seed",
        "nodes",
        "panel_index",
        "step",
        "design_id",
        "group_id",
        "size_bin",
        "condition",
        "arm",
        "timing_kind",
        "drift_verdict",
    }
    metrics = numeric_fields(rows, excluded)
    conditions = [""] if condition_field is None else sorted(
        {str(row[condition_field]) for row in rows}
    )
    output: list[dict[str, Any]] = []
    for condition in conditions:
        conditioned = (
            rows
            if condition_field is None
            else [row for row in rows if str(row[condition_field]) == condition]
        )
        strata: list[tuple[str, str, list[dict[str, Any]]]] = [
            ("overall", "all", conditioned)
        ]
        for field in ("size_bin", "group_id"):
            for value in sorted({str(row[field]) for row in conditioned}):
                strata.append(
                    (
                        field,
                        value,
                        [row for row in conditioned if str(row[field]) == value],
                    )
                )
        for stratum_type, stratum, members in strata:
            for metric in metrics:
                values = [row.get(metric) for row in members]
                finite = np.asarray(
                    [float(value) for value in values if value is not None and value != ""],
                    dtype=np.float64,
                )
                if len(finite) != len(members):
                    continue
                key = f"{table_family}:{condition}:{stratum_type}:{stratum}:{metric}"
                seed = bootstrap_seed ^ int(
                    hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16
                )
                interval = bootstrap_interval(
                    finite,
                    rng=np.random.default_rng(seed),
                    samples=bootstrap_samples,
                )
                output.append(
                    {
                        "table_family": table_family,
                        "condition": condition,
                        "stratum_type": stratum_type,
                        "stratum": stratum,
                        "designs": len(members),
                        "metric": metric,
                        **interval,
                    }
                )
    return output


def trace_value(trace: dict[str, Any], step: int) -> float | None:
    matches = [row for row in trace["trace"] if int(row["step"]) == step]
    if len(matches) != 1:
        raise ValueError(f"convergence trace has no unique row for step {step}")
    value = matches[0]["windowed_drift"]
    return None if value is None else float(value)


def endpoint_row(
    *,
    metadata: dict[str, Any],
    condition: str,
    arm: str,
    step: int,
    positions_by_step: dict[int, np.ndarray],
    frames_by_step: dict[int, Any],
    target: np.ndarray,
    base_mask: np.ndarray,
    exact_langevin_seconds: float | None,
    estimated_langevin_seconds: float | None,
) -> dict[str, Any]:
    positions = positions_by_step[step]
    return {
        **metadata,
        "condition": condition,
        "arm": arm,
        "step": step,
        "step_fraction_of_2m": step / 2_000_000,
        "exact_langevin_seconds": exact_langevin_seconds,
        "estimated_langevin_seconds": estimated_langevin_seconds,
        "timing_kind": "exact" if exact_langevin_seconds is not None else "estimated",
        **coordinate_metrics(positions, target, base_mask),
        **stability_metrics(step, positions_by_step, target),
        **geometry_metrics(frames_by_step[step], positions, target),
    }


def phase1_row(
    *,
    metadata: dict[str, Any],
    frame: Any,
    positions: np.ndarray,
    target: np.ndarray,
    base_mask: np.ndarray,
) -> dict[str, Any]:
    return {
        **metadata,
        "condition": "phase1",
        "arm": "native_input",
        "step": 0,
        "step_fraction_of_2m": 0.0,
        "exact_langevin_seconds": 0.0,
        "estimated_langevin_seconds": 0.0,
        "timing_kind": "exact",
        **coordinate_metrics(positions, target, base_mask),
        "lag_50k_rmsd_nm": None,
        "target_rmsd_change_over_50k_nm": None,
        "lag_200k_rmsd_nm": None,
        "target_rmsd_change_over_200k_nm": None,
        "endpoint_to_trailing_200k_mean_rmsd_nm": None,
        "trailing_200k_rmsf_rms_nm": None,
        **geometry_metrics(frame, positions, target),
    }


def paired_effects(
    *,
    metadata: dict[str, Any],
    fixed_measurement: dict[str, Any],
    stop_measurement: dict[str, Any],
    fixed_positions: dict[int, np.ndarray],
    fixed_frames: dict[int, Any],
    stop_positions: dict[int, np.ndarray],
    stop_frames: dict[int, Any],
    fixed_trace: dict[str, Any],
    stop_trace: dict[str, Any],
    target: np.ndarray,
    base_mask: np.ndarray,
) -> dict[str, Any]:
    stop_step = int(stop_measurement["executed_steps"])
    fixed_full = fixed_positions[2_000_000]
    fixed_same = fixed_positions[stop_step]
    stop_end = stop_positions[stop_step]
    stop_coordinate = coordinate_metrics(stop_end, target, base_mask)
    fixed_full_coordinate = coordinate_metrics(fixed_full, target, base_mask)
    fixed_same_coordinate = coordinate_metrics(fixed_same, target, base_mask)
    stop_geometry = geometry_metrics(stop_frames[stop_step], stop_end, target)
    fixed_full_geometry = geometry_metrics(
        fixed_frames[2_000_000], fixed_full, target
    )
    fixed_seconds = float(fixed_measurement["langevin_seconds"])
    stop_seconds = float(stop_measurement["langevin_seconds"])
    fixed_wall = float(fixed_measurement["elapsed_seconds"])
    stop_wall = float(stop_measurement["elapsed_seconds"])
    row: dict[str, Any] = {
        **metadata,
        "stop_executed_steps": stop_step,
        "stop_triggered": int(stop_measurement.get("converged_at") is not None),
        "steps_saved": 2_000_000 - stop_step,
        "work_saved_fraction": 1.0 - stop_step / 2_000_000,
        "fixed_langevin_seconds": fixed_seconds,
        "stop_langevin_seconds": stop_seconds,
        "langevin_seconds_saved": fixed_seconds - stop_seconds,
        "langevin_speedup": fixed_seconds / stop_seconds,
        "fixed_wall_seconds": fixed_wall,
        "stop_wall_seconds": stop_wall,
        "wall_seconds_saved": fixed_wall - stop_wall,
        "wall_speedup": fixed_wall / stop_wall,
        "stop_target_rmsd_nm": stop_coordinate["target_rmsd_nm"],
        "fixed_2m_target_rmsd_nm": fixed_full_coordinate["target_rmsd_nm"],
        "stop_minus_fixed_2m_target_rmsd_nm": (
            stop_coordinate["target_rmsd_nm"]
            - fixed_full_coordinate["target_rmsd_nm"]
        ),
        "fixed_same_step_target_rmsd_nm": fixed_same_coordinate["target_rmsd_nm"],
        "stop_minus_fixed_same_step_target_rmsd_nm": (
            stop_coordinate["target_rmsd_nm"]
            - fixed_same_coordinate["target_rmsd_nm"]
        ),
        "stop_target_base_rmsd_nm": stop_coordinate["target_base_rmsd_nm"],
        "fixed_2m_target_base_rmsd_nm": fixed_full_coordinate[
            "target_base_rmsd_nm"
        ],
        "stop_minus_fixed_2m_target_base_rmsd_nm": (
            stop_coordinate["target_base_rmsd_nm"]
            - fixed_full_coordinate["target_base_rmsd_nm"]
        ),
        "stop_vs_fixed_same_step_replay_rmsd_nm": rmsd(stop_end, fixed_same),
        "stop_vs_fixed_same_step_base_replay_rmsd_nm": rmsd(
            stop_end, fixed_same, base_mask
        ),
        "stop_lag_200k_rmsd_nm": stability_metrics(
            stop_step, stop_positions, target
        )["lag_200k_rmsd_nm"],
        "fixed_2m_lag_200k_rmsd_nm": stability_metrics(
            2_000_000, fixed_positions, target
        )["lag_200k_rmsd_nm"],
        "stop_trace_final_windowed_drift_nm": trace_value(stop_trace, stop_step),
        "fixed_trace_at_stop_windowed_drift_nm": trace_value(fixed_trace, stop_step),
    }
    for metric in (
        "bond_length_abs_error_nm_mean",
        "bond_length_abs_error_nm_p95",
        "bond_length_abs_error_nm_p99",
        "bond_length_abs_error_nm_max",
        "bonds_below_0p15_nm",
        "bonds_below_0p05_nm",
        "angle_abs_error_deg_mean",
        "angle_abs_error_deg_p95",
        "angle_abs_error_deg_p99",
        "angle_abs_error_deg_max",
        "collinear_below_170_fraction",
    ):
        row[f"stop_{metric}"] = stop_geometry[metric]
        row[f"fixed_2m_{metric}"] = fixed_full_geometry[metric]
        row[f"stop_minus_fixed_2m_{metric}"] = (
            float(stop_geometry[metric]) - float(fixed_full_geometry[metric])
        )
    return row


def overall_lookup(
    aggregate: list[dict[str, Any]], table_family: str, condition: str = ""
) -> dict[str, dict[str, Any]]:
    return {
        str(row["metric"]): row
        for row in aggregate
        if row["table_family"] == table_family
        and row["condition"] == condition
        and row["stratum_type"] == "overall"
        and row["stratum"] == "all"
    }


def format_effect(row: dict[str, Any], digits: int = 4) -> str:
    return (
        f"{row['mean']:.{digits}f} "
        f"[{row['ci95_low']:.{digits}f}, {row['ci95_high']:.{digits}f}]"
    )


def make_markdown(
    endpoint_aggregate: list[dict[str, Any]],
    pair_aggregate: list[dict[str, Any]],
) -> str:
    lines = [
        "# W8 native-start terminal-Langevin response",
        "",
        "Values are one seed on each of 12 held-out designs. Brackets are a 95% "
        "design-bootstrap interval for the mean; no multi-seed claim is made.",
        "",
        "| Condition | Target RMSD, nm | Base RMSD, nm | Bond MAE, nm | Angle MAE, deg |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in ("phase1", "fixed_250k", "fixed_500k", "fixed_1000k", "fixed_2000k", "stop"):
        metrics = overall_lookup(endpoint_aggregate, "endpoint", condition)
        lines.append(
            "| "
            + condition
            + " | "
            + format_effect(metrics["target_rmsd_nm"])
            + " | "
            + format_effect(metrics["target_base_rmsd_nm"])
            + " | "
            + format_effect(metrics["bond_length_abs_error_nm_mean"])
            + " | "
            + format_effect(metrics["angle_abs_error_deg_mean"])
            + " |"
        )
    pair = overall_lookup(pair_aggregate, "paired_stop")
    lines.extend(
        [
            "",
            "## Convergence-stop effects",
            "",
            f"- Executed steps: {format_effect(pair['stop_executed_steps'], 0)}.",
            f"- Work saved fraction: {format_effect(pair['work_saved_fraction'])}.",
            f"- Langevin speedup: {format_effect(pair['langevin_speedup'])}.",
            "- Stop minus fixed-2M target RMSD, nm: "
            f"{format_effect(pair['stop_minus_fixed_2m_target_rmsd_nm'])}.",
            "- Stop-versus-fixed replay RMSD at the same step, nm: "
            f"{format_effect(pair['stop_vs_fixed_same_step_replay_rmsd_nm'])}.",
            "",
            "Positive stop-minus-fixed values are adverse fidelity effects; negative "
            "values are improvements. All per-design, size-bin, source, geometry-tail, "
            "stability, timing, and work measurements are retained in the TSV files.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--target-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--allow-local-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.bootstrap_samples < 100:
        raise SystemExit("--bootstrap-samples must be at least 100")
    campaign_root = args.campaign_root.resolve()
    panel_path = args.panel.resolve()
    target_root = args.target_root.resolve()
    run_root = args.run_root.resolve()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    identity_path = campaign_root / "data" / "campaign_identity.json"
    identity = read_json(identity_path)
    panel = read_tsv(panel_path)
    if (
        len(panel) != int(identity["w8"]["panel_designs"])
        or sha256(panel_path) != identity["w8"]["panel_sha256"]
    ):
        raise SystemExit("W8 panel differs from the frozen campaign identity")
    bins = size_bins(panel)
    target_manifest_path = target_root / "target_manifest.tsv"
    target_manifest = {
        (row["design_id"], int(row["seed"])): row
        for row in read_tsv(target_manifest_path)
    }
    m2_summary_path = target_root / "summary.json"
    m2_summary = read_json(m2_summary_path)
    if not str(m2_summary["target_definition"]["kind"]).startswith(
        "aligned_finite_horizon_terminal"
    ):
        raise SystemExit("W8 scorer requires the M2 finite-horizon target label")

    endpoint_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    inventory: list[dict[str, Any]] = []
    for panel_index, panel_row in enumerate(panel):
        design = panel_row["design_id"]
        seed = int(panel_row["seed"])
        task_path = run_root / design / "task.json"
        task = read_json(task_path)
        if (
            task.get("completed") is not True
            or task.get("design_id") != design
            or int(task.get("seed", -1)) != seed
        ):
            raise ValueError(f"W8 task is incomplete or mismatched: {task_path}")
        measurements = {row["arm"]: row for row in task["measurements"]}
        if set(measurements) != {"fixed", "stop"}:
            raise ValueError(f"W8 task does not contain exactly two arms: {task_path}")
        fixed_measurement = measurements["fixed"]
        stop_measurement = measurements["stop"]
        if int(fixed_measurement["executed_steps"]) != 2_000_000:
            raise ValueError(f"fixed W8 arm did not reach 2M: {task_path}")
        stop_step = int(stop_measurement["executed_steps"])
        if stop_step % CHECK_PERIOD or not 0 < stop_step <= 2_000_000:
            raise ValueError(f"stop W8 arm ended off-grid: {task_path}")

        phase1_path = Path(task["phase1_gsd"])
        if sha256(phase1_path) != task["phase1_gsd_sha256"]:
            raise ValueError(f"phase-1 hash differs from W8 task: {phase1_path}")
        with gsd.hoomd.open(str(phase1_path), mode="r") as trajectory:
            if len(trajectory) == 0:
                raise ValueError(f"phase-1 trajectory is empty: {phase1_path}")
            phase1_frame = trajectory[-1]

        manifest = target_manifest.get((design, seed))
        if manifest is None or manifest["cohort"] != "primary" or manifest["split"] != "test":
            raise ValueError(f"W8 design has no primary test M2 target: {design}")
        target_path = target_root / manifest["target_cache"]
        if sha256(target_path) != manifest["target_cache_sha256"]:
            raise ValueError(f"M2 target hash changed: {target_path}")
        with np.load(target_path, allow_pickle=False) as target_cache:
            target = np.asarray(target_cache["mean_nm"], dtype=np.float64)
            base_mask = np.asarray(target_cache["base_mask"], dtype=np.bool_)
        unwrapper = TopologyUnwrapper.from_frame(phase1_frame)
        phase1_positions = align_to_reference(
            target, unwrapper.unwrap(phase1_frame, reference=target)
        )
        if phase1_positions.shape != target.shape or base_mask.shape != (len(target),):
            raise ValueError(f"phase-1 topology and M2 target differ: {design}")

        arm_data: dict[str, tuple[dict[int, np.ndarray], dict[int, Any], dict[str, Any]]] = {}
        for arm, expected_last in (("fixed", 2_000_000), ("stop", stop_step)):
            measurement = measurements[arm]
            phase2_path = Path(measurement["phase2_gsd"])
            trace_path = Path(measurement["converge_trace"])
            if (
                sha256(phase2_path) != measurement["phase2_gsd_sha256"]
                or sha256(trace_path) != measurement["converge_trace_sha256"]
            ):
                raise ValueError(f"W8 {arm} artifact hash changed: {design}")
            positions_by_step, frames_by_step = load_trajectory(
                phase2_path,
                target=target,
                topology_reference=phase1_frame,
                unwrapper=unwrapper,
                expected_last_step=expected_last,
            )
            trace = read_json(trace_path)
            if int(trace["executed_steps"]) != expected_last:
                raise ValueError(f"W8 {arm} trace disagrees with task: {design}")
            arm_data[arm] = (positions_by_step, frames_by_step, trace)

        metadata = {
            "design_id": design,
            "seed": seed,
            "panel_index": panel_index,
            "group_id": panel_row["group_id"],
            "nodes": int(panel_row["nodes"]),
            "size_bin": bins[design],
            "drift_verdict": manifest["drift_verdict"],
        }
        endpoint_rows.append(
            phase1_row(
                metadata=metadata,
                frame=phase1_frame,
                positions=phase1_positions,
                target=target,
                base_mask=base_mask,
            )
        )
        fixed_positions, fixed_frames, fixed_trace = arm_data["fixed"]
        fixed_seconds = float(fixed_measurement["langevin_seconds"])
        for step in FIXED_PREFIX_STEPS:
            endpoint_rows.append(
                endpoint_row(
                    metadata=metadata,
                    condition=f"fixed_{step // 1000}k",
                    arm="fixed",
                    step=step,
                    positions_by_step=fixed_positions,
                    frames_by_step=fixed_frames,
                    target=target,
                    base_mask=base_mask,
                    exact_langevin_seconds=(fixed_seconds if step == 2_000_000 else None),
                    estimated_langevin_seconds=(
                        None if step == 2_000_000 else fixed_seconds * step / 2_000_000
                    ),
                )
            )
        stop_positions, stop_frames, stop_trace = arm_data["stop"]
        endpoint_rows.append(
            endpoint_row(
                metadata=metadata,
                condition="stop",
                arm="stop",
                step=stop_step,
                positions_by_step=stop_positions,
                frames_by_step=stop_frames,
                target=target,
                base_mask=base_mask,
                exact_langevin_seconds=float(stop_measurement["langevin_seconds"]),
                estimated_langevin_seconds=None,
            )
        )
        pair_rows.append(
            paired_effects(
                metadata=metadata,
                fixed_measurement=fixed_measurement,
                stop_measurement=stop_measurement,
                fixed_positions=fixed_positions,
                fixed_frames=fixed_frames,
                stop_positions=stop_positions,
                stop_frames=stop_frames,
                fixed_trace=fixed_trace,
                stop_trace=stop_trace,
                target=target,
                base_mask=base_mask,
            )
        )
        inventory.append(
            {
                **metadata,
                "slurm_job_id": task["slurm_job_id"],
                "task_json": str(task_path),
                "task_json_sha256": sha256(task_path),
                "phase1_gsd_sha256": task["phase1_gsd_sha256"],
                "target_cache_sha256": manifest["target_cache_sha256"],
                "fixed_gsd_sha256": fixed_measurement["phase2_gsd_sha256"],
                "stop_gsd_sha256": stop_measurement["phase2_gsd_sha256"],
                "status": "pass",
            }
        )
        print(
            f"[{panel_index + 1}/12] {design}: stop={stop_step} "
            f"target_delta={pair_rows[-1]['stop_minus_fixed_2m_target_rmsd_nm']:.6g} nm",
            flush=True,
        )

    endpoint_aggregate = aggregate_rows(
        endpoint_rows,
        table_family="endpoint",
        condition_field="condition",
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    pair_aggregate = aggregate_rows(
        pair_rows,
        table_family="paired_stop",
        condition_field=None,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    aggregate = endpoint_aggregate + pair_aggregate
    write_tsv(out / "per_endpoint.tsv", endpoint_rows)
    write_tsv(out / "paired_stop_effects.tsv", pair_rows)
    write_tsv(out / "aggregate.tsv", aggregate)
    write_tsv(out / "inventory.tsv", inventory)
    markdown = make_markdown(endpoint_aggregate, pair_aggregate)
    (out / "summary.md").write_text(markdown, encoding="utf-8")
    summary = {
        "schema": "origamisim.cg3b_phase2_w8_response/v2",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "panel": str(panel_path),
        "panel_sha256": sha256(panel_path),
        "m2_summary": str(m2_summary_path),
        "m2_summary_sha256": sha256(m2_summary_path),
        "m2_target_kind": m2_summary["target_definition"]["kind"],
        "target_manifest": str(target_manifest_path),
        "target_manifest_sha256": sha256(target_manifest_path),
        "run_root": str(run_root),
        "designs": len(panel),
        "seeds_per_cell": 1,
        "endpoint_rows": len(endpoint_rows),
        "paired_rows": len(pair_rows),
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "endpoint_metrics_overall": {
            condition: overall_lookup(endpoint_aggregate, "endpoint", condition)
            for condition in (
                "phase1",
                "fixed_250k",
                "fixed_500k",
                "fixed_1000k",
                "fixed_2000k",
                "stop",
            )
        },
        "paired_stop_metrics_overall": overall_lookup(
            pair_aggregate, "paired_stop"
        ),
        "interpretation": {
            "target_is_equilibrium": False,
            "fixed_prefix_timing": "estimated_proportionally_from_exact_2m_stage_time",
            "stop_and_2m_timing": "exact_stage_telemetry",
            "convergence_observable": "shipped_raw_wrapped_significant-particle_mean_displacement",
            "endpoint_stability": (
                "Kabsch-aligned_topology-canonical_coordinate_RMSD"
            ),
            "cryo_em_length_response": "reuse_doc126_section_4p4_leg_length_ladder",
            "multi_seed_claim": False,
        },
    }
    write_json(out / "summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
