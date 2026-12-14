#!/usr/bin/env python3
"""Score one terminal-surrogate start against the frozen native W8 controls."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Any

import gsd.hoomd
import numpy as np

from model_sandbox.langevin_surrogate.coordinates import (
    TopologyUnwrapper,
    align_to_reference,
    rmsd,
)
from model_sandbox.langevin_surrogate.m2_audit import topology_equal
from model_sandbox.langevin_surrogate.w8_score import (
    aggregate_rows,
    coordinate_metrics,
    format_effect,
    geometry_metrics,
    load_trajectory,
    overall_lookup,
    read_json,
    read_tsv,
    require_scheduler,
    sha256,
    size_bins,
    stability_metrics,
    write_json,
    write_tsv,
)


MAX_STEPS = 2_000_000
CHECK_PERIOD = 50_000
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_731
TARGET_POLICIES = (
    "finite-horizon-all",
    "equilibrated-all",
    "diffusion-compatible-only",
)
GEOMETRY_EFFECT_FIELDS = (
    "bond_length_min_nm",
    "bonds_below_0p15_nm",
    "bonds_below_0p05_nm",
    "bond_length_abs_error_nm_mean",
    "bond_length_abs_error_nm_p95",
    "bond_length_abs_error_nm_p99",
    "bond_length_abs_error_nm_max",
    "angle_abs_error_deg_mean",
    "angle_abs_error_deg_p95",
    "angle_abs_error_deg_p99",
    "angle_abs_error_deg_max",
    "collinear_below_170_fraction",
    "collinear_min_deg",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def endpoint_row(
    *,
    metadata: dict[str, Any],
    condition: str,
    step: int,
    frame: Any,
    positions: np.ndarray,
    target: np.ndarray,
    base_mask: np.ndarray,
    inference_seconds: float,
    langevin_seconds: float,
    simulation_wall_seconds: float,
    work_saved_fraction: float | None,
    positions_by_step: dict[int, np.ndarray] | None = None,
) -> dict[str, Any]:
    stability: dict[str, float | None]
    if positions_by_step is None:
        stability = {
            "lag_50k_rmsd_nm": None,
            "target_rmsd_change_over_50k_nm": None,
            "lag_200k_rmsd_nm": None,
            "target_rmsd_change_over_200k_nm": None,
            "endpoint_to_trailing_200k_mean_rmsd_nm": None,
            "trailing_200k_rmsf_rms_nm": None,
        }
    else:
        stability = stability_metrics(step, positions_by_step, target)
    return {
        **metadata,
        "condition": condition,
        "step": step,
        "step_fraction_of_2m": step / MAX_STEPS,
        "work_saved_fraction": work_saved_fraction,
        "inference_seconds_median_preloaded_graph": inference_seconds,
        "langevin_seconds": langevin_seconds,
        "simulation_wall_seconds": simulation_wall_seconds,
        "total_phase2_wall_seconds": inference_seconds + simulation_wall_seconds,
        **coordinate_metrics(positions, target, base_mask),
        **stability,
        **geometry_metrics(frame, positions, target),
    }


def checked_artifact(path: Path, expected_sha256: str, label: str) -> Path:
    if not path.is_file() or sha256(path) != expected_sha256:
        raise ValueError(f"{label} is missing or changed: {path}")
    return path


def load_one_frame(path: Path, topology_reference: Any) -> Any:
    with gsd.hoomd.open(str(path), mode="r") as trajectory:
        if len(trajectory) != 1:
            raise ValueError(f"expected one prediction frame: {path}")
        frame = trajectory[0]
    if not topology_equal(topology_reference, frame):
        raise ValueError(f"prediction topology differs from native topology: {path}")
    return frame


def geometry_effects(
    row: dict[str, Any],
    *,
    surrogate: dict[str, Any],
    direct: dict[str, Any],
    native_stop: dict[str, Any],
    native_fixed: dict[str, Any],
) -> None:
    conditions = {
        "surrogate_stop": surrogate,
        "direct": direct,
        "native_stop": native_stop,
        "native_fixed_2m": native_fixed,
    }
    for field in GEOMETRY_EFFECT_FIELDS:
        values = {name: metrics.get(field) for name, metrics in conditions.items()}
        if any(value is None for value in values.values()):
            continue
        for name, value in values.items():
            row[f"{name}_{field}"] = value
        row[f"surrogate_stop_minus_direct_{field}"] = float(
            values["surrogate_stop"]
        ) - float(values["direct"])
        row[f"surrogate_stop_minus_native_stop_{field}"] = float(
            values["surrogate_stop"]
        ) - float(values["native_stop"])
        row[f"surrogate_stop_minus_native_fixed_2m_{field}"] = float(
            values["surrogate_stop"]
        ) - float(values["native_fixed_2m"])


def attempt_outcome(task: dict[str, Any], run_root: Path) -> dict[str, Any]:
    """Return explicit completion and fail-closed runtime diagnostics."""

    run_dir = run_root / "stop"
    run_status_path = run_dir / "2_logs" / "run_status.json"
    nlist_path = run_dir / "2_logs" / "nlist_provenance.json"
    stderr_path = run_root / "stop.stderr.log"
    run_status = read_json(run_status_path) if run_status_path.is_file() else {}
    nlist = read_json(nlist_path) if nlist_path.is_file() else {}
    stderr = (
        stderr_path.read_text(encoding="utf-8", errors="replace")
        if stderr_path.is_file()
        else ""
    )
    completed = task.get("completed") is True
    actual_timestep = max(
        int(run_status.get("actual_timestep", 0) or 0),
        int(nlist.get("final_timestep", 0) or 0),
        int(task.get("executed_steps", 0) or 0),
    )
    neighborlist_failure = int("Error updating neighborlist" in stderr)
    return {
        "completed_fraction": int(completed),
        "failure_fraction": int(not completed),
        "neighborlist_failure_fraction": neighborlist_failure,
        "pre_first_checkpoint_failure_fraction": int(
            not completed and actual_timestep < CHECK_PERIOD
        ),
        "actual_timestep": actual_timestep,
        "attempt_wall_seconds": float(task.get("elapsed_seconds", 0.0)),
        "simulation_exit_code": int(task.get("simulation_exit_code", -1)),
        "run_status": str(run_status.get("status", "missing")),
        "run_status_stage": str(run_status.get("stage", "")),
        "run_status_reason": str(run_status.get("reason", "")),
        "nlist_last_event": str(nlist.get("last_event", "")),
        "failure_kind": (
            ""
            if completed
            else (
                "neighborlist_update_error"
                if neighborlist_failure
                else "other_simulation_error"
            )
        ),
        "run_status_sha256": sha256(run_status_path)
        if run_status_path.is_file()
        else "",
        "nlist_provenance_sha256": sha256(nlist_path)
        if nlist_path.is_file()
        else "",
        "stderr_sha256": sha256(stderr_path) if stderr_path.is_file() else "",
    }


def make_markdown(
    architecture: str,
    endpoint_aggregate: list[dict[str, Any]],
    direct_aggregate: list[dict[str, Any]],
    paired_aggregate: list[dict[str, Any]],
    attempt_aggregate: list[dict[str, Any]],
) -> str:
    lines = [
        f"# W4 architecture {architecture} terminal-surrogate response",
        "",
        "The direct, phase-1, and native controls use one seed on each of 12 "
        "frozen held-out designs. Surrogate-stop endpoint and response rows use "
        "only simulations that completed; runtime completion retains all 12 "
        "attempts. Brackets are 95% design-bootstrap intervals for the mean; "
        "inference timing is the median forward pass with the graph and model "
        "already loaded.",
        "",
        "| Condition | N | Target RMSD, nm | Base RMSD, nm | Bond MAE, nm | Bond p99, nm | Angle MAE, deg | Angle p99, deg |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in (
        "phase1",
        "direct_prediction",
        "surrogate_stop",
        "native_stop",
        "native_fixed_2m",
    ):
        metrics = overall_lookup(endpoint_aggregate, "endpoint", condition)
        lines.append(
            "| "
            + condition
            + " | "
            + str(metrics["target_rmsd_nm"]["designs"])
            + " | "
            + format_effect(metrics["target_rmsd_nm"])
            + " | "
            + format_effect(metrics["target_base_rmsd_nm"])
            + " | "
            + format_effect(metrics["bond_length_abs_error_nm_mean"])
            + " | "
            + format_effect(metrics["bond_length_abs_error_nm_p99"])
            + " | "
            + format_effect(metrics["angle_abs_error_deg_mean"])
            + " | "
            + format_effect(metrics["angle_abs_error_deg_p99"])
            + " |"
        )
    direct = overall_lookup(direct_aggregate, "direct_comparison")
    pair = overall_lookup(paired_aggregate, "completed_response")
    attempt = overall_lookup(attempt_aggregate, "attempt")
    lines.extend(
        [
            "",
            "## Runtime completion",
            "",
            "- Completion fraction: "
            f"{format_effect(attempt['completed_fraction'])}.",
            "- Neighbor-list failure fraction: "
            f"{format_effect(attempt['neighborlist_failure_fraction'])}.",
            "- Failure before the first 50k checkpoint: "
            f"{format_effect(attempt['pre_first_checkpoint_failure_fraction'])}.",
            "",
            "## Direct-model effect across all 12 designs",
            "",
            "- Direct prediction minus true phase-1 target RMSD, nm: "
            f"{format_effect(direct['direct_minus_phase1_target_rmsd_nm'])}.",
            "",
            "## Completed-response effects",
            "",
            "These quantities condition on the surrogate-start simulations "
            f"that completed (N={pair['surrogate_stop_steps']['designs']}); "
            "they do not represent the full panel.",
            "",
            "- Surrogate-stop minus direct prediction target RMSD, nm: "
            f"{format_effect(pair['surrogate_stop_minus_direct_target_rmsd_nm'])}.",
            "- Surrogate-stop minus native fixed-2M target RMSD, nm: "
            f"{format_effect(pair['surrogate_stop_minus_native_fixed_2m_target_rmsd_nm'])}.",
            "- Surrogate-stop executed steps: "
            f"{format_effect(pair['surrogate_stop_steps'], 0)}.",
            "- Surrogate-stop work saved versus 2M: "
            f"{format_effect(pair['surrogate_work_saved_fraction'])}.",
            "- Total phase-2 wall speedup versus native fixed 2M: "
            f"{format_effect(pair['surrogate_total_wall_speedup_vs_native_fixed_2m'])}.",
            "",
            "Positive target-RMSD differences are adverse. Direct replacement "
            "and surrogate-start stopping remain separate product conditions; "
            "all per-design timing, stability, and geometry-tail measurements "
            "are retained in the TSV files.",
            "",
        ]
    )
    return "\n".join(lines)


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--campaign-root", required=True, type=Path)
    value.add_argument("--panel", required=True, type=Path)
    value.add_argument("--target-root", required=True, type=Path)
    value.add_argument("--native-run-root", required=True, type=Path)
    value.add_argument("--surrogate-run-root", required=True, type=Path)
    value.add_argument("--evaluation-root", required=True, type=Path)
    value.add_argument("--out", required=True, type=Path)
    value.add_argument("--architecture", required=True, choices=("B", "C"))
    value.add_argument("--target-policy", required=True, choices=TARGET_POLICIES)
    value.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    value.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    value.add_argument("--allow-local-test", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.bootstrap_samples < 100:
        raise SystemExit("--bootstrap-samples must be at least 100")

    campaign_root = args.campaign_root.resolve()
    panel_path = args.panel.resolve()
    target_root = args.target_root.resolve()
    native_run_root = args.native_run_root.resolve()
    surrogate_run_root = args.surrogate_run_root.resolve()
    evaluation_root = args.evaluation_root.resolve()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    identity_path = campaign_root / "data" / "campaign_identity.json"
    identity = read_json(identity_path)
    panel = read_tsv(panel_path)
    if (
        len(panel) != 12
        or len(panel) != int(identity["w8"]["panel_designs"])
        or sha256(panel_path) != identity["w8"]["panel_sha256"]
    ):
        raise SystemExit("W4 panel differs from the frozen W8 identity")
    bins = size_bins(panel)

    dataset_path = campaign_root / "results" / "w4-terminal-dataset-v1" / "dataset.json"
    dataset_sha256 = sha256(dataset_path)
    decision = identity["d2_target_decision"]
    if (
        decision["target_policy"] != args.target_policy
        or args.target_policy != "finite-horizon-all"
    ):
        raise SystemExit("W4 scorer target policy differs from D2")
    evaluation_path = evaluation_root / "summary.json"
    evaluation = read_json(evaluation_path)
    if (
        evaluation.get("schema")
        != "origamisim.cg3b_terminal_surrogate_evaluation/v1"
        or evaluation.get("architecture") != args.architecture
        or evaluation.get("target_policy") != args.target_policy
        or evaluation.get("split") != "test"
        or evaluation.get("dataset_sha256") != dataset_sha256
    ):
        raise SystemExit("terminal evaluation is incompatible with W4 scoring")
    checked_artifact(
        Path(str(evaluation["checkpoint"])),
        str(evaluation["checkpoint_sha256"]),
        "terminal checkpoint",
    )
    evaluation_rows = {
        (row["design_id"], int(row["seed"])): row
        for row in read_csv(evaluation_root / "per_record.csv")
    }

    target_manifest_path = target_root / "target_manifest.tsv"
    target_manifest = {
        (row["design_id"], int(row["seed"])): row
        for row in read_tsv(target_manifest_path)
    }
    m2_summary_path = target_root / "summary.json"
    m2_summary = read_json(m2_summary_path)
    if m2_summary["target_definition"]["kind"] != decision["target_kind"]:
        raise SystemExit("M2 target kind differs from D2")

    endpoint_rows: list[dict[str, Any]] = []
    direct_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    attempt_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    inventory: list[dict[str, Any]] = []
    for panel_index, panel_row in enumerate(panel):
        design = panel_row["design_id"]
        seed = int(panel_row["seed"])
        key = (design, seed)
        evaluation_row = evaluation_rows.get(key)
        manifest = target_manifest.get(key)
        if evaluation_row is None or manifest is None:
            raise ValueError(f"W4 panel record is absent from evaluation/M2: {key}")
        if manifest["cohort"] != "primary" or manifest["split"] != "test":
            raise ValueError(f"W4 design is not a primary held-out target: {key}")

        native_task_path = native_run_root / design / "task.json"
        native_task = read_json(native_task_path)
        if (
            native_task.get("completed") is not True
            or native_task.get("design_id") != design
            or int(native_task.get("seed", -1)) != seed
        ):
            raise ValueError(f"native W8 task is incomplete: {native_task_path}")
        native_measurements = {
            row["arm"]: row for row in native_task["measurements"]
        }
        if set(native_measurements) != {"fixed", "stop"}:
            raise ValueError(f"native task lacks fixed/stop arms: {native_task_path}")
        native_fixed_measurement = native_measurements["fixed"]
        native_stop_measurement = native_measurements["stop"]
        native_stop_step = int(native_stop_measurement["executed_steps"])
        if int(native_fixed_measurement["executed_steps"]) != MAX_STEPS:
            raise ValueError(f"native fixed arm did not reach 2M: {design}")

        surrogate_task_path = surrogate_run_root / design / "task.json"
        surrogate_task = read_json(surrogate_task_path)
        if (
            surrogate_task.get("architecture") != args.architecture
            or surrogate_task.get("target_policy") != args.target_policy
            or surrogate_task.get("design_id") != design
            or int(surrogate_task.get("seed", -1)) != seed
            or int(surrogate_task.get("panel_index", -1)) != panel_index
            or int(surrogate_task.get("nodes", -1)) != int(panel_row["nodes"])
        ):
            raise ValueError(f"surrogate stop task is mismatched: {surrogate_task_path}")
        if (
            surrogate_task["checkpoint_sha256"]
            != evaluation["checkpoint_sha256"]
            or surrogate_task["prediction_gsd_sha256"]
            != evaluation_row["prediction_gsd_sha256"]
        ):
            raise ValueError(
                f"surrogate task used another checkpoint or prediction: {design}"
            )
        surrogate_completed = surrogate_task.get("completed") is True
        surrogate_step = int(surrogate_task.get("executed_steps", -1))
        if surrogate_completed and (
            surrogate_task.get("simulation_exit_code") != 0
            or surrogate_step <= 0
            or surrogate_step > MAX_STEPS
            or surrogate_step % CHECK_PERIOD
        ):
            raise ValueError(f"completed surrogate task is invalid: {surrogate_task_path}")
        if not surrogate_completed and surrogate_task.get("simulation_exit_code") == 0:
            raise ValueError(f"failed surrogate task has exit code zero: {surrogate_task_path}")

        phase1_path = checked_artifact(
            Path(str(native_task["phase1_gsd"])),
            str(native_task["phase1_gsd_sha256"]),
            "phase-1 trajectory",
        )
        with gsd.hoomd.open(str(phase1_path), mode="r") as phase1_trajectory:
            if len(phase1_trajectory) == 0:
                raise ValueError(f"phase-1 trajectory is empty: {phase1_path}")
            phase1_frame = phase1_trajectory[-1]

        target_path = checked_artifact(
            target_root / manifest["target_cache"],
            manifest["target_cache_sha256"],
            "M2 target cache",
        )
        with np.load(target_path, allow_pickle=False) as target_cache:
            target = np.asarray(target_cache["mean_nm"], dtype=np.float64)
            base_mask = np.asarray(target_cache["base_mask"], dtype=np.bool_)
        unwrapper = TopologyUnwrapper.from_frame(phase1_frame)
        phase1_positions = align_to_reference(
            target, unwrapper.unwrap(phase1_frame, reference=target)
        )

        prediction_path = checked_artifact(
            evaluation_root / evaluation_row["prediction_gsd"],
            evaluation_row["prediction_gsd_sha256"],
            "serialized terminal prediction",
        )
        prediction_frame = load_one_frame(prediction_path, phase1_frame)
        prediction_positions = align_to_reference(
            target, unwrapper.unwrap(prediction_frame, reference=target)
        )
        computed_prediction_rmsd = rmsd(prediction_positions, target)
        if not np.isclose(
            computed_prediction_rmsd,
            float(evaluation_row["prediction_mean_rmsd_nm"]),
            atol=2e-5,
            rtol=2e-5,
        ):
            raise ValueError(f"serialized prediction score changed: {design}")
        if not np.isclose(
            float(surrogate_task["direct_prediction_mean_rmsd_nm"]),
            float(evaluation_row["prediction_mean_rmsd_nm"]),
            atol=1e-12,
            rtol=1e-12,
        ):
            raise ValueError(f"simulation task and direct evaluation differ: {design}")

        native_data: dict[
            str, tuple[dict[int, np.ndarray], dict[int, Any]]
        ] = {}
        for arm, measurement, expected_last in (
            ("fixed", native_fixed_measurement, MAX_STEPS),
            ("stop", native_stop_measurement, native_stop_step),
        ):
            phase2_path = checked_artifact(
                Path(str(measurement["phase2_gsd"])),
                str(measurement["phase2_gsd_sha256"]),
                f"native {arm} trajectory",
            )
            positions, frames = load_trajectory(
                phase2_path,
                target=target,
                topology_reference=phase1_frame,
                unwrapper=unwrapper,
                expected_last_step=expected_last,
            )
            native_data[arm] = (positions, frames)

        metadata = {
            "architecture": args.architecture,
            "target_policy": args.target_policy,
            "design_id": design,
            "seed": seed,
            "panel_index": panel_index,
            "group_id": panel_row["group_id"],
            "nodes": int(panel_row["nodes"]),
            "size_bin": bins[design],
            "drift_verdict": manifest["drift_verdict"],
        }
        inference_seconds = float(evaluation_row["inference_seconds_median"])
        phase1 = endpoint_row(
            metadata=metadata,
            condition="phase1",
            step=0,
            frame=phase1_frame,
            positions=phase1_positions,
            target=target,
            base_mask=base_mask,
            inference_seconds=0.0,
            langevin_seconds=0.0,
            simulation_wall_seconds=0.0,
            work_saved_fraction=None,
        )
        direct = endpoint_row(
            metadata=metadata,
            condition="direct_prediction",
            step=0,
            frame=prediction_frame,
            positions=prediction_positions,
            target=target,
            base_mask=base_mask,
            inference_seconds=inference_seconds,
            langevin_seconds=0.0,
            simulation_wall_seconds=0.0,
            work_saved_fraction=1.0,
        )
        native_stop_positions, native_stop_frames = native_data["stop"]
        native_stop = endpoint_row(
            metadata=metadata,
            condition="native_stop",
            step=native_stop_step,
            frame=native_stop_frames[native_stop_step],
            positions=native_stop_positions[native_stop_step],
            target=target,
            base_mask=base_mask,
            inference_seconds=0.0,
            langevin_seconds=float(native_stop_measurement["langevin_seconds"]),
            simulation_wall_seconds=float(native_stop_measurement["elapsed_seconds"]),
            work_saved_fraction=1.0 - native_stop_step / MAX_STEPS,
            positions_by_step=native_stop_positions,
        )
        native_fixed_positions, native_fixed_frames = native_data["fixed"]
        native_fixed = endpoint_row(
            metadata=metadata,
            condition="native_fixed_2m",
            step=MAX_STEPS,
            frame=native_fixed_frames[MAX_STEPS],
            positions=native_fixed_positions[MAX_STEPS],
            target=target,
            base_mask=base_mask,
            inference_seconds=0.0,
            langevin_seconds=float(native_fixed_measurement["langevin_seconds"]),
            simulation_wall_seconds=float(native_fixed_measurement["elapsed_seconds"]),
            work_saved_fraction=0.0,
            positions_by_step=native_fixed_positions,
        )
        endpoint_rows.extend((phase1, direct, native_stop, native_fixed))

        direct_pair: dict[str, Any] = {
            **metadata,
            "phase1_target_rmsd_nm": phase1["target_rmsd_nm"],
            "direct_target_rmsd_nm": direct["target_rmsd_nm"],
            "direct_minus_phase1_target_rmsd_nm": float(
                direct["target_rmsd_nm"]
            )
            - float(phase1["target_rmsd_nm"]),
            "phase1_target_base_rmsd_nm": phase1["target_base_rmsd_nm"],
            "direct_target_base_rmsd_nm": direct["target_base_rmsd_nm"],
            "direct_minus_phase1_target_base_rmsd_nm": float(
                direct["target_base_rmsd_nm"]
            )
            - float(phase1["target_base_rmsd_nm"]),
            "direct_inference_seconds_median_preloaded_graph": inference_seconds,
        }
        for field in GEOMETRY_EFFECT_FIELDS:
            direct_pair[f"phase1_{field}"] = phase1[field]
            direct_pair[f"direct_{field}"] = direct[field]
            direct_pair[f"direct_minus_phase1_{field}"] = float(direct[field]) - float(
                phase1[field]
            )
        direct_rows.append(direct_pair)

        outcome = attempt_outcome(
            surrogate_task,
            surrogate_run_root / design,
        )
        attempt = {
            **metadata,
            **outcome,
            "surrogate_simulation_job_id": str(surrogate_task["slurm_job_id"]),
            "direct_target_rmsd_nm": direct["target_rmsd_nm"],
            "direct_bonds_below_0p15_nm": direct["bonds_below_0p15_nm"],
            "direct_bonds_below_0p05_nm": direct["bonds_below_0p05_nm"],
            "direct_bond_length_min_nm": direct["bond_length_min_nm"],
            "direct_angle_abs_error_deg_p99": direct[
                "angle_abs_error_deg_p99"
            ],
            "direct_collinear_below_170_fraction": direct[
                "collinear_below_170_fraction"
            ],
        }
        attempt_rows.append(attempt)
        inventory_row = {
            **metadata,
            "training_job_id": str(evaluation["slurm_job_id"]),
            "surrogate_simulation_job_id": str(surrogate_task["slurm_job_id"]),
            "native_simulation_job_id": str(native_task["slurm_job_id"]),
            "task_json": str(surrogate_task_path),
            "task_json_sha256": sha256(surrogate_task_path),
            "checkpoint_sha256": evaluation["checkpoint_sha256"],
            "prediction_gsd_sha256": evaluation_row["prediction_gsd_sha256"],
            "surrogate_phase2_gsd_sha256": "",
            "native_fixed_gsd_sha256": native_fixed_measurement[
                "phase2_gsd_sha256"
            ],
            "native_stop_gsd_sha256": native_stop_measurement[
                "phase2_gsd_sha256"
            ],
            "target_cache_sha256": manifest["target_cache_sha256"],
            "status": "pass" if surrogate_completed else "simulation_failed",
            "failure_kind": outcome["failure_kind"],
        }
        if not surrogate_completed:
            failure_rows.append(
                {
                    **attempt,
                    "task_json": str(surrogate_task_path),
                    "task_json_sha256": sha256(surrogate_task_path),
                }
            )
            inventory.append(inventory_row)
            print(
                f"[{panel_index + 1}/12] {design}: direct="
                f"{direct['target_rmsd_nm']:.6g} surrogate_stop=FAILED "
                f"kind={outcome['failure_kind']} timestep="
                f"{outcome['actual_timestep']}",
                flush=True,
            )
            continue

        surrogate_path = checked_artifact(
            Path(str(surrogate_task["phase2_gsd"])),
            str(surrogate_task["phase2_gsd_sha256"]),
            "surrogate-start trajectory",
        )
        surrogate_positions, surrogate_frames = load_trajectory(
            surrogate_path,
            target=target,
            topology_reference=phase1_frame,
            unwrapper=unwrapper,
            expected_last_step=surrogate_step,
        )
        surrogate_stop = endpoint_row(
            metadata=metadata,
            condition="surrogate_stop",
            step=surrogate_step,
            frame=surrogate_frames[surrogate_step],
            positions=surrogate_positions[surrogate_step],
            target=target,
            base_mask=base_mask,
            inference_seconds=inference_seconds,
            langevin_seconds=float(surrogate_task["langevin_seconds"]),
            simulation_wall_seconds=float(surrogate_task["elapsed_seconds"]),
            work_saved_fraction=1.0 - surrogate_step / MAX_STEPS,
            positions_by_step=surrogate_positions,
        )
        endpoint_rows.append(surrogate_stop)

        surrogate_total = float(surrogate_stop["total_phase2_wall_seconds"])
        native_fixed_total = float(native_fixed["total_phase2_wall_seconds"])
        native_stop_total = float(native_stop["total_phase2_wall_seconds"])
        paired: dict[str, Any] = {
            **metadata,
            "phase1_target_rmsd_nm": phase1["target_rmsd_nm"],
            "direct_target_rmsd_nm": direct["target_rmsd_nm"],
            "surrogate_stop_target_rmsd_nm": surrogate_stop["target_rmsd_nm"],
            "native_stop_target_rmsd_nm": native_stop["target_rmsd_nm"],
            "native_fixed_2m_target_rmsd_nm": native_fixed["target_rmsd_nm"],
            "surrogate_stop_minus_direct_target_rmsd_nm": float(
                surrogate_stop["target_rmsd_nm"]
            )
            - float(direct["target_rmsd_nm"]),
            "surrogate_stop_minus_native_stop_target_rmsd_nm": float(
                surrogate_stop["target_rmsd_nm"]
            )
            - float(native_stop["target_rmsd_nm"]),
            "surrogate_stop_minus_native_fixed_2m_target_rmsd_nm": float(
                surrogate_stop["target_rmsd_nm"]
            )
            - float(native_fixed["target_rmsd_nm"]),
            "surrogate_stop_vs_direct_coordinate_rmsd_nm": rmsd(
                surrogate_positions[surrogate_step], prediction_positions
            ),
            "surrogate_stop_vs_native_stop_coordinate_rmsd_nm": rmsd(
                surrogate_positions[surrogate_step],
                native_stop_positions[native_stop_step],
            ),
            "surrogate_stop_steps": surrogate_step,
            "native_stop_steps": native_stop_step,
            "surrogate_minus_native_stop_steps": surrogate_step - native_stop_step,
            "surrogate_work_saved_fraction": 1.0 - surrogate_step / MAX_STEPS,
            "native_stop_work_saved_fraction": 1.0 - native_stop_step / MAX_STEPS,
            "surrogate_inference_seconds_median_preloaded_graph": inference_seconds,
            "surrogate_langevin_seconds": surrogate_task["langevin_seconds"],
            "native_fixed_2m_langevin_seconds": native_fixed_measurement[
                "langevin_seconds"
            ],
            "native_stop_langevin_seconds": native_stop_measurement[
                "langevin_seconds"
            ],
            "surrogate_total_phase2_wall_seconds": surrogate_total,
            "native_fixed_2m_total_phase2_wall_seconds": native_fixed_total,
            "native_stop_total_phase2_wall_seconds": native_stop_total,
            "surrogate_total_wall_speedup_vs_native_fixed_2m": (
                native_fixed_total / surrogate_total
            ),
            "surrogate_total_wall_speedup_vs_native_stop": (
                native_stop_total / surrogate_total
            ),
            "surrogate_total_wall_seconds_saved_vs_native_fixed_2m": (
                native_fixed_total - surrogate_total
            ),
            "surrogate_total_wall_seconds_saved_vs_native_stop": (
                native_stop_total - surrogate_total
            ),
            "surrogate_lag_200k_rmsd_nm": surrogate_stop["lag_200k_rmsd_nm"],
            "native_stop_lag_200k_rmsd_nm": native_stop["lag_200k_rmsd_nm"],
            "native_fixed_2m_lag_200k_rmsd_nm": native_fixed[
                "lag_200k_rmsd_nm"
            ],
        }
        geometry_effects(
            paired,
            surrogate=surrogate_stop,
            direct=direct,
            native_stop=native_stop,
            native_fixed=native_fixed,
        )
        paired_rows.append(paired)
        inventory_row["surrogate_phase2_gsd_sha256"] = surrogate_task[
            "phase2_gsd_sha256"
        ]
        inventory.append(inventory_row)
        print(
            f"[{panel_index + 1}/12] {design}: direct="
            f"{direct['target_rmsd_nm']:.6g} surrogate_stop="
            f"{surrogate_stop['target_rmsd_nm']:.6g} steps={surrogate_step}",
            flush=True,
        )

    endpoint_aggregate = aggregate_rows(
        endpoint_rows,
        table_family="endpoint",
        condition_field="condition",
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    direct_aggregate = aggregate_rows(
        direct_rows,
        table_family="direct_comparison",
        condition_field=None,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    paired_aggregate = aggregate_rows(
        paired_rows,
        table_family="completed_response",
        condition_field=None,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    attempt_aggregate = aggregate_rows(
        attempt_rows,
        table_family="attempt",
        condition_field=None,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    write_tsv(out / "per_endpoint.tsv", endpoint_rows)
    write_tsv(out / "direct_comparison.tsv", direct_rows)
    write_tsv(out / "completed_response.tsv", paired_rows)
    write_tsv(out / "attempts.tsv", attempt_rows)
    if failure_rows:
        write_tsv(out / "failures.tsv", failure_rows)
    write_tsv(
        out / "aggregate.tsv",
        endpoint_aggregate
        + direct_aggregate
        + paired_aggregate
        + attempt_aggregate,
    )
    write_tsv(out / "inventory.tsv", inventory)
    (out / "summary.md").write_text(
        make_markdown(
            args.architecture,
            endpoint_aggregate,
            direct_aggregate,
            paired_aggregate,
            attempt_aggregate,
        ),
        encoding="utf-8",
    )
    write_json(
        out / "summary.json",
        {
            "schema": "origamisim.cg3b_phase2_w4_response/v2",
            "architecture": args.architecture,
            "target_policy": args.target_policy,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "panel": str(panel_path),
            "panel_sha256": sha256(panel_path),
            "dataset": str(dataset_path),
            "dataset_sha256": dataset_sha256,
            "evaluation": str(evaluation_path),
            "evaluation_sha256": sha256(evaluation_path),
            "checkpoint_sha256": evaluation["checkpoint_sha256"],
            "m2_summary": str(m2_summary_path),
            "m2_summary_sha256": sha256(m2_summary_path),
            "target_manifest": str(target_manifest_path),
            "target_manifest_sha256": sha256(target_manifest_path),
            "native_run_root": str(native_run_root),
            "surrogate_run_root": str(surrogate_run_root),
            "designs": len(panel),
            "completed_surrogate_designs": len(paired_rows),
            "failed_surrogate_designs": len(failure_rows),
            "seeds_per_cell": 1,
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_seed": args.bootstrap_seed,
            "endpoint_metrics_overall": {
                condition: overall_lookup(
                    endpoint_aggregate, "endpoint", condition
                )
                for condition in (
                    "phase1",
                    "direct_prediction",
                    "surrogate_stop",
                    "native_stop",
                    "native_fixed_2m",
                )
            },
            "direct_comparison_metrics_overall": overall_lookup(
                direct_aggregate, "direct_comparison"
            ),
            "paired_response_metrics_overall": overall_lookup(
                paired_aggregate, "completed_response"
            ),
            "attempt_metrics_overall": overall_lookup(
                attempt_aggregate, "attempt"
            ),
            "interpretation": {
                "target_is_equilibrium": False,
                "inference_timing": "median_forward_pass_with_model_and_graph_preloaded",
                "simulation_timing": "exact_runner_wall_and_langevin_stage_telemetry",
                "cryo_em_designs_scored": 0,
                "cryo_em_reason": "no W8 panel native-input identity is bound to an atomic reference",
                "multi_seed_claim": False,
                "surrogate_response_conditioning": (
                    "completed surrogate-start simulations only; completion and "
                    "failure metrics retain the full panel"
                ),
            },
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
