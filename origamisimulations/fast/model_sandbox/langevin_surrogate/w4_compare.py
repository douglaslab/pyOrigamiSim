#!/usr/bin/env python3
"""Compare matched one-seed W4 architecture B and C measurements."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from model_sandbox.langevin_surrogate.w8_score import (
    read_json,
    read_tsv,
    require_scheduler,
    sha256,
    write_json,
    write_tsv,
)


BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_731
DIRECT_EXACT_FIELDS = (
    "prediction_mean_rmsd_nm",
    "prediction_minus_frame0_mean_rmsd_nm",
    "prediction_minus_phase1_mean_rmsd_nm",
    "prediction_minus_compaction_mean_rmsd_nm",
    "prediction_mean_base_rmsd_nm",
    "rmsf_rmse_nm",
    "rmsf_mae_nm",
    "prediction_rmsf_mean_nm",
    "inference_seconds_median",
)
ATTEMPT_FIELDS = (
    "completed_fraction",
    "failure_fraction",
    "neighborlist_failure_fraction",
    "pre_first_checkpoint_failure_fraction",
    "actual_timestep",
    "attempt_wall_seconds",
    "direct_target_rmsd_nm",
    "direct_bonds_below_0p15_nm",
    "direct_bonds_below_0p05_nm",
    "direct_bond_length_min_nm",
    "direct_angle_abs_error_deg_p99",
    "direct_collinear_below_170_fraction",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def keyed(
    rows: list[dict[str, Any]], fields: tuple[str, ...], label: str
) -> dict[tuple[str, ...], dict[str, Any]]:
    output: dict[tuple[str, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(str(row[field]) for field in fields)
        if key in output:
            raise ValueError(f"duplicate {label} key: {key}")
        output[key] = row
    return output


def paired_rows(
    b_rows: list[dict[str, Any]],
    c_rows: list[dict[str, Any]],
    *,
    key_fields: tuple[str, ...],
    metrics: tuple[str, ...],
    label: str,
) -> list[dict[str, Any]]:
    b_index = keyed(b_rows, key_fields, f"B {label}")
    c_index = keyed(c_rows, key_fields, f"C {label}")
    if set(b_index) != set(c_index):
        raise ValueError(f"B/C {label} identities differ")
    output: list[dict[str, Any]] = []
    for key in sorted(b_index):
        b_row = b_index[key]
        c_row = c_index[key]
        row: dict[str, Any] = dict(zip(key_fields, key, strict=True))
        for metric in metrics:
            b_value = float(b_row[metric])
            c_value = float(c_row[metric])
            if not np.isfinite((b_value, c_value)).all():
                raise ValueError(f"non-finite {label} metric {metric}: {key}")
            row[f"b_{metric}"] = b_value
            row[f"c_{metric}"] = c_value
            row[f"c_minus_b_{metric}"] = c_value - b_value
        output.append(row)
    return output


def statistic_for(metric: str) -> tuple[str, Callable[[np.ndarray], float]]:
    if metric == "inference_seconds_median":
        return "paired_design_median", lambda values: float(np.median(values))
    return "paired_design_mean", lambda values: float(np.mean(values))


def paired_aggregate(
    rows: list[dict[str, Any]],
    *,
    family: str,
    metrics: tuple[str, ...],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for metric in metrics:
        b_values = np.asarray([float(row[f"b_{metric}"]) for row in rows])
        c_values = np.asarray([float(row[f"c_{metric}"]) for row in rows])
        deltas = c_values - b_values
        statistic_name, statistic = statistic_for(metric)
        seed_key = f"{family}:{metric}:{bootstrap_seed}".encode()
        seed = bootstrap_seed ^ int(hashlib.sha256(seed_key).hexdigest()[:16], 16)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(rows), size=(bootstrap_samples, len(rows)))
        bootstrap = np.asarray([statistic(deltas[index]) for index in draws])
        output.append(
            {
                "family": family,
                "metric": metric,
                "statistic": statistic_name,
                "designs": len(rows),
                "b_estimate": statistic(b_values),
                "c_estimate": statistic(c_values),
                "c_minus_b_estimate": statistic(deltas),
                "c_minus_b_ci95_low": float(np.quantile(bootstrap, 0.025)),
                "c_minus_b_ci95_high": float(np.quantile(bootstrap, 0.975)),
                "c_minus_b_median": float(np.median(deltas)),
                "c_minus_b_minimum": float(np.min(deltas)),
                "c_minus_b_maximum": float(np.max(deltas)),
            }
        )
    return output


def direct_metrics(rows: list[dict[str, str]]) -> tuple[str, ...]:
    fields = tuple(rows[0])
    geometry = tuple(
        field
        for field in fields
        if field.startswith(
            (
                "prediction_bond_",
                "prediction_bonds_",
                "prediction_angle_",
                "prediction_collinear_",
            )
        )
    )
    return tuple(dict.fromkeys(DIRECT_EXACT_FIELDS + geometry))


def completed_metrics(rows: list[dict[str, str]]) -> tuple[str, ...]:
    return tuple(field for field in rows[0] if "surrogate" in field)


def metric_lookup(
    aggregate: list[dict[str, Any]], family: str, metric: str
) -> dict[str, Any]:
    matches = [
        row
        for row in aggregate
        if row["family"] == family and row["metric"] == metric
    ]
    if len(matches) != 1:
        raise ValueError(f"no unique aggregate metric: {family}/{metric}")
    return matches[0]


def effect(row: dict[str, Any], digits: int = 4) -> str:
    return (
        f"{row['c_minus_b_estimate']:.{digits}f} "
        f"[{row['c_minus_b_ci95_low']:.{digits}f}, "
        f"{row['c_minus_b_ci95_high']:.{digits}f}]"
    )


def make_markdown(aggregate: list[dict[str, Any]], joint_completed: int) -> str:
    direct_rmsd = metric_lookup(aggregate, "direct", "prediction_mean_rmsd_nm")
    direct_bond = metric_lookup(
        aggregate, "direct", "prediction_bond_length_abs_error_nm_mean"
    )
    direct_angle = metric_lookup(
        aggregate, "direct", "prediction_angle_abs_error_deg_mean"
    )
    completion = metric_lookup(aggregate, "attempt", "completed_fraction")
    response_rmsd = metric_lookup(
        aggregate, "completed_response", "surrogate_stop_target_rmsd_nm"
    )
    response_steps = metric_lookup(
        aggregate, "completed_response", "surrogate_stop_steps"
    )
    return "\n".join(
        (
            "# W4 matched architecture C minus B effects",
            "",
            "Negative error differences favor C. Brackets are 95% paired "
            "design-bootstrap intervals. Direct effects use all 28 held-out "
            "unique native inputs; completion effects use all 12 frozen panel "
            "designs.",
            "",
            f"- Direct target RMSD, nm: {effect(direct_rmsd)}.",
            f"- Direct bond MAE, nm: {effect(direct_bond)}.",
            f"- Direct angle MAE, degrees: {effect(direct_angle)}.",
            f"- Completion fraction: {effect(completion)}.",
            "",
            f"Completed-response comparisons use N={joint_completed} joint "
            "completion and are descriptive rather than population evidence.",
            "",
            f"- Surrogate-stop target RMSD, nm: {effect(response_rmsd)}.",
            f"- Surrogate-stop steps: {effect(response_steps, 0)}.",
            "",
        )
    )


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--b-evaluation", required=True, type=Path)
    value.add_argument("--c-evaluation", required=True, type=Path)
    value.add_argument("--b-response", required=True, type=Path)
    value.add_argument("--c-response", required=True, type=Path)
    value.add_argument("--out", required=True, type=Path)
    value.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    value.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    value.add_argument("--allow-local-test", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.bootstrap_samples < 100:
        raise SystemExit("--bootstrap-samples must be at least 100")
    roots = {
        "b_evaluation": args.b_evaluation.resolve(),
        "c_evaluation": args.c_evaluation.resolve(),
        "b_response": args.b_response.resolve(),
        "c_response": args.c_response.resolve(),
    }
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    b_evaluation_summary = read_json(roots["b_evaluation"] / "summary.json")
    c_evaluation_summary = read_json(roots["c_evaluation"] / "summary.json")
    b_response_summary = read_json(roots["b_response"] / "summary.json")
    c_response_summary = read_json(roots["c_response"] / "summary.json")
    if (
        b_evaluation_summary.get("architecture") != "B"
        or c_evaluation_summary.get("architecture") != "C"
        or b_evaluation_summary.get("dataset_sha256")
        != c_evaluation_summary.get("dataset_sha256")
        or b_evaluation_summary.get("target_policy")
        != c_evaluation_summary.get("target_policy")
        or b_evaluation_summary.get("unique_native_inputs") != 28
        or c_evaluation_summary.get("unique_native_inputs") != 28
    ):
        raise ValueError("B/C direct evaluations are not matched")
    if (
        b_response_summary.get("schema")
        != "origamisim.cg3b_phase2_w4_response/v2"
        or c_response_summary.get("schema")
        != "origamisim.cg3b_phase2_w4_response/v2"
        or b_response_summary.get("architecture") != "B"
        or c_response_summary.get("architecture") != "C"
        or b_response_summary.get("panel_sha256")
        != c_response_summary.get("panel_sha256")
        or b_response_summary.get("dataset_sha256")
        != c_response_summary.get("dataset_sha256")
    ):
        raise ValueError("B/C response evaluations are not matched")

    b_direct_path = roots["b_evaluation"] / "per_native_input.csv"
    c_direct_path = roots["c_evaluation"] / "per_native_input.csv"
    b_direct = read_csv(b_direct_path)
    c_direct = read_csv(c_direct_path)
    metrics = direct_metrics(b_direct)
    if metrics != direct_metrics(c_direct):
        raise ValueError("B/C direct metric fields differ")
    direct = paired_rows(
        b_direct,
        c_direct,
        key_fields=("input_gsd_sha256",),
        metrics=metrics,
        label="direct evaluation",
    )

    b_attempt_path = roots["b_response"] / "attempts.tsv"
    c_attempt_path = roots["c_response"] / "attempts.tsv"
    attempts = paired_rows(
        read_tsv(b_attempt_path),
        read_tsv(c_attempt_path),
        key_fields=("design_id", "seed"),
        metrics=ATTEMPT_FIELDS,
        label="simulation attempt",
    )

    b_completed_path = roots["b_response"] / "completed_response.tsv"
    c_completed_path = roots["c_response"] / "completed_response.tsv"
    b_completed = read_tsv(b_completed_path)
    c_completed = read_tsv(c_completed_path)
    completed_fields = completed_metrics(b_completed)
    if completed_fields != completed_metrics(c_completed):
        raise ValueError("B/C completed-response metric fields differ")
    completed = paired_rows(
        b_completed,
        c_completed,
        key_fields=("design_id", "seed"),
        metrics=completed_fields,
        label="completed response",
    )

    aggregate = (
        paired_aggregate(
            direct,
            family="direct",
            metrics=metrics,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
        + paired_aggregate(
            attempts,
            family="attempt",
            metrics=ATTEMPT_FIELDS,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
        + paired_aggregate(
            completed,
            family="completed_response",
            metrics=completed_fields,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
    )
    write_tsv(out / "direct_pairwise.tsv", direct)
    write_tsv(out / "attempt_pairwise.tsv", attempts)
    write_tsv(out / "completed_response_pairwise.tsv", completed)
    write_tsv(out / "aggregate.tsv", aggregate)
    (out / "summary.md").write_text(
        make_markdown(aggregate, len(completed)), encoding="utf-8"
    )
    write_json(
        out / "summary.json",
        {
            "schema": "origamisim.cg3b_phase2_w4_architecture_comparison/v1",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "architectures": ["B", "C"],
            "effect_direction": "C_minus_B",
            "dataset_sha256": b_evaluation_summary["dataset_sha256"],
            "target_policy": b_evaluation_summary["target_policy"],
            "panel_sha256": b_response_summary["panel_sha256"],
            "direct_unique_native_inputs": len(direct),
            "attempted_panel_designs": len(attempts),
            "joint_completed_panel_designs": len(completed),
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_seed": args.bootstrap_seed,
            "inputs": {
                name: {
                    "root": str(root),
                    "summary_sha256": sha256(root / "summary.json"),
                }
                for name, root in roots.items()
            },
            "artifacts": {
                "b_direct_sha256": sha256(b_direct_path),
                "c_direct_sha256": sha256(c_direct_path),
                "b_attempt_sha256": sha256(b_attempt_path),
                "c_attempt_sha256": sha256(c_attempt_path),
                "b_completed_sha256": sha256(b_completed_path),
                "c_completed_sha256": sha256(c_completed_path),
            },
            "metrics": {
                family: {
                    row["metric"]: row
                    for row in aggregate
                    if row["family"] == family
                }
                for family in ("direct", "attempt", "completed_response")
            },
            "interpretation": {
                "direct_unit": "unique_native_input",
                "attempt_unit": "frozen_W8_panel_design",
                "completed_response_is_complete_case_only": True,
                "cryo_em_designs_scored": 0,
                "multi_seed_claim": False,
            },
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
