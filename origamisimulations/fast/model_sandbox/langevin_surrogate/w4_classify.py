#!/usr/bin/env python3
"""Classify held-out B/C design heterogeneity from frozen W4 evaluations."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from model_sandbox.minimizer_surrogate.data import sha256
from model_sandbox.minimizer_surrogate.runtime import require_scheduler


SCHEMA = "origamisim.cg3b_terminal_surrogate_design_classification/v1"
ARCHITECTURES = ("B", "C")
BOOTSTRAP_SEED = 20260731


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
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


def _single(values: Iterable[str], *, field: str, identity: str) -> str:
    unique = set(values)
    if len(unique) != 1:
        raise ValueError(f"{identity}: aliases disagree on {field}: {unique}")
    return unique.pop()


def collapse_architecture(
    rows: list[dict[str, str]], architecture: str
) -> dict[str, dict[str, object]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["input_gsd_sha256"]].append(row)
    numeric_fields = (
        "particles",
        "prediction_mean_rmsd_nm",
        "frame0_mean_rmsd_nm",
        "phase1_mean_rmsd_nm",
        "compaction_mean_rmsd_nm",
        "prediction_mean_base_rmsd_nm",
        "prediction_bond_length_abs_error_nm_mean",
        "prediction_bond_length_abs_error_nm_p99",
        "prediction_bonds_below_0p15_nm",
        "prediction_bonds_below_0p05_nm",
        "prediction_angle_abs_error_deg_mean",
        "prediction_angle_abs_error_deg_p99",
        "prediction_collinear_below_170_fraction",
        "rmsf_rmse_nm",
    )
    output: dict[str, dict[str, object]] = {}
    for identity, members in grouped.items():
        output[identity] = {
            "input_gsd_sha256": identity,
            "design_ids": ";".join(sorted(row["design_id"] for row in members)),
            "group_id": _single(
                (row["group_id"] for row in members),
                field="group_id",
                identity=identity,
            ),
            "drift_verdict": _single(
                (row["drift_verdict"] for row in members),
                field="drift_verdict",
                identity=identity,
            ),
            "aliases": len(members),
            **{
                f"{architecture.lower()}_{field}": float(
                    np.mean([float(row[field]) for row in members])
                )
                for field in numeric_fields
            },
        }
    return output


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2.0
        start = stop
    return ranks


def correlation(left: np.ndarray, right: np.ndarray) -> dict[str, float | int]:
    if left.shape != right.shape or left.ndim != 1 or len(left) < 2:
        raise ValueError("correlation vectors must be matched and nontrivial")
    return {
        "pearson_r": _pearson(left, right),
        "spearman_rho": _pearson(_ranks(left), _ranks(right)),
        "n": len(left),
    }


def interval(
    values: np.ndarray,
    *,
    rng: np.random.Generator,
    samples: int,
    statistic: Callable[[np.ndarray], float] = lambda value: float(np.mean(value)),
) -> dict[str, float | int]:
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("interval values must be finite and nonempty")
    draws = rng.choice(values, size=(samples, len(values)), replace=True)
    estimates = np.asarray([statistic(draw) for draw in draws])
    return {
        "estimate": statistic(values),
        "ci95_low": float(np.quantile(estimates, 0.025)),
        "ci95_high": float(np.quantile(estimates, 0.975)),
        "median": float(np.median(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "n": len(values),
        "bootstrap_samples": samples,
    }


def baseline_class(row: dict[str, object], baseline: str) -> str:
    b = float(row["b_prediction_mean_rmsd_nm"]) - float(
        row[f"{baseline}_mean_rmsd_nm"]
    )
    c = float(row["c_prediction_mean_rmsd_nm"]) - float(
        row[f"{baseline}_mean_rmsd_nm"]
    )
    if b < 0 and c < 0:
        return f"both_beat_{baseline}"
    if b < 0:
        return f"only_b_beats_{baseline}"
    if c < 0:
        return f"only_c_beats_{baseline}"
    return f"neither_beats_{baseline}"


def paired_rows(
    b_rows: list[dict[str, str]], c_rows: list[dict[str, str]]
) -> list[dict[str, object]]:
    collapsed = {
        "B": collapse_architecture(b_rows, "B"),
        "C": collapse_architecture(c_rows, "C"),
    }
    if set(collapsed["B"]) != set(collapsed["C"]):
        raise ValueError("B/C native-input identities differ")
    rows: list[dict[str, object]] = []
    for identity in sorted(collapsed["B"]):
        b = collapsed["B"][identity]
        c = collapsed["C"][identity]
        for field in ("design_ids", "group_id", "drift_verdict", "aliases"):
            if b[field] != c[field]:
                raise ValueError(f"{identity}: B/C disagree on {field}")
        particles = int(round(float(b["b_particles"])))
        if particles != int(round(float(c["c_particles"]))):
            raise ValueError(f"{identity}: B/C particle counts differ")
        for field in (
            "frame0_mean_rmsd_nm",
            "phase1_mean_rmsd_nm",
            "compaction_mean_rmsd_nm",
        ):
            if not math.isclose(
                float(b[f"b_{field}"]),
                float(c[f"c_{field}"]),
                abs_tol=1e-9,
                rel_tol=1e-9,
            ):
                raise ValueError(f"{identity}: B/C disagree on {field}")
        row = {
            "input_gsd_sha256": identity,
            "design_ids": b["design_ids"],
            "group_id": b["group_id"],
            "drift_verdict": b["drift_verdict"],
            "aliases": b["aliases"],
            "particles": particles,
            "frame0_mean_rmsd_nm": b["b_frame0_mean_rmsd_nm"],
            "phase1_mean_rmsd_nm": b["b_phase1_mean_rmsd_nm"],
            "compaction_mean_rmsd_nm": b["b_compaction_mean_rmsd_nm"],
        }
        for architecture, values in collapsed.items():
            source = values[identity]
            prefix = architecture.lower()
            for key, value in source.items():
                if key.startswith(f"{prefix}_") and key not in {
                    f"{prefix}_particles",
                    f"{prefix}_frame0_mean_rmsd_nm",
                    f"{prefix}_phase1_mean_rmsd_nm",
                    f"{prefix}_compaction_mean_rmsd_nm",
                }:
                    row[key] = value
        b_rmsd = float(row["b_prediction_mean_rmsd_nm"])
        c_rmsd = float(row["c_prediction_mean_rmsd_nm"])
        phase1 = float(row["phase1_mean_rmsd_nm"])
        frame0 = float(row["frame0_mean_rmsd_nm"])
        row.update(
            {
                "bc_consensus_mean_rmsd_nm": (b_rmsd + c_rmsd) / 2,
                "c_minus_b_mean_rmsd_nm": c_rmsd - b_rmsd,
                "b_minus_phase1_mean_rmsd_nm": b_rmsd - phase1,
                "c_minus_phase1_mean_rmsd_nm": c_rmsd - phase1,
                "bc_consensus_minus_phase1_mean_rmsd_nm": (
                    (b_rmsd + c_rmsd) / 2 - phase1
                ),
                "b_minus_frame0_mean_rmsd_nm": b_rmsd - frame0,
                "c_minus_frame0_mean_rmsd_nm": c_rmsd - frame0,
                "bc_consensus_minus_frame0_mean_rmsd_nm": (
                    (b_rmsd + c_rmsd) / 2 - frame0
                ),
                "phase1_class": "",
                "frame0_class": "",
                "rmsd_over_5_nm": b_rmsd > 5 or c_rmsd > 5,
            }
        )
        row["phase1_class"] = baseline_class(row, "phase1")
        row["frame0_class"] = baseline_class(row, "frame0")
        rows.append(row)

    ranked = sorted(rows, key=lambda row: float(row["bc_consensus_mean_rmsd_nm"]))
    quartile_count = len(ranked) // 4
    for rank, row in enumerate(ranked, start=1):
        row["accuracy_rank"] = rank
        if rank <= quartile_count:
            row["relative_accuracy_class"] = "best_quartile"
        elif rank > len(ranked) - quartile_count:
            row["relative_accuracy_class"] = "worst_quartile"
        else:
            row["relative_accuracy_class"] = "middle_half"

    size_order = sorted(rows, key=lambda row: int(row["particles"]))
    for index, row in enumerate(size_order):
        third = min(2, (3 * index) // len(size_order))
        row["size_tercile"] = ("small", "medium", "large")[third]
    return ranked


def group_rows(
    rows: list[dict[str, object]],
    *,
    bootstrap_samples: int,
    rng: np.random.Generator,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for grouping in ("relative_accuracy_class", "size_tercile", "drift_verdict", "group_id"):
        members_by_value: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in rows:
            members_by_value[str(row[grouping])].append(row)
        for value, members in sorted(members_by_value.items()):
            consensus = np.asarray(
                [float(row["bc_consensus_mean_rmsd_nm"]) for row in members]
            )
            relative = np.asarray(
                [
                    float(row["bc_consensus_minus_phase1_mean_rmsd_nm"])
                    for row in members
                ]
            )
            c_minus_b = np.asarray(
                [float(row["c_minus_b_mean_rmsd_nm"]) for row in members]
            )
            consensus_summary = interval(
                consensus, rng=rng, samples=bootstrap_samples
            )
            relative_summary = interval(relative, rng=rng, samples=bootstrap_samples)
            cb_summary = interval(c_minus_b, rng=rng, samples=bootstrap_samples)
            output.append(
                {
                    "grouping": grouping,
                    "group": value,
                    "n_unique_inputs": len(members),
                    "particles_min": min(int(row["particles"]) for row in members),
                    "particles_max": max(int(row["particles"]) for row in members),
                    "consensus_rmsd_nm": consensus_summary["estimate"],
                    "consensus_rmsd_ci95_low_nm": consensus_summary["ci95_low"],
                    "consensus_rmsd_ci95_high_nm": consensus_summary["ci95_high"],
                    "consensus_minus_phase1_nm": relative_summary["estimate"],
                    "consensus_minus_phase1_ci95_low_nm": relative_summary[
                        "ci95_low"
                    ],
                    "consensus_minus_phase1_ci95_high_nm": relative_summary[
                        "ci95_high"
                    ],
                    "c_minus_b_nm": cb_summary["estimate"],
                    "c_minus_b_ci95_low_nm": cb_summary["ci95_low"],
                    "c_minus_b_ci95_high_nm": cb_summary["ci95_high"],
                }
            )
    return output


def markdown_table(rows: list[dict[str, object]]) -> list[str]:
    lines = [
        "| Rank | Designs | Particles | Drift | B (nm) | C (nm) | Phase 1 (nm) | C-B (nm) |",
        "|---:|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {accuracy_rank} | `{design_ids}` | {particles} | {drift_verdict} | "
            "{b_prediction_mean_rmsd_nm:.4f} | {c_prediction_mean_rmsd_nm:.4f} | "
            "{phase1_mean_rmsd_nm:.4f} | {c_minus_b_mean_rmsd_nm:+.4f} |".format(
                **row
            )
        )
    return lines


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--b", required=True, type=Path)
    value.add_argument("--c", required=True, type=Path)
    value.add_argument("--out", required=True, type=Path)
    value.add_argument("--expected-unique-inputs", type=int, default=28)
    value.add_argument("--bootstrap-samples", type=int, default=10_000)
    value.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    value.add_argument("--allow-local-test", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.bootstrap_samples < 100:
        raise SystemExit("bootstrap samples must be at least 100")
    b_path = args.b.resolve()
    c_path = args.c.resolve()
    rows = paired_rows(read_csv(b_path), read_csv(c_path))
    if len(rows) != args.expected_unique_inputs:
        raise SystemExit(
            f"observed {len(rows)} unique inputs; expected {args.expected_unique_inputs}"
        )
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.bootstrap_seed)
    groups = group_rows(
        rows,
        bootstrap_samples=args.bootstrap_samples,
        rng=rng,
    )
    particles = np.asarray([int(row["particles"]) for row in rows], dtype=float)
    consensus = np.asarray(
        [float(row["bc_consensus_mean_rmsd_nm"]) for row in rows]
    )
    relative = np.asarray(
        [float(row["bc_consensus_minus_phase1_mean_rmsd_nm"]) for row in rows]
    )
    phase1 = np.asarray([float(row["phase1_mean_rmsd_nm"]) for row in rows])
    noncatastrophic = consensus <= 5.0
    summary = {
        "schema": SCHEMA,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "inputs": {
            "B": {"path": str(b_path), "sha256": sha256(b_path)},
            "C": {"path": str(c_path), "sha256": sha256(c_path)},
        },
        "unique_native_inputs": len(rows),
        "classification": {
            "relative_accuracy": (
                "rank by the unweighted mean of B and C target RMSD; lowest/highest "
                "floor(N/4) identities are best/worst quartiles"
            ),
            "baseline_classes": "strict sign of each architecture-minus-baseline RMSD",
            "catastrophic_flag": "either direct target RMSD exceeds 5 nm",
            "one_seed_caveat": (
                "each identity is one target seed and one model seed; ranks have no "
                "within-design stochastic uncertainty"
            ),
        },
        "counts": {
            "relative_accuracy_class": dict(
                Counter(str(row["relative_accuracy_class"]) for row in rows)
            ),
            "phase1_class": dict(Counter(str(row["phase1_class"]) for row in rows)),
            "frame0_class": dict(Counter(str(row["frame0_class"]) for row in rows)),
            "drift_verdict": dict(
                Counter(str(row["drift_verdict"]) for row in rows)
            ),
            "rmsd_over_5_nm": sum(bool(row["rmsd_over_5_nm"]) for row in rows),
        },
        "correlations": {
            "log10_particles_vs_consensus_rmsd": correlation(
                np.log10(particles), consensus
            ),
            "log10_particles_vs_consensus_minus_phase1": correlation(
                np.log10(particles), relative
            ),
            "phase1_rmsd_vs_consensus_rmsd": correlation(phase1, consensus),
            "log10_particles_vs_consensus_rmsd_excluding_gt5nm": correlation(
                np.log10(particles[noncatastrophic]), consensus[noncatastrophic]
            ),
        },
        "best_quartile_designs": [
            str(row["design_ids"])
            for row in rows
            if row["relative_accuracy_class"] == "best_quartile"
        ],
        "worst_quartile_designs": [
            str(row["design_ids"])
            for row in rows
            if row["relative_accuracy_class"] == "worst_quartile"
        ],
        "catastrophic_designs": [
            str(row["design_ids"]) for row in rows if row["rmsd_over_5_nm"]
        ],
        "bootstrap_seed": args.bootstrap_seed,
        "bootstrap_samples": args.bootstrap_samples,
    }
    write_tsv(out / "per_native_input.tsv", rows)
    write_tsv(out / "group_summary.tsv", groups)
    atomic_json(out / "summary.json", summary)

    best = [row for row in rows if row["relative_accuracy_class"] == "best_quartile"]
    worst = [row for row in rows if row["relative_accuracy_class"] == "worst_quartile"]
    report = [
        "# W4 B/C held-out design heterogeneity",
        "",
        f"N = {len(rows)} unique native inputs. Relative classes are cohort quartiles; ",
        "they are not product thresholds. Each design has one target seed and one model seed.",
        "",
        "## Best quartile",
        "",
        *markdown_table(best),
        "",
        "## Worst quartile",
        "",
        *markdown_table(worst),
        "",
        "## Classification counts",
        "",
        "```json",
        json.dumps(summary["counts"], indent=2, sort_keys=True),
        "```",
        "",
        "## Correlations",
        "",
        "```json",
        json.dumps(summary["correlations"], indent=2, sort_keys=True),
        "```",
        "",
    ]
    (out / "summary.md").write_text("\n".join(report), encoding="utf-8")
    print(f"W4_CLASSIFY_DONE {out} n={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
