#!/usr/bin/env python3
"""Summarize paired minimization-start timings with design-level uncertainty."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .data import sha256
from .evaluate import bootstrap_interval, mean
from .runtime import require_scheduler


def read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number} is not an object")
                rows.append(value)
    return rows


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return value


def discover_sources(root: Path) -> list[tuple[Path, Path]]:
    direct = root / "results.jsonl"
    if direct.is_file():
        sources = [(direct, root / "provenance.json")]
    else:
        sources = [
            (result, result.parent / "provenance.json")
            for result in sorted(root.glob("shards/*/benchmark/results.jsonl"))
        ]
    if not sources:
        raise FileNotFoundError(f"no benchmark results found below {root}")
    for result, provenance in sources:
        if not provenance.is_file():
            raise FileNotFoundError(
                f"provenance is missing for benchmark result {result}"
            )
    return sources


def combined_digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def geometric_mean(values: np.ndarray) -> float:
    if np.any(values <= 0):
        raise ValueError("geometric mean requires positive values")
    return float(np.exp(np.mean(np.log(values))))


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", required=True, type=Path)
    parser.add_argument(
        "--panel",
        type=Path,
        help="original held-out panel; required to prove an array is complete",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260731)
    parser.add_argument("--allow-local-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.bootstrap_samples < 100:
        raise SystemExit("--bootstrap-samples must be at least 100")
    root = args.benchmark_root.resolve()
    sources = discover_sources(root)
    if len(sources) > 1 and args.panel is None:
        raise SystemExit("--panel is required when combining benchmark shards")
    rows: list[dict[str, object]] = []
    provenances: list[dict[str, object]] = []
    for results_path, provenance_path in sources:
        rows.extend(read_jsonl(results_path))
        provenances.append(read_json(provenance_path))
    if not rows:
        raise SystemExit("benchmark has no results")
    if any(
        int(row["simulation_exit_code"]) != 0
        or row.get("validation_error")
        or row.get("status") != "completed"
        for row in rows
    ):
        raise SystemExit("benchmark includes a failed or unvalidated arm")

    identity_keys = (
        "dataset_sha256",
        "checkpoint_sha256",
        "protocol_flags_sha256",
        "sif_sha256",
        "rng_policy",
        "campaign_complete",
        "interim_dataset",
        "replicates",
        "inference_repeats",
    )
    identity = {key: provenances[0].get(key) for key in identity_keys}
    if any(value is None for value in identity.values()):
        raise ValueError("benchmark provenance is missing identity fields")
    for provenance in provenances[1:]:
        observed = {key: provenance.get(key) for key in identity_keys}
        if observed != identity:
            raise ValueError("benchmark shards do not share model/protocol provenance")

    indexed: dict[tuple[str, int], dict[str, dict[str, object]]] = {}
    for row in rows:
        key = (str(row["design_id"]), int(row["replicate"]))
        arms = indexed.setdefault(key, {})
        arm = str(row["arm"])
        if arm in arms:
            raise ValueError(f"duplicate result for {key} arm {arm}")
        arms[arm] = row

    observed_designs = {key[0] for key in indexed}
    expected_replicates = set(range(int(identity["replicates"])))
    for design in observed_designs:
        observed_replicates = {
            replicate for candidate, replicate in indexed if candidate == design
        }
        if observed_replicates != expected_replicates:
            raise ValueError(
                f"{design} has replicate indices {sorted(observed_replicates)}, "
                f"expected {sorted(expected_replicates)}"
            )
    if args.panel is not None:
        panel_rows = read_tsv(args.panel.resolve())
        expected_designs = [row["design_id"] for row in panel_rows]
        if len(set(expected_designs)) != len(expected_designs):
            raise ValueError("held-out panel contains duplicate designs")
        if observed_designs != set(expected_designs):
            missing = sorted(set(expected_designs) - observed_designs)
            extra = sorted(observed_designs - set(expected_designs))
            raise ValueError(
                f"benchmark array is incomplete or mismatched; "
                f"missing={missing}, extra={extra}"
            )
    paired_rows: list[dict[str, object]] = []
    for (design, replicate), arms in sorted(indexed.items()):
        if set(arms) != {"native", "predicted"}:
            raise ValueError(f"{design} replicate {replicate} is not paired")
        native, predicted = arms["native"], arms["predicted"]
        native_elapsed = float(native["elapsed_seconds"])
        predicted_elapsed = float(predicted["elapsed_seconds"])
        predicted_e2e = float(predicted["end_to_end_seconds"])
        paired_rows.append(
            {
                "design_id": design,
                "replicate": replicate,
                "native_elapsed_seconds": native_elapsed,
                "predicted_elapsed_seconds": predicted_elapsed,
                "predicted_end_to_end_seconds": predicted_e2e,
                "wall_seconds_saved": native_elapsed - predicted_elapsed,
                "end_to_end_seconds_saved": native_elapsed - predicted_e2e,
                "wall_speedup": native_elapsed / predicted_elapsed,
                "end_to_end_speedup": native_elapsed / predicted_e2e,
                "native_fire_seconds": float(native["cg_fire_seconds"]),
                "predicted_fire_seconds": float(predicted["cg_fire_seconds"]),
                "fire_seconds_saved": float(native["cg_fire_seconds"])
                - float(predicted["cg_fire_seconds"]),
                "native_fire_steps": int(native["total_fire_steps"]),
                "predicted_fire_steps": int(predicted["total_fire_steps"]),
                "fire_steps_saved": int(native["total_fire_steps"])
                - int(predicted["total_fire_steps"]),
                "native_endpoint_rmsd_nm": float(native["endpoint_rmsd_nm"]),
                "predicted_endpoint_rmsd_nm": float(predicted["endpoint_rmsd_nm"]),
                "endpoint_rmsd_change_nm": float(predicted["endpoint_rmsd_nm"])
                - float(native["endpoint_rmsd_nm"]),
                "feature_construction_seconds": float(
                    predicted["feature_construction_seconds"]
                ),
                "inference_seconds": float(predicted["inference_seconds"]),
                "serialization_seconds": float(predicted["serialization_seconds"]),
                "preparation_seconds": float(predicted["preparation_seconds"]),
            }
        )

    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    paired_path = out / "paired_replicates.csv"
    with paired_path.with_suffix(".csv.tmp").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired_rows[0]))
        writer.writeheader()
        writer.writerows(paired_rows)
    os.replace(paired_path.with_suffix(".csv.tmp"), paired_path)

    designs = sorted({str(row["design_id"]) for row in paired_rows})
    metric_names = [
        "native_elapsed_seconds",
        "predicted_elapsed_seconds",
        "predicted_end_to_end_seconds",
        "wall_seconds_saved",
        "end_to_end_seconds_saved",
        "wall_speedup",
        "end_to_end_speedup",
        "native_fire_seconds",
        "predicted_fire_seconds",
        "fire_seconds_saved",
        "native_fire_steps",
        "predicted_fire_steps",
        "fire_steps_saved",
        "native_endpoint_rmsd_nm",
        "predicted_endpoint_rmsd_nm",
        "endpoint_rmsd_change_nm",
        "feature_construction_seconds",
        "inference_seconds",
        "serialization_seconds",
        "preparation_seconds",
    ]
    design_rows: list[dict[str, object]] = []
    for design in designs:
        members = [row for row in paired_rows if row["design_id"] == design]
        reduced: dict[str, object] = {
            "design_id": design,
            "replicates": len(members),
        }
        for metric in metric_names:
            reduced[metric] = float(np.median([float(row[metric]) for row in members]))
        reduced["wall_seconds_saved"] = (
            reduced["native_elapsed_seconds"] - reduced["predicted_elapsed_seconds"]
        )
        reduced["end_to_end_seconds_saved"] = (
            reduced["native_elapsed_seconds"] - reduced["predicted_end_to_end_seconds"]
        )
        reduced["wall_speedup"] = (
            reduced["native_elapsed_seconds"] / reduced["predicted_elapsed_seconds"]
        )
        reduced["end_to_end_speedup"] = (
            reduced["native_elapsed_seconds"] / reduced["predicted_end_to_end_seconds"]
        )
        reduced["fire_seconds_saved"] = (
            reduced["native_fire_seconds"] - reduced["predicted_fire_seconds"]
        )
        reduced["fire_steps_saved"] = (
            reduced["native_fire_steps"] - reduced["predicted_fire_steps"]
        )
        reduced["endpoint_rmsd_change_nm"] = (
            reduced["predicted_endpoint_rmsd_nm"] - reduced["native_endpoint_rmsd_nm"]
        )
        design_rows.append(reduced)

    design_path = out / "per_design.csv"
    with design_path.with_suffix(".csv.tmp").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(design_rows[0]))
        writer.writeheader()
        writer.writerows(design_rows)
    os.replace(design_path.with_suffix(".csv.tmp"), design_path)

    rng = np.random.default_rng(args.bootstrap_seed)
    metrics: dict[str, dict[str, float]] = {}
    for metric in metric_names:
        values = np.asarray(
            [float(row[metric]) for row in design_rows], dtype=np.float64
        )
        statistic = geometric_mean if metric.endswith("speedup") else mean
        metrics[metric] = bootstrap_interval(
            values,
            statistic=statistic,
            rng=rng,
            samples=args.bootstrap_samples,
        )
    summary = {
        "schema": "origamisim.cg3b_minimizer_start_benchmark_summary/v2",
        "benchmark_root": str(root),
        "result_sources": [
            {
                "results": str(results_path),
                "results_sha256": sha256(results_path),
                "provenance": str(provenance_path),
                "provenance_sha256": sha256(provenance_path),
            }
            for results_path, provenance_path in sources
        ],
        "combined_results_sha256": combined_digest([result for result, _ in sources]),
        "benchmark_identity": identity,
        "panel": None if args.panel is None else str(args.panel.resolve()),
        "panel_sha256": (None if args.panel is None else sha256(args.panel.resolve())),
        "designs": len(designs),
        "paired_replicates": len(paired_rows),
        "bootstrap_seed": args.bootstrap_seed,
        "metrics": metrics,
    }
    atomic_json(out / "summary.json", summary)
    speedup = metrics["end_to_end_speedup"]
    change = metrics["endpoint_rmsd_change_nm"]
    print(
        "end-to-end geometric-mean speedup "
        f"{speedup['estimate']:.6g}x "
        f"(95% CI {speedup['ci95_low']:.6g}, "
        f"{speedup['ci95_high']:.6g}); "
        "endpoint RMSD change "
        f"{change['estimate']:.6g} nm "
        f"(95% CI {change['ci95_low']:.6g}, "
        f"{change['ci95_high']:.6g})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
