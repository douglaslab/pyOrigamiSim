#!/usr/bin/env python3
"""Convert the generated H710 tranche into architecture-C training caches."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model_sandbox.minimizer_surrogate.data import (
    GraphExample,
    load_graph_input,
    save_vocabulary,
    sha256,
)
from model_sandbox.minimizer_surrogate.runtime import require_scheduler

from .checkpoint import load_checkpoint
from .data import (
    DATASET_SCHEMA,
    FINITE_HORIZON_TARGET,
    TerminalExample,
    save_terminal_cache,
    validate_dataset_records,
)
from .m2_audit import (
    CANDIDATE_WINDOWS,
    case_paths,
    compute_window_metrics,
    load_aligned_case,
    write_json,
    write_tsv,
)
from .model import TerminalTargets


EXPECTED_DISPATCH_FIELDS = {
    "worker_rank",
    "selection_rank",
    "simulation_seed",
    "design_id",
    "family",
    "expected_lattice",
    "file_sha256",
    "canonical_json_sha256",
}
REFERENCE_TARGET_KIND = FINITE_HORIZON_TARGET


def read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return value


def read_dispatch(path: Path, *, expected_records: int) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = set(reader.fieldnames or ())
        if not EXPECTED_DISPATCH_FIELDS <= fields:
            raise ValueError(
                f"{path} is missing dispatch fields: "
                f"{sorted(EXPECTED_DISPATCH_FIELDS - fields)}"
            )
        rows = list(reader)
    if len(rows) != expected_records:
        raise ValueError(
            f"{path} has {len(rows)} rows; expected {expected_records}"
        )
    keys: set[tuple[str, int]] = set()
    ranks: set[int] = set()
    for row in rows:
        key = (str(row["design_id"]), int(row["simulation_seed"]))
        if not key[0] or key[1] != 42 or key in keys:
            raise ValueError(f"duplicate or invalid generated identity: {key}")
        keys.add(key)
        rank = int(row["selection_rank"])
        if rank < 1 or rank > expected_records or rank in ranks:
            raise ValueError(f"invalid or duplicate selection rank: {rank}")
        ranks.add(rank)
        if row["expected_lattice"] not in {"square", "honeycomb"}:
            raise ValueError(f"{key} has invalid lattice")
    if ranks != set(range(1, expected_records + 1)):
        raise ValueError("selection ranks are not an exact contiguous set")
    return sorted(rows, key=lambda row: int(row["selection_rank"]))


def case_inventory(
    campaign_root: Path,
    rows: list[dict[str, str]],
) -> list[dict[str, object]]:
    inventory: list[dict[str, object]] = []
    for row in rows:
        design = row["design_id"]
        seed = int(row["simulation_seed"])
        run = campaign_root / "runs" / f"{design}-seed{seed}"
        marker = run / "case_finished.tsv"
        summary_path = run / "scientific_summary.json"
        if not marker.is_file() or not summary_path.is_file():
            raise ValueError(f"unfinished generated case: {design}, seed {seed}")
        summary = read_json_object(summary_path)
        if summary.get("design") != design or int(summary.get("seed", -1)) != seed:
            raise ValueError(f"summary identity differs for {design}, seed {seed}")
        outcome = str(summary.get("outcome", ""))
        if outcome not in {
            "pass",
            "simulator_failure",
            "output_validation_failure",
        }:
            raise ValueError(f"{design} has unsupported outcome {outcome!r}")
        inventory.append(
            {
                "selection_rank": int(row["selection_rank"]),
                "design_id": design,
                "seed": seed,
                "family": row["family"],
                "lattice": row["expected_lattice"],
                "input_file_sha256": row["file_sha256"],
                "canonical_json_sha256": row["canonical_json_sha256"],
                "outcome": outcome,
                "failure_category": summary.get("failure_category"),
                "failure_excerpt": summary.get("failure_excerpt"),
                "scientific_summary": str(summary_path),
                "scientific_summary_sha256": sha256(summary_path),
            }
        )
    return inventory


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--campaign-root", required=True, type=Path)
    value.add_argument("--checkpoint", required=True, type=Path)
    value.add_argument("--out", required=True, type=Path)
    value.add_argument("--expected-records", type=int, default=48)
    value.add_argument("--temporal-bootstrap-replicates", type=int, default=200)
    value.add_argument("--temporal-block-frames", type=int, default=10)
    value.add_argument("--bootstrap-seed", type=int, default=20260731)
    value.add_argument("--allow-local-test", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require_scheduler(allow_local_test=args.allow_local_test)
    if (
        args.expected_records < 1
        or args.temporal_bootstrap_replicates < 1
        or args.temporal_block_frames < 1
    ):
        raise SystemExit("record and temporal-bootstrap counts must be positive")

    campaign_root = args.campaign_root.resolve()
    checkpoint_path = args.checkpoint.resolve()
    dispatch_path = campaign_root / "data" / "dispatch.tsv"
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"refusing existing output root: {out}")
    for required in (dispatch_path, checkpoint_path):
        if not required.is_file():
            raise SystemExit(f"required input is missing: {required}")

    rows = read_dispatch(dispatch_path, expected_records=args.expected_records)
    inventory = case_inventory(campaign_root, rows)
    passing = {
        (str(row["design_id"]), int(row["seed"]))
        for row in inventory
        if row["outcome"] == "pass"
    }
    if not passing:
        raise SystemExit("the generated tranche has no passing H710 trajectories")

    _, vocabulary, checkpoint = load_checkpoint(checkpoint_path, device="cpu")
    axis_strides = tuple(int(value) for value in checkpoint["axis_strides"])
    job_id = os.environ.get("SLURM_JOB_ID", "local-test")
    staging = out.parent / f".{out.name}.tmp-{job_id}"
    if staging.exists():
        raise SystemExit(f"refusing existing staging root: {staging}")
    (staging / "graphs").mkdir(parents=True)
    save_vocabulary(staging / "vocabulary.json", vocabulary)

    rng = np.random.default_rng(args.bootstrap_seed)
    prepared: list[dict[str, object]] = []
    metrics_rows: list[dict[str, object]] = []
    by_key = {
        (str(row["design_id"]), int(row["simulation_seed"])): row for row in rows
    }
    for index, key in enumerate(sorted(passing), start=1):
        design, seed = key
        source = by_key[key]
        paths = case_paths(campaign_root, design, seed)
        for path in paths.values():
            if not path.is_file():
                raise ValueError(f"{key}: passing trajectory is missing: {path}")
        initial, minimum, aligned, steps, mask, minimum_step = load_aligned_case(
            paths["init"], paths["phase1"], paths["phase2"]
        )
        metrics, target, rmsf = compute_window_metrics(
            aligned,
            steps,
            initial,
            minimum,
            mask,
            temporal_replicates=args.temporal_bootstrap_replicates,
            temporal_block_frames=args.temporal_block_frames,
            rng=rng,
        )
        graph = load_graph_input(
            paths["init"],
            vocabulary,
            design_id=design,
            axis_strides=axis_strides,
        )
        graph = GraphExample(
            positions=torch.from_numpy(initial.astype(np.float32)),
            target=None,
            node_type=graph.node_type,
            node_scalar=graph.node_scalar,
            edge_index=graph.edge_index,
            edge_type=graph.edge_type,
            edge_scalar=graph.edge_scalar,
            edge_kind=graph.edge_kind,
            particle_is_base=graph.particle_is_base,
            design_id=design,
            source=str(paths["init"]),
            input_step=0,
            target_step=minimum_step,
        )
        if not np.array_equal(graph.particle_is_base.numpy(), mask):
            raise ValueError(f"{key}: graph and trajectory base masks differ")
        example = TerminalExample(
            graph=graph,
            targets=TerminalTargets(
                mean_nm=torch.from_numpy(target),
                rmsf_nm=torch.from_numpy(rmsf),
                minimum_nm=torch.from_numpy(minimum.astype(np.float32)),
            ),
        )
        cache = staging / "graphs" / f"{int(source['selection_rank']):02d}_{design}.pt"
        save_terminal_cache(cache, example)
        native_sha = sha256(paths["init"])
        identity = str(source["canonical_json_sha256"])
        prepared.append(
            {
                "design_id": design,
                "seed": seed,
                "split": "train",
                "group_id": identity,
                "split_group_id": identity,
                "input_gsd_sha256": native_sha,
                "phase1_gsd_sha256": sha256(paths["phase1"]),
                "phase2_gsd_sha256": sha256(paths["phase2"]),
                "input_payload_sha256": source["file_sha256"],
                "canonical_json_sha256": identity,
                "family": source["family"],
                "lattice": source["expected_lattice"],
                "selection_rank": int(source["selection_rank"]),
                "drift_verdict": metrics["drift_verdict"],
                "cache": str(cache.relative_to(staging)),
                "cache_sha256": sha256(cache),
                "nodes": len(initial),
                "edges": int(graph.edge_index.shape[1]),
                "minimum_step": minimum_step,
                "input_gsd": str(paths["init"]),
                "phase1_gsd": str(paths["phase1"]),
                "phase2_gsd": str(paths["phase2"]),
            }
        )
        metrics_rows.append(
            {
                "selection_rank": int(source["selection_rank"]),
                "design_id": design,
                "seed": seed,
                "family": source["family"],
                "lattice": source["expected_lattice"],
                **metrics,
            }
        )
        print(
            f"GENERATED_PREP {index}/{len(passing)} {design} "
            f"lattice={source['expected_lattice']} verdict={metrics['drift_verdict']}",
            flush=True,
        )

    validate_dataset_records(prepared)
    outcome_counts = Counter(str(row["outcome"]) for row in inventory)
    lattice_counts = Counter(str(row["lattice"]) for row in prepared)
    family_counts = Counter(str(row["family"]) for row in prepared)
    verdict_counts = Counter(str(row["drift_verdict"]) for row in prepared)
    target_definition = {
        "kind": REFERENCE_TARGET_KIND,
        "phase2_budget_steps": 2_000_000,
        "frame_window": list(CANDIDATE_WINDOWS["final_third"]),
        "equilibrium_claim_supported": False,
    }
    dataset = {
        "schema": DATASET_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "campaign_root": str(campaign_root),
        "dispatch": str(dispatch_path),
        "dispatch_sha256": sha256(dispatch_path),
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": sha256(checkpoint_path),
        "vocabulary": "vocabulary.json",
        "axis_strides": list(axis_strides),
        "split_identity_fields": ["canonical_json_sha256"],
        "split_counts": {"train": len(prepared)},
        "records": prepared,
        "record_count": len(prepared),
        "unique_native_inputs": len(prepared),
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "lattice_counts": dict(sorted(lattice_counts.items())),
        "family_counts": dict(sorted(family_counts.items())),
        "drift_verdict_record_counts": dict(sorted(verdict_counts.items())),
        "target_definition": target_definition,
        "target_policy_contract": {
            "finite-horizon-all": (
                "D2 option 1; generated records use the current 2M final-third target"
            ),
            "selection_has_no_default": True,
        },
        "training_scope": {
            "all_records_are_training_only": True,
            "held_out_design_claim": False,
            "reference_designs_present": False,
        },
    }
    write_json(staging / "dataset.json", dataset)
    write_tsv(staging / "inventory.tsv", inventory)
    write_tsv(staging / "per_design.tsv", metrics_rows)
    write_json(
        staging / "preparation.json",
        {
            "schema": "origamisim.cg3b_generated_terminal_preparation/v1",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "arguments": {
                "campaign_root": str(args.campaign_root),
                "checkpoint": str(args.checkpoint),
                "out": str(args.out),
                "expected_records": args.expected_records,
                "temporal_bootstrap_replicates": (
                    args.temporal_bootstrap_replicates
                ),
                "temporal_block_frames": args.temporal_block_frames,
                "bootstrap_seed": args.bootstrap_seed,
            },
        },
    )
    staging.replace(out)
    print(
        f"GENERATED_PREP_DONE out={out} passing={len(prepared)} "
        f"failures={len(inventory) - len(prepared)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
