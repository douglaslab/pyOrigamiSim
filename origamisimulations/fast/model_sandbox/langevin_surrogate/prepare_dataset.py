#!/usr/bin/env python3
"""Bind canonical graph inputs and phase-1 minima to an M2 target corpus."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

import gsd.hoomd
import numpy as np
import torch

from model_sandbox.minimizer_surrogate.data import (
    GraphExample,
    load_graph_input,
    load_vocabulary,
    save_vocabulary,
    sha256,
)
from model_sandbox.minimizer_surrogate.runtime import require_scheduler

from .coordinates import TopologyUnwrapper, align_to_reference, rmsd
from .data import (
    DATASET_SCHEMA,
    FINITE_HORIZON_TARGET,
    TerminalExample,
    save_terminal_cache,
    validate_dataset_records,
)
from .m2_audit import base_mask, case_paths, topology_equal
from .model import TerminalTargets


PHASE1_DATASET_SCHEMA = "origamisim.cg3b_minimizer_surrogate_dataset/v2"
M2_SCHEMA = "origamisim.cg3b_phase2_m2_audit/v3"


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return value


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _index(
    rows: list[dict[str, Any]] | list[dict[str, str]],
    *,
    label: str,
) -> dict[tuple[str, int], dict[str, Any]]:
    output: dict[tuple[str, int], dict[str, Any]] = {}
    for source in rows:
        row = dict(source)
        key = (str(row.get("design_id", "")), int(row.get("seed", -1)))
        if not key[0] or key[1] < 0 or key in output:
            raise ValueError(f"{label} has duplicate or invalid key {key}")
        output[key] = row
    return output


def _canonical_input_and_minimum(
    init_path: Path,
    phase1_path: Path,
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, int]:
    with gsd.hoomd.open(str(init_path), mode="r") as trajectory:
        if len(trajectory) != 1:
            raise ValueError(f"{init_path} must contain exactly one frame")
        init_frame = trajectory[0]
    if int(init_frame.configuration.step) != 0:
        raise ValueError(f"{init_path} is not frame 0")
    unwrapper = TopologyUnwrapper.from_frame(init_frame)
    initial = unwrapper.unwrap(init_frame)
    mask = base_mask(init_frame)

    with gsd.hoomd.open(str(phase1_path), mode="r") as trajectory:
        if len(trajectory) < 1:
            raise ValueError(f"{phase1_path} contains no frames")
        phase1_frame = trajectory[-1]
    if not topology_equal(init_frame, phase1_frame):
        raise ValueError(f"{phase1_path} changes topology from frame 0")
    minimum = align_to_reference(
        initial,
        unwrapper.unwrap(phase1_frame, reference=initial),
    )
    return init_frame, initial, minimum, mask, int(phase1_frame.configuration.step)


def _load_target(
    path: Path,
    *,
    nodes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as value:
        required = {
            "mean_nm",
            "rmsf_nm",
            "base_mask",
            "phase2_steps",
            "window_start",
            "window_stop",
        }
        if set(value.files) != required:
            raise ValueError(f"{path} has unexpected target fields: {value.files}")
        mean_nm = np.asarray(value["mean_nm"], dtype=np.float32)
        rmsf_nm = np.asarray(value["rmsf_nm"], dtype=np.float32)
        mask = np.asarray(value["base_mask"], dtype=np.bool_)
        steps = np.asarray(value["phase2_steps"], dtype=np.int64)
        if int(value["window_start"]) != 134 or int(value["window_stop"]) != 201:
            raise ValueError(f"{path} does not carry the canonical final-third window")
    if mean_nm.shape != (nodes, 3) or rmsf_nm.shape != (nodes,):
        raise ValueError(f"{path} target shape differs from its native input")
    if mask.shape != (nodes,) or not mask.any():
        raise ValueError(f"{path} has an invalid base mask")
    if steps.shape != (201,) or int(steps[-1] - steps[0]) > 2_000_000:
        raise ValueError(f"{path} has an invalid phase-2 step vector")
    if not np.isfinite(mean_nm).all() or not np.isfinite(rmsf_nm).all():
        raise ValueError(f"{path} contains non-finite targets")
    if np.any(rmsf_nm < 0):
        raise ValueError(f"{path} contains a negative RMSF target")
    return mean_nm, rmsf_nm, mask


def _close(observed: float, expected: str, *, label: str) -> None:
    if not np.isclose(observed, float(expected), atol=2e-5, rtol=2e-5):
        raise ValueError(
            f"canonical target check failed for {label}: {observed} != {expected}"
        )


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--phase1-dataset", required=True, type=Path)
    value.add_argument("--m2-root", required=True, type=Path)
    value.add_argument("--campaign-root", required=True, type=Path)
    value.add_argument("--out", required=True, type=Path)
    value.add_argument("--expected-records", type=int, default=207)
    value.add_argument("--allow-local-test", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require_scheduler(allow_local_test=args.allow_local_test)
    phase1_path = args.phase1_dataset.resolve()
    m2_root = args.m2_root.resolve()
    campaign_root = args.campaign_root.resolve()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"refusing existing output root: {out}")
    for path in (phase1_path, m2_root / "summary.json", m2_root / "target_manifest.tsv"):
        if not path.is_file():
            raise SystemExit(f"required input is missing: {path}")

    phase1 = read_json(phase1_path)
    if phase1.get("schema") != PHASE1_DATASET_SCHEMA:
        raise SystemExit("unsupported phase-1 dataset schema")
    phase1_records = phase1.get("records")
    if not isinstance(phase1_records, list) or len(phase1_records) != args.expected_records:
        raise SystemExit(
            f"phase-1 dataset has {len(phase1_records or [])} records; "
            f"expected {args.expected_records}"
        )
    m2_summary = read_json(m2_root / "summary.json")
    if m2_summary.get("schema") != M2_SCHEMA:
        raise SystemExit("unsupported M2 summary schema")
    target_definition = m2_summary.get("target_definition")
    if not isinstance(target_definition, dict):
        raise SystemExit("M2 summary has no target definition")
    if target_definition.get("kind") != FINITE_HORIZON_TARGET:
        raise SystemExit(
            "this preparation run expected the measured finite-horizon M2 target"
        )
    provenance = read_json(m2_root / "provenance.json")
    if provenance.get("phase1_dataset_sha256") != sha256(phase1_path):
        raise SystemExit("M2 provenance was bound to a different phase-1 dataset")

    target_rows = [
        row
        for row in read_tsv(m2_root / "target_manifest.tsv")
        if row["cohort"] == "primary"
    ]
    metric_rows = [
        row
        for row in read_tsv(m2_root / "per_record.tsv")
        if row["cohort"] == "primary"
    ]
    if len(target_rows) != args.expected_records or len(metric_rows) != args.expected_records:
        raise SystemExit("M2 primary record count differs from the phase-1 corpus")
    phase1_by_key = _index(phase1_records, label="phase-1 dataset")
    target_by_key = _index(target_rows, label="M2 target manifest")
    metric_by_key = _index(metric_rows, label="M2 metric table")
    if set(phase1_by_key) != set(target_by_key) or set(phase1_by_key) != set(metric_by_key):
        raise SystemExit("phase-1 and M2 design/seed identities do not match")

    job_id = os.environ.get("SLURM_JOB_ID", "local-test")
    staging = out.parent / f".{out.name}.tmp-{job_id}"
    if staging.exists():
        raise SystemExit(f"refusing existing staging root: {staging}")
    (staging / "graphs").mkdir(parents=True)
    vocabulary_path = phase1_path.parent / str(phase1["vocabulary"])
    vocabulary = load_vocabulary(vocabulary_path)
    save_vocabulary(staging / "vocabulary.json", vocabulary)

    prepared: list[dict[str, object]] = []
    for index, source in enumerate(phase1_records, start=1):
        key = (str(source["design_id"]), int(source["seed"]))
        design, seed = key
        target_row = target_by_key[key]
        metrics = metric_by_key[key]
        for field in ("split", "input_gsd_sha256", "phase1_gsd_sha256"):
            if str(source[field]) != str(target_row[field]):
                raise ValueError(f"{key}: M2 and phase-1 {field} differ")
        paths = case_paths(campaign_root, design, seed)
        for path in (paths["init"], paths["phase1"]):
            if not path.is_file():
                raise ValueError(f"{key}: native trajectory is missing: {path}")
        if sha256(paths["init"]) != str(source["input_gsd_sha256"]):
            raise ValueError(f"{key}: native input hash changed")
        if sha256(paths["phase1"]) != str(source["phase1_gsd_sha256"]):
            raise ValueError(f"{key}: phase-1 hash changed")

        init_frame, initial, minimum, mask, minimum_step = (
            _canonical_input_and_minimum(paths["init"], paths["phase1"])
        )
        target_path = m2_root / str(target_row["target_cache"])
        if not target_path.is_file() or sha256(target_path) != str(
            target_row["target_cache_sha256"]
        ):
            raise ValueError(f"{key}: M2 target is missing or changed")
        mean_nm, rmsf_nm, target_mask = _load_target(
            target_path, nodes=len(initial)
        )
        if not np.array_equal(mask, target_mask):
            raise ValueError(f"{key}: M2 base mask differs from native topology")
        _close(rmsd(initial, mean_nm), metrics["init_to_target_rmsd_nm"], label=f"{key} init")
        _close(rmsd(minimum, mean_nm), metrics["phase1_to_target_rmsd_nm"], label=f"{key} minimum")

        graph = load_graph_input(
            paths["init"],
            vocabulary,
            design_id=design,
            axis_strides=tuple(int(value) for value in phase1["axis_strides"]),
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
            raise ValueError(f"{key}: graph and M2 base masks differ")
        example = TerminalExample(
            graph=graph,
            targets=TerminalTargets(
                mean_nm=torch.from_numpy(mean_nm),
                rmsf_nm=torch.from_numpy(rmsf_nm),
                minimum_nm=torch.from_numpy(minimum.astype(np.float32)),
            ),
        )
        cache_path = staging / "graphs" / f"{target_path.stem}.pt"
        save_terminal_cache(cache_path, example)
        prepared.append(
            {
                **source,
                "input_gsd": str(paths["init"]),
                "phase1_gsd": str(paths["phase1"]),
                "phase2_gsd_sha256": target_row["phase2_gsd_sha256"],
                "target_cache_source": str(target_path),
                "target_cache_sha256": target_row["target_cache_sha256"],
                "drift_verdict": target_row["drift_verdict"],
                "cache": str(cache_path.relative_to(staging)),
                "cache_sha256": sha256(cache_path),
                "nodes": len(initial),
                "edges": int(graph.edge_index.shape[1]),
                "minimum_step": minimum_step,
            }
        )
        print(
            f"TERMINAL_PREP {index}/{len(phase1_records)} {design} "
            f"split={source['split']} verdict={target_row['drift_verdict']}",
            flush=True,
        )

    validate_dataset_records(prepared)
    split_counts = Counter(str(row["split"]) for row in prepared)
    verdict_counts = Counter(str(row["drift_verdict"]) for row in prepared)
    unique_verdicts: dict[str, str] = {}
    for row in prepared:
        identity = str(row["input_gsd_sha256"])
        verdict = str(row["drift_verdict"])
        prior = unique_verdicts.get(identity)
        if prior == "persistent_drift" or verdict == prior:
            continue
        if verdict == "persistent_drift" or prior is None:
            unique_verdicts[identity] = verdict
        elif prior != verdict:
            unique_verdicts[identity] = "mixed_inconclusive"
    unique_counts = Counter(unique_verdicts.values())
    manifest = {
        "schema": DATASET_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "phase1_dataset": str(phase1_path),
        "phase1_dataset_sha256": sha256(phase1_path),
        "m2_root": str(m2_root),
        "m2_summary_sha256": sha256(m2_root / "summary.json"),
        "m2_target_manifest_sha256": sha256(m2_root / "target_manifest.tsv"),
        "campaign_root": str(campaign_root),
        "vocabulary": "vocabulary.json",
        "axis_strides": phase1["axis_strides"],
        "split_identity_fields": phase1["split_identity_fields"],
        "split_counts": dict(sorted(split_counts.items())),
        "records": prepared,
        "record_count": len(prepared),
        "unique_native_inputs": len(unique_verdicts),
        "drift_verdict_record_counts": dict(sorted(verdict_counts.items())),
        "drift_verdict_unique_input_counts": dict(sorted(unique_counts.items())),
        "target_definition": target_definition,
        "target_policy_contract": {
            "finite-horizon-all": "D2 option 1; all records from the current 2M finite-horizon target",
            "equilibrated-all": "D2 option 2; rejected for this dataset until replacement M2 targets support equilibrium",
            "diffusion-compatible-only": "D2 option 3; only records classified diffusion-compatible by M2",
            "selection_has_no_default": True,
        },
    }
    write_json(staging / "dataset.json", manifest)
    write_json(
        staging / "preparation.json",
        {
            "schema": "origamisim.cg3b_terminal_surrogate_preparation/v1",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "arguments": {
                "phase1_dataset": str(args.phase1_dataset),
                "m2_root": str(args.m2_root),
                "campaign_root": str(args.campaign_root),
                "out": str(args.out),
                "expected_records": args.expected_records,
            },
        },
    )
    staging.replace(out)
    print(f"TERMINAL_PREP_DONE {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
