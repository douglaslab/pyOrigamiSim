#!/usr/bin/env python3
"""Build a leakage-aware cache from completed native CG3B phase-1 runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Iterable

import gsd.hoomd

from .data import (
    Vocabulary,
    labels_in_frame,
    load_graph_pair,
    save_graph_cache,
    save_vocabulary,
    sha256,
)
from .runtime import require_scheduler


SPLITS = ("train", "validation", "test")
REQUIRED_STDERR_POLICY = "singularity_nv_warning_with_gpu_evidence/v1"
SPLIT_IDENTITY_FIELDS = (
    "canonical_json_sha256",
    "input_file_sha256",
    "input_gsd_sha256",
    "phase1_gsd_sha256",
)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return value


def source_group(row: dict[str, str]) -> str:
    repository = row.get("primary_repository", "").strip()
    source = row.get("primary_source_id", "").strip()
    if repository:
        return f"repository:{repository}"
    if source:
        return f"source:{source}"
    return f"design:{row['design_id']}"


def discover_cases(
    campaign_root: Path,
    *,
    include_multidomain: bool,
    required_stderr_policy: str | None = REQUIRED_STDERR_POLICY,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    manifest = campaign_root / "data" / "all_sources_manifest.tsv"
    if not manifest.is_file():
        raise FileNotFoundError(f"campaign manifest is missing: {manifest}")
    eligible: list[dict[str, object]] = []
    inventory: list[dict[str, object]] = []
    for row in read_tsv(manifest):
        design = row["design_id"]
        seed = int(row["seed"])
        run = campaign_root / "runs" / f"{design}-seed{seed}"
        summary_path = run / "scientific_summary.json"
        gsd_path = run / "h710" / "4_gsd" / f"{design}_phase_1.gsd"
        input_gsd = run / "h710" / "3_snapshots" / f"{design}_CG3B_init.gsd"
        input_json = campaign_root / "inputs" / f"{design}.json"
        record: dict[str, object] = {
            "design_id": design,
            "seed": seed,
            "disposition": row["disposition"],
            "group_id": source_group(row),
            "canonical_json_sha256": row["canonical_json_sha256"],
            "input_file_sha256": row["input_file_sha256"],
            "input_gsd": str(input_gsd),
            "phase1_gsd": str(gsd_path),
            "input_json": str(input_json),
            "summary": str(summary_path),
            "eligible": False,
            "reason": "",
        }
        if row["disposition"] == "prior_h710_pass":
            # These corpus rows are represented only by committed compact
            # reductions, not by the native phase-1 GSD needed for supervision.
            record["reason"] = "prior_phase1_unavailable"
        elif not input_json.is_file():
            record["reason"] = "input_missing"
        elif sha256(input_json) != row["input_file_sha256"]:
            record["reason"] = "input_sha256_mismatch"
        elif not summary_path.is_file():
            record["reason"] = "summary_missing"
        else:
            summary = read_json(summary_path)
            protocol = summary.get("protocol") or {}
            provenance = summary.get("provenance") or {}
            stderr = summary.get("stderr") or {}
            if (
                provenance.get("input_sha256") is not None
                and provenance.get("input_sha256") != row["input_file_sha256"]
            ):
                record["reason"] = "summary_input_sha256_mismatch"
            elif (
                required_stderr_policy is not None
                and stderr.get("policy") != required_stderr_policy
            ):
                record["reason"] = "summary_stderr_policy_unfinalized"
            elif summary.get("outcome") != "pass":
                record["reason"] = f"outcome:{summary.get('outcome')}"
            elif (
                not include_multidomain
                and protocol.get("rb_executed_protocol") != "skip"
            ):
                # A trajectory outside the requested scientific scope does
                # not need to be mirrored merely to prove that it is excluded.
                record["reason"] = "multidomain"
            elif not input_gsd.is_file():
                record["reason"] = "passing_init_missing"
            elif not gsd_path.is_file():
                record["reason"] = "passing_phase1_missing"
            else:
                phase1 = summary.get("phase1") or {}
                if phase1.get("valid") is False:
                    record["reason"] = "phase1_invalid"
                else:
                    input_gsd_sha256 = sha256(input_gsd)
                    phase1_gsd_sha256 = sha256(gsd_path)
                    record["eligible"] = True
                    record["reason"] = "eligible"
                    record["rb_executed_protocol"] = protocol.get(
                        "rb_executed_protocol"
                    )
                    record["phase1_summary_sha256"] = phase1.get("sha256")
                    record["input_gsd_sha256"] = input_gsd_sha256
                    record["phase1_gsd_sha256"] = phase1_gsd_sha256
                    eligible.append(record)
        inventory.append(record)
    return eligible, inventory


def assign_group_splits(
    records: list[dict[str, object]],
    *,
    seed: int,
    train_fraction: float,
    validation_fraction: float,
) -> None:
    test_fraction = 1.0 - train_fraction - validation_fraction
    fractions = {
        "train": train_fraction,
        "validation": validation_fraction,
        "test": test_fraction,
    }
    if any(value <= 0 for value in fractions.values()):
        raise ValueError("all split fractions must be positive")

    source_groups = {str(record["group_id"]) for record in records}
    parent = {group: group for group in source_groups}

    def find(group: str) -> str:
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        first, second = sorted((left_root, right_root))
        parent[second] = first

    identity_owner: dict[tuple[str, str], str] = {}
    for record in records:
        group = str(record["group_id"])
        for field in SPLIT_IDENTITY_FIELDS:
            value = str(record.get(field) or "")
            if not value:
                continue
            key = (field, value)
            owner = identity_owner.setdefault(key, group)
            union(group, owner)

    component_members: dict[str, list[str]] = {}
    for group in sorted(source_groups):
        component_members.setdefault(find(group), []).append(group)
    component_ids = {
        root: (
            members[0]
            if len(members) == 1
            else "linked:"
            + hashlib.sha256("\n".join(members).encode("utf-8")).hexdigest()[:16]
        )
        for root, members in component_members.items()
    }
    groups: dict[str, list[dict[str, object]]] = {}
    for record in records:
        split_group = component_ids[find(str(record["group_id"]))]
        record["split_group_id"] = split_group
        groups.setdefault(split_group, []).append(record)
    if len(groups) < 3:
        raise ValueError("at least three independent split groups are required")

    def tie_break(group_id: str) -> str:
        payload = f"{seed}:{group_id}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    ordered = sorted(
        groups.items(),
        key=lambda item: (-len(item[1]), tie_break(item[0])),
    )
    targets = {split: fractions[split] * len(records) for split in SPLITS}
    counts = {split: 0 for split in SPLITS}
    assignments: dict[str, str] = {}
    for group_id, members in ordered:
        # Put the next source family in the split with the largest remaining
        # design-level deficit. Hash order resolves exact ties reproducibly.
        deficits = {split: targets[split] - counts[split] for split in SPLITS}
        split = max(
            SPLITS,
            key=lambda name: (
                deficits[name],
                hashlib.sha256(f"{seed}:{group_id}:{name}".encode("utf-8")).hexdigest(),
            ),
        )
        assignments[group_id] = split
        counts[split] += len(members)

    if any(counts[split] == 0 for split in SPLITS):
        raise ValueError(f"group split left an empty partition: {counts}")
    for record in records:
        record["split"] = assignments[str(record["split_group_id"])]


def build_vocabulary(
    records: Iterable[dict[str, object]],
    *,
    axis_strides: tuple[int, ...],
) -> Vocabulary:
    node_labels: set[str] = set()
    edge_labels: set[str] = set()
    count = 0
    for record in records:
        if record["split"] != "train":
            continue
        with gsd.hoomd.open(str(record["input_gsd"]), mode="r") as trajectory:
            if len(trajectory) < 1:
                raise ValueError(f"{record['input_gsd']} contains no frames")
            nodes, edges = labels_in_frame(trajectory[0], axis_strides=axis_strides)
        node_labels.update(nodes)
        edge_labels.update(edges)
        count += 1
    if count == 0:
        raise ValueError("training split contains no trajectories")
    return Vocabulary.from_labels(node_labels, edge_labels)


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_inventory(path: Path, records: list[dict[str, object]]) -> None:
    fields = [
        "design_id",
        "seed",
        "disposition",
        "group_id",
        "canonical_json_sha256",
        "input_file_sha256",
        "input_gsd",
        "phase1_gsd",
        "input_json",
        "summary",
        "eligible",
        "reason",
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)
    os.replace(temporary, path)


def parse_axis_strides(value: str) -> tuple[int, ...]:
    strides = tuple(sorted({int(part) for part in value.split(",") if part}))
    if any(stride <= 1 for stride in strides):
        raise argparse.ArgumentTypeError("axis strides must be greater than 1")
    return strides


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument(
        "--axis-strides",
        type=parse_axis_strides,
        default=(2, 4, 8, 16),
        help="comma-separated helix-axis graph skip distances",
    )
    parser.add_argument(
        "--include-multidomain",
        action="store_true",
        help="include runs whose rigid-body stage did not resolve to skip",
    )
    parser.add_argument(
        "--allow-incomplete-campaign",
        action="store_true",
        help="prepare from the currently finished subset instead of requiring every queued case",
    )
    parser.add_argument(
        "--required-stderr-policy",
        default=REQUIRED_STDERR_POLICY,
        help="finalizer stderr policy required before a summary is authoritative",
    )
    parser.add_argument(
        "--allow-local-test",
        action="store_true",
        help="allow only a narrowly scoped local fixture/schema run",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_scheduler(allow_local_test=args.allow_local_test)
    campaign_root = args.campaign_root.resolve()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "graphs"
    cache.mkdir()

    eligible, inventory = discover_cases(
        campaign_root,
        include_multidomain=args.include_multidomain,
        required_stderr_policy=args.required_stderr_policy or None,
    )
    provenance_errors = [
        row
        for row in inventory
        if row["reason"]
        in {
            "input_missing",
            "input_sha256_mismatch",
            "summary_input_sha256_mismatch",
            "passing_init_missing",
            "passing_phase1_missing",
        }
    ]
    if provenance_errors:
        raise SystemExit(
            f"campaign has {len(provenance_errors)} input/provenance errors; "
            "refusing to build a dataset"
        )
    unfinished = [
        row
        for row in inventory
        if row["disposition"] == "queued_h710"
        and row["reason"] in {"summary_missing", "summary_stderr_policy_unfinalized"}
    ]
    if unfinished and not args.allow_incomplete_campaign:
        raise SystemExit(
            f"campaign is incomplete: {len(unfinished)} queued cases lack an "
            "authoritative scientific summary; use --allow-incomplete-campaign "
            "only for an explicit interim experiment"
        )
    if not eligible:
        raise SystemExit("no completed eligible phase-1 trajectories found")
    assign_group_splits(
        eligible,
        seed=args.seed,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
    )
    vocabulary = build_vocabulary(eligible, axis_strides=args.axis_strides)
    save_vocabulary(out / "vocabulary.json", vocabulary)

    random.Random(args.seed).shuffle(eligible)
    prepared: list[dict[str, object]] = []
    for index, record in enumerate(eligible, start=1):
        design = str(record["design_id"])
        gsd_path = Path(str(record["phase1_gsd"]))
        example = load_graph_pair(
            gsd_path,
            vocabulary,
            input_path=Path(str(record["input_gsd"])),
            design_id=design,
            axis_strides=args.axis_strides,
        )
        cache_path = cache / f"{design}.pt"
        save_graph_cache(cache_path, example)
        source_digest = sha256(gsd_path)
        discovered_source_digest = str(record["phase1_gsd_sha256"])
        if discovered_source_digest != source_digest:
            raise ValueError(
                f"{design}: phase-1 GSD changed while preparing the dataset"
            )
        input_source_digest = sha256(Path(str(record["input_gsd"])))
        if str(record["input_gsd_sha256"]) != input_source_digest:
            raise ValueError(f"{design}: input GSD changed while preparing the dataset")
        summary_digest = record.get("phase1_summary_sha256")
        if summary_digest and summary_digest != source_digest:
            raise ValueError(
                f"{design}: finalizer phase-1 hash {summary_digest} "
                f"does not match {source_digest}"
            )
        prepared.append(
            {
                **record,
                "input_gsd_sha256": input_source_digest,
                "phase1_gsd_sha256": source_digest,
                "cache": str(cache_path.relative_to(out)),
                "nodes": int(example.positions.shape[0]),
                "edges": int(example.edge_index.shape[1]),
                "input_step": example.input_step,
                "target_step": example.target_step,
            }
        )
        print(
            f"[{index}/{len(eligible)}] {design}: "
            f"{example.positions.shape[0]} nodes, "
            f"{example.edge_index.shape[1]} directed edges, "
            f"split={record['split']}",
            flush=True,
        )

    split_counts = {
        split: sum(row["split"] == split for row in prepared) for split in SPLITS
    }
    group_counts = {
        split: len({row["group_id"] for row in prepared if row["split"] == split})
        for split in SPLITS
    }
    split_group_counts = {
        split: len({row["split_group_id"] for row in prepared if row["split"] == split})
        for split in SPLITS
    }
    manifest = {
        "schema": "origamisim.cg3b_minimizer_surrogate_dataset/v2",
        "campaign_root": str(campaign_root),
        "campaign_manifest_sha256": sha256(
            campaign_root / "data" / "all_sources_manifest.tsv"
        ),
        "seed": args.seed,
        "split_fractions": {
            "train": args.train_fraction,
            "validation": args.validation_fraction,
            "test": 1.0 - args.train_fraction - args.validation_fraction,
        },
        "split_counts": split_counts,
        "source_group_counts": group_counts,
        "split_group_counts": split_group_counts,
        "split_identity_fields": list(SPLIT_IDENTITY_FIELDS),
        "campaign_complete": len(unfinished) == 0,
        "unfinished_queued_cases": len(unfinished),
        "required_stderr_policy": args.required_stderr_policy or None,
        "interim_dataset": len(unfinished) != 0,
        "single_domain_only": not args.include_multidomain,
        "axis_strides": list(args.axis_strides),
        "vocabulary": "vocabulary.json",
        "records": prepared,
    }
    atomic_json(out / "dataset.json", manifest)
    write_inventory(out / "discovery.tsv", inventory)
    print(
        f"prepared {len(prepared)} examples: "
        + ", ".join(f"{key}={value}" for key, value in split_counts.items())
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
