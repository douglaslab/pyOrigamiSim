#!/usr/bin/env python3
"""Select a size-stratified held-out panel for paired minimization timing."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from .train import assert_no_group_leakage, read_dataset


def select_evenly(
    records: list[dict[str, object]], count: int
) -> list[dict[str, object]]:
    ordered = sorted(records, key=lambda row: (int(row["nodes"]), row["design_id"]))
    if count >= len(ordered):
        return ordered
    indices = {
        round(index * (len(ordered) - 1) / (count - 1)) for index in range(count)
    }
    if len(indices) != count:
        raise ValueError("size-stratified selection produced duplicate indices")
    return [ordered[index] for index in sorted(indices)]


def unique_input_representatives(
    records: list[dict[str, object]],
) -> list[dict[str, object]]:
    representatives: dict[str, dict[str, object]] = {}
    for record in sorted(records, key=lambda row: str(row["design_id"])):
        identity = str(record.get("input_gsd_sha256") or record["design_id"])
        representatives.setdefault(identity, record)
    return list(representatives.values())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--designs", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.designs < 2:
        raise SystemExit("--designs must be at least 2")
    dataset_path = args.dataset.resolve()
    dataset = read_dataset(dataset_path)
    records = dataset["records"]
    assert_no_group_leakage(records)
    test = [row for row in records if row["split"] == "test"]
    if not test:
        raise SystemExit("dataset has no held-out test designs")
    unique_test = unique_input_representatives(test)
    selected = select_evenly(unique_test, min(args.designs, len(unique_test)))
    fields = [
        "design_id",
        "seed",
        "group_id",
        "nodes",
        "edges",
        "cache",
        "input_json",
        "input_gsd",
        "input_gsd_sha256",
        "phase1_gsd",
        "phase1_gsd_sha256",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(selected)
    os.replace(temporary, args.out)
    print(
        json.dumps(
            {
                "selected": len(selected),
                "test_available": len(test),
                "unique_native_inputs_available": len(unique_test),
                "duplicate_records_excluded": len(test) - len(unique_test),
                "minimum_nodes": min(int(row["nodes"]) for row in selected),
                "maximum_nodes": max(int(row["nodes"]) for row in selected),
                "source_groups": len({row["group_id"] for row in selected}),
                "out": str(args.out),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
