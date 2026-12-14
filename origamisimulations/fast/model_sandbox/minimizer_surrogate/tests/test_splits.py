from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import pytest

from model_sandbox.minimizer_surrogate.data import sha256
from model_sandbox.minimizer_surrogate.evaluate import collapse_by_native_input
from model_sandbox.minimizer_surrogate.prepare_dataset import (
    REQUIRED_STDERR_POLICY,
    SPLITS,
    assign_group_splits,
    discover_cases,
)
from model_sandbox.minimizer_surrogate.select_benchmark import (
    select_evenly,
    unique_input_representatives,
)
from model_sandbox.minimizer_surrogate.train import (
    assert_no_group_leakage,
    identity_weighted_mean,
)


def test_grouped_split_is_reproducible_and_leak_free() -> None:
    records = [
        {"design_id": f"{group}-{index}", "group_id": group}
        for group, count in (
            ("family-a", 8),
            ("family-b", 5),
            ("family-c", 4),
            ("family-d", 3),
            ("family-e", 2),
            ("family-f", 1),
        )
        for index in range(count)
    ]
    assign_group_splits(
        records,
        seed=17,
        train_fraction=0.7,
        validation_fraction=0.15,
    )
    assert_no_group_leakage(records)
    counts = Counter(row["split"] for row in records)
    assert set(counts) == set(SPLITS)

    repeated = [
        {"design_id": row["design_id"], "group_id": row["group_id"]} for row in records
    ]
    assign_group_splits(
        repeated,
        seed=17,
        train_fraction=0.7,
        validation_fraction=0.15,
    )
    assert {row["design_id"]: row["split"] for row in records} == {
        row["design_id"]: row["split"] for row in repeated
    }


def test_leakage_assertion_rejects_cross_split_family() -> None:
    with pytest.raises(ValueError, match="appears in both"):
        assert_no_group_leakage(
            [
                {"group_id": "same-source", "split": "train"},
                {"group_id": "same-source", "split": "test"},
            ]
        )


def test_exact_duplicate_inputs_link_independent_sources() -> None:
    records = [
        {
            "design_id": f"design-{index}",
            "group_id": f"source-{index}",
            "input_gsd_sha256": "shared" if index < 2 else f"unique-{index}",
        }
        for index in range(6)
    ]
    assign_group_splits(
        records,
        seed=17,
        train_fraction=0.6,
        validation_fraction=0.2,
    )
    assert records[0]["split_group_id"] == records[1]["split_group_id"]
    assert records[0]["split"] == records[1]["split"]
    assert_no_group_leakage(records)


def test_leakage_assertion_rejects_cross_split_identity() -> None:
    with pytest.raises(ValueError, match="input_gsd_sha256"):
        assert_no_group_leakage(
            [
                {
                    "group_id": "source-a",
                    "input_gsd_sha256": "same-input",
                    "split": "validation",
                },
                {
                    "group_id": "source-b",
                    "input_gsd_sha256": "same-input",
                    "split": "test",
                },
            ]
        )


def test_discovery_filters_multidomain_before_requiring_gsd(
    tmp_path: Path,
) -> None:
    campaign = tmp_path / "campaign"
    (campaign / "data").mkdir(parents=True)
    (campaign / "inputs").mkdir()
    design = "multidomain-pass"
    input_json = campaign / "inputs" / f"{design}.json"
    input_json.write_text("{}\n", encoding="utf-8")
    input_digest = sha256(input_json)
    (campaign / "data" / "all_sources_manifest.tsv").write_text(
        "\t".join(
            (
                "design_id",
                "seed",
                "disposition",
                "primary_repository",
                "primary_source_id",
                "canonical_json_sha256",
                "input_file_sha256",
            )
        )
        + "\n"
        + "\t".join(
            (
                design,
                "42",
                "queued_h710",
                "example/repository",
                "",
                "canonical-digest",
                input_digest,
            )
        )
        + "\n",
        encoding="utf-8",
    )
    run = campaign / "runs" / f"{design}-seed42"
    run.mkdir(parents=True)
    (run / "scientific_summary.json").write_text(
        json.dumps(
            {
                "outcome": "pass",
                "protocol": {"rb_executed_protocol": "single"},
                "provenance": {"input_sha256": input_digest},
                "stderr": {"policy": REQUIRED_STDERR_POLICY},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    eligible, inventory = discover_cases(campaign, include_multidomain=False)
    assert eligible == []
    assert inventory[0]["reason"] == "multidomain"

    eligible, inventory = discover_cases(campaign, include_multidomain=True)
    assert eligible == []
    assert inventory[0]["reason"] == "passing_init_missing"

    summary_path = run / "scientific_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["stderr"]["policy"] = "superseded-policy"
    summary_path.write_text(json.dumps(summary) + "\n", encoding="utf-8")
    eligible, inventory = discover_cases(campaign, include_multidomain=False)
    assert eligible == []
    assert inventory[0]["reason"] == "summary_stderr_policy_unfinalized"


def test_size_panel_spans_smallest_and_largest_designs() -> None:
    records = [
        {"design_id": f"d{nodes}", "nodes": nodes} for nodes in range(10, 110, 10)
    ]
    selected = select_evenly(records, 4)
    assert selected[0]["nodes"] == 10
    assert selected[-1]["nodes"] == 100
    assert len(selected) == 4


def test_duplicate_native_inputs_are_one_evaluation_and_panel_unit() -> None:
    records = [
        {
            "design_id": "copy-b",
            "group_id": "source-b",
            "input_gsd_sha256": "same",
            "nodes": 20,
        },
        {
            "design_id": "copy-a",
            "group_id": "source-a",
            "input_gsd_sha256": "same",
            "nodes": 20,
        },
        {
            "design_id": "unique",
            "group_id": "source-c",
            "input_gsd_sha256": "different",
            "nodes": 30,
        },
    ]
    representatives = unique_input_representatives(records)
    assert [row["design_id"] for row in representatives] == ["copy-a", "unique"]
    assert identity_weighted_mean([1.0, 3.0, 10.0], records) == 6.0
    rows = [
        {**record, "metric": value}
        for record, value in zip(records, (1.0, 3.0, 10.0), strict=True)
    ]
    collapsed = collapse_by_native_input(rows, ("metric",))
    assert [row["metric"] for row in collapsed] == [10.0, 2.0]
