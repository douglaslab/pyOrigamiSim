from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

import gsd.hoomd

from model_sandbox.minimizer_surrogate.evaluate import main as evaluate_main
from model_sandbox.minimizer_surrogate.predict import main as predict_main
from model_sandbox.minimizer_surrogate.prepare_dataset import (
    REQUIRED_STDERR_POLICY,
    main as prepare_main,
)
from model_sandbox.minimizer_surrogate.select_benchmark import (
    main as select_main,
)
from model_sandbox.minimizer_surrogate.train import main as train_main


def _synthetic_campaign(
    root: Path,
    init_gsd: Path,
    phase1_gsd: Path,
) -> None:
    (root / "data").mkdir(parents=True)
    (root / "inputs").mkdir()
    fields = [
        "disposition",
        "design_id",
        "seed",
        "canonical_json_sha256",
        "input_file_sha256",
        "primary_repository",
        "primary_source_id",
    ]
    rows = []
    for index in range(6):
        design = f"toy-{index}"
        input_payload = json.dumps({"design": index}).encode("utf-8") + b"\n"
        input_sha256 = hashlib.sha256(input_payload).hexdigest()
        rows.append(
            {
                "disposition": "queued_h710",
                "design_id": design,
                "seed": "42",
                "canonical_json_sha256": f"{index + 1:064x}",
                "input_file_sha256": input_sha256,
                "primary_repository": f"fixture/family-{index}",
                "primary_source_id": "fixture",
            }
        )
        (root / "inputs" / f"{design}.json").write_bytes(input_payload)
        run = root / "runs" / f"{design}-seed42"
        init_snapshot = run / "h710" / "3_snapshots" / f"{design}_CG3B_init.gsd"
        trajectory = run / "h710" / "4_gsd" / f"{design}_phase_1.gsd"
        init_snapshot.parent.mkdir(parents=True)
        trajectory.parent.mkdir(parents=True)
        for source, destination in (
            (init_gsd, init_snapshot),
            (phase1_gsd, trajectory),
        ):
            with gsd.hoomd.open(str(source), mode="r") as source_frames:
                frames = [copy.deepcopy(frame) for frame in source_frames]
            for frame in frames:
                positions = frame.particles.position.copy()
                positions[4:, 1] += 0.01 * index
                frame.particles.position = positions
            with gsd.hoomd.open(str(destination), mode="w") as output_frames:
                output_frames.extend(frames)
        (run / "scientific_summary.json").write_text(
            json.dumps(
                {
                    "outcome": "pass",
                    "protocol": {"rb_executed_protocol": "skip"},
                    "phase1": {"valid": True},
                    "stderr": {"policy": REQUIRED_STDERR_POLICY},
                }
            ),
            encoding="utf-8",
        )
    rows.append(
        {
            "disposition": "prior_h710_pass",
            "design_id": "prior-compact-only",
            "seed": "42",
            "canonical_json_sha256": f"{99:064x}",
            "input_file_sha256": f"{100:064x}",
            "primary_repository": "fixture/prior",
            "primary_source_id": "fixture",
        }
    )
    with (root / "data" / "all_sources_manifest.tsv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)


def test_synthetic_prepare_train_evaluate_predict_pipeline(
    monkeypatch,
    init_gsd: Path,
    phase1_gsd: Path,
    tmp_path: Path,
) -> None:
    campaign = tmp_path / "campaign"
    _synthetic_campaign(campaign, init_gsd, phase1_gsd)
    dataset = tmp_path / "dataset"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_dataset",
            "--campaign-root",
            str(campaign),
            "--out",
            str(dataset),
            "--axis-strides",
            "2",
            "--allow-local-test",
        ],
    )
    assert prepare_main() == 0
    dataset_manifest = json.loads(
        (dataset / "dataset.json").read_text(encoding="utf-8")
    )
    assert dataset_manifest["campaign_complete"] is True
    assert dataset_manifest["interim_dataset"] is False
    assert len(dataset_manifest["records"]) == 6

    training = tmp_path / "training"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--dataset",
            str(dataset / "dataset.json"),
            "--out",
            str(training),
            "--epochs",
            "1",
            "--patience",
            "1",
            "--hidden-dim",
            "8",
            "--edge-dim",
            "4",
            "--layers",
            "1",
            "--gradient-accumulation",
            "1",
            "--device",
            "cpu",
            "--no-amp",
            "--no-rotate",
            "--allow-local-test",
        ],
    )
    assert train_main() == 0
    assert (training / "best.pt").is_file()

    evaluation = tmp_path / "evaluation"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--dataset",
            str(dataset / "dataset.json"),
            "--checkpoint",
            str(training / "best.pt"),
            "--out",
            str(evaluation),
            "--device",
            "cpu",
            "--timing-repeats",
            "1",
            "--bootstrap-samples",
            "100",
            "--allow-local-test",
        ],
    )
    assert evaluate_main() == 0
    assert (evaluation / "summary.json").is_file()

    panel = tmp_path / "panel.tsv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "select_benchmark",
            "--dataset",
            str(dataset / "dataset.json"),
            "--out",
            str(panel),
            "--designs",
            "2",
        ],
    )
    assert select_main() == 0

    prediction = tmp_path / "prediction.gsd"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict",
            "--checkpoint",
            str(training / "best.pt"),
            "--input",
            str(init_gsd),
            "--out",
            str(prediction),
            "--device",
            "cpu",
            "--allow-local-test",
        ],
    )
    assert predict_main() == 0
    assert prediction.is_file()
    assert prediction.with_suffix(".json").is_file()

    (campaign / "runs" / "toy-5-seed42" / "scientific_summary.json").unlink()
    interim_dataset = tmp_path / "interim-dataset"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_dataset",
            "--campaign-root",
            str(campaign),
            "--out",
            str(interim_dataset),
            "--axis-strides",
            "2",
            "--allow-incomplete-campaign",
            "--allow-local-test",
        ],
    )
    assert prepare_main() == 0
    interim_manifest = json.loads(
        (interim_dataset / "dataset.json").read_text(encoding="utf-8")
    )
    assert interim_manifest["campaign_complete"] is False
    assert interim_manifest["interim_dataset"] is True
    assert interim_manifest["unfinished_queued_cases"] == 1
