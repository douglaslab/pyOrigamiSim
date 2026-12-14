from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import gsd.hoomd
import numpy as np

from model_sandbox.langevin_surrogate.coordinates import rmsd
from model_sandbox.langevin_surrogate.data import FINITE_HORIZON_TARGET
from model_sandbox.langevin_surrogate.evaluate import main as evaluate_main
from model_sandbox.langevin_surrogate.prepare_dataset import (
    _canonical_input_and_minimum,
    main as prepare_main,
)
from model_sandbox.langevin_surrogate.train import main as train_main
from model_sandbox.minimizer_surrogate.data import (
    Vocabulary,
    labels_in_frame,
    save_vocabulary,
    sha256,
)
from model_sandbox.minimizer_surrogate.prepare_dataset import SPLIT_IDENTITY_FIELDS


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def copy_gsd(source: Path, destination: Path, offset: float) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with gsd.hoomd.open(str(source), mode="r") as trajectory:
        frames = [copy.deepcopy(frame) for frame in trajectory]
    for frame in frames:
        positions = np.asarray(frame.particles.position).copy()
        positions[:, 1] += offset
        frame.particles.position = positions
    with gsd.hoomd.open(str(destination), mode="w") as trajectory:
        trajectory.extend(frames)


def make_inputs(
    root: Path,
    init_gsd: Path,
    phase1_gsd: Path,
) -> tuple[Path, Path, Path]:
    campaign = root / "campaign"
    phase1_root = root / "phase1_dataset"
    m2_root = root / "m2"
    phase1_root.mkdir()
    (m2_root / "targets").mkdir(parents=True)

    with gsd.hoomd.open(str(init_gsd), mode="r") as trajectory:
        nodes, edges = labels_in_frame(trajectory[0], axis_strides=(2,))
    vocabulary = Vocabulary.from_labels(nodes, edges)
    save_vocabulary(phase1_root / "vocabulary.json", vocabulary)

    splits = ("train", "validation", "test")
    phase1_records: list[dict[str, object]] = []
    target_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    for index, split in enumerate(splits):
        design = f"terminal-toy-{index}"
        run = campaign / "runs" / f"{design}-seed42" / "h710"
        native_init = run / "3_snapshots" / f"{design}_CG3B_init.gsd"
        native_phase1 = run / "4_gsd" / f"{design}_phase_1.gsd"
        copy_gsd(init_gsd, native_init, 0.1 * index)
        copy_gsd(phase1_gsd, native_phase1, 0.1 * index)
        _, initial, minimum, mask, minimum_step = _canonical_input_and_minimum(
            native_init, native_phase1
        )
        mean_nm = minimum.copy()
        mean_nm[:, 2] += np.linspace(0.0, 0.15 + 0.01 * index, len(mean_nm))
        rmsf_nm = np.linspace(0.1, 0.2, len(mean_nm), dtype=np.float32)
        target_path = m2_root / "targets" / f"{design}-seed42.npz"
        with target_path.open("wb") as handle:
            np.savez_compressed(
                handle,
                mean_nm=mean_nm.astype(np.float32),
                rmsf_nm=rmsf_nm,
                base_mask=mask,
                phase2_steps=np.arange(201, dtype=np.int64) * 10_000,
                window_start=np.asarray(134, dtype=np.int64),
                window_stop=np.asarray(201, dtype=np.int64),
            )
        input_digest = sha256(native_init)
        phase1_digest = sha256(native_phase1)
        common = {
            "design_id": design,
            "seed": 42,
            "split": split,
            "group_id": f"group-{index}",
            "split_group_id": f"split-group-{index}",
            "canonical_json_sha256": f"{index + 1:064x}",
            "input_file_sha256": f"{index + 11:064x}",
            "input_gsd_sha256": input_digest,
            "phase1_gsd_sha256": phase1_digest,
        }
        phase1_records.append(
            common
            | {
                "cache": f"unused/{design}.pt",
                "input_gsd": str(native_init),
                "phase1_gsd": str(native_phase1),
                "nodes": len(initial),
            }
        )
        target_rows.append(
            {
                "design_id": design,
                "seed": 42,
                "cohort": "primary",
                "split": split,
                "input_gsd_sha256": input_digest,
                "phase1_gsd_sha256": phase1_digest,
                "phase2_gsd_sha256": f"{index + 21:064x}",
                "target_cache": str(target_path.relative_to(m2_root)),
                "target_cache_sha256": sha256(target_path),
                "drift_verdict": (
                    "diffusion_compatible" if index < 2 else "persistent_drift"
                ),
            }
        )
        metric_rows.append(
            {
                "design_id": design,
                "seed": 42,
                "cohort": "primary",
                "init_to_target_rmsd_nm": rmsd(initial, mean_nm),
                "phase1_to_target_rmsd_nm": rmsd(minimum, mean_nm),
            }
        )

    phase1_manifest = {
        "schema": "origamisim.cg3b_minimizer_surrogate_dataset/v2",
        "vocabulary": "vocabulary.json",
        "axis_strides": [2],
        "split_identity_fields": list(SPLIT_IDENTITY_FIELDS),
        "records": phase1_records,
    }
    phase1_path = phase1_root / "dataset.json"
    phase1_path.write_text(
        json.dumps(phase1_manifest, indent=2) + "\n", encoding="utf-8"
    )
    target_definition = {
        "kind": FINITE_HORIZON_TARGET,
        "frames": [134, 201],
        "phase2_budget_steps": 2_000_000,
        "equilibrium_claim_supported": False,
        "alignment_reference": "native_CG3B_init_frame_0",
    }
    (m2_root / "summary.json").write_text(
        json.dumps(
            {
                "schema": "origamisim.cg3b_phase2_m2_audit/v3",
                "target_definition": target_definition,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (m2_root / "provenance.json").write_text(
        json.dumps({"phase1_dataset_sha256": sha256(phase1_path)}) + "\n",
        encoding="utf-8",
    )
    write_tsv(m2_root / "target_manifest.tsv", target_rows)
    write_tsv(m2_root / "per_record.tsv", metric_rows)
    return campaign, phase1_path, m2_root


def test_prepare_train_evaluate_terminal_pipeline(
    init_gsd: Path,
    phase1_gsd: Path,
    tmp_path: Path,
) -> None:
    campaign, phase1_path, m2_root = make_inputs(
        tmp_path, init_gsd, phase1_gsd
    )
    dataset = tmp_path / "terminal_dataset"
    assert (
        prepare_main(
            [
                "--phase1-dataset",
                str(phase1_path),
                "--m2-root",
                str(m2_root),
                "--campaign-root",
                str(campaign),
                "--out",
                str(dataset),
                "--expected-records",
                "3",
                "--allow-local-test",
            ]
        )
        == 0
    )
    manifest = json.loads((dataset / "dataset.json").read_text(encoding="utf-8"))
    assert manifest["record_count"] == 3
    assert manifest["target_policy_contract"]["selection_has_no_default"] is True

    training = tmp_path / "terminal_training"
    assert (
        train_main(
            [
                "--dataset",
                str(dataset / "dataset.json"),
                "--out",
                str(training),
                "--architecture",
                "B",
                "--target-policy",
                "finite-horizon-all",
                "--epochs",
                "1",
                "--patience",
                "1",
                "--hidden-dim",
                "8",
                "--edge-dim",
                "4",
                "--trunk-layers",
                "1",
                "--gradient-accumulation",
                "1",
                "--device",
                "cpu",
                "--no-amp",
                "--no-rotate",
                "--allow-local-test",
            ]
        )
        == 0
    )
    assert (training / "best.pt").is_file()

    evaluation = tmp_path / "terminal_evaluation"
    assert (
        evaluate_main(
            [
                "--dataset",
                str(dataset / "dataset.json"),
                "--checkpoint",
                str(training / "best.pt"),
                "--out",
                str(evaluation),
                "--target-policy",
                "finite-horizon-all",
                "--device",
                "cpu",
                "--timing-repeats",
                "1",
                "--bootstrap-samples",
                "100",
                "--allow-local-test",
            ]
        )
        == 0
    )
    summary = json.loads((evaluation / "summary.json").read_text(encoding="utf-8"))
    assert summary["architecture"] == "B"
    assert summary["cryo_em"]["designs_scored"] == 0
    assert (evaluation / "per_record.csv").is_file()
