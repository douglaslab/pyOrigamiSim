from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import shutil
import sys

import gsd.hoomd
import numpy as np
import pytest
import torch

from model_sandbox.minimizer_surrogate.benchmark_minimization import (
    endpoint_metrics,
    ordered_arms,
    simulator_command,
)
from model_sandbox.minimizer_surrogate.checkpoint import (
    checkpoint_payload,
    load_checkpoint,
    save_checkpoint,
)
from model_sandbox.minimizer_surrogate.data import (
    Vocabulary,
    labels_in_frame,
    load_graph_pair,
)
from model_sandbox.minimizer_surrogate.model import (
    MinimizerSurrogate,
    SurrogateConfig,
)
from model_sandbox.minimizer_surrogate.predict import write_prediction
from model_sandbox.minimizer_surrogate.summarize_benchmark import (
    main as summarize_main,
)


def _graph_and_vocabulary(init_gsd: Path, phase1_gsd: Path, initial_frame):
    nodes, edges = labels_in_frame(initial_frame, axis_strides=(2,))
    vocabulary = Vocabulary.from_labels(nodes, edges)
    graph = load_graph_pair(
        phase1_gsd,
        vocabulary,
        input_path=init_gsd,
        design_id="toy",
        axis_strides=(2,),
    )
    return graph, vocabulary


def test_prediction_and_checkpoint_round_trip(
    init_gsd: Path,
    phase1_gsd: Path,
    initial_frame,
    tmp_path: Path,
) -> None:
    graph, vocabulary = _graph_and_vocabulary(init_gsd, phase1_gsd, initial_frame)
    config = SurrogateConfig(
        node_type_count=len(vocabulary.node_types),
        edge_type_count=len(vocabulary.edge_types),
        hidden_dim=16,
        edge_dim=8,
        layers=1,
    )
    model = MinimizerSurrogate(config)
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(
        checkpoint,
        checkpoint_payload(
            model,
            vocabulary,
            axis_strides=[2],
            dataset_sha256="a" * 64,
            epoch=3,
            validation={"prediction_rmsd_nm": 0.2},
            training_parameters={"bond_loss_weight": 0.5},
        ),
    )
    restored, restored_vocabulary, payload = load_checkpoint(
        checkpoint,
        device="cpu",
    )
    assert restored_vocabulary == vocabulary
    assert payload["epoch"] == 3
    assert payload["training_parameters"]["bond_loss_weight"] == 0.5
    with torch.no_grad():
        torch.testing.assert_close(restored(graph), model.eval()(graph))

    predicted = graph.positions.numpy().copy()
    predicted[:, 2] += 0.25
    destination = tmp_path / "predicted.gsd"
    write_prediction(
        init_gsd,
        destination,
        predicted,
        frame_index=0,
    )
    with gsd.hoomd.open(str(destination), mode="r") as trajectory:
        assert len(trajectory) == 1
        frame = copy.deepcopy(trajectory[0])
    np.testing.assert_allclose(frame.particles.position, predicted)
    np.testing.assert_array_equal(frame.bonds.group, initial_frame.bonds.group)
    np.testing.assert_array_equal(frame.angles.group, initial_frame.angles.group)
    np.testing.assert_array_equal(
        frame.dihedrals.group,
        initial_frame.dihedrals.group,
    )


def test_endpoint_validation_checks_the_applied_start(
    init_gsd: Path,
    phase1_gsd: Path,
    initial_frame,
    tmp_path: Path,
) -> None:
    graph, vocabulary = _graph_and_vocabulary(init_gsd, phase1_gsd, initial_frame)
    assert vocabulary.node_types
    run = tmp_path / "run"
    (run / "4_gsd").mkdir(parents=True)
    (run / "3_snapshots").mkdir()
    (run / "2_logs").mkdir()
    shutil.copyfile(init_gsd, run / "3_snapshots" / "toy_CG3B_init.gsd")
    shutil.copyfile(phase1_gsd, run / "4_gsd" / "toy_phase_1.gsd")
    (run / "2_logs" / "run_status.json").write_text(
        json.dumps({"status": "completed", "stage": "cg"}),
        encoding="utf-8",
    )
    (run / "4_gsd" / "fire_steps.json").write_text(
        json.dumps(
            {
                "total_fire_steps": 120,
                "fire_minimize_calls": [{"steps": 120}],
            }
        ),
        encoding="utf-8",
    )
    with (run / "stage_timing.tsv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["stage", "seconds", "executed_steps", "status"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerow(
            {
                "stage": "cg_fire",
                "seconds": "1.25",
                "executed_steps": "120",
                "status": "ok",
            }
        )

    metrics = endpoint_metrics(
        run,
        "toy",
        graph,
        graph.positions,
    )
    assert metrics["start_coordinate_max_abs_error_nm"] == pytest.approx(0.0)
    assert metrics["input_gsd_step"] == 0
    assert metrics["phase1_initial_step"] == 10_000
    assert metrics["total_fire_steps"] == 120
    assert metrics["cg_fire_timed_steps"] == 120
    assert metrics["cg_fire_seconds"] == pytest.approx(1.25)
    assert metrics["cg_fire_timing_source"] == "stage_timing"

    (run / "stage_timing.tsv").unlink()
    (tmp_path / "run.stdout.log").write_text(
        "[T+    1.50s] [+  1.50s] PHASE: CG3B protocol start "
        "(mode=minimize)\n"
        "[T+    3.75s] [+  2.25s] PHASE: CG3B protocol done\n",
        encoding="utf-8",
    )
    fallback_metrics = endpoint_metrics(
        run,
        "toy",
        graph,
        graph.positions,
    )
    assert fallback_metrics["cg_fire_seconds"] == pytest.approx(2.25)
    assert fallback_metrics["cg_fire_timing_source"] == "phase_markers"
    assert fallback_metrics["cg_fire_timed_steps"] is None

    with pytest.raises(ValueError, match="expected frame-0"):
        endpoint_metrics(
            run,
            "toy",
            graph,
            graph.positions + 0.01,
        )


def test_simulator_command_appends_benchmark_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    prediction = tmp_path / "prediction.gsd"
    command, environment = simulator_command(
        runtime=Path("/usr/bin/singularity"),
        sif=tmp_path / "image.sif",
        bind_roots=[tmp_path],
        input_json=tmp_path / "design.json",
        output=tmp_path / "out",
        seed=42,
        protocol_flags=[
            "-cgfsteps",
            "2000000",
            "--cglangevindt",
            "0.00001",
            "-rb",
            "auto",
            "--rbljbuffer",
            "20",
        ],
        predicted_gsd=prediction,
        maxhours=1.5,
    )
    assert environment["ORIGAMISIM_STAGE_TIMING_TSV"].endswith("out/stage_timing.tsv")
    assert command[command.index("--gpu") + 1] == "0"
    assert "--cg-legacy-rng" not in command
    assert command[-2:] == ["--cg-init-coords", str(prediction)]
    final_steps_flags = [
        index for index, value in enumerate(command) if value == "-cgfsteps"
    ]
    assert len(final_steps_flags) == 1
    assert command[final_steps_flags[0] + 1] == "0"
    rb_flags = [index for index, value in enumerate(command) if value == "-rb"]
    assert len(rb_flags) == 1
    assert command[rb_flags[0] + 1] == "skip"
    assert "--cglangevindt" not in command
    assert "--rbljbuffer" not in command

    with pytest.raises(ValueError, match="legacy CG RNG"):
        simulator_command(
            runtime=Path("/usr/bin/singularity"),
            sif=tmp_path / "image.sif",
            bind_roots=[tmp_path],
            input_json=tmp_path / "design.json",
            output=tmp_path / "out",
            seed=42,
            protocol_flags=["--cg-legacy-rng"],
            predicted_gsd=None,
            maxhours=1.5,
        )


def test_benchmark_arm_order_alternates_within_design() -> None:
    first = ordered_arms("example-design", 0)
    second = ordered_arms("example-design", 1)
    assert first == tuple(reversed(second))
    assert set(first) == {"native", "predicted"}


def _benchmark_row(
    design: str,
    replicate: int,
    arm: str,
) -> dict[str, object]:
    native = arm == "native"
    elapsed = 10.0 + replicate if native else 5.0 + replicate
    return {
        "design_id": design,
        "replicate": replicate,
        "arm": arm,
        "simulation_exit_code": 0,
        "status": "completed",
        "elapsed_seconds": elapsed,
        "end_to_end_seconds": elapsed if native else elapsed + 0.13,
        "inference_seconds": 0.0 if native else 0.1,
        "feature_construction_seconds": 0.0 if native else 0.02,
        "serialization_seconds": 0.0 if native else 0.01,
        "preparation_seconds": 0.0 if native else 0.13,
        "cg_fire_seconds": elapsed - 1.0,
        "total_fire_steps": 100 if native else 50,
        "endpoint_rmsd_nm": 0.02 if native else 0.025,
    }


def test_sharded_benchmark_summary_requires_and_combines_full_panel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "benchmark"
    identity = {
        "dataset_sha256": "a" * 64,
        "checkpoint_sha256": "b" * 64,
        "protocol_flags_sha256": "c" * 64,
        "sif_sha256": "d" * 64,
        "rng_policy": "h710-native",
        "campaign_complete": True,
        "interim_dataset": False,
        "replicates": 3,
        "inference_repeats": 5,
    }
    designs = ["alpha", "beta"]
    for index, design in enumerate(designs):
        shard = root / "shards" / f"{index:03d}" / "benchmark"
        shard.mkdir(parents=True)
        rows = [
            _benchmark_row(design, replicate, arm)
            for replicate in range(3)
            for arm in ("native", "predicted")
        ]
        (shard / "results.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
        (shard / "provenance.json").write_text(
            json.dumps(identity),
            encoding="utf-8",
        )
    panel = tmp_path / "panel.tsv"
    panel.write_text(
        "design_id\n" + "\n".join(designs) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "summary"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "summarize_benchmark",
            "--benchmark-root",
            str(root),
            "--panel",
            str(panel),
            "--out",
            str(out),
            "--bootstrap-samples",
            "100",
            "--allow-local-test",
        ],
    )
    assert summarize_main() == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["designs"] == 2
    assert summary["paired_replicates"] == 6
    assert summary["metrics"]["end_to_end_speedup"]["estimate"] > 1.0
