from __future__ import annotations

import csv
import json
from pathlib import Path

import gsd.hoomd
import numpy as np

from model_sandbox.langevin_surrogate.coordinates import (
    TopologyUnwrapper,
    align_to_reference,
)
from model_sandbox.langevin_surrogate.m2_audit import (
    CANDIDATE_WINDOWS,
    SIXTH_BOUNDARIES,
    THIRD_WINDOWS,
    classify_drift,
    compute_window_metrics,
    main,
    moving_block_indices,
    sha256,
    temporal_uncertainty,
)


def test_audit_windows_are_the_declared_201_frame_partition() -> None:
    assert THIRD_WINDOWS == ((0, 67), (67, 134), (134, 201))
    assert SIXTH_BOUNDARIES == (0, 33, 67, 100, 134, 167, 201)
    assert CANDIDATE_WINDOWS == {
        "final_half": (100, 201),
        "final_third": (134, 201),
        "final_quarter": (150, 201),
        "final_sixth": (167, 201),
    }


def test_rigid_alignment_returns_the_reference_frame() -> None:
    reference = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.5, 1.0, 0.25]])
    rotation = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    moving = reference @ rotation.T + np.asarray([8.0, -2.0, 4.0])
    np.testing.assert_allclose(
        align_to_reference(reference, moving), reference, atol=1e-12
    )


def test_moving_blocks_are_circular_and_exact_length() -> None:
    values = moving_block_indices(7, 19, 4, np.random.default_rng(12))
    assert values.shape == (19,)
    assert int(values.min()) >= 0
    assert int(values.max()) < 7


def test_drift_classification_keeps_mixed_cases() -> None:
    assert classify_drift(0.8, 1.1) == "persistent_drift"
    assert classify_drift(0.7, 0.9) == "diffusion_compatible"
    assert classify_drift(0.8, 0.9) == "mixed_inconclusive"
    assert classify_drift(0.7, 1.1) == "mixed_inconclusive"


def test_temporal_null_does_not_resample_linear_drift_as_noise() -> None:
    frames = np.arange(67, dtype=np.float64)
    direction = np.zeros((8, 3), dtype=np.float64)
    direction[4:, 2] = np.linspace(0.2, 1.0, 4)
    window = frames[:, None, None] * direction[None, :, :]
    uncertainty = temporal_uncertainty(
        window,
        np.arange(8) % 2 == 0,
        replicates=40,
        block_frames=5,
        rng=np.random.default_rng(4),
    )
    assert uncertainty["tail_shift_null_p95_nm"] < 1e-10


def test_window_metrics_measure_internal_directional_drift() -> None:
    particles = 12
    initial = np.zeros((particles, 3), dtype=np.float64)
    initial[:, 0] = np.arange(particles) % 4
    initial[:, 1] = np.arange(particles) // 4
    direction = np.zeros_like(initial)
    direction[particles // 2 :, 2] = np.linspace(0.2, 1.2, particles // 2)
    aligned = np.empty((201, particles, 3), dtype=np.float32)
    for frame in range(201):
        thermal = 0.01 * np.sin(frame * 0.4)
        aligned[frame] = initial + direction * (frame / 200.0)
        aligned[frame, :, 1] += thermal * np.linspace(-1.0, 1.0, particles)
    phase1 = initial + 0.35 * direction
    mask = np.arange(particles) % 2 == 0
    steps = np.arange(201, dtype=np.int64) * 10_000

    metrics, target, rmsf_nm = compute_window_metrics(
        aligned,
        steps,
        initial,
        phase1,
        mask,
        temporal_replicates=40,
        temporal_block_frames=5,
        rng=np.random.default_rng(20260731),
    )

    assert target.shape == initial.shape
    assert rmsf_nm.shape == (particles,)
    assert metrics["t1_t2_rmsd_nm"] > 0
    assert metrics["t2_t3_rmsd_nm"] > 0
    assert metrics["t1_t3_rmsd_nm"] > metrics["t1_t2_rmsd_nm"]
    assert metrics["third_direction_cosine"] > 0.99
    assert metrics["third_additivity"] > 0.99
    assert metrics["linear_drift_nm_per_million_steps"] > 0
    assert metrics["phase1_waypoint_improvement_nm"] > 0
    assert metrics["final_frame_to_target_rmsd_nm"] > 0


def _frame(positions: np.ndarray, step: int) -> gsd.hoomd.Frame:
    frame = gsd.hoomd.Frame()
    frame.configuration.step = step
    frame.configuration.box = [40.0, 40.0, 40.0, 0.0, 0.0, 0.0]
    frame.particles.N = len(positions)
    frame.particles.types = ["phosphate.0.-1", "base.0.0"]
    frame.particles.typeid = np.asarray([0, 1, 0, 1, 0, 1], dtype=np.uint32)
    frame.particles.position = np.asarray(positions, dtype=np.float32)
    frame.particles.image = np.zeros_like(positions, dtype=np.int32)
    frame.bonds.N = 5
    frame.bonds.types = ["axis"]
    frame.bonds.typeid = np.zeros(5, dtype=np.uint32)
    frame.bonds.group = np.asarray(
        [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]], dtype=np.uint32
    )
    frame.angles.N = 0
    frame.angles.types = []
    frame.angles.typeid = np.empty(0, dtype=np.uint32)
    frame.angles.group = np.empty((0, 3), dtype=np.uint32)
    frame.dihedrals.N = 0
    frame.dihedrals.types = []
    frame.dihedrals.typeid = np.empty(0, dtype=np.uint32)
    frame.dihedrals.group = np.empty((0, 4), dtype=np.uint32)
    return frame


def test_topology_unwrap_is_canonical_across_periodic_image_branches() -> None:
    wrapped = np.asarray(
        [
            [19.8, 0.0, 0.0],
            [-19.8, 0.0, 0.0],
            [-19.0, 0.0, 0.0],
            [-18.0, 0.0, 0.0],
            [-17.0, 0.0, 0.0],
            [-16.0, 0.0, 0.0],
        ]
    )
    frame = _frame(wrapped, 0)
    frame.particles.image = np.asarray(
        [[0, 0, 0], [3, 0, 0], [-2, 0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0]],
        dtype=np.int32,
    )
    frame.angles.N = 1
    frame.angles.types = ["not-an-unwrapping-path"]
    frame.angles.typeid = np.asarray([0], dtype=np.uint32)
    frame.angles.group = np.asarray([[0, 3, 5]], dtype=np.uint32)
    unwrapper = TopologyUnwrapper.from_frame(frame)
    assert len(unwrapper.edges) == 5

    canonical = unwrapper.unwrap(frame)
    expected = wrapped.copy()
    expected[1:, 0] += 40.0
    np.testing.assert_allclose(canonical, expected, atol=1e-12)
    np.testing.assert_allclose(
        np.diff(canonical[:, 0]), [0.4, 0.8, 1.0, 1.0, 1.0], atol=2e-6
    )

    reference = expected - np.asarray([40.0, 0.0, 0.0])
    np.testing.assert_allclose(
        unwrapper.unwrap(frame, reference=reference), reference, atol=1e-12
    )


def _write_case(campaign: Path, design: str, route: str) -> dict[str, Path]:
    run = campaign / "runs" / f"{design}-seed42"
    snapshots = run / "h710" / "3_snapshots"
    trajectories = run / "h710" / "4_gsd"
    snapshots.mkdir(parents=True)
    trajectories.mkdir(parents=True)
    initial = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    direction = np.zeros_like(initial)
    direction[3:, 2] = [0.2, 0.5, 0.8]
    init_path = snapshots / f"{design}_CG3B_init.gsd"
    phase1_path = trajectories / f"{design}_phase_1.gsd"
    phase2_path = trajectories / f"{design}_phase_2.gsd"
    with gsd.hoomd.open(str(init_path), mode="w") as handle:
        handle.append(_frame(initial, 0))
    with gsd.hoomd.open(str(phase1_path), mode="w") as handle:
        handle.append(_frame(initial + 0.25 * direction, 100_000))
    with gsd.hoomd.open(str(phase2_path), mode="w") as handle:
        for index in range(200):
            step = 105_000 + 10_000 * index
            handle.append(_frame(initial + direction * (index / 200), step))
        handle.append(_frame(initial + direction, 2_100_000))
    summary = {
        "design": design,
        "seed": 42,
        "outcome": "pass",
        "phase2": {"valid": True, "frames": 201},
        "protocol": {"rb_executed_protocol": route},
    }
    (run / "scientific_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return {"init": init_path, "phase1": phase1_path, "phase2": phase2_path}


def test_small_end_to_end_audit_writes_bound_targets(tmp_path: Path) -> None:
    campaign = tmp_path / "campaign"
    (campaign / "data").mkdir(parents=True)
    designs = ("primary_a", "primary_b", "extension")
    paths = {
        design: _write_case(
            campaign, design, "skip" if design.startswith("primary") else "single"
        )
        for design in designs
    }
    with (campaign / "data" / "all_sources_manifest.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["design_id", "primary_source_id", "primary_repository"],
            delimiter="\t",
        )
        writer.writeheader()
        for design in designs:
            writer.writerow(
                {
                    "design_id": design,
                    "primary_source_id": "synthetic",
                    "primary_repository": "synthetic/repo",
                }
            )
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "design_id": design,
                        "seed": 42,
                        "split": split,
                        "group_id": "synthetic",
                        "input_gsd_sha256": sha256(paths[design]["init"]),
                        "phase1_gsd_sha256": sha256(paths[design]["phase1"]),
                    }
                    for design, split in (
                        ("primary_a", "train"),
                        ("primary_b", "test"),
                    )
                ]
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "audit"
    assert (
        main(
            [
                "--campaign-root",
                str(campaign),
                "--phase1-dataset",
                str(dataset_path),
                "--out",
                str(out),
                "--expected-summaries",
                "3",
                "--expected-primary",
                "2",
                "--expected-extension",
                "1",
                "--bootstrap-replicates",
                "100",
                "--temporal-replicates",
                "20",
                "--temporal-block-frames",
                "5",
                "--allow-local-test",
            ]
        )
        == 0
    )
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["cohorts"]["primary"]["records"] == 2
    assert summary["cohorts"]["route_extension"]["records"] == 1
    assert len(list((out / "targets").glob("*.npz"))) == 3
    assert (out / "target_manifest.tsv").is_file()
    assert (out / "provenance.json").is_file()
