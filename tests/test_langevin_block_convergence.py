from __future__ import annotations

import types

import numpy as np
import pytest

from origamisimulations.cg.convergence import (
    AlignedBlockMonitor,
    TopologyUnwrapper,
    align_to_reference,
)


def snapshot(positions, bonds=((0, 1), (1, 2), (2, 3)), box=None):
    positions = np.asarray(positions, dtype=np.float64)
    return types.SimpleNamespace(
        particles=types.SimpleNamespace(
            N=len(positions),
            position=positions,
            image=np.zeros_like(positions, dtype=np.int32),
        ),
        bonds=types.SimpleNamespace(
            N=len(bonds), group=np.asarray(bonds, dtype=np.int64)
        ),
        configuration=types.SimpleNamespace(
            box=np.asarray(
                box or [10.0, 10.0, 10.0, 0.0, 0.0, 0.0],
                dtype=np.float64,
            )
        ),
    )


REFERENCE = np.asarray(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
    ]
)


def test_topology_unwrapper_repairs_a_periodic_bond():
    initial = snapshot(
        [[4.9, 0.0, 0.0], [-4.9, 0.0, 0.0]], bonds=((0, 1),)
    )
    unwrapper = TopologyUnwrapper.from_snapshot(initial)
    unwrapped = unwrapper.unwrap(initial)
    assert np.linalg.norm(unwrapped[1] - unwrapped[0]) == pytest.approx(0.2)


def test_kabsch_alignment_removes_rigid_motion():
    rotation = np.asarray(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    moving = REFERENCE @ rotation + np.asarray([3.0, -2.0, 5.0])
    aligned = align_to_reference(REFERENCE, moving)
    assert np.max(np.abs(aligned - REFERENCE)) < 1e-12


def test_aligned_block_rule_matches_b0_burnin_and_patience_semantics():
    initial = snapshot(REFERENCE)
    monitor = AlignedBlockMonitor(
        initial,
        block_frames=2,
        minimum_steps=4,
        z_threshold=8.0,
        patience=2,
    )
    observations = []
    triggers = []
    for step in range(1, 7):
        observation, trigger = monitor.observe(
            snapshot(REFERENCE + np.asarray([step, 0.0, 0.0])),
            relative_step=step,
        )
        if observation is not None:
            observations.append(observation)
            triggers.append(trigger)
    assert [row["end_relative_step"] for row in observations] == [2, 4, 6]
    assert observations[0]["structural_z"] is None
    assert [row["rule_pass"] for row in observations] == [False, True, True]
    assert [row["streak"] for row in observations] == [0, 1, 2]
    assert triggers == [False, False, True]


def test_aligned_block_z_scores_match_the_frozen_b0_formula():
    initial = snapshot(REFERENCE)
    monitor = AlignedBlockMonitor(
        initial,
        block_frames=3,
        minimum_steps=0,
        z_threshold=100.0,
        patience=1,
    )
    aligned_frames = []
    observations = []
    for step in range(1, 7):
        deformed = REFERENCE.copy()
        deformed[3, 2] += 0.01 * step * step
        current = snapshot(deformed)
        aligned_frames.append(
            align_to_reference(
                monitor.reference,
                monitor.unwrapper.unwrap(current, reference=monitor.reference),
            )
        )
        observation, _ = monitor.observe(current, relative_step=step)
        if observation is not None:
            observations.append(observation)

    first = np.asarray(aligned_frames[:3])
    second = np.asarray(aligned_frames[3:])
    first_mean = first.mean(axis=0)
    second_mean = second.mean(axis=0)
    first_noise = np.sqrt(np.mean(np.sum((first - first_mean) ** 2, axis=2)))
    second_noise = np.sqrt(np.mean(np.sum((second - second_mean) ** 2, axis=2)))
    change = np.sqrt(np.mean(np.sum((second_mean - first_mean) ** 2, axis=1)))
    expected_z = change / np.sqrt((first_noise**2 + second_noise**2) / 3)
    assert observations[1]["structural_change_nm"] == pytest.approx(change)
    assert observations[1]["structural_z"] == pytest.approx(expected_z)


def test_energy_rule_vetoes_a_structurally_stationary_block():
    initial = snapshot(REFERENCE)
    monitor = AlignedBlockMonitor(
        initial,
        block_frames=2,
        minimum_steps=0,
        z_threshold=8.0,
        patience=1,
        energy_z_threshold=1.0,
    )

    def energy(value):
        return {
            "potential_energy_per_particle": value,
            "component_energy_per_particle": {"harmonic_bond": value},
        }

    monitor.observe(initial, relative_step=1, energy_telemetry=energy(0.0))
    first, trigger = monitor.observe(
        initial, relative_step=2, energy_telemetry=energy(2.0)
    )
    assert first is not None and trigger is False
    monitor.observe(initial, relative_step=3, energy_telemetry=energy(100.0))
    second, trigger = monitor.observe(
        initial, relative_step=4, energy_telemetry=energy(102.0)
    )
    assert second["structural_rg_pass"] is True
    assert second["energy_pass"] is False
    assert second["max_energy_z"] > 1.0
    assert trigger is False


def test_energy_component_identity_cannot_change_mid_monitor():
    monitor = AlignedBlockMonitor(
        snapshot(REFERENCE),
        block_frames=2,
        minimum_steps=0,
        z_threshold=8.0,
        patience=1,
        energy_z_threshold=2.0,
    )
    monitor.observe(
        snapshot(REFERENCE),
        relative_step=1,
        energy_telemetry={
            "potential_energy_per_particle": 1.0,
            "component_energy_per_particle": {"bond": 1.0},
        },
    )
    with pytest.raises(ValueError, match="components changed"):
        monitor.observe(
            snapshot(REFERENCE),
            relative_step=2,
            energy_telemetry={
                "potential_energy_per_particle": 1.0,
                "component_energy_per_particle": {"angle": 1.0},
            },
        )
