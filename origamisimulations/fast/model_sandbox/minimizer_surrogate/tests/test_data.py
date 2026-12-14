from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from model_sandbox.minimizer_surrogate.data import (
    Vocabulary,
    align_target_to_input,
    labels_in_frame,
    load_graph_cache,
    load_graph_pair,
    normalize_interaction_type,
    save_graph_cache,
)


def test_rigid_alignment_recovers_input_frame() -> None:
    source = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.5]])
    rotation = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    moved = source @ rotation.T + np.asarray([8.0, -3.0, 2.0])
    aligned = align_target_to_input(source, moved)
    np.testing.assert_allclose(aligned, source, atol=1e-12)


def test_strain_types_have_stable_label_and_scalar() -> None:
    label, value = normalize_interaction_type(
        "dihedral", "b-b-cross-dihedral-strain-m0125"
    )
    assert label == "dihedral:b-b-cross-dihedral-strain"
    assert value == -12.5 / 180.0


def test_native_phase1_pair_builds_bidirectional_multiscale_graph(
    init_gsd: Path, phase1_gsd: Path, initial_frame, tmp_path: Path
) -> None:
    nodes, edges = labels_in_frame(initial_frame, axis_strides=(2,))
    vocabulary = Vocabulary.from_labels(nodes, edges)
    example = load_graph_pair(
        phase1_gsd,
        vocabulary,
        input_path=init_gsd,
        design_id="toy",
        axis_strides=(2,),
    )
    assert example.design_id == "toy"
    assert example.input_step == 0
    assert example.target_step == 120_000
    assert example.positions.shape == (6, 3)
    assert example.target.shape == (6, 3)
    assert int(example.particle_is_base.sum()) == 3
    relation_names = [vocabulary.edge_types[int(value)] for value in example.edge_type]
    assert "axis_skip:2" in relation_names
    pairs = {(int(left), int(right)) for left, right in example.edge_index.T.tolist()}
    assert (1, 5) in pairs
    assert (5, 1) in pairs
    assert torch.isfinite(example.target).all()
    torch.testing.assert_close(
        example.positions,
        torch.as_tensor(initial_frame.particles.position),
    )

    cache = tmp_path / "toy.pt"
    save_graph_cache(cache, example)
    restored = load_graph_cache(cache)
    torch.testing.assert_close(restored.positions, example.positions)
    torch.testing.assert_close(restored.target, example.target)
    torch.testing.assert_close(restored.edge_index, example.edge_index)
