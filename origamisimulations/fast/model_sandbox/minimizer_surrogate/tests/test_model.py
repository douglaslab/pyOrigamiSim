from __future__ import annotations

from pathlib import Path

import torch

from model_sandbox.minimizer_surrogate.data import (
    Vocabulary,
    labels_in_frame,
    load_graph_pair,
    rotate_example,
)
from model_sandbox.minimizer_surrogate.model import (
    MinimizerSurrogate,
    SurrogateConfig,
    coordinate_loss,
)


def _example(init_gsd: Path, phase1_gsd: Path, initial_frame):
    nodes, edges = labels_in_frame(initial_frame, axis_strides=(2,))
    vocabulary = Vocabulary.from_labels(nodes, edges)
    graph = load_graph_pair(
        phase1_gsd,
        vocabulary,
        input_path=init_gsd,
        axis_strides=(2,),
    )
    config = SurrogateConfig(
        node_type_count=len(vocabulary.node_types),
        edge_type_count=len(vocabulary.edge_types),
        hidden_dim=24,
        edge_dim=12,
        layers=2,
        max_coordinate_step_nm=0.5,
    )
    return graph, config


def test_model_is_rotation_equivariant(
    init_gsd: Path, phase1_gsd: Path, initial_frame
) -> None:
    torch.manual_seed(7)
    graph, config = _example(init_gsd, phase1_gsd, initial_frame)
    model = MinimizerSurrogate(config).eval()
    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    with torch.no_grad():
        original = model(graph)
        rotated = model(rotate_example(graph, rotation))
    torch.testing.assert_close(rotated, original @ rotation.T, atol=2e-5, rtol=2e-5)


def test_coordinate_loss_backpropagates(
    init_gsd: Path, phase1_gsd: Path, initial_frame
) -> None:
    torch.manual_seed(9)
    graph, config = _example(init_gsd, phase1_gsd, initial_frame)
    model = MinimizerSurrogate(config)
    prediction = model(graph)
    loss, components = coordinate_loss(prediction, graph)
    loss.backward()
    assert torch.isfinite(loss)
    assert components["position_mse"] >= 0
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_model_backpropagates_under_bfloat16_autocast(
    init_gsd: Path, phase1_gsd: Path, initial_frame
) -> None:
    torch.manual_seed(11)
    graph, config = _example(init_gsd, phase1_gsd, initial_frame)
    model = MinimizerSurrogate(config)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        prediction = model(graph)
        loss, _ = coordinate_loss(prediction, graph)
    loss.backward()
    assert torch.isfinite(prediction).all()
    assert torch.isfinite(loss)
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
