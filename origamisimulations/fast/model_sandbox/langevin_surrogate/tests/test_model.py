from __future__ import annotations

from dataclasses import replace

import torch

from model_sandbox.langevin_surrogate.model import (
    TerminalSurrogate,
    TerminalSurrogateConfig,
    TerminalTargets,
    terminal_loss,
)
from model_sandbox.minimizer_surrogate.data import (
    GraphExample,
    random_rotation,
    rotate_example,
)


def example_and_config(architecture: str):
    graph = GraphExample(
        positions=torch.tensor([[-1.0, 0.0, 0.0], [0.0, 0.2, 0.0], [1.0, 0.0, 0.0]]),
        target=torch.tensor([[-0.9, 0.0, 0.0], [0.0, 0.1, 0.0], [0.9, 0.0, 0.0]]),
        node_type=torch.tensor([1, 2, 1]),
        node_scalar=torch.zeros((3, 6)),
        edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
        edge_type=torch.tensor([1, 1, 1, 1]),
        edge_scalar=torch.zeros((4, 1)),
        edge_kind=torch.zeros(4, dtype=torch.int64),
        particle_is_base=torch.tensor([True, False, True]),
    )
    graph.validate()
    config = TerminalSurrogateConfig(
        node_type_count=3,
        edge_type_count=2,
        architecture=architecture,
        hidden_dim=24,
        edge_dim=12,
        trunk_layers=2,
        head_layer_budget=2,
        max_coordinate_step_nm=0.5,
    )
    return graph, config


def test_b_and_c_have_identical_parameter_capacity() -> None:
    _, b_config = example_and_config("B")
    _, c_config = example_and_config("C")
    b_model = TerminalSurrogate(b_config)
    c_model = TerminalSurrogate(c_config)
    b_count = sum(parameter.numel() for parameter in b_model.parameters())
    c_count = sum(parameter.numel() for parameter in c_model.parameters())
    assert b_count == c_count


def test_terminal_outputs_are_rotation_equivariant_and_rmsf_invariant() -> None:
    torch.manual_seed(13)
    graph, config = example_and_config("C")
    model = TerminalSurrogate(config).eval()
    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    with torch.no_grad():
        original = model(graph)
        rotated = model(rotate_example(graph, rotation))
    torch.testing.assert_close(
        rotated.mean_nm, original.mean_nm @ rotation.T, atol=2e-5, rtol=2e-5
    )
    assert original.minimum_nm is not None
    assert rotated.minimum_nm is not None
    torch.testing.assert_close(
        rotated.minimum_nm,
        original.minimum_nm @ rotation.T,
        atol=2e-5,
        rtol=2e-5,
    )
    torch.testing.assert_close(rotated.rmsf_nm, original.rmsf_nm)
    assert torch.all(original.rmsf_nm >= 0)


def test_principal_twist_head_starts_at_identity() -> None:
    torch.manual_seed(19)
    graph, config = example_and_config("C")
    baseline = TerminalSurrogate(config).eval()
    extended = TerminalSurrogate(replace(config, global_head="principal_twist")).eval()
    incompatible = extended.load_state_dict(baseline.state_dict(), strict=False)
    assert incompatible.missing_keys
    assert all(key.startswith("global_head.") for key in incompatible.missing_keys)
    assert not incompatible.unexpected_keys
    with torch.no_grad():
        baseline_prediction = baseline(graph)
        extended_prediction = extended(graph)
    torch.testing.assert_close(extended_prediction.mean_nm, baseline_prediction.mean_nm)
    assert extended_prediction.global_parameters is not None
    torch.testing.assert_close(
        extended_prediction.global_parameters,
        torch.tensor([1.0, 1.0, 1.0, 0.0]),
    )


def test_principal_twist_head_is_rotation_equivariant() -> None:
    torch.manual_seed(23)
    graph, config = example_and_config("C")
    model = TerminalSurrogate(replace(config, global_head="principal_twist")).eval()
    assert model.global_head is not None
    final = model.global_head[-1]
    assert isinstance(final, torch.nn.Linear)
    with torch.no_grad():
        final.bias.copy_(torch.tensor([0.15, -0.1, 0.05, 0.3]))
    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    with torch.no_grad():
        original = model(graph)
        rotated = model(rotate_example(graph, rotation))
    torch.testing.assert_close(
        rotated.mean_nm,
        original.mean_nm @ rotation.T,
        atol=2e-5,
        rtol=2e-5,
    )
    assert original.global_parameters is not None
    assert rotated.global_parameters is not None
    torch.testing.assert_close(
        rotated.global_parameters,
        original.global_parameters,
        atol=2e-5,
        rtol=2e-5,
    )


def test_body_quartic_body_frame_disables_outer_autocast(monkeypatch) -> None:
    graph, config = example_and_config("C")
    model = TerminalSurrogate(replace(config, global_head="body_quartic")).eval()
    autocast_states: list[bool] = []
    original_eigh = torch.linalg.eigh

    def recorded_eigh(value):
        autocast_states.append(torch.is_autocast_enabled(value.device.type))
        assert value.dtype == torch.float32
        return original_eigh(value)

    monkeypatch.setattr(torch.linalg, "eigh", recorded_eigh)
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        prediction = model(graph)
    assert prediction.mean_nm.shape == graph.positions.shape
    assert autocast_states == [False]


def test_body_quartic_head_starts_at_identity() -> None:
    torch.manual_seed(29)
    graph, config = example_and_config("C")
    baseline = TerminalSurrogate(config).eval()
    extended = TerminalSurrogate(replace(config, global_head="body_quartic")).eval()
    incompatible = extended.load_state_dict(baseline.state_dict(), strict=False)
    assert incompatible.missing_keys
    assert all(key.startswith("global_head.") for key in incompatible.missing_keys)
    assert not incompatible.unexpected_keys
    with torch.no_grad():
        baseline_prediction = baseline(graph)
        extended_prediction = extended(graph)
    torch.testing.assert_close(extended_prediction.mean_nm, baseline_prediction.mean_nm)
    assert extended_prediction.global_parameters is not None
    assert extended_prediction.global_parameters.shape == (102,)
    torch.testing.assert_close(
        extended_prediction.global_parameters,
        torch.zeros(102),
    )


def test_body_quartic_head_is_rotation_equivariant() -> None:
    torch.manual_seed(31)
    graph, config = example_and_config("C")
    model = TerminalSurrogate(replace(config, global_head="body_quartic")).eval()
    assert model.global_head is not None
    final = model.global_head[-1]
    assert isinstance(final, torch.nn.Linear)
    with torch.no_grad():
        final.bias.copy_(torch.linspace(-0.02, 0.02, steps=102))
    with torch.no_grad():
        original = model(graph)
    assert original.global_parameters is not None
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260731)
    for _ in range(5):
        rotation = random_rotation(
            generator=generator,
            dtype=graph.positions.dtype,
            device=graph.positions.device,
        )
        with torch.no_grad():
            rotated = model(rotate_example(graph, rotation))
        torch.testing.assert_close(
            rotated.mean_nm,
            original.mean_nm @ rotation.T,
            atol=5e-5,
            rtol=5e-5,
        )
        assert rotated.global_parameters is not None
        torch.testing.assert_close(
            rotated.global_parameters,
            original.global_parameters,
            atol=2e-5,
            rtol=2e-5,
        )


def test_body_quartic_head_receives_coordinate_gradients() -> None:
    torch.manual_seed(37)
    graph, config = example_and_config("C")
    model = TerminalSurrogate(replace(config, global_head="body_quartic"))
    prediction = model(graph)
    assert graph.target is not None
    targets = TerminalTargets(
        mean_nm=graph.target,
        minimum_nm=graph.target,
        rmsf_nm=torch.full((len(graph.positions),), 0.2),
    )
    loss, _ = terminal_loss(
        prediction,
        targets,
        graph,
        architecture="C",
    )
    loss.backward()
    assert model.global_head is not None
    final = model.global_head[-1]
    assert isinstance(final, torch.nn.Linear)
    assert final.bias.grad is not None
    assert torch.isfinite(final.bias.grad).all()
    assert torch.count_nonzero(final.bias.grad) > 0


def test_b_emits_only_mean_and_fluctuation() -> None:
    graph, config = example_and_config("B")
    prediction = TerminalSurrogate(config)(graph)
    assert prediction.mean_nm.shape == graph.positions.shape
    assert prediction.rmsf_nm.shape == (len(graph.positions),)
    assert prediction.minimum_nm is None


def test_terminal_loss_backpropagates_for_b_and_c() -> None:
    for architecture in ("B", "C"):
        torch.manual_seed(17)
        graph, config = example_and_config(architecture)
        model = TerminalSurrogate(config)
        prediction = model(graph)
        assert graph.target is not None
        targets = TerminalTargets(
            mean_nm=graph.target,
            minimum_nm=graph.target if architecture == "C" else None,
            rmsf_nm=torch.full((len(graph.positions),), 0.2),
        )
        loss, components = terminal_loss(
            prediction,
            targets,
            graph,
            architecture=architecture,
        )
        loss.backward()
        assert torch.isfinite(loss)
        assert components["mean_coordinate_mse"] >= 0
        assert components["rmsf_mse"] >= 0
        assert any(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
