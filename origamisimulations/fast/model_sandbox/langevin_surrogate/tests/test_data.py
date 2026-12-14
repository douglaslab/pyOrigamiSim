from __future__ import annotations

import pytest
import torch

from model_sandbox.langevin_surrogate.compaction import (
    fit_compaction_baseline,
    radius_of_gyration,
)
from model_sandbox.langevin_surrogate.data import (
    DATASET_SCHEMA,
    FINITE_HORIZON_TARGET,
    TerminalExample,
    identity_training_weights,
    load_terminal_cache,
    rotate_terminal_example,
    save_terminal_cache,
    select_target_policy,
)
from model_sandbox.langevin_surrogate.model import TerminalTargets
from model_sandbox.minimizer_surrogate.data import GraphExample


def terminal_example() -> TerminalExample:
    graph = GraphExample(
        positions=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        target=None,
        node_type=torch.tensor([1, 1]),
        node_scalar=torch.zeros((2, 6)),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
        edge_type=torch.tensor([1, 1]),
        edge_scalar=torch.zeros((2, 1)),
        edge_kind=torch.zeros(2, dtype=torch.int64),
        particle_is_base=torch.tensor([True, False]),
        design_id="toy",
    )
    return TerminalExample(
        graph=graph,
        targets=TerminalTargets(
            mean_nm=torch.tensor([[0.0, 0.0, 0.0], [0.9, 0.1, 0.0]]),
            rmsf_nm=torch.tensor([0.2, 0.3]),
            minimum_nm=torch.tensor([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0]]),
        ),
    )


def test_terminal_cache_round_trip_and_matched_rotation(tmp_path) -> None:
    example = terminal_example()
    path = tmp_path / "terminal.pt"
    save_terminal_cache(path, example)
    loaded = load_terminal_cache(path)
    torch.testing.assert_close(loaded.graph.positions, example.graph.positions)
    torch.testing.assert_close(loaded.targets.mean_nm, example.targets.mean_nm)
    torch.testing.assert_close(loaded.targets.rmsf_nm, example.targets.rmsf_nm)

    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    rotated = rotate_terminal_example(loaded, rotation)
    torch.testing.assert_close(
        rotated.graph.positions, loaded.graph.positions @ rotation.T
    )
    torch.testing.assert_close(
        rotated.targets.mean_nm, loaded.targets.mean_nm @ rotation.T
    )
    torch.testing.assert_close(rotated.targets.rmsf_nm, loaded.targets.rmsf_nm)


def _dataset() -> dict[str, object]:
    records = []
    for index, (split, verdict) in enumerate(
        (
            ("train", "diffusion_compatible"),
            ("validation", "diffusion_compatible"),
            ("test", "diffusion_compatible"),
            ("train", "persistent_drift"),
        )
    ):
        records.append(
            {
                "design_id": f"toy-{index}",
                "seed": 42,
                "split": split,
                "group_id": f"group-{index}",
                "split_group_id": f"split-group-{index}",
                "input_gsd_sha256": f"input-{index}",
                "phase1_gsd_sha256": f"phase1-{index}",
                "canonical_json_sha256": f"json-{index}",
                "input_file_sha256": f"source-{index}",
                "drift_verdict": verdict,
                "cache": f"graphs/{index}.pt",
            }
        )
    return {
        "schema": DATASET_SCHEMA,
        "target_definition": {
            "kind": FINITE_HORIZON_TARGET,
            "equilibrium_claim_supported": False,
        },
        "records": records,
    }


def test_target_policy_is_explicit_and_target_compatible() -> None:
    dataset = _dataset()
    assert len(select_target_policy(dataset, "finite-horizon-all")) == 4
    assert len(select_target_policy(dataset, "diffusion-compatible-only")) == 3
    try:
        select_target_policy(dataset, "equilibrated-all")
    except ValueError as error:
        assert "replacement target" in str(error)
    else:
        raise AssertionError("finite-horizon dataset accepted equilibrated policy")


def test_identity_training_weights_give_each_native_input_equal_mass() -> None:
    records = [
        {"design_id": "a", "seed": 1, "input_gsd_sha256": "same"},
        {"design_id": "b", "seed": 1, "input_gsd_sha256": "same"},
        {"design_id": "c", "seed": 1, "input_gsd_sha256": "other"},
    ]
    weights = identity_training_weights(records)
    assert weights[("a", 1)] == weights[("b", 1)] == 0.75
    assert weights[("c", 1)] == 1.5
    assert sum(weights.values()) == 3.0


def test_compaction_baseline_is_positive_and_rescales_phase1() -> None:
    examples = []
    records = []
    for index, ratio in enumerate((0.8, 0.9, 1.1)):
        example = terminal_example()
        assert example.targets.minimum_nm is not None
        minimum = example.targets.minimum_nm
        center = minimum.mean(dim=0, keepdim=True)
        example.targets.mean_nm = center + ratio * (minimum - center)
        example.graph.node_scalar[:, 1] = float(index)
        examples.append(example)
        records.append(
            {
                "design_id": f"toy-{index}",
                "seed": 42,
                "input_gsd_sha256": f"input-{index}",
            }
        )
    baseline = fit_compaction_baseline(examples, records)
    predicted_ratio = baseline.predict_ratio(examples[1])
    predicted = baseline.predict_positions(examples[1])
    minimum_np = examples[1].targets.minimum_nm.numpy()
    assert predicted_ratio > 0
    assert radius_of_gyration(predicted) / radius_of_gyration(
        minimum_np
    ) == pytest.approx(predicted_ratio)
