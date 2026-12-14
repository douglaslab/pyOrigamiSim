"""Checkpoint serialization for capacity-matched terminal surrogates."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch

from model_sandbox.minimizer_surrogate.data import Vocabulary

from .data import TargetPolicy
from .model import TerminalSurrogate, TerminalSurrogateConfig


CHECKPOINT_SCHEMA = "origamisim.cg3b_terminal_surrogate_checkpoint/v1"


def checkpoint_payload(
    model: TerminalSurrogate,
    vocabulary: Vocabulary,
    *,
    axis_strides: list[int],
    dataset_sha256: str,
    target_policy: TargetPolicy,
    epoch: int,
    validation: Mapping[str, float],
    training_parameters: Mapping[str, object],
) -> dict[str, object]:
    return {
        "schema": CHECKPOINT_SCHEMA,
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "vocabulary": vocabulary.to_dict(),
        "axis_strides": list(axis_strides),
        "dataset_sha256": dataset_sha256,
        "target_policy": target_policy,
        "epoch": int(epoch),
        "validation": {key: float(value) for key, value in validation.items()},
        "training_parameters": dict(training_parameters),
    }


def save_checkpoint(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def load_checkpoint(
    path: Path,
    *,
    device: torch.device | str,
) -> tuple[TerminalSurrogate, Vocabulary, dict[str, object]]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"{path} is not a supported terminal checkpoint")
    vocabulary = Vocabulary.from_dict(payload["vocabulary"])
    config = TerminalSurrogateConfig.from_dict(payload["model_config"])
    if config.node_type_count != len(vocabulary.node_types):
        raise ValueError("checkpoint node vocabulary disagrees with model")
    if config.edge_type_count != len(vocabulary.edge_types):
        raise ValueError("checkpoint edge vocabulary disagrees with model")
    model = TerminalSurrogate(config)
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(device)
    model.eval()
    return model, vocabulary, payload
