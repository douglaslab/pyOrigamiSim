"""Checkpoint serialization for the CG3B minimizer surrogate."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch

from .data import Vocabulary
from .model import MinimizerSurrogate, SurrogateConfig


CHECKPOINT_SCHEMA = "origamisim.cg3b_minimizer_surrogate_checkpoint/v1"


def checkpoint_payload(
    model: MinimizerSurrogate,
    vocabulary: Vocabulary,
    *,
    axis_strides: list[int],
    dataset_sha256: str,
    epoch: int,
    validation: Mapping[str, float],
    training_parameters: Mapping[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema": CHECKPOINT_SCHEMA,
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "vocabulary": vocabulary.to_dict(),
        "axis_strides": list(axis_strides),
        "dataset_sha256": dataset_sha256,
        "epoch": int(epoch),
        "validation": {key: float(value) for key, value in validation.items()},
    }
    if training_parameters is not None:
        payload["training_parameters"] = dict(training_parameters)
    return payload


def save_checkpoint(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def load_checkpoint(
    path: Path,
    *,
    device: torch.device | str,
) -> tuple[MinimizerSurrogate, Vocabulary, dict[str, object]]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"{path} is not a supported surrogate checkpoint")
    vocabulary = Vocabulary.from_dict(payload["vocabulary"])
    config = SurrogateConfig.from_dict(payload["model_config"])
    if config.node_type_count != len(vocabulary.node_types):
        raise ValueError("checkpoint node vocabulary disagrees with model")
    if config.edge_type_count != len(vocabulary.edge_types):
        raise ValueError("checkpoint edge vocabulary disagrees with model")
    model = MinimizerSurrogate(config)
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(device)
    model.eval()
    return model, vocabulary, payload
