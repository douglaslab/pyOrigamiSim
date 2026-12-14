"""Dataset and cache primitives for terminal-Langevin surrogates.

The graph input, true phase-1 minimum, and phase-2 target all use the same
topology-connected periodic canonicalization as the M2 audit.  A dataset may
carry every M2 record, but training requires an explicit target policy so that
the user-owned D2 decision cannot be implied by a default.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal, Mapping, Sequence

import numpy as np
import torch

from model_sandbox.minimizer_surrogate.data import GraphExample
from model_sandbox.minimizer_surrogate.prepare_dataset import SPLIT_IDENTITY_FIELDS

from .model import Architecture, TerminalTargets


DATASET_SCHEMA = "origamisim.cg3b_terminal_surrogate_dataset/v1"
CACHE_SCHEMA = "origamisim.cg3b_terminal_surrogate_cache/v1"
FINITE_HORIZON_TARGET = "aligned_finite_horizon_terminal_final_third_mean"
EQUILIBRATED_TARGET = "aligned_post_equilibration_final_third_mean"
DRIFT_VERDICTS = {
    "persistent_drift",
    "mixed_inconclusive",
    "diffusion_compatible",
}
TargetPolicy = Literal[
    "finite-horizon-all",
    "equilibrated-all",
    "diffusion-compatible-only",
]
TARGET_POLICIES: tuple[TargetPolicy, ...] = (
    "finite-horizon-all",
    "equilibrated-all",
    "diffusion-compatible-only",
)
NATIVE_INPUT_EVALUATION_UNIT = "unique_native_input_gsd_sha256"


@dataclass
class TerminalExample:
    """One graph with operational mean, RMSF, and true-minimum targets."""

    graph: GraphExample
    targets: TerminalTargets

    def validate(self) -> None:
        self.graph.validate()
        if self.graph.target is not None:
            raise ValueError(
                "terminal graph.target is ambiguous; use targets.minimum_nm"
            )
        self.targets.validate(len(self.graph.positions), require_minimum=True)
        if self.graph.positions.dtype != self.targets.mean_nm.dtype:
            raise ValueError("terminal input and coordinate targets must share dtype")

    def to(self, device: torch.device | str) -> "TerminalExample":
        return TerminalExample(
            graph=self.graph.to(device),
            targets=self.targets.to(device),
        )

    def tensor_dict(self) -> dict[str, object]:
        self.validate()
        return {
            "schema": CACHE_SCHEMA,
            "graph": self.graph.tensor_dict(),
            "mean_nm": self.targets.mean_nm.cpu(),
            "rmsf_nm": self.targets.rmsf_nm.cpu(),
            "minimum_nm": self.targets.minimum_nm.cpu(),
        }

    @classmethod
    def from_tensor_dict(cls, value: Mapping[str, object]) -> "TerminalExample":
        if value.get("schema") != CACHE_SCHEMA:
            raise ValueError("unsupported terminal cache schema")
        minimum = value.get("minimum_nm")
        if not isinstance(minimum, torch.Tensor):
            raise ValueError("terminal cache has no phase-1 minimum")
        example = cls(
            graph=GraphExample.from_tensor_dict(value["graph"]),  # type: ignore[arg-type]
            targets=TerminalTargets(
                mean_nm=value["mean_nm"],  # type: ignore[arg-type]
                rmsf_nm=value["rmsf_nm"],  # type: ignore[arg-type]
                minimum_nm=minimum,
            ),
        )
        example.validate()
        return example


def with_input_positions(
    example: TerminalExample,
    positions: torch.Tensor,
    *,
    source: str,
    input_step: int,
) -> TerminalExample:
    """Replace only the coordinate input while preserving graph identity."""

    if positions.shape != example.graph.positions.shape:
        raise ValueError("replacement terminal input has the wrong shape")
    if positions.dtype != example.graph.positions.dtype:
        raise ValueError("replacement terminal input has the wrong dtype")
    if not torch.isfinite(positions).all():
        raise ValueError("replacement terminal input contains non-finite values")
    graph = example.graph
    replaced = TerminalExample(
        graph=GraphExample(
            positions=positions,
            target=None,
            node_type=graph.node_type,
            node_scalar=graph.node_scalar,
            edge_index=graph.edge_index,
            edge_type=graph.edge_type,
            edge_scalar=graph.edge_scalar,
            edge_kind=graph.edge_kind,
            particle_is_base=graph.particle_is_base,
            design_id=graph.design_id,
            source=source,
            input_step=input_step,
            target_step=graph.target_step,
        ),
        targets=example.targets,
    )
    replaced.validate()
    return replaced


def training_example_for_architecture(
    example: TerminalExample,
    architecture: Architecture,
) -> TerminalExample:
    """Select the declared training input; A is always teacher-forced."""

    if architecture in ("B", "C"):
        return example
    if architecture != "A":
        raise ValueError("terminal architecture must be A, B, or C")
    minimum = example.targets.minimum_nm
    if minimum is None:
        raise ValueError("architecture A requires the true phase-1 minimum")
    step = (
        example.graph.input_step
        if example.graph.target_step is None
        else example.graph.target_step
    )
    return with_input_positions(
        example,
        minimum,
        source=f"{example.graph.source}#true-phase1-minimum",
        input_step=step,
    )


def save_terminal_cache(path: Path, example: TerminalExample) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(example.tensor_dict(), temporary)
    temporary.replace(path)


def load_terminal_cache(path: Path) -> TerminalExample:
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch before weights_only was added
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} is not a terminal cache mapping")
    return TerminalExample.from_tensor_dict(value)


def rotate_terminal_example(
    example: TerminalExample,
    rotation: torch.Tensor,
) -> TerminalExample:
    """Apply one matched rigid rotation to input and coordinate targets."""

    minimum = example.targets.minimum_nm
    if minimum is None:
        raise ValueError("terminal augmentation requires a minimum target")
    rotated = TerminalExample(
        graph=GraphExample(
            positions=example.graph.positions @ rotation.T,
            target=None,
            node_type=example.graph.node_type,
            node_scalar=example.graph.node_scalar,
            edge_index=example.graph.edge_index,
            edge_type=example.graph.edge_type,
            edge_scalar=example.graph.edge_scalar,
            edge_kind=example.graph.edge_kind,
            particle_is_base=example.graph.particle_is_base,
            design_id=example.graph.design_id,
            source=example.graph.source,
            input_step=example.graph.input_step,
            target_step=example.graph.target_step,
        ),
        targets=TerminalTargets(
            mean_nm=example.targets.mean_nm @ rotation.T,
            rmsf_nm=example.targets.rmsf_nm,
            minimum_nm=minimum @ rotation.T,
        ),
    )
    rotated.validate()
    return rotated


def read_terminal_dataset(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != DATASET_SCHEMA:
        raise ValueError(f"{path} is not a supported terminal dataset")
    records = value.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} carries no terminal records")
    target = value.get("target_definition")
    if not isinstance(target, dict) or not target.get("kind"):
        raise ValueError(f"{path} has no bound target definition")
    validate_dataset_records(records)
    return value


def validate_dataset_records(records: Sequence[Mapping[str, object]]) -> None:
    """Fail closed on split leakage and malformed D2 annotations."""

    keys: set[tuple[str, int]] = set()
    observed: dict[tuple[str, str], str] = {}
    leakage_fields = (
        "group_id",
        "split_group_id",
        *SPLIT_IDENTITY_FIELDS,
    )
    for record in records:
        key = (str(record.get("design_id", "")), int(record.get("seed", -1)))
        if not key[0] or key[1] < 0 or key in keys:
            raise ValueError(f"duplicate or invalid terminal record key: {key}")
        keys.add(key)
        split = str(record.get("split", ""))
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"{key} has invalid split {split!r}")
        verdict = str(record.get("drift_verdict", ""))
        if verdict not in DRIFT_VERDICTS:
            raise ValueError(f"{key} has invalid M2 drift verdict {verdict!r}")
        if not record.get("cache") or not record.get("input_gsd_sha256"):
            raise ValueError(f"{key} is missing cache or native-input identity")
        for field in leakage_fields:
            identity = str(record.get(field) or "")
            if not identity:
                continue
            identity_key = (field, identity)
            prior = observed.setdefault(identity_key, split)
            if prior != split:
                raise ValueError(
                    f"{field} {identity!r} appears in both {prior} and {split}"
                )


def select_target_policy(
    dataset: Mapping[str, object],
    policy: TargetPolicy,
) -> list[dict[str, object]]:
    """Select records only after an explicit, target-compatible D2 policy."""

    if policy not in TARGET_POLICIES:
        raise ValueError(f"unsupported target policy: {policy}")
    target = dataset.get("target_definition")
    if not isinstance(target, Mapping):
        raise ValueError("terminal dataset has no target definition")
    kind = str(target.get("kind", ""))
    equilibrium_supported = bool(target.get("equilibrium_claim_supported", False))
    if policy == "finite-horizon-all":
        if kind != FINITE_HORIZON_TARGET or equilibrium_supported:
            raise ValueError(
                "finite-horizon-all requires the finite-horizon M2 target"
            )
    elif policy == "equilibrated-all":
        if kind != EQUILIBRATED_TARGET or not equilibrium_supported:
            raise ValueError(
                "equilibrated-all requires a replacement target with an "
                "M2-supported equilibrium claim"
            )
    records = [dict(value) for value in dataset["records"]]  # type: ignore[index]
    if policy == "diffusion-compatible-only":
        records = [
            record
            for record in records
            if record["drift_verdict"] == "diffusion_compatible"
        ]
    if not records:
        raise ValueError(f"target policy {policy} selects no records")
    for split in ("train", "validation", "test"):
        if not any(record["split"] == split for record in records):
            raise ValueError(f"target policy {policy} leaves {split} empty")
    return records


def identity_weighted_mean(
    values: Sequence[float], records: Sequence[Mapping[str, object]]
) -> float:
    if len(values) != len(records) or not values:
        raise ValueError("identity-weighted values and records must align")
    grouped: dict[str, list[float]] = {}
    for value, record in zip(values, records, strict=True):
        identity = str(record["input_gsd_sha256"])
        grouped.setdefault(identity, []).append(float(value))
    return float(np.mean([np.mean(group) for group in grouped.values()]))


def identity_training_weights(
    records: Sequence[Mapping[str, object]],
) -> dict[tuple[str, int], float]:
    """Return mean-one record weights giving each native input equal mass."""

    if not records:
        raise ValueError("cannot weight an empty training split")
    counts: dict[str, int] = {}
    for record in records:
        identity = str(record["input_gsd_sha256"])
        counts[identity] = counts.get(identity, 0) + 1
    scale = len(records) / len(counts)
    return {
        (str(record["design_id"]), int(record["seed"])): scale
        / counts[str(record["input_gsd_sha256"])]
        for record in records
    }
