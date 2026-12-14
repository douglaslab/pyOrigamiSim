#!/usr/bin/env python3
"""Fine-tune architecture C directly for the seven reference designs.

This is an explicitly specialized fit: every selected design contributes to
optimization and model selection.  The fit/check seed partition is reported
only as a target-noise diagnostic, never as a held-out-design claim.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from model_sandbox.minimizer_surrogate.data import (
    aligned_rmsd,
    load_vocabulary,
    random_rotation,
    sha256,
)
from model_sandbox.minimizer_surrogate.runtime import require_scheduler

from .checkpoint import checkpoint_payload, load_checkpoint, save_checkpoint
from .data import (
    FINITE_HORIZON_TARGET,
    TerminalExample,
    load_terminal_cache,
    read_terminal_dataset,
    rotate_terminal_example,
)
from .model import (
    TerminalPrediction,
    TerminalSurrogate,
    TerminalTargets,
    terminal_loss,
)
from .prediction_io import write_prediction_gsd
from .reference_targets import EXPECTED_DESIGNS, bootstrap_interval, one_frame
from .w8_score import geometry_metrics


SCHEMA = "origamisim.cg3b_reference_c_specialization/v1"
TARGET_PARTITIONS = ("fit", "check", "all")


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing empty table: {path}")
    fields: list[str] = []
    observed: set[str] = set()
    for row in rows:
        for field in row:
            if field not in observed:
                observed.add(field)
                fields.append(field)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True)


def load_target_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key] for key in archive.files}
    required = {"frame0_nm", "base_mask"}
    for partition in TARGET_PARTITIONS:
        required.update(
            {
                f"mean_{partition}_nm",
                f"rmsf_{partition}_nm",
                f"minimum_{partition}_nm",
            }
        )
    missing = required - values.keys()
    if missing:
        raise ValueError(f"{path}: missing target arrays {sorted(missing)}")
    return values


def replace_targets(
    example: TerminalExample,
    arrays: dict[str, np.ndarray],
    partition: str,
) -> TerminalExample:
    value = TerminalExample(
        graph=example.graph,
        targets=TerminalTargets(
            mean_nm=torch.from_numpy(arrays[f"mean_{partition}_nm"]).float(),
            rmsf_nm=torch.from_numpy(arrays[f"rmsf_{partition}_nm"]).float(),
            minimum_nm=torch.from_numpy(arrays[f"minimum_{partition}_nm"]).float(),
        ),
    )
    value.validate()
    return value


def read_reference_dataset(
    path: Path,
    *,
    target_partition: str,
    selected_designs: set[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dataset = json.loads(path.read_text(encoding="utf-8"))
    if dataset.get("schema") != "origamisim.cg3b_reference_terminal_targets/v1":
        raise ValueError(f"{path}: unsupported reference dataset")
    records = dataset.get("records")
    if not isinstance(records, list):
        raise ValueError(f"{path}: missing reference records")
    indexed = {str(record["design"]): dict(record) for record in records}
    if set(indexed) != set(EXPECTED_DESIGNS):
        raise ValueError(f"{path}: reference design membership differs")
    if not selected_designs <= set(indexed):
        raise ValueError("requested design is outside the seven-design reference set")

    root = path.parent
    loaded: list[dict[str, Any]] = []
    for design in EXPECTED_DESIGNS:
        if design not in selected_designs:
            continue
        record = indexed[design]
        graph_path = root / str(record["graph_cache"])
        target_path = root / str(record["target_cache"])
        if sha256(graph_path) != record["graph_cache_sha256"]:
            raise ValueError(f"{design}: graph cache hash changed")
        if sha256(target_path) != record["target_cache_sha256"]:
            raise ValueError(f"{design}: target cache hash changed")
        arrays = load_target_arrays(target_path)
        cached = load_terminal_cache(graph_path)
        example = replace_targets(cached, arrays, target_partition)
        if example.graph.design_id != design:
            raise ValueError(f"{design}: graph identity differs")
        loaded.append(
            {
                "design": design,
                "record": record,
                "example": example,
                "arrays": arrays,
            }
        )
    return dataset, loaded


def read_auxiliary_dataset(
    path: Path,
    *,
    lattice: str,
    vocabulary,
    axis_strides: list[int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dataset = read_terminal_dataset(path)
    target = dataset["target_definition"]
    if (
        not isinstance(target, dict)
        or target.get("kind") != FINITE_HORIZON_TARGET
        or target.get("equilibrium_claim_supported") is not False
    ):
        raise ValueError("auxiliary records do not use the current D2 target")
    scope = dataset.get("training_scope")
    if not isinstance(scope, dict) or scope.get("all_records_are_training_only") is not True:
        raise ValueError("auxiliary dataset is not explicitly training-only")
    if scope.get("held_out_design_claim") is not False:
        raise ValueError("auxiliary dataset makes an unsupported held-out claim")
    if [int(value) for value in dataset["axis_strides"]] != axis_strides:
        raise ValueError("auxiliary graph axis strides differ from the checkpoint")
    auxiliary_vocabulary = load_vocabulary(path.parent / str(dataset["vocabulary"]))
    if auxiliary_vocabulary != vocabulary:
        raise ValueError("auxiliary vocabulary differs from the checkpoint")

    loaded: list[dict[str, Any]] = []
    for source in dataset["records"]:
        record = dict(source)
        design = str(record["design_id"])
        record_lattice = str(record.get("lattice", ""))
        if record_lattice not in {"square", "honeycomb"}:
            raise ValueError(f"{design}: auxiliary lattice is missing or invalid")
        if lattice != "all" and record_lattice != lattice:
            continue
        if design in EXPECTED_DESIGNS:
            raise ValueError(f"{design}: reference design leaked into auxiliary data")
        if int(record["seed"]) != 42 or record["split"] != "train":
            raise ValueError(f"{design}: auxiliary record is not seed-42 training data")
        cache_path = path.parent / str(record["cache"])
        if sha256(cache_path) != record["cache_sha256"]:
            raise ValueError(f"{design}: auxiliary cache hash changed")
        example = load_terminal_cache(cache_path)
        if example.graph.design_id != design:
            raise ValueError(f"{design}: auxiliary graph identity differs")
        loaded.append(
            {
                "design": design,
                "record": record,
                "example": example,
            }
        )
    if not loaded:
        raise ValueError(f"auxiliary lattice selection {lattice!r} is empty")
    return dataset, loaded


def auxiliary_epoch_records(
    records: list[dict[str, Any]],
    *,
    examples_per_epoch: int,
    epoch: int,
    seed: int,
) -> list[dict[str, Any]]:
    if not records:
        return []
    if examples_per_epoch < 0:
        raise ValueError("auxiliary examples per epoch cannot be negative")
    order = list(records)
    random.Random(seed).shuffle(order)
    if examples_per_epoch == 0 or examples_per_epoch >= len(order):
        random.Random(seed + epoch).shuffle(order)
        return order
    start = ((epoch - 1) * examples_per_epoch) % len(order)
    selected = [
        order[(start + offset) % len(order)]
        for offset in range(examples_per_epoch)
    ]
    random.Random(seed + epoch).shuffle(selected)
    return selected


@torch.no_grad()
def predict(
    model,
    example: TerminalExample,
    device: torch.device,
    *,
    amp: bool,
) -> TerminalPrediction:
    model.eval()
    value = example.to(device)
    with autocast_context(device, amp):
        prediction = model(value.graph)
    return TerminalPrediction(
        mean_nm=prediction.mean_nm.detach().float().cpu(),
        rmsf_nm=prediction.rmsf_nm.detach().float().cpu(),
        minimum_nm=(
            None
            if prediction.minimum_nm is None
            else prediction.minimum_nm.detach().float().cpu()
        ),
        global_parameters=(
            None
            if prediction.global_parameters is None
            else prediction.global_parameters.detach().float().cpu()
        ),
    )


def add_global_head(
    model: TerminalSurrogate, *, global_head: str, device: torch.device
) -> TerminalSurrogate:
    if model.config.global_head != "none":
        raise ValueError("source checkpoint already has a global head")
    config_head = global_head.replace("-", "_")
    if config_head not in ("principal_twist", "body_quartic"):
        raise ValueError("unsupported specialization global head")
    upgraded = TerminalSurrogate(replace(model.config, global_head=config_head)).to(
        device
    )
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    if incompatible.unexpected_keys or not incompatible.missing_keys:
        raise ValueError("unexpected state mismatch while adding global head")
    if any(not key.startswith("global_head.") for key in incompatible.missing_keys):
        raise ValueError("non-global parameters were missing during model upgrade")
    return upgraded


@torch.no_grad()
def selection_metrics(
    model,
    records: list[dict[str, Any]],
    device: torch.device,
    *,
    amp: bool,
) -> dict[str, object]:
    per_design: dict[str, float] = {}
    for record in records:
        example: TerminalExample = record["example"]
        prediction = predict(model, example, device, amp=amp)
        per_design[str(record["design"])] = aligned_rmsd(
            prediction.mean_nm, example.targets.mean_nm
        )
    values = list(per_design.values())
    return {
        "per_design_target_rmsd_nm": per_design,
        "mean_target_rmsd_nm": float(np.mean(values)),
        "median_target_rmsd_nm": float(np.median(values)),
        "max_target_rmsd_nm": float(np.max(values)),
        "subnanometer_count": int(np.sum(np.asarray(values) < 1.0)),
        "design_count": len(values),
    }


def save_specialized_checkpoint(
    path: Path,
    *,
    model,
    vocabulary,
    source_checkpoint: dict[str, object],
    dataset_sha256: str,
    epoch: int,
    metrics: dict[str, object],
    training_parameters: dict[str, object],
) -> None:
    payload = checkpoint_payload(
        model,
        vocabulary,
        axis_strides=[int(value) for value in source_checkpoint["axis_strides"]],
        dataset_sha256=dataset_sha256,
        target_policy="finite-horizon-all",
        epoch=epoch,
        validation={
            "specialized_mean_target_rmsd_nm": float(metrics["mean_target_rmsd_nm"]),
            "specialized_max_target_rmsd_nm": float(metrics["max_target_rmsd_nm"]),
        },
        training_parameters=training_parameters,
    )
    payload["specialization"] = {
        "schema": SCHEMA,
        "selection_uses_training_designs": True,
        "held_out_design_claim": False,
        "metrics": metrics,
    }
    save_checkpoint(path, payload)


def fit(
    *,
    model,
    vocabulary,
    source_checkpoint: dict[str, object],
    records: list[dict[str, Any]],
    auxiliary_records: list[dict[str, Any]],
    dataset_sha256: str,
    out: Path,
    device: torch.device,
    amp: bool,
    args: argparse.Namespace,
) -> dict[str, object]:
    global_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("global_head.") and parameter.requires_grad
    ]
    base_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("global_head.") and parameter.requires_grad
    ]
    parameter_groups: list[dict[str, object]] = []
    if base_parameters:
        parameter_groups.append({"params": base_parameters, "lr": args.learning_rate})
    if global_parameters:
        parameter_groups.append(
            {
                "params": global_parameters,
                "lr": args.global_head_learning_rate,
            }
        )
    if not parameter_groups:
        raise ValueError("specialized fit has no trainable parameters")
    optimizer = torch.optim.AdamW(
        parameter_groups,
        weight_decay=args.weight_decay,
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    training_parameters: dict[str, object] = {
        "specialized_reference_fit": True,
        "held_out_designs": 0,
        "target_partition": args.target_partition,
        "designs": [str(record["design"]) for record in records],
        "epochs_requested": args.epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "global_head": args.global_head,
        "global_head_learning_rate": args.global_head_learning_rate,
        "freeze_base": args.freeze_base,
        "weight_decay": args.weight_decay,
        "gradient_clip": args.gradient_clip,
        "mean_bond_loss_weight": args.mean_bond_loss_weight,
        "minimum_loss_weight": args.minimum_loss_weight,
        "minimum_bond_loss_weight": args.minimum_bond_loss_weight,
        "rmsf_loss_weight": args.rmsf_loss_weight,
        "rotate": args.rotate,
        "amp": amp,
        "selection": "lexicographic_minimum_(maximum_then_mean)_training_design_rmsd",
        "seed": args.seed,
        "source_checkpoint_sha256": args.checkpoint_sha256,
        "auxiliary_dataset": (
            None if args.auxiliary_dataset is None else str(args.auxiliary_dataset)
        ),
        "auxiliary_dataset_sha256": args.auxiliary_dataset_sha256,
        "auxiliary_lattice": (
            None if args.auxiliary_dataset is None else args.auxiliary_lattice
        ),
        "auxiliary_records": len(auxiliary_records),
        "auxiliary_loss_weight": (
            0.0 if not auxiliary_records else args.auxiliary_loss_weight
        ),
        "auxiliary_examples_per_epoch": (
            0 if not auxiliary_records else args.auxiliary_examples_per_epoch
        ),
    }
    history_path = out / "history.jsonl"
    started = time.perf_counter()
    # Select and report in full precision even when optimization uses H100
    # bfloat16 autocast.
    initial = selection_metrics(model, records, device, amp=False)
    best_key = (
        float(initial["max_target_rmsd_nm"]),
        float(initial["mean_target_rmsd_nm"]),
    )
    best_epoch = 0
    save_specialized_checkpoint(
        out / "best.pt",
        model=model,
        vocabulary=vocabulary,
        source_checkpoint=source_checkpoint,
        dataset_sha256=dataset_sha256,
        epoch=0,
        metrics=initial,
        training_parameters=training_parameters,
    )
    with history_path.open("w", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {"epoch": 0, "elapsed_seconds": 0.0, "selection": initial},
                sort_keys=True,
            )
            + "\n"
        )
    stale_epochs = 0
    epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        order = list(records)
        random.Random(args.seed + epoch).shuffle(order)
        losses: list[float] = []
        auxiliary_order = auxiliary_epoch_records(
            auxiliary_records,
            examples_per_epoch=args.auxiliary_examples_per_epoch,
            epoch=epoch,
            seed=args.seed + 1_000_000,
        )
        auxiliary_losses: list[float] = []
        for label, batch, weight in (
            ("reference", order, 1.0),
            ("auxiliary", auxiliary_order, args.auxiliary_loss_weight),
        ):
            if not batch:
                continue
            for record in batch:
                example: TerminalExample = record["example"]
                if args.rotate:
                    rotation = random_rotation(
                        generator=generator,
                        dtype=example.graph.positions.dtype,
                        device=example.graph.positions.device,
                    )
                    example = rotate_terminal_example(example, rotation)
                value = example.to(device)
                with autocast_context(device, amp):
                    prediction = model(value.graph)
                    loss, _ = terminal_loss(
                        prediction,
                        value.targets,
                        value.graph,
                        architecture="C",
                        mean_bond_weight=args.mean_bond_loss_weight,
                        minimum_weight=args.minimum_loss_weight,
                        minimum_bond_weight=args.minimum_bond_loss_weight,
                        rmsf_weight=args.rmsf_loss_weight,
                    )
                    scaled_loss = loss * weight / len(batch)
                scaled_loss.backward()
                if label == "reference":
                    losses.append(float(loss.detach().cpu()))
                else:
                    auxiliary_losses.append(float(loss.detach().cpu()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
        optimizer.step()

        metrics = selection_metrics(model, records, device, amp=False)
        key = (
            float(metrics["max_target_rmsd_nm"]),
            float(metrics["mean_target_rmsd_nm"]),
        )
        record = {
            "epoch": epoch,
            "train_loss_mean": float(np.mean(losses)),
            "auxiliary_loss_mean": (
                None
                if not auxiliary_losses
                else float(np.mean(auxiliary_losses))
            ),
            "auxiliary_examples": len(auxiliary_order),
            "elapsed_seconds": time.perf_counter() - started,
            "selection": metrics,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        print(
            f"epoch={epoch} loss={record['train_loss_mean']:.6g} "
            f"mean_nm={metrics['mean_target_rmsd_nm']:.6g} "
            f"max_nm={metrics['max_target_rmsd_nm']:.6g} "
            f"subnm={metrics['subnanometer_count']}/{metrics['design_count']}",
            flush=True,
        )
        if key < best_key:
            best_key = key
            best_epoch = epoch
            stale_epochs = 0
            save_specialized_checkpoint(
                out / "best.pt",
                model=model,
                vocabulary=vocabulary,
                source_checkpoint=source_checkpoint,
                dataset_sha256=dataset_sha256,
                epoch=epoch,
                metrics=metrics,
                training_parameters=training_parameters,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break
    result = {
        "schema": SCHEMA,
        "best_epoch": best_epoch,
        "best_max_target_rmsd_nm": best_key[0],
        "best_mean_target_rmsd_nm": best_key[1],
        "epochs_completed": epoch,
        "elapsed_seconds": time.perf_counter() - started,
        "training_parameters": training_parameters,
    }
    atomic_json(out / "training_result.json", result)
    return result


def evaluate(
    *,
    checkpoint: Path,
    records: list[dict[str, Any]],
    out: Path,
    device: torch.device,
    amp: bool,
    timing_repeats: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
    topology_root: Path | None,
) -> dict[str, object]:
    model, _, payload = load_checkpoint(checkpoint, device=device)
    model.eval()
    prediction_root = out / "predictions"
    prediction_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for record in records:
        design = str(record["design"])
        example: TerminalExample = record["example"]
        arrays: dict[str, np.ndarray] = record["arrays"]
        value = example.to(device)
        with torch.no_grad(), autocast_context(device, amp):
            _ = model(value.graph)
        timings: list[float] = []
        for _ in range(timing_repeats):
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.no_grad(), autocast_context(device, amp):
                raw = model(value.graph)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
        prediction = TerminalPrediction(
            mean_nm=raw.mean_nm.detach().float().cpu(),
            rmsf_nm=raw.rmsf_nm.detach().float().cpu(),
            minimum_nm=(
                None
                if raw.minimum_nm is None
                else raw.minimum_nm.detach().float().cpu()
            ),
            global_parameters=(
                None
                if raw.global_parameters is None
                else raw.global_parameters.detach().float().cpu()
            ),
        )
        if prediction.minimum_nm is None:
            raise ValueError("architecture C emitted no minimum")
        positions = prediction.mean_nm.numpy()
        minimum = prediction.minimum_nm.numpy()
        target_all = arrays["mean_all_nm"]
        topology_path = (
            Path(record["record"]["input_gsd"])
            if topology_root is None
            else topology_root / f"{design}.gsd"
        )
        if sha256(topology_path) != record["record"]["input_gsd_sha256"]:
            raise ValueError(f"{design}: evaluation topology hash changed")
        topology = one_frame(topology_path)
        prediction_path = prediction_root / f"{design}.gsd"
        write_prediction_gsd(
            prediction_path,
            topology_frame=topology,
            positions=positions,
        )
        row: dict[str, object] = {
            "design": design,
            "particles": int(record["record"]["particles"]),
            "prediction_fit_target_rmsd_nm": aligned_rmsd(
                positions, arrays["mean_fit_nm"]
            ),
            "prediction_check_target_rmsd_nm": aligned_rmsd(
                positions, arrays["mean_check_nm"]
            ),
            "prediction_all_target_rmsd_nm": aligned_rmsd(positions, target_all),
            "prediction_all_target_base_rmsd_nm": aligned_rmsd(
                positions[arrays["base_mask"]], target_all[arrays["base_mask"]]
            ),
            "minimum_all_target_rmsd_nm": aligned_rmsd(
                minimum, arrays["minimum_all_nm"]
            ),
            "rmsf_all_rmse_nm": float(
                np.sqrt(
                    np.mean((prediction.rmsf_nm.numpy() - arrays["rmsf_all_nm"]) ** 2)
                )
            ),
            "fit_check_target_rmsd_nm": aligned_rmsd(
                arrays["mean_fit_nm"], arrays["mean_check_nm"]
            ),
            "inference_seconds_median": float(np.median(timings)),
            "prediction_gsd": str(prediction_path.relative_to(out)),
            "prediction_gsd_sha256": sha256(prediction_path),
            **geometry_metrics(topology, positions, target_all),
        }
        if prediction.global_parameters is not None:
            parameters = prediction.global_parameters.numpy()
            if model.config.global_head == "principal_twist":
                row.update(
                    {
                        "global_principal_scale_0": float(parameters[0]),
                        "global_principal_scale_1": float(parameters[1]),
                        "global_principal_scale_2": float(parameters[2]),
                        "global_twist_per_nm": float(parameters[3]),
                    }
                )
            else:
                row.update(
                    {
                        "global_parameter_count": len(parameters),
                        "global_parameter_l2_nm": float(
                            np.linalg.vector_norm(parameters)
                        ),
                        "global_parameter_max_abs_nm": float(
                            np.max(np.abs(parameters))
                        ),
                    }
                )
        rows.append(row)
    write_tsv(out / "per_design.tsv", rows)
    metric_fields = (
        "prediction_fit_target_rmsd_nm",
        "prediction_check_target_rmsd_nm",
        "prediction_all_target_rmsd_nm",
        "prediction_all_target_base_rmsd_nm",
        "minimum_all_target_rmsd_nm",
        "rmsf_all_rmse_nm",
        "fit_check_target_rmsd_nm",
        "bond_length_abs_error_nm_mean",
        "bond_length_abs_error_nm_p99",
        "angle_abs_error_deg_mean",
        "angle_abs_error_deg_p99",
        "collinear_below_170_fraction",
        "inference_seconds_median",
    )
    rng = np.random.default_rng(bootstrap_seed)
    metrics = {
        field: bootstrap_interval(
            (float(row[field]) for row in rows),
            rng=rng,
            samples=bootstrap_samples,
        )
        for field in metric_fields
    }
    summary = {
        "schema": "origamisim.cg3b_reference_c_specialization_evaluation/v1",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_epoch": payload["epoch"],
        "designs": len(rows),
        "subnanometer_count_fit": sum(
            float(row["prediction_fit_target_rmsd_nm"]) < 1.0 for row in rows
        ),
        "subnanometer_count_check": sum(
            float(row["prediction_check_target_rmsd_nm"]) < 1.0 for row in rows
        ),
        "subnanometer_count_all": sum(
            float(row["prediction_all_target_rmsd_nm"]) < 1.0 for row in rows
        ),
        "metrics": metrics,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
    }
    atomic_json(out / "summary.json", summary)
    return summary


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", required=True, type=Path)
    value.add_argument("--checkpoint", required=True, type=Path)
    value.add_argument("--out", required=True, type=Path)
    value.add_argument("--topology-root", type=Path)
    value.add_argument("--auxiliary-dataset", type=Path)
    value.add_argument(
        "--auxiliary-lattice",
        choices=("all", "square", "honeycomb"),
        default="all",
    )
    value.add_argument("--auxiliary-loss-weight", type=float, default=0.25)
    value.add_argument("--auxiliary-examples-per-epoch", type=int, default=0)
    value.add_argument("--design", action="append", choices=EXPECTED_DESIGNS)
    value.add_argument("--target-partition", choices=TARGET_PARTITIONS, default="all")
    value.add_argument("--epochs", type=int, default=240)
    value.add_argument("--patience", type=int, default=40)
    value.add_argument("--learning-rate", type=float, default=5e-5)
    value.add_argument(
        "--global-head",
        choices=("none", "principal-twist", "body-quartic"),
        default="none",
    )
    value.add_argument("--global-head-learning-rate", type=float, default=5e-3)
    value.add_argument(
        "--freeze-base", action=argparse.BooleanOptionalAction, default=False
    )
    value.add_argument("--weight-decay", type=float, default=1e-6)
    value.add_argument("--gradient-clip", type=float, default=1.0)
    value.add_argument("--mean-bond-loss-weight", type=float, default=0.5)
    value.add_argument("--minimum-loss-weight", type=float, default=1.0)
    value.add_argument("--minimum-bond-loss-weight", type=float, default=0.5)
    value.add_argument("--rmsf-loss-weight", type=float, default=0.1)
    value.add_argument("--timing-repeats", type=int, default=5)
    value.add_argument("--bootstrap-samples", type=int, default=10_000)
    value.add_argument("--bootstrap-seed", type=int, default=20260731)
    value.add_argument("--seed", type=int, default=20260731)
    value.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    value.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    value.add_argument("--rotate", action=argparse.BooleanOptionalAction, default=True)
    value.add_argument("--allow-local-test", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.epochs < 1 or args.patience < 1 or args.timing_repeats < 1:
        raise SystemExit("epochs, patience, and timing repeats must be positive")
    if args.bootstrap_samples < 100:
        raise SystemExit("bootstrap samples must be at least 100")
    weights = (
        args.mean_bond_loss_weight,
        args.minimum_loss_weight,
        args.minimum_bond_loss_weight,
        args.rmsf_loss_weight,
    )
    if (
        min(weights) < 0
        or args.learning_rate <= 0
        or args.global_head_learning_rate <= 0
        or args.weight_decay < 0
        or args.auxiliary_loss_weight <= 0
        or args.auxiliary_examples_per_epoch < 0
    ):
        raise SystemExit("optimizer and loss weights must be nonnegative")
    if args.freeze_base and args.global_head == "none":
        raise SystemExit("--freeze-base requires a global head")
    if args.auxiliary_dataset is None and (
        args.auxiliary_lattice != "all" or args.auxiliary_examples_per_epoch != 0
    ):
        raise SystemExit("auxiliary selection options require --auxiliary-dataset")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    amp = bool(args.amp and device.type == "cuda")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    dataset_path = args.dataset.resolve()
    checkpoint_path = args.checkpoint.resolve()
    topology_root = None if args.topology_root is None else args.topology_root.resolve()
    if topology_root is not None and not topology_root.is_dir():
        raise SystemExit(f"topology root is not a directory: {topology_root}")
    args.checkpoint_sha256 = sha256(checkpoint_path)
    selected = set(args.design or EXPECTED_DESIGNS)
    dataset, records = read_reference_dataset(
        dataset_path,
        target_partition=args.target_partition,
        selected_designs=selected,
    )
    model, vocabulary, source_checkpoint = load_checkpoint(
        checkpoint_path, device=device
    )
    if model.config.architecture != "C":
        raise SystemExit("reference specialization requires architecture C")
    if args.global_head in ("principal-twist", "body-quartic"):
        model = add_global_head(model, global_head=args.global_head, device=device)
    elif model.config.global_head != "none":
        raise SystemExit("source checkpoint global head differs from requested fit")
    if args.freeze_base:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("global_head."))
    if list(source_checkpoint["axis_strides"]) != list(dataset.get("axis_strides", [])):
        # The reference manifest intentionally inherits the source model graph
        # contract but does not duplicate axis_strides in older audit versions.
        if "axis_strides" in dataset:
            raise SystemExit("reference graph contract differs from checkpoint")

    auxiliary_records: list[dict[str, Any]] = []
    args.auxiliary_dataset_sha256 = None
    if args.auxiliary_dataset is not None:
        auxiliary_path = args.auxiliary_dataset.resolve()
        args.auxiliary_dataset = auxiliary_path
        args.auxiliary_dataset_sha256 = sha256(auxiliary_path)
        _, auxiliary_records = read_auxiliary_dataset(
            auxiliary_path,
            lattice=args.auxiliary_lattice,
            vocabulary=vocabulary,
            axis_strides=[int(value) for value in source_checkpoint["axis_strides"]],
        )

    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"refusing existing output root: {out}")
    staging = out.parent / f".{out.name}.tmp-{os.environ.get('SLURM_JOB_ID', 'local')}"
    if staging.exists():
        raise SystemExit(f"refusing existing staging root: {staging}")
    staging.mkdir(parents=True)
    fit(
        model=model,
        vocabulary=vocabulary,
        source_checkpoint=source_checkpoint,
        records=records,
        auxiliary_records=auxiliary_records,
        dataset_sha256=sha256(dataset_path),
        out=staging,
        device=device,
        amp=amp,
        args=args,
    )
    summary = evaluate(
        checkpoint=staging / "best.pt",
        records=records,
        out=staging,
        device=device,
        amp=False,
        timing_repeats=args.timing_repeats,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        topology_root=topology_root,
    )
    atomic_json(
        staging / "run.json",
        {
            "schema": SCHEMA,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "dataset": str(dataset_path),
            "dataset_sha256": sha256(dataset_path),
            "source_checkpoint": str(checkpoint_path),
            "source_checkpoint_sha256": args.checkpoint_sha256,
            "auxiliary_dataset": (
                None if args.auxiliary_dataset is None else str(args.auxiliary_dataset)
            ),
            "auxiliary_dataset_sha256": args.auxiliary_dataset_sha256,
            "auxiliary_lattice": (
                None if args.auxiliary_dataset is None else args.auxiliary_lattice
            ),
            "auxiliary_records": len(auxiliary_records),
            "auxiliary_loss_weight": (
                0.0 if not auxiliary_records else args.auxiliary_loss_weight
            ),
            "auxiliary_examples_per_epoch": (
                0 if not auxiliary_records else args.auxiliary_examples_per_epoch
            ),
            "selected_designs": [str(record["design"]) for record in records],
            "target_partition": args.target_partition,
            "topology_root": None if topology_root is None else str(topology_root),
            "held_out_designs": 0,
            "selection_uses_training_designs": True,
            "evaluation_summary": summary,
        },
    )
    staging.replace(out)
    print(
        f"REFERENCE_C_SPECIALIZATION_DONE out={out} "
        f"subnm={summary['subnanometer_count_all']}/{summary['designs']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
