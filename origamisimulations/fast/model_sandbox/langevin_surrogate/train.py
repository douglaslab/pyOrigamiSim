#!/usr/bin/env python3
"""Train one capacity-matched terminal-Langevin A, B, or C arm under Slurm."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from model_sandbox.minimizer_surrogate.data import (
    aligned_rmsd,
    load_vocabulary,
    random_rotation,
    sha256,
)
from model_sandbox.minimizer_surrogate.runtime import require_scheduler

from .checkpoint import checkpoint_payload, save_checkpoint
from .data import (
    NATIVE_INPUT_EVALUATION_UNIT,
    TARGET_POLICIES,
    TargetPolicy,
    identity_training_weights,
    identity_weighted_mean,
    load_terminal_cache,
    read_terminal_dataset,
    rotate_terminal_example,
    select_target_policy,
    training_example_for_architecture,
)
from .model import (
    Architecture,
    TerminalSurrogate,
    TerminalSurrogateConfig,
    terminal_loss,
)


class TerminalStore:
    def __init__(self, root: Path):
        self.root = root
        self.cache: dict[str, object] = {}

    def load(self, record: dict[str, object]):
        key = str(record["cache"])
        if key not in self.cache:
            self.cache[key] = load_terminal_cache(self.root / key)
        return self.cache[key]


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True)


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


@torch.no_grad()
def validate(
    model: TerminalSurrogate,
    records: list[dict[str, object]],
    store: TerminalStore,
    device: torch.device,
    *,
    amp: bool,
    mean_bond_weight: float,
    minimum_weight: float,
    minimum_bond_weight: float,
    rmsf_weight: float,
) -> dict[str, float]:
    model.eval()
    metrics: dict[str, list[float]] = {
        "loss": [],
        "prediction_mean_rmsd_nm": [],
        "frame0_mean_rmsd_nm": [],
        "phase1_mean_rmsd_nm": [],
        "prediction_mean_base_rmsd_nm": [],
        "rmsf_rmse_nm": [],
        "rmsf_mae_nm": [],
    }
    if model.config.architecture == "C":
        metrics["prediction_minimum_rmsd_nm"] = []
    for record in records:
        cached = store.load(record)
        example = training_example_for_architecture(
            cached, model.config.architecture
        ).to(device)
        graph = example.graph
        targets = example.targets
        with autocast_context(device, amp):
            prediction = model(graph)
            loss, _ = terminal_loss(
                prediction,
                targets,
                graph,
                architecture=model.config.architecture,
                mean_bond_weight=mean_bond_weight,
                minimum_weight=minimum_weight,
                minimum_bond_weight=minimum_bond_weight,
                rmsf_weight=rmsf_weight,
            )
        metrics["loss"].append(float(loss.detach().cpu()))
        metrics["prediction_mean_rmsd_nm"].append(
            aligned_rmsd(prediction.mean_nm, targets.mean_nm)
        )
        metrics["frame0_mean_rmsd_nm"].append(
            aligned_rmsd(cached.graph.positions, cached.targets.mean_nm)
        )
        if targets.minimum_nm is None:
            raise ValueError("terminal cache has no phase-1 minimum")
        metrics["phase1_mean_rmsd_nm"].append(
            aligned_rmsd(targets.minimum_nm, targets.mean_nm)
        )
        base = graph.particle_is_base
        metrics["prediction_mean_base_rmsd_nm"].append(
            aligned_rmsd(prediction.mean_nm[base], targets.mean_nm[base])
        )
        rmsf_error = prediction.rmsf_nm.float() - targets.rmsf_nm.float()
        metrics["rmsf_rmse_nm"].append(
            float(torch.sqrt(torch.mean(rmsf_error**2)).cpu())
        )
        metrics["rmsf_mae_nm"].append(float(torch.mean(torch.abs(rmsf_error)).cpu()))
        if model.config.architecture == "C":
            if prediction.minimum_nm is None:
                raise ValueError("architecture C emitted no minimum")
            metrics["prediction_minimum_rmsd_nm"].append(
                aligned_rmsd(prediction.minimum_nm, targets.minimum_nm)
            )
    return {
        key: identity_weighted_mean(values, records)
        for key, values in metrics.items()
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--dataset", required=True, type=Path)
    value.add_argument("--out", required=True, type=Path)
    value.add_argument("--architecture", required=True, choices=("A", "B", "C"))
    value.add_argument("--target-policy", required=True, choices=TARGET_POLICIES)
    value.add_argument("--epochs", type=int, default=80)
    value.add_argument("--patience", type=int, default=12)
    value.add_argument("--learning-rate", type=float, default=2e-4)
    value.add_argument("--weight-decay", type=float, default=1e-5)
    value.add_argument("--gradient-accumulation", type=int, default=4)
    value.add_argument("--gradient-clip", type=float, default=1.0)
    value.add_argument("--mean-bond-loss-weight", type=float, default=0.5)
    value.add_argument("--minimum-loss-weight", type=float, default=1.0)
    value.add_argument("--minimum-bond-loss-weight", type=float, default=0.5)
    value.add_argument("--rmsf-loss-weight", type=float, default=0.1)
    value.add_argument("--hidden-dim", type=int, default=96)
    value.add_argument("--edge-dim", type=int, default=32)
    value.add_argument("--trunk-layers", type=int, default=4)
    value.add_argument("--max-coordinate-step-nm", type=float, default=2.0)
    value.add_argument("--dropout", type=float, default=0.0)
    value.add_argument("--seed", type=int, default=20260731)
    value.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    value.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True
    )
    value.add_argument(
        "--rotate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply one matched random rotation to input, mean, and minimum",
    )
    value.add_argument("--allow-local-test", action="store_true")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.epochs < 1 or args.patience < 1 or args.gradient_accumulation < 1:
        raise SystemExit("epochs, patience, and gradient accumulation must be positive")
    loss_weights = (
        args.mean_bond_loss_weight,
        args.minimum_loss_weight,
        args.minimum_bond_loss_weight,
        args.rmsf_loss_weight,
    )
    if min(loss_weights) < 0:
        raise SystemExit("terminal loss weights must be nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    amp = bool(args.amp and device.type == "cuda")

    dataset_path = args.dataset.resolve()
    dataset_root = dataset_path.parent
    dataset = read_terminal_dataset(dataset_path)
    target_policy: TargetPolicy = args.target_policy
    records = select_target_policy(dataset, target_policy)
    train_records = [record for record in records if record["split"] == "train"]
    validation_records = [
        record for record in records if record["split"] == "validation"
    ]
    vocabulary = load_vocabulary(dataset_root / str(dataset["vocabulary"]))

    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    augmentation_generator = torch.Generator(device="cpu")
    augmentation_generator.manual_seed(args.seed)

    architecture: Architecture = args.architecture
    config = TerminalSurrogateConfig(
        node_type_count=len(vocabulary.node_types),
        edge_type_count=len(vocabulary.edge_types),
        architecture=architecture,
        hidden_dim=args.hidden_dim,
        edge_dim=args.edge_dim,
        trunk_layers=args.trunk_layers,
        head_layer_budget=2,
        max_coordinate_step_nm=args.max_coordinate_step_nm,
        dropout=args.dropout,
    )
    model = TerminalSurrogate(config).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    capacity_counts = {}
    for comparison_architecture in ("A", "B", "C"):
        comparison_config = TerminalSurrogateConfig.from_dict(
            config.to_dict() | {"architecture": comparison_architecture}
        )
        comparison = TerminalSurrogate(comparison_config)
        capacity_counts[comparison_architecture] = sum(
            parameter.numel() for parameter in comparison.parameters()
        )
    if set(capacity_counts.values()) != {parameter_count}:
        raise RuntimeError("A/B/C parameter capacity differs")
    alternate_count = capacity_counts["C" if architecture != "C" else "B"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    store = TerminalStore(dataset_root)
    training_weights = identity_training_weights(train_records)
    training_parameters = {
        "epochs_requested": args.epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "gradient_accumulation": args.gradient_accumulation,
        "gradient_clip": args.gradient_clip,
        "mean_bond_loss_weight": args.mean_bond_loss_weight,
        "minimum_loss_weight": args.minimum_loss_weight,
        "minimum_bond_loss_weight": args.minimum_bond_loss_weight,
        "rmsf_loss_weight": args.rmsf_loss_weight,
        "input_definition": (
            "true_phase1_minimum" if architecture == "A" else "native_frame0"
        ),
        "validation_unit": NATIVE_INPUT_EVALUATION_UNIT,
        "training_weighting": "uniform_unique_native_input",
        "rotate": args.rotate,
        "amp": amp,
    }
    dataset_digest = sha256(dataset_path)
    metadata = {
        "schema": "origamisim.cg3b_terminal_surrogate_training/v1",
        "dataset": str(dataset_path),
        "dataset_sha256": dataset_digest,
        "target_definition": dataset["target_definition"],
        "target_policy": target_policy,
        "architecture": architecture,
        "model_config": config.to_dict(),
        "parameter_count": parameter_count,
        "capacity_matched_alternate_parameter_count": alternate_count,
        "capacity_matched_architecture_parameter_counts": capacity_counts,
        "train_records": len(train_records),
        "train_unique_native_inputs": len(
            {str(record["input_gsd_sha256"]) for record in train_records}
        ),
        "validation_records": len(validation_records),
        "validation_unique_native_inputs": len(
            {str(record["input_gsd_sha256"]) for record in validation_records}
        ),
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "training_parameters": training_parameters,
    }
    atomic_json(out / "training_metadata.json", metadata)

    best_rmsd = math.inf
    best_epoch = 0
    stale_epochs = 0
    history_path = out / "history.jsonl"
    started = time.perf_counter()
    epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        order = list(train_records)
        random.Random(args.seed + epoch).shuffle(order)
        running: list[float] = []
        for step, record in enumerate(order, start=1):
            example = training_example_for_architecture(
                store.load(record), architecture
            )
            if args.rotate:
                rotation = random_rotation(
                    generator=augmentation_generator,
                    dtype=example.graph.positions.dtype,
                    device=example.graph.positions.device,
                )
                example = rotate_terminal_example(example, rotation)
            example = example.to(device)
            with autocast_context(device, amp):
                prediction = model(example.graph)
                loss, _ = terminal_loss(
                    prediction,
                    example.targets,
                    example.graph,
                    architecture=architecture,
                    mean_bond_weight=args.mean_bond_loss_weight,
                    minimum_weight=args.minimum_loss_weight,
                    minimum_bond_weight=args.minimum_bond_loss_weight,
                    rmsf_weight=args.rmsf_loss_weight,
                )
                key = (str(record["design_id"]), int(record["seed"]))
                scaled_loss = (
                    loss
                    * training_weights[key]
                    / args.gradient_accumulation
                )
            scaled_loss.backward()
            running.append(float(loss.detach().cpu()))
            should_step = step % args.gradient_accumulation == 0 or step == len(order)
            if should_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        validation = validate(
            model,
            validation_records,
            store,
            device,
            amp=amp,
            mean_bond_weight=args.mean_bond_loss_weight,
            minimum_weight=args.minimum_loss_weight,
            minimum_bond_weight=args.minimum_bond_loss_weight,
            rmsf_weight=args.rmsf_loss_weight,
        )
        epoch_record = {
            "epoch": epoch,
            "train_loss": identity_weighted_mean(running, order),
            "validation": validation,
            "elapsed_seconds": time.perf_counter() - started,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_record, sort_keys=True) + "\n")
        print(
            f"epoch={epoch} architecture={architecture} "
            f"train_loss={epoch_record['train_loss']:.6g} "
            f"val_mean_rmsd_nm={validation['prediction_mean_rmsd_nm']:.6g}",
            flush=True,
        )
        if validation["prediction_mean_rmsd_nm"] < best_rmsd:
            best_rmsd = validation["prediction_mean_rmsd_nm"]
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(
                out / "best.pt",
                checkpoint_payload(
                    model,
                    vocabulary,
                    axis_strides=[int(value) for value in dataset["axis_strides"]],
                    dataset_sha256=dataset_digest,
                    target_policy=target_policy,
                    epoch=epoch,
                    validation=validation,
                    training_parameters=training_parameters,
                ),
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    result = {
        **metadata,
        "best_epoch": best_epoch,
        "best_validation_mean_rmsd_nm": best_rmsd,
        "epochs_completed": epoch,
        "elapsed_seconds": time.perf_counter() - started,
        "checkpoint": "best.pt",
    }
    atomic_json(out / "training_result.json", result)
    print(f"best epoch {best_epoch}: validation mean RMSD {best_rmsd:.6g} nm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
