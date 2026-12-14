#!/usr/bin/env python3
"""Train the native-GSD CG3B minimizer surrogate on an Expanse compute node."""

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

from .checkpoint import checkpoint_payload, save_checkpoint
from .data import (
    aligned_rmsd,
    load_graph_cache,
    load_vocabulary,
    random_rotation,
    rotate_example,
    sha256,
)
from .model import MinimizerSurrogate, SurrogateConfig, coordinate_loss
from .runtime import require_scheduler
from .prepare_dataset import SPLIT_IDENTITY_FIELDS


NATIVE_INPUT_EVALUATION_UNIT = "unique_native_input_gsd_sha256"


class GraphStore:
    def __init__(self, root: Path):
        self.root = root
        self.cache: dict[str, object] = {}

    def load(self, record: dict[str, object]):
        key = str(record["cache"])
        if key not in self.cache:
            self.cache[key] = load_graph_cache(self.root / key)
        return self.cache[key]


def identity_weighted_mean(
    values: list[float], records: list[dict[str, object]]
) -> float:
    if len(values) != len(records) or not values:
        raise ValueError("identity-weighted values and records must align")
    grouped: dict[str, list[float]] = {}
    for value, record in zip(values, records, strict=True):
        identity = str(record.get("input_gsd_sha256") or record["design_id"])
        grouped.setdefault(identity, []).append(value)
    return float(np.mean([np.mean(group) for group in grouped.values()]))


def read_dataset(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != "origamisim.cg3b_minimizer_surrogate_dataset/v2":
        raise ValueError(f"{path} is not a supported dataset manifest")
    records = value.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} carries no dataset records")
    return value


def assert_no_group_leakage(records: list[dict[str, object]]) -> None:
    def assert_key(field: str, label: str) -> None:
        observed: dict[str, str] = {}
        for row in records:
            value = str(row.get(field) or "")
            if not value:
                continue
            split = str(row["split"])
            prior = observed.setdefault(value, split)
            if prior != split:
                raise ValueError(
                    f"{label} {value!r} appears in both {prior} and {split}"
                )

    assert_key("group_id", "source group")
    assert_key("split_group_id", "linked split group")
    for field in SPLIT_IDENTITY_FIELDS:
        assert_key(field, field)


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=True,
    )


@torch.no_grad()
def validate(
    model: MinimizerSurrogate,
    records: list[dict[str, object]],
    store: GraphStore,
    device: torch.device,
    *,
    amp: bool,
    bond_weight: float,
) -> dict[str, float]:
    model.eval()
    prediction_rmsd: list[float] = []
    identity_rmsd: list[float] = []
    losses: list[float] = []
    for row in records:
        graph = store.load(row).to(device)
        with autocast_context(device, amp):
            prediction = model(graph)
            loss, _ = coordinate_loss(
                prediction,
                graph,
                bond_weight=bond_weight,
            )
        prediction_rmsd.append(aligned_rmsd(prediction, graph.target))
        identity_rmsd.append(aligned_rmsd(graph.positions, graph.target))
        losses.append(float(loss.detach().cpu()))
    return {
        "loss": identity_weighted_mean(losses, records),
        "prediction_rmsd_nm": identity_weighted_mean(prediction_rmsd, records),
        "identity_rmsd_nm": identity_weighted_mean(identity_rmsd, records),
        "improvement_nm": identity_weighted_mean(
            [
                identity - prediction
                for identity, prediction in zip(
                    identity_rmsd, prediction_rmsd, strict=True
                )
            ],
            records,
        ),
    }


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--bond-loss-weight", type=float, default=0.5)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--edge-dim", type=int, default=32)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--max-coordinate-step-nm", type=float, default=2.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--rotate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply matched random rotations to input and target",
    )
    parser.add_argument("--allow-local-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_scheduler(allow_local_test=args.allow_local_test)
    if args.epochs < 1 or args.patience < 1:
        raise SystemExit("--epochs and --patience must be positive")
    if args.gradient_accumulation < 1:
        raise SystemExit("--gradient-accumulation must be positive")
    if args.bond_loss_weight < 0:
        raise SystemExit("--bond-loss-weight must be nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    amp = bool(args.amp and device.type == "cuda")

    dataset_path = args.dataset.resolve()
    dataset_root = dataset_path.parent
    dataset = read_dataset(dataset_path)
    records = dataset["records"]
    assert_no_group_leakage(records)
    train_records = [row for row in records if row["split"] == "train"]
    validation_records = [row for row in records if row["split"] == "validation"]
    if not train_records or not validation_records:
        raise SystemExit("training and validation splits must both be nonempty")
    vocabulary = load_vocabulary(dataset_root / dataset["vocabulary"])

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

    config = SurrogateConfig(
        node_type_count=len(vocabulary.node_types),
        edge_type_count=len(vocabulary.edge_types),
        hidden_dim=args.hidden_dim,
        edge_dim=args.edge_dim,
        layers=args.layers,
        max_coordinate_step_nm=args.max_coordinate_step_nm,
        dropout=args.dropout,
    )
    model = MinimizerSurrogate(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    store = GraphStore(dataset_root)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    training_parameters = {
        "epochs_requested": args.epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "gradient_accumulation": args.gradient_accumulation,
        "gradient_clip": args.gradient_clip,
        "bond_loss_weight": args.bond_loss_weight,
        "validation_unit": NATIVE_INPUT_EVALUATION_UNIT,
        "rotate": args.rotate,
        "amp": amp,
    }
    metadata = {
        "schema": "origamisim.cg3b_minimizer_surrogate_training/v1",
        "dataset": str(dataset_path),
        "dataset_sha256": sha256(dataset_path),
        "model_config": config.to_dict(),
        "parameter_count": parameter_count,
        "train_examples": len(train_records),
        "validation_examples": len(validation_records),
        "validation_unique_native_inputs": len(
            {str(row["input_gsd_sha256"]) for row in validation_records}
        ),
        "validation_unit": NATIVE_INPUT_EVALUATION_UNIT,
        "seed": args.seed,
        "device": str(device),
        "amp": amp,
        "rotate": args.rotate,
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
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        order = list(train_records)
        random.Random(args.seed + epoch).shuffle(order)
        running: list[float] = []
        for step, row in enumerate(order, start=1):
            graph = store.load(row)
            if args.rotate:
                rotation = random_rotation(
                    generator=augmentation_generator,
                    dtype=graph.positions.dtype,
                    device=graph.positions.device,
                )
                graph = rotate_example(graph, rotation)
            graph = graph.to(device)
            with autocast_context(device, amp):
                prediction = model(graph)
                loss, _ = coordinate_loss(
                    prediction,
                    graph,
                    bond_weight=args.bond_loss_weight,
                )
                scaled_loss = loss / args.gradient_accumulation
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
            bond_weight=args.bond_loss_weight,
        )
        epoch_record = {
            "epoch": epoch,
            "train_loss": float(np.mean(running)),
            "validation": validation,
            "elapsed_seconds": time.perf_counter() - start,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_record, sort_keys=True) + "\n")
        print(
            f"epoch={epoch} train_loss={epoch_record['train_loss']:.6g} "
            f"val_rmsd_nm={validation['prediction_rmsd_nm']:.6g} "
            f"identity_nm={validation['identity_rmsd_nm']:.6g}",
            flush=True,
        )

        if validation["prediction_rmsd_nm"] < best_rmsd:
            best_rmsd = validation["prediction_rmsd_nm"]
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(
                out / "best.pt",
                checkpoint_payload(
                    model,
                    vocabulary,
                    axis_strides=dataset["axis_strides"],
                    dataset_sha256=metadata["dataset_sha256"],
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
        "best_validation_rmsd_nm": best_rmsd,
        "epochs_completed": epoch,
        "elapsed_seconds": time.perf_counter() - start,
        "checkpoint": "best.pt",
    }
    atomic_json(out / "training_result.json", result)
    print(f"best epoch {best_epoch}: validation RMSD {best_rmsd:.6g} nm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
