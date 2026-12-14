#!/usr/bin/env python3
"""Predict a minimized CG3B snapshot from frame 0 of a native GSD."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import time

import gsd.hoomd
import numpy as np
import torch

from .checkpoint import load_checkpoint
from .data import load_graph_input, sha256
from .runtime import require_scheduler


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_prediction(
    source: Path,
    destination: Path,
    positions: np.ndarray,
    *,
    frame_index: int,
) -> None:
    with gsd.hoomd.open(str(source), mode="r") as trajectory:
        frame = copy.deepcopy(trajectory[frame_index])
    if positions.shape != (int(frame.particles.N), 3):
        raise ValueError("predicted position count does not match source frame")
    if not np.isfinite(positions).all():
        raise ValueError("prediction contains non-finite positions")
    frame.particles.position = np.asarray(positions, dtype=np.float32)
    frame.particles.image = np.zeros_like(
        np.asarray(frame.particles.image), dtype=np.int32
    )
    frame.configuration.step = 0

    # Keep the snapshot directly loadable even when a prediction expands past
    # the original box. The simulator's --cg-init-coords path consumes only
    # positions, but a valid standalone GSD is less surprising downstream.
    box = np.asarray(frame.configuration.box, dtype=np.float64).copy()
    if np.allclose(box[3:6], 0.0):
        required = 2.0 * np.max(np.abs(positions), axis=0) + 4.0
        box[:3] = np.maximum(box[:3], required)
        frame.configuration.box = box

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with gsd.hoomd.open(str(temporary), mode="w") as output:
        output.append(frame)
    os.replace(temporary, destination)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--allow-local-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_scheduler(allow_local_test=args.allow_local_test)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    checkpoint = args.checkpoint.resolve()
    source = args.input.resolve()
    destination = args.out.resolve()
    if destination.exists():
        raise SystemExit(f"refusing to overwrite prediction: {destination}")

    model, vocabulary, payload = load_checkpoint(checkpoint, device=device)
    graph = load_graph_input(
        source,
        vocabulary,
        frame_index=args.frame,
        axis_strides=payload["axis_strides"],
    ).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        prediction = model(graph)
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - started
    positions = prediction.detach().float().cpu().numpy()
    write_prediction(source, destination, positions, frame_index=args.frame)
    metadata = {
        "schema": "origamisim.cg3b_minimizer_prediction/v1",
        "source_gsd": str(source),
        "source_gsd_sha256": sha256(source),
        "source_frame": args.frame,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_epoch": payload["epoch"],
        "dataset_sha256": payload["dataset_sha256"],
        "prediction_gsd": str(destination),
        "prediction_gsd_sha256": sha256(destination),
        "particles": int(positions.shape[0]),
        "inference_seconds": inference_seconds,
        "device": str(device),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    atomic_json(destination.with_suffix(".json"), metadata)
    print(
        f"{destination}: {positions.shape[0]} particles, "
        f"inference={inference_seconds:.6f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
