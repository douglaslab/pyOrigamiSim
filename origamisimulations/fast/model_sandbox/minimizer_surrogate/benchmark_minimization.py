#!/usr/bin/env python3
"""Run paired native-start and model-start CG3B minimizations on Expanse."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time

import gsd.hoomd
import numpy as np
import torch

from .checkpoint import load_checkpoint
from .data import (
    aligned_rmsd,
    load_graph_cache,
    load_graph_input,
    sha256,
    unwrap_positions,
)
from .predict import write_prediction
from .runtime import require_scheduler
from .train import read_dataset


BENCHMARK_ROUTE_OPTIONS = frozenset(
    {
        "-rb",
        "--rbljbuffer",
        "-cg",
        "--cg-route-policy",
        "-cgfsteps",
        "--cglangevindt",
    }
)
BENCHMARK_ROUTE_OVERRIDES = (
    "-rb",
    "skip",
    "-cg",
    "minimize",
    "--cg-route-policy",
    "exact",
    "-cgfsteps",
    "0",
)
PHASE_TIME_PATTERN = re.compile(
    r"\[T\+\s*(?P<seconds>[0-9]+(?:\.[0-9]+)?)s\].*"
    r"PHASE:\s*(?P<label>.+)$"
)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return value


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def append_jsonl(path: Path, value: object) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def stage_timing(path: Path) -> tuple[float, int, int | None]:
    if not path.is_file():
        return float("nan"), 0, None
    seconds = 0.0
    calls = 0
    executed_steps = 0
    all_steps_recorded = True
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["stage"] == "cg_fire":
                status = row.get("status", "ok")
                if status not in ("", "ok"):
                    raise ValueError(
                        f"{path} contains a CG FIRE stage with status {status!r}"
                    )
                seconds += float(row["seconds"])
                calls += 1
                recorded = row.get("executed_steps", "")
                if recorded == "":
                    all_steps_recorded = False
                else:
                    executed_steps += int(recorded)
    return seconds, calls, executed_steps if all_steps_recorded else None


def cg_protocol_phase_seconds(path: Path) -> float:
    """Read the elapsed CG minimization interval from H710 phase markers."""

    if not path.is_file():
        return float("nan")
    starts: list[float] = []
    ends: list[float] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = PHASE_TIME_PATTERN.search(line)
            if match is None:
                continue
            label = match.group("label")
            seconds = float(match.group("seconds"))
            if label.startswith("CG3B protocol start"):
                starts.append(seconds)
            elif label == "CG3B protocol done":
                ends.append(seconds)
    if len(starts) != 1 or len(ends) != 1 or ends[0] < starts[0]:
        return float("nan")
    return ends[0] - starts[0]


def ordered_arms(design: str, replicate: int) -> tuple[str, str]:
    """Alternate order within design and balance the first arm across designs."""

    parity = hashlib.sha256(design.encode("utf-8")).digest()[0] % 2
    if (replicate + parity) % 2 == 0:
        return ("native", "predicted")
    return ("predicted", "native")


def benchmark_protocol_flags(protocol_flags: list[str]) -> list[str]:
    """Apply the phase-1-only route without retaining incompatible no-ops."""

    if "--cg-legacy-rng" in protocol_flags:
        raise ValueError(
            "benchmark protocol flags request legacy CG RNG, but this paired "
            "benchmark is defined to use native H710 RNG"
        )
    for flag in protocol_flags:
        if flag == "--cg-init-coords" or flag.startswith("--cg-init-coords="):
            raise ValueError(
                "benchmark protocol flags must not provide --cg-init-coords"
            )

    retained: list[str] = []
    index = 0
    while index < len(protocol_flags):
        flag = protocol_flags[index]
        matching_option = next(
            (
                option
                for option in BENCHMARK_ROUTE_OPTIONS
                if flag == option or flag.startswith(f"{option}=")
            ),
            None,
        )
        if matching_option is None:
            retained.append(flag)
            index += 1
            continue
        if flag == matching_option:
            if index + 1 >= len(protocol_flags):
                raise ValueError(f"protocol option {flag} has no value")
            index += 2
        else:
            index += 1
    return [*retained, *BENCHMARK_ROUTE_OVERRIDES]


def endpoint_metrics(
    run_dir: Path,
    design: str,
    target_graph,
    expected_start: torch.Tensor,
) -> dict[str, object]:
    input_gsd = run_dir / "3_snapshots" / f"{design}_CG3B_init.gsd"
    phase1 = run_dir / "4_gsd" / f"{design}_phase_1.gsd"
    status_path = run_dir / "2_logs" / "run_status.json"
    fire_path = run_dir / "4_gsd" / "fire_steps.json"
    if not input_gsd.is_file():
        raise ValueError(f"native input snapshot is missing: {input_gsd}")
    if not phase1.is_file():
        raise ValueError(f"phase-1 output is missing: {phase1}")
    if not status_path.is_file():
        raise ValueError(f"run status is missing: {status_path}")
    status = read_json(status_path)
    if status.get("status") != "completed":
        raise ValueError(f"{status_path} is not completed: {status}")
    with gsd.hoomd.open(str(input_gsd), mode="r") as trajectory:
        if len(trajectory) < 1:
            raise ValueError(f"{input_gsd} contains no frames")
        initial_frame = copy.deepcopy(trajectory[0])
        input_frames = len(trajectory)
    with gsd.hoomd.open(str(phase1), mode="r") as trajectory:
        if len(trajectory) < 1:
            raise ValueError(f"{phase1} contains no frames")
        phase1_initial_frame = copy.deepcopy(trajectory[0])
        frame = copy.deepcopy(trajectory[-1])
        frames = len(trajectory)
    initial_positions = unwrap_positions(initial_frame)
    positions = unwrap_positions(frame)
    if positions.shape != tuple(target_graph.target.shape):
        raise ValueError(
            f"{phase1} positions {positions.shape} do not match "
            f"target {tuple(target_graph.target.shape)}"
        )
    expected = expected_start.detach().cpu().numpy()
    if initial_positions.shape != expected.shape:
        raise ValueError(
            f"{phase1} initial positions {initial_positions.shape} do not "
            f"match expected start {expected.shape}"
        )
    if not np.isfinite(initial_positions).all() or not np.isfinite(positions).all():
        raise ValueError(f"{phase1} contains non-finite coordinates")
    start_difference = initial_positions - expected
    start_rmse = float(np.sqrt(np.mean(start_difference * start_difference)))
    start_max_error = float(np.max(np.abs(start_difference)))
    if start_max_error > 1e-4:
        raise ValueError(
            f"{input_gsd} did not use the expected frame-0 coordinates: "
            f"maximum absolute error {start_max_error:.6g} nm"
        )
    base = target_graph.particle_is_base.cpu().numpy()
    if not fire_path.is_file():
        raise ValueError(f"FIRE telemetry is missing: {fire_path}")
    fire = read_json(fire_path)
    total_fire_steps = fire.get("total_fire_steps")
    if not isinstance(total_fire_steps, int) or total_fire_steps < 0:
        raise ValueError(f"{fire_path} has invalid total_fire_steps")
    cg_fire_seconds, cg_fire_calls, timed_fire_steps = stage_timing(
        run_dir / "stage_timing.tsv"
    )
    cg_fire_timing_source = "stage_timing"
    if not np.isfinite(cg_fire_seconds) or cg_fire_calls < 1:
        cg_fire_seconds = cg_protocol_phase_seconds(
            run_dir.parent / f"{run_dir.name}.stdout.log"
        )
        cg_fire_calls = 0
        timed_fire_steps = None
        cg_fire_timing_source = "phase_markers"
    if not np.isfinite(cg_fire_seconds):
        raise ValueError(f"{run_dir} has no CG minimization timing")
    if timed_fire_steps is not None and timed_fire_steps != total_fire_steps:
        raise ValueError(
            f"FIRE step telemetry disagrees: JSON={total_fire_steps}, "
            f"stage timing={timed_fire_steps}"
        )
    return {
        "status": status.get("status"),
        "stage": status.get("stage"),
        "actual_timestep": status.get("actual_timestep"),
        "input_gsd_frames": input_frames,
        "input_gsd_step": int(initial_frame.configuration.step),
        "phase1_frames": frames,
        "phase1_initial_step": int(phase1_initial_frame.configuration.step),
        "phase1_last_step": int(frame.configuration.step),
        "start_coordinate_rmse_nm": start_rmse,
        "start_coordinate_max_abs_error_nm": start_max_error,
        "endpoint_rmsd_nm": aligned_rmsd(positions, target_graph.target),
        "endpoint_base_rmsd_nm": aligned_rmsd(
            positions[base], target_graph.target[base]
        ),
        "total_fire_steps": total_fire_steps,
        "fire_calls": len(fire.get("fire_minimize_calls", [])),
        "cg_fire_seconds": cg_fire_seconds,
        "cg_fire_timing_calls": cg_fire_calls,
        "cg_fire_timing_source": cg_fire_timing_source,
        "cg_fire_timed_steps": timed_fire_steps,
        "input_gsd_sha256": sha256(input_gsd),
        "phase1_gsd_sha256": sha256(phase1),
    }


def simulator_command(
    *,
    runtime: Path,
    sif: Path,
    bind_roots: list[Path],
    input_json: Path,
    output: Path,
    seed: int,
    protocol_flags: list[str],
    predicted_gsd: Path | None,
    maxhours: float,
) -> tuple[list[str], dict[str, str]]:
    effective_protocol_flags = benchmark_protocol_flags(protocol_flags)
    visible_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible_gpu or "," in visible_gpu:
        raise ValueError(
            "benchmark requires exactly one allocated CUDA_VISIBLE_DEVICES entry"
        )
    environment = {
        "CUDA_VISIBLE_DEVICES": visible_gpu,
        "SLURM_JOB_ID": os.environ["SLURM_JOB_ID"],
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "QT_QPA_PLATFORM": "offscreen",
        "ORIGAMISIM_RB_NLIST": "cell",
        "ORIGAMISIM_STAGE_TIMING_TSV": str(output / "stage_timing.tsv"),
    }
    command = [str(runtime), "exec", "--nv", "--cleanenv"]
    for key, value in environment.items():
        command.extend(["--env", f"{key}={value}"])
    for root in sorted({path.resolve() for path in bind_roots}):
        command.extend(["--bind", f"{root}:{root}"])
    command.extend(
        [
            "--pwd",
            "/opt/origamisim",
            str(sif),
            "python",
            "/opt/origamisim/origamisim.py",
            "--input",
            str(input_json),
            "--output",
            str(output),
            "--seed",
            str(seed),
            "--maxhours",
            str(maxhours),
            "--gpu",
            "0",
            "--no-liborigami",
            *effective_protocol_flags,
        ]
    )
    if predicted_gsd is not None:
        command.extend(["--cg-init-coords", str(predicted_gsd)])
    return command, environment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--protocol-flags", required=True, type=Path)
    parser.add_argument("--sif", required=True, type=Path)
    parser.add_argument("--sif-sha256", required=True)
    parser.add_argument(
        "--container-runtime",
        type=Path,
        default=Path("singularity"),
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--inference-repeats", type=int, default=5)
    parser.add_argument("--maxhours", type=float, default=2.75)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_scheduler(allow_local_test=False)
    if args.replicates < 1:
        raise SystemExit("--replicates must be positive")
    if args.inference_repeats < 1:
        raise SystemExit("--inference-repeats must be positive")
    if args.maxhours <= 0:
        raise SystemExit("--maxhours must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")

    dataset_path = args.dataset.resolve()
    checkpoint_path = args.checkpoint.resolve()
    panel_path = args.panel.resolve()
    sif = args.sif.resolve()
    if not sif.is_file():
        raise SystemExit(f"SIF is unavailable: {sif}")
    protocol_flags_path = args.protocol_flags.resolve()
    if not protocol_flags_path.is_file():
        raise SystemExit(f"protocol flag file is unavailable: {protocol_flags_path}")
    runtime = args.container_runtime
    if not runtime.is_absolute():
        resolved = shutil.which(str(runtime))
        if resolved is None:
            raise SystemExit(f"container runtime is unavailable: {runtime}")
        runtime = Path(resolved)
    else:
        runtime = runtime.resolve()
    if sha256(sif) != args.sif_sha256:
        raise SystemExit("SIF SHA-256 does not match --sif-sha256")

    dataset = read_dataset(dataset_path)
    by_design = {row["design_id"]: row for row in dataset["records"]}
    if len(by_design) != len(dataset["records"]):
        raise SystemExit("dataset contains duplicate design identifiers")
    panel = read_tsv(panel_path)
    if not panel:
        raise SystemExit("benchmark panel is empty")
    if len({row["design_id"] for row in panel}) != len(panel):
        raise SystemExit("benchmark panel contains duplicate designs")
    for row in panel:
        record = by_design.get(row["design_id"])
        if record is None or record["split"] != "test":
            raise SystemExit(f"{row['design_id']} is not in the held-out test split")

    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    (out / "predictions").mkdir(parents=True)
    (out / "runs").mkdir()
    results_path = out / "results.jsonl"

    model, vocabulary, checkpoint = load_checkpoint(
        checkpoint_path,
        device=device,
    )
    if checkpoint["dataset_sha256"] != sha256(dataset_path):
        raise SystemExit("checkpoint and benchmark dataset differ")

    # Model-loading and lazy-kernel startup are amortized across a corpus. Warm
    # them once, while measuring all per-design graph construction below.
    warm_record = by_design[panel[0]["design_id"]]
    warm_graph = load_graph_input(
        Path(warm_record["input_gsd"]),
        vocabulary,
        frame_index=0,
        axis_strides=checkpoint["axis_strides"],
    ).to(device)
    with torch.no_grad():
        model(warm_graph)
    if device.type == "cuda":
        torch.cuda.synchronize()
    del warm_graph

    prepared: dict[str, dict[str, object]] = {}
    for index, row in enumerate(panel, start=1):
        design = row["design_id"]
        record = by_design[design]
        target_graph = load_graph_cache(dataset_path.parent / record["cache"])
        if target_graph.target is None:
            raise ValueError(f"{design} cache has no minimized target")
        input_gsd = Path(record["input_gsd"])
        if sha256(input_gsd) != record["input_gsd_sha256"]:
            raise ValueError(f"{design} native input GSD hash differs from dataset")

        feature_started = time.perf_counter()
        input_graph = load_graph_input(
            input_gsd,
            vocabulary,
            frame_index=0,
            design_id=design,
            axis_strides=checkpoint["axis_strides"],
        )
        if not torch.equal(input_graph.positions, target_graph.positions):
            raise ValueError(f"{design} raw frame 0 and cached positions differ")
        for name in ("node_type", "edge_index", "edge_type", "edge_scalar"):
            if not torch.equal(
                getattr(input_graph, name),
                getattr(target_graph, name),
            ):
                raise ValueError(f"{design} raw and cached {name} differ")
        graph = input_graph.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        feature_seconds = time.perf_counter() - feature_started

        inference_timings: list[float] = []
        for _ in range(args.inference_repeats):
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.no_grad():
                prediction = model(graph)
            if device.type == "cuda":
                torch.cuda.synchronize()
            inference_timings.append(time.perf_counter() - started)
        inference_seconds = float(np.median(inference_timings))

        serialization_started = time.perf_counter()
        prediction_cpu = prediction.detach().float().cpu()
        predicted_gsd = out / "predictions" / f"{design}.predicted.gsd"
        write_prediction(
            input_gsd,
            predicted_gsd,
            prediction_cpu.numpy(),
            frame_index=0,
        )
        serialization_seconds = time.perf_counter() - serialization_started
        preparation_seconds = (
            feature_seconds + inference_seconds + serialization_seconds
        )
        direct = {
            "design_id": design,
            "feature_construction_seconds": feature_seconds,
            "inference_seconds": inference_seconds,
            "serialization_seconds": serialization_seconds,
            "preparation_seconds": preparation_seconds,
            "prediction_rmsd_nm": aligned_rmsd(
                prediction_cpu,
                target_graph.target,
            ),
            "identity_rmsd_nm": aligned_rmsd(
                target_graph.positions,
                target_graph.target,
            ),
            "predicted_gsd": str(predicted_gsd),
            "predicted_gsd_sha256": sha256(predicted_gsd),
        }
        atomic_json(out / "predictions" / f"{design}.prediction.json", direct)
        prepared[design] = {
            "record": record,
            "graph": target_graph,
            "prediction": prediction_cpu,
            "predicted_gsd": predicted_gsd,
            "direct": direct,
        }
        print(
            f"[prediction {index}/{len(panel)}] {design}: "
            f"prep={preparation_seconds:.6f}s "
            f"(features={feature_seconds:.6f}s, "
            f"inference={inference_seconds:.6f}s, "
            f"serialization={serialization_seconds:.6f}s)",
            flush=True,
        )
    del model, graph, input_graph, prediction, prediction_cpu, target_graph
    if device.type == "cuda":
        torch.cuda.empty_cache()

    protocol_flags = shlex.split(protocol_flags_path.read_text(encoding="utf-8"))
    effective_protocol_flags = benchmark_protocol_flags(protocol_flags)
    provenance = {
        "schema": "origamisim.cg3b_minimizer_start_benchmark/v1",
        "campaign_complete": dataset.get("campaign_complete"),
        "interim_dataset": dataset.get("interim_dataset"),
        "dataset": str(dataset_path),
        "dataset_sha256": sha256(dataset_path),
        "panel": str(panel_path),
        "panel_sha256": sha256(panel_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "protocol_flags": str(protocol_flags_path),
        "protocol_flags_sha256": sha256(protocol_flags_path),
        "effective_protocol_flags": effective_protocol_flags,
        "benchmark_route_overrides": list(BENCHMARK_ROUTE_OVERRIDES),
        "sif": str(sif),
        "sif_sha256": args.sif_sha256,
        "rng_policy": "h710-native",
        "replicates": args.replicates,
        "inference_repeats": args.inference_repeats,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    atomic_json(out / "provenance.json", provenance)

    for replicate in range(args.replicates):
        for row in panel:
            design = row["design_id"]
            item = prepared[design]
            record = item["record"]
            for arm_position, arm in enumerate(
                ordered_arms(design, replicate),
                start=1,
            ):
                run_dir = out / "runs" / design / f"replicate-{replicate}" / arm
                run_dir.parent.mkdir(parents=True, exist_ok=True)
                predicted = item["predicted_gsd"] if arm == "predicted" else None
                input_json = Path(record["input_json"]).resolve()
                command, _ = simulator_command(
                    runtime=runtime,
                    sif=sif,
                    bind_roots=[input_json.parent, out],
                    input_json=input_json,
                    output=run_dir,
                    seed=int(record["seed"]),
                    protocol_flags=protocol_flags,
                    predicted_gsd=predicted,
                    maxhours=args.maxhours,
                )
                stdout_path = run_dir.parent / f"{arm}.stdout.log"
                stderr_path = run_dir.parent / f"{arm}.stderr.log"
                started = time.perf_counter()
                with (
                    stdout_path.open("w", encoding="utf-8") as stdout,
                    stderr_path.open("w", encoding="utf-8") as stderr,
                ):
                    completed = subprocess.run(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=stdout,
                        stderr=stderr,
                        check=False,
                    )
                elapsed = time.perf_counter() - started
                result: dict[str, object] = {
                    "design_id": design,
                    "seed": int(record["seed"]),
                    "replicate": replicate,
                    "arm": arm,
                    "arm_position": arm_position,
                    "elapsed_seconds": elapsed,
                    "simulation_exit_code": completed.returncode,
                    "inference_seconds": (
                        item["direct"]["inference_seconds"]
                        if arm == "predicted"
                        else 0.0
                    ),
                    "feature_construction_seconds": (
                        item["direct"]["feature_construction_seconds"]
                        if arm == "predicted"
                        else 0.0
                    ),
                    "serialization_seconds": (
                        item["direct"]["serialization_seconds"]
                        if arm == "predicted"
                        else 0.0
                    ),
                    "preparation_seconds": (
                        item["direct"]["preparation_seconds"]
                        if arm == "predicted"
                        else 0.0
                    ),
                    "end_to_end_seconds": elapsed
                    + (
                        item["direct"]["preparation_seconds"]
                        if arm == "predicted"
                        else 0.0
                    ),
                    "run_dir": str(run_dir),
                }
                if completed.returncode == 0:
                    try:
                        expected_start = (
                            item["prediction"]
                            if arm == "predicted"
                            else item["graph"].positions
                        )
                        result.update(
                            endpoint_metrics(
                                run_dir,
                                design,
                                item["graph"],
                                expected_start,
                            )
                        )
                    except Exception as error:
                        result["validation_error"] = f"{type(error).__name__}: {error}"
                append_jsonl(results_path, result)
                print(
                    f"{design} replicate={replicate} arm={arm} "
                    f"exit={completed.returncode} elapsed={elapsed:.3f}s",
                    flush=True,
                )
                if completed.returncode != 0 or result.get("validation_error"):
                    raise SystemExit(f"benchmark arm failed validation: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
