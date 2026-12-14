"""Unified fast UC3B predictor package (nUC3B / gUC3B) integrated into pyOrigamiSim.

Provides:
  - run_fast_single(): auto-detect structural regime from an unrelaxed S0 GSD,
    run neural (nUC3B) or training-free geometric (gUC3B) posing + 10k-step
    multithreaded C99 CPU FIRE, and apply the physical QC gate (0 crushed bonds
    < 0.15 nm, 0 stretched bonds > 5.0 nm, finite coordinates).
  - ensure_fire_binary(): locate or auto-compile the standalone C99 FIRE binary.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

_FAST_DIR = Path(__file__).resolve().parent


def resolve_weights_dir(weights_dir: Optional[str] = None) -> Path:
    if weights_dir:
        return Path(weights_dir)
    env = os.environ.get("UC3B_WEIGHTS_DIR")
    if env:
        return Path(env)
    return _FAST_DIR / "weights"


def run_fast_single(
    s0_gsd: str | Path,
    out_dir: str | Path,
    lattice: str = "honeycomb",
    mode: str = "auto",
    rb_flag: str = "auto",
    weights_dir: Optional[str] = None,
    fire_threads: int = 8,
) -> dict:
    """Run unified fast UC3B prediction on a single unrelaxed S0 GSD file."""
    from . import nuc3b

    wdir = resolve_weights_dir(weights_dir)
    nuc3b.ROUTED_CKPT = wdir / "uc3b_surrogate_best.pt"
    agy_ckpt = wdir / "rb_poser_v2.pt"
    cld_ckpt = wdir / "rbflownet.pt"

    # Verify required weights exist when neural mode is requested
    if mode != "geometric":
        missing = [p for p in (nuc3b.ROUTED_CKPT, agy_ckpt, cld_ckpt) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing UC3B neural weights in {wdir}: {[p.name for p in missing]}"
            )

    nuc3b.ensure_fire_binary()
    models = nuc3b.load_models(mode, agy_ckpt, cld_ckpt)
    return nuc3b.predict_one(
        s0_path=Path(s0_gsd),
        lattice=lattice,
        out_dir=Path(out_dir),
        mode=mode,
        rb_flag=rb_flag,
        models=models,
        fire_threads=int(fire_threads),
    )
