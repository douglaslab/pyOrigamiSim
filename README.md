# pyOrigamiSim (UC3B)

Unified neural-accelerated and GPU physics-based coarse-grained structure prediction for DNA origami from caDNAno JSON files, built on **HOOMD-blue 7.2.2**, plain PyTorch, and a standalone multithreaded C99 FIRE minimizer (`uc3b_fire.c`).

UC3B (University of California three-bead) represents each double-stranded base pair with three beads (two phosphate beads placed across the minor groove and one shared helix-axis base bead). By default (`--mode auto`), `origamisim.py` runs the unified fast predictor (`nUC3B`): it auto-detects the design's structural regime directly from the unrelaxed import blueprint (`surface_of_revolution`, `multi_rb`, `euler_bernoulli`, or `route_d`), applies neural or differential-geometry posing followed by 10,000 steps of multithreaded C99 CPU FIRE under the locked UC3B force field, and verifies a physical quality-control (QC) gate (`0` crushed bonds `< 0.15 nm`, `0` stretched bonds `> 5.0 nm`, finite coordinates). Most designs complete in seconds on CPU/GPU; any design that trips the QC gate (or runs with `--mode physics`) escalates automatically to the full HOOMD-blue rigid-body compaction, staged FIRE, and 2M-step Langevin MD protocol (median 8.7 min on one GPU).

### Execution modes (`--mode`)

| Mode | Command | Behavior |
|---|---|---|
| `auto` (default) | `origamisim.py -i design.json -o out` | Runs unified fast `nUC3B` + 10k C99 CPU FIRE + physical QC gate; automatically escalates to full HOOMD-blue physics if QC fails or optional PyTorch weights are absent. |
| `neural` | `origamisim.py -i design.json -o out --mode neural` | Forces unified fast neural mode (`nUC3B`, 4-regime auto-routing + 10k C99 CPU FIRE). |
| `geometric` | `origamisim.py -i design.json -o out --mode geometric` | Training-free CPU-only mode (`gUC3B`: 3D MDS + SE(3) / Euler–Bernoulli / surface-of-revolution + 10k C99 CPU FIRE; no neural weights required). |
| `physics` | `origamisim.py -i design.json -o out --mode physics` | Runs the full HOOMD-blue rigid-body compaction, staged FIRE, and 2M-step Langevin MD protocol directly (recommended for thermal RMSF sampling, long-range global twist equilibration, or high-precision cryo-EM refinement). |

- **Manuscript & Zenodo archive (source data, curated plate, trajectories):** https://doi.org/10.5281/zenodo.25210035
- **Troubleshooting & protocol adaptations:** [docs/troubleshooting.md](docs/troubleshooting.md)
- **Running comparator simulators (oxDNA2, mrDNA, SNUPI, DeepSNUPI):** [docs/running_comparators.md](docs/running_comparators.md)

## Quick start (users)

### Option 1: Google Colab (no local installation)

Open [colab/pyOrigamiSim_Colab.ipynb](colab/pyOrigamiSim_Colab.ipynb) in Google Colab (GPU runtime `T4`, `L4`, or `A100` recommended for `--mode physics` or QC escalation; CPU runtime also runs fast `--mode auto`, `neural`, and `geometric` predictions in seconds). The notebook downloads the prebuilt Linux x86_64 release bundle into `/opt`, runs `origamisim.py` on a built-in example or an uploaded caDNAno `.json`, checks bond and box quality, renders the predicted 3D structure interactively, and downloads the output archive.

### Option 2: Prebuilt Linux x86_64 bundle (NVIDIA GPU workstation or cluster)

Download `pyorigamisim-h722-colab-linux-x86_64.tar.gz` from the GitHub Releases page and unpack it into `/opt` (matches the compiled `/opt/hoomd-env` and `/opt/origamisim` prefix and bundles the required CUDA runtime libraries):

```bash
tar -xzf pyorigamisim-h722-colab-linux-x86_64.tar.gz -C /opt
export LD_LIBRARY_PATH="/opt/hoomd-env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/opt/origamisim"
export PYTHONNOUSERSITE=1
export QT_QPA_PLATFORM=offscreen

/opt/hoomd-env/bin/python /opt/origamisim/origamisim.py \
    -i /opt/origamisim/examples/kube_s9_16hb.json \
    -o ./out_16hb
```

No extra force-field flags or environment variables are needed. The calibrated publication force field (`uc3b-20261208`), lattice-aware crossover parameters (automatically detected as square `32/3` bp/turn or honeycomb `10.7` bp/turn from the input file), short-range stacked-base repulsion, automatic rigid-body routing (`-rb auto` with single automatic `--rb-inertia principal` retry on rigid-body failure), start-up same-helix link advisories (`≥ 21` positions), and GPU neighbor lists are built-in defaults.

### Example designs

| File | Architecture | Purpose |
|---|---|---|
| `examples/kube_s9_16hb.json` | 16-helix honeycomb bundle (1,312 bp, PDB `7ARQ`) | Fast GPU smoke test (~3 min on Colab T4) |
| `examples/ucsf_tetra.json` | 6HB tetrahedron (multi-domain) | Exercises automatic multi-body rigid-body compaction |
| `examples/pointer_v1_bai.json` | Pointer v1 square-lattice bundle (7,216 bp, PDB `4V5X`) | Cryo-EM reference benchmark |

### Main outputs

Running `origamisim.py -i <design.json> -o <out_dir>` writes:

- `5_pdb/*_UC3B_final.pdb` — final coarse-grained structure (atom `C` = helix-axis base bead, atom `P` = phosphate bead; chain `D` = dsDNA, chain `S` = ssDNA)
- `4_gsd/*_fast_final.gsd` and `6_analysis/fast_summary.json` — final structure and regime/QC summary when `--mode auto`, `neural`, or `geometric` completes in fast mode
- `4_gsd/*_phase_1.gsd`, `*_phase_2.gsd` — staged FIRE and Langevin trajectories when running `--mode physics` or after `--mode auto` QC escalation (viewable in OVITO >= 3.15 or VMD with `gsd-vmd`)
- `2_logs/run_status.json`, `2_logs/nlist_provenance.json` — completion status, stage routing, and neighbor-list telemetry


## Building from source (developers)

The published executable builds HOOMD-blue **7.2.2** from source with three small MD patches in [patches/](patches/) (`patches/README.md`) targeting CUDA architectures `75;80;86;89;90` (Colab T4/L4/A100, RTX 3090/4090, and H100), plus the `liborigami` C99 topology extension (`liborigami/Makefile`).

### Docker

```bash
docker build -t pyorigamisim:h722 .
# Default unified --mode auto (fast CPU nUC3B + C99 FIRE, auto-escalates to GPU MD if needed)
docker run --rm --gpus all -v "$PWD":/work pyorigamisim:h722 \
    python /opt/origamisim/origamisim.py \
    -i /opt/origamisim/examples/kube_s9_16hb.json \
    -o /work/out_16hb
```

Omit `--gpus all` to run CPU-only fast predictions (`--mode auto`, `--mode neural`, or `--mode geometric`). To restrict GPU architectures for a faster local compile, pass `--build-arg CUDA_ARCH_LIST="89;90"`.

### Apptainer (HPC / Slurm)

Use [container/H722-engine.def](container/H722-engine.def) on a compute node to build an Apptainer `.sif` image, then run [container/package_colab_release_asset.sh](container/package_colab_release_asset.sh) to generate the standalone `pyorigamisim-h722-colab-linux-x86_64.tar.gz` release tarball and SHA-256 checksum.

### Unit tests

```bash
pytest tests/
```

## Citation

If you use `pyOrigamiSim`, please cite:

- Aksel, T., Fong, N., Damasceno, P. & Douglas, S. M. *Rapid prediction of DNA origami structure by staged energy minimization* (2026). Zenodo archive: https://doi.org/10.5281/zenodo.25210035
- Douglas, S. M. et al. Rapid prototyping of 3D DNA-origami shapes with caDNAno. *Nucleic Acids Res.* **37**, 5001–5006 (2009).

## License

MIT License — Copyright (c) 2018-2026 The Regents of the University of California. See [LICENSE](LICENSE).
