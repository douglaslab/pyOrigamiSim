# INTERNAL: native CG3B minimized-coordinate surrogate

## Objective

Predict the minimized coordinates of a rectilinear, single-domain CG3B design
directly from the simulator's own three-bead starting structure, then measure
whether the prediction reduces the work required by the unchanged FIRE
minimizer.

DeepSNUPI is a conceptual reference for graph-based direct coordinate
prediction. This experiment does **not** run SNUPI, use SNUPI coordinates,
consume SNUPI finite-element features, or depend on DeepSNUPI code or weights.

## Data contract

One training example pairs two native simulator outputs from the same run:

- input: frame 0 of the single-frame `*_CG3B_init.gsd` snapshot;
- target: the final frame of `*_phase_1.gsd`;
- nodes: the existing phosphate and base particles;
- topology: the frame's bonds, angles, and dihedrals;
- identity: unchanged GSD particle order.

The phase-1 writer's first periodic frame occurs after minimization has already
started, so it is deliberately not used as the input. The target is rigidly
aligned into the init-snapshot coordinate system before
training. This removes arbitrary whole-structure translation and rotation
without removing internal deformation.

The initial corpus filter requires:

1. a summary carrying the campaign's authoritative stderr-validation policy;
2. a passing completed run;
3. a valid phase-1 trajectory with a finalized minimized target frame;
4. `rb_executed_protocol == "skip"`.

The fourth condition is the simulator-measured single-domain definition. It
keeps the first experiment on designs whose CG3B input is already a
rectilinear lattice construction. Multidomain cases remain available for a
later model but are not silently mixed into this result.

## Model

`model.py` implements a compact E(3)-equivariant message-passing network in
plain PyTorch. It predicts coordinate displacements while remaining
equivariant to rigid rotations and translations. Inputs are:

- stable particle-role labels;
- charge, diameter, mass, and topology degrees;
- normalized bond, angle, and dihedral relation labels;
- the native frame-0 coordinates.

Angle and dihedral endpoint edges expose higher-order topology without
reimplementing the force field. Additional 2, 4, 8, and 16-hop edges along the
helix axis provide a longer receptive field at low cost. The training loss is
coordinate MSE plus a 0.5-weighted target bond-length term.

The identity map (unmodified frame 0) is always evaluated as the baseline.

## Leakage control

The dataset builder links source groups that share a canonical payload, input
JSON, exact native init GSD, or exact minimized target GSD. Each resulting
connected component remains in exactly one of train, validation, or test. This
also keeps every design from one source repository together; sources without a
repository identifier are grouped by source collection. Model selection uses
validation designs; direct accuracy and minimization speed are measured on the
held-out test designs. Exact duplicate native inputs are averaged into one
validation or evaluation unit before computing means and bootstrap intervals,
and only one deterministic representative can enter the timing panel.

## Workflow

All real-data preparation, training, coordinate evaluation, and minimization
benchmarks fail closed outside Slurm. `--allow-local-test` exists only for
small synthetic fixtures and format checks.

The scheduled training job performs:

```text
completed corpus
  -> source-group split and graph cache
  -> model training with validation early stopping
  -> held-out direct-coordinate evaluation
  -> size-stratified held-out timing panel
```

Build the pinned CUDA environment once on a REPACSS compute node. REPACSS is
the active site while Expanse allocation availability is uncertain:

```bash
sbatch model_sandbox/minimizer_surrogate/slurm/build_python_repacss.sbatch \
  CODE_ROOT ENV_ROOT MICROMAMBA
```

The Expanse build script is retained for reproducibility of the earlier route,
not as authorization for new submissions. Re-enable it only after allocation
availability is confirmed and the project placement rule is revised.

An explicitly interim REPACSS feasibility fit can use completed cases while a
corpus wave is still running; its manifests remain labeled `interim_dataset`:

```bash
sbatch model_sandbox/minimizer_surrogate/slurm/train_repacss.sbatch \
  CODE_ROOT CAMPAIGN_ROOT WORK_ROOT ENV_ROOT/bin/python interim
```

Then submit training with the resulting `ENV_ROOT/bin/python`:

```bash
sbatch model_sandbox/minimizer_surrogate/slurm/train_expanse.sbatch \
  CODE_ROOT CAMPAIGN_ROOT WORK_ROOT PYTHON
```

The paired benchmark uses the exact production SIF and flag file. Each
held-out design runs as one ordinary Slurm-array task and alternates the two
arms across three timing replicates:

- native frame-0 start followed by the normal minimizer;
- model-predicted start followed by the same normal minimizer.

Both arms set the terminal Langevin length to zero, so this experiment measures
the phase-1 minimization path rather than production dynamics. Stage telemetry
records FIRE calls, executed FIRE steps, FIRE wall time, total process time,
and endpoint coordinates. Native-GSD graph construction, model inference, and
prediction-GSD serialization are all included in the reported end-to-end
speedup; one-time model loading is amortized across the corpus. Every output
run's `*_CG3B_init.gsd` frame is checked against the intended native or
predicted coordinates to catch a failed initialization hook. Within-design timing
summaries use the median of the three replicates. H710's native RNG is used;
the optional legacy-RNG compatibility mode is not enabled.

Exact FIRE step counts come from H710's `fire_steps.json`. Minimization wall
time uses per-call stage telemetry when the selected image provides it and
otherwise uses the image's `CG3B protocol start/done` phase timestamps. The
fallback is valid here because rigid-body work is skipped and terminal CG3B
Langevin steps are set to zero.

```bash
panel_rows=$(($(wc -l < PANEL) - 1))
benchmark_job=$(
  sbatch --parsable --array="0-$((panel_rows - 1))" \
  model_sandbox/minimizer_surrogate/slurm/benchmark_repacss.sbatch \
  CODE_ROOT DATASET CHECKPOINT PANEL FLAGS SIF SIF_SHA256 WORK_ROOT PYTHON
)
benchmark_job="${benchmark_job%%;*}"
sbatch --dependency="afterok:${benchmark_job}" \
  model_sandbox/minimizer_surrogate/slurm/summarize_repacss.sbatch \
  CODE_ROOT WORK_ROOT PANEL SUMMARY_ROOT PYTHON
```

The REPACSS summarizer runs on the CPU-only `zen4` partition. The Expanse
launchers are retained for reproducibility but are inactive while that
allocation is exhausted. Both benchmark launchers verify the H710 SIF hash on
their allocated compute node before running any design.

Reported results include per-design values and design-level bootstrap 95%
confidence intervals for:

- coordinate RMSD versus the full-minimization target;
- paired RMSD improvement over frame 0;
- FIRE steps and FIRE time saved;
- wall time and end-to-end time saved;
- speedup ratio;
- endpoint difference after the common minimizer.

No effect is discarded based on a preset magnitude. Direct prediction and
minimizer-start acceleration are separate measurements: a useful starting
point may still have a modest direct-coordinate RMSD, and a close direct
prediction may fail to save time if fixed protocol stages dominate.

## Local checks

Synthetic tests exercise native GSD parsing, topology preservation, rigid
alignment, cache round-tripping, gradient flow, and rotation equivariance:

```bash
python -m pytest model_sandbox/minimizer_surrogate/tests -q
```

## References

- Truong-Quoc et al., “Prediction of DNA origami shape using graph neural
  network,” *Nature Materials* 23, 984–992 (2024),
  <https://doi.org/10.1038/s41563-024-01846-8>.
- DeepSNUPI reference implementation:
  <https://github.com/SSDL-SNU/DeepSNUPI>
