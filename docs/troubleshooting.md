# Operational Troubleshooting Guide for UC3B (`pyOrigamiSim`)

This operational guide accompanies the UC3B release (`pyOrigamiSim`). Detailed failure analyses, tables, and benchmark accounting appear in **Supplementary Note 1** of the accompanying manuscript. Use this file for **runnable commands, CLI flags, initializer entrypoints, hard-stop rules, and YAML rescue archiving**.

![Symptom-first troubleshooting triage for UC3B simulations](troubleshooting_figures/symptom_triage_flowchart.png)

---

## 1. Quick command reference by symptom

| Symptom | First check / command | Worked example & visual |
|---|---|---|
| Decode error on `.json` Python literal | Inspect first bytes; convert with `ast.literal_eval` → strict JSON, record new SHA-256 | Input-fidelity gate (§3) |
| Crushed duplex bonds (`< 0.15 nm`) + start-up `SAME-HELIX LINKS` notice | Test a new versioned file with inter-copy links cut; keep source untouched | Case 1 (`HT3P` & 5 blocks): [Fig.](troubleshooting_figures/ht3p_polymerization_links.png) · [Counterexample](troubleshooting_figures/long_connections_diagnostic.png) |
| Box escape or crash during RB LJ ramp on elongated body | Automatic retry with `--rb-inertia principal` (built into `origamisim.py`; pass explicitly to force) | Case 2 (`nanobase 277_0`, `52_0`): [277_0](troubleshooting_figures/rb_inertia_fallback_nanobase_277.png) · [52_0](troubleshooting_figures/rb_inertia_fallback_nanobase_52.png) |
| `0` crushed bonds, but two hinged domains collapse parallel | Generate equilibrium-lattice SE(3) pose (`init_cg.gsd`), then run `origamisim.py -rb skip --cg-init-coords init_cg.gsd --cg-force-lj-ramp` | Case 3 (`Douglas09_SlottedCross`): [Fig.](troubleshooting_figures/slottedcross_se3_rescue.png) |
| `0` crushed bonds, flat multi-body cage traps as a bowl | Disable RB early exit and apply 3D centroid perturbation (`15 nm`), then run unmodified UC3B | Case 4 (`Douglas09_icosa`): [Fig.](troubleshooting_figures/icosa_planar_collapse_recovery.png) |
| Curved indel-encoded rings locked straight in RB | Slice RB graph at vertex notches + isolate CG pre-relax (`far` off), clear grid `r0` cache, run stock RB (`--rb-inertia principal`) → `origamisim.py -rb skip --cg-init-coords ...` | Case 5 (`Twist09_Beachball`): [Fig.](troubleshooting_figures/beachball_de_novo_rescue.png) |
| Zero-indel closed single-helix rings buckle into a ball | Embed closed helices coaxially (`R = L/2π`, phase/roll fit) → `origamisim.py -rb skip --cg-init-coords init_cg.gsd` | Case 6 (`Sphere_match`): [Fig.](troubleshooting_figures/sphere_match_coaxial_rescue.png) |
| Mid-trajectory strut reversal at far-force onset (legacy 2.9.7) | Checkpoint after near-force minimization, isolate reversing strut as extra rigid body, rerun RB + staged far forces | Case 7 (Tetrapod): [Fig.](troubleshooting_figures/tetrapod_staged_reprojection.png) |

---

## 2. Standard CLI recipes

### A. Default production run (unchanged release container)

```bash
apptainer exec --nv <origamisim.sif> \
  python3 /opt/origamisim/origamisim.py \
  -i <design.json> -o <outdir> -seed 42
```

- Start-up automatically logs any same-helix strand jumps `≥ 21` positions (`SAME-HELIX LINKS`).
- If rigid-body compaction fails with no explicit `--rb-inertia` or `--rb-init-poses` flag, `origamisim.py` automatically retries once with `--rb-inertia principal` (principal moments floored at `1.0`).

### B. Running unmodified production UC3B from an external initial pose

When a topology-derived initializer (Cases 3, 5, or 6) exports `init_cg.gsd` in exact stock caDNAno particle order, run the final relaxation through unmodified `origamisim.py`:

```bash
apptainer exec --nv <origamisim.sif> \
  python3 /opt/origamisim/origamisim.py \
  -i <unchanged_source.json> -o <outdir> \
  -rb skip --cg-init-coords <init_cg.gsd> -seed 42
```

- Add `--cg-force-lj-ramp` if the placed assembly extent is `≤ 50.0 nm` (below the automatic LJ-ramp threshold) and residual contacts exist near domain interfaces (Case 3: `Douglas09_SlottedCross`).
- Never bypass protective bond-strain or neighbor-list guards; if a pre-placed pose trips step-0 neighbor-list errors, verify the initializer used equilibrium lattice spacing (`1.0×`, not 34%-expanded RB spacing) and recentered the periodic box.

### C. Auditing a finished trajectory (four-layer checks)

Before accepting any adapted run, verify on all 201 saved Phase 2 frames:
1. Particle count and bond count match the unchanged baseline exactly.
2. All coordinates and energies are finite (`0` `NaN`/`Inf`), timesteps increase monotonically, and `0` nonzero periodic images occur at export.
3. `0` crushed bonds `< 0.15 nm` across all saved Phase 2 frames (distinguish final-frame count from summed bond-frame events).
4. Architecture-specific shape metrics pass (crossing angle, ring radii/orthogonality, shell axis ratio, or arm symmetry) alongside a matched-seed baseline, with residual defects recorded explicitly.

---

## 3. Hard-stop rules and input-fidelity gate

1. **Preserve source bytes:** Never overwrite the original caDNAno file. Any format conversion (`ast.literal_eval` → strict JSON) or link edit (`_noconn` derivative) must be written as a new versioned file with its own SHA-256 checksum.
2. **Reject invalid strand graphs:** Stop if reciprocal `next`/`prev` pointers disagree, lattice metadata is empty, or zero paired scaffold–staple duplex positions exist.
3. **Stop on branched helix axes:** Designs where any helix-axis bead has `> 2` axis neighbors lie outside the current crossover-strain model; report as unsupported.
4. **Never omit paired duplex insertions:** Long paired insertions (`≥ 150 nt`) are structural DNA and must be represented or rejected. Unpaired ssDNA loop omission is an explicit duplex-core model change and must log every omitted caDNAno position.
5. **Declare any target conditioning:** Any pose using experimental coordinates or a user-supplied target angle must be labeled explicitly; one seed demonstrates feasibility only.

---

## 4. Standard rescue record schema (YAML)

Archive one YAML record alongside every adapted run and its matched baseline:

```yaml
design:
  public_identifier: <stable design identifier>
  source_identity: <sha256>
  derived_input_identity: <sha256 or null>
baseline:
  plate_or_tag: <e.g. curated120>
  commit_and_container: <git sha and container sha256>
  command: <exact baseline CLI>
  seed: <int>
  outcome: <measured numerical and structural outcome>
  first_informative_signature: <stage and error or structural symptom>
classification:
  input_validity: <accepted | rejected | converted>
  model_scope: <supported | named unsupported feature>
intervention:
  description: <single mechanism-specific change>
  initializer_artifact: <script/commit path or null>
  evidence_tier: <Measured | Audited | Proposed | Outside scope>
  target_data_used: <false | declared target>
  omitted_representation: <none | exact caDNAno positions>
execution:
  commit_and_container: <git sha and container sha256>
  command: <exact intervention CLI>
  seed: <int>
  observation_window: <e.g. 201 saved Phase 2 frames through step 2,000,000>
validation:
  numerical: <pass | fail | inconclusive>
  topology: <pass | fail | inconclusive>
  periodic_images: <pass | fail | inconclusive>
  predeclared_thresholds: <criteria stated prior to evaluation, or "retrospective development case">
  structural_contract: <measured observables>
  residual_defects: <none | explicit list, e.g. 3/6 vertices half-lap inverted>
comparison:
  matched_control: <baseline run id and outcome>
  independent_runs: <count>
```
