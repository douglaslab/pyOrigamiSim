# oxDNA2 DNA geometry for pyOrigamiSim's CG3B model

This branch makes the CG3B model's DNA geometry consistent with oxDNA2 by default. The geometry was
measured in [origami-particle-builder](https://github.com/turalaksel/origami-particle-builder),
which runs pyOrigamiSim and oxDNA side by side. With this default a standalone pyOrigamiSim run
uses the same CG3B parameters as a run from the particle builder.

| File | What it is |
|---|---|
| `parameters/oxdna_geometry.yaml` | oxDNA2's DNA geometry in CG3B terms. `CG3BodySimulation` reads it by default |
| `parameters/README.md` | What each geometry parameter means, how it was measured and which targets it sets |

## 1. Mapping oxDNA onto CG3B beads

CG3B has two kinds of bead. Each nucleotide has a phosphate bead. Each base pair has one shared
base bead on the helix axis. An oxDNA2 configuration maps onto them as follows:

* **Phosphate bead:** the nucleotide's oxDNA2 backbone site, at com − 0.34 a1 + 0.3408 a2 in oxDNA
  units (1 unit = 0.8518 nm).
* **Base bead:** the midpoint of the two partners' centres of mass, which lies 0.03 nm from oxDNA's
  helix axis. An unpaired nucleotide gets its own base site, at com + 0.4 a1.
* **Pairs left out:** pairs whose base sites are more than 0.75 oxDNA units apart are treated as
  frayed in that configuration and left out, because CG3B keeps every designed pair bonded.

Every CG3B bonded term is measured on these beads with the same definitions as the model:
`p-p-rigid`/`p-p-soft`, `p-p-cross`, `p-b`, `b-b`, `b-b-cross`, `axis-angle`, `p-b-p-angle`,
`b-b-p-angle`, `p-p-cross-angle` and `backbone-dihedral`. The dihedral uses HOOMD's convention,
(P[j], B[j], B[i], P[i]) for the step i → j from 5′ to 3′. Each term's median and robust spread
(1.4826 × MAD) are recorded.

## 2. DNA geometry (the new defaults)

`CG3BodySimulation` builds most of its bonded targets (r0) from five geometric constants: radius
`dna_r`, rise `dna_a`, twist `dna_gamma`, minor-groove angle `dna_alpha` and interhelix distance
`dna_hh`. They were measured in oxDNA2 as follows:

* **Radius, rise, twist and groove angle** come from a free 64 bp duplex in oxDNA2 at 25 °C and
  1 M Na⁺. The duplex was built in CG3B geometry and run through the same pipeline used for
  origami:
  1. Convert to oxDNA.
  2. CPU Monte Carlo with `DNA_relax`, oxDNA2 grooving and a harmonic backbone.
  3. GPU MD with capped backbone forces.
  4. oxDNA2 MD, 6 minutes in total.

  The last 70% of the trajectory was used, leaving out six pairs at each end (about 7,500 samples
  per term).
* **Interhelix distance** comes from the crossovers of two oxDNA2 origami runs of an
  18,775-nucleotide hinge design (6,429 samples). A lone duplex has no crossovers.

| Constant | Original | oxDNA2 (default now) | Spread in oxDNA2 |
|---|---|---|---|
| `dna_r` (p-b) | 1.0 nm | 0.850 nm | ± 0.018 nm |
| `dna_a` (b-b) | 0.30 nm | 0.347 nm | ± 0.034 nm |
| twist (`dna_gamma`) | 10.1 bp/turn (35.6°) | 10.31 bp/turn (34.9°) | ± 4.7° |
| `dna_alpha` (p-b-p angle) | 120° | 140.8° | ± 3.4° |
| `dna_hh` (b-b-cross) | 2.12 nm (2.12 × `dna_r`) | 2.07 nm | ± 0.20 nm |
| `dna_pp` (derived) | 0.682 nm | 0.617 nm | oxDNA measures 0.626 ± 0.043 |

`dna_pp` follows from the others by pyOrigamiSim's own formula, sqrt(2 r²(1 − cos γ) + a²).
`dna_el` is `dna_r`, as before. Every target derived from these constants follows them:

* the bond lengths (`p-p-*`, `p-b`, `b-b`, `b-b-cross`);
* the angles (`p-b-p-angle`, `backbone-dihedral`, its nick variant, `p-p-cross-angle`);
* the LJ radii (`lj-*`) and the electrostatic radius (`el-p-p`).

Spring constants are unchanged (k = 1000). The interhelix distance is now taken from oxDNA rather
than scaled with the radius: 2.12 × 0.85 would give 1.80 nm.

**Check in pyOrigamiSim:** a 3-minute run of a 3,632-nucleotide square-lattice rectangle on an L4
GPU, with this geometry, gave the following final structure (measured as in section 1):

| Term | Original target | oxDNA2 target | pyOrigamiSim run |
|---|---|---|---|
| radius | 1.000 nm | 0.850 nm | 0.852 nm |
| rise | 0.300 nm | 0.346 nm | 0.351 nm |
| minor groove | 120.0° | 140.8° | 140.8° |
| interhelix | 2.120 nm | 2.070 nm | 2.083 nm |
| p-p | 0.682 nm | 0.617 nm | 0.616 nm |
| twist | 35.6° | 34.9° | 34.6° |

The coordinates pyOrigamiSim starts from still come from cadnano2.5's helix geometry. The
minimisation pulls them to the new targets.

## 3. Reproducing it

The scripts are in origami-particle-builder's `simulation/` folder:

* `oxdna.py`: the CG3B → oxDNA conversion and run pipeline.
* `fit_cg.py`: the bead mapping and term statistics.
* `oxdna_geometry.py`: writes `parameters/oxdna_geometry.yaml`.

```bash
# A free duplex, plus crossovers from saved oxDNA origami runs
python simulation/oxdna_geometry.py --oxdna /path/to/oxDNA --origami RUN_DIR [RUN_DIR ...]
```

oxDNA was v3.8.1, built with CUDA. The compiler and the CUDA runtime must come from the same CUDA
version, otherwise MD crashes with a `malloc` assertion. pyOrigamiSim ran with HOOMD-blue 7.2.2.

## 4. Choosing the geometry

```bash
# Default: the oxDNA2 geometry (parameters/oxdna_geometry.yaml), k = 1000
python ctk_origamisim.py -i design.json

# pyOrigamiSim's original geometry
python ctk_origamisim.py -i design.json -geometry original

# Another geometry file (same layout as parameters/oxdna_geometry.yaml)
python ctk_origamisim.py -i design.json -geometry my_geometry.yaml
```

`PYORIGAMISIM_GEOMETRY` (a geometry file, or `original`) sets the default for scripts that create
`CG3BodySimulation` themselves.
