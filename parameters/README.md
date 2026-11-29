# CG3B DNA geometry parameters

`oxdna_geometry.yaml` holds the DNA geometry that `CG3BodySimulation` uses by default. This file
explains what each parameter means, how its value was obtained from oxDNA2, and which CG3B
targets it sets. [docs/oxdna_geometry.md](../docs/oxdna_geometry.md) has the full measurement and
the check in pyOrigamiSim.

## The beads

CG3B has a phosphate bead **P** for every nucleotide and one base bead **B** for every base pair,
on the helix axis. To measure the geometry in oxDNA2, the beads are placed on an oxDNA2
configuration like this:

* **P** is the nucleotide's oxDNA2 backbone site, at com − 0.34 a1 + 0.3408 a2 in oxDNA units
  (1 unit = 0.8518 nm).
* **B** is the midpoint of the two paired nucleotides' centres of mass. It lies within 0.03 nm of
  oxDNA's helix axis.
* A pair whose oxDNA base sites are more than 0.75 units apart counts as frayed in that
  configuration, and is left out, because CG3B keeps every designed pair bonded.

Each parameter is a distance or angle measured on these beads over many configurations. The value
used is the **median**, and the `sd` in the `measured` block is the robust spread
(1.4826 × median absolute deviation). The `measured` block calls the median `mean`.

## The parameters

The `pyorigamisim` block of the YAML holds the five independent constants. Lengths are in nm and
angles in degrees.

| Key | Code | Definition on the beads | Measured in | oxDNA2 | Original |
|---|---|---|---|---|---|
| `dna_r` | `dna_r` | P–B distance: the backbone radius | 64 bp duplex | 0.8499 nm (± 0.018) | 1.0 nm |
| `dna_a` | `dna_a` | B–B distance between neighbouring pairs: the rise | 64 bp duplex | 0.3465 nm (± 0.034) | 0.30 nm |
| `bp_per_turn` | `dna_gamma` = 360° / `bp_per_turn` | Dihedral P[j]–B[j]–B[i]–P[i] for a step i → j (5′ → 3′): the twist per base pair | 64 bp duplex | 10.309 (34.922° ± 4.7°) | 10.1 (35.64°) |
| `dna_alpha_deg` | `dna_alpha` | Angle P–B–P′ between the two phosphates of one pair: the minor-groove angle | 64 bp duplex | 140.803° (± 3.4°) | 120° |
| `dna_hh` | `dna_hh` | B–B distance between the pairs either side of a crossover: the interhelix distance | origami crossovers | 2.0697 nm (± 0.20) | 2.12 × `dna_r` |

The dihedral is measured with HOOMD's convention, so `dna_gamma` is directly the r0 of
`backbone-dihedral`.

### How the values were measured

* **`dna_r`, `dna_a`, `bp_per_turn`, `dna_alpha_deg`:** a free 64 bp duplex in oxDNA2, at 25 °C
  and 1 M Na⁺.
  * The duplex was built in pyOrigamiSim's original CG3B geometry, then converted to oxDNA and run
    through the same pipeline used for whole origami: Monte Carlo relaxation, MD with capped
    backbone forces, then oxDNA2 MD, 6 minutes in total.
  * The statistics use the last 70% of the trajectory and leave out six pairs at each end, which
    fray. That gives about 7,500 samples per term (3,800 for the groove angle, which is counted
    once per pair).
  * Because the duplex started from the original geometry, the values are what oxDNA2 relaxes it
    to, not what it started from.
* **`dna_hh`:** a lone duplex has no crossovers, so this comes from two oxDNA2 runs of an
  18,775-nucleotide hinge origami. It is the B–B distance across each crossover (6,429 samples).
  pyOrigamiSim previously scaled this distance with the radius (2.12 × `dna_r`). With the oxDNA2
  radius that would give 1.80 nm, much shorter than oxDNA2's 2.07 nm, so the measured value is
  used directly.

## Derived quantities

pyOrigamiSim derives the rest from these constants with its own formulas, unchanged:

| Code | Formula | oxDNA2 geometry | Original |
|---|---|---|---|
| `dna_pp` | sqrt(2 `dna_r`² (1 − cos `dna_gamma`) + `dna_a`²): P–P distance along a strand | 0.6166 nm | 0.6817 nm |
| `dna_el` | `dna_r` | 0.8499 nm | 1.0 nm |

As a check, oxDNA2 itself gives a P–P distance along a strand of 0.626 ± 0.043 nm
(`phosphate_phosphate` in the YAML), close to the derived `dna_pp`.

## Which CG3B targets they set

| Constant | r0 of these `sim_params` terms |
|---|---|
| `dna_pp` | `p-p-rigid`, `p-p-soft`, `p-p-cross`, `lj-p-p-intrin`, `lj-p-p-inter`, `lj-p-b`, `lj-b-b` |
| `dna_r` | `p-b` |
| `dna_a` | `b-b` |
| `dna_gamma` | `backbone-dihedral`, `backbone-dihedral-nick`, `p-p-cross-angle` |
| `dna_alpha` | `p-b-p-angle` |
| `dna_hh` | `b-b-cross` |
| `dna_el` | `el-p-p` |

**Unchanged:**
* Every spring constant (k = 1000 for the bonded terms).
* The targets fixed by symmetry: `axis-angle` (180°), `b-b-p-angle` (90°), `b-b-cross-angle` (90°)
  and `b-b-cross-dihedral` (0°). oxDNA2 gives 169° ± 6.5° for the axis angle in origami and
  90.2° ± 7.3° for `b-b-p-angle`, consistent with these.
* `nick_factor` and `lj-h-h`.

## Using another geometry

`read_dna_geometry` reads the `pyorigamisim` block of a YAML file (or the top level, if there is no
such block). It needs `dna_r`, `dna_a`, `bp_per_turn` and `dna_alpha_deg`. `dna_hh` is optional;
without it the interhelix distance is 2.12 × `dna_r`, as in the original model. The other blocks
are documentation only.

```yaml
pyorigamisim:
  dna_r: 0.8499
  dna_a: 0.3465
  bp_per_turn: 10.309
  dna_alpha_deg: 140.803
  dna_hh: 2.0697
```

```bash
python ctk_origamisim.py -i design.json -geometry my_geometry.yaml   # another geometry
python ctk_origamisim.py -i design.json -geometry original           # pyOrigamiSim's original one
```

`PYORIGAMISIM_GEOMETRY` (a file path, or `original`) sets the default for scripts that create
`CG3BodySimulation` themselves.

## Regenerating `oxdna_geometry.yaml`

The YAML is written by `simulation/oxdna_geometry.py` in
[origami-particle-builder](https://github.com/turalaksel/origami-particle-builder), using its
oxDNA conversion (`oxdna.py`) and bead mapping (`fit_cg.py`):

```bash
python simulation/oxdna_geometry.py --oxdna /path/to/oxDNA --origami RUN_DIR [RUN_DIR ...]
```

`--origami` takes saved oxDNA origami run folders (`topology.top`, `pairs.txt`, `md_traj.dat`),
for `dna_hh`. Without them, `dna_hh` is left out and falls back to 2.12 × `dna_r`. The script writes
the header for the builder repository; the header of the copy here was edited for pyOrigamiSim.
