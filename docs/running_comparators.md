# Running the comparator simulators: oxDNA2, mrDNA, SNUPI v3.10 and DeepSNUPI

This guide accompanies the UC3B (`pyOrigamiSim`) release and its Zenodo archive (DOI 10.5281/zenodo.24761498). It documents how we ran oxDNA2, mrDNA, SNUPI v3.10 and DeepSNUPI on caDNAno JSON designs on Linux workstations and Slurm clusters, and how we scored every output against deposited cryo-EM models under one RMSD definition. oxDNA2 and mrDNA ran in Apptainer containers built from the recipes archived under `code/comparator-recipes/` (`Dockerfile.oxdna` and `Dockerfile.mrdna-1.0a`), SNUPI ran natively under MATLAB Runtime R2022b, and DeepSNUPI ran in a Python 3.9 environment. Angle-bracket placeholders (`<work_dir>`, `<image.sif>`, `<design>`, `<seed>`, `<account>`, `<gpu_partition>`, `<mcr_root>`, `<snupi_dir>`) stand for site-specific values, and paths under `/opt` and `/workspace` are container paths created by the Dockerfiles.

## Summary

| | oxDNA2 | mrDNA | SNUPI v3.10 | DeepSNUPI |
|---|---|---|---|---|
| Version and backend | oxDNA2 model; `Dockerfile.oxdna` targets engine release 3.7.0 with CUDA, plus tacoxDNA, on `nvidia/cuda:12.4.1-devel-ubuntu22.04` | mrDNA tag `1.0a` (2020-03-05) with ARBD `arbd-may24-beta`, on `nvidia/cuda:12.8.1-devel-ubuntu22.04` | Compiled MATLAB static finite-element solver under MATLAB Runtime R2022b | Python 3.9, PyTorch 2.0.0 (`cu118` wheels), PyTorch Geometric 2.3.1 |
| Documented hardware | One NVIDIA GPU (tested on V100 32 GB and H100), 8 GB host RAM | One NVIDIA GPU (tested on V100 and RTX 4090), 8 GB host RAM | CPU only; isolated 8-core AMD EPYC Zen 4 allocations | CUDA 11.8 Python environment; GPU memory requirement not benchmarked |
| Input preparation | caDNAno JSON to `.top` and `.dat` via oxView (or tacoxDNA); mutual-trap force file for relaxation | Reads caDNAno JSON directly | Reads caDNAno JSON directly; `Input.txt` sets lattice (`S` or `H`) and design path; `.snp` sets parameters | Upstream inference writes SNUPI-order XYZ and per-design JSON metadata |
| Recorded wall time | About 5 h relaxation overhead on H100; ~8 h total at 2 × 10⁸ production steps; 28–30 h reported for the full benchmark pipeline | Coarse stage ~10 min; full 2 × 10⁷-fine-step run took ~4–4.5 h on the benchmark GPU and ~9.5 h on a V100 | Default 2.5 nm cutoff: median 183 s (126hb: 671 s). Tuned 4.0 nm cutoff: median 455 s (126hb: 2,280 s) | Recorded per design as `pred_time_s` |
| Primary failure mode | Sequence assignment differs between tacoxDNA and oxView, so topologies and configurations from different converters do not pair by index | The later build we tested (`v1.0a.dev211`, `daa1ea2`) gave 44.6 Å vs the published 8.3 Å on Pointer v1 | Default `ES_R_CUT = 2.5 nm` compresses cross-sections; set `ES_R_CUT 4.0`. `16hb` aborts at initialization | Upstream inference entry point and checkpoint are external; `rmsd_vs_snupi_nm` is in nm against SNUPI, distinct from cryo-EM RMSD in Å |

Benchmark reference panel and lattice designations, required by both oxDNA converters and SNUPI (`7ARQ` supersedes obsolete `6ZQL`):

| Design | PDB accession | Lattice |
|---|---|---|
| Pointer v1 | `4V5X` | Square (`S`) |
| Pointer v2 | `7ARE` | Square (`S`) |
| Twisttower | `7ARV` | Square (`S`) |
| Twisttower TC | `7ARY` | Square (`S`) |
| 48hb brick | `7ART` | Honeycomb (`H`) |
| 16hb | `7ARQ` | Honeycomb (`H`) |
| 126hb | `7AS5` | Honeycomb (`H`) |
| B brick (held-out) | `7NPN` | Honeycomb (`H`) |

## 1. oxDNA2

### Build and provenance

For one or two structures, the `oxDNA.org` web server runs uploaded `.top` and `.dat` files on hosted GPUs (see https://oxdna.org/example for sample files). For batch GPU runs, compile oxDNA (https://github.com/lorenzo-rovigatti/oxDNA) from source with CUDA:

```bash
git clone https://github.com/lorenzo-rovigatti/oxDNA.git
cd oxDNA
mkdir build && cd build
cmake .. -DCUDA=ON
make -j"$(nproc)"
```

Our container recipe (`comparator-recipes/Dockerfile.oxdna`, based on `nvidia/cuda:12.4.1-devel-ubuntu22.04`) adds portability flags so one image runs across workstations and cluster nodes with different CPUs and GPUs:

```bash
cmake "<oxdna_src>" \
    -DCUDA=ON \
    -DCUDA_COMMON_ARCH=ON \
    -DCMAKE_INSTALL_PREFIX=/opt/oxdna \
    -DNATIVE_COMPILATION=OFF
make -j"$(nproc)"
```

`NATIVE_COMPILATION=OFF` prevents host-specific CPU instruction failures when an image built on one machine runs on another. The recipe installs `oxDNA`, `DNAnalysis` and `confGenerator` to `/opt/oxdna/bin`, places `liboxdna_common.so` in `/opt/oxdna/lib` (keep this shared library alongside the binaries if you relocate them), removes stale Ubuntu `pkg_resources` and `setuptools` directories under `/usr/lib/python3/dist-packages` before bootstrapping Python 3.12 `pip`, installs oxDNA analysis tools from `analysis/`, and copies `tacoxDNA` to `/opt/tacoxdna`.

Before building with `Dockerfile.oxdna`, stage the upstream repositories in the Docker build context:

| Build-context path | Upstream source |
|---|---|
| `repos/upstream/oxdna` | `https://github.com/lorenzo-rovigatti/oxDNA` |
| `repos/upstream/tacoxdna` | `https://github.com/lorenzo-rovigatti/tacoxDNA` |

Record the actual oxDNA commit hash, container image digest and interaction model selected in the input files: the `3.7.0` comment in `Dockerfile.oxdna` does not pin a local source checkout, and engine version and physical model (`oxDNA2`) are separate fields.

### caDNAno conversion

`oxView` is a browser application: import the caDNAno `.json`, select the lattice (`square` or `honeycomb`) and export `.top` and `.dat`. Our corrected sequence-dependent benchmark used this route. `tacoxDNA` (https://github.com/lorenzo-rovigatti/tacoxDNA) provides a command-line alternative (`cadnano_oxDNA.py`), with square- and hexagonal-lattice test cases under `tests/cadnano_oxDNA/`, and performs format conversion only without writing simulation inputs.

Sequence assignment is the main source of silent errors. `tacoxDNA` and `oxView` map bases to physical positions differently. We withdrew an earlier three-replica Pointer v1 set after finding misassigned staple and scaffold sequences. Always verify that the scaffold sequence in the generated `.top` matches the intended scaffold at known coordinates, record which converter wrote each file, and never combine a `.top` from one converter with a configuration from the other.

Each design run directory needs the `.top` topology, the initial lattice `.dat`, the stage input files and `external_forces.txt`. Mutual-trap forces keep designed base pairs together during relaxation. The `oat generate_force` tool in oxDNA analysis tools writes mutual traps from base pairs present in a configuration; verify trap coverage when starting from an unrelaxed lattice configuration. For complete working origami input sets, consult the Doye ORA dataset (DOI 10.5287/bodleian:vgqKg0rYo; https://ora.ox.ac.uk/objects/uuid:7a111527-3c1a-4c0f-af89-774b01f43abd; Doye et al., *Methods in Molecular Biology* 2639, 93–112, 2023), which bundles square-lattice Pointer and hexagonal-lattice examples with `input_min`, `input_relax` and `input_sim`, and the Zenodo box-origami deposit (DOI 10.5281/zenodo.2601842), which includes a mutual-trap force file.

### Relaxation and production protocol

Our deployment runs four stages sequentially from separate input files, following Doye et al. (2023) and Haggenmueller et al. (2025, *Small Methods*):

1. Monte Carlo relaxation with mutual traps (`input_mc_relax`; our setup notes give `T = 0.1` and `10⁴` steps; the archived input files are authoritative).
2. MD relaxation with mutual traps (`input_md_relax`; our setup notes give `dt = 0.001` and `max_backbone_force = 10`).
3. Free equilibration (`input_equil`).
4. Production MD (`input_prod`; oxDNA2 at 0.5 M monovalent salt, `dt = 0.003–0.005`, `10⁹` steps in the single-trajectory benchmark cohort described in Methods).

Keep input templates self-consistent. The Doye tutorial bundle uses three files (`input_min`, `input_relax`, `input_sim`) with a modified FENE relaxation potential (`F_max`), whereas our cluster pipeline uses the four-file layout above; do not mix parameter keys across templates.

On an H100 GPU for Pointer v1 (15,238 nucleotides, 162 strands), the three pre-production stages consume about 5 h. In Supplementary Note 7, total pipeline wall time is reported as 28–30 h per seed for the full production run and ~8 h for a shorter `2 × 10⁸`-step production run (~200 frames, capturing over 90% of within-run time-averaging benefit); exact runtimes scale with design size and print frequency, so benchmark a short production segment on your target GPU before choosing Slurm wall limits. With a larger GPU budget, run three independent seeds and time-average the second half of each production trajectory.

A Slurm script that runs all four stages inside the Apptainer image on node-local `/tmp` and copies outputs back even on early exit:

```bash
#!/bin/bash
#SBATCH --account=<account>
#SBATCH --partition=<gpu_partition>
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=<walltime>
#SBATCH --mem=8G
#SBATCH --job-name=oxdna-<design>-s<seed>
#SBATCH --output=<work_dir>/logs/oxdna-<design>-s<seed>-%j.out

export DESIGN="<design>"
export SEED="<seed>"

apptainer exec --nv --writable-tmpfs --pwd /workspace \
    --bind "<work_dir>/oxdna:/workspace/oxdna:ro" \
    --bind "<work_dir>/results:/workspace/results" \
    "<work_dir>/<oxdna.sif>" \
    bash -c 'set -euo pipefail
RUNDIR="/tmp/oxdna_run/${DESIGN}/seed_${SEED}"
OUTDIR="/workspace/results/oxdna/${DESIGN}/seed_${SEED}"
mkdir -p "$RUNDIR" "$OUTDIR"
trap '\''cp -u "$RUNDIR/"*.dat "$OUTDIR/" 2>/dev/null || true'\'' EXIT
cp "/workspace/oxdna/${DESIGN}/"* "$RUNDIR/"
cd "$RUNDIR"
for inp in input_mc_relax input_md_relax input_equil input_prod; do
    sed -i "s/^seed = .*/seed = ${SEED}/" "$inp"
done
/opt/oxdna/bin/oxDNA input_mc_relax
/opt/oxdna/bin/oxDNA input_md_relax
/opt/oxdna/bin/oxDNA input_equil
/opt/oxdna/bin/oxDNA input_prod'
```

Staging inputs in node-local `/tmp` avoids slow trajectory writes over shared parallel filesystems, and the `EXIT` trap preserves completed `.dat` files if a job hits its wall-time limit. Confirm that every input file already contains a `seed =` line (otherwise `sed` leaves the seed unchanged) and that `conf_file`, `topology` and `external_forces_file` resolve inside the run directory. Confirm completion by checking that `prod_last.dat`, `prod_traj.dat` and `prod_energy.dat` exist and that `prod_energy.dat` contains no `NaN` or `inf` values. On Pointer v1, potential energy held near −1.12 through production, radius of gyration stabilized at 143 ± 0.4 Å by the end of MD relaxation, and about 100 base pairs (1.4%) opened during equilibration and remained open.

### UC3B to oxDNA handoff

We do not provide a validated UC3B-to-oxDNA handoff. A prototype reconstructed a geometrically plausible Pointer v1 configuration in `tacoxDNA` nucleotide order, which cannot pair with an `oxView` topology. We have not tested whether it shortens relaxation or preserves the production ensemble, so do not skip oxDNA relaxation.

### Scoring oxDNA trajectories

Our internal benchmark harness scores oxDNA production trajectories against a deposited cryo-EM model by mapping each nucleotide to its caDNAno `(virtual helix, base index)` identity, taking the midpoint of paired nucleotides for each double-stranded base pair, and Kabsch-aligning against the reference (Section 5). Four implementation details matter if you write or adapt a trajectory scorer:

- Always derive the nucleotide-to-caDNAno index map from the **untouched pre-relaxation lattice configuration** written by the converter; passing `md_relax_last.dat` breaks the mapping.
- Match frames across replicas by index only when all replicas share the same output print interval, and truncate multi-replica comparisons to the shortest trajectory.
- Plain-text oxDNA trajectories are large: reading full trajectories into RAM and writing per-frame temporary files requires memory and scratch space covering all replicas simultaneously, and per-replica scratch directories must be keyed by unique replica IDs (never parent folder basenames alone) to avoid silent overwrites.
- Keep estimators distinct: averaging per-frame scalar RMSDs over time gives a higher number than superposing frames into a time-mean structure and scoring that mean once (2.18 Å average gap across our seven designs, 95% interval 1.91–2.45 Å). Report `ddof=1` across multiple seeds and omit uncertainty intervals for a single trajectory.

## 2. mrDNA

### Select the version before building

Pin tag `1.0a` (2020-03-05) from https://gitlab.engr.illinois.edu/tbgl/tools/mrdna when reproducing the published accuracy of Maffeo and Aksimentiev (2020, *Nucleic Acids Research*). Keep these builds distinct:

| Build | Source identity | Observed behavior |
|---|---|---|
| Paper-era reproduction (`Dockerfile.mrdna-1.0a`) | Tag `1.0a` (2020-03-05) | Reproduces published Pointer v1 accuracy: 9.9 Å single replica, 10.4 ± 0.3 Å mean of 16 single runs under harmonized topology scoring (single test jobs scored from the stage PDB gave 11.31 Å on V100 and 11.05 Å on RTX 4090) |
| Diverged development build | `v1.0a.dev211`, commit `daa1ea2` | 44.6 Å on Pointer v1 across 16 replicas of 2 × 10⁷ fine steps (single replicas 43.5–48.0 Å); coarse stage rose from 18.5 Å at start to 50.8 Å, and fine stage recovered only ~6 Å |

Between `1.0a` and `daa1ea2`, commits modified both the caDNAno reader and simulation physics, including helix orientation handling, bead-model generation and persistence-length parameters. We did not isolate a single causal commit. Longer trajectories and more replicas each left the `daa1ea2` divergence in place.

### Build ARBD and mrDNA

Our paper-version container (`comparator-recipes/Dockerfile.mrdna-1.0a`) starts from `nvidia/cuda:12.8.1-devel-ubuntu22.04` and compiles ARBD (obtained from the Aksimentiev group, https://bionano.physics.illinois.edu/arbd) from `arbd-may24-beta.tar.gz`:

```bash
cmake "<arbd_src>" \
    -DCMAKE_CUDA_ARCHITECTURES="70;80;86;89;90" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCUDA_INCLUDE_DIRS=/usr/local/cuda/include
make -j"$(nproc)"
```

List every GPU architecture the image will run on: `70;80;86;89;90` covers V100 (70), A100 (80), RTX 30-series (86), RTX 4090 (89) and H100 (90). An ARBD binary compiled without the execution GPU's architecture fails at runtime; RTX 4090 (`sm_89`) needs CUDA ≥ 11.8, and we built with 12.8.1. The image installs `arbd` into `/opt/arbd/bin` and prepends it to `PATH`.

Before building with `Dockerfile.mrdna-1.0a`, stage these upstream sources in the build context:

| Build-context path | Upstream source |
|---|---|
| `tools/arbd/arbd-may24-beta.tar.gz` | ARBD `arbd-may24-beta` source archive |
| `repos/vendor/cadnano2.5` | `https://github.com/douglaslab/cadnano2.5` (commit `a845d5aa544ffd21ab62fc10f38096fb8d4e0bc3`) |
| `repos/vendor/mrdna-1.0a` | `https://gitlab.engr.illinois.edu/tbgl/tools/mrdna` checked out at tag `1.0a` |

`Dockerfile.mrdna-1.0a` builds Python 3.9 with `numpy>=1.14,<1.24` and resolves headless runtime blockers that otherwise stall batch jobs:

- **Interactive privacy prompt.** mrDNA prompts for usage reporting on first import. The Dockerfile pre-writes `mrdna.conf` (`{"reporting_allowed": false}`) under root's home at build time, which Apptainer does not read because Apptainer executes as the host user. Under Apptainer, create `~/.local/share/mrdna.conf` containing `{"reporting_allowed": false}` on the host, or set `XDG_DATA_HOME` to a directory that holds it.
- **Headless Qt imports.** `cadnano2.5` imports Qt at module load; the image writes a minimal `PyQt6` stub (`QtGui`, `QtWidgets`, `QtCore`) into site-packages so no GUI stack is needed.
- **Removed `inner1d` import.** The image patches `cadnano/part/nucleicacidpart.py` to fall back from `numpy.core.umath_tests.inner1d` to `numpy.einsum("ij,ij->i", u, v, out=out)`.

### Running replica ensembles

mrDNA reads caDNAno JSON directly. Run each replica in its own output directory:

```bash
apptainer exec --nv --writable-tmpfs --pwd /workspace \
    --bind "<work_dir>/designs:/workspace/designs:ro" \
    --bind "<work_dir>/results:/workspace/results" \
    "<work_dir>/<mrdna-1.0a.sif>" \
    mrdna "designs/<design>.json" \
        -d "results/mrdna/<design>_seed_<seed>" \
        -g 0 \
        --coarse-steps 5000000 \
        --fine-steps 20000000 \
        --temperature 310
```

The command above uses `5 × 10⁶` coarse steps (1,000 ns), whereas Maffeo and Aksimentiev (2020) used ~`4 × 10⁶` coarse steps (800 ns). Protocol values audited against the paper and source:

| Parameter | Paper protocol | CLI default |
|---|---|---|
| Coarse stage | 5 bp/bead, 200 fs timestep, ~4 × 10⁶ steps (800 ns) | 10⁷ steps |
| Fine stage | 2 beads/bp (center + orientation), 40 fs timestep, 2 × 10⁷ steps (800 ns) | 10⁷ steps |
| Temperature | 310 K | 295 K |
| Debye length | 11.1 Å (25 mM MgCl₂) | 11.1 Å |
| Coarse local twist | Off | Off |
| Replicas | 16 | 1 |

Verify the exact CLI options (`--temperature`, step counts and RNG seeding) against `mrdna --help` inside the `1.0a` image: our flag audit inspected the newer source tree, and the command above places `<seed>` only in the output directory name. Directory names do not set independent RNG streams; record the actual seed mechanism in your run manifest.

A `5 × 10⁶`-step fine stage is only a smoke test and does not equilibrate; use at least `2 × 10⁷` fine steps. The coarse stage finishes in ~10 min. A full `2 × 10⁷`-fine-step run (coarse plus fine stages and output generation) took ~4–4.5 h on an H100-class benchmark GPU and ~9.5 h on a V100 (0.84 ms/step). Each fine-stage DCD holds 2,001 frames (~350 MB for a 7,249-bp design, ~6 GB for 16 replicas). On Slurm, submit one job per replica with one GPU and 8 GB host RAM.

### Reading trajectories and topology mapping

Under `output/`, mrDNA writes stage trajectories and structures indexed by stage: `<design>-0.dcd` for the coarse stage, `<design>-1.dcd` for the fine stage (the trajectory we score), and when additional stages or atomistic reconstruction are enabled, `-2`/`-3` DCDs and PDBs (second fine stage and all-atom output), each paired with a PSF and PDB. Every stage PDB holds the **initial configuration of that stage**: stage-1 PDB coordinates match DCD frame 0 exactly and differed by 28 Å from the final Pointer v1 frame. Always read simulated structures from the DCD.

In the fine stage, each double-stranded base pair has one helix-axis `"DNA"` bead. In the fine-stage PDB of the builds we examined, the occupancy column stores the caDNAno virtual-helix number and the temperature-factor column stores the base index. The all-atom PDB does not carry these values: both columns are `0.00` because the writer reads `segment.bp_to_zidx` while only `segment._cadnano_bp_to_zidx` exists and a `try/except` hides the error. In the all-atom PDB, all atoms are on chain A, segments are separated by columns 73–76, residue numbering restarts in each segment, and the scaffold is the segment with the most C1′ atoms (`S024` for Pointer v1, not the first segment). mrDNA's bead-to-base-pair spline uses `interpolate.splprep(..., s=0, k=1)`, a piecewise-linear fit that returns exact bead positions at fine resolution, so reading fine-stage center beads directly is equivalent.

A separate candidate container build patches mrDNA to emit a launch-time JSON topology sidecar mapping every particle to its caDNAno `(virtual helix, base index)` and validates it against the finished DCD. That candidate image was not used for the benchmark numbers reported here.

### Pitfalls

- Nearest-neighbor matching hides broken structures. On a diverged Pointer v1 stage-PDB starting structure, deterministic topology matching over all 7,249 base pairs gave 44.4 Å while geometric nearest-neighbor matching kept 35% of positions and reported 13.3 Å.
- The published 8.3 Å Pointer v1 value uses a spline-ordered reference (`2-exp-bp-coms.dat`) that is not part of the public mrDNA repository. Against the phosphate-midpoint reference we used in an earlier audit (not re-measured against our production paired-ring-centroid reference), `2-exp-bp-coms.dat` sat 3.40 Å away by Kabsch RMSD, and on the authors' non-public 16-replica trajectories the two references differed by ~0.8 Å (8.64 Å vs 9.45 Å).
- State the retained averaging window explicitly: published and historical analyses used the final 600 ns or final 50% of fine-stage frames, whereas our harmonized cross-simulator comparison evaluated the final 25%.

## 3. SNUPI v3.10

### Headless MATLAB Runtime setup

SNUPI v3.10 (Lee et al., *Nature Communications* 12, 3062, 2021; dynamics extension Lee et al., *Nature Communications* 2023) is distributed as a compiled MATLAB executable requiring MATLAB Runtime R2022b (~3 GB, free without a MATLAB license; https://www.mathworks.com/products/compiler/matlab-runtime.html). Obtain SNUPI v3.10 from the upstream Kim group distribution, unpack it to `<snupi_dir>`, install MATLAB Runtime R2022b to `<mcr_root>`, and launch from `<snupi_dir>` so relative paths in `Input.txt` and `LD_LIBRARY_PATH` resolve:

```bash
cd "<snupi_dir>"
./run_SNUPI.sh "<mcr_root>"
```

The launcher sets `LD_LIBRARY_PATH` to a single colon-separated string before starting the binary, and on glibc 2.17 hosts (RHEL 7 variants) preloads `<mcr_root>/bin/glnxa64/glibc-2.17_shim.so`:

```text
LD_LIBRARY_PATH=.:<mcr_root>/runtime/glnxa64:<mcr_root>/bin/glnxa64:<mcr_root>/sys/os/glnxa64:<mcr_root>/sys/opengl/lib/glnxa64
```

A "cannot open shared object" error indicates a missing path entry or a mismatched MATLAB Runtime release.

Place the headless `.snp` parameter file in `<snupi_dir>/designs/` (our integration used `designs/headless.snp`, configured per the upstream SNUPI v3.10 distribution) with:

| Setting | Value | Purpose |
|---|---|---|
| `DO_STT` | `1` | Enable nonlinear static analysis |
| `DO_DYN` | `0` | Disable dynamics |
| `STT_PLOT_IND` | `0` | Disable plotting on headless nodes |
| `STT_FINL_XYZ` | `1` | Write final helix-axis XYZ coordinates for RMSD scoring |
| `STT_FINL_PDB` | `0` | Disable atomic PDB export (avoids staple CSV rejection) |

Static mode is deterministic, so one run per design suffices. Our controlled timing study used isolated 8-core AMD EPYC Zen 4 allocations with `export MKL_NUM_THREADS=8` (the environment variable caps thread count and does not allocate or isolate cores). MATLAB Runtime startup alone takes about 65 s per invocation.

### Input files and lattice codes

SNUPI reads caDNAno JSON directly. Place design files under `<snupi_dir>/designs/` and list each design in `Input.txt` with its lattice code (`S` square, `H` honeycomb) and path without the `.json` extension (comment lines in `Input.txt` start with `%`):

```text
% Lattice  Design path (without .json)
S  designs/<square_design>
H  designs/<honeycomb_design>
```

Set the lattice letter explicitly per design from the table in the Summary. An early batch wrapper defaulted every design except one named honeycomb input to `S`, silently misclassifying `16hb`, `126hb` and held-out `7NPN`.

Atomic PDB export requires a staple-sequence CSV (`Start,End,Sequence,Length,Color`). SNUPI rejected the CSVs generated from our designs (`Please check the lattice-type and not place the BP-deletion to ends of staple DNA`), blocking PDB export without affecting static XYZ coordinates. Keep `STT_FINL_PDB 0` and score `*_STT.xyz`.

### Default and tuned electrostatic cutoff

SNUPI's published static defaults are `DO_ES = 1`, `ES_MG = 20 mM`, `ES_R_CUT = 2.5 nm`, `STT_STEP = 30`, `ES_TEMP = 300 K` and `ES_QEFF_USER = 0`. Because `2.5 nm` (25.0 Å) is shorter than the 26.1–27.7 Å inter-helix spacing in folded cryo-EM bundles, electrostatic repulsion truncates before helices reach their equilibrium separation. Default equilibria settle at 22.8–23.7 Å neighbor spacing, compressing transverse cross-sections by 12–19% while axial length stays within 1–3% of cryo-EM.

Changing one parameter in the `.snp` file removes most of this compression (keep `ES_MG` at 20 mM and write default and tuned runs to separate output directories):

```text
ES_R_CUT 4.0
```

Across the six converging calibration designs, raising `ES_R_CUT` from 2.5 nm to 4.0 nm lowered mean harmonized RMSD from 16.91 Å to 12.05 Å:

| Design | Default 2.5 nm (Å) | Tuned 4.0 nm (Å) | Default wall time (s) | Tuned wall time (s) |
|---|---:|---:|---:|---:|
| Pointer v1 | 13.85 | 9.62 | 163 | 353 |
| Pointer v2 | 13.89 | 6.75 | 161 | 363 |
| Twisttower | 18.92 | 12.23 | 248 | 418 |
| Twisttower TC | 16.04 | 11.23 | 174 | 492 |
| 48hb brick | 18.18 | 18.40 | 192 | 513 |
| 126hb | 20.57 | 14.06 | 671 | 2,280 |
| B brick (held-out) | 11.27 | 11.27 | 80 | 81 |

Wall times in the table are from the isolated 8-core AMD EPYC Zen 4 study (Supplementary Note 4); only these isolated timings are directly comparable across conditions (earlier unisolated workstation runs recorded 17–27 s on a smaller subset and 296–1,727 s in Supplementary Note 7). The 4.0 nm cutoff increases solve time by 1.7–3.4× on the calibration designs. Other user-exposed parameter changes did not improve accuracy:

- Lowering `ES_MG` to 10 mM at `ES_R_CUT = 4.0 nm` degraded six of seven designs and triggered Newton step bisections on `126hb`.
- Overriding `ES_QEFF_USER` degraded accuracy in both directions.
- Raising `ES_ITER_NUM` to 6 and `STT_STEP` from 30 to 50 changed RMSD by less than 0.02 Å, confirming the default iteration budget is converged.
- Disabling electrostatics (`DO_ES = 0`) raised RMSD above 21 Å.

Run both 2.5 nm and 4.0 nm and report both.

### Outputs and known failure modes

Each run writes into `OUTPUT/` (under `OUTPUT/<design>_[timestamp]` or `OUTPUT/designs/` depending on the path in `Input.txt`):

| File | Content |
|---|---|
| `*_STT.xyz` | Final static coordinates in Å, one node per double-stranded base pair at the helix axis |
| `*_STT_STRCT.pdb` | Coarse structural PDB; residue name `H<N>` corresponds to caDNAno virtual helix `N − 1` |
| `*_STT_ELECT.pdb` | Electrostatic model |
| `*_STT.mat` | MATLAB restart state |
| `*.log` | Solver log; confirm `SOLUTION CONVERGED` |

Known failure modes:

- **`16hb` (`7ARQ`) aborts during initialization.** SNUPI exits after ~11 s with return code 249 and `Index exceeds the number of array elements. Index must not exceed 0. Error in set_HJ_INFO (line 215)`. Setting `DO_PAR_REL 0` or `ES_R_CUT 4.0` reproduces the crash. Report `16hb` as an initialization failure and exclude it from converged-only means.
- **Circular or closed designs are rejected** in the tested v3.10 build.
- **Slender honeycomb bricks do not improve at 4.0 nm.** On `48hb brick` (18.40 Å) and held-out `7NPN` (11.27 Å), widening inter-helix spacing increases left-handed twist error, which cancels the cross-section gain.

### Pitfalls

- XYZ nodes are ordered by ascending caDNAno virtual helix and then ascending base index, never by scaffold 5′ to 3′ routing. Assuming scaffold order matched only 13–38% of points.
- Only non-skip double-stranded positions (`scaffold` and `staple` both present, `skip != -1`) receive XYZ nodes. Including single-stranded loops shifts all later indices and drives RMSD above 100 Å (`Twisttower TC` has 7,750 nodes for an 8,064-nt scaffold). Verify the expected node count before alignment.
- Coordinates are already in Å (28 consecutive bp span ~95 Å); apply no unit conversion.
- Iterative-closest-point alignment biases RMSD downward by fitting agreeing subsets (9.17 Å vs 16.52 Å under deterministic topology matching on the same five designs).
- Match design names exactly. A substring match between `Twisttower` and `Twisttower TC` dropped `Twisttower TC` from an early automated summary.

## 4. DeepSNUPI

### Environment setup

DeepSNUPI (the base-pair-level graph neural network companion to SNUPI from the Kim group) runs in a Python 3.9 environment with CUDA 11.8 PyTorch and matching PyTorch Geometric wheels. Preserve the installation order, `-c conda-forge` channel and `-f` wheel index so `torch_scatter`, `torch_sparse`, `torch_cluster` and `torch_spline_conv` install as prebuilt binaries matching `torch==2.0.0+cu118`:

```bash
export MAMBA_ROOT_PREFIX="<work_dir>/mamba"
MM="<micromamba_executable>"

"$MM" create -y -c conda-forge -p "<work_dir>/envs/deepsnupi" python=3.9
PY="<work_dir>/envs/deepsnupi/bin/python"

"$PY" -m pip install --upgrade pip
"$PY" -m pip install torch==2.0.0 torchvision==0.15.0 --index-url https://download.pytorch.org/whl/cu118
"$PY" -m pip install torch_geometric==2.3.1
"$PY" -m pip install torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
"$PY" -m pip install roma==1.3.2 scipy mat73 tqdm numpy
```

Stop on any failed step and archive `pip freeze` alongside your runs so the unpinned scientific packages (`scipy`, `mat73`, `tqdm`, `numpy`) are recorded.

### Inference and scoring contract

The upstream DeepSNUPI repository, pretrained checkpoints and inference entry point are external to this archive; run upstream inference inside the environment above and record the model revision, checkpoint digest and GPU used.

Our harmonized scoring harness expects two outputs from inference:

1. One coordinate file per successful design (`<design>_DEEPSNUPI.xyz` or the path given in `xyz_path`), in SNUPI XYZ format and SNUPI node order (Å).
2. A JSON list with one record per design holding `design`, `status` (`"ok"` on success), `best_model`, `num_nodes`, `pred_time_s`, `rmsd_vs_snupi_nm` and optionally `xyz_path`.

Score each prediction through the same SNUPI XYZ extractor, deterministic caDNAno topology correspondence and proper Kabsch alignment used in Section 3. Keep one deposited `.cif` per reference directory, map design names to reference accessions by exact lookup (not substring matching, which collides on `Twisttower` and `Twisttower TC`), and retain failed predictions as unscored rows so success rates remain transparent. Note that `rmsd_vs_snupi_nm` is agreement with SNUPI in nm, whereas harmonized cryo-EM RMSD is in Å.

## 5. Cross-simulator containers and harmonized RMSD

### Docker to Apptainer deployment

Build each simulator image with Docker on a build host, convert it to an Apptainer/Singularity SIF using your site's documented conversion procedure (pulling from a registry or converting a local Docker archive), and record the resulting SIF SHA-256 digest. The oxDNA and mrDNA SIF images are each about 5 GB.

Every container follows the same GPU execution pattern (`singularity` accepts the same flags on sites using the older command name):

```bash
apptainer exec --nv --writable-tmpfs --pwd /workspace \
    --bind "<work_dir>/designs:/workspace/designs:ro" \
    --bind "<work_dir>/results:/workspace/results" \
    "<work_dir>/<image.sif>" <command>
```

Rules we followed across our test sites:

- Use `exec`, never `run`: the Dockerfiles set `ENTRYPOINT ["bash"]`.
- Pass `--nv` for GPU access and confirm that the host driver supports the container's CUDA runtime (12.4.1 for oxDNA, 12.8.1 for mrDNA) and that the compiled CUDA architecture list covers the execution GPU. Run a short one-GPU smoke job first.
- Pass `--writable-tmpfs` so read-only SIF images have a scratch overlay outside bound paths.
- Bind input directories read-only (`:ro`) and stage heavy trajectory writes on node-local `/tmp`, copying outputs back with an `EXIT` trap.
- Check site-specific Slurm syntax: one cluster rejected `--gres=gpu:1` and required `--gpus=1 --nodes=1 --ntasks-per-node=1`, with an account string distinct from the allocation ID.
- Separate host RAM from GPU VRAM: our oxDNA and mrDNA jobs requested 8 GB host RAM on V100 32 GB, RTX 4090 or H100 GPUs (32 GB VRAM was hardware availability, not a measured minimum).

### Harmonized RMSD protocol

Published origami RMSDs often disagree by several Å because of coordinate definition, correspondence rule, alignment or averaging estimator. We score every simulator under one definition (Methods; Supplementary Notes 8 and 9):

**Reference coordinate.** For each paired residue in the deposited atomic model, compute the geometric centroid of the purine or pyrimidine base-ring atoms, then take the midpoint of the two paired ring centroids. This places every reference point on the base-pair helix axis; one-sided coordinates inflate absolute RMSD by 0.5–0.7 Å.

**Simulated coordinate.** Reduce each simulator's output to one helix-axis coordinate per double-stranded base pair, keyed by caDNAno `(virtual helix, base index)`: paired base-pair midpoint for oxDNA, fine-stage `"DNA"` bead for mrDNA, and XYZ node for SNUPI and DeepSNUPI.

**Deterministic correspondence.** Match simulated and reference points strictly by molecular identity using deposited Watson–Crick pair annotations where complete and caDNAno scaffold/staple routing otherwise. Handle insertions, deletions, single-stranded positions and split scaffold chains explicitly (for `126hb`, join scaffold chains `AA` and `AB` in covalent order). Reject nearest-neighbor or ICP matching, which pairs wrong adjacent helices and discards poorly fitting regions. Pin reference PDB accessions and require at least 95% of expected double-stranded positions (our cohort achieved 100.0% for UC3B, 98.53–100.0% for mrDNA and 97.33–100.0% for oxDNA).

**Alignment.** Kabsch-align each design individually with a proper rotation (`det = +1`). Proper rotations should beat improper reflections (`det = −1`) by a large margin (>100 Å in our SNUPI audit).

### Averaging estimators and provenance

Different averaging operations answer different questions and shift RMSD systematically:

| Estimator | Operation |
|---|---|
| Endpoint RMSD | Align and score one final snapshot |
| Mean per-frame RMSD | Align and score each retained frame independently, then average the scalar RMSDs |
| Time-mean-structure RMSD | Iteratively superpose retained frames into one mean coordinate structure, then align and score that structure |
| Replica-mean-structure RMSD | Align structures (or time means) across independent replicas, average coordinates, then align and score |

Under a shared alignment, $R_{\text{pool}}^2 = R_{\text{mean}}^2 + \text{RMSF}^2$, where $R_{\text{pool}}$ is the root-mean-square snapshot error, so averaging coordinates removes the fluctuation term. Measured mean gaps between per-frame and time-mean-structure RMSD across the seven calibration designs (final 25% of every trajectory; standard UC3B predictions use the final 25 frames, `frames 176–200`):

| Simulator | Estimator gap (Å) | 95% interval across seven designs | Replication in benchmark cohort |
|---|---:|---|---|
| UC3B | 0.194 | 0.176–0.211 | 12 seeds per design |
| mrDNA | 1.311 | 0.861–1.761 | 16 replicas per design |
| oxDNA | 2.181 | 1.913–2.448 | 1 trajectory per design |

Averaging coordinates across replicas lowers RMSD further (about 2 Å on Pointer v1 for 16 mrDNA replicas). Comparing simulators at whatever averaging depth each prior paper used conflates force-field accuracy with variance reduction. Report every tool under the same estimator or report both per-frame and time-mean values side by side, state the exact window and replication depth, use sample standard deviation (`ddof=1`) for multi-seed spread, and omit uncertainty intervals for single-seed runs. Base-pair-midpoint RMSD measures global helix-axis geometry and does not evaluate single-strand placement, backbone torsions or local base-pair opening.

For reproducible cross-laboratory comparisons, archive alongside every score: source commit and container/SIF SHA-256, input file hashes, lattice and sequence provenance, exact simulation schedule and temperature, RNG seeding mechanism, converged and failed run counts, pinned PDB accession, matched/expected base-pair counts, coordinate units, averaging window and estimator name.
