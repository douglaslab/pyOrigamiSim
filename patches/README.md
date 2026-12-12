# HOOMD-blue 7.2.2 patches

`pyOrigamiSim` builds against upstream HOOMD-blue `v7.2.2` with three small MD patches:

1. `0001-Add-origamisim-neighbor-list-allocation-telemetry.patch` — exposes neighbor-list allocation counters so runs record `2_logs/nlist_provenance.json` and diagnose dense-layout overflows.
2. `0002-Preserve-FIRE-conservative-starting-timestep.patch` — preserves FIRE's conservative starting timestep across staged force-activation segments.
3. `0003-Restore-special-pair-LJ-alpha-parameter.patch` — restores the `alpha` scaling parameter on `hoomd.md.special_pair.LJ` used for WCA/soft repulsion scaling during staged minimization.

All three patches apply cleanly to `https://github.com/glotzerlab/hoomd-blue` at tag `v7.2.2` (see `Dockerfile` and `container/H722-engine.def`).
