#!/usr/bin/env python3
"""validate.py -- Cross-validate C library (liborigami) against Python pipeline.

Runs both backends on the same cadnano JSON design and compares the UC3B
snapshot element-by-element.

Usage:
    python validate.py                    # test on ucsf_ex1.json
    python validate.py design.json        # test on specific design
    python validate.py --all              # test on all 43 designs

Requires:
    - liborigami.so built (in liborigami/)
    - cadnano, numpy, scipy, gsd, pyyaml in the Python environment
    - HOOMD is NOT required (mocked at import time)
"""

import sys
import os
import types
import argparse
import glob
import time

import numpy as np

# ---- Constants ----
REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
LIBORIGAMI_BINDINGS = os.path.join(REPO_ROOT, 'liborigami', 'bindings')
DESIGNS_DIR = '/data/shawn/sim/benchmark/designs'
DEFAULT_DESIGN = os.path.join(DESIGNS_DIR, 'ucsf_ex1.json')
POS_TOLERANCE = 1e-4  # nm


# ---- HOOMD mock (Python pipeline imports simulations.py which needs hoomd) ----

def _install_hoomd_mock():
    """Install a fake hoomd module so origami.py can be imported without HOOMD."""
    try:
        import hoomd  # noqa: F401
        return  # real or pre-installed HOOMD present
    except ImportError:
        pass

    hoomd_mock = types.ModuleType('hoomd')
    top_subs = [
        'dump', 'context', 'data', 'group', 'init', 'run', 'run_upto',
        'analyze', 'md', 'deprecated', 'variant', 'update', 'compute', 'option',
        'custom', 'trigger', 'write', 'filter', 'device', 'logging',
    ]
    for sub in top_subs:
        mod = types.ModuleType(f'hoomd.{sub}')
        setattr(hoomd_mock, sub, mod)
        sys.modules[f'hoomd.{sub}'] = mod
    hoomd_mock.variant.Variant = object
    hoomd_mock.custom.Action = object
    hoomd_mock.trigger.Trigger = object

    md_subs = [
        'pair', 'bond', 'angle', 'dihedral', 'integrate', 'nlist',
        'charge', 'wall', 'special_pair', 'constrain', 'compute', 'methods',
        'minimize', 'force', 'data', 'half_step_hook',
    ]
    for sub2 in md_subs:
        mod = types.ModuleType(f'hoomd.md.{sub2}')
        setattr(hoomd_mock.md, sub2, mod)
        sys.modules[f'hoomd.md.{sub2}'] = mod

    hoomd_mock.deprecated.analyze = types.ModuleType('hoomd.deprecated.analyze')
    sys.modules['hoomd.deprecated.analyze'] = hoomd_mock.deprecated.analyze
    sys.modules['hoomd'] = hoomd_mock


# ---- C pipeline ----

def run_c_pipeline(json_path):
    """Run liborigami C pipeline and return normalized result dict."""
    if LIBORIGAMI_BINDINGS not in sys.path:
        sys.path.insert(0, LIBORIGAMI_BINDINGS)
    from origami_ctypes import build_uc3b

    r = build_uc3b(json_path)

    # Map type_ids -> type_names for interactions
    def _used_types(ia):
        return sorted(set(ia['type_names'][tid] for tid in ia['type_ids']))

    return {
        'num_particles': r['particles']['positions'].shape[0],
        'type_names': sorted(r['particles']['type_names']),
        'positions': r['particles']['positions'],
        'type_ids': r['particles']['type_ids'],
        'num_bonds': r['bonds']['groups'].shape[0],
        'bond_types': _used_types(r['bonds']),
        'bond_groups': r['bonds']['groups'],
        'bond_type_ids': r['bonds']['type_ids'],
        'bond_type_names': r['bonds']['type_names'],
        'num_angles': r['angles']['groups'].shape[0],
        'angle_types': _used_types(r['angles']),
        'angle_groups': r['angles']['groups'],
        'angle_type_ids': r['angles']['type_ids'],
        'angle_type_names': r['angles']['type_names'],
        'num_dihedrals': r['dihedrals']['groups'].shape[0],
        'dihedral_types': _used_types(r['dihedrals']),
        'dihedral_groups': r['dihedrals']['groups'],
        'dihedral_type_ids': r['dihedrals']['type_ids'],
        'dihedral_type_names': r['dihedrals']['type_names'],
    }


# ---- Python pipeline ----

def run_python_pipeline(json_path):
    """Run the Python origami pipeline and return normalized result dict."""
    _install_hoomd_mock()

    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)

    saved_cwd = os.getcwd()
    os.chdir(REPO_ROOT)

    try:
        import cadnano
        from cadnano.document import Document
        from origamimodels.origami import Origami
        from origamimodels import sim_prep as _sim_prep

        app = cadnano.app()
        doc = Document()
        doc.readFile(json_path)

        origami = Origami()
        origami.part = doc.activePart()
        origami.get_oligos()
        origami.get_scaffolds()
        origami.read_oligos()
        origami.create_nucleotide_groups()
        origami.count_skips_inserts()
        origami.incorporate_skips()
        origami.incorporate_inserts()
        origami.create_connections()
        origami.shrink_helices()
        origami.cluster_nucleotide_groups()
        origami.assign_ssDNA_cluster_groups()
        origami.shift_nucleotides()
        origami.center_origami()
        origami.determine_box_dimensions()
        origami.sort_rigid_soft_bodies()
        origami.initialize_rigid_bodies()
        origami.set_nucleotide_sequences()
        origami.set_nucleotide_types()

        _sim_prep.prepare_uc3b_particles(origami)
        # C liborigami emits base topology prior to Python crossover-strain bin renaming
        origami.UC3B_simulation.xo_strain_phi_scale = None
        for _name in ('xo_indel_phi_scale', 'xo_del_phi_scale', 'xo_ins_phi_scale', 'xo_indel_k'):
            setattr(origami.UC3B_simulation, _name, None)
        _sim_prep.prepare_uc3b_harmonic_dihedrals(origami)  # also initializes angles
        _sim_prep.prepare_uc3b_harmonic_bonds(origami)
        _sim_prep.prepare_uc3b_harmonic_angles(origami)
        _sim_prep.prepare_uc3b_lj_map(origami)

        sim = origami.UC3B_simulation

        # Convert bond/angle/dihedral dicts to arrays matching C format
        def _dict_to_arrays(d, group_size):
            """Convert {(id,...): 'type_name', ...} to groups array + type list."""
            groups = np.array(list(d.keys()), dtype=np.int32).reshape(-1, group_size)
            type_strs = list(d.values())
            unique_types = sorted(set(type_strs))
            return groups, type_strs, unique_types

        if sim.harmonic_bonds:
            bond_groups, bond_type_strs, bond_types = _dict_to_arrays(sim.harmonic_bonds, 2)
        else:
            bond_groups, bond_type_strs, bond_types = np.empty((0, 2), dtype=np.int32), [], []

        if sim.harmonic_angles:
            angle_groups, angle_type_strs, angle_types = _dict_to_arrays(sim.harmonic_angles, 3)
        else:
            angle_groups, angle_type_strs, angle_types = np.empty((0, 3), dtype=np.int32), [], []

        if sim.harmonic_dihedrals:
            dihedral_groups, dihedral_type_strs, dihedral_types = _dict_to_arrays(sim.harmonic_dihedrals, 4)
        else:
            dihedral_groups, dihedral_type_strs, dihedral_types = np.empty((0, 4), dtype=np.int32), [], []

        return {
            'num_particles': sim.num_particles,
            'type_names': sorted(sim.particle_types),
            'positions': np.array(sim.particle_positions),
            'type_ids': np.array(sim.particle_type_ids, dtype=np.int32),
            'num_bonds': len(sim.harmonic_bonds),
            'bond_types': bond_types,
            'bond_groups': bond_groups,
            'bond_type_strs': bond_type_strs,
            'num_angles': len(sim.harmonic_angles),
            'angle_types': angle_types,
            'angle_groups': angle_groups,
            'angle_type_strs': angle_type_strs,
            'num_dihedrals': len(sim.harmonic_dihedrals),
            'dihedral_types': dihedral_types,
            'dihedral_groups': dihedral_groups,
            'dihedral_type_strs': dihedral_type_strs,
        }
    finally:
        os.chdir(saved_cwd)


# ---- Comparison logic ----

def compare(design_name, c, py, verbose=True):
    """Compare C and Python results. Returns (num_pass, num_fail, details)."""
    checks = []

    def check(name, passed, detail=""):
        checks.append((name, passed, detail))
        if verbose:
            status = "PASS" if passed else "FAIL"
            msg = f"  [{status}] {name}"
            if detail:
                msg += f"  --  {detail}"
            print(msg)

    # 1. Particle count
    match = c['num_particles'] == py['num_particles']
    check("Particle count",
          match,
          f"C={c['num_particles']}, Py={py['num_particles']}")

    # 2. Particle type names
    match = c['type_names'] == py['type_names']
    detail = ""
    if not match:
        c_only = sorted(set(c['type_names']) - set(py['type_names']))
        py_only = sorted(set(py['type_names']) - set(c['type_names']))
        parts = []
        if c_only:
            parts.append(f"C-only: {c_only}")
        if py_only:
            parts.append(f"Py-only: {py_only}")
        detail = "; ".join(parts)
    check("Particle type names", match, detail)

    # 3. Bond count
    match = c['num_bonds'] == py['num_bonds']
    check("Bond count",
          match,
          f"C={c['num_bonds']}, Py={py['num_bonds']}")

    # 4. Bond type names
    match = c['bond_types'] == py['bond_types']
    detail = ""
    if not match:
        c_only = sorted(set(c['bond_types']) - set(py['bond_types']))
        py_only = sorted(set(py['bond_types']) - set(c['bond_types']))
        parts = []
        if c_only:
            parts.append(f"C-only: {c_only}")
        if py_only:
            parts.append(f"Py-only: {py_only}")
        detail = "; ".join(parts)
    check("Bond type names", match, detail)

    # 5. Angle count
    match = c['num_angles'] == py['num_angles']
    check("Angle count",
          match,
          f"C={c['num_angles']}, Py={py['num_angles']}")

    # 6. Angle type names
    match = c['angle_types'] == py['angle_types']
    detail = ""
    if not match:
        c_only = sorted(set(c['angle_types']) - set(py['angle_types']))
        py_only = sorted(set(py['angle_types']) - set(c['angle_types']))
        parts = []
        if c_only:
            parts.append(f"C-only: {c_only}")
        if py_only:
            parts.append(f"Py-only: {py_only}")
        detail = "; ".join(parts)
    check("Angle type names", match, detail)

    # 7. Dihedral count
    match = c['num_dihedrals'] == py['num_dihedrals']
    check("Dihedral count",
          match,
          f"C={c['num_dihedrals']}, Py={py['num_dihedrals']}")

    # 8. Dihedral type names
    match = c['dihedral_types'] == py['dihedral_types']
    detail = ""
    if not match:
        c_only = sorted(set(c['dihedral_types']) - set(py['dihedral_types']))
        py_only = sorted(set(py['dihedral_types']) - set(c['dihedral_types']))
        parts = []
        if c_only:
            parts.append(f"C-only: {c_only}")
        if py_only:
            parts.append(f"Py-only: {py_only}")
        detail = "; ".join(parts)
    check("Dihedral type names", match, detail)

    # 9. Positions — compare as multisets with tolerance (order-agnostic).
    #    Particle IDs are assigned in different traversal orders between C
    #    and Python, so direct or lexsort comparison would fail even when
    #    the underlying point clouds are identical.
    if c['num_particles'] == py['num_particles']:
        from scipy.spatial import cKDTree
        tree = cKDTree(py['positions'])
        dists, _ = tree.query(c['positions'], k=1)
        max_nn = float(dists.max())
        if max_nn < POS_TOLERANCE:
            check("Positions", True, f"max nearest-neighbor diff={max_nn:.2e} nm")
        else:
            check("Positions", False, f"max nearest-neighbor diff={max_nn:.2e} nm")
    else:
        check("Positions", False, "skipped (particle counts differ)")

    # Helpers for topology-aware interaction comparison.
    # Since particle IDs differ between C and Py traversal orders, we
    # map each interaction from particle-id tuples to position-triple
    # tuples (rounded) to produce order-agnostic signatures.
    def _bond_signatures(positions, groups, type_ids, type_names):
        sigs = []
        for i, grp in enumerate(groups):
            key_positions = tuple(tuple(np.round(positions[pid], 4)) for pid in grp)
            # Bonds/angles/dihedrals are symmetric under reversal of the tuple
            rev_key = tuple(reversed(key_positions))
            canonical = min(key_positions, rev_key)
            sigs.append(canonical + (type_names[type_ids[i]],))
        return sorted(sigs)

    # 10. Bond groups
    if c['num_bonds'] == py['num_bonds']:
        c_sigs = _bond_signatures(c['positions'], c['bond_groups'],
                                  c['bond_type_ids'], c['bond_type_names'])
        py_type_names = py['bond_types']  # py['bond_type_strs'] is the list
        # For Py we need to match the type format — use bond_type_strs directly
        py_sigs_raw = []
        for i, grp in enumerate(py['bond_groups']):
            key_positions = tuple(tuple(np.round(py['positions'][pid], 4)) for pid in grp)
            rev_key = tuple(reversed(key_positions))
            canonical = min(key_positions, rev_key)
            py_sigs_raw.append(canonical + (py['bond_type_strs'][i],))
        py_sigs = sorted(py_sigs_raw)

        if c_sigs == py_sigs:
            check("Bond groups", True)
        else:
            diffs = sum(1 for a, b in zip(c_sigs, py_sigs) if a != b)
            check("Bond groups", False, f"{diffs}/{c['num_bonds']} bonds differ")

    # 11. Angle groups
    if c['num_angles'] == py['num_angles']:
        c_sigs = _bond_signatures(c['positions'], c['angle_groups'],
                                  c['angle_type_ids'], c['angle_type_names'])
        py_sigs_raw = []
        for i, grp in enumerate(py['angle_groups']):
            key_positions = tuple(tuple(np.round(py['positions'][pid], 4)) for pid in grp)
            rev_key = tuple(reversed(key_positions))
            canonical = min(key_positions, rev_key)
            py_sigs_raw.append(canonical + (py['angle_type_strs'][i],))
        py_sigs = sorted(py_sigs_raw)
        if c_sigs == py_sigs:
            check("Angle groups", True)
        else:
            diffs = sum(1 for a, b in zip(c_sigs, py_sigs) if a != b)
            check("Angle groups", False, f"{diffs}/{c['num_angles']} angles differ")

    # 12. Dihedral groups
    if c['num_dihedrals'] == py['num_dihedrals']:
        c_sigs = _bond_signatures(c['positions'], c['dihedral_groups'],
                                  c['dihedral_type_ids'], c['dihedral_type_names'])
        py_sigs_raw = []
        for i, grp in enumerate(py['dihedral_groups']):
            key_positions = tuple(tuple(np.round(py['positions'][pid], 4)) for pid in grp)
            rev_key = tuple(reversed(key_positions))
            canonical = min(key_positions, rev_key)
            py_sigs_raw.append(canonical + (py['dihedral_type_strs'][i],))
        py_sigs = sorted(py_sigs_raw)
        if c_sigs == py_sigs:
            check("Dihedral groups", True)
        else:
            diffs = sum(1 for a, b in zip(c_sigs, py_sigs) if a != b)
            check("Dihedral groups", False, f"{diffs}/{c['num_dihedrals']} dihedrals differ")

    n_pass = sum(1 for _, p, _ in checks if p)
    n_fail = sum(1 for _, p, _ in checks if not p)
    return n_pass, n_fail, checks


# ---- Main ----

def validate_design(json_path, verbose=True):
    """Run both pipelines on a design and compare. Returns (n_pass, n_fail)."""
    design_name = os.path.basename(json_path)
    if verbose:
        print(f"\n{'='*70}")
        print(f"Design: {design_name}")
        print(f"{'='*70}")

    t0 = time.time()

    try:
        c_result = run_c_pipeline(json_path)
    except Exception as e:
        if verbose:
            print(f"  C pipeline CRASHED: {e}")
        return 0, 1

    try:
        py_result = run_python_pipeline(json_path)
    except Exception as e:
        if verbose:
            print(f"  Python pipeline CRASHED: {e}")
        return 0, 1

    elapsed = time.time() - t0
    n_pass, n_fail, _ = compare(design_name, c_result, py_result, verbose=verbose)

    if verbose:
        print(f"  --- {n_pass} passed, {n_fail} failed ({elapsed:.1f}s)")

    return n_pass, n_fail


def main():
    parser = argparse.ArgumentParser(description='Cross-validate C vs Python UC3B pipeline')
    parser.add_argument('design', nargs='?', default=None,
                        help='Path to cadnano JSON design (default: ucsf_ex1.json)')
    parser.add_argument('--all', action='store_true',
                        help='Test all 43 designs in benchmark/designs/')
    parser.add_argument('-q', '--quiet', action='store_true',
                        help='Only print summary')
    args = parser.parse_args()

    verbose = not args.quiet

    if args.all:
        designs = sorted(glob.glob(os.path.join(DESIGNS_DIR, '*.json')))
        if not designs:
            print(f"No designs found in {DESIGNS_DIR}")
            sys.exit(1)
        print(f"Running cross-validation on {len(designs)} designs...")
    elif args.design:
        path = args.design
        if not os.path.isabs(path):
            # Try as-is, then in DESIGNS_DIR
            if not os.path.exists(path):
                path = os.path.join(DESIGNS_DIR, path)
        designs = [path]
    else:
        designs = [DEFAULT_DESIGN]

    total_pass = 0
    total_fail = 0
    design_results = []

    for json_path in designs:
        if not os.path.exists(json_path):
            print(f"  SKIP: {json_path} not found")
            continue
        n_pass, n_fail = validate_design(json_path, verbose=verbose)
        total_pass += n_pass
        total_fail += n_fail
        design_results.append((os.path.basename(json_path), n_pass, n_fail))

    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY: {len(design_results)} designs, {total_pass} checks passed, {total_fail} checks failed")
    print(f"{'='*70}")

    if total_fail > 0:
        print("\nDesigns with failures:")
        for name, np_, nf in design_results:
            if nf > 0:
                print(f"  {name}: {np_} pass, {nf} fail")

    # Also print a compact per-metric summary across all designs if --all
    if args.all and len(design_results) > 1:
        print("\nPer-metric summary (across all designs):")
        # Re-run silently to collect per-metric stats
        metric_names = [
            "Particle count", "Particle type names",
            "Bond count", "Bond type names",
            "Angle count", "Angle type names",
            "Dihedral count", "Dihedral type names",
        ]
        # Already printed detailed results above, just note the overall outcome
        print(f"  (See detailed output above for per-design breakdowns)")

    sys.exit(0 if total_fail == 0 else 1)


if __name__ == '__main__':
    main()
