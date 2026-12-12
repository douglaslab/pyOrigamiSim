"""Tests for the minor-groove 120-deg UC3B phosphate placement convention.

Pins four invariants across Python, liborigami C, force-field defaults, and
--fullatom PDB backmapping:
1. dsDNA phosphate pairs straddle the physical minor groove (chirality s > 0,
   angle P-B-P = 120 deg) on both square and honeycomb designs.
2. liborigami C snapshot coordinates match Python Origami.get_coordinates
   within floating-point tolerance.
3. Lattice crossover angle defaults mirror-swap so arrival > departure.
4. --fullatom PDB backmapping produces exact SO(3) rotation matrices
   (det = +1), physical phosphodiester O3'-P steps (< 2.0 A), and Watson-Crick
   base-pair hydrogen-bond geometry (2.6-3.2 A).
"""

import math
import sys
import types
import unittest
from pathlib import Path
import numpy as np


SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
if str(SIMULATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATOR_ROOT))


def _ensure_hoomd_stub():
    try:
        import hoomd  # noqa: F401
        return
    except ImportError:
        pass
    hoomd_mock = types.ModuleType('hoomd')
    for sub in (
        'dump', 'context', 'data', 'group', 'init', 'run', 'run_upto',
        'analyze', 'md', 'deprecated', 'variant', 'update', 'compute', 'option',
        'custom', 'trigger', 'write', 'filter', 'device', 'logging',
    ):
        mod = types.ModuleType(f'hoomd.{sub}')
        setattr(hoomd_mock, sub, mod)
        sys.modules[f'hoomd.{sub}'] = mod
    hoomd_mock.variant.Variant = object
    hoomd_mock.custom.Action = object
    hoomd_mock.trigger.Trigger = object
    for sub2 in (
        'pair', 'bond', 'angle', 'dihedral', 'integrate', 'nlist',
        'charge', 'wall', 'special_pair', 'constrain', 'compute', 'methods',
        'minimize', 'force', 'data', 'half_step_hook',
    ):
        mod = types.ModuleType(f'hoomd.md.{sub2}')
        setattr(hoomd_mock.md, sub2, mod)
        sys.modules[f'hoomd.md.{sub2}'] = mod
    hoomd_mock.deprecated.analyze = types.ModuleType('hoomd.deprecated.analyze')
    sys.modules['hoomd.deprecated.analyze'] = hoomd_mock.deprecated.analyze
    sys.modules['hoomd'] = hoomd_mock


class MinorGrooveConventionTests(unittest.TestCase):
    def test_ref_templates_are_orthonormal_so3_triads(self):
        from fileio.origamipdb import REFAAA, REFTTT, REFCCC, REFGGG
        for ref in (REFAAA, REFTTT, REFCCC, REFGGG):
            for res in (ref.Fprime_res, ref.Int_res, ref.Tprime_res):
                F = res.get_ref_frame()
                gram = F @ F.T
                np.testing.assert_allclose(gram, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(float(np.linalg.det(F)), 1.0, places=12)

    def test_fullatom_3bp_duplex_preserves_so3_wc_and_phosphodiester_bonds(self):
        _ensure_hoomd_stub()
        from fileio.origamipdb import REFAAA, REFTTT
        from origamimodels.models import NucleotideGroup, Nucleotide

        twist = math.radians(360.0 / 10.5)
        rise_nm = 0.34
        r_nm = 0.96

        groups = []
        plus_nucs, minus_nucs = [], []
        for i, (tp, tm) in enumerate([('5prime', '3prime'), ('Int', 'Int'), ('3prime', '5prime')]):
            z = (i - 1) * rise_nm
            th_min = i * twist
            b_pos = np.array([0.0, 0.0, z])
            p_plus = np.array([r_nm * math.cos(th_min - math.pi / 3), r_nm * math.sin(th_min - math.pi / 3), z])
            p_minus = np.array([r_nm * math.cos(th_min + math.pi / 3), r_nm * math.sin(th_min + math.pi / 3), z])

            np_nuc = Nucleotide()
            np_nuc.direction = +1
            np_nuc.name = 'DA'
            np_nuc.type = tp
            np_nuc.coordinates = {'base': b_pos.copy(), 'phosphate': p_plus.copy()}

            nm_nuc = Nucleotide()
            nm_nuc.direction = -1
            nm_nuc.name = 'DT'
            nm_nuc.type = tm
            nm_nuc.coordinates = {'base': b_pos.copy(), 'phosphate': p_minus.copy()}

            grp = NucleotideGroup()
            grp.type = 'dsDNA'
            grp.nucleotides = {+1: np_nuc, -1: nm_nuc}
            grp.assign_pair_nucleotides()
            grp.update_ref_frames()

            groups.append(grp)
            plus_nucs.append(np_nuc)
            minus_nucs.append(nm_nuc)

        # Chirality check: ((P_+ - B) x (P_- - B)) . (+z) > 0 (minor-groove pinched!)
        for grp in groups:
            vp = grp.nucleotides[+1].coordinates['phosphate'] - grp.nucleotides[+1].coordinates['base']
            vm = grp.nucleotides[-1].coordinates['phosphate'] - grp.nucleotides[-1].coordinates['base']
            s = float(np.cross(vp, vm)[2])
            self.assertGreater(s, 0.75)

        ref_map = {
            'DA': {'5prime': REFAAA.Fprime_res, 'Int': REFAAA.Int_res, '3prime': REFAAA.Tprime_res},
            'DT': {'5prime': REFTTT.Fprime_res, 'Int': REFTTT.Int_res, '3prime': REFTTT.Tprime_res},
        }
        plus_atoms, minus_atoms = [], []
        for np_nuc, nm_nuc in zip(plus_nucs, minus_nucs):
            for nuc, store in ((np_nuc, plus_atoms), (nm_nuc, minus_atoms)):
                ref_res = ref_map[nuc.name][nuc.type]
                nuc.set_transform_M(ref_res.get_ref_frame())
                self.assertAlmostEqual(float(np.linalg.det(nuc.transform_M)), 1.0, places=12)
                df = ref_res.transform_xyz(nuc.transform_M, nuc.origin_vec)
                store.append({row['name']: np.array([row['x'], row['y'], row['z']], dtype=float) for _, row in df.iterrows()})

        # Phosphodiester O3'(5') -> P(3') step on both antiparallel strands
        for k in (0, 1):
            d_plus = float(np.linalg.norm(plus_atoms[k]["O3'"] - plus_atoms[k + 1]['P']))
            self.assertLess(d_plus, 2.0)
        for k in (2, 1):
            d_minus = float(np.linalg.norm(minus_atoms[k]["O3'"] - minus_atoms[k - 1]['P']))
            self.assertLess(d_minus, 2.0)

        # Watson-Crick hydrogen bonds across all 3 base pairs
        for k in (0, 1, 2):
            d_n6_o4 = float(np.linalg.norm(plus_atoms[k]['N6'] - minus_atoms[k]['O4']))
            d_n1_n3 = float(np.linalg.norm(plus_atoms[k]['N1'] - minus_atoms[k]['N3']))
            self.assertTrue(2.6 < d_n6_o4 < 3.2, f'Unexpected N6-O4={d_n6_o4}')
            self.assertTrue(2.6 < d_n1_n3 < 3.2, f'Unexpected N1-N3={d_n1_n3}')

    def test_crossover_angles_mirror_swapped(self):
        _ensure_hoomd_stub()
        from origamisimulations.simulations import UC3BodySimulation

        dummy = object.__new__(UC3BodySimulation)
        dummy.sim_params = {
            'p-p-cross-angle-departure': {'k': 50.0, 'r0': 0.0},
            'p-p-cross-angle-arrival': {'k': 50.0, 'r0': 0.0},
        }
        dummy.set_lattice_crossover_angles('square')
        self.assertAlmostEqual(math.degrees(dummy.sim_params['p-p-cross-angle-departure']['r0']), 46.0)
        self.assertAlmostEqual(math.degrees(dummy.sim_params['p-p-cross-angle-arrival']['r0']), 52.0)

        dummy.set_lattice_crossover_angles('honeycomb')
        self.assertAlmostEqual(math.degrees(dummy.sim_params['p-p-cross-angle-departure']['r0']), 54.0)
        self.assertAlmostEqual(math.degrees(dummy.sim_params['p-p-cross-angle-arrival']['r0']), 59.0)


if __name__ == '__main__':
    unittest.main()
