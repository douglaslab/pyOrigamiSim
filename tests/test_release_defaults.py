#!/usr/bin/env python3
"""Verify that a zero-flag run resolves to the release force field and the
frozen publication protocol (HOOMD-blue 7.2.2), for each caDNAno lattice."""
import ast
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

from origamisimulations.cg import release_defaults
from origamisimulations.cg.nick_resolution import resolve_nick_k
from origamisimulations.simulations import UC3BodySimulation


APP_ROOT = Path(__file__).resolve().parents[1]


def _cli_defaults():
    tree = ast.parse((APP_ROOT / 'origamisim.py').read_text())
    defaults = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'add_argument'):
            opts = [a.value for a in node.args
                    if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            for kw in node.keywords:
                if kw.arg == 'default':
                    try:
                        val = ast.literal_eval(kw.value)
                    except Exception:
                        continue
                    for opt in opts:
                        defaults[opt] = val
    return defaults


class ReleaseForceFieldTests(unittest.TestCase):
    def test_sim_params_match_release(self):
        sim = UC3BodySimulation()
        p = sim.sim_params
        expected = {
            'p-p-rigid': (1200.0, 0.6805310069115221),
            'p-p-soft': (1000.0, 0.6805310069115221),
            'p-p-cross': (1000.0, 0.68),
            'p-b': (1000.0, 0.9776873275),
            'b-b': (1000.0, 0.2962962204),
            'b-b-cross': (1000.0, 2.159805511),
            'p-b-p-angle': (200.0, 2.0 * math.pi / 3.0),
            'axis-angle': (800.0, math.pi),
            'b-b-p-angle': (1000.0, 0.5 * math.pi),
            'b-b-cross-angle': (1000.0, 1.658062789),
            'p-p-cross-angle-departure': (100.0, 0.5),
            'p-p-cross-angle-arrival': (100.0, 1.1),
            'backbone-dihedral': (0.0761544, 360.0 / 10.5 * math.pi / 180.0),
            'b-b-cross-dihedral': (24.82, -0.0872664626),
            'axis-angle-nick': (80.0, math.pi),
            'b-b-p-angle-nick': (0.0, 0.5 * math.pi),
            'backbone-dihedral-nick': (0.0021323232, 360.0 / 10.5 * math.pi / 180.0),
            'lj-h-h': (1.0, 0.85),
            'lj-p-b': (1.0, 0.6805310069115221),
            'lj-p-p-intrin': (1.0, 0.6805310069115221),
            'lj-p-p-inter': (1.0, 0.6805310069115221),
            'lj-b-b': (1.0, 0.0),
            'el-p-p': (0.11723, 0.951),
        }
        for key, (ek, er0) in expected.items():
            self.assertIn(key, p)
            self.assertAlmostEqual(float(p[key]['k']), ek, places=9, msg=f'{key}.k')
            self.assertAlmostEqual(float(p[key]['r0']), er0, places=9, msg=f'{key}.r0')
        self.assertAlmostEqual(p['b-b-cross-dihedral']['delta'], 1.2, places=9)

        self.assertEqual(sim.dihedral_form, 'harmonic-rad')
        self.assertEqual(sim.xo_dihedral_form, 'softcap-cos')
        self.assertIsNotNone(sim.xo_dihedral_func)
        self.assertAlmostEqual(sim.xo_strain_phi_scale, 12.0, places=9)
        self.assertAlmostEqual(sim.xo_strain_reference_bpt, 10.66666667, places=9)
        self.assertAlmostEqual(sim.xo_strain_bin_deg, 2.0, places=9)
        self.assertAlmostEqual(sim.xo_del_phi_scale, 5.4, places=9)
        self.assertAlmostEqual(sim.xo_ins_phi_scale, 2.3, places=9)
        self.assertAlmostEqual(sim.xo_indel_k, 110.0, places=9)
        self.assertTrue(sim.xo_indel_conserve_bg)
        self.assertAlmostEqual(sim.xo_indel_deadband_deg, 7.5, places=9)
        self.assertAlmostEqual(sim.xo_single_strain_factor, 0.0, places=9)
        self.assertAlmostEqual(sim.xo_strain_norm_bp, 7.0, places=9)
        self.assertIsNone(sim.xo_indel_phi_scale)
        self.assertEqual(sim.pb_diag_step, 0)

        resolved = resolve_nick_k(p, None, frozenset(), {})
        self.assertAlmostEqual(resolved['axis-angle-nick'], 80.0, places=9)
        self.assertAlmostEqual(resolved['b-b-p-angle-nick'], 0.0, places=9)
        self.assertAlmostEqual(resolved['backbone-dihedral-nick'], 0.0021323232, places=10)

    def test_inherit_form_drops_delta(self):
        sim = UC3BodySimulation()
        sim.set_xo_dihedral_form('inherit')
        self.assertNotIn('delta', sim.sim_params['b-b-cross-dihedral'])
        sim.set_xo_dihedral_form('softcap-cos')
        self.assertIn('delta', sim.sim_params['b-b-cross-dihedral'])

    def test_cli_defaults_match_release(self):
        defaults = _cli_defaults()
        expected_cli = {
            '--rb': 'auto',
            '--rbljbuffer': 20.0,
            '--cg': 'minimize',
            '--cg-route-policy': 'exact',
            '--cgnitr': 1,
            '--cgnsteps': 62500,
            '--cgfsteps': 2000000,
            '--cgnmaxcap': 2048,
            '--cglangevindt': 0.0001,
            '--nickfactor': None,
            '--cgdihedralform': 'harmonic-rad',
            '--cg-xo-dihedral-form': 'softcap-cos',
            '--cg-xo-strain-phi-scale': 12.0,
            '--cg-xo-strain-reference-bpt': 10.66666667,
            '--cg-xo-strain-lattice-bpt': None,
            '--cg-xo-strain-bin-deg': 2.0,
            '--cg-xo-del-phi-scale': 5.4,
            '--cg-xo-ins-phi-scale': 2.3,
            '--cg-xo-indel-k': 110.0,
            '--cg-xo-indel-conserve-bg': True,
            '--cg-xo-indel-deadband-deg': 7.5,
            '--cg-xo-single-strain-factor': 0.0,
            '--cg-xo-strain-norm-bp': 7.0,
            '--cg-xo-indel-phi-scale': None,
            '--cg-pb-diag-step': 0,
            '--lattice-crossover-angles': None,
        }
        for flag, val in expected_cli.items():
            self.assertIn(flag, defaults, msg=flag)
            self.assertEqual(defaults[flag], val, msg=f'CLI default mismatch for {flag}')


class ReleaseLatticeDefaultsTests(unittest.TestCase):
    def test_lattice_values(self):
        self.assertAlmostEqual(
            release_defaults.XO_STRAIN_LATTICE_BPT['square'], 32.0 / 3.0, places=12)
        self.assertAlmostEqual(
            release_defaults.XO_STRAIN_LATTICE_BPT['honeycomb'], 10.7, places=12)
        self.assertAlmostEqual(
            release_defaults.BB_CROSS_ANGLE_R0['square'], 1.658062789, places=12)
        self.assertAlmostEqual(
            release_defaults.BB_CROSS_ANGLE_R0['honeycomb'], 1.535889742, places=12)

    def test_lattice_resolution_priority(self):
        resolve = release_defaults.resolve_release_lattice
        self.assertEqual(resolve(None, 'honeycomb'), 'honeycomb')
        self.assertEqual(resolve(None, 'square'), 'square')
        self.assertEqual(resolve('auto', 'honeycomb'), 'honeycomb')
        self.assertEqual(resolve('square', 'honeycomb'), 'square')
        self.assertEqual(resolve('honeycomb', 'square'), 'honeycomb')
        self.assertEqual(resolve(None, 'unknown'), 'square')

    def _resolve_for(self, num_bases, **overrides):
        import origamisim
        design = {'vstrands': [{'num': 0, 'scaf': [[-1, -1, -1, -1]] * num_bases}]}
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as fh:
            json.dump(design, fh)
            path = fh.name
        try:
            args = {'input': path, 'lattice': None, 'cg_xo_strain_lattice_bpt': None}
            args.update(overrides)
            origamisim._resolve_release_lattice(args)
            sim = UC3BodySimulation()
            geometry_args = dict(args, dna_a=None, dna_r=None, dna_gamma=None,
                                 lattice_spacing=None, lattice_crossover_angles=None)
            origamisim._apply_cg_geometry(sim, None, geometry_args)
            return args, sim
        finally:
            os.unlink(path)

    def test_zero_flag_square_design(self):
        args, sim = self._resolve_for(64)
        self.assertEqual(args['release_lattice'], 'square')
        self.assertAlmostEqual(args['cg_xo_strain_lattice_bpt'], 32.0 / 3.0, places=12)
        self.assertAlmostEqual(
            sim.sim_params['b-b-cross-angle']['r0'], 1.658062789, places=12)

    def test_zero_flag_honeycomb_design(self):
        args, sim = self._resolve_for(42)
        self.assertEqual(args['release_lattice'], 'honeycomb')
        self.assertAlmostEqual(args['cg_xo_strain_lattice_bpt'], 10.7, places=12)
        self.assertAlmostEqual(
            sim.sim_params['b-b-cross-angle']['r0'], 1.535889742, places=12)

    def test_explicit_lattice_bpt_is_kept(self):
        args, _ = self._resolve_for(42, cg_xo_strain_lattice_bpt=10.7)
        self.assertAlmostEqual(args['cg_xo_strain_lattice_bpt'], 10.7, places=12)

    def test_undetermined_lattice_takes_square_values(self):
        args, sim = self._resolve_for(50)
        self.assertEqual(args['release_lattice_detected'], 'unknown')
        self.assertEqual(args['release_lattice'], 'square')
        self.assertAlmostEqual(args['cg_xo_strain_lattice_bpt'], 32.0 / 3.0, places=12)


if __name__ == '__main__':
    unittest.main()
