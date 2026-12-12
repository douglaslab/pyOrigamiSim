"""Tests for the nick-coefficient priority chain.

These cover the arithmetic and the priority order without HOOMD, which is the
part that was silently wrong: --nickfactor updated the parameter dictionary but
never the live coefficients, and the far ramp then restored far-nick from that
dictionary mid-run.
"""

import sys
import unittest
from pathlib import Path


SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATOR_ROOT))

from origamisimulations.cg.nick_resolution import (  # noqa: E402
    NICK_KEYS,
    absolute_nick_overrides,
    format_nick_state,
    pinned_nick_k_keys,
    resolve_nick_k,
)


def make_sim_params(**overrides):
    """The stock UC3B defaults for the terms the nick chain reads."""
    params = {
        'axis-angle': {'k': 500.0, 'r0': 3.141592653589793},
        'b-b-p-angle': {'k': 1000.0, 'r0': 1.5707963267948966},
        'backbone-dihedral': {'k': 1e4, 'r0': 0.5983986006837702},
        'axis-angle-nick': {'k': 10.0, 'r0': 3.141592653589793},
        'b-b-p-angle-nick': {'k': 10.0, 'r0': 1.5707963267948966},
        'backbone-dihedral-nick': {'k': 10.0, 'r0': 0.5983986006837702},
    }
    for key, value in overrides.items():
        params[key.replace('_', '-')].update(value)
    return params


class PinnedKeyDetectionTests(unittest.TestCase):
    def test_no_cgparams_pins_nothing(self):
        self.assertEqual(pinned_nick_k_keys(None), frozenset())
        self.assertEqual(pinned_nick_k_keys({}), frozenset())

    def test_k_pin_is_detected(self):
        parsed = {'axis-angle-nick': {'k': 120.0}}
        self.assertEqual(pinned_nick_k_keys(parsed), frozenset({'axis-angle-nick'}))

    def test_r0_only_pin_is_not_a_k_pin(self):
        # `-cgparams axis-angle-nick:_:3.14` sets r0 alone. Treating that as a k
        # pin would silently suppress the --nickfactor derivation of k.
        parsed = {'axis-angle-nick': {'r0': 3.14}}
        self.assertEqual(pinned_nick_k_keys(parsed), frozenset())

    def test_non_nick_keys_are_ignored(self):
        parsed = {'axis-angle': {'k': 800.0}, 'p-p-rigid': {'k': 1200.0}}
        self.assertEqual(pinned_nick_k_keys(parsed), frozenset())


class PriorityChainTests(unittest.TestCase):
    def test_nickfactor_scales_the_resolved_parents(self):
        params = make_sim_params(axis_angle={'k': 800.0})
        resolved = resolve_nick_k(params, 0.028, frozenset(), {})
        self.assertAlmostEqual(resolved['axis-angle-nick'], 800.0 * 0.028)
        self.assertAlmostEqual(resolved['b-b-p-angle-nick'], 1000.0 * 0.028)
        self.assertAlmostEqual(resolved['backbone-dihedral-nick'], 1e4 * 0.028)

    def test_defaults_are_not_nickfactor_times_parent(self):
        # Documents why a naive reorder is not a no-op: the stock nick defaults
        # are a flat 1000*nick_factor, so deriving them from the parents moves
        # axis bend 10 -> 5 and nick twist 10 -> 100 for an unflagged run.
        params = make_sim_params()
        resolved = resolve_nick_k(params, 0.01, frozenset(), {})
        self.assertAlmostEqual(resolved['axis-angle-nick'], 5.0)
        self.assertAlmostEqual(resolved['b-b-p-angle-nick'], 10.0)
        self.assertAlmostEqual(resolved['backbone-dihedral-nick'], 100.0)
        for key in NICK_KEYS:
            self.assertEqual(params[key]['k'], 10.0, 'sim_params must not be mutated')

    def test_cgparams_pin_beats_nickfactor(self):
        params = make_sim_params(backbone_dihedral_nick={'k': 0.0015230871})
        resolved = resolve_nick_k(
            params, 0.028, frozenset({'backbone-dihedral-nick'}), {})
        self.assertAlmostEqual(resolved['backbone-dihedral-nick'], 0.0015230871)
        # untouched terms still follow the factor
        self.assertAlmostEqual(resolved['axis-angle-nick'], 500.0 * 0.028)

    def test_absolute_override_beats_a_cgparams_pin(self):
        params = make_sim_params(backbone_dihedral_nick={'k': 0.0015230871})
        resolved = resolve_nick_k(
            params, 0.028, frozenset({'backbone-dihedral-nick'}),
            {'cg_nick_twist_k': 0.0021323232})
        self.assertAlmostEqual(resolved['backbone-dihedral-nick'], 0.0021323232)

    def test_full_chain_reproduces_the_winning_arm(self):
        # pp1200 + strain(+1.5) + nick bend factor 0.15, twist factor 0.028.
        # A 5.4x bend/twist split is exactly what a single scalar cannot express.
        params = make_sim_params(axis_angle={'k': 800.0})
        resolved = resolve_nick_k(params, 0.028, frozenset(), {
            'cg_nick_axis_k': 800.0 * 0.15,
            'cg_nick_bbp_k': 1000.0 * 0.15,
            'cg_nick_twist_k': 0.0761544 * 0.028,
        })
        self.assertAlmostEqual(resolved['axis-angle-nick'], 120.0)
        self.assertAlmostEqual(resolved['b-b-p-angle-nick'], 150.0)
        self.assertAlmostEqual(resolved['backbone-dihedral-nick'], 0.0021323232)

    def test_partial_overrides_leave_other_terms_on_the_factor(self):
        params = make_sim_params()
        resolved = resolve_nick_k(params, 0.02, frozenset(),
                                  {'cg_nick_axis_k': 42.0})
        self.assertAlmostEqual(resolved['axis-angle-nick'], 42.0)
        self.assertAlmostEqual(resolved['b-b-p-angle-nick'], 1000.0 * 0.02)

    def test_none_nickfactor_uses_pub_r4_per_term_defaults(self):
        params = make_sim_params(**{'axis-angle': {'k': 800.0}, 'b-b-p-angle': {'k': 1000.0}, 'backbone-dihedral': {'k': 0.0761544}})
        resolved = resolve_nick_k(params, None, frozenset(), {})
        self.assertAlmostEqual(resolved['axis-angle-nick'], 80.0)
        self.assertAlmostEqual(resolved['b-b-p-angle-nick'], 0.0)
        self.assertAlmostEqual(resolved['backbone-dihedral-nick'], 0.0021323232)


class AbsoluteOverrideTests(unittest.TestCase):
    def test_only_supplied_overrides_are_returned(self):
        self.assertEqual(absolute_nick_overrides({}), {})
        self.assertEqual(
            absolute_nick_overrides({'cg_nick_bbp_k': 150.0,
                                     'cg_nick_axis_k': None}),
            {'b-b-p-angle-nick': 150.0})

    def test_zero_is_an_override_not_an_absence(self):
        self.assertEqual(absolute_nick_overrides({'cg_nick_twist_k': 0.0}),
                         {'backbone-dihedral-nick': 0.0})


class DiagnosticTests(unittest.TestCase):
    def test_reports_near_far_and_dict_at_full_precision(self):
        params = make_sim_params(
            backbone_dihedral_nick={'k': 0.0021323232})
        live = {
            'axis-angle-near-nick': 10.0, 'axis-angle-far-nick': 22.4,
            'b-b-p-angle-near-nick': 10.0, 'b-b-p-angle-far-nick': 28.0,
            'backbone-dihedral-near-nick': 0.0015230871,
            'backbone-dihedral-far-nick': 0.0021323232,
        }
        line = format_nick_state('post-far-ramp', live, params)
        # The historical near/far divergence must be visible, and the twist
        # values must not collapse to the same rendered number.
        self.assertIn('near_axis_k=10.0 far_axis_k=22.4', line)
        self.assertIn('near_twist_k=0.0015230871', line)
        self.assertIn('far_twist_k=0.0021323232', line)
        self.assertIn('at=post-far-ramp', line)


def _load_origamisim_function(name):
    """Compile one top-level function of origamisim.py without importing HOOMD."""
    import ast
    source_path = SIMULATOR_ROOT / 'origamisim.py'
    tree = ast.parse(source_path.read_text(encoding='utf-8'))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {}
    exec(compile(module, str(source_path), 'exec'), namespace)
    return namespace[name]


class RecordingSimulation:
    """Records the order in which parameter inputs reach the live tables."""

    def __init__(self):
        self.calls = []
        self.sim_params = make_sim_params()

    def resolve_nick_coefficients(self, cg_parameters, nick_factor, overrides):
        self.calls.append(('resolve', nick_factor))

    def push_sim_parameters(self):
        self.calls.append(('push',))

    def update_sim_parameters(self, parameters):
        self.calls.append(('update',))

    def set_nickfactor(self, nick_factor):
        self.calls.append(('set_nickfactor', nick_factor))

    def disable_backbone_dihedrals(self):
        self.calls.append(('disable_dihedrals',))

    def log_nick_state(self, tag):
        self.calls.append(('log_nick', tag))

    def log_xo_strain_bond_state(self, tag):
        self.calls.append(('log_xo', tag))


class CallSiteTests(unittest.TestCase):
    """The single parameter commit used by every UC3B run."""

    def setUp(self):
        self.resolve = _load_origamisim_function('_resolve_cg_parameters')
        self.args = {'nickfactor': 0.028, 'nodihedral': False,
                     'cg_nick_axis_k': 80.0, 'cg_nick_bbp_k': 0.0,
                     'cg_nick_twist_k': None}

    def test_nickfactor_is_folded_in_before_the_single_push(self):
        sim = RecordingSimulation()
        self.resolve(sim, {}, self.args)
        self.assertEqual(sim.calls, [
            ('resolve', 0.028), ('push',),
            ('log_nick', 'post-resolve'), ('log_xo', 'post-resolve')])

    def test_nodihedral_zeroes_the_dictionary_before_the_push(self):
        sim = RecordingSimulation()
        self.resolve(sim, {}, dict(self.args, nodihedral=True))
        self.assertEqual(sim.sim_params['backbone-dihedral']['k'], 0)
        self.assertEqual(sim.sim_params['backbone-dihedral-nick']['k'], 0)
        self.assertEqual([c[0] for c in sim.calls], [
            'resolve', 'push', 'disable_dihedrals', 'log_nick', 'log_xo'])


class NoAlternativeOrderingTests(unittest.TestCase):
    """There is one way nick coefficients reach HOOMD; no option selects another."""

    def test_command_line_has_no_resolution_mode_option(self):
        source = (SIMULATOR_ROOT / 'origamisim.py').read_text(encoding='utf-8')
        self.assertNotIn('--nick-resolution', source)
        self.assertNotIn("'nick_resolution'", source)

    def test_validation_has_no_resolution_mode_spec(self):
        source = (SIMULATOR_ROOT / 'origamisimulations' / 'validation.py').read_text(encoding='utf-8')
        self.assertNotIn('nick_resolution', source)

    def test_simulation_has_no_after_push_nickfactor_path(self):
        source = (SIMULATOR_ROOT / 'origamisimulations' / 'simulations.py').read_text(encoding='utf-8')
        self.assertNotIn('def set_nickfactor', source)


if __name__ == '__main__':
    unittest.main()
