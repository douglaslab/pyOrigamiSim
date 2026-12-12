"""Tests for the pre-flight parameter validation layer."""

import sys
import unittest
from pathlib import Path

SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATOR_ROOT))

from origamisimulations.validation import (  # noqa: E402
    ALL, RULES, SPECS, Spec, collect_problems, explicitly_set,
    gsd_period_emits_frames, langevin_only_needs_coords, nmax_cap_is_aligned,
    strain_geometry_is_usable, validate_parameters)


class SpecBoundsTests(unittest.TestCase):
    def test_min_is_inclusive(self):
        spec = Spec('cgfsteps', int, min=0)
        self.assertIsNone(spec.check(0))
        self.assertIsNone(spec.check(5))
        self.assertIn('>= 0', spec.check(-1))

    def test_exclusive_min_rejects_the_bound(self):
        # A zero timestep is not "small", it is a division by zero downstream.
        spec = Spec('cglangevindt', float, exclusive_min=0)
        self.assertIsNotNone(spec.check(0))
        self.assertIsNone(spec.check(1e-9))

    def test_max_is_inclusive(self):
        spec = Spec('frac', float, max=1.0)
        self.assertIsNone(spec.check(1.0))
        self.assertIn('<= 1', spec.check(1.5))

    def test_wrong_type_is_reported(self):
        spec = Spec('cgfsteps', int, min=0)
        self.assertIn('whole number', spec.check('many'))

    def test_integral_float_is_accepted_for_an_int_spec(self):
        # Several argparse options declare type=int but default to 1e6, so an
        # unsupplied flag arrives as a float. 1e6 is a whole number.
        spec = Spec('cgnsteps', int, min=0)
        self.assertIsNone(spec.check(1e6))

    def test_non_integral_float_is_rejected_for_an_int_spec(self):
        spec = Spec('cgnsteps', int, min=0)
        self.assertIsNotNone(spec.check(1.5))

    def test_bool_is_not_accepted_as_int(self):
        # bool subclasses int in Python; a flag arriving where a count is
        # expected is a plumbing error, not a valid 0/1.
        spec = Spec('cgfsteps', int, min=0)
        self.assertIsNotNone(spec.check(True))

    def test_nonfinite_float_is_rejected(self):
        spec = Spec('cgtemp', float, min=0)
        self.assertIn('finite', spec.check(float('nan')))
        self.assertIn('finite', spec.check(float('inf')))

    def test_boolean_must_be_an_actual_boolean(self):
        spec = Spec('cgfast', bool)
        self.assertIsNone(spec.check(False))
        self.assertIn('boolean', spec.check('false'))

    def test_none_is_skipped(self):
        # Unset optional parameters are the normal case, not a violation.
        spec = Spec('cg_nick_axis_k', float, exclusive_min=0)
        self.assertIsNone(spec.check(None))

    def test_choices(self):
        spec = Spec('cgdihedralform', str, choices=('harmonic-rad', 'harmonic-rad-wrapped'))
        self.assertIsNone(spec.check('harmonic-rad'))
        self.assertIn('harmonic-rad', spec.check('bogus'))

    def test_all_sentinel_is_truthy_for_membership(self):
        self.assertIn('anything', ALL)


class NmaxCapTests(unittest.TestCase):
    def test_disabled_and_aligned_caps_are_valid(self):
        self.assertIsNone(nmax_cap_is_aligned({'cgnmaxcap': 0}))
        self.assertIsNone(nmax_cap_is_aligned({'cgnmaxcap': 4}))
        self.assertIsNone(nmax_cap_is_aligned({'cgnmaxcap': 2048}))

    def test_small_or_misaligned_caps_are_rejected(self):
        self.assertIn('multiple of 4',
                      nmax_cap_is_aligned({'cgnmaxcap': 3}))
        self.assertIn('multiple of 4',
                      nmax_cap_is_aligned({'cgnmaxcap': 510}))


class ExplicitlySetTests(unittest.TestCase):
    def test_detects_a_typed_option(self):
        self.assertTrue(explicitly_set(['--cglangevindt', '0.0002'],
                                       ('--cglangevindt',)))

    def test_detects_equals_form(self):
        self.assertTrue(explicitly_set(['--cglangevindt=0.0002'],
                                       ('--cglangevindt',)))

    def test_absent_option_is_not_set(self):
        self.assertFalse(explicitly_set(['-cg', 'minimize'],
                                        ('--cglangevindt',)))

    def test_a_value_matching_the_option_name_is_not_a_match(self):
        # `-o --cglangevindt` names an output path, it does not set the flag.
        self.assertFalse(explicitly_set(['-o', 'out'], ('--cglangevindt',)))

    def test_config_supplied_keys_count_as_explicit(self):
        # Profile and YAML settings bypass argparse entirely; a check reading
        # only argv would have the same blind spot the bugs exploited.
        self.assertTrue(explicitly_set([], ('--cglangevindt',),
                                       explicit_keys={'cglangevindt'}))

    def test_dashes_in_option_map_to_underscores_in_config_keys(self):
        self.assertTrue(explicitly_set([], ('--cg-nick-axis-k',),
                                       explicit_keys={'cg_nick_axis_k'}))


class HonoredByTests(unittest.TestCase):
    def test_route_that_honors_the_flag_passes(self):
        spec = Spec('rblangevindt', float,
                    honored_by={'rb': {'single', 'multi', 'auto'}})
        self.assertIsNone(spec.check_honored('rb', 'single'))

    def test_route_that_cannot_act_on_the_flag_is_reported(self):
        spec = Spec('rblangevindt', float,
                    honored_by={'rb': {'single', 'multi', 'auto'}},
                    options=('-rblangevindt', '--rblangevindt'))
        message = spec.check_honored('rb', 'minimize')
        self.assertIn('--rblangevindt', message)
        self.assertIn('minimize', message)
        self.assertIn('single', message)

    def test_all_sentinel_honors_every_route(self):
        spec = Spec('cglangevindt', float, honored_by={'cg': ALL})
        self.assertIsNone(spec.check_honored('cg', 'minimize'))
        self.assertIsNone(spec.check_honored('cg', 'short'))

    def test_stage_not_mentioned_is_unconstrained(self):
        spec = Spec('cgfsteps', int, honored_by={'cg': ALL})
        self.assertIsNone(spec.check_honored('rb', 'minimize'))


def base_args(**overrides):
    """A minimal args_dict resembling a default campaign run."""
    args = {
        'rb': 'minimize', 'cg': 'minimize', 'cgfast': False,
        'rbfsteps': 1000000,
        'cgnsteps': 62500, 'cgfsteps': 2000000, 'cg_gsd_period': 10000,
        'rb_init_poses': None, 'rb_init_guard': None,
        'allow_unguarded_rb_init': False,
        'cg_init_coords': None,
        'cg_xo_strain_phi_scale': None,
        'cg_xo_strain_r0_scale': None,
        'cg_xo_strain_reference_bpt': 10.5,
        'cg_xo_strain_lattice_bpt': 32.0 / 3.0,
        'cg_xo_strain_bin_deg': 10.0,
        'cg_nick_axis_k': None, 'cg_nick_bbp_k': None, 'cg_nick_twist_k': None,
    }
    args.update(overrides)
    return args


class GsdPeriodRuleTests(unittest.TestCase):
    def test_period_longer_than_one_leg_is_not_statically_rejected(self):
        # Dump scheduling uses the cumulative HOOMD timestep. Comparing the
        # period with one leg produced false positives for valid staged runs.
        self.assertIsNone(gsd_period_emits_frames(
            base_args(cgfsteps=5000, cg_gsd_period=10000)))

    def test_period_equal_to_the_leg_is_allowed(self):
        self.assertIsNone(gsd_period_emits_frames(
            base_args(cgfsteps=10000, cg_gsd_period=10000)))

    def test_campaign_settings_pass(self):
        self.assertIsNone(gsd_period_emits_frames(base_args()))

    def test_zero_leg_is_skipped_not_flagged(self):
        # -cgfsteps 0 legitimately skips the Langevin leg.
        self.assertIsNone(gsd_period_emits_frames(
            base_args(cgfsteps=0, cg_gsd_period=10000)))

    def test_short_fire_stage_is_not_guessed_from_one_leg(self):
        self.assertIsNone(gsd_period_emits_frames(
            base_args(cgnsteps=0, cgfsteps=0)))
        self.assertIsNone(gsd_period_emits_frames(
            base_args(cgnsteps=500, cgfsteps=0, cg_gsd_period=10000)))


class OtherRuleTests(unittest.TestCase):
    def test_strain_geometry_rejects_non_positive_pitch(self):
        self.assertIsNotNone(strain_geometry_is_usable(
            base_args(cg_xo_strain_phi_scale=1.5,
                      cg_xo_strain_reference_bpt=0.0)))

    def test_strain_geometry_ignored_when_rule_is_off(self):
        # Both consumers off means no strain types are generated at all.
        self.assertIsNone(strain_geometry_is_usable(
            base_args(cg_xo_strain_phi_scale=None,
                      cg_xo_strain_r0_scale=None,
                      cg_xo_strain_reference_bpt=0.0)))

    def test_r0_rule_alone_requires_valid_strain_geometry(self):
        self.assertIsNotNone(strain_geometry_is_usable(
            base_args(cg_xo_strain_phi_scale=None,
                      cg_xo_strain_r0_scale=0.001,
                      cg_xo_strain_reference_bpt=0.0)))

    def test_langevin_only_requires_coords(self):
        self.assertIsNotNone(langevin_only_needs_coords(
            base_args(cg='langevin', cg_init_coords=None)))
        self.assertIsNone(langevin_only_needs_coords(
            base_args(cg='langevin', cg_init_coords='phase1.gsd')))
        self.assertIsNone(langevin_only_needs_coords(
            base_args(cg='langevin', restartcg=True)))

    def test_negative_nick_spring_constant_is_rejected(self):
        # A stiffness below zero is a per-parameter domain fact, so it belongs
        # to the Spec bound rather than to a cross-parameter rule.
        self.assertEqual(len(collect_problems(
            base_args(cg_nick_axis_k=-1.0), [])), 1)
        self.assertEqual(collect_problems(
            base_args(cg_nick_axis_k=120.0), []), [])

    def test_fire_energy_tolerance_is_inert_on_a_pure_langevin_route(self):
        # --cgfire-etol tunes the FIRE stopping criterion. A route that never
        # runs FIRE cannot act on it, and accepting it silently is the defect
        # class this module exists to prevent.
        args = base_args(rb='skip', cg='langevin',
                         cg_init_coords='phase1.gsd', cgfire_etol=1e-3)
        problems = collect_problems(args, ['--cgfire-etol', '1e-3'])
        self.assertTrue(
            any('--cgfire-etol is ignored' in problem for problem in problems),
            problems)

        # The same route without the flag is clean, so the message above is
        # attributable to the flag rather than to the route.
        self.assertEqual(collect_problems(
            base_args(rb='skip', cg='langevin',
                      cg_init_coords='phase1.gsd'), []), [])
        # And a route that does run FIRE accepts it.
        self.assertEqual(collect_problems(
            base_args(cg='minimize', cgfire_etol=1e-3),
            ['--cgfire-etol', '1e-3']), [])

    def test_minimize_chunk_controls_are_inert_on_pure_langevin(self):
        cases = (
            ('cg_unit_steps', '--cg-unit-steps', 10000),
            ('cg_fire_criteria_period', '--cg-fire-criteria-period', 1),
        )
        for key, option, value in cases:
            with self.subTest(option=option):
                args = base_args(
                    rb='skip', cg='langevin', cg_init_coords='phase1.gsd',
                    **{key: value})
                problems = collect_problems(args, [option, str(value)])
                self.assertTrue(
                    any('%s is ignored' % option in problem
                        for problem in problems),
                    problems)

    def test_forced_lj_ramp_is_scoped_to_staged_minimize(self):
        self.assertEqual(collect_problems(
            base_args(cg='minimize', cg_force_lj_ramp=True),
            ['--cg-force-lj-ramp']), [])
        problems = collect_problems(
            base_args(cg='short', cg_force_lj_ramp=True),
            ['--cg-force-lj-ramp'])
        self.assertTrue(
            any('--cg-force-lj-ramp is ignored' in problem
                for problem in problems),
            problems)

    def test_final_force_budget_is_positive_and_scoped_to_staged_minimize(self):
        self.assertEqual(collect_problems(
            base_args(cg='minimize', cg_final_force_steps=15625),
            ['--cg-final-force-steps', '15625']), [])

        non_positive = collect_problems(
            base_args(cg='minimize', cg_final_force_steps=0),
            ['--cg-final-force-steps', '0'])
        self.assertTrue(
            any('--cg-final-force-steps must be >= 1' in problem
                for problem in non_positive),
            non_positive)

        for args in (
                base_args(cg='single', cg_final_force_steps=15625),
                base_args(cg='minimize', cgfast=True,
                          cg_final_force_steps=15625)):
            with self.subTest(args=args):
                problems = collect_problems(
                    args, ['--cg-final-force-steps', '15625'])
                self.assertTrue(
                    any('--cg-final-force-steps is ignored' in problem
                        for problem in problems),
                    problems)

    def test_every_rule_carries_a_description(self):
        self.assertTrue(RULES)
        for func in RULES:
            self.assertTrue(getattr(func, 'description', ''))


GATE_ARGV = [
    '-rb', 'minimize', '-cg', 'minimize', '--cg-route-policy', 'exact',
    '-lightlogs', '-cgnmaxcap', '2048', '-cgnitr', '1',
    '-cgnsteps', '62500', '-cgfsteps', '2000000',
    '--cglangevindt', '0.0001', '--nickfactor', '0.028',
    '--cgdihedralform', 'harmonic-rad',
    '--cg-xo-strain-phi-scale', '1.5',
    '--cg-nick-axis-k', '120', '--cg-nick-bbp-k', '150',
    '--cg-nick-twist-k', '0.0021323232',
]


class CollectProblemsTests(unittest.TestCase):
    def test_clean_configuration_has_no_problems(self):
        self.assertEqual(collect_problems(base_args(), []), [])

    def test_the_gate_command_line_passes(self):
        # THE false-positive guard. If this ever fails, the validation layer is
        # blocking the campaign it was built to protect.
        args = base_args(cg_xo_strain_phi_scale=1.5, cg_nick_axis_k=120.0,
                         cg_nick_bbp_k=150.0, cg_nick_twist_k=0.0021323232,
                         cglangevindt=0.0001)
        self.assertEqual(collect_problems(args, GATE_ARGV), [])

    def test_all_problems_are_reported_together(self):
        # First-fail reporting turns one bad config into several sequential
        # twenty-minute discoveries.
        args = base_args(cg_nick_axis_k=-1.0, cg_nick_bbp_k=-2.0)
        problems = collect_problems(args, [])
        self.assertEqual(len(problems), 2)

    def test_unhonored_flag_is_reported_against_the_resolved_route(self):
        args = base_args(rb='minimize')
        problems = collect_problems(args, ['--rblangevindt', '0.0002'])
        self.assertEqual(len(problems), 1)
        self.assertIn('--rblangevindt', problems[0])

    def test_cgfast_is_treated_as_its_own_route(self):
        # -cg minimize --cgfast runs fast_minimize_protocol, which accepts none
        # of the staging/ramp controls.
        args = base_args(cg='minimize', cgfast=True)
        problems = collect_problems(args, ['--cgskipfarramp'])
        self.assertEqual(len(problems), 1)
        self.assertIn('--cgskipfarramp', problems[0])

    def test_skip_route_rejects_explicit_noop_flags(self):
        args = base_args(rb='skip')
        problems = collect_problems(args, ['--rblangevindt', '0.0002'])
        self.assertEqual(len(problems), 1)
        self.assertIn('-rb skip', problems[0])

    def test_false_config_boolean_is_not_treated_as_a_request(self):
        args = base_args(cg='short', cgskipfarramp=False)
        self.assertEqual(collect_problems(
            args, [], explicit_keys={'cgskipfarramp'}), [])

    def test_true_config_boolean_is_checked_for_route_support(self):
        args = base_args(cg='short', cgskipfarramp=True)
        problems = collect_problems(
            args, [], explicit_keys={'cgskipfarramp'})
        self.assertEqual(len(problems), 1)
        self.assertIn('-cg short', problems[0])

    def test_string_false_is_rejected_as_a_boolean(self):
        args = base_args(cgfast='false')
        problems = collect_problems(args, [])
        self.assertTrue(any('must be a boolean' in problem
                            for problem in problems))

    def test_newly_plumbed_route_controls_are_honored(self):
        cases = (
            (base_args(rb='single', rblangevindt=2e-5),
             ['--rblangevindt', '0.00002']),
            (base_args(rb='auto', rb_init_poses='prediction.gsd',
                       rb_init_guard='prediction.guard.json'),
             ['--rb-init-poses', 'prediction.gsd',
              '--rb-init-guard', 'prediction.guard.json']),
            (base_args(rb='auto', rblangevinkT=0.3),
             ['--rblangevinkT', '0.3']),
            (base_args(cg='short', cglangevindt=2e-4),
             ['--cglangevindt', '0.0002']),
            (base_args(cg='single', cgdt=2e-3), ['--cgdt', '0.002']),
            (base_args(cg='short', cgdt=2e-3), ['--cgdt', '0.002']),
            (base_args(cg='minimize', cgfarrampsteps=3),
             ['--cgfarrampsteps', '3']),
            (base_args(cg='minimize', cgsplitfarramp=True),
             ['--cgsplitfarramp']),
        )
        for args, argv in cases:
            with self.subTest(args=args, argv=argv):
                self.assertEqual(collect_problems(args, argv), [])

    def test_route_specific_noops_are_rejected(self):
        cases = (
            (base_args(rb='minimize', rblangevindt=2e-5),
             ['--rblangevindt', '0.00002']),
            (base_args(rb='single', rbspherewallmult=1.2),
             ['--rbspherewallmult', '1.2']),
            (base_args(rb='skip', rb_init_poses='prediction.gsd'),
             ['--rb-init-poses', 'prediction.gsd']),
            (base_args(rb='skip', cg='langevin', cgdt=2e-3,
                       cg_init_coords='phase1.gsd'), ['--cgdt', '0.002']),
            (base_args(cg='short', cgnitr=4), ['--cgnitr', '4']),
            (base_args(cg='single', cgfarrampsteps=3),
             ['--cgfarrampsteps', '3']),
            (base_args(cg='single', cgsplitfarramp=True),
             ['--cgsplitfarramp']),
        )
        for args, argv in cases:
            with self.subTest(args=args, argv=argv):
                problems = collect_problems(args, argv)
                self.assertEqual(len(problems), 1)
                self.assertIn('ignored by', problems[0])

    def test_external_rb_pose_requires_guard_or_explicit_evaluation(self):
        problems = collect_problems(
            base_args(rb='auto', rb_init_poses='prediction.gsd'),
            ['--rb-init-poses', 'prediction.gsd'])
        self.assertTrue(any('--rb-init-guard' in problem
                            for problem in problems))
        self.assertEqual(collect_problems(
            base_args(rb='auto', rb_init_poses='prediction.gsd',
                      allow_unguarded_rb_init=True),
            ['--rb-init-poses', 'prediction.gsd',
             '--allow-unguarded-rb-init']), [])

    def test_external_rb_pose_guard_requires_pose_auto_and_no_override(self):
        cases = (
            base_args(rb='auto', rb_init_guard='prediction.guard.json'),
            base_args(rb='minimize', rb_init_poses='prediction.gsd',
                      rb_init_guard='prediction.guard.json'),
            base_args(rb='auto', rb_init_poses='prediction.gsd',
                      rb_init_guard='prediction.guard.json',
                      allow_unguarded_rb_init=True),
        )
        for args in cases:
            with self.subTest(args=args):
                self.assertTrue(collect_problems(args, []))

    def test_restart_and_explicit_coordinates_are_mutually_exclusive(self):
        problems = collect_problems(base_args(
            restartcg=True, cg_init_coords='phase1.gsd'), [])
        self.assertTrue(any('cannot be combined' in problem
                            for problem in problems))

    def test_rescue_temperature_and_steps_must_be_paired(self):
        problems = collect_problems(base_args(
            rbrescuekT=0.5, rbrescuesteps=0), [])
        self.assertTrue(any('must either both be positive' in problem
                            for problem in problems))

    def test_far_ramp_count_cannot_be_combined_with_skip(self):
        problems = collect_problems(base_args(
            cgskipfarramp=True, cgfarrampsteps=4), [])
        self.assertTrue(any('cannot be combined' in problem
                            for problem in problems))

    def test_split_far_ramp_cannot_be_combined_with_skip(self):
        problems = collect_problems(base_args(
            cgskipfarramp=True, cgsplitfarramp=True), [])
        self.assertTrue(any('--cgsplitfarramp cannot be combined' in problem
                            for problem in problems))

    def test_electrostatics_ramp_fraction_cannot_be_combined_with_skip(self):
        problems = collect_problems(base_args(
            cgskipelecramp=True, cgelecrampfrac=0.25), [])
        self.assertTrue(any('cannot be combined' in problem
                            for problem in problems))

    def test_standalone_quench_is_not_silently_ignored_by_cycling(self):
        problems = collect_problems(
            base_args(cgquench=True, cgcycle='greedy'),
            ['-cgquench', '-cgcycle', 'greedy'])
        self.assertTrue(any('cgquench' in problem and 'cgcycle' in problem
                            for problem in problems), problems)

    def test_external_cg_state_requires_explicit_rb_skip(self):
        problems = collect_problems(base_args(
            restartcg=True, rb='minimize'), ['--restartcg'])
        self.assertTrue(any('requires -rb skip' in problem
                            for problem in problems))
        self.assertEqual(collect_problems(base_args(
            restartcg=True, rb='skip'), ['--restartcg']), [])

    def test_single_body_route_resolution_cannot_conceal_a_concrete_request(self):
        resolved = base_args(
            rb='skip', rb_requested_protocol='minimize',
            rb_single_body_auto_skip=True)
        problems = collect_problems(resolved, ['-rb', 'minimize'])
        self.assertTrue(any('one-rigid-body' in problem
                            for problem in problems), problems)

        auto = base_args(
            rb='skip', rb_requested_protocol='auto',
            rb_single_body_auto_skip=True)
        self.assertEqual(collect_problems(auto, ['-rb', 'auto']), [])
        self.assertEqual(collect_problems(
            auto, ['-rb', 'auto', '--rbljbuffer', '20']), [])

    def test_langevin_only_requires_positive_final_steps(self):
        problems = collect_problems(base_args(
            rb='skip', cg='langevin', restartcg=True, cgfsteps=0), [])
        self.assertTrue(any('requires -cgfsteps > 0' in problem
                            for problem in problems))

    def test_terminal_controls_require_a_terminal_leg(self):
        cases = (
            ('-cganneal', 'linear', {'cganneal': 'linear'}),
            ('-cgquench', None, {'cgquench': True}),
            ('-cgcycle', 'greedy', {'cgcycle': 'greedy'}),
            ('--cg-converge-log', None, {'cg_converge_log': True}),
            ('--cg-energy-trace', None, {'cg_energy_trace': True}),
            ('--cg-langevin-gamma-scale', '0.25',
             {'cg_langevin_gamma_scale': 0.25}),
            ('-cgtemp', '0.4', {'cgtemp': 0.4}),
        )
        for option, value, override in cases:
            argv = [option] + ([] if value is None else [value])
            with self.subTest(option=option):
                problems = collect_problems(
                    base_args(cgfsteps=0, **override), argv)
                self.assertTrue(any('-cgfsteps is positive' in problem
                                    for problem in problems), problems)

    def test_child_controls_require_their_feature(self):
        cases = (
            (base_args(cganneal_tmin=0.2),
             ['-cganneal-tmin', '0.2'], '-cganneal is enabled'),
            (base_args(cgcycle_n=4),
             ['-cgcycle-n', '4'], '-cgcycle is enabled'),
            (base_args(cg_converge_window=5),
             ['--cg-converge-window', '5'], '--cg-converge-log'),
            (base_args(rbrescuedt=2e-4, rbrescuekT=0, rbrescuesteps=0),
             ['--rbrescuedt', '0.0002'], 'rescue temperature'),
        )
        for args, argv, phrase in cases:
            with self.subTest(argv=argv):
                problems = collect_problems(args, argv)
                self.assertTrue(any(phrase in problem for problem in problems),
                                problems)

    def test_strategy_specific_cycle_controls_are_not_silently_ignored(self):
        problems = collect_problems(
            base_args(cgcycle='greedy', cgcycle_decay=0.5),
            ['-cgcycle', 'greedy', '-cgcycle-decay', '0.5'])
        self.assertTrue(any('anneal or multitemp' in problem
                            for problem in problems))

    def test_exponential_anneal_requires_positive_endpoints(self):
        problems = collect_problems(base_args(
            cganneal='exponential', cganneal_tmin=0.0, cgtemp=1.0), [])
        self.assertTrue(any('positive endpoints' in problem
                            for problem in problems))

    def test_subordinate_controls_require_the_feature_that_consumes_them(self):
        cases = (
            (base_args(cg_xo_strain_max_types=12),
             ['--cg-xo-strain-max-types', '12'], 'phi-scale'),
            (base_args(cg_converge_log=True, cg_converge_min_rel=0.2),
             ['--cg-converge-log', '--cg-converge-min-rel', '0.2'],
             'converge-stop'),
            (base_args(rb='minimize', rbnitr=0, rbcutoff=4.0),
             ['-rbnitr', '0', '-rbcutoff', '4'], 'rbnitr is positive'),
            (base_args(rb='single', skiprbfinal=True, rblangevindt=2e-5),
             ['-skiprbfinal', '--rblangevindt', '0.00002'],
             'final Langevin leg'),
            (base_args(cg='short', cg_route_policy='exact'),
             ['--cg-route-policy', 'exact'], 'requested CG route'),
            (base_args(rbport=12000, vmd=False),
             ['--rbport', '12000'], 'vmd is enabled'),
        )
        for args, argv, phrase in cases:
            with self.subTest(argv=argv):
                problems = collect_problems(args, argv)
                self.assertTrue(any(phrase in problem for problem in problems),
                                problems)

    def test_aligned_block_controls_require_an_aligned_rule(self):
        problems = collect_problems(
            base_args(cg_converge_stop=True, cg_converge_block_frames=20),
            ['--cg-converge-stop', '--cg-converge-block-frames', '20'])
        self.assertTrue(any('aligned-block rule' in problem
                            for problem in problems), problems)

    def test_aligned_block_energy_requires_trace_and_frozen_threshold(self):
        args = base_args(
            cg_converge_stop=True,
            cg_converge_rule='aligned_block_energy',
            cg_converge_energy_z_threshold=None,
        )
        problems = collect_problems(
            args,
            ['--cg-converge-stop', '--cg-converge-rule',
             'aligned_block_energy'])
        self.assertTrue(any('requires --cg-energy-trace' in problem
                            for problem in problems), problems)
        self.assertTrue(any('energy-z-threshold' in problem
                            for problem in problems), problems)

    def test_complete_aligned_block_energy_configuration_is_honored(self):
        args = base_args(
            cg_converge_stop=True,
            cg_energy_trace=True,
            cg_converge_rule='aligned_block_energy',
            cg_converge_block_frames=20,
            cg_converge_min_steps=400000,
            cg_converge_z_threshold=8.0,
            cg_converge_energy_z_threshold=3.0,
            cg_converge_patience=2,
        )
        argv = [
            '--cg-converge-stop', '--cg-energy-trace',
            '--cg-converge-rule', 'aligned_block_energy',
            '--cg-converge-block-frames', '20',
            '--cg-converge-min-steps', '400000',
            '--cg-converge-z-threshold', '8',
            '--cg-converge-energy-z-threshold', '3',
            '--cg-converge-patience', '2',
        ]
        self.assertEqual(collect_problems(args, argv), [])

    def test_positive_langevin_gamma_scale_is_honored(self):
        args = base_args(cg_langevin_gamma_scale=0.25)
        self.assertEqual(
            collect_problems(
                args, ['--cg-langevin-gamma-scale', '0.25']),
            [])

    def test_terminal_child_controls_are_rejected_when_final_leg_is_absent(self):
        args = base_args(
            cgfsteps=0, cgcycle='anneal', cgcycle_steps=50,
            cganneal='linear', cganneal_tmin=0.2,
            cg_converge_stop=True, cg_converge_window=3)
        argv = [
            '-cgfsteps', '0', '-cgcycle', 'anneal', '-cgcycle-steps', '50',
            '-cganneal', 'linear', '-cganneal-tmin', '0.2',
            '--cg-converge-stop', '--cg-converge-window', '3',
        ]
        problems = collect_problems(args, argv)
        for option in ('cgcycle-steps', 'cganneal-tmin', 'cg-converge-window'):
            self.assertTrue(any(option in problem and 'cgfsteps' in problem
                                for problem in problems), problems)

    def test_nodihedral_rejects_an_absolute_twist_that_it_would_erase(self):
        problems = collect_problems(
            base_args(nodihedral=True, cg_nick_twist_k=4.0),
            ['--nodihedral', '--cg-nick-twist-k', '4'])
        self.assertTrue(any('conflicts with --nodihedral' in problem
                            for problem in problems))

    def test_nodihedral_rejects_a_separately_unused_backbone_form(self):
        problems = collect_problems(
            base_args(nodihedral=True, cgdihedralform='harmonic-rad',
                      cg_xo_dihedral_form='softcap-cos'),
            ['--nodihedral', '--cgdihedralform', 'harmonic-rad',
             '--cg-xo-dihedral-form', 'softcap-cos'])
        self.assertTrue(any('cgdihedralform' in problem and 'ignored' in problem
                            for problem in problems), problems)

    def test_cpu_mode_rejects_an_explicit_gpu_index(self):
        problems = collect_problems(
            base_args(cpu=True, gpu=2), ['-cpu', '-gpu', '2'])
        self.assertTrue(any('-gpu' in problem and '-cpu is disabled' in problem
                            for problem in problems), problems)

    def test_undeclared_parameter_passes(self):
        args = base_args(some_future_flag=-999)
        self.assertEqual(collect_problems(args, []), [])

    def test_invalid_yaml_types_are_reported_before_cross_rules(self):
        problems = collect_problems(base_args(cgfsteps='many'), [])
        self.assertEqual(len(problems), 1)
        self.assertIn('whole number', problems[0])

        problems = collect_problems(base_args(cg=[]), [])
        self.assertEqual(len(problems), 1)
        self.assertIn('must be a str', problems[0])


class ValidateParametersTests(unittest.TestCase):
    def test_exits_with_every_problem_listed(self):
        args = base_args(cg_nick_axis_k=-1.0, cg_nick_bbp_k=-2.0)
        with self.assertRaises(SystemExit) as ctx:
            validate_parameters(args, [])
        message = str(ctx.exception)
        self.assertIn('cg-nick-axis-k', message)
        self.assertIn('cg-nick-bbp-k', message)
        self.assertIn('Nothing was simulated', message)

    def test_clean_configuration_returns_quietly(self):
        self.assertIsNone(validate_parameters(base_args(), []))


class CoverageReportTests(unittest.TestCase):
    """Every argparse destination must have a validation declaration."""

    def test_report_coverage(self):
        # ast, not a regex: add_argument blocks span lines and their help text
        # contains quoted strings that begin with a dash, which a regex happily
        # mistakes for option names.
        import ast
        tree = ast.parse((SIMULATOR_ROOT / 'origamisim.py').read_text())
        dests = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute)
                    and func.attr == 'add_argument'):
                continue
            explicit = None
            for keyword in node.keywords:
                if keyword.arg == 'dest' and isinstance(keyword.value, ast.Constant):
                    explicit = keyword.value.value
            if explicit:
                dests.add(explicit)
                continue
            longest = ''
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    name = arg.value.lstrip('-').replace('-', '_')
                    if len(name) > len(longest):
                        longest = name
            if longest:
                dests.add(longest)

        declared = {spec.name for spec in SPECS}
        undeclared = sorted(dests - declared)
        stale = sorted(declared - dests)
        print('\n  parameter validation coverage: %d / %d declared'
              % (len(declared & dests), len(dests)))
        print('  undeclared: %s' % ', '.join(undeclared))
        self.assertTrue(dests, 'failed to parse any argparse options')
        # A spec naming a parameter the parser no longer defines is dead weight
        # that would silently never fire.
        self.assertEqual(stale, [], 'specs for non-existent parameters: %s' % stale)
        self.assertEqual(
            undeclared, [],
            'argparse parameters without validation specs: %s' % undeclared)


if __name__ == '__main__':
    unittest.main()
