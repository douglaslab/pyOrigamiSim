#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pre-flight validation for simulator parameters.

Checks a run's configuration before any HOOMD object is built, and refuses to
start when the request is not internally coherent. Three kinds of problem are
caught:

* a value outside the domain its parameter is defined on -- a negative step
  count, a zero timestep, a spring constant below zero;
* a combination of individually legal values that cannot work together, such as
  requesting mutually exclusive initial states;
* a flag the selected protocol has no way to act on, which would otherwise be
  accepted, recorded in the parameter file, and silently ignored.

That last case is the reason this runs after route resolution rather than at
parse time: which flags a run can honor depends on the route it actually takes,
and routing can differ from what was requested.

The layer is additive. It either exits before the first HOOMD call or does
nothing, so no run it permits behaves differently because it exists. It encodes
only structural facts, never a judgement about which values are scientifically
sensible, and it never rewrites a value to make a run succeed -- a run that
quietly differs from what was asked for is the outcome this exists to prevent.

Imports no HOOMD, so the whole layer is testable on CPU.
"""

import math
import sys


class _AllRoutes(object):
    """Sentinel meaning 'every protocol honors this flag'."""

    def __contains__(self, item):
        return True

    def __repr__(self):
        return 'ALL'


ALL = _AllRoutes()


class Spec(object):
    """Structural facts about one parameter.

    `honored_by` maps a stage ('rb' or 'cg') to the set of resolved routes that
    can act on the flag. A flag the selected route cannot act on is a silent
    no-op, which is how --cglangevindt stayed inert across eleven experiments.
    """

    def __init__(self, name, kind, min=None, max=None, exclusive_min=None,
                 exclusive_max=None, choices=None, honored_by=None, options=()):
        self.name = name
        self.kind = kind
        self.min = min
        self.max = max
        self.exclusive_min = exclusive_min
        self.exclusive_max = exclusive_max
        self.choices = choices
        self.honored_by = honored_by or {}
        self.options = tuple(options) or ('--%s' % name.replace('_', '-'),)

    @property
    def display(self):
        """The option string to name in messages.

        Users type flags, not args_dict keys, so a violation must name the
        thing they actually wrote.
        """
        # Several historical options retain underscore aliases for backwards
        # compatibility. Prefer the documented, hyphenated spelling in
        # diagnostics so an error can be copied directly back to the CLI.
        hyphenated = [option for option in self.options if '_' not in option]
        candidates = hyphenated or list(self.options)
        return max(candidates, key=lambda option: option.startswith('--'))

    def check(self, value):
        """Return a violation message, or None when the value is acceptable."""
        if value is None:
            return None

        if self.kind is int:
            # bool subclasses int; a flag arriving where a count belongs is a
            # plumbing error rather than a valid 0/1.
            if isinstance(value, bool):
                return '%s must be a whole number, got %r' % (self.display, value)
            # "int" means a whole number, not a Python int instance. Several
            # argparse options declare type=int but carry a float default such
            # as 1e6, so the runtime type depends on whether the user supplied
            # the flag. 1e6 is a whole number and must be accepted; 1.5 is not.
            if isinstance(value, float):
                if not value.is_integer():
                    return ('%s must be a whole number, got %r'
                            % (self.display, value))
            elif not isinstance(value, int):
                return '%s must be a whole number, got %r' % (self.display, value)
        elif self.kind is float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return '%s must be a float, got %r' % (self.display, value)
            if not math.isfinite(value):
                return '%s must be finite, got %r' % (self.display, value)
        elif self.kind is str:
            if not isinstance(value, str):
                return '%s must be a str, got %r' % (self.display, value)
        elif self.kind is bool:
            if not isinstance(value, bool):
                return '%s must be a boolean, got %r' % (self.display, value)

        if self.choices is not None and value not in self.choices:
            return '%s must be one of %s, got %r' % (
                self.display, ', '.join(map(str, self.choices)), value)
        if self.min is not None and value < self.min:
            return '%s must be >= %s, got %r' % (self.display, self.min, value)
        if self.max is not None and value > self.max:
            return '%s must be <= %s, got %r' % (self.display, self.max, value)
        if self.exclusive_min is not None and value <= self.exclusive_min:
            return '%s must be > %s, got %r' % (
                self.display, self.exclusive_min, value)
        if self.exclusive_max is not None and value >= self.exclusive_max:
            return '%s must be < %s, got %r' % (
                self.display, self.exclusive_max, value)
        return None

    def check_honored(self, stage, route):
        """Return a violation when `route` cannot act on this flag."""
        honored = self.honored_by.get(stage)
        if honored is None or route in honored:
            return None
        listed = 'nothing' if honored is ALL else ', '.join(sorted(honored))
        return ('%s is ignored by -%s %s (honored by: %s)'
                % (self.display, stage, route, listed))


def explicitly_set(argv, option_strings, explicit_keys=()):
    """True when the user actually asked for one of these options.

    Comparing against the argparse default is not equivalent: passing a value
    that happens to equal the default is still an explicit request, and the
    point is to tell the user their request was not honored.

    A setting can also arrive from --profile or a -config YAML file, which are
    merged into args_dict after argparse. Those keys are consulted too, since a
    config-supplied flag would otherwise bypass this check the same way it
    bypassed attention.
    """
    for token in argv:
        for option in option_strings:
            if token == option or token.startswith(option + '='):
                return True
    if not explicit_keys:
        return False
    return any(option.lstrip('-').replace('-', '_') in explicit_keys
               for option in option_strings)


RULES = []


def rule(description):
    """Register a cross-parameter consistency check.

    A rule receives the merged args_dict and returns a violation message, or
    None. These are the checks no single parameter can express: each value is
    individually legal and only their combination is wrong.
    """
    def decorate(func):
        func.description = description
        RULES.append(func)
        return func
    return decorate


def gsd_period_emits_frames(args):
    """Retained compatibility hook; frame emission is cumulative.

    A static comparison against either individual leg is incorrect because
    HOOMD dump periods are scheduled on the cumulative timestep. Runtime output
    validation, not this preflight layer, determines whether a trajectory
    actually received frames.
    """
    return None


@rule('the crossover-strain rule needs a usable reference geometry')
def strain_geometry_is_usable(args):
    if (args.get('cg_xo_strain_phi_scale') is None and
            args.get('cg_xo_strain_r0_scale') is None):
        return None                       # rule disabled, nothing is derived
    for key in ('cg_xo_strain_reference_bpt', 'cg_xo_strain_lattice_bpt',
                'cg_xo_strain_bin_deg'):
        value = args.get(key)
        if value is None or value <= 0:
            return ('--%s must be > 0 when the crossover-strain rule is on, '
                    'got %r' % (key.replace('_', '-'), value))
    return None


@rule('the neighbor-list capacity stride must remain uint4-aligned')
def nmax_cap_is_aligned(args):
    value = args.get('cgnmaxcap')
    if value in (None, 0):
        return None
    if value < 4 or value % 4:
        return ('--cgnmaxcap must be 0 or a multiple of 4 at least 4, got %r'
                % value)
    return None


@rule('the langevin-only protocol has no minimisation stage of its own')
def langevin_only_needs_coords(args):
    if (args.get('cg') == 'langevin' and not args.get('cg_init_coords')
            and not args.get('restartcg')):
        return ('-cg langevin requires --cg-init-coords <phase1.gsd>: it runs '
                'only the Langevin leg, so without a relaxed starting point it '
                'produces a meaningless result rather than an error')
    return None


@rule('--restartcg and --cg-init-coords describe different initial states')
def restart_and_init_coords_are_exclusive(args):
    if args.get('restartcg') and args.get('cg_init_coords'):
        return '--restartcg cannot be combined with --cg-init-coords'
    return None


@rule('an external CG initial state makes the RB result unreachable')
def external_cg_state_requires_rb_skip(args):
    if ((args.get('restartcg') or args.get('cg_init_coords'))
            and args.get('rb') != 'skip'):
        return '--restartcg/--cg-init-coords requires -rb skip'
    return None


@rule('predicted RB poses require fail-closed guard evidence')
def external_rb_pose_requires_guard(args):
    if args.get('rb') not in RB_ACTIVE:
        return None
    pose = args.get('rb_init_poses')
    guard = args.get('rb_init_guard')
    unguarded = args.get('allow_unguarded_rb_init')
    if pose and not guard and not unguarded:
        return ('--rb-init-poses requires --rb-init-guard; use '
                '--allow-unguarded-rb-init only for an explicit evaluation')
    if guard and not pose:
        return '--rb-init-guard requires --rb-init-poses'
    if guard and unguarded:
        return ('--rb-init-guard cannot be combined with '
                '--allow-unguarded-rb-init')
    if guard and args.get('rb') != 'auto':
        return '--rb-init-guard requires -rb auto'
    return None


@rule('--cgfast selects fast_minimize_protocol only')
def cgfast_requires_minimize(args):
    if args.get('cgfast') and args.get('cg') not in ('minimize', 'minimize-fast'):
        return '--cgfast requires -cg minimize'
    return None


@rule('a rescue requires both positive temperature and positive steps')
def rb_rescue_is_complete(args):
    has_temperature = (args.get('rbrescuekT') or 0) > 0
    has_steps = (args.get('rbrescuesteps') or 0) > 0
    if has_temperature != has_steps:
        return ('--rbrescuekT and --rbrescuesteps must either both be positive '
                'or both disable rescue')
    return None


@rule('far-ramp controls cannot request both a ramp and a skip')
def far_ramp_request_is_unambiguous(args):
    if args.get('cgskipfarramp') and args.get('cgfarrampsteps') is not None:
        return '--cgfarrampsteps cannot be combined with --cgskipfarramp'
    return None


@rule('a split far ramp requires the far-ramp stage')
def split_far_ramp_is_not_skipped(args):
    if args.get('cgskipfarramp') and args.get('cgsplitfarramp'):
        return '--cgsplitfarramp cannot be combined with --cgskipfarramp'
    return None


@rule('electrostatics ramp length is unused when the ramp is skipped')
def electrostatics_ramp_request_is_unambiguous(args):
    if args.get('cgskipelecramp') and args.get('cgelecrampfrac') is not None:
        return '--cgelecrampfrac cannot be combined with --cgskipelecramp'
    return None


@rule('cycling already owns the post-Langevin quench sequence')
def quench_and_cycle_are_exclusive(args):
    if args.get('cgquench') and args.get('cgcycle'):
        return ('-cgquench cannot be combined with -cgcycle; cycling performs '
                'its own FIRE quenches, so the standalone quench would be ignored')
    return None


@rule('the langevin-only route must execute a Langevin leg')
def langevin_only_needs_positive_steps(args):
    if args.get('cg') == 'langevin' and (args.get('cgfsteps') or 0) <= 0:
        return '-cg langevin requires -cgfsteps > 0'
    return None


@rule('an exponential temperature schedule requires positive endpoints')
def exponential_anneal_needs_positive_temperatures(args):
    if (args.get('cganneal') == 'exponential'
            and ((args.get('cgtemp') or 0) <= 0
                 or (args.get('cganneal_tmin') or 0) <= 0)):
        return ('-cganneal exponential requires -cgtemp > 0 and '
                '-cganneal-tmin > 0')
    return None



# Every argparse destination has a declaration. Bounds below are structural
# requirements (finite positive timesteps, non-negative counts, valid choices),
# not scientific admission thresholds.
RB_ACTIVE = frozenset(('single', 'multi', 'minimize', 'auto'))
CG_ACTIVE = frozenset(('single', 'multi', 'minimize', 'minimize-fast',
                       'short', 'langevin'))
CG_FIRE = frozenset(('single', 'multi', 'minimize', 'minimize-fast', 'short'))

SPECS = (
    # General I/O and execution.
    Spec('input', str, options=('-i', '--input')),
    Spec('output', str, options=('-o', '--output')),
    Spec('boxscale', float, exclusive_min=0, options=('-bs', '--boxscale')),
    Spec('gpu', int, min=0, options=('-gpu', '--gpu')),
    Spec('cpu', bool, options=('-cpu', '--cpu')),
    Spec('vmd', bool, options=('-vmd', '--vmd')),
    Spec('maxhours', float, exclusive_min=0, options=('-maxhours', '--maxhours')),
    Spec('verbose', int, min=0, options=('-verbose', '--verbose')),
    Spec('bodyfactor', float, exclusive_min=0,
         options=('-bodyfactor', '--bodyfactor')),
    Spec('latticefactor', float, exclusive_min=0,
         options=('-latticefactor', '--latticefactor')),
    Spec('config', str, options=('-config', '--config')),
    Spec('scaffold_sequence_file', str, options=('--scaffold-sequence',)),
    Spec('fullatom', bool, options=('-fullatom', '--fullatom')),
    Spec('noncircular', bool, options=('-noncircular', '--noncircular')),
    Spec('nosimulation', bool, options=('-nosim', '--nosimulation')),
    Spec('no_liborigami', bool, options=('--no-liborigami',)),
    Spec('seed', int, options=('-seed', '--seed')),
    Spec('lightlogs', bool, options=('-lightlogs', '--lightlogs')),
    Spec('profile', str,
         choices=('consumer-gpu', 'a100', 'cpu-safe', 'large-structure'),
         options=('-profile', '--profile')),

    # Rigid-body protocol.
    Spec('rbljscale', float, exclusive_min=0,
         honored_by={'rb': RB_ACTIVE}, options=('-rbljs', '--rbljscale')),
    Spec('rbljbuffer', float, min=0, honored_by={'rb': RB_ACTIVE},
         options=('-rbljb', '--rbljbuffer')),
    Spec('rb', str, choices=('multi', 'minimize', 'single', 'skip', 'auto'),
         options=('-rb', '--rb')),
    Spec('rbparams', str, honored_by={'rb': RB_ACTIVE},
         options=('-rbparams', '--rbparams')),
    Spec('rbcutoff', float, min=0,
         honored_by={'rb': {'multi', 'minimize', 'auto'}},
         options=('-rbcutoff', '--rbcutoff')),
    Spec('rbnitr', int, min=0,
         honored_by={'rb': {'multi', 'minimize', 'auto'}},
         options=('-rbnitr', '--rbnitr')),
    Spec('rbnsteps', int, min=0, honored_by={'rb': RB_ACTIVE},
         options=('-rbnsteps', '--rbnsteps')),
    Spec('rbfsteps', int, min=0, honored_by={'rb': RB_ACTIVE},
         options=('-rbfsteps', '--rbfsteps')),
    Spec('rbport', int, min=1, max=65535, honored_by={'rb': RB_ACTIVE},
         options=('-rbport', '--rbport')),
    Spec('skiprbfinal', bool, honored_by={'rb': RB_ACTIVE},
         options=('-skiprbfinal', '--skiprbfinal')),
    Spec('rblangevinkT', float, min=0,
         honored_by={'rb': {'single', 'multi', 'auto'}},
         options=('-rblangevinkT', '--rblangevinkT')),
    Spec('rblangevindt', float, exclusive_min=0,
         honored_by={'rb': {'single', 'multi', 'auto'}},
         options=('-rblangevindt', '--rblangevindt')),
    Spec('rbspherewallmult', float, exclusive_min=0,
         honored_by={'rb': {'multi', 'minimize', 'auto'}},
         options=('-rbspherewallmult', '--rbspherewallmult')),
    Spec('rbrescuekT', float, min=0,
         honored_by={'rb': {'minimize', 'auto'}},
         options=('-rbrescuekT', '--rbrescuekT')),
    Spec('rbrescuesteps', int, min=0,
         honored_by={'rb': {'minimize', 'auto'}},
         options=('-rbrescuesteps', '--rbrescuesteps')),
    Spec('rbrescuedt', float, exclusive_min=0,
         honored_by={'rb': {'minimize', 'auto'}},
         options=('-rbrescuedt', '--rbrescuedt')),
    Spec('rb_inertia', str, choices=('unit', 'principal'),
         honored_by={'rb': RB_ACTIVE}, options=('--rb-inertia',)),
    Spec('rb_fire_max_displacement', float, exclusive_min=0,
         honored_by={'rb': RB_ACTIVE},
         options=('--rb-fire-max-displacement',)),
    Spec('rb_init_poses', str, honored_by={'rb': RB_ACTIVE},
         options=('--rb-init-poses',)),
    Spec('rb_init_guard', str, honored_by={'rb': RB_ACTIVE},
         options=('--rb-init-guard',)),
    Spec('allow_unguarded_rb_init', bool, honored_by={'rb': RB_ACTIVE},
         options=('--allow-unguarded-rb-init',)),

    # CG routing and core dynamics.
    Spec('cgljscale', float, exclusive_min=0, honored_by={'cg': CG_ACTIVE},
         options=('-cgljs', '--cgljscale')),
    Spec('cgljbuffer', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('-cgljb', '--cgljbuffer')),
    Spec('cg', str,
         choices=('single', 'multi', 'minimize', 'short', 'skip', 'langevin'),
         options=('-cg', '--cg')),
    Spec('cg_route_policy', str, choices=('legacy', 'exact'),
         options=('--cg-route-policy',)),
    Spec('cgparams', str, honored_by={'cg': CG_ACTIVE},
         options=('-cgparams', '--cgparams')),
    Spec('cgnitr', int, min=0,
         honored_by={'cg': {'single', 'multi', 'minimize'}},
         options=('-cgnitr', '--cgnitr')),
    Spec('cgnsteps', int, min=0, honored_by={'cg': CG_FIRE},
         options=('-cgnsteps', '--cgnsteps')),
    Spec('cgfsteps', int, min=0, honored_by={'cg': CG_ACTIVE},
         options=('-cgfsteps', '--cgfsteps')),
    Spec('cgport', int, min=1, max=65535, honored_by={'cg': CG_ACTIVE},
         options=('-cgport', '--cgport')),
    Spec('cgtemp', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('-cgtemp', '--cgtemp')),
    Spec('cgftol', float, exclusive_min=0, honored_by={'cg': CG_ACTIVE},
         options=('-cgftol', '--cgftol')),
    Spec('cgfire_etol', float, exclusive_min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cgfire-etol',)),
    Spec('cg_unit_steps', int, min=1, honored_by={'cg': CG_ACTIVE},
         options=('--cg-unit-steps',)),
    Spec('cg_fire_criteria_period', int, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cg-fire-criteria-period',)),
    Spec('cgdistcutoff', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('-cgdistcutoff', '--cgdistcutoff')),
    Spec('cg_extreme_backbone_cutoff', float, exclusive_min=0,
         honored_by={'cg': CG_ACTIVE},
         options=('--cg-extreme-backbone-cutoff',)),
    Spec('cg_extreme_backbone_policy', str,
         choices=('attempt', 'omit', 'error'), honored_by={'cg': CG_ACTIVE},
         options=('--cg-extreme-backbone-policy',)),
    Spec('cgrbuff', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('-cgrbuff', '--cgrbuff')),
    Spec('cgcheck', int, min=1, honored_by={'cg': CG_ACTIVE},
         options=('-cgcheck', '--cgcheck')),
    Spec('cgnmaxcap', int, min=0, honored_by={'cg': CG_ACTIVE},
         options=('-cgnmaxcap', '--cgnmaxcap')),
    Spec('cg_gsd_period', int, exclusive_min=0,
         honored_by={'cg': CG_ACTIVE},
         options=('-cg-gsd-period', '--cg-gsd-period', '--cg_gsd_period')),
    Spec('cgdt', float, exclusive_min=0, honored_by={'cg': CG_FIRE},
         options=('--cgdt',)),
    Spec('cglangevindt', float, exclusive_min=0,
         honored_by={'cg': CG_ACTIVE}, options=('--cglangevindt',)),
    Spec('cg_langevin_gamma_scale', float, exclusive_min=0,
         honored_by={'cg': CG_ACTIVE},
         options=('--cg-langevin-gamma-scale',)),

    # Terminal dynamics and monitoring.
    Spec('cg_converge_log', bool, honored_by={'cg': CG_ACTIVE},
         options=('--cg-converge-log',)),
    Spec('cg_converge_stop', bool, honored_by={'cg': CG_ACTIVE},
         options=('--cg-converge-stop',)),
    Spec('cg_energy_trace', bool, honored_by={'cg': CG_ACTIVE},
         options=('--cg-energy-trace',)),
    Spec('cg_converge_check_period', int, min=1,
         honored_by={'cg': CG_ACTIVE}, options=('--cg-converge-check-period',)),
    Spec('cg_converge_window', int, min=1, honored_by={'cg': CG_ACTIVE},
         options=('--cg-converge-window',)),
    Spec('cg_converge_min_rel', float, min=0, max=1,
         honored_by={'cg': CG_ACTIVE}, options=('--cg-converge-min-rel',)),
    Spec('cg_converge_patience', int, min=1, honored_by={'cg': CG_ACTIVE},
         options=('--cg-converge-patience',)),
    Spec('cg_converge_rule', str,
         choices=('raw', 'aligned_block', 'aligned_block_energy'),
         honored_by={'cg': CG_ACTIVE}, options=('--cg-converge-rule',)),
    Spec('cg_converge_block_frames', int, min=2,
         honored_by={'cg': CG_ACTIVE}, options=('--cg-converge-block-frames',)),
    Spec('cg_converge_min_steps', int, min=0,
         honored_by={'cg': CG_ACTIVE}, options=('--cg-converge-min-steps',)),
    Spec('cg_converge_z_threshold', float, exclusive_min=0,
         honored_by={'cg': CG_ACTIVE}, options=('--cg-converge-z-threshold',)),
    Spec('cg_converge_energy_z_threshold', float, exclusive_min=0,
         honored_by={'cg': CG_ACTIVE},
         options=('--cg-converge-energy-z-threshold',)),
    Spec('cgprofile', bool, honored_by={'cg': CG_ACTIVE},
         options=('-cgprofile', '--cgprofile')),
    Spec('cg_legacy_rng', bool, honored_by={'cg': CG_ACTIVE},
         options=('--cg-legacy-rng',)),
    Spec('cg_native_snapshot_precision', bool,
         honored_by={'cg': CG_ACTIVE},
         options=('--cg-native-snapshot-precision',)),
    Spec('cgquench', bool, honored_by={'cg': CG_ACTIVE},
         options=('-cgquench', '--cgquench')),
    Spec('cganneal', str, choices=('linear', 'exponential', 'stepwise'),
         honored_by={'cg': CG_ACTIVE}, options=('-cganneal', '--cganneal')),
    Spec('cganneal_tmin', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('-cganneal-tmin', '--cganneal_tmin')),
    Spec('cgselect', int, min=0, honored_by={'cg': CG_ACTIVE},
         options=('-cgselect', '--cgselect')),
    Spec('cgcycle', str, choices=('greedy', 'anneal', 'multitemp', 'metropolis'),
         honored_by={'cg': CG_ACTIVE}, options=('-cgcycle', '--cgcycle')),
    Spec('cgcycle_n', int, min=1, honored_by={'cg': CG_ACTIVE},
         options=('-cgcycle-n', '--cgcycle_n')),
    Spec('cgcycle_steps', int, min=1, honored_by={'cg': CG_ACTIVE},
         options=('-cgcycle-steps', '--cgcycle_steps')),
    Spec('cgcycle_kthigh', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('-cgcycle-kthigh', '--cgcycle_kthigh')),
    Spec('cgcycle_decay', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('-cgcycle-decay', '--cgcycle_decay')),

    # Minimize structure controls.
    Spec('cgskipdihedstaging', bool, honored_by={'cg': {'minimize'}},
         options=('--cgskipdihedstaging',)),
    Spec('cgskipfarramp', bool, honored_by={'cg': {'minimize'}},
         options=('--cgskipfarramp',)),
    Spec('cgskipelecramp', bool, honored_by={'cg': {'minimize'}},
         options=('--cgskipelecramp',)),
    Spec('cgfarrampsteps', int, min=1, honored_by={'cg': {'minimize'}},
         options=('--cgfarrampsteps',)),
    Spec('cgsplitfarramp', bool, honored_by={'cg': {'minimize'}},
         options=('--cgsplitfarramp',)),
    Spec('cg_final_force_steps', int, min=1,
         honored_by={'cg': {'minimize'}},
         options=('--cg-final-force-steps',)),
    Spec('cgelecrampfrac', float, min=0, max=1,
         honored_by={'cg': {'minimize'}}, options=('--cgelecrampfrac',)),
    Spec('cgfast', bool, honored_by={'cg': {'minimize-fast'}},
         options=('--cgfast',)),
    Spec('cg_force_lj_ramp', bool, honored_by={'cg': {'minimize'}},
         options=('--cg-force-lj-ramp',)),
    Spec('cg_historical_rmsd_exit_nm', float, exclusive_min=0,
         honored_by={'cg': {'minimize'}},
         options=('--cg-historical-rmsd-exit-nm',)),

    # FIRE implementation knobs and particle masses.
    Spec('cgfire_alpha_start', float, min=0, max=1,
         honored_by={'cg': CG_ACTIVE}, options=('--cgfire-alpha-start',)),
    Spec('cgfire_nmin', int, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cgfire-nmin',)),
    Spec('cgfire_finc', float, exclusive_min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cgfire-finc',)),
    Spec('cgfire_fdec', float, exclusive_min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cgfire-fdec',)),
    Spec('cgfire_falpha', float, exclusive_min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cgfire-falpha',)),
    Spec('cgfire_wtol', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cgfire-wtol',)),
    Spec('cgfire_min_steps', int, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cgfire-min-steps',)),
    Spec('cgfire_half_step_back', bool, honored_by={'cg': CG_ACTIVE},
         options=('--cgfire-half-step-back',)),
    Spec('cgfire_n_delay', int, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cgfire-n-delay',)),
    Spec('cgfire_dt_min', float, exclusive_min=0,
         honored_by={'cg': CG_ACTIVE}, options=('--cgfire-dt-min',)),
    Spec('cgmass_P', float, exclusive_min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cgmass-P',)),
    Spec('cgmass_B', float, exclusive_min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cgmass-B',)),

    # Initial state and force-field resolution.
    Spec('cg_init_coords', str, honored_by={'cg': CG_ACTIVE},
         options=('--cg-init-coords',)),
    Spec('restartcg', bool, honored_by={'cg': CG_ACTIVE},
         options=('-restartcg', '--restartcg')),
    Spec('saverestart', bool, options=('-saverestart', '--saverestart')),
    Spec('nickfactor', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('-nickfactor', '--nickfactor')),
    Spec('cg_nick_axis_k', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cg-nick-axis-k',)),
    Spec('cg_nick_bbp_k', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cg-nick-bbp-k',)),
    Spec('cg_nick_twist_k', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cg-nick-twist-k',)),
    Spec('nodihedral', bool, honored_by={'cg': CG_ACTIVE},
         options=('-nodihedral', '--nodihedral')),
    Spec('cgdihedralform', str,
         choices=('legacy-cosine-deg', 'harmonic-rad', 'harmonic-rad-wrapped'),
         honored_by={'cg': CG_ACTIVE}, options=('--cgdihedralform',)),
    Spec('cg_xo_dihedral_form', str,
         choices=('inherit', 'softcap-cos', 'softcap-gauss'),
         honored_by={'cg': CG_ACTIVE}, options=('--cg-xo-dihedral-form',)),
    Spec('cg_xo_strain_phi_scale', float, honored_by={'cg': CG_ACTIVE},
         options=('--cg-xo-strain-phi-scale',)),
    Spec('cg_xo_indel_phi_scale', float, honored_by={'cg': CG_ACTIVE},
         options=('--cg-xo-indel-phi-scale',)),
    Spec('cg_xo_del_phi_scale', float, honored_by={'cg': CG_ACTIVE},
         options=('--cg-xo-del-phi-scale',)),
    Spec('cg_xo_ins_phi_scale', float, honored_by={'cg': CG_ACTIVE},
         options=('--cg-xo-ins-phi-scale',)),
    Spec('cg_xo_indel_k', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cg-xo-indel-k',)),
    Spec('cg_xo_indel_conserve_bg', bool, honored_by={'cg': CG_ACTIVE},
         options=('--cg-xo-indel-conserve-bg',)),
    Spec('cg_xo_indel_deadband_deg', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cg-xo-indel-deadband-deg',)),
    Spec('cg_xo_single_k_factor', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cg-xo-single-k-factor',)),
    Spec('cg_xo_single_strain_factor', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cg-xo-single-strain-factor',)),
    Spec('cg_xo_nick_span_factor', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cg-xo-nick-span-factor',)),
    Spec('cg_xo_strain_norm_bp', float, exclusive_min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cg-xo-strain-norm-bp',)),
    Spec('cg_xo_strain_combine', str, choices=('mean', 'max-abs', 'sum'),
         honored_by={'cg': CG_ACTIVE}, options=('--cg-xo-strain-combine',)),
    Spec('cg_pb_diag_step', int, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cg-pb-diag-step',)),
    Spec('cg_pb_diag_zone', str, choices=('all', 'indel', 'strained'),
         honored_by={'cg': CG_ACTIVE}, options=('--cg-pb-diag-zone',)),
    Spec('cg_pb_strained_k', float, min=0, honored_by={'cg': CG_ACTIVE},
         options=('--cg-pb-strained-k',)),
    Spec('cg_xo_strain_r0_scale', float, honored_by={'cg': CG_ACTIVE},
         options=('--cg-xo-strain-r0-scale',)),
    Spec('cg_xo_strain_reference_bpt', float, exclusive_min=0,
         honored_by={'cg': CG_ACTIVE}, options=('--cg-xo-strain-reference-bpt',)),
    Spec('cg_xo_strain_lattice_bpt', float, exclusive_min=0,
         honored_by={'cg': CG_ACTIVE}, options=('--cg-xo-strain-lattice-bpt',)),
    Spec('cg_xo_strain_bin_deg', float, exclusive_min=0,
         honored_by={'cg': CG_ACTIVE}, options=('--cg-xo-strain-bin-deg',)),
    Spec('cg_xo_strain_max_types', int, min=1,
         honored_by={'cg': CG_ACTIVE}, options=('--cg-xo-strain-max-types',)),
    Spec('cg_xo_strain_allow_unmapped', bool, honored_by={'cg': CG_ACTIVE},
         options=('--cg-xo-strain-allow-unmapped',)),

    # Geometry selection.
    Spec('dna_a', float, exclusive_min=0, honored_by={'cg': CG_ACTIVE},
         options=('--dna-a',)),
    Spec('dna_r', float, exclusive_min=0, honored_by={'cg': CG_ACTIVE},
         options=('--dna-r',)),
    Spec('dna_gamma', float, exclusive_min=0, honored_by={'cg': CG_ACTIVE},
         options=('--dna-gamma',)),
    Spec('extreme_insertion_threshold', int, min=1,
         options=('--extreme-insertion-threshold',)),
    Spec('extreme_insertion_policy', str,
         choices=('route-ssdna', 'omit-unpaired'),
         options=('--extreme-insertion-policy',)),
    Spec('insertion_gap_max', int, min=0,
         options=('--insertion-gap-max',)),
    Spec('long_insertion_layout', str,
         choices=('loop', 'axis', 'error'),
         options=('--long-insertion-layout',)),
    Spec('lattice', str, choices=('auto', 'square', 'honeycomb'),
         honored_by={'cg': CG_ACTIVE}, options=('--lattice',)),
    Spec('lattice_spacing', str, choices=('auto', 'square', 'honeycomb'),
         honored_by={'cg': CG_ACTIVE}, options=('--lattice-spacing',)),
    Spec('lattice_crossover_angles', str,
         choices=('auto', 'square', 'honeycomb'), honored_by={'cg': CG_ACTIVE},
         options=('--lattice-crossover-angles',)),
)

HONORED_NOTE = 'a flag the selected protocol cannot act on is a silent no-op'


_SPECS_BY_NAME = {spec.name: spec for spec in SPECS}


def _conditional_noop_problems(args, argv, explicit_keys):
    """Return explicit controls whose enabling feature is inactive."""
    problems = []

    def requested(name):
        spec = _SPECS_BY_NAME[name]
        from_cli = explicitly_set(argv, spec.options)
        if spec.kind is bool and not args.get(name) and not from_cli:
            return False
        return (from_cli
                or explicitly_set((), spec.options, explicit_keys))

    def reject(name, requirement):
        problems.append(
            '%s is ignored unless %s\n      %s'
            % (_SPECS_BY_NAME[name].display, requirement, HONORED_NOTE))

    final_steps = args.get('cgfsteps') or 0
    terminal_controls = []
    if args.get('cganneal') is not None and requested('cganneal'):
        terminal_controls.append('cganneal')
    if args.get('cganneal') is not None and requested('cganneal_tmin'):
        terminal_controls.append('cganneal_tmin')
    if args.get('cgquench') and requested('cgquench'):
        terminal_controls.append('cgquench')
    if (args.get('cgselect') or 0) > 0 and requested('cgselect'):
        terminal_controls.append('cgselect')
    if args.get('cgcycle') is not None and requested('cgcycle'):
        terminal_controls.append('cgcycle')
    if args.get('cgcycle') is not None:
        for name in ('cgcycle_n', 'cgcycle_steps',
                     'cgcycle_kthigh', 'cgcycle_decay'):
            if requested(name):
                terminal_controls.append(name)
    for name in ('cg_converge_log', 'cg_converge_stop', 'cg_energy_trace'):
        if args.get(name) and requested(name):
            terminal_controls.append(name)
    if (args.get('cg_converge_log') or args.get('cg_converge_stop')
            or args.get('cg_energy_trace')):
        for name in ('cg_converge_check_period', 'cg_converge_window',
                     'cg_converge_min_rel', 'cg_converge_patience',
                     'cg_converge_rule', 'cg_converge_block_frames',
                     'cg_converge_min_steps', 'cg_converge_z_threshold',
                     'cg_converge_energy_z_threshold'):
            if requested(name):
                terminal_controls.append(name)
    if requested('cgtemp'):
        terminal_controls.append('cgtemp')
    if requested('cg_langevin_gamma_scale'):
        terminal_controls.append('cg_langevin_gamma_scale')
    if final_steps <= 0:
        for name in terminal_controls:
            reject(name, '-cgfsteps is positive')

    if requested('cganneal_tmin') and not args.get('cganneal'):
        reject('cganneal_tmin', '-cganneal is enabled')

    if not args.get('cgcycle'):
        for name in ('cgcycle_n', 'cgcycle_steps',
                     'cgcycle_kthigh', 'cgcycle_decay'):
            if requested(name):
                reject(name, '-cgcycle is enabled')
    elif args.get('cgcycle') not in ('anneal', 'multitemp'):
        for name in ('cgcycle_kthigh', 'cgcycle_decay'):
            if requested(name):
                reject(name, '-cgcycle is anneal or multitemp')
    elif (args.get('cgcycle') == 'anneal'
          and ((args.get('cgcycle_kthigh') or 0) <= 0
               or (args.get('cgcycle_decay') or 0) <= 0)):
        problems.append(
            '-cgcycle anneal requires -cgcycle-kthigh > 0 and '
            '-cgcycle-decay > 0')

    convergence_on = (args.get('cg_converge_log')
                      or args.get('cg_converge_stop')
                      or args.get('cg_energy_trace'))
    if not convergence_on:
        for name in ('cg_converge_check_period', 'cg_converge_window',
                     'cg_converge_min_rel', 'cg_converge_patience',
                     'cg_converge_rule', 'cg_converge_block_frames',
                     'cg_converge_min_steps', 'cg_converge_z_threshold',
                     'cg_converge_energy_z_threshold'):
            if requested(name):
                reject(name, '--cg-converge-log or --cg-converge-stop is enabled')
    else:
        converge_rule = args.get('cg_converge_rule', 'raw')
        block_rule = converge_rule in ('aligned_block', 'aligned_block_energy')
        if not block_rule:
            for name in ('cg_converge_block_frames', 'cg_converge_min_steps',
                         'cg_converge_z_threshold',
                         'cg_converge_energy_z_threshold'):
                if requested(name):
                    reject(name, '--cg-converge-rule selects an aligned-block rule')
        elif (converge_rule == 'aligned_block'
              and requested('cg_converge_energy_z_threshold')):
            reject('cg_converge_energy_z_threshold',
                   '--cg-converge-rule aligned_block_energy is selected')
        elif converge_rule == 'aligned_block_energy':
            if not args.get('cg_energy_trace'):
                problems.append(
                    '--cg-converge-rule aligned_block_energy requires '
                    '--cg-energy-trace')
            if args.get('cg_converge_energy_z_threshold') is None:
                problems.append(
                    '--cg-converge-rule aligned_block_energy requires '
                    '--cg-converge-energy-z-threshold > 0')
        if not args.get('cg_converge_stop'):
            # These tune only the early-stop decision. Check period, window,
            # rule, and block definitions also shape log-only diagnostics.
            for name in ('cg_converge_min_rel', 'cg_converge_patience'):
                if requested(name):
                    reject(name, '--cg-converge-stop is enabled')

    has_langevin = final_steps > 0 or (
        args.get('cg') == 'multi' and (args.get('cgnsteps') or 0) > 0)
    if not has_langevin:
        for name in ('cglangevindt', 'cg_langevin_gamma_scale',
                     'cgprofile', 'cg_legacy_rng',
                     'cg_energy_trace'):
            if requested(name) and (
                    name not in ('cgprofile', 'cg_legacy_rng',
                                 'cg_energy_trace')
                    or args.get(name)):
                reject(name, 'the selected route executes Langevin steps')

    has_post_fire = (args.get('cgquench')
                     or (args.get('cgselect') or 0) > 0
                     or bool(args.get('cgcycle')))
    if args.get('cg') == 'langevin' and not has_post_fire:
        for name in ('cgftol', 'cgfire_alpha_start', 'cgfire_nmin',
                     'cgfire_finc', 'cgfire_fdec', 'cgfire_falpha',
                     'cgfire_wtol', 'cgfire_etol', 'cg_unit_steps',
                     'cg_fire_criteria_period',
                     'cg_historical_rmsd_exit_nm', 'cgfire_min_steps',
                     'cgfire_half_step_back', 'cgfire_n_delay',
                     'cgfire_dt_min'):
            if requested(name) and (not isinstance(args.get(name), bool)
                                    or args.get(name)):
                reject(name, '-cgquench, -cgselect, or -cgcycle enables FIRE')

    if args.get('rb_inertia') == 'principal' and args.get('rb_init_poses'):
        problems.append(
            '--rb-inertia principal cannot be combined with --rb-init-poses: '
            'saved poses are expressed in the unit-inertia body frame')

    rescue_on = ((args.get('rbrescuekT') or 0) > 0
                 and (args.get('rbrescuesteps') or 0) > 0)
    if requested('rbrescuedt') and not rescue_on:
        reject('rbrescuedt', 'RB rescue temperature and steps are positive')
    if rescue_on and (args.get('rbnitr') or 0) <= 0:
        problems.append('RB rescue requires -rbnitr > 0')

    if (requested('rbcutoff') and args.get('rb') in ('multi', 'minimize', 'auto')
            and (args.get('rbnitr') or 0) <= 0):
        reject('rbcutoff', '-rbnitr is positive')

    if (args.get('skiprbfinal') and (args.get('rbfsteps') or 0) > 0
            and requested('rbfsteps')):
        reject('rbfsteps', '--skiprbfinal is disabled')

    if (args.get('rb') in ('single', 'auto')
            and (args.get('skiprbfinal')
                 or (args.get('rbfsteps') or 0) <= 0)):
        for name in ('rblangevinkT', 'rblangevindt'):
            if requested(name):
                reject(name, 'the RB final Langevin leg is enabled')

    if (args.get('rb') == 'multi'
            and (args.get('rbnsteps') or 0) <= 0
            and ((args.get('rbfsteps') or 0) <= 0
                 or args.get('skiprbfinal'))
            and requested('rblangevinkT')):
        reject('rblangevinkT', 'the RB multi route executes Langevin steps')

    if (args.get('cg_xo_strain_phi_scale') is None and
            args.get('cg_xo_strain_r0_scale') is None):
        for name in ('cg_xo_strain_reference_bpt',
                     'cg_xo_strain_lattice_bpt', 'cg_xo_strain_bin_deg',
                     'cg_xo_strain_max_types', 'cg_xo_strain_allow_unmapped'):
            if requested(name) and (not isinstance(args.get(name), bool)
                                    or args.get(name)):
                reject(name, '--cg-xo-strain-phi-scale or '
                       '--cg-xo-strain-r0-scale is supplied')

    if args.get('nodihedral') and args.get('cg_nick_twist_k') is not None:
        problems.append(
            '--cg-nick-twist-k conflicts with --nodihedral, which sets every '
            'backbone and nick dihedral coefficient to zero')

    if (args.get('nodihedral')
            and args.get('cg_xo_dihedral_form') != 'inherit'
            and requested('cgdihedralform')):
        reject(
            'cgdihedralform',
            '--nodihedral is disabled or --cg-xo-dihedral-form is inherit')

    requested_cg = args.get('cg_requested_protocol', args.get('cg'))
    if requested('cg_route_policy') and requested_cg not in ('multi', 'minimize'):
        reject('cg_route_policy', 'the requested CG route is multi or minimize')

    requested_rb = args.get('rb_requested_protocol', args.get('rb'))
    if (args.get('rb_single_body_auto_skip') and requested('rb')
            and requested_rb not in ('auto', 'skip')):
        problems.append(
            '%s resolves to -rb skip for a one-rigid-body design; use -rb auto '
            'to request that resolution explicitly rather than recording a '
            'concrete protocol that will not run\n      %s'
            % (_SPECS_BY_NAME['rb'].display, HONORED_NOTE))

    if requested('rbport') and not args.get('vmd'):
        reject('rbport', '-vmd is enabled')
    if requested('cgport') and not args.get('vmd'):
        reject('cgport', '-vmd is enabled')
    if (args.get('vmd') and requested('vmd')
            and args.get('rb') == 'skip' and args.get('cg') == 'skip'):
        reject('vmd', 'at least one simulation stage is enabled')

    if (args.get('saverestart') and requested('saverestart')
            and args.get('rb') == 'skip' and args.get('cg') == 'skip'):
        reject('saverestart', 'at least one simulation stage is enabled')

    if args.get('cpu') and requested('gpu'):
        reject('gpu', '-cpu is disabled')

    return problems


def _selected_routes(args):
    """Resolved route per stage.

    --cgfast selects fast_minimize_protocol, which accepts none of the
    staging/ramp controls, so it is a distinct route for honored-by purposes.
    """
    rb = args.get('rb')
    # A one-body ``-rb auto`` request resolves to the historical skip fast
    # path only after the input topology is known.  Route controls such as
    # --rbljbuffer are still valid parts of the auto request: they would be
    # honored for any input on which auto executes an RB protocol.  Do not
    # reinterpret them as explicit no-ops merely because this input resolved
    # to skip.
    if (args.get('rb_single_body_auto_skip')
            and args.get('rb_requested_protocol') == 'auto'):
        rb = 'auto'

    cg = args.get('cg')
    if cg == 'minimize' and args.get('cgfast'):
        cg = 'minimize-fast'
    return {'rb': rb, 'cg': cg}


def collect_problems(args, argv, explicit_keys=()):
    """Every violation in this configuration, as human-readable messages."""
    problems = []
    routes = _selected_routes(args)

    # Validate scalar domains first. Cross-parameter rules intentionally use
    # ordinary arithmetic and membership tests; running them on a malformed
    # YAML value (for example ``cgfsteps: many`` or ``cg: []``) would turn a
    # useful pre-flight refusal into an unrelated TypeError.
    for spec in SPECS:
        if spec.name in args:
            violation = spec.check(args[spec.name])
            if violation:
                problems.append(violation)

    if problems:
        return problems

    for spec in SPECS:
        for stage, route in routes.items():
            if route is None:
                continue
            argv_explicit = explicitly_set(argv, spec.options)
            # A false store_true value from YAML means the feature is off; it
            # is not an explicit request for an unsupported protocol action.
            if (spec.kind is bool and not args.get(spec.name)
                    and not argv_explicit):
                continue
            if not (argv_explicit
                    or explicitly_set((), spec.options, explicit_keys)):
                continue
            violation = spec.check_honored(stage, route)
            if violation:
                problems.append('%s\n      %s' % (violation, HONORED_NOTE))

    for func in RULES:
        violation = func(args)
        if violation:
            problems.append('%s\n      %s' % (violation, func.description))
    problems.extend(_conditional_noop_problems(args, argv, explicit_keys))
    return problems


def validate_parameters(args, argv, explicit_keys=()):
    """Refuse the run when any parameter problem is present.

    Reports every problem at once: first-fail reporting turns one bad
    configuration into several sequential twenty-minute discoveries.
    """
    problems = collect_problems(args, argv, explicit_keys)
    if not problems:
        return None
    sys.exit('Refusing to run: %d parameter problem%s.\n\n  %s\n\n'
             'Nothing was simulated.'
             % (len(problems), '' if len(problems) == 1 else 's',
                '\n  '.join(problems)))
