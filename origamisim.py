#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Date    : 2017-12-09 13:25:51
# @Author  : Tural Aksel (turalaksel@gmail.com)
# @Link    : http://example.org
# @Version : $Id$

import argparse
import atexit
import json
import os
import sys
import time
import cadnano
from cadnano.document import Document

from origamisimulations.cg.route_policy import CG_ROUTE_POLICIES, resolve_cg_route
from origamisimulations.cg import release_defaults
from origamisimulations.rb.protocols.initialization import (
    apply_initial_pose_guard_route, load_initial_pose_guard,
)
from origamisimulations.protocol_utils import (
    merge_parameter_sources, rb_langevin_settings,
    should_retry_cuda_oom, validate_cg_parameter_conflicts,
)
from origamisimulations.run_status import (
    fail_running_run, file_sha256, source_identity, write_run_status,
    write_runtime_failure_status,
)
from origamisimulations.validation import explicitly_set, validate_parameters
from origamisimulations.input_validation import (
    CadnanoInputError, UnsupportedCadnanoDesignError,
    describe_same_helix_links, find_same_helix_links,
    validate_cadnano_input,
)
import origamitools.misctools as misctools

from origamimodels.origami import Origami, describe_insertion_sites

# ---- liborigami (C topology fast path) ---------------------------------------
# When liborigami.so is available, the C library is used for a side-by-side
# benchmark of the topology+sim_prep phase. The Python pipeline still owns
# the simulation state — this only times the C path and sanity-checks shape.
# Disable with --no-liborigami.
_USE_LIBORIGAMI = False
_liborigami_build_uc3b = None
_liborigami_build_rb = None
_LIBORIGAMI_DISABLED_AT_STARTUP = '--no-liborigami' in sys.argv[1:]
if not _LIBORIGAMI_DISABLED_AT_STARTUP:
    try:
        _liborigami_bindings = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            'liborigami', 'bindings')
        if os.path.exists(os.path.join(_liborigami_bindings, 'origami_ctypes.py')):
            sys.path.insert(0, _liborigami_bindings)
            from origami_ctypes import build_uc3b as _liborigami_build_uc3b
            from origami_ctypes import build_rb as _liborigami_build_rb
            _USE_LIBORIGAMI = True
    except (ImportError, OSError) as _liborigami_err:
        print(
            f"[liborigami] disabled (failed to load: {_liborigami_err})",
            file=sys.stderr,
        )


def detect_lattice_type(json_path):
    """Detect lattice type from cadnano JSON file.

    Uses cadnano2.5 v2decode.py logic:
      num_bases % 32 == 0 -> square
      num_bases % 21 == 0 -> honeycomb
    """
    with open(json_path) as f:
        obj = json.load(f)
    vstrands = obj.get("vstrands", [])
    if not vstrands:
        return "unknown"
    first = vstrands[0]
    if "scaf" in first:
        num_bases = len(first["scaf"])
    elif "fwd_ss" in first and "rev_ss" in first:
        num_bases = len(first["fwd_ss"])
    else:
        return "unknown"
    if num_bases % 32 == 0:
        return "square"
    elif num_bases % 21 == 0:
        return "honeycomb"
    return "unknown"


def _format_optional_metric(metrics, key):
    """Format one numeric metric without masking the primary gate outcome."""
    value = metrics.get(key)
    try:
        return '%.3f' % float(value)
    except (TypeError, ValueError):
        return 'n/a'


def _apply_cg_converge_settings(sim, args_dict):
    """Copy the convergence-monitor knobs onto a UC3B simulation object.

    Kept in one place so both the primary and restart UC3B configuration blocks
    stay in sync. All default off/inert (see the argparse defaults), so a run
    that does not pass any --cg-converge flag behaves exactly as before.
    --cg-converge-stop and --cg-energy-trace imply logging.
    """
    sim.cg_converge_log = bool(
        args_dict.get('cg_converge_log')
        or args_dict.get('cg_converge_stop')
        or args_dict.get('cg_energy_trace'))
    sim.cg_converge_stop = bool(args_dict.get('cg_converge_stop'))
    sim.cg_energy_trace = bool(args_dict.get('cg_energy_trace'))
    sim.cg_converge_check_period = int(args_dict.get('cg_converge_check_period', 50000))
    sim.cg_converge_window = int(args_dict.get('cg_converge_window', 4))
    sim.cg_converge_min_rel = float(args_dict.get('cg_converge_min_rel', 0.05))
    sim.cg_converge_patience = int(args_dict.get('cg_converge_patience', 3))
    sim.cg_converge_rule = str(args_dict.get('cg_converge_rule', 'raw'))
    sim.cg_converge_block_frames = int(
        args_dict.get('cg_converge_block_frames', 20))
    sim.cg_converge_min_steps = int(
        args_dict.get('cg_converge_min_steps', 400000))
    sim.cg_converge_z_threshold = float(
        args_dict.get('cg_converge_z_threshold', 8.0))
    sim.cg_converge_energy_z_threshold = args_dict.get(
        'cg_converge_energy_z_threshold')


def _apply_xo_strain_settings(sim, args_dict):
    """Attach the crossover-strain configuration to a fresh UC3B simulation.

    Must run after prepare_UC3B_particles() (which creates the object) and
    before prepare_UC3B_harmonic_dihedrals() (which reads it).
    """
    sim.xo_strain_phi_scale = args_dict['cg_xo_strain_phi_scale']
    sim.xo_indel_phi_scale = args_dict.get('cg_xo_indel_phi_scale')
    sim.xo_del_phi_scale = args_dict.get('cg_xo_del_phi_scale')
    sim.xo_ins_phi_scale = args_dict.get('cg_xo_ins_phi_scale')
    sim.xo_indel_k = args_dict.get('cg_xo_indel_k')
    sim.xo_indel_conserve_bg = bool(args_dict.get('cg_xo_indel_conserve_bg', False))
    sim.xo_indel_deadband_deg = float(args_dict.get('cg_xo_indel_deadband_deg', 0.0) or 0.0)
    sim.xo_single_k_factor = args_dict.get('cg_xo_single_k_factor')
    sim.xo_single_strain_factor = args_dict.get('cg_xo_single_strain_factor')
    sim.xo_nick_span_factor = args_dict.get('cg_xo_nick_span_factor')
    sim.xo_strain_norm_bp = args_dict.get('cg_xo_strain_norm_bp')
    sim.xo_strain_combine = args_dict.get('cg_xo_strain_combine', 'mean')
    sim.xo_strain_r0_scale = args_dict['cg_xo_strain_r0_scale']
    sim.xo_strain_reference_bpt = args_dict['cg_xo_strain_reference_bpt']
    sim.xo_strain_lattice_bpt = args_dict['cg_xo_strain_lattice_bpt']
    sim.xo_strain_bin_deg = args_dict['cg_xo_strain_bin_deg']
    sim.xo_strain_max_types = args_dict['cg_xo_strain_max_types']
    sim.xo_strain_allow_unmapped = args_dict['cg_xo_strain_allow_unmapped']
    if hasattr(sim, 'set_pb_diag'):
        sim.set_pb_diag(
            step=args_dict.get('cg_pb_diag_step', 0),
            zone=args_dict.get('cg_pb_diag_zone', 'all'),
            strained_k=args_dict.get('cg_pb_strained_k'),
        )


def _apply_cg_geometry(sim, origami, args_dict):
    """Apply geometry sources once, in their documented priority order.

    DNA geometry recomputes several derived defaults, including crossover
    spacing and angles. It therefore has to run before lattice-specific
    selections; the former lattice-then-DNA order silently erased every
    lattice request whenever any --dna-* option was supplied.
    """
    if any(args_dict[key] is not None
           for key in ('dna_a', 'dna_r', 'dna_gamma')):
        sim.set_dna_geometry(
            dna_a=args_dict['dna_a'],
            dna_r=args_dict['dna_r'],
            dna_gamma_deg=args_dict['dna_gamma'],
        )
        origami.angle_per_bp = sim.dna_gamma

    if args_dict.get('lattice') in ('square', 'honeycomb'):
        sim.set_lattice_geometry(args_dict['lattice'])
    if args_dict.get('lattice_spacing') in ('square', 'honeycomb'):
        sim.set_lattice_spacing(args_dict['lattice_spacing'])
    if args_dict.get('lattice_crossover_angles') in ('square', 'honeycomb'):
        sim.set_lattice_crossover_angles(
            args_dict['lattice_crossover_angles'])
    # Release default that depends on the lattice; -cgparams still overrides it.
    sim.sim_params['b-b-cross-angle']['r0'] = release_defaults.BB_CROSS_ANGLE_R0[
        args_dict.get('release_lattice', release_defaults.GENERIC_LATTICE)]


def _resolve_release_lattice(args_dict):
    """Pick the lattice for the lattice-dependent release defaults."""
    detected = 'unknown'
    path = args_dict.get('input')
    if path and os.path.isfile(path):
        try:
            detected = detect_lattice_type(path)
        except (OSError, ValueError, AttributeError, TypeError):
            detected = 'unknown'
    lattice = release_defaults.resolve_release_lattice(
        args_dict.get('lattice'), detected)
    args_dict['release_lattice'] = lattice
    args_dict['release_lattice_detected'] = detected
    if args_dict.get('cg_xo_strain_lattice_bpt') is None:
        args_dict['cg_xo_strain_lattice_bpt'] = (
            release_defaults.XO_STRAIN_LATTICE_BPT[lattice])
    print('Release force field %s: lattice defaults = %s (detected: %s)'
          % (release_defaults.FORCE_FIELD_ID, lattice, detected))


def _read_scaffold_sequence(path):
    '''
    Read a plain-text scaffold sequence, ignoring whitespace and FASTA headers.

    Validation is strict and fails closed. A silently accepted bad sequence
    would produce a run that differs from what was asked for, which is the
    class of defect origamisimulations/validation.py exists to prevent.
    '''
    lines = []
    with open(path) as handle:
        for line in handle:
            if line.startswith('>'):
                continue
            lines.append(line.strip())
    sequence = ''.join(lines).upper()
    if not sequence:
        raise ValueError('scaffold sequence file is empty: %s' % path)
    unknown = set(sequence) - set('ACGT')
    if unknown:
        raise ValueError('scaffold sequence %s has non-ACGT characters: %s'
                         % (path, ''.join(sorted(unknown))))
    return sequence


def _prepare_uc3b_topology(new_origami, args_dict):
    """Build a UC3B simulation object carrying full topology from the origami.

    Used by both the primary startup and the auto-backoff reconstruction so the
    two cannot drift. The retry previously started from a bare
    UC3BodySimulation() whose harmonic_bonds/angles/dihedrals dictionaries were
    empty, and rebuilt the system from UC3B_init.gsd -- which is written before
    topology exists and therefore carries none. create_harmonic_*() then had
    nothing to add, so a "successful" retry ran an unbonded model. With the
    crossover-strain rule enabled it would also lose the generated dihedral
    types, since those are minted here.
    """
    new_origami.prepare_UC3B_particles()
    # After prepare_UC3B_particles (which creates the simulation object) and
    # before prepare_UC3B_harmonic_dihedrals (which reads the configuration).
    _apply_xo_strain_settings(new_origami.UC3B_simulation, args_dict)
    new_origami.prepare_UC3B_lj_map()
    new_origami.set_nucleotide_group_connections()
    new_origami.prepare_UC3B_harmonic_bonds()
    new_origami.prepare_UC3B_harmonic_dihedrals()
    new_origami.prepare_UC3B_harmonic_angles()
    omitted = new_origami.remove_collapsed_UC3B_topology()
    if any(omitted.values()):
        print(
            'Omitted undefined topology at same-slot duplex turns: '
            'bonds=%d angles=%d dihedrals=%d' %
            (omitted['bonds'], omitted['angles'], omitted['dihedrals']))
    extreme_report = new_origami.apply_extreme_backbone_policy(
        cutoff_nm=args_dict['cg_extreme_backbone_cutoff'],
        policy=args_dict['cg_extreme_backbone_policy'])
    extreme_report_path = os.path.join(
        new_origami.dirs['2_logs'], 'extreme_backbone_policy.json')
    temporary_report_path = extreme_report_path + '.tmp'
    with open(temporary_report_path, 'w') as handle:
        json.dump(extreme_report, handle, indent=2, sort_keys=True)
        handle.write('\n')
    os.replace(temporary_report_path, extreme_report_path)
    detected = extreme_report['detected_connection_count']
    if detected:
        distance_range = '%.1f--%.1f nm' % (
            extreme_report['minimum_detected_distance_nm'],
            extreme_report['maximum_detected_distance_nm'])
        if extreme_report['policy'] == 'error':
            raise UnsupportedCadnanoDesignError(
                'EXTREME_BACKBONE_CLOSURE: %d unresolved connection(s) span '
                '%s; use --cg-extreme-backbone-policy omit to run without '
                'those unrepresented connector terms' %
                (detected, distance_range))
        if extreme_report['policy'] == 'omit':
            counts = extreme_report['omitted_topology_counts']
            soft_connectors = extreme_report[
                'omitted_unpaired_soft_connector_bonds']
            print(
                'WARNING: extreme backbone closure detected (%d connection(s), '
                '%s); running CG without the unresolved connector topology: '
                'bonds=%d (unpaired-soft=%d) angles=%d dihedrals=%d. See %s' %
                (detected, distance_range, counts['bonds'], soft_connectors,
                 counts['angles'], counts['dihedrals'], extreme_report_path))
        else:
            print(
                'WARNING: extreme backbone closure detected (%d connection(s), '
                '%s); attempting the complete topology. If relaxation is '
                'unstable, use --cg-extreme-backbone-policy omit. See %s' %
                (detected, distance_range, extreme_report_path))
    return new_origami.UC3B_simulation


def _restore_origami_cg_positions(sim, positions):
    """Restore nucleotide coordinates before topology is reconstructed.

    Several topology choices (notably soft near/far bonds) inspect nucleotide
    distances. Protocol PDB updates copy live coordinates back into the
    origami, so resetting only the replacement simulation's particle array is
    too late: the topology has already been classified from the failed attempt.
    """
    if len(positions) != sim.num_particles:
        raise RuntimeError(
            'Cannot restore retry coordinates: expected %d particles, got %d'
            % (sim.num_particles, len(positions)))
    for particle_id, nucleotides in sim.map2origami.items():
        particle_type = sim.particle_types[
            sim.particle_type_ids[particle_id]].split('.')[0]
        position = positions[particle_id]
        for nucleotide in nucleotides:
            nucleotide.coordinates[particle_type] = position.copy()


def _resolve_cg_parameters(sim, cg_parameters, args_dict):
    """Commit every parameter input to sim_params and to the live HOOMD tables.

    The nick spring constants are resolved first (``--nickfactor`` x parent, then
    any ``-cgparams`` pin, then any absolute ``--cg-nick-*-k`` value), and the
    complete dictionary is pushed to HOOMD once, so the near and far nick
    coefficients agree and the written parameter file matches the live tables.
    """
    sim.resolve_nick_coefficients(cg_parameters, args_dict['nickfactor'], args_dict)

    # --nodihedral is applied after every other dictionary change so the
    # written and live backbone-dihedral values are both zero.
    if args_dict['nodihedral']:
        sim.sim_params['backbone-dihedral']['k'] = 0
        sim.sim_params['backbone-dihedral-nick']['k'] = 0

    sim.push_sim_parameters()

    if args_dict['nodihedral']:
        sim.disable_backbone_dihedrals()

    sim.log_nick_state('post-resolve')
    sim.log_xo_strain_bond_state('post-resolve')


# Same-helix strand links at least this many slots apart (two helical turns)
# are reported at start-up; shorter ones are local loop-outs.
SAME_HELIX_LINK_WARN_SLOTS = 21


def _install_failure_hint(insertion_report=None, same_helix_links=None):
    '''After an uncaught error, name the input features that most often
    cause it and the options that address them.'''
    previous_hook = sys.excepthook

    def _hook(exc_type, exc, traceback_):
        previous_hook(exc_type, exc, traceback_)
        if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            return
        if same_helix_links:
            sys.stderr.write(
                '\nThis design has %d strand link(s) that join distant '
                'positions on one helix (%s). The run has to bend the '
                'structure until those positions meet. That is intended '
                'for a closed ring. If the links join neighbouring copies '
                'of a repeating unit, one copy cannot satisfy them: cut '
                'them in the design file and run again.\n' % (
                    len(same_helix_links),
                    describe_same_helix_links(same_helix_links)))
        if insertion_report and insertion_report['long_sites']:
            sys.stderr.write(
                '\nThis design has %d insertion site(s) longer than %d nt, a '
                'common cause of an unstable start: %s.\nOptions: run without '
                'the unpaired loops (--extreme-insertion-threshold %d), change '
                'their starting layout (--long-insertion-layout), or lengthen '
                'the far-contact ramp (--cgfarrampsteps).\n' % (
                    insertion_report['long_sites'],
                    insertion_report['gap_max_nt'],
                    describe_insertion_sites(insertion_report['events']),
                    insertion_report['gap_max_nt'] + 1))
        if issubclass(exc_type, MemoryError):
            sys.stderr.write(
                '\nThe run stopped because a memory allocation failed. In '
                'the rigid-body stage the neighbor list is the usual cause. '
                'Set the environment variable ORIGAMISIM_RB_NLIST to tree, '
                'or to cell if tree was already in use, and run again.\n')

    sys.excepthook = _hook


# Bonds shorter than this in the final frame are reported as collapsed.
COLLAPSED_BOND_NM = 0.15


def main():

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                     allow_abbrev=False)

    parser.add_argument("-i",   "--input",    type=str,   help="Cadnano json file")
    parser.add_argument("-o",   "--output",   type=str,   help="Output directory", default=None)

    parser.add_argument("--mode", choices=['auto', 'neural', 'geometric', 'physics'], default='auto',
                        help="Execution mode. 'auto' (default) runs the unified fast predictor "
                             "(auto-detected 4-regime neural/geometric posing + 10k-step C99 CPU FIRE "
                             "+ physical QC gate) and automatically escalates to full HOOMD-blue "
                             "physics if QC detects any bond defect or fast dependencies are absent. "
                             "'neural' forces fast nUC3B; 'geometric' forces training-free CPU gUC3B; "
                             "'physics' runs the full HOOMD-blue RB + 2M-step Langevin protocol directly.")
    parser.add_argument("--auto", action='store_const', const='auto', dest='mode',
                        help="Alias for --mode auto (default)")
    parser.add_argument("--fast-rb", dest='fast_rb', choices=['auto', 'on', 'off'], default='auto',
                        help="Fast-mode multi-domain routing override (default: auto)")
    parser.add_argument("--fire-threads", dest='fire_threads', type=int, default=8,
                        help="CPU thread count for fast-mode C99 FIRE refinement")
    parser.add_argument("--weights-dir", dest='weights_dir', type=str, default=None,
                        help="Optional directory containing UC3B neural checkpoints "
                             "(defaults to bundled origamisimulations/fast/weights/)")

    parser.add_argument("-bs",    "--boxscale",   type=float, help="Box scale",                 default=100)
    parser.add_argument("-rbljs", "--rbljscale",  type=float, help="RB LJ box scale",           default=2.0)
    parser.add_argument("-rbljb", "--rbljbuffer", type=float, help="RB LJ box buffer distance", default=20.0)

    parser.add_argument("-cgljs", "--cgljscale",  type=float, help="UC3B LJ box scale",           default=2.0)
    parser.add_argument("-cgljb", "--cgljbuffer", type=float, help="UC3B LJ box buffer distance", default=10.0)

    parser.add_argument("-gpu", "--gpu",      type=int,   help="Id of gpu to run",       default=0)
    parser.add_argument("-cpu", "--cpu", action='store_true', help="For the simulation on CPU")
    parser.add_argument("-vmd", "--vmd",  action='store_true', help="Make IMD connection with VMD")

    parser.add_argument("-maxhours", "--maxhours", type=float, help="Maximum simulation hours", default=1.0)
    parser.add_argument("-verbose", "--verbose", type=int, help="Verbose level", default=0)

    parser.add_argument("-bodyfactor",    "--bodyfactor", type=float, help="Body expansion coefficient", default=2.0)
    parser.add_argument("-latticefactor", "--latticefactor", type=float, help="Lattice expansion coefficient", default=1.34)

    parser.add_argument("-rb",  "--rb",       type=str, choices=['multi', 'minimize', 'single', 'skip', 'auto'], default='auto',
                        help="Rigidbody simulation protocol. 'auto' uses the ingested topology: "
                             "zero/one body skips RB, while multiple bodies run minimize. "
                             "'single' is an explicit experimental protocol, not a one-domain classifier.")
    parser.add_argument("-rbparams", "--rbparams", type=str,
                        help="Final RB force-field parameters. Supported terms: interbody, "
                             "p-b, lj-p-p, lj-p-b, lj-b-b. Protocol staging controls are "
                             "not accepted as force-field parameters.", default='')
    parser.add_argument("-rbcutoff", "--rbcutoff", type=float,
                        help="RB interbody distance cutoff value to end the multistep iteration", default=10.0)
    parser.add_argument("-rbnitr", "--rbnitr", type=int,
                        help="Number of iterations for the RB multistep protocol", default=10)
    parser.add_argument("-rbnsteps", "--rbnsteps", type=int,
                        help="Number of steps for each iteration of RB multistep protocol", default=1e5)
    parser.add_argument("-rbfsteps", "--rbfsteps", type=int,
                        help="Final number of steps for the RB multistep protocol", default=1e5)
    parser.add_argument("-rbport",  "--rbport", type=int, help="RB TCP port to communicate with VMD-IMD", default=10000)
    parser.add_argument("-skiprbfinal", "--skiprbfinal",  action='store_true', help="Skip the final LJ minimization and langevin run for RB")
    # Langevin dynamics parameters for RB. Multi defaults to kT=1, dt=1e-4;
    # single/auto preserve their historical kT=.1, dt=1e-5 unless either flag
    # is explicitly supplied. Effective values are written to args.yaml.
    parser.add_argument("-rblangevinkT", "--rblangevinkT", type=float, default=1.0,
                        help="kT for RB Langevin dynamics (multi default 1.0; "
                             "single/auto default 0.1 unless explicitly supplied)")
    parser.add_argument("-rblangevindt", "--rblangevindt", type=float, default=0.0001,
                        help="RB Langevin timestep (multi default 1e-4; "
                             "single/auto default 1e-5 unless explicitly supplied)")
    # Sphere-wall radius multiplier. `multi_body_protocol` uses 1.1,
    # `minimize_protocol` diverges to 1.2 in its compaction update —
    # unifying + tunable via this flag.
    parser.add_argument("-rbspherewallmult", "--rbspherewallmult", type=float, default=1.1,
                        help="Multiplier on sphere wall radius during RB compaction (default 1.1)")
    # Per-iteration Langevin "rescue" for minimize_protocol. When both
    # rescue-kT>0 AND rescue-steps>0, each compaction iteration runs a short
    # Langevin jostle after the FIRE minimize to escape kinetic traps. At
    # defaults (0, 0) the protocol is bit-identical to stock minimize.
    # Exposed for parameter optimization: designs where pure minimize fails (hinged_beam_v1,
    # dumbbells, Ashwin, protractor cluster) may need a low-kT tail to converge.
    parser.add_argument("-rbrescuekT", "--rbrescuekT", type=float, default=0.0,
                        help="kT for per-iteration Langevin rescue inside minimize_protocol (default 0 = disabled)")
    parser.add_argument("-rbrescuesteps", "--rbrescuesteps", type=int, default=0,
                        help="Number of Langevin steps per rescue (default 0 = disabled)")
    parser.add_argument("-rbrescuedt", "--rbrescuedt", type=float, default=1e-4,
                        help="Time-step for rescue Langevin (default 1e-4; only active when kT and steps > 0)")
    parser.add_argument("--rb-inertia", dest='rb_inertia', choices=['unit', 'principal'],
                        default=None,
                        help="Rigid-body moment of inertia. 'unit' is the H297-compatible "
                             "unit inertia; 'principal' gives each body its real inertia "
                             "tensor (unit total mass, never below unit) in its principal "
                             "frame. Default: 'unit', starting over once with 'principal' "
                             "if the rigid-body stage fails.")
    parser.add_argument("--rb-fire-max-displacement", dest='rb_fire_max_displacement',
                        type=float, default=None,
                        help="Cap the per-step displacement (nm) in rigid-body FIRE "
                             "minimizations; keep it below the LJ sigma (e.g. 0.1) so "
                             "bodies pulled by stretched interbody bonds cannot pass "
                             "through the LJ core in one step. Default: uncapped.")
    parser.add_argument("--rb-init-poses", dest='rb_init_poses', type=str, default=None,
                        help="GSD whose LAST FRAME supplies rigid-body centers/orientations "
                             "and free-soft coordinates before the selected RB protocol. "
                             "Particle identity and types must match the design. Velocities "
                             "are reset; use -rb auto to retain the native sphere fallback.")
    parser.add_argument("--rb-init-guard", dest='rb_init_guard', type=str, default=None,
                        help="Target-free pose-guard JSON bound to --rb-init-poses. A passing "
                             "guard permits native auto refinement; a rejection runs stock "
                             "sphere/minimize without applying the pose.")
    parser.add_argument("--allow-unguarded-rb-init", action='store_true',
                        help="Evaluation only: apply --rb-init-poses without guard evidence")

    parser.add_argument("-cg",  "--cg",       type=str,
                        choices=['single', 'multi', 'minimize', 'short', 'skip', 'langevin'],
                        default='minimize',
                        help="Coarse grain simulation protocol. 'minimize' is the primary "
                             "approach: staged FIRE relaxation followed by the terminal "
                             "Langevin leg. 'multi' instead runs NVT and Langevin dynamics "
                             "during each staging state for finite-temperature relaxation. "
                             "'skip' runs RB only. 'langevin' runs only the terminal leg from "
                             "--cg-init-coords, skipping RB and FIRE")
    parser.add_argument("--cg-route-policy", choices=CG_ROUTE_POLICIES, default='exact',
                        help="UC3B protocol routing: legacy auto-routes zero-modification "
                             "multi/minimize requests to single; exact honors the request")
    parser.add_argument("-cgparams", "--cgparams", type=str,
                        help="Potential parameters for coarse-grained simulation", default='')
    parser.add_argument("-cgnitr", "--cgnitr", type=int,
                        help="Number of iterations for the UC3B multistep protocol", default=1)
    parser.add_argument("-cgnsteps", "--cgnsteps", type=int,
                        help="Number of steps for each iteration of UC3B multistep protocol", default=62500)
    parser.add_argument("-cgfsteps", "--cgfsteps", type=int,
                        help="Final number of steps for the UC3B multistep protocol", default=2000000)
    parser.add_argument("-cgport", "--cgport", type=int, help="UC3B TCP port to communicate with VMD-IMD",
                        default=11000)
    parser.add_argument("-cgtemp", "--cgtemp", type=float, help="UC3B final langevin dynamics temperature in kT",
                        default=1.0)
    parser.add_argument("-cgftol", "--cgftol", type=float, help="UC3B FIRE minimizer force tolerance",
                        default=1e-2)
    parser.add_argument("-cgdistcutoff", "--cgdistcutoff", type=float, help="UC3B far-near distance cutoff",
                        default=5.0)
    parser.add_argument("--cg-extreme-backbone-cutoff", type=float, default=100.0,
                        help="Initial P-P distance (nm) that marks an unresolved "
                             "extreme backbone closure")
    parser.add_argument("--cg-extreme-backbone-policy",
                        choices=['attempt', 'omit', 'error'], default='attempt',
                        help="How to handle unresolved extreme backbone closures: "
                             "attempt the complete topology, omit only their force "
                             "terms with a warning, or stop with a support error")
    parser.add_argument("-cgrbuff", "--cgrbuff", type=float, help="UC3B neighbor list buffer radius",
                        default=0.25)
    # Default raised from 1 -> 20 (no change in wall time, but it eliminates
    # 95% of displacement-check overhead at zero accuracy risk: A/B/C conditions
    # produced byte-identical rebuild trajectories on pointer_v1_bai, pointer_v2_kube,
    # and kube_s43_48hb_brick_0T, with 0 dangerous updates across all conditions.
    # See experiments/472_nlist_cgcheck_tuning/findings.md.
    parser.add_argument("-cgcheck", "--cgcheck", type=int, help="UC3B neighbor list check period",
                        default=20)
    parser.add_argument("-cgnmaxcap", "--cgnmaxcap", type=int,
                        help="UC3B neighbor list Nmax cap (0=disabled)", default=2048)
    parser.add_argument("-cg-gsd-period", "--cg-gsd-period", "--cg_gsd_period", type=int,
                        default=10000,
                        help="GSD dump period (sim steps) for UC3B phase_1 + phase_2 trajectories")

    # --- Convergence-based termination of the terminal Langevin leg ---
    # A reference-free stopping rule: the leg is monitored via windowed structural
    # drift and can stop once that drift plateaus, so -cgfsteps becomes a MAXIMUM
    # rather than a fixed count. Default off — behaviour is unchanged unless asked.
    parser.add_argument("--cg-converge-log", action="store_true", default=False,
                        help="Log windowed structural drift during the Langevin leg to "
                             "converge_trace.json (diagnostic; does not change the run length)")
    parser.add_argument("--cg-converge-stop", action="store_true", default=False,
                        help="Stop the Langevin leg early once windowed drift plateaus; "
                             "-cgfsteps becomes the maximum leg length. Implies --cg-converge-log")
    parser.add_argument("--cg-energy-trace", action="store_true", default=False,
                        help="Add total and force-component energies, temperature, and "
                             "image-unwrapped Rg to each Langevin checkpoint. Implies "
                             "--cg-converge-log but does not enable early stopping")
    parser.add_argument("--cg-converge-check-period", type=int, default=50000,
                        help="Steps between convergence checkpoints in the Langevin leg")
    parser.add_argument("--cg-converge-window", type=int, default=4,
                        help="Checkpoints of look-back for the windowed-drift observable")
    parser.add_argument("--cg-converge-min-rel", type=float, default=0.05,
                        help="Plateau threshold: fractional improvement below which the "
                             "trailing window counts as no longer improving")
    parser.add_argument("--cg-converge-patience", type=int, default=3,
                        help="Consecutive checkpoints of non-improvement before stopping")
    parser.add_argument("--cg-converge-rule", type=str, default="raw",
                        choices=["raw", "aligned_block", "aligned_block_energy"],
                        help="Live stopping observable: shipped raw plateau, frozen B0 "
                             "aligned structure/Rg blocks, or aligned blocks plus energy")
    parser.add_argument("--cg-converge-block-frames", type=int, default=20,
                        help="Checkpoints per aligned structure/Rg/energy block")
    parser.add_argument("--cg-converge-min-steps", type=int, default=400000,
                        help="Minimum relative Langevin steps before an aligned block can pass")
    parser.add_argument("--cg-converge-z-threshold", type=float, default=8.0,
                        help="Maximum aligned structure and Rg block-change z score")
    parser.add_argument("--cg-converge-energy-z-threshold", type=float, default=None,
                        help="Maximum total/component energy block-change z score; required "
                             "by aligned_block_energy")

    parser.add_argument("-cgprofile", "--cgprofile", action="store_true", default=False,
                        help="Enable HOOMD profile=True on production Langevin chunks "
                             "(telemetry: per-kernel cost breakdown, "
                             "average TPS, neighborlist update stats per chunk)")
    parser.add_argument("--cg-legacy-rng", dest="cg_legacy_rng",
                        action="store_true", default=False,
                        help="Use the opt-in HOOMD 2.9.7 Langevin Philox stream "
                             "(requires the isolated legacy-RNG HOOMD 7 source build)")
    parser.add_argument("--cg-native-snapshot-precision",
                        dest="cg_native_snapshot_precision",
                        action="store_true", default=False,
                        help="Retain native HOOMD 7 float64 particle values at "
                             "ported snapshot restores instead of reproducing "
                             "the HOOMD 2 float32 round trip")

    parser.add_argument("-cgquench", "--cgquench", action="store_true",
                        help="Run FIRE quench after Phase 2 Langevin dynamics", default=False)
    parser.add_argument("-cganneal", "--cganneal", type=str, default=None,
                        choices=['linear', 'exponential', 'stepwise'],
                        help="Replace constant-T Langevin with simulated annealing schedule")
    parser.add_argument("-cganneal-tmin", "--cganneal_tmin", type=float, default=0.01,
                        help="Minimum temperature for annealing (default: 0.01 kT)")
    parser.add_argument("-cgselect", "--cgselect", type=int, default=0,
                        help="Multi-frame inherent structure selection: quench last N frames and pick lowest PE (0=off)")

    parser.add_argument("-cgcycle", "--cgcycle", type=str, default=None,
                        choices=['greedy', 'anneal', 'multitemp', 'metropolis'],
                        help="Iterative Langevin-quench cycling strategy (basin hopping)")
    parser.add_argument("-cgcycle-n", "--cgcycle_n", type=int, default=8,
                        help="Number of cycling iterations (default: 8)")
    parser.add_argument("-cgcycle-steps", "--cgcycle_steps", type=int, default=50000,
                        help="Langevin steps per cycle (default: 50000)")
    parser.add_argument("-cgcycle-kthigh", "--cgcycle_kthigh", type=float, default=2.0,
                        help="Starting high temperature for anneal/multitemp (default: 2.0)")
    parser.add_argument("-cgcycle-decay", "--cgcycle_decay", type=float, default=0.7,
                        help="Temperature decay factor per cycle (default: 0.7)")

    # Protocol structure control flags (for ablation experiments)
    parser.add_argument("--cgskipdihedstaging", action='store_true',
                        help="Skip dihedral staging sub-phases; enable dihedrals+crossovers from start")
    parser.add_argument("--cgskipfarramp", action='store_true',
                        help="Skip far potential ramp; enable far potentials from the start")
    parser.add_argument("--cgskipelecramp", action='store_true',
                        help="Skip electrostatics ramp-up; enable at full strength immediately")
    parser.add_argument("--cgdt", type=float, default=None,
                        help="Override UC3B FIRE minimizer timestep. Honored by single, "
                             "short, minimize/fast (default 0.001), and multi "
                             "(default 0.0001).")
    parser.add_argument("--cglangevindt", type=float, default=0.0001,
                        help="Override UC3B Langevin-production timestep independently from "
                             "the protocol FIRE dt. Honored by -cg multi (falls back to the "
                             "protocol dt) and by every other Langevin-capable CG route "
                             "(falls back to 0.0001).")
    parser.add_argument("--cg-langevin-gamma-scale", type=float, default=1.0,
                        help="Multiply every diameter-derived UC3B Langevin drag "
                             "coefficient (default: 1.0)")
    parser.add_argument("--cgfarrampsteps", type=int, default=None,
                        help="Number of geometric far-potential ramp steps. Omit to "
                             "use six steps when the model has far bonds and "
                             "one step otherwise.")
    parser.add_argument("--cgsplitfarramp", action='store_true',
                        help="Relax far bonds before separately ramping far angles "
                             "and dihedrals.")
    parser.add_argument("--cg-final-force-steps", dest="cg_final_force_steps",
                        type=int, default=None,
                        help="Override the FIRE cap for each fully enabled call after "
                             "far-force arrival and for the terminal full-force call. "
                             "Omit to keep --cgnsteps.")
    parser.add_argument("--cgelecrampfrac", type=float, default=None,
                        help="Electrostatics ramp fraction of simulation_steps (default: 0.1)")
    parser.add_argument("--cgfast", action='store_true',
                        help="Fast minimize: single FIRE call with all potentials enabled, no staging")
    parser.add_argument("--cg-force-lj-ramp", action='store_true', default=False,
                        help="Force the conservative five-stage LJ initialization ramp on "
                             "-cg minimize even when the automatic 50 nm extent threshold "
                             "does not request it")

    # FIRE 2.0 scalar parameter overrides (Guénolé et al. 2020).
    # All default to None so the HOOMD 2.9.7 stock defaults
    # (alpha_start=0.1, Nmin=5, finc=1.1, fdec=0.5, falpha=0.99, wtol=1e-1, min_steps=10)
    # are preserved when the flags are unset.
    parser.add_argument("--cgfire-alpha-start", dest='cgfire_alpha_start', type=float, default=None,
                        help="FIRE alpha_start (HOOMD default 0.1; FIRE 2.0 recommends 0.25)")
    parser.add_argument("--cgfire-nmin", dest='cgfire_nmin', type=int, default=None,
                        help="FIRE Nmin (HOOMD default 5; FIRE 2.0 recommends 20)")
    parser.add_argument("--cgfire-finc", dest='cgfire_finc', type=float, default=None,
                        help="FIRE finc (HOOMD default 1.1)")
    parser.add_argument("--cgfire-fdec", dest='cgfire_fdec', type=float, default=None,
                        help="FIRE fdec (HOOMD default 0.5)")
    parser.add_argument("--cgfire-falpha", dest='cgfire_falpha', type=float, default=None,
                        help="FIRE falpha (HOOMD default 0.99)")
    parser.add_argument("--cgfire-wtol", dest='cgfire_wtol', type=float, default=None,
                        help="FIRE angular momentum tolerance (HOOMD default 1e-1)")
    parser.add_argument("--cg-unit-steps", dest='cg_unit_steps', type=int, default=None,
                        help="UC3B minimize chunk size (default 1000). Sets how often the "
                             "FIRE convergence poll and the per-chunk snapshot/RMSD/energy "
                             "telemetry block run. Larger values cut that overhead and "
                             "coarsen the earliest possible convergence exit.")
    parser.add_argument("--cg-fire-criteria-period", dest='cg_fire_criteria_period',
                        type=int, default=None,
                        help="Sample FIRE's translational force metric and net-force "
                             "outlier diagnostics every N minimize chunks, writing "
                             "fire_criteria.json. 0 (default) disables it; each sample "
                             "costs a per-particle force read.")
    parser.add_argument("--cg-historical-rmsd-exit-nm",
                        dest='cg_historical_rmsd_exit_nm', type=float,
                        default=None,
                        help="Opt in to the historical H297 phase-1 disjunct: "
                             "stop a FIRE call when the prior chunk's legacy "
                             "progress displacement is <= this value in nm. "
                             "Disabled by default; this is not a fitted or "
                             "periodic/Kabsch structural RMSD.")
    parser.add_argument("--cgfire-etol", dest='cgfire_etol', type=float, default=None,
                        help="FIRE energy tolerance (historical UC3B value 1e-7). "
                             "Use criterion/tolerance measurements to determine whether "
                             "energy tolerance limits a given route.")
    parser.add_argument("--cgfire-min-steps", dest='cgfire_min_steps', type=int, default=None,
                        help="FIRE minimum steps before convergence is allowed (HOOMD default 10)")

    # FIRE 2.0 (Guénolé 2020) flags. They take effect only with a HOOMD build
    # that carries the FIRE 2.0 patch; defaults preserve stock behavior.
    parser.add_argument("--cgfire-half-step-back", dest='cgfire_half_step_back', action='store_true',
                        help="FIRE 2.0 (Guénolé 2020): roll back position by v*dt/2 on P<=0 events")
    parser.add_argument("--cgfire-n-delay", dest='cgfire_n_delay', type=int, default=None,
                        help="FIRE 2.0 (Guénolé 2020): minimum steps since reset before alpha/dt may adapt (recommends 20)")
    parser.add_argument("--cgfire-dt-min", dest='cgfire_dt_min', type=float, default=None,
                        help="FIRE 2.0 (Guénolé 2020): lower bound on dt after fdec shrinkage (recommends 0.02*dt_start)")

    # Per-type bead mass preconditioning (Tang et al. 2024). Defaults None ⇒
    # HOOMD's stock per-particle mass=1.0 is preserved.
    parser.add_argument("--cgmass-P", dest='cgmass_P', type=float, default=None,
                        help="Per-type mass for phosphate beads (HOOMD default 1.0)")
    parser.add_argument("--cgmass-B", dest='cgmass_B', type=float, default=None,
                        help="Per-type mass for base beads (HOOMD default 1.0)")

    parser.add_argument("-noncircular",   "--noncircular",  action='store_true',
                        help="Treat scaffold as non-circular")
    parser.add_argument("--cg-init-coords", dest='cg_init_coords', type=str, default=None,
                        help="GSD whose LAST FRAME supplies the UC3B starting coordinates. "
                             "Positions only; topology is built normally. Particle order "
                             "must match the design. Unlike --restartcg, this starts a new "
                             "timestep sequence and does not restore velocities. Useful for "
                             "starting from controlled global-twist perturbations.")
    parser.add_argument("-restartcg",   "--restartcg",  action='store_true',
                        help="Start the selected UC3B protocol from the latest complete "
                             "checkpoint in the selected output directory, restoring "
                             "topology, coordinates, velocities, and timestep; requires a "
                             "checkpoint produced by --saverestart")
    parser.add_argument("-saverestart", "--saverestart", action='store_true',
                        help="Save restart GSD checkpoints during simulation")
    parser.add_argument("-config",   "--config", type=str,   help="YAML format config file", default='')
    parser.add_argument("-fullatom", "--fullatom",  action='store_true',
                        help="Export full atom pdb")

    parser.add_argument("-nickfactor", "--nickfactor", type=float,
                        help="Uniform nick site force constant scaling factor (default: PUB_R4 per-term ratios 0.1/0.0/0.028)", default=None)
    parser.add_argument("--scaffold-sequence", dest='scaffold_sequence_file',
                        type=str, default=None,
                        help="Path to a plain-text scaffold sequence (ACGT only). "
                             "Scaffold nucleotides receive successive bases and "
                             "their base-paired partners the complement. No "
                             "force-field term reads sequence today, so this does "
                             "not change any result; it is carried so a later "
                             "sequence-dependent base-pair-step term is a "
                             "force-field change rather than a plumbing change. "
                             "Omitting it keeps the historical DA/DT placeholder. "
                             "Every run that supplies it prints "
                             "[scaffold-sequence] with the measured arrival "
                             "record; read that rather than trusting args.yaml.")
    parser.add_argument("--cg-nick-axis-k", dest='cg_nick_axis_k', type=float, default=None,
                        help="Absolute live k for the near AND far nick axis-bend angles. "
                             "Overrides --nickfactor and any -cgparams pin, in both "
                             "resolution modes.")
    parser.add_argument("--cg-nick-bbp-k", dest='cg_nick_bbp_k', type=float, default=None,
                        help="Absolute live k for the near AND far nick base-axis angles")
    parser.add_argument("--cg-nick-twist-k", dest='cg_nick_twist_k', type=float, default=None,
                        help="Absolute live kappa for the near AND far nick dihedrals")
    parser.add_argument("-nodihedral", "--nodihedral", action='store_true',
                        help="Do not have backbone dihedral potential")
    parser.add_argument("--cgdihedralform", dest='cgdihedralform', type=str,
                        default='harmonic-rad',
                        choices=['legacy-cosine-deg', 'harmonic-rad', 'harmonic-rad-wrapped'],
                        help="UC3B dihedral functional form. 'legacy-cosine-deg' (default) is "
                             "the frozen production degree-scaled cosine; 'harmonic-rad' is the "
                             "radians-native quadratic (upstream pyOrigamiSim 751fedc); "
                             "'harmonic-rad-wrapped' is the periodic minimum-image quadratic. "
                             "Coefficients are NOT reinterpreted -- supply -cgparams values "
                             "calibrated for the selected form.")
    parser.add_argument("--cg-xo-dihedral-form", dest='cg_xo_dihedral_form', type=str,
                        default='softcap-cos',
                        choices=['inherit', 'softcap-cos', 'softcap-gauss'],
                        help="Functional form of the CROSSOVER dihedral only. "
                             "'inherit' (default) reuses --cgdihedralform, so an un-flagged run "
                             "is byte-identical to production; 'softcap-cos' / 'softcap-gauss' "
                             "apply a bounded-torque well to the crossover term (backbone "
                             "dihedrals keep their form), using the delta (field 3) of "
                             "-cgparams b-b-cross-dihedral:k:r0:delta.")

    parser.add_argument("--cg-xo-strain-phi-scale", dest='cg_xo_strain_phi_scale',
                        type=float, default=12.0,
                        help="Topology-aware crossover-strain rule: "
                             "theta0(junction) = shared theta0 - scale * the designed "
                             "helical-phase strain of that junction's adjacent spans. "
                             "Default off; 0.0 activates the classification path with the "
                             "shared angle, as a physical control.")
    parser.add_argument("--cg-xo-indel-phi-scale", dest='cg_xo_indel_phi_scale',
                        type=float, default=None,
                        help="Independent insertion/deletion crossover response scale. "
                             "Adds -(this scale - strain phi scale) times the adjacent "
                             "indel strain, retaining the legacy quantized baseline. "
                             "Requires --cg-xo-strain-phi-scale. Default off; an equal "
                             "scale retains legacy types and coefficients exactly.")
    parser.add_argument("--cg-xo-del-phi-scale", dest='cg_xo_del_phi_scale',
                        type=float, default=5.4,
                        help="Independent crossover response scale for deletion-dominated "
                             "indel crossovers (overrides --cg-xo-indel-phi-scale for negative "
                             "indel strain). Default off.")
    parser.add_argument("--cg-xo-ins-phi-scale", dest='cg_xo_ins_phi_scale',
                        type=float, default=2.3,
                        help="Independent crossover response scale for insertion-dominated "
                             "indel crossovers (overrides --cg-xo-indel-phi-scale for positive "
                             "indel strain). Default off.")
    parser.add_argument("--cg-xo-indel-k", dest='cg_xo_indel_k',
                        type=float, default=110.0,
                        help="Local crossover dihedral stiffness kappa applied only to "
                             "crossovers bounding insertion/deletion spans; unmodified "
                             "crossovers keep b-b-cross-dihedral k. Default off.")
    parser.add_argument("--cg-xo-indel-conserve-bg", dest='cg_xo_indel_conserve_bg',
                        action=argparse.BooleanOptionalAction, default=True,
                        help="When --cg-xo-indel-k differs from b-b-cross-dihedral k, "
                             "scale the background lattice-strain angle by k/xo_indel_k so "
                             "background torque is conserved rather than amplified. Default off.")
    parser.add_argument("--cg-xo-indel-deadband-deg", dest='cg_xo_indel_deadband_deg',
                        type=float, default=7.5,
                        help="Continuous local angular compliance deadband (degrees) subtracted "
                             "from |indel_deg| before computing crossover indel torque; sub-threshold "
                             "junctions retain unmodified stiffness and angle. Default 0 (off).")
    parser.add_argument("--cg-xo-single-k-factor", dest='cg_xo_single_k_factor',
                        type=float, default=None,
                        help="Dihedral stiffness multiplier applied to single-strand half-crossovers "
                             "(site multiplicity 1) relative to full antiparallel double Holliday "
                             "junctions (multiplicity 2). Default None (1.0, legacy behavior).")
    parser.add_argument("--cg-xo-single-strain-factor", dest='cg_xo_single_strain_factor',
                        type=float, default=0.0,
                        help="Strain-transmission multiplier applied to single-strand half-crossovers "
                             "(site multiplicity 1): scales only the strain-induced angle shift and "
                             "indel stiffness increment while keeping the full baseline cross-helix "
                             "dihedral (kappa, theta0). Default None (1.0, legacy behavior).")
    parser.add_argument("--cg-xo-nick-span-factor", dest='cg_xo_nick_span_factor',
                        type=float, default=None,
                        help="Strain-transmission multiplier applied to inter-crossover dsDNA spans "
                             "containing a strand nick (single-strand torsional swivel). Scales both "
                             "lattice and indel strain on nicked spans. Default None (1.0, off).")
    parser.add_argument("--cg-xo-strain-norm-bp", dest='cg_xo_strain_norm_bp',
                        type=float, default=7.0,
                        help="Optional torsional-rod reference span length (bp). When set, "
                             "scales each inter-crossover span's phase strain and indel strain "
                             "by norm_bp / n_eff (Hooke's law tau = C * dphi / L) so longer "
                             "spans do not artificially amplify lattice torque. Default off.")
    parser.add_argument("--cg-xo-strain-combine", dest='cg_xo_strain_combine',
                        type=str, default='mean', choices=['mean', 'max-abs', 'sum'],
                        help="How adjacent span strains are combined at a crossover: "
                             "'mean' (default, legacy), 'max-abs', or 'sum'.")
    parser.add_argument("--cg-pb-diag-step", dest='cg_pb_diag_step',
                        type=int, default=0,
                        help="Axial step offset for optional phosphate-to-base diagonal "
                             "bonds (P_i to B_{i+-step}) implementing Gore et al. "
                             "twist-stretch coupling. Default 0 (off).")
    parser.add_argument("--cg-pb-diag-zone", dest='cg_pb_diag_zone',
                        type=str, default='all', choices=['all', 'indel', 'strained'],
                        help="Where --cg-pb-diag-step applies: 'all' dsDNA bases, "
                             "'indel' spans (n_eff != n_raw), or 'strained' spans.")
    parser.add_argument("--cg-pb-strained-k", dest='cg_pb_strained_k',
                        type=float, default=None,
                        help="Optional p-b stiffness inside non-'all' --cg-pb-diag-zone "
                             "spans (retypes local p-b to p-b-strained while leaving "
                             "unmodified spans at release p-b k). Default off.")
    parser.add_argument("--cg-xo-strain-r0-scale", dest='cg_xo_strain_r0_scale',
                        type=float, default=None,
                        help="Experimental phase-localized crossover spacing: "
                             "r0(junction) = shared b-b-cross r0 + scale * the "
                             "designed helical-phase strain in degrees. Scale "
                             "units are nm/degree. Default off; 0.0 activates "
                             "the classification path as a physical control.")
    parser.add_argument("--cg-xo-strain-reference-bpt", dest='cg_xo_strain_reference_bpt',
                        type=float, default=10.66666667,
                        help="Duplex bp/turn the strain is measured against (default 10.5, "
                             "physical B-DNA)")
    parser.add_argument("--cg-xo-strain-lattice-bpt", dest='cg_xo_strain_lattice_bpt',
                        type=float, default=None,
                        help="Lattice bp/turn for the caDNAno slot requirement (default 32/3)")
    parser.add_argument("--cg-xo-strain-bin-deg", dest='cg_xo_strain_bin_deg',
                        type=float, default=2.0,
                        help="Quantization width for strain-labelled dihedral types")
    parser.add_argument("--cg-xo-strain-max-types", dest='cg_xo_strain_max_types',
                        type=int, default=64,
                        help="Fail if the rule would generate more than this many dihedral "
                             "types. HOOMD allocates a fixed-width table per type, so an "
                             "unbounded inventory faults at init.")
    parser.add_argument("--cg-xo-strain-allow-unmapped", dest='cg_xo_strain_allow_unmapped',
                        action='store_true',
                        help="Permit crossovers the rule cannot place to keep the shared "
                             "equilibrium angle. Off by default: such a run is a mixed "
                             "model whose balance depends on the design.")

    parser.add_argument("-nosim", "--nosimulation",  action='store_true',
                        help="Do not perform the simulation")
    parser.add_argument("--no-liborigami", dest='no_liborigami', action='store_true',
                        help="Disable the liborigami C side-by-side topology benchmark")

    parser.add_argument("--dna-a", type=float, default=None,
                        help="DNA axial rise per bp in nm (default: 0.34)")
    parser.add_argument("--dna-r", type=float, default=None,
                        help="DNA helix radius in nm (default: 1.0)")
    parser.add_argument("--dna-gamma", type=float, default=None,
                        help="DNA twist per bp in degrees (default: 34.3 = 360/10.5)")
    parser.add_argument(
        "--extreme-insertion-threshold", type=int, default=150,
        help="Insertion length at which the extreme-insertion policy applies")
    parser.add_argument(
        "--extreme-insertion-policy", type=str, default="omit-unpaired",
        choices=["route-ssdna", "omit-unpaired"],
        help="Route extreme unpaired loops as explicit ssDNA or omit those "
             "loops while retaining paired duplex insertions")
    parser.add_argument(
        "--insertion-gap-max", type=int, default=2,
        help="Longest insertion placed inside its own base-pair gap "
             "(default: 2). Longer insertions use --long-insertion-layout")
    parser.add_argument(
        "--long-insertion-layout", type=str, default="loop",
        choices=["loop", "axis", "error"],
        help="Starting layout for insertions longer than --insertion-gap-max: "
             "loop places them as a loop beside the helix; axis keeps paired "
             "insertions on the helix axis and lengthens that helix; error "
             "stops before simulation and lists the sites")

    parser.add_argument("--lattice", type=str, default=None,
                        choices=['auto', 'square', 'honeycomb'],
                        help="Lattice type for ALL lattice-specific geometry defaults "
                             "(spacing + crossover angles). 'auto' detects from cadnano JSON. "
                             "Use --lattice-spacing and --lattice-crossover-angles for independent control.")
    parser.add_argument("--lattice-spacing", type=str, default=None,
                        choices=['auto', 'square', 'honeycomb'],
                        help="Lattice-specific inter-helix spacing only. "
                             "square: 2.53 nm, honeycomb: 2.33 nm (cryo-EM).")
    parser.add_argument("--lattice-crossover-angles", type=str, default=None,
                        choices=['auto', 'square', 'honeycomb'],
                        help="Lattice-specific crossover dihedral angles only. "
                             "square: 8 bp period, honeycomb: 7 bp period. "
                             "Default: auto (detect from cadnano JSON).")

    parser.add_argument("-seed", "--seed", type=int, help="Global random seed", default=42)
    parser.add_argument("-lightlogs", "--lightlogs", action='store_true',
                        help="Disable per-particle net_force and net_energy logging to GSD")
    parser.add_argument("-profile", "--profile", type=str,
                        choices=['consumer-gpu', 'a100', 'cpu-safe', 'large-structure'],
                        default=None, help="Hardware/design preset profile")

    args = parser.parse_args()

    # Prepare args dict
    args_dict = {'input':       args.input,
                 'output':      args.output,
                 'boxscale':    args.boxscale,
                 'rbljscale':   args.rbljscale,
                 'rbljbuffer':  args.rbljbuffer,
                 'cgljscale':   args.cgljscale,
                 'cgljbuffer':  args.cgljbuffer,
                 'gpu':         args.gpu,
                 'cpu':         args.cpu,
                 'vmd':         args.vmd,
                 'maxhours':    args.maxhours,
                 'verbose':     args.verbose,
                 'bodyfactor':  args.bodyfactor,
                 'latticefactor': args.latticefactor,
                 'rb':          args.rb,
                 'rbnitr':      args.rbnitr,
                 'rbnsteps':    args.rbnsteps,
                 'rbfsteps':    args.rbfsteps,
                 'rbcutoff':    args.rbcutoff,
                 'rbparams':    args.rbparams,
                 'rblangevinkT':    args.rblangevinkT,
                 'rblangevindt':    args.rblangevindt,
                 'rbspherewallmult':args.rbspherewallmult,
                 'rbrescuekT':      args.rbrescuekT,
                 'rbrescuesteps':   args.rbrescuesteps,
                 'rbrescuedt':      args.rbrescuedt,
                 'rb_fire_max_displacement': args.rb_fire_max_displacement,
                 'rb_inertia':      args.rb_inertia,
                 'rb_init_poses':   args.rb_init_poses,
                 'rb_init_guard':   args.rb_init_guard,
                 'allow_unguarded_rb_init': args.allow_unguarded_rb_init,
                 'skiprbfinal': args.skiprbfinal,
                 'cg':          args.cg,
                 'cg_route_policy': args.cg_route_policy,
                 'cgnitr':      args.cgnitr,
                 'cgnsteps':    args.cgnsteps,
                 'cgfsteps':    args.cgfsteps,
                 'cgparams':    args.cgparams,
                 'cgtemp':      args.cgtemp,
                 'cgftol':      args.cgftol,
                 'cgdistcutoff':args.cgdistcutoff,
                 'cg_extreme_backbone_cutoff': args.cg_extreme_backbone_cutoff,
                 'cg_extreme_backbone_policy': args.cg_extreme_backbone_policy,
                 'cgrbuff':     args.cgrbuff,
                 'cgcheck':     args.cgcheck,
                 'cgnmaxcap':   args.cgnmaxcap,
                 'cgprofile':   args.cgprofile,
                 'cg_legacy_rng': args.cg_legacy_rng,
                 'cg_native_snapshot_precision':
                     args.cg_native_snapshot_precision,
                 'restartcg':   args.restartcg,
                 'cg_init_coords': args.cg_init_coords,
                 'saverestart': args.saverestart,
                 'noncircular': args.noncircular,
                 'rbport':      args.rbport,
                 'cgport':      args.cgport,
                 'fullatom':    args.fullatom,
                 'nickfactor':  args.nickfactor,
                 'cg_nick_axis_k': args.cg_nick_axis_k,
                 'cg_nick_bbp_k': args.cg_nick_bbp_k,
                 'cg_nick_twist_k': args.cg_nick_twist_k,
                 'nodihedral':  args.nodihedral,
                 'cgdihedralform': args.cgdihedralform,
                 'cg_xo_dihedral_form': args.cg_xo_dihedral_form,
                 'cg_xo_strain_phi_scale': args.cg_xo_strain_phi_scale,
                 'cg_xo_indel_phi_scale': args.cg_xo_indel_phi_scale,
                 'cg_xo_del_phi_scale': args.cg_xo_del_phi_scale,
                 'cg_xo_ins_phi_scale': args.cg_xo_ins_phi_scale,
                 'cg_xo_indel_k': args.cg_xo_indel_k,
                 'cg_xo_indel_conserve_bg': args.cg_xo_indel_conserve_bg,
                 'cg_xo_indel_deadband_deg': args.cg_xo_indel_deadband_deg,
                 'cg_xo_single_k_factor': args.cg_xo_single_k_factor,
                 'cg_xo_single_strain_factor': args.cg_xo_single_strain_factor,
                 'cg_xo_nick_span_factor': args.cg_xo_nick_span_factor,
                 'cg_xo_strain_norm_bp': args.cg_xo_strain_norm_bp,
                 'cg_xo_strain_combine': args.cg_xo_strain_combine,
                 'cg_pb_diag_step': args.cg_pb_diag_step,
                 'cg_pb_diag_zone': args.cg_pb_diag_zone,
                 'cg_pb_strained_k': args.cg_pb_strained_k,
                 'cg_xo_strain_r0_scale': args.cg_xo_strain_r0_scale,
                 'cg_xo_strain_reference_bpt': args.cg_xo_strain_reference_bpt,
                 'cg_xo_strain_lattice_bpt': args.cg_xo_strain_lattice_bpt,
                 'cg_xo_strain_bin_deg': args.cg_xo_strain_bin_deg,
                 'cg_xo_strain_max_types': args.cg_xo_strain_max_types,
                 'cg_xo_strain_allow_unmapped': args.cg_xo_strain_allow_unmapped,
                 'nosimulation':args.nosimulation,
                 'no_liborigami': args.no_liborigami,
                 'seed':        args.seed,
                 'lightlogs':   args.lightlogs,
                 'profile':     args.profile,
                 'dna_a':       args.dna_a,
                 'dna_r':       args.dna_r,
                 'dna_gamma':   args.dna_gamma,
                 'extreme_insertion_threshold': args.extreme_insertion_threshold,
                 'extreme_insertion_policy': args.extreme_insertion_policy,
                 'insertion_gap_max': args.insertion_gap_max,
                 'long_insertion_layout': args.long_insertion_layout,
                 'lattice':     args.lattice,
                 'lattice_spacing': args.lattice_spacing,
                 'lattice_crossover_angles': args.lattice_crossover_angles,
                 'cgquench':    args.cgquench,
                 'cganneal':    args.cganneal,
                 'cganneal_tmin': args.cganneal_tmin,
                 'cgselect':    args.cgselect,
                 'cgcycle':     args.cgcycle,
                 'cgcycle_n':   args.cgcycle_n,
                 'cgcycle_steps': args.cgcycle_steps,
                 'cgcycle_kthigh': args.cgcycle_kthigh,
                 'cgcycle_decay': args.cgcycle_decay,
                 'cgskipdihedstaging': args.cgskipdihedstaging,
                 'cgskipfarramp': args.cgskipfarramp,
                 'cgskipelecramp': args.cgskipelecramp,
                 'cgdt': args.cgdt,
                 'cglangevindt': args.cglangevindt,
                 'cg_langevin_gamma_scale': args.cg_langevin_gamma_scale,
                 'cgfarrampsteps': args.cgfarrampsteps,
                 'cgsplitfarramp': args.cgsplitfarramp,
                 'cg_final_force_steps': args.cg_final_force_steps,
                 'cgelecrampfrac': args.cgelecrampfrac,
                 'cgfast': args.cgfast,
                 'cg_force_lj_ramp': args.cg_force_lj_ramp,
                 'cgfire_alpha_start':    args.cgfire_alpha_start,
                 'cgfire_nmin':           args.cgfire_nmin,
                 'cgfire_finc':           args.cgfire_finc,
                 'cgfire_fdec':           args.cgfire_fdec,
                 'cgfire_falpha':         args.cgfire_falpha,
                 'cgfire_wtol':           args.cgfire_wtol,
                 'cgfire_etol':           args.cgfire_etol,
                 'cg_unit_steps':         args.cg_unit_steps,
                 'cg_fire_criteria_period': args.cg_fire_criteria_period,
                 'cg_historical_rmsd_exit_nm': args.cg_historical_rmsd_exit_nm,
                 'cgfire_min_steps':      args.cgfire_min_steps,
                 'cgfire_half_step_back': args.cgfire_half_step_back,
                 'cgfire_n_delay':        args.cgfire_n_delay,
                 'cgfire_dt_min':         args.cgfire_dt_min,
                 'cgmass_P':              args.cgmass_P,
                 'cgmass_B':              args.cgmass_B,
                 'cg_gsd_period':         args.cg_gsd_period,
                 'cg_converge_log':          args.cg_converge_log,
                 'cg_converge_stop':         args.cg_converge_stop,
                 'cg_energy_trace':          args.cg_energy_trace,
                 'cg_converge_check_period': args.cg_converge_check_period,
                 'cg_converge_window':       args.cg_converge_window,
                 'cg_converge_min_rel':      args.cg_converge_min_rel,
                 'cg_converge_patience':     args.cg_converge_patience,
                 'cg_converge_rule':         args.cg_converge_rule,
                 'cg_converge_block_frames': args.cg_converge_block_frames,
                 'cg_converge_min_steps':    args.cg_converge_min_steps,
                 'cg_converge_z_threshold':  args.cg_converge_z_threshold,
                 'cg_converge_energy_z_threshold': args.cg_converge_energy_z_threshold,
                 'mode':         args.mode,
                 'fast_rb':      args.fast_rb,
                 'fire_threads': args.fire_threads,
                 'weights_dir':  args.weights_dir,
                 }

    parsed_args_dict = dict(args_dict)
    cli_explicit_keys = {
        action.dest for action in parser._actions
        if action.option_strings
        and explicitly_set(sys.argv[1:], tuple(action.option_strings))
    }

    # Read the config first so it may select a lowest-priority profile. An
    # explicitly selected CLI profile still wins over the config selection.
    config_dict = {}
    if args.config:
        if not os.path.isfile(args.config):
            sys.exit('Config file does not exist: %s' % args.config)
        config_dict = misctools.read_yaml_config(args.config)
        if not isinstance(config_dict, dict):
            sys.exit('Config file must contain a YAML mapping: %s' % args.config)

    selected_profile = parsed_args_dict.get('profile')
    if 'profile' not in cli_explicit_keys:
        selected_profile = config_dict.get('profile', selected_profile)
    if selected_profile is not None and not isinstance(selected_profile, str):
        sys.exit('Simulator profile must be a string, got %r' % selected_profile)

    # Load profile defaults (lowest priority).
    profile_dict = {}
    if selected_profile:
        profiles_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'profiles.yaml')
        all_profiles = misctools.read_yaml_config(profiles_path)
        if not isinstance(all_profiles, dict):
            sys.exit('Simulator profiles file must contain a YAML mapping: %s'
                     % profiles_path)
        if selected_profile not in all_profiles:
            sys.exit('Unknown simulator profile in config: %s' % selected_profile)
        profile_dict = all_profiles[selected_profile]
        if not isinstance(profile_dict, dict):
            sys.exit('Simulator profile %s must contain a YAML mapping'
                     % selected_profile)

    known_keys = set(parsed_args_dict)
    for source_name, source in (('profile', profile_dict),
                                ('config', config_dict)):
        unknown = sorted((key for key in source if key not in known_keys),
                         key=lambda key: str(key))
        if unknown:
            sys.exit('Unknown %s parameter(s): %s'
                     % (source_name, ', '.join(map(str, unknown))))

    # Defaults < profile < config < explicitly supplied CLI values.
    args_dict = merge_parameter_sources(
        parsed_args_dict, profile_dict, config_dict, cli_explicit_keys)

    # Execution identity is measured here, after user configuration is merged,
    # and cannot be supplied or overwritten by that configuration.
    args_dict.update(source_identity(__file__))

    # A setting can arrive from the command line, a profile, or a config file.
    # The honored-flag guard below has to see all three, or a flag supplied by
    # YAML would be silently discarded exactly as if it had never been checked.
    explicit_keys = set(config_dict) | set(profile_dict if args_dict.get('profile') else {})
    args_dict['rblangevinkT_explicit'] = explicitly_set(
        sys.argv[1:], ('-rblangevinkT', '--rblangevinkT'), explicit_keys)
    args_dict['rblangevindt_explicit'] = explicitly_set(
        sys.argv[1:], ('-rblangevindt', '--rblangevindt'), explicit_keys)
    nickfactor_explicit = explicitly_set(
        sys.argv[1:], ('-nickfactor', '--nickfactor'), explicit_keys)

    # Every body carries unit inertia by default, the setting the protocol was
    # tuned with. On a very large body that can make the rigid-body stage
    # unstable in rotation; when the stage fails and the inertia was not chosen
    # explicitly, the run starts over once with the geometric inertia.
    args_dict['rb_inertia_fallback'] = (
        args_dict.get('rb_inertia') is None
        and not args_dict.get('rb_init_poses'))
    if args_dict.get('rb_inertia') is None:
        args_dict['rb_inertia'] = 'unit'

    # The lattice-dependent release defaults must be concrete before validation.
    _resolve_release_lattice(args_dict)

    # Validate the merged request before it reaches geometry construction.
    # Route-dependent validation runs again after legacy CG auto-routing.
    validate_parameters(args_dict, sys.argv[1:], explicit_keys)

    effective_rb_kT, effective_rb_dt = rb_langevin_settings(
        args_dict['rb'], args_dict['rblangevinkT'], args_dict['rblangevindt'],
        args_dict['rblangevinkT_explicit'], args_dict['rblangevindt_explicit'])
    args_dict['rb_effective_langevin_kT'] = effective_rb_kT
    args_dict['rb_effective_langevin_dt'] = effective_rb_dt

    # Check if the input file exists
    if args_dict['input'] is None or not os.path.isfile(args_dict['input']):
        parser.print_help()
        sys.exit('Input file does not exist!')

    try:
        args_dict['input_profile'] = validate_cadnano_input(args_dict['input'])
    except (CadnanoInputError, UnsupportedCadnanoDesignError) as err:
        sys.exit('%s: %s' % (type(err).__name__, err))

    # Resolve every automatic lattice source from one detection. An
    # inconclusive design remains ``auto`` (the established generic geometry)
    # rather than feeding the internal sentinel ``unknown`` back through the
    # strict user-value enum on the second validation pass.
    lattice_keys = ('lattice', 'lattice_spacing',
                    'lattice_crossover_angles')
    if any(args_dict.get(key) == 'auto' for key in lattice_keys):
        detected_lattice = detect_lattice_type(args_dict['input'])
        args_dict['detected_lattice'] = detected_lattice
        if detected_lattice in ('square', 'honeycomb'):
            for key in lattice_keys:
                if args_dict.get(key) == 'auto':
                    args_dict[key] = detected_lattice
        print('Auto-detected lattice type: %s (effective: %s/%s/%s)'
              % (detected_lattice, *(args_dict[key] for key in lattice_keys)))

    misctools.time_event('script_start → parse_args done')

    # Parse the simulation parameters
    try:
        rb_sim_parameters = misctools.parse_sim_parameters(args_dict['rbparams'])
        uc3b_sim_parameters = misctools.parse_sim_parameters(args_dict['cgparams'])
        validate_cg_parameter_conflicts(
            uc3b_sim_parameters, args_dict,
            nickfactor_explicit=nickfactor_explicit)
    except ValueError as err:
        sys.exit('Invalid simulation parameter string: %s' % err)

    # Initialize cadnano
    app = cadnano.app()
    doc = app.document = Document()
    misctools.time_event('cadnano app/doc init')

    # Read cadnano input file
    _py_topo_t0 = time.perf_counter()
    _readfile_t0 = time.perf_counter()
    doc.readFile(args_dict['input'])
    _py_readfile_seconds = time.perf_counter() - _readfile_t0
    misctools.time_event('cadnano readFile (JSON parse)')

    # Parse the structure for simulation
    new_origami      = Origami()
    new_origami.part = doc.activePart()

    new_origami.set_output_directory(args_dict['input'], args_dict['output'])
    # set_output_directory chooses a numbered directory when -o is omitted.
    # Every downstream writer (including run_status.json) needs that resolved
    # path rather than the original None default.
    args_dict['output'] = new_origami.output_directory
    new_origami.get_oligos()
    new_origami.set_circularize(not args_dict['noncircular'])
    new_origami.get_scaffolds()
    new_origami.set_soft_far_distance_cutoff(args_dict['cgdistcutoff'])

    # Circularize scaffolds if the scaffold is circular
    if not args_dict['noncircular']:
        new_origami.circularize_scaffolds()

    _read_oligos_t0 = time.perf_counter()
    new_origami.read_oligos()
    _py_read_oligos_seconds = time.perf_counter() - _read_oligos_t0
    misctools.time_event('origami read_oligos')
    try:
        extreme_insertion_report = new_origami.apply_extreme_insertion_policy(
            threshold=args_dict['extreme_insertion_threshold'],
            policy=args_dict['extreme_insertion_policy'])
    except ValueError as err:
        sys.exit('Invalid extreme-insertion configuration: %s' % err)
    extreme_insertion_path = os.path.join(
        new_origami.dirs['2_logs'], 'extreme_insertion_policy.json')
    temporary_extreme_insertion_path = extreme_insertion_path + '.tmp'
    with open(temporary_extreme_insertion_path, 'w') as handle:
        json.dump(extreme_insertion_report, handle, indent=2, sort_keys=True)
        handle.write('\n')
    os.replace(temporary_extreme_insertion_path, extreme_insertion_path)
    _topology_t0 = time.perf_counter()
    new_origami.create_nucleotide_groups()
    if not any(group.type == 'dsDNA'
               for group in new_origami.nucleotide_group_list):
        raise UnsupportedCadnanoDesignError(
            'NO_DUPLEX: UC3B requires at least one base-paired region')
    new_origami.count_skips_inserts()
    new_origami.incorporate_skips()
    new_origami.insert_gap_max = args_dict.get('insertion_gap_max', 2)
    new_origami.insert_long_layout = args_dict.get(
        'long_insertion_layout', 'loop')
    try:
        new_origami.incorporate_inserts()
    except ValueError as err:
        sys.exit(
            'Unsupported insertion: %s. Shorten or remove these insertions '
            'in the design, run without unpaired loops by setting '
            '--extreme-insertion-threshold to their length, or choose '
            '--long-insertion-layout loop or axis.' % err)
    insertion_layout_report = new_origami.insertion_layout_report
    _insertion_layout_path = os.path.join(
        new_origami.dirs['2_logs'], 'insertion_layout.json')
    with open(_insertion_layout_path + '.tmp', 'w') as handle:
        json.dump(insertion_layout_report, handle, indent=2, sort_keys=True)
        handle.write('\n')
    os.replace(_insertion_layout_path + '.tmp', _insertion_layout_path)
    same_helix_links = [
        link for link in find_same_helix_links(args_dict['input'])
        if link['span_slots'] >= SAME_HELIX_LINK_WARN_SLOTS]
    if same_helix_links:
        _links_path = os.path.join(
            new_origami.dirs['2_logs'], 'same_helix_links.json')
        with open(_links_path + '.tmp', 'w') as handle:
            json.dump({'schema': 'origamisim.same_helix_links/v1',
                       'min_span_slots': SAME_HELIX_LINK_WARN_SLOTS,
                       'links': same_helix_links},
                      handle, indent=2, sort_keys=True)
            handle.write('\n')
        os.replace(_links_path + '.tmp', _links_path)
    _install_failure_hint(insertion_layout_report, same_helix_links)
    new_origami.create_connections()
    new_origami.shrink_helices()
    new_origami.cluster_nucleotide_groups()
    new_origami.assign_ssDNA_cluster_groups()
    new_origami.shift_nucleotides()
    new_origami.center_origami()
    _py_topology_seconds = time.perf_counter() - _topology_t0
    misctools.time_event('origami nucleotide/connection setup')
    _bodies_t0 = time.perf_counter()
    new_origami.expand_bodies(args_dict['bodyfactor'])
    new_origami.determine_box_dimensions()
    new_origami.sort_rigid_soft_bodies()
    new_origami.find_central_ssDNA_nucleotides(include_all=False, max_bodies=1)
    new_origami.expand_lattice(args_dict['latticefactor'])
    new_origami.initialize_rigid_bodies()
    scaffold_sequence = None
    if args_dict.get('scaffold_sequence_file'):
        scaffold_sequence = _read_scaffold_sequence(
            args_dict['scaffold_sequence_file'])
    new_origami.set_nucleotide_sequences(scaffold_sequence=scaffold_sequence)
    if scaffold_sequence is not None:
        # Print the arrival record rather than trusting that the flag was
        # honoured: a value in args_dict is not evidence it reached the model.
        misctools.print_green('[scaffold-sequence] %s'
                              % new_origami.sequence_arrival_report())
    new_origami.set_nucleotide_types()
    _py_bodies_seconds = time.perf_counter() - _bodies_t0
    _py_topo_seconds = time.perf_counter() - _py_topo_t0
    misctools.time_event('origami rigid-body init + sequences')

    # ---- liborigami side-by-side benchmark -----------------------------------
    # Times the equivalent C topology pipeline (parse → coords → topology →
    # UC3B snapshot) and compares against the Python phase. The Python state
    # remains the source of truth for the simulation; this is purely telemetry.
    if _USE_LIBORIGAMI and not args_dict['no_liborigami']:
        try:
            _lib_t0 = time.perf_counter()
            _lib_result = _liborigami_build_uc3b(args_dict['input'])
            _lib_seconds = time.perf_counter() - _lib_t0

            _lib_n_particles = int(_lib_result['particles']['positions'].shape[0])
            _lib_n_bonds     = int(_lib_result['bonds']['groups'].shape[0])
            _lib_n_angles    = int(_lib_result['angles']['groups'].shape[0])
            _lib_n_dihedrals = int(_lib_result['dihedrals']['groups'].shape[0])

            _speedup = _py_topo_seconds / _lib_seconds if _lib_seconds > 0 else float('inf')
            print(
                f"[liborigami] py_topology={_py_topo_seconds:.3f}s "
                f"(readFile={_py_readfile_seconds:.3f}s "
                f"read_oligos={_py_read_oligos_seconds:.3f}s "
                f"topology={_py_topology_seconds:.3f}s "
                f"bodies={_py_bodies_seconds:.3f}s) "
                f"liborigami_uc3b={_lib_seconds:.3f}s  "
                f"speedup={_speedup:.1f}x  "
                f"(c: N={_lib_n_particles} bonds={_lib_n_bonds} "
                f"angles={_lib_n_angles} dihedrals={_lib_n_dihedrals})",
                flush=True,
            )
            misctools.time_event('liborigami benchmark complete')
        except Exception as _lib_exc:
            print(f"[liborigami] benchmark failed: {_lib_exc!r}", flush=True)

    # Resolve automatic RB routing only after origami ingestion has established
    # the rigid-body topology. One body skips inter-body relaxation; every
    # multi-body input runs the full minimize protocol. The interbody-connection
    # count is retained as a diagnostic, not used as a domain classifier.
    requested_rb_protocol = args_dict['rb']
    args_dict['rb_requested_protocol'] = requested_rb_protocol
    interbody_connection_count = new_origami.count_interbody_connections()
    resolved_rb_protocol, rb_route_reason = (
        new_origami.resolve_rigid_body_protocol(requested_rb_protocol))
    args_dict['rb_detected_body_count'] = new_origami.num_rigid_bodies
    args_dict['rb_detected_interbody_connection_count'] = (
        interbody_connection_count)
    args_dict['rb'] = resolved_rb_protocol
    args_dict['rb_route_reason'] = rb_route_reason
    args_dict['rb_single_body_auto_skip'] = (
        requested_rb_protocol == 'auto' and resolved_rb_protocol == 'skip')
    if args_dict['rb_single_body_auto_skip']:
        args_dict['rb_effective_langevin_kT'] = None
        args_dict['rb_effective_langevin_dt'] = None
    args_dict['rb_resolved_protocol'] = args_dict['rb']
    args_dict['rb_executed_protocol'] = args_dict['rb']
    args_dict['rb_auto_tier0_passed'] = None

    # Guard: the langevin-only protocol exists to reuse a canonical
    # Phase-1 endpoint. Without --cg-init-coords it would run the Langevin leg
    # from freshly built, un-minimised coordinates -- a silently meaningless
    # result rather than an error, so refuse it outright.
    if args_dict['cg'] == 'langevin' and args_dict['rb'] != 'skip':
        misctools.color_print(
            'WARNING: -cg langevin with -rb %s still runs the rigid-body stage, '
            'whose output --cg-init-coords then discards. Use -rb skip.'
            % args_dict['rb'], background_color='on_red')

    # Resolve the requested UC3B route.  The default policy reproduces the
    # historical zero-modification auto-route; ``exact`` is an opt-in for
    # protocol-factorial experiments that must honor the requested route.
    cg_route = resolve_cg_route(
        requested_protocol=args_dict['cg'],
        requested_cgnitr=args_dict['cgnitr'],
        dsdna_modification_count=new_origami.get_dsDNA_skips_inserts(),
        policy=args_dict['cg_route_policy'],
    )
    args_dict.update(cg_route.args_metadata())
    # Preserve the established resolved-value keys for all existing consumers.
    args_dict['cg'] = cg_route.resolved_protocol
    args_dict['cgnitr'] = cg_route.resolved_cgnitr

    # After route resolution, not before: the legacy policy can auto-route a
    # requested 'minimize' to 'single', which changes which flags the run can
    # honor. Checking the requested route would miss exactly that case.
    validate_parameters(args_dict, sys.argv[1:], explicit_keys)

    # Set output files
    head, tail      = os.path.split(args_dict['input'])
    root, ext       = os.path.splitext(tail)

    # ===== CONSOLE OUTPUT CAPTURE =====
    # Tee class to write to both console and file
    class Tee:
        """Write to both file and original stream."""
        def __init__(self, file_handle, original_stream):
            self.file = file_handle
            self.original = original_stream

        def write(self, data):
            self.file.write(data)
            self.file.flush()
            self.original.write(data)
            self.original.flush()

        def flush(self):
            self.file.flush()
            self.original.flush()

        def close(self):
            self.file.close()

    # Redirect stdout and stderr to capture ALL console output
    console_log_path = os.path.join(new_origami.dirs['2_logs'], 'console_output.txt')
    console_log_handle = open(console_log_path, 'w')
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = Tee(console_log_handle, original_stdout)
    sys.stderr = Tee(console_log_handle, original_stderr)

    def _restore_streams():
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        console_log_handle.close()

    atexit.register(_restore_streams)

    misctools.color_print('=== Console output capture enabled ===')
    misctools.color_print(f'Logging to: {console_log_path}')
    if same_helix_links:
        misctools.color_print(
            'SAME-HELIX LINKS: %d strand link(s) join positions on one helix '
            'up to %d slots apart (%s). The run bends the structure until '
            'they meet, as a closed ring requires. If they join copies of a '
            'repeating unit instead, cut them in the design file.' % (
                len(same_helix_links), same_helix_links[0]['span_slots'],
                describe_same_helix_links(same_helix_links)),
            background_color='on_yellow')
    if insertion_layout_report['long_sites']:
        misctools.color_print(
            'LONG INSERTIONS: %d site(s) longer than %d nt, layout=%s: %s' % (
                insertion_layout_report['long_sites'],
                insertion_layout_report['gap_max_nt'],
                insertion_layout_report['long_layout'],
                describe_insertion_sites(insertion_layout_report['events'])),
            background_color='on_yellow')
    if extreme_insertion_report['detected_sites']:
        misctools.color_print(
            'EXTREME INSERTION DETECTED: %d site(s), %d represented '
            'nucleotide(s), threshold=%d nt, policy=%s' % (
                extreme_insertion_report['detected_sites'],
                extreme_insertion_report['detected_nucleotides'],
                extreme_insertion_report['threshold_nt'],
                extreme_insertion_report['policy']),
            background_color='on_yellow')
        if extreme_insertion_report['omitted_sites']:
            misctools.color_print(
                'Running without %d extreme unpaired ssDNA loop site(s) '
                '(%d nucleotide(s)); details: %s' % (
                    extreme_insertion_report['omitted_sites'],
                    extreme_insertion_report['omitted_nucleotides'],
                    extreme_insertion_path),
                background_color='on_yellow')
        if extreme_insertion_report['retained_paired_sites']:
            misctools.color_print(
                'Retaining %d extreme paired-duplex insertion site(s); '
                'these are structural extensions, not removable ssDNA loops.'
                % extreme_insertion_report['retained_paired_sites'],
                background_color='on_yellow')
    misctools.time_event(
        'UC3B route resolved '
        f'(policy={cg_route.policy}, '
        f'requested={cg_route.requested_protocol}/{cg_route.requested_cgnitr}, '
        f'dsdna_modifications={cg_route.dsdna_modification_count}, '
        f'reason={cg_route.reason}, '
        f'resolved={cg_route.resolved_protocol}/{cg_route.resolved_cgnitr})'
    )
    # ===== END CONSOLE OUTPUT CAPTURE =====

    # Simulation output files — organized into subdirectories
    d = new_origami.dirs

    # 1_inputs
    args_filename        = os.path.join(d['1_inputs'], 'args.yaml')
    rb_params_filename   = os.path.join(d['1_inputs'], 'rb_simparams.txt')
    uc3b_params_filename = os.path.join(d['1_inputs'], 'uc3b_simparams.txt')

    # 2_logs
    message_output       = os.path.join(d['2_logs'], root+'_messages.txt')
    RB_log_filename      = os.path.join(d['2_logs'], root+'_RB.log')
    UC3B_log_filename    = os.path.join(d['2_logs'], root+'_UC3B.log')
    nlist_provenance_filename = os.path.join(d['2_logs'], 'nlist_provenance.json')
    RB_init_vmd          = os.path.join(d['2_logs'], root+'_RB_vmd.init')
    UC3B_init_vmd        = os.path.join(d['2_logs'], root+'_UC3B_vmd.init')

    # 3_snapshots
    RB_init_gsd          = os.path.join(d['3_snapshots'], root+'_RB_init.gsd')
    RB_final_filename    = os.path.join(d['3_snapshots'], root+'_RB_final.gsd')
    RB_backup_filename   = os.path.join(d['3_snapshots'], root+'_RB_backup.gsd')
    UC3B_init_gsd        = os.path.join(d['3_snapshots'], root+'_UC3B_init.gsd')
    UC3B_backup_filename = os.path.join(d['3_snapshots'], root+'_UC3B_backup.gsd')

    # Restart paths. UC3B needs its path for reading even when this invocation
    # is not writing new checkpoints.
    RB_restart_filename  = os.path.join(d['3_snapshots'], root+'_RB_restart.gsd') if args_dict['saverestart'] else None
    UC3B_restart_filename = os.path.join(d['3_snapshots'], root+'_UC3B_restart.gsd')

    # 4_gsd — phase-numbered trajectories
    RB_output_filename       = os.path.join(d['4_gsd'], root+'_phase_0.gsd')
    UC3B_output_filename     = os.path.join(d['4_gsd'], root+'_phase_1.gsd')
    UC3B_lgvn_filename       = os.path.join(d['4_gsd'], root+'_phase_2.gsd')

    # 5_pdb
    RB_init_pdb          = os.path.join(d['5_pdb'], root+'_RB_init.pdb')
    RB_init_full_pdb     = os.path.join(d['5_pdb'], root+'_RB_init_FULL.pdb')
    RB_final_pdb         = os.path.join(d['5_pdb'], root+'_RB_final.pdb')
    RB_final_full_pdb    = os.path.join(d['5_pdb'], root+'_RB_final_FULL.pdb')
    UC3B_init_pdb        = os.path.join(d['5_pdb'], root+'_UC3B_init.pdb')
    UC3B_init_full_pdb   = os.path.join(d['5_pdb'], root+'_UC3B_init_FULL.pdb')
    UC3B_final_pdb       = os.path.join(d['5_pdb'], root+'_UC3B_final.pdb')
    UC3B_final_full_pdb  = os.path.join(d['5_pdb'], root+'_UC3B_final_FULL.pdb')

    # 6_analysis
    RB_custom_log        = os.path.join(d['6_analysis'], root+'_RB_custom.csv')
    UC3B_custom_log      = os.path.join(d['6_analysis'], root+'_UC3B_custom.csv')

    # External initial states are scientific inputs, not just paths. Record
    # their bytes before a run can mutate any checkpoint in place.
    if args_dict.get('rb_init_poses'):
        if not os.path.isfile(args_dict['rb_init_poses']):
            sys.exit('--rb-init-poses file not found: %s'
                     % args_dict['rb_init_poses'])
        args_dict['rb_init_poses_sha256'] = file_sha256(
            args_dict['rb_init_poses'])
        args_dict['rb_init_pose_applied'] = False
        if args_dict.get('rb_init_guard'):
            if not os.path.isfile(args_dict['rb_init_guard']):
                sys.exit('--rb-init-guard file not found: %s'
                         % args_dict['rb_init_guard'])
            args_dict['rb_init_guard_sha256'] = file_sha256(
                args_dict['rb_init_guard'])
            try:
                guard = load_initial_pose_guard(
                    args_dict['rb_init_guard'],
                    args_dict['rb_init_poses_sha256'])
            except (OSError, ValueError, json.JSONDecodeError) as err:
                sys.exit(str(err))
            apply_initial_pose_guard_route(args_dict, guard)
        elif args_dict.get('allow_unguarded_rb_init'):
            args_dict['rb_init_pose_applied'] = True
            args_dict['rb_init_guard_decision'] = 'unguarded_evaluation'
            args_dict['rb_init_guard_passed'] = None
            args_dict['rb_route_reason'] = 'unguarded-rb-init-evaluation'
        else:
            sys.exit(
                '--rb-init-poses requires --rb-init-guard unless '
                '--allow-unguarded-rb-init is explicit')
    else:
        args_dict['rb_init_pose_applied'] = False
    if args_dict.get('cg_init_coords'):
        if not os.path.isfile(args_dict['cg_init_coords']):
            sys.exit('--cg-init-coords file not found: %s'
                     % args_dict['cg_init_coords'])
        args_dict['cg_init_coords_sha256'] = file_sha256(
            args_dict['cg_init_coords'])
    if args_dict.get('restartcg'):
        if not os.path.isfile(UC3B_restart_filename):
            sys.exit('--restartcg checkpoint not found: %s'
                     % UC3B_restart_filename)
        args_dict['cg_restart_source_sha256'] = file_sha256(
            UC3B_restart_filename)

    # Write args to args file
    misctools.write_config_file(args_filename, args_dict)
    requested_status = {
        'rb_requested_protocol': args_dict.get(
            'rb_requested_protocol', args_dict['rb']),
        'rb_resolved_protocol': args_dict['rb'],
        'rb_executed_protocol': args_dict['rb_executed_protocol'],
        'rb_detected_body_count': args_dict['rb_detected_body_count'],
        'rb_detected_interbody_connection_count': args_dict[
            'rb_detected_interbody_connection_count'],
        'rb_route_reason': args_dict['rb_route_reason'],
        'rb_init_guard_decision': args_dict.get('rb_init_guard_decision'),
        'rb_init_pose_applied': args_dict['rb_init_pose_applied'],
        'rb_steps_per_iteration': args_dict['rbnsteps'],
        'rb_final_steps': args_dict['rbfsteps'],
        'cg_requested_protocol': args_dict.get(
            'cg_requested_protocol', args_dict['cg']),
        'cg_resolved_protocol': args_dict['cg'],
        'cg_steps_per_iteration': args_dict['cgnsteps'],
        'cg_final_steps': args_dict['cgfsteps'],
    }
    write_run_status(args_dict['output'], 'running', 'startup',
                     requested=requested_status)
    atexit.register(fail_running_run, args_dict['output'])

    # Prepare for Rigid-Body simulation
    new_origami.prepare_RB_rigid_body_centers()
    new_origami.prepare_RB_rigid_body_particles()
    new_origami.prepare_RB_harmonic_bonds()
    new_origami.prepare_RB_dummy_bonds()
    new_origami.prepare_RB_special_bonds()
    new_origami.prepare_UC3B_PDB_particles()
    misctools.time_event('origami prepare_RB_* + UC3B_PDB_particles')

    # If full atom option is ON
    if args_dict['fullatom']:
        new_origami.prepare_FULL_PDB_particles()

    # Check the topology of the interbody bonds
    # new_origami.check_interbody_connections()

    # Fast path: skip the heavy RB HOOMD topology build whenever the RB
    # protocol would be a no-op anyway (single-body design, or user passed
    # -rb skip). The RB HOOMD build (~29s locally, ~3s on H100) produces an
    # init GSD that's immediately read back into the same Python objects
    # without any simulation in between. The UC3B output is bit-equivalent.
    # We still keep the lightweight RB_simulation
    # setup + HOOMD context initialization (0.16s) because UC3B's
    # reinitialize_relax_md() relies on an already-initialized HOOMD context.
    will_skip_rb = len(new_origami.rigid_bodies) == 1 or args_dict['rb'] == 'skip'
    if will_skip_rb:
        misctools.time_event(f'RB HOOMD build: auto-skipped (n_rigid_bodies={len(new_origami.rigid_bodies)}, rb={args_dict["rb"]})')

    # The fast RB-skip path used to bypass the only --nosimulation check and
    # proceed into a real CG run. Keep the established non-skip setup behavior,
    # but make the option authoritative on this path too.
    if will_skip_rb and args_dict['nosimulation']:
        sys.exit('No simulation run will be performed!')

    # Unified fast-first execution path (--mode auto|neural|geometric).
    # Runs BEFORE RB GPU context initialization so CPU-only containers and Colab
    # runtimes can complete fast predictions without a GPU. In --mode auto
    # (default), any QC failure or missing optional ML dependency escalates
    # cleanly to the full HOOMD-blue RB + 2M-step Langevin protocol below.
    _run_fast_first = (
        args_dict.get('mode', 'auto') in ('auto', 'neural', 'geometric')
        and not args_dict.get('restart')
        and not args_dict.get('restartcg')
        and not args_dict.get('nosimulation')
        and args_dict.get('cg') != 'skip'
        and not args_dict.get('cg_init_coords')
        and not args_dict.get('rb_init_poses')
    )
    if _run_fast_first:
        _fast_mode = args_dict['mode']
        _s0_gsd = os.path.join(d['3_snapshots'], f'{root}_S0_init.gsd')
        _fast_dir = os.path.join(new_origami.output_directory, 'fast_stage')
        _orig_nuc_coords = [
            (n, n.position.copy() if hasattr(n.position, 'copy') else list(n.position))
            for n in getattr(new_origami, 'nucleotides', [])
        ]
        _fast_res = None
        _fast_err = None
        try:
            _prepare_uc3b_topology(new_origami, args_dict)
            _s0_sim = new_origami.UC3B_simulation
            _s0_sim.origami = new_origami
            _s0_sim.set_dihedral_form(args_dict['cgdihedralform'])
            _s0_sim.set_xo_dihedral_form(args_dict['cg_xo_dihedral_form'])
            _s0_sim.initialize_relax_md(args_dict['gpu'], True, args_dict['verbose'], message_output)
            _s0_sim.determine_box_dimensions()
            _s0_sim.make_snapshot()
            _s0_sim.initialize_particles()
            _s0_sim.expand_simulation(1.0)
            _s0_sim.center_particles()
            _s0_sim.create_harmonic_bonds()
            _s0_sim.create_harmonic_angles()
            _s0_sim.create_harmonic_dihedrals()
            _s0_sim.make_init_gsd(_s0_gsd)
            misctools.time_event('Unified fast-mode S0 GSD generated')

            from origamisimulations.fast import run_fast_single
            _lat = str(
                args_dict.get('release_lattice')
                or getattr(new_origami, 'grid_type', None)
                or args_dict.get('lattice')
                or 'honeycomb'
            ).lower()
            if 'sq' in _lat:
                _lat = 'square'
            else:
                _lat = 'honeycomb'
            _fast_res = run_fast_single(
                s0_gsd=_s0_gsd,
                out_dir=_fast_dir,
                lattice=_lat,
                mode=_fast_mode,
                rb_flag=args_dict.get('fast_rb', 'auto'),
                weights_dir=args_dict.get('weights_dir'),
                fire_threads=args_dict.get('fire_threads', 8),
            )
        except Exception as _exc:
            _fast_err = _exc
            if _fast_mode != 'auto':
                raise

        if _fast_res is not None and (_fast_res.get('qc_pass') or _fast_mode in ('neural', 'geometric')):
            import json as _json, shutil as _shutil
            _fast_final_gsd = os.path.join(d['4_gsd'], f'{root}_fast_final.gsd')
            _shutil.copy2(_fast_res['s3_gsd'], _fast_final_gsd)
            try:
                new_origami.update_from_UC3B_simulation(_fast_final_gsd)
                new_origami.update_UC3B_PDB_particles()
                new_origami.export_UC3B_PDB(UC3B_final_pdb)
            except Exception as _pdb_err:
                print(f'[UC3B fast] Warning: PDB export skipped ({_pdb_err})')
            _summary_path = os.path.join(d['6_analysis'], 'fast_summary.json')
            os.makedirs(d['6_analysis'], exist_ok=True)
            with open(_summary_path, 'w') as _sf:
                _json.dump(_fast_res, _sf, indent=2)
            print(
                f"[UC3B fast] mode={_fast_mode} regime={_fast_res['regime']} "
                f"qc_pass={_fast_res['qc_pass']} crushed={_fast_res['s3_crushed']} "
                f"stretched={_fast_res['s3_stretched']} pose={_fast_res['pose_sec']}s "
                f"fire={_fast_res['fire_sec']}s total={_fast_res['total_sec']}s -> {_fast_final_gsd}"
            )
            requested_status['unified_mode'] = _fast_mode
            requested_status['fast_regime'] = _fast_res['regime']
            requested_status['fast_qc_pass'] = _fast_res['qc_pass']
            write_run_status(
                args_dict['output'], 'completed', f"fast_{_fast_res['regime']}",
                actual_timestep=10000, requested=requested_status)
            misctools.time_event('script end (unified fast mode)')
            return
        else:
            _reason = str(_fast_err) if _fast_err is not None else (
                f"crushed={_fast_res.get('s3_crushed')} stretched={_fast_res.get('s3_stretched')}"
            )
            print(f'[UC3B auto] Fast mode did not pass QC ({_reason}); escalating to full HOOMD-blue physics protocol.')
            for _n, _p in _orig_nuc_coords:
                _n.position = _p.copy() if hasattr(_p, 'copy') else list(_p)

    # Initialize RB simulation (lightweight setup — needed even in fast path
    # for HOOMD context init and map2origami state)
    RB_simulation         = new_origami.RB_simulation
    RB_simulation.origami = new_origami
    if args_dict['rb_init_pose_applied']:
        initial_state = RB_simulation.load_initial_pose_gsd(
            args_dict['rb_init_poses'])
        args_dict['rb_init_pose_particle_count'] = initial_state[
            'particle_count']
        args_dict['rb_init_pose_rigid_body_count'] = initial_state[
            'rigid_body_count']
        misctools.time_event(
            'RB external pose state loaded '
            '(particles=%d, rigid_bodies=%d)' % (
                initial_state['particle_count'],
                initial_state['rigid_body_count']))
    RB_simulation.set_wall_time(args_dict['maxhours'])
    RB_simulation.determine_box_dimensions(args_dict['boxscale'])
    RB_simulation.set_box_dimensions()
    RB_simulation.random_seed = args_dict['seed']
    RB_simulation.heavy_logs = not args_dict['lightlogs']
    RB_simulation.rb_fire_max_displacement = args_dict['rb_fire_max_displacement']
    RB_simulation.rb_inertia = args_dict['rb_inertia']
    RB_simulation.initialize_relax_md(args_dict['gpu'], args_dict['cpu'], args_dict['verbose'], message_output)
    misctools.time_event('RB_simulation.initialize_relax_md (HOOMD device+context)')
    if RB_restart_filename:
        RB_simulation.set_restart_gsd(RB_restart_filename)
    RB_simulation.set_movie_gsd(RB_output_filename)
    RB_simulation.set_backup_gsd(RB_backup_filename)
    RB_simulation.assign_soft_bodies()
    RB_simulation.estimate_spherical_proj_params()
    RB_simulation.set_skiprbfinal(args_dict['skiprbfinal'])

    # Read simulation parameters
    RB_simulation.read_sim_parameters(rb_sim_parameters)

    # RB simulation part: skipped entirely in fast path
    if not will_skip_rb:

        # Start RB simulation. Existing output never substitutes for an
        # explicitly requested run.
        RB_simulation.make_snapshot()
        RB_simulation.initialize_particles()

        # Create particles and bonds
        RB_simulation.create_rigid_bodies()
        RB_simulation.create_harmonic_bonds()
        RB_simulation.create_dummy_bonds()
        RB_simulation.create_special_pair_bonds()
        RB_simulation.create_special_harmonic_bonds()
        misctools.time_event('RB create_rigid_bodies/bonds (HOOMD topology build)')

        # Store dump settings
        RB_simulation.dump_settings(overwrite_movie=True)

        # Set particle diameters
        RB_simulation.set_particle_diameter()

        # Write simulation parameters
        RB_simulation.write_simulation_parameters(rb_params_filename)

        # Set logger (RB simulation has no angles or dihedrals)
        RB_simulation.set_logger(RB_log_filename, include_angles=False, include_dihedrals=False)

        # Set custom logger for protocol-specific variables
        RB_simulation.setup_custom_logger(RB_custom_log)

        # Export init PDB
        new_origami.export_UC3B_PDB(RB_init_pdb)

        # Full atom export
        if args_dict['fullatom']:
            new_origami.export_FULL_PDB(RB_init_full_pdb)

        # Quit early if no simulation
        if args_dict['nosimulation']:
            sys.exit('No simulation run will be performed!')

        # Set IMD
        if args_dict['vmd']:
            RB_simulation.set_imd(imd_port=args_dict['rbport'])
            # Write VMD init
            RB_simulation.make_init_vmd(RB_init_vmd, imd_port=args_dict['rbport'])
            # Write vmd init file
            RB_simulation.start_vmd(RB_init_pdb)

        RB_simulation.expand_simulation(1.0)

        # Set particle colors
        RB_simulation.log_particle_colors()

        # Make init gsd file
        RB_simulation.make_init_gsd(RB_init_gsd)

        # Take snapshot of the system
        RB_simulation.take_snapshot()

        misctools.time_event(f'RB protocol start (n_rigid_bodies={len(new_origami.rigid_bodies)}, mode={args_dict["rb"]})')
        # Apply folding protocol
        try:
            if len(new_origami.rigid_bodies) == 1 or args_dict['rb'] == 'skip':
                None
            elif args_dict['rb'] == 'single':
                RB_simulation.single_step_protocol(box_scale=args_dict['rbljscale'],
                                                   buffer_distance=args_dict['rbljbuffer'],
                                                   simulation_steps=args_dict['rbnsteps'],
                                                   final_steps=args_dict['rbfsteps'],
                                                   langevin_kT=effective_rb_kT,
                                                   langevin_dt=effective_rb_dt)
            elif args_dict['rb'] == 'multi':
                RB_simulation.multi_body_protocol(box_scale=args_dict['rbljscale'],
                                                  buffer_distance=args_dict['rbljbuffer'],
                                                  num_steps=args_dict['rbnitr'],
                                                  bond_tolerance=args_dict['rbcutoff'],
                                                  simulation_steps=args_dict['rbnsteps'],
                                                  final_steps=args_dict['rbfsteps'],
                                                  langevin_kT=args_dict['rblangevinkT'],
                                                  langevin_dt=args_dict['rblangevindt'],
                                                  sphere_wall_mult=args_dict['rbspherewallmult'])
            elif args_dict['rb'] == 'minimize':
                RB_simulation.minimize_protocol(box_scale=args_dict['rbljscale'],
                                                buffer_distance=args_dict['rbljbuffer'],
                                                num_steps=args_dict['rbnitr'],
                                                bond_tolerance=args_dict['rbcutoff'],
                                                simulation_steps=args_dict['rbnsteps'],
                                                final_steps=args_dict['rbfsteps'],
                                                sphere_wall_mult=args_dict['rbspherewallmult'],
                                                rescue_kT=args_dict['rbrescuekT'],
                                                rescue_steps=args_dict['rbrescuesteps'],
                                                rescue_dt=args_dict['rbrescuedt'])
            else:
                raise RuntimeError(
                    'Unresolved rigid-body protocol reached execution: %r' %
                    args_dict['rb'])
        except RuntimeError as rb_error:
            if not (args_dict.get('rb_inertia_fallback')
                    and args_dict['rb'] in ('single', 'multi', 'minimize')):
                raise
            print('[rb-inertia] rigid-body stage failed with unit inertia (%s); '
                  'starting over with geometric inertia' % rb_error, flush=True)
            sys.stderr.flush()
            os.execv(sys.executable, [sys.executable] + sys.argv
                     + ['--rb-inertia', 'principal'])

        requested_status['rb_executed_protocol'] = args_dict[
            'rb_executed_protocol']
        requested_status['rb_auto_tier0_passed'] = args_dict[
            'rb_auto_tier0_passed']
        # Persist route selection before any RB-only return or later CG error.
        misctools.write_config_file(args_filename, args_dict)
        misctools.time_event('RB protocol done')
        # Store the final snapshot
        RB_simulation.make_init_gsd(RB_final_filename)
        misctools.time_event('RB make_init_gsd (write final GSD)')

        if args_dict['vmd']:
            # Kill vmd
            RB_simulation.kill_vmd()

            # Disable IMD
            RB_simulation.disable_imd()

        # Disable logger
        RB_simulation.disable_logger()
        RB_simulation.close_custom_logger()
        misctools.time_event('RB logger close')

        if getattr(RB_simulation, 'walltime_hit', False):
            write_run_status(
                args_dict['output'], 'timeout', 'rb',
                actual_timestep=getattr(RB_simulation, 'num_steps', 0),
                reason='HOOMD_WALLTIME_STOP', requested=requested_status)
            raise SystemExit(75)

    # Update Origami particle positions, velocities and quaternions
    if not will_skip_rb:
        new_origami.update_from_RB_simulation(RB_final_filename)
        misctools.time_event('update_from_RB_simulation (read GSD → Python)')
    new_origami.center_origami()

    # Shift the rigid bodies to create some space between parts
    new_origami.expand_bodies(scale=1.1)
    new_origami.determine_box_dimensions()
    misctools.time_event('center_origami + expand_bodies + box dims')

    # Export final PDB
    new_origami.update_UC3B_PDB_particles()
    misctools.time_event('update_UC3B_PDB_particles')
    new_origami.export_UC3B_PDB(RB_final_pdb)
    misctools.time_event('export_UC3B_PDB (RB final PDB write)')

    # Full atom option
    if args_dict['fullatom']:
        new_origami.update_FULL_PDB_particles()
        new_origami.export_FULL_PDB(RB_final_full_pdb)

    # RB-only short-circuit. The RB final GSD (line 709) and UC3B PDB (line
    # 738) are already written; skip UC3B prep, simulation, and diagnostic
    # plotting. Used by RB-landscape sweeps.
    if args_dict['cg'] == 'skip':
        for stale_cg_output in (UC3B_output_filename, UC3B_lgvn_filename):
            if os.path.isfile(stale_cg_output):
                os.remove(stale_cg_output)
        write_run_status(
            args_dict['output'], 'completed', 'rb-only',
            actual_timestep=getattr(RB_simulation, 'num_steps', 0),
            requested=requested_status)
        misctools.time_event('script end (RB-only, -cg skip)')
        return

    # Prepare for UC3B simulation
    _prepare_uc3b_topology(new_origami, args_dict)
    misctools.time_event('origami prepare_UC3B_* (bonds/angles/dihedrals)')

    # Optional UC3B starting coordinates. Loads POSITIONS ONLY from a
    # GSD into the origami nucleotides, leaving every other step of the normal
    # path untouched -- make_snapshot/initialize_particles below then build the
    # system from these coordinates and create_harmonic_bonds builds topology
    # exactly as it always does.
    #
    # Must run AFTER prepare_UC3B_particles (which builds map2origami, the
    # particle -> nucleotide map update_from_UC3B_simulation indexes) and BEFORE
    # make_snapshot. Default None, so an un-flagged run is unchanged.
    if args_dict.get('cg_init_coords'):
        coords_gsd = args_dict['cg_init_coords']
        if not os.path.isfile(coords_gsd):
            sys.exit('--cg-init-coords file not found: %s' % coords_gsd)
        # Two updates are required, and doing only the first is a SILENT no-op:
        #   1. the nucleotide objects, which feed PDB export and reference frames
        #   2. UC3B_simulation.particle_positions, the flat array that
        #      initialize_particles() actually writes into the HOOMD snapshot
        # prepare_UC3B_particles() snapshotted (2) from the nucleotides above,
        # before this point, so updating only (1) leaves the simulation starting
        # from the original coordinates while every log line claims otherwise.
        # Re-running prepare_UC3B_particles() is NOT the fix: it re-creates
        # origami.UC3B_simulation, discarding the bond/angle/dihedral lists built
        # by the prepare_UC3B_* calls above.
        import gsd.hoomd as _gsd_hoomd
        import numpy as _np
        new_origami.update_from_UC3B_simulation(coords_gsd)
        _cg_sim = new_origami.UC3B_simulation
        with _gsd_hoomd.open(name=coords_gsd, mode='r') as _t:
            _pos = _np.array(_t[-1].particles.position)
        if len(_pos) != len(_cg_sim.particle_positions):
            sys.exit('--cg-init-coords particle count %d != design particle count %d'
                     % (len(_pos), len(_cg_sim.particle_positions)))
        # GSD particle order is the UC3B particle_id order: sim_prep appends to
        # particle_positions in the same loop that assigns map2origami[particle_id].
        _cg_sim.particle_positions = [_pos[i] for i in range(len(_pos))]
        misctools.time_event('UC3B init coords loaded from %s (%d particles)'
                             % (coords_gsd, len(_pos)))

    # Start the UC3B simulation
    UC3B_simulation         = new_origami.UC3B_simulation
    UC3B_simulation.origami = new_origami
    UC3B_simulation.random_seed = args_dict['seed']
    UC3B_simulation.heavy_logs = not args_dict['lightlogs']
    # The CLI limit covers the complete RB + CG invocation. HOOMD 7 no longer
    # consumes HOOMD_WALLTIME_STOP, so the new CG Simulation object must
    # inherit the original absolute deadline used by the Python run wrapper.
    UC3B_simulation.set_wall_time_deadline(
        RB_simulation._walltime_deadline)
    # Must precede set_harmonic_dihedrals() -- the table is built from this callback
    UC3B_simulation.set_dihedral_form(args_dict['cgdihedralform'])
    UC3B_simulation.set_xo_dihedral_form(args_dict['cg_xo_dihedral_form'])
    UC3B_simulation.initialize_relax_md(
        args_dict['gpu'], args_dict['cpu'],
        args_dict['verbose'], message_output)
    misctools.time_event('UC3B initialize_relax_md (HOOMD device+simulation)')
    UC3B_simulation.determine_box_dimensions()
    if args_dict['saverestart']:
        UC3B_simulation.set_restart_gsd(UC3B_restart_filename)
    UC3B_simulation.set_movie_gsd(UC3B_output_filename)
    UC3B_simulation.set_backup_gsd(UC3B_backup_filename)
    UC3B_simulation.set_langevin_movie_gsd(UC3B_lgvn_filename)
    UC3B_simulation.set_UC3B_pdb_file(UC3B_final_pdb)
    UC3B_simulation.set_temperature(args_dict['cgtemp'])
    UC3B_simulation.fire_ftol = args_dict['cgftol']
    # Phase-1 speed controls. Both default to preserving historical behavior:
    # a 1000-step chunk and no criterion sampling.
    if args_dict.get('cg_unit_steps'):
        UC3B_simulation.unit_steps = args_dict['cg_unit_steps']
    UC3B_simulation.fire_criteria_period = args_dict.get(
        'cg_fire_criteria_period') or 0
    UC3B_simulation.historical_rmsd_exit_nm = args_dict.get(
        'cg_historical_rmsd_exit_nm')
    # FIRE 2.0 scalar parameter overrides. Stored as a dict so
    # set_nve_simulation_settings can spread them into mode_minimize_fire(...).
    # Any None entries fall through to HOOMD's stock defaults.
    UC3B_simulation.fire_overrides = {
        'alpha_start':    args_dict.get('cgfire_alpha_start'),
        'Nmin':           args_dict.get('cgfire_nmin'),
        'finc':           args_dict.get('cgfire_finc'),
        'fdec':           args_dict.get('cgfire_fdec'),
        'falpha':         args_dict.get('cgfire_falpha'),
        'wtol':           args_dict.get('cgfire_wtol'),
        'etol':           args_dict.get('cgfire_etol'),
        'min_steps':      args_dict.get('cgfire_min_steps'),
        # FIRE 2.0 (Guénolé 2020) patch flags. Available only with a HOOMD
        # build that carries the FIRE 2.0 patch.
        # set_nve filters None entries so the kwargs don't reach
        # mode_minimize_fire at all when unset, preserving stock-HOOMD compat.
        'half_step_back': args_dict.get('cgfire_half_step_back') if args_dict.get('cgfire_half_step_back') else None,
        'n_delay':        args_dict.get('cgfire_n_delay'),
        'deltaT_min':     args_dict.get('cgfire_dt_min'),
    }
    # Per-type bead mass preconditioning. None entries leave HOOMD's
    # stock mass=1.0 in place. Applied at snapshot init in initialize_particles.
    UC3B_simulation.mass_overrides = {
        'P': args_dict.get('cgmass_P'),
        'B': args_dict.get('cgmass_B'),
    }
    UC3B_simulation.quench_enabled = args_dict['cgquench']
    # Telemetry flag — enables HOOMD profile=True on
    # production Langevin chunks. See base Simulation.run_upto and the CG
    # folding_protocol_run_upto loop in cg/integrators/integration_methods.py.
    UC3B_simulation.profile_langevin = args_dict.get('cgprofile', False)
    UC3B_simulation.legacy_langevin_rng = args_dict.get(
        'cg_legacy_rng', False)
    UC3B_simulation.legacy_snapshot_rounding = not args_dict.get(
        'cg_native_snapshot_precision', False)
    UC3B_simulation.langevin_gamma_scale = args_dict.get(
        'cg_langevin_gamma_scale', 1.0)
    UC3B_simulation.anneal_schedule = args_dict['cganneal']
    UC3B_simulation.anneal_tmin = args_dict['cganneal_tmin']
    UC3B_simulation.select_frames = args_dict['cgselect']
    UC3B_simulation.cycle_strategy = args_dict['cgcycle']
    UC3B_simulation.cycle_n = args_dict['cgcycle_n']
    UC3B_simulation.cycle_steps = args_dict['cgcycle_steps']
    UC3B_simulation.cycle_kT_high = args_dict['cgcycle_kthigh']
    UC3B_simulation.cycle_decay = args_dict['cgcycle_decay']
    _apply_cg_converge_settings(UC3B_simulation, args_dict)
    # Full atom option
    if args_dict['fullatom']:
        UC3B_simulation.set_FULL_pdb_file(UC3B_final_full_pdb)

    # Restore a complete live checkpoint, or build a fresh system. A requested
    # restart is never allowed to fall through silently to fresh coordinates.
    restarting_cg = bool(args_dict['restartcg'])
    fresh_start_positions = None
    if restarting_cg:
        if not os.path.isfile(UC3B_restart_filename):
            sys.exit('--restartcg checkpoint not found: %s' % UC3B_restart_filename)
        UC3B_simulation.init_from_gsd(UC3B_restart_filename)
        cg_initial_state_file = UC3B_restart_filename
    else:
        # Preserve the exact requested starting coordinates for CUDA retries.
        # Protocol execution updates the origami's nucleotide coordinates, so
        # rebuilding later from that mutable object is not equivalent to
        # retrying the original run.
        fresh_start_positions = [
            position.copy() for position in UC3B_simulation.particle_positions
        ]
        UC3B_simulation.make_snapshot()
        UC3B_simulation.initialize_particles()
        UC3B_simulation.expand_simulation(1.0)
        UC3B_simulation.make_init_gsd(UC3B_init_gsd)
        UC3B_simulation.center_particles()
        cg_initial_state_file = UC3B_init_gsd

    # Export final PDB
    new_origami.update_from_UC3B_simulation(cg_initial_state_file)
    new_origami.update_UC3B_PDB_particles()
    new_origami.export_UC3B_PDB(UC3B_init_pdb)

    # Full atom option
    if args_dict['fullatom']:
        new_origami.update_FULL_PDB_particles()
        new_origami.export_FULL_PDB(UC3B_init_full_pdb)

    if not restarting_cg:
        UC3B_simulation.create_harmonic_bonds()
        UC3B_simulation.create_harmonic_angles()
        UC3B_simulation.create_harmonic_dihedrals()

    UC3B_simulation.set_harmonic_bonds()
    UC3B_simulation.set_harmonic_angles()
    UC3B_simulation.set_harmonic_dihedrals()
    misctools.time_event('UC3B create/set harmonic bonds/angles/dihedrals')

    # Set particle diameters
    UC3B_simulation.set_particle_diameter()

    # Fresh output replaces any stale trajectory; a restart appends from the
    # checkpoint timestep instead of destroying the trajectory it continues.
    # Phase 2 is opened lazily only when a terminal Langevin leg runs. Remove
    # an older phase-2 file up front on a fresh run, otherwise a new
    # ``-cgfsteps 0`` result can silently retain (and analysis will prefer) a
    # trajectory from a previous invocation of the same output directory.
    if not restarting_cg and os.path.isfile(UC3B_lgvn_filename):
        os.remove(UC3B_lgvn_filename)
    UC3B_simulation.dump_settings(overwrite_movie=not restarting_cg,
                                  save_period=args_dict['cg_gsd_period'])

    # Derived DNA defaults < detected/explicit lattice geometry < cgparams.
    _apply_cg_geometry(UC3B_simulation, new_origami, args_dict)

    # Apply user cgparams overrides, nickfactor and nodihedral, then commit to
    # the live tables (see _resolve_cg_parameters for the two modes).
    _resolve_cg_parameters(UC3B_simulation, uc3b_sim_parameters, args_dict)

    UC3B_simulation.write_simulation_parameters(uc3b_params_filename)

    # Set neighbor list parameters
    requested_cgrbuff = args_dict['cgrbuff']
    UC3B_simulation.nlist_r_buff = args_dict['cgrbuff']
    UC3B_simulation.nlist_check_period = args_dict['cgcheck']
    UC3B_simulation.nlist_nmax_cap = args_dict['cgnmaxcap']
    UC3B_simulation.configure_nlist_provenance(
        nlist_provenance_filename,
        requested_r_buff=requested_cgrbuff,
        attempt_r_buff=args_dict['cgrbuff'],
        python_backoff_count=0,
        nmax_cap=args_dict['cgnmaxcap'],
        check_period=args_dict['cgcheck'])

    # Set lj potentials.
    # For large systems, defer to the protocol — creating the nlist here
    # causes cell list errors when the first minimize triggers a build with
    # overlapping particles in a large box.
    UC3B_simulation.determine_dimensions()
    _uc3b_extent = max(UC3B_simulation.current_Lmax)
    if _uc3b_extent <= 50.0:
        UC3B_simulation.set_lj_potentials()
    else:
        misctools.color_print('UC3B LJ: deferred to protocol (extent=%.1f nm)' % _uc3b_extent)
        UC3B_simulation._lj_deferred = True

    # Set logger
    UC3B_simulation.set_logger(UC3B_log_filename)

    # Set custom logger for protocol-specific variables
    UC3B_simulation.setup_custom_logger(UC3B_custom_log)

    # Take a snapshot
    UC3B_simulation.take_snapshot()

    # Log particle colors and cadnano metadata. The logger writes the current
    # GSD frame directly, without the former run(1), so it is safe for large
    # overlapping systems with deferred neighbor lists. The sidecar is also
    # written so every result directory has a deterministic metadata source.
    # Consumers
    # (analysis/rmsd_io.py:load_cadnano_map_from_gsd) try GSD log keys first
    # and fall back to this sidecar — either path works.
    import numpy as np
    N = UC3B_simulation.simulation.state.N_particles
    _particle_colors = new_origami.prepare_CG_particle_colors(N)
    _cadnano_arrays = new_origami.prepare_CG_particle_cadnano_map(N)
    sidecar = os.path.join(args_dict['output'], '2_logs', 'init_metadata.npz')
    np.savez(sidecar,
             colors=_particle_colors,
             cadnano_vh=_cadnano_arrays['particles/cadnano_vh'],
             cadnano_idx=_cadnano_arrays['particles/cadnano_idx'],
             cadnano_dir=_cadnano_arrays['particles/cadnano_dir'],
             is_dsdna=_cadnano_arrays['particles/is_dsdna'])
    misctools.color_print('Saved init metadata to %s (%d particles)' % (sidecar, N))
    UC3B_simulation.log_particle_colors()

    # Set IMD
    if args_dict['vmd']:
        UC3B_simulation.set_imd(imd_port=args_dict['cgport'])
        # Write VMD init
        UC3B_simulation.make_init_vmd(UC3B_init_vmd, imd_port=args_dict['cgport'])
        # Write vmd init file
        UC3B_simulation.start_vmd(UC3B_init_pdb)

    # Expand the system to prevent particle collisions if the system is a single body structure
    if len(new_origami.rigid_bodies) == 1:
        UC3B_simulation.expand_simulation(1.0)

    misctools.time_event(f'UC3B protocol start (mode={args_dict["cg"]}, nitr={args_dict["cgnitr"]}, nsteps={args_dict["cgnsteps"]}, fsteps={args_dict["cgfsteps"]})')

    # Apply the coarse-grained protocol with auto-backoff only when the
    # exception identifies an unambiguous CUDA allocation failure.
    max_retries = 3
    backoff_factor = 0.8
    for attempt in range(max_retries + 1):
        try:
            if args_dict['cg'] == 'multi':
                # Pass --cgdt through. None preserves the 0.0001 default.
                multi_dt = args_dict.get('cgdt')
                multi_dt = 0.0001 if multi_dt is None else multi_dt
                UC3B_simulation.multi_step_simulate_protocol(box_scale=args_dict['cgljscale'],
                                                             buffer_distance=args_dict['cgljbuffer'],
                                                             num_steps=args_dict['cgnitr'],
                                                             simulation_steps=args_dict['cgnsteps'],
                                                             final_steps=args_dict['cgfsteps'],
                                                             dt=multi_dt,
                                                             langevin_dt=args_dict.get('cglangevindt'))
            elif args_dict['cg'] == 'single':
                single_dt = args_dict.get('cgdt')
                single_dt = 0.001 if single_dt is None else single_dt
                UC3B_simulation.single_step_protocol(box_scale=args_dict['cgljscale'],
                                                     buffer_distance=args_dict['cgljbuffer'],
                                                     num_steps=args_dict['cgnitr'],
                                                     simulation_steps=args_dict['cgnsteps'],
                                                     final_steps=args_dict['cgfsteps'],
                                                     dt=single_dt,
                                                     langevin_dt=args_dict.get('cglangevindt'))
            elif args_dict['cg'] == 'minimize':
                cg_dt = args_dict.get('cgdt')
                cg_dt = 0.001 if cg_dt is None else cg_dt
                if args_dict.get('cgfast'):
                    UC3B_simulation.fast_minimize_protocol(
                        box_scale=args_dict['cgljscale'],
                        buffer_distance=args_dict['cgljbuffer'],
                        simulation_steps=args_dict['cgnsteps'],
                        final_steps=args_dict['cgfsteps'],
                        dt=cg_dt,
                        langevin_dt=args_dict.get('cglangevindt'))
                else:
                    UC3B_simulation.multi_step_minimize_protocol(
                        box_scale=args_dict['cgljscale'],
                        buffer_distance=args_dict['cgljbuffer'],
                        num_steps=args_dict['cgnitr'],
                        simulation_steps=args_dict['cgnsteps'],
                        final_steps=args_dict['cgfsteps'],
                        dt=cg_dt,
                        langevin_dt=args_dict.get('cglangevindt'),
                        skip_dihedral_staging=args_dict.get('cgskipdihedstaging', False),
                        skip_far_ramp=args_dict.get('cgskipfarramp', False),
                        skip_elec_ramp=args_dict.get('cgskipelecramp', False),
                        far_ramp_steps=args_dict.get('cgfarrampsteps'),
                        split_far_ramp=args_dict.get('cgsplitfarramp', False),
                        final_force_steps=args_dict.get('cg_final_force_steps'),
                        elec_ramp_frac=args_dict.get('cgelecrampfrac'),
                        force_lj_ramp=args_dict.get('cg_force_lj_ramp', False))
            elif args_dict['cg'] == 'langevin':
                UC3B_simulation.langevin_only_protocol(
                    box_scale=args_dict['cgljscale'],
                    buffer_distance=args_dict['cgljbuffer'],
                    final_steps=args_dict['cgfsteps'],
                    langevin_dt=args_dict.get('cglangevindt'))
            elif args_dict['cg'] == 'short':
                short_dt = args_dict.get('cgdt')
                short_dt = 0.001 if short_dt is None else short_dt
                UC3B_simulation.short_protocol(box_scale=args_dict['cgljscale'],
                                               buffer_distance=args_dict['cgljbuffer'],
                                               simulation_steps=args_dict['cgnsteps'],
                                               final_steps=args_dict['cgfsteps'],
                                               dt=short_dt,
                                               langevin_dt=args_dict.get('cglangevindt'))
            misctools.time_event('UC3B protocol done')
            break  # success
        except RuntimeError as err:
            # A fresh attempt can be rebuilt from the immutable coordinates
            # captured above and can replace its failed trajectory. A restart
            # cannot: its checkpoint dumper may already have advanced the
            # source file and append mode may already contain failed-attempt
            # frames. Retrying that in place would create a branched history.
            if should_retry_cuda_oom(
                    err, attempt, max_retries, restarting_cg):
                new_rbuff = args_dict['cgrbuff'] * backoff_factor
                misctools.color_print(
                    f'AUTO-BACKOFF: r_buff {args_dict["cgrbuff"]:.3f} -> {new_rbuff:.3f} '
                    f'(attempt {attempt+1}/{max_retries})',
                    background_color='on_red')
                args_dict['cgrbuff'] = new_rbuff

                # Reinitialize the HOOMD context and rebuild the UC3B system.
                # Topology comes from the origami rather than from
                # UC3B_init.gsd, which is written before topology exists.
                _restore_origami_cg_positions(
                    UC3B_simulation, fresh_start_positions)
                UC3B_simulation = _prepare_uc3b_topology(new_origami, args_dict)
                UC3B_simulation.origami = new_origami
                UC3B_simulation.random_seed = args_dict['seed']
                UC3B_simulation.heavy_logs = not args_dict['lightlogs']
                UC3B_simulation.set_dihedral_form(args_dict['cgdihedralform'])
                UC3B_simulation.set_xo_dihedral_form(args_dict['cg_xo_dihedral_form'])
                UC3B_simulation.initialize_relax_md(
                    args_dict['gpu'], args_dict['cpu'],
                    args_dict['verbose'], message_output)
                UC3B_simulation.determine_box_dimensions()
                if args_dict['saverestart']:
                    UC3B_simulation.set_restart_gsd(UC3B_restart_filename)
                UC3B_simulation.set_movie_gsd(UC3B_output_filename)
                UC3B_simulation.set_backup_gsd(UC3B_backup_filename)
                UC3B_simulation.set_langevin_movie_gsd(UC3B_lgvn_filename)
                UC3B_simulation.set_UC3B_pdb_file(UC3B_final_pdb)
                UC3B_simulation.set_temperature(args_dict['cgtemp'])
                UC3B_simulation.fire_ftol = args_dict['cgftol']
                if args_dict.get('cg_unit_steps'):
                    UC3B_simulation.unit_steps = args_dict['cg_unit_steps']
                UC3B_simulation.fire_criteria_period = args_dict.get(
                    'cg_fire_criteria_period') or 0
                UC3B_simulation.fire_overrides = {
                    'alpha_start':    args_dict.get('cgfire_alpha_start'),
                    'Nmin':           args_dict.get('cgfire_nmin'),
                    'finc':           args_dict.get('cgfire_finc'),
                    'fdec':           args_dict.get('cgfire_fdec'),
                    'falpha':         args_dict.get('cgfire_falpha'),
                    'wtol':           args_dict.get('cgfire_wtol'),
                    'etol':           args_dict.get('cgfire_etol'),
                    'min_steps':      args_dict.get('cgfire_min_steps'),
                    'half_step_back': args_dict.get('cgfire_half_step_back') if args_dict.get('cgfire_half_step_back') else None,
                    'n_delay':        args_dict.get('cgfire_n_delay'),
                    'deltaT_min':     args_dict.get('cgfire_dt_min'),
                }
                UC3B_simulation.mass_overrides = {
                    'P': args_dict.get('cgmass_P'),
                    'B': args_dict.get('cgmass_B'),
                }
                UC3B_simulation.quench_enabled = args_dict['cgquench']
                UC3B_simulation.profile_langevin = args_dict.get('cgprofile', False)
                UC3B_simulation.legacy_langevin_rng = args_dict.get(
                    'cg_legacy_rng', False)
                UC3B_simulation.legacy_snapshot_rounding = not args_dict.get(
                    'cg_native_snapshot_precision', False)
                UC3B_simulation.langevin_gamma_scale = args_dict.get(
                    'cg_langevin_gamma_scale', 1.0)
                UC3B_simulation.anneal_schedule = args_dict['cganneal']
                UC3B_simulation.anneal_tmin = args_dict['cganneal_tmin']
                UC3B_simulation.select_frames = args_dict['cgselect']
                UC3B_simulation.cycle_strategy = args_dict['cgcycle']
                UC3B_simulation.cycle_n = args_dict['cgcycle_n']
                UC3B_simulation.cycle_steps = args_dict['cgcycle_steps']
                UC3B_simulation.cycle_kT_high = args_dict['cgcycle_kthigh']
                UC3B_simulation.cycle_decay = args_dict['cgcycle_decay']
                _apply_cg_converge_settings(UC3B_simulation, args_dict)
                if args_dict['fullatom']:
                    UC3B_simulation.set_FULL_pdb_file(UC3B_final_full_pdb)

                UC3B_simulation.particle_positions = [
                    position.copy() for position in fresh_start_positions
                ]
                UC3B_simulation.make_snapshot()
                UC3B_simulation.initialize_particles()
                UC3B_simulation.expand_simulation(1.0)
                UC3B_simulation.make_init_gsd(UC3B_init_gsd)
                UC3B_simulation.center_particles()
                UC3B_simulation.create_harmonic_bonds()
                UC3B_simulation.create_harmonic_angles()
                UC3B_simulation.create_harmonic_dihedrals()
                UC3B_simulation.set_harmonic_bonds()
                UC3B_simulation.set_harmonic_angles()
                UC3B_simulation.set_harmonic_dihedrals()
                UC3B_simulation.set_particle_diameter()
                UC3B_simulation.dump_settings(overwrite_movie=True,
                                              save_period=args_dict['cg_gsd_period'])
                _apply_cg_geometry(UC3B_simulation, new_origami, args_dict)
                _resolve_cg_parameters(UC3B_simulation, uc3b_sim_parameters, args_dict)
                UC3B_simulation.nlist_r_buff = args_dict['cgrbuff']
                UC3B_simulation.nlist_check_period = args_dict['cgcheck']
                UC3B_simulation.nlist_nmax_cap = args_dict['cgnmaxcap']
                UC3B_simulation.configure_nlist_provenance(
                    nlist_provenance_filename,
                    requested_r_buff=requested_cgrbuff,
                    attempt_r_buff=args_dict['cgrbuff'],
                    python_backoff_count=attempt + 1,
                    nmax_cap=args_dict['cgnmaxcap'],
                    check_period=args_dict['cgcheck'])
                UC3B_simulation.determine_dimensions()
                retry_extent = max(UC3B_simulation.current_Lmax)
                if retry_extent <= 50.0:
                    UC3B_simulation.set_lj_potentials()
                else:
                    UC3B_simulation._lj_deferred = True
                    misctools.color_print(
                        'UC3B LJ after retry: deferred to protocol '
                        '(extent=%.1f nm)' % retry_extent)
                UC3B_simulation.set_logger(UC3B_log_filename)
                UC3B_simulation.setup_custom_logger(UC3B_custom_log)
                UC3B_simulation.take_snapshot()
                UC3B_simulation.log_particle_colors()
                if len(new_origami.rigid_bodies) == 1:
                    UC3B_simulation.expand_simulation(1.0)
            else:
                write_runtime_failure_status(
                    args_dict['output'], 'cg', UC3B_simulation, err,
                    requested=requested_status)
                raise

    try:
        UC3B_simulation.assert_finite_particle_positions()
    except RuntimeError:
        write_run_status(
            args_dict['output'], 'failed', 'cg',
            actual_timestep=getattr(UC3B_simulation, 'num_steps', 0),
            reason='NONFINITE_TERMINAL_COORDINATES',
            requested=requested_status)
        raise

    UC3B_simulation.record_nlist_provenance('final')

    # Periodic dumps use an absolute cadence. Persist an endpoint when a short
    # terminal leg, early convergence, or a zero-step run did not land on it.
    UC3B_simulation.write_movie_endpoint()
    misctools.time_event('UC3B trajectory endpoint persisted')

    # A bond that ends far shorter than any rest length marks a spot where two
    # beads collapsed onto each other and stayed trapped. The run still
    # finishes, so say so plainly instead of leaving it to be found later.
    try:
        import numpy as np
        final_snapshot = UC3B_simulation.simulation.state.get_snapshot()
        bond_group = np.asarray(final_snapshot.bonds.group)
        if len(bond_group):
            final_positions = np.asarray(final_snapshot.particles.position)
            box_lengths = np.asarray(final_snapshot.configuration.box[:3])
            separation = (final_positions[bond_group[:, 0]]
                          - final_positions[bond_group[:, 1]])
            separation -= box_lengths * np.round(separation / box_lengths)
            bond_lengths = np.linalg.norm(separation, axis=1)
            collapsed_bonds = int(np.sum(bond_lengths < COLLAPSED_BOND_NM))
            print('[final-bonds] %d of %d bonds shorter than %.2f nm; shortest %.3f nm'
                  % (collapsed_bonds, len(bond_lengths), COLLAPSED_BOND_NM,
                     float(bond_lengths.min())))
            if collapsed_bonds:
                misctools.color_print(
                    'WARNING: %d bond(s) ended collapsed (shorter than %.2f nm). '
                    'The structure near them is unreliable. Rerun with another '
                    '--seed, or see the troubleshooting guide.'
                    % (collapsed_bonds, COLLAPSED_BOND_NM),
                    background_color='on_yellow')
    except Exception as bond_check_error:
        print('[final-bonds] check skipped: %s' % bond_check_error)

    # Re-save args.yaml in case auto-backoff changed cgrbuff
    misctools.write_config_file(args_filename, args_dict)

    # If HOOMD_WALLTIME_STOP fired mid-protocol, the UC3B simulation was
    # stopped gracefully (see Simulation.run_upto in simulations.py). The
    # final snapshot and trajectory are still usable — fall through to the
    # normal post-UC3B cleanup and diagnostic plot generation below, but
    # print a loud warning so the partial-run status is obvious in logs.
    walltime_incomplete = bool(getattr(UC3B_simulation, 'walltime_hit', False))
    if walltime_incomplete:
        # Persist the terminal state before diagnostic plots: scheduler grace
        # time may expire during post-processing.
        write_run_status(
            args_dict['output'], 'timeout', 'cg',
            actual_timestep=getattr(UC3B_simulation, 'num_steps', 0),
            reason='HOOMD_WALLTIME_STOP', requested=requested_status)
        misctools.color_print(
            'WARNING: UC3B simulation stopped early due to HOOMD_WALLTIME_STOP; '
            'saving final state from current snapshot and continuing with '
            'post-processing (PDB export, diagnostic plots).',
            background_color='on_yellow')

    if args_dict['vmd']:
        # Kill vmd
        UC3B_simulation.kill_vmd()
        # Disable IMD
        UC3B_simulation.disable_imd()

    # Disable logger
    UC3B_simulation.disable_logger()
    UC3B_simulation.close_custom_logger()
    misctools.time_event('post-UC3B cleanup (logger close)')


    # Generate diagnostic plots in a subprocess to avoid HOOMD/CUDA context
    # interfering with OVITO's rendering
    try:
        import subprocess
        origamisim_dir = os.path.dirname(os.path.abspath(__file__))
        plot_cmd = [sys.executable, '-c',
                    f'import sys; sys.path.insert(0, "{origamisim_dir}"); '
                    'from scripts.plot_simulation import SimulationPlotter; '
                    f'SimulationPlotter("{new_origami.output_directory}", '
                    f'plot_energy={not args_dict["lightlogs"]}).plot_all()']
        result = subprocess.run(plot_cmd, capture_output=True, text=True, timeout=300)
        if result.stdout:
            print(result.stdout, end='')
        if result.returncode != 0 and result.stderr:
            misctools.color_print(f'Warning: diagnostic plot generation failed: {result.stderr.strip()}',
                                  background_color='on_yellow')
    except Exception as e:
        misctools.color_print(f'Warning: diagnostic plot generation failed: {e}', background_color='on_yellow')

    misctools.time_event('script end (after diagnostic plots)')

    if walltime_incomplete:
        write_run_status(
            args_dict['output'], 'timeout', 'cg',
            actual_timestep=getattr(UC3B_simulation, 'num_steps', 0),
            reason='HOOMD_WALLTIME_STOP', requested=requested_status)
        raise SystemExit(75)

    write_run_status(
        args_dict['output'], 'completed', 'cg',
        actual_timestep=getattr(UC3B_simulation, 'num_steps', 0),
        requested=requested_status)


if __name__ == "__main__":
    main()
