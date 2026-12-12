"""TDD tests for UC3B twist-stretch coupling (p-b-diag) and local/asymmetric crossover indel extensions."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from test_xo_strain import FakeSim, sim_prep
from origamisimulations.cg.force_fields.bonds import CGHarmonicBondsMixin
from origamisimulations.cg.force_fields.dihedrals import CGDihedralsMixin
from origamitools.mathtools import harmonic_dihedral, wrapped_harmonic_dihedral


def make_sim(phi_scale=1.6, reference_bpt=10.4, indel_scale=None,
             del_scale=None, ins_scale=None, indel_k=None, combine='mean',
             pb_diag_step=0, pb_diag_zone='all', pb_strained_k=None):
    sim = FakeSim(phi_scale=phi_scale, reference_bpt=reference_bpt)
    sim.xo_indel_phi_scale = indel_scale
    sim.xo_del_phi_scale = del_scale
    sim.xo_ins_phi_scale = ins_scale
    sim.xo_indel_k = indel_k
    sim.xo_strain_combine = combine
    sim.xo_indel_type_values = {}
    sim.pb_diag_step = pb_diag_step
    sim.pb_diag_zone = pb_diag_zone
    sim.pb_strained_k = pb_strained_k
    sim.pb_diag_bond_count = 0
    sim.pb_strained_bond_count = 0
    sim.harmonic_bonds = {}
    return sim


# ---- Extension 2: local indel stiffness, asymmetric del/ins scales, combine modes ----

def test_indel_k_alone_mints_distinct_indel_type_and_applies_local_kappa():
    sim = make_sim(indel_k=100.0)
    mod_type = sim_prep._xo_type_for_strain(sim, -28.5, indel_deg=-34.6153846)
    unmod_type = sim_prep._xo_type_for_strain(sim, 6.0, indel_deg=0.0)
    assert '-indel-' in mod_type
    assert '-indel-' not in unmod_type
    assert unmod_type not in sim.xo_indel_type_values

    dsim = CGDihedralsMixin()
    dsim.xo_strain_phi_scale = 1.6
    dsim.xo_indel_phi_scale = None
    dsim.xo_del_phi_scale = None
    dsim.xo_ins_phi_scale = None
    dsim.xo_indel_k = 100.0
    dsim.xo_strain_type_values = dict(sim.xo_strain_type_values)
    dsim.xo_indel_type_values = dict(sim.xo_indel_type_values)
    dsim._dihedral_width = 101
    dsim.dtable = SimpleNamespace(params={})
    dsim._set_xo_strain_dihedrals(24.82, math.radians(-5.0), harmonic_dihedral)

    assert dsim._dihedral_live_coefficients[unmod_type]['kappa'] == pytest.approx(24.82)
    assert dsim._dihedral_live_coefficients[mod_type]['kappa'] == pytest.approx(100.0)
    # No phi_scale change -> theta0 matches legacy formula exactly
    expected_theta0 = math.radians(-5.0) - 1.6 * sim.xo_strain_type_values[mod_type]
    assert dsim._dihedral_live_coefficients[mod_type]['theta0'] == pytest.approx(expected_theta0)


def test_asymmetric_del_and_ins_scales_route_by_sign_and_preserve_unmodified():
    sim = make_sim(del_scale=3.0, ins_scale=2.0, indel_k=120.0)
    del_t = sim_prep._xo_type_for_strain(sim, -20.0, indel_deg=-34.6)
    ins_t = sim_prep._xo_type_for_strain(sim, +40.0, indel_deg=+34.6)
    unmod_t = sim_prep._xo_type_for_strain(sim, +10.0, indel_deg=0.0)

    dsim = CGDihedralsMixin()
    dsim.xo_strain_phi_scale = 1.6
    dsim.xo_indel_phi_scale = None
    dsim.xo_del_phi_scale = 3.0
    dsim.xo_ins_phi_scale = 2.0
    dsim.xo_indel_k = 120.0
    dsim.xo_strain_type_values = dict(sim.xo_strain_type_values)
    dsim.xo_indel_type_values = dict(sim.xo_indel_type_values)
    dsim._dihedral_width = 101
    dsim.dtable = SimpleNamespace(params={})
    dsim._set_xo_strain_dihedrals(24.82, math.radians(-5.0), wrapped_harmonic_dihedral)

    assert dsim._dihedral_live_coefficients[unmod_t]['kappa'] == pytest.approx(24.82)
    assert dsim._dihedral_live_coefficients[del_t]['kappa'] == pytest.approx(120.0)
    assert dsim._dihedral_live_coefficients[ins_t]['kappa'] == pytest.approx(120.0)

    exp_del = math.radians(-5.0) - 1.6 * math.radians(-20.0) - (3.0 - 1.6) * math.radians(-34.6)
    exp_ins = math.radians(-5.0) - 1.6 * math.radians(+40.0) - (2.0 - 1.6) * math.radians(+34.6)
    assert dsim._dihedral_live_coefficients[del_t]['theta0'] == pytest.approx(exp_del)
    assert dsim._dihedral_live_coefficients[ins_t]['theta0'] == pytest.approx(exp_ins)


def test_combine_modes_max_abs_and_sum_preserve_strong_span_strain():
    # Endpoint A has one deletion span (-34.6 deg indel) and one unmodified span (0 deg indel).
    # Endpoint B has only unmodified span (0 deg indel).
    # 'mean': ((-34.6 + 0)/2 + 0)/2 = -8.65; 'max-abs': -34.6; 'sum': -34.6/2 + 0 = -17.3 (or sum of spans)
    arrays = [list(range(3)) + list(range(4, 15)), list(range(0, 15))]
    adjacency, locus, endpoints, edges = {}, {}, {}, {}
    shared = ((0, 7, 1), (1, 7, -1))
    for vh, slots in enumerate(arrays):
        beads = list(range(vh * 100, vh * 100 + len(slots)))
        for i, bead in enumerate(beads):
            adjacency[bead] = set(beads[max(0, i - 1):i] + beads[i + 1:i + 2])
            locus[bead] = (vh, slots[i])
            if slots[i] in (0, 7, 14):
                key = shared if slots[i] == 7 else ((vh, slots[i], 1), (vh + 2, slots[i], -1))
                endpoints[bead] = [dict(edge_key=key, family='staple', helix_pair=(vh, vh + 2), partner_bead=-1)]
                edges[key] = dict(beads=(bead, -1))

    indel_full = -360.0 / 10.4
    sim_mean = make_sim(indel_scale=2.4, combine='mean')
    sim_max = make_sim(indel_scale=2.4, combine='max-abs')
    sim_sum = make_sim(indel_scale=2.4, combine='sum')
    for s in (sim_mean, sim_max, sim_sum):
        with patch.object(sim_prep, '_xo_strain_axis_graph', return_value=(adjacency, locus, endpoints, edges)):
            sim_prep._xo_strain_by_edge(SimpleNamespace(UC3B_simulation=s))

    assert sim_mean.xo_indel_by_edge[shared] == pytest.approx(indel_full / 4.0)
    assert sim_max.xo_indel_by_edge[shared] == pytest.approx(indel_full)
    assert sim_sum.xo_indel_by_edge[shared] == pytest.approx(indel_full)


def test_all_new_xo_flags_off_reproduces_legacy_types_identically():
    sim = make_sim()
    t1 = sim_prep._xo_type_for_strain(sim, -28.5, indel_deg=-34.6)
    assert t1 == 'b-b-cross-dihedral-strain-m0300'
    assert sim.xo_indel_type_values == {}


# ---- Extension 1: p-b-diag twist-stretch coupling & strained zone ----

def _build_synthetic_helix_with_deletion():
    """Single duplex helix with 16 bases: slots 0..7 has a deletion (6 steps), 7..15 unmodified (8 steps)."""
    slots = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    bases = list(range(100, 100 + len(slots)))
    adjacency = {}
    locus = {}
    harmonic_bonds = {}
    for i, b in enumerate(bases):
        adjacency[b] = set(bases[max(0, i - 1):i] + bases[i + 1:i + 2])
        locus[b] = (0, slots[i])
        pf, pr = 1000 + i, 2000 + i
        harmonic_bonds[(pf, b)] = 'p-b'
        harmonic_bonds[(pr, b)] = 'p-b'
    endpoints = {
        bases[0]: [dict(edge_key=('e0',), family='staple', helix_pair=(0, 1), partner_bead=-1)],
        bases[6]: [dict(edge_key=('e1',), family='staple', helix_pair=(0, 1), partner_bead=-1)],
        bases[-1]: [dict(edge_key=('e2',), family='staple', helix_pair=(0, 1), partner_bead=-1)],
    }
    edges = {'e0': dict(beads=(bases[0], -1)), 'e1': dict(beads=(bases[6], -1)), 'e2': dict(beads=(bases[-1], -1))}
    return bases, slots, adjacency, locus, endpoints, edges, harmonic_bonds


def test_pb_diag_off_adds_zero_bonds():
    bases, slots, adj, locus, endpoints, edges, hbonds = _build_synthetic_helix_with_deletion()
    sim = make_sim(pb_diag_step=0)
    sim.harmonic_bonds = dict(hbonds)
    origami = SimpleNamespace(UC3B_simulation=sim)
    with patch.object(sim_prep, '_xo_strain_axis_graph', return_value=(adj, locus, endpoints, edges)):
        sim_prep._prepare_uc3b_pb_diag_bonds(origami)
    assert sim.harmonic_bonds == hbonds
    assert sim.pb_diag_bond_count == 0
    assert sim.pb_strained_bond_count == 0


def test_pb_diag_step2_all_adds_symmetric_diagonal_bonds_for_both_phosphates():
    bases, slots, adj, locus, endpoints, edges, hbonds = _build_synthetic_helix_with_deletion()
    sim = make_sim(pb_diag_step=2, pb_diag_zone='all')
    sim.harmonic_bonds = dict(hbonds)
    origami = SimpleNamespace(UC3B_simulation=sim)
    with patch.object(sim_prep, '_xo_strain_axis_graph', return_value=(adj, locus, endpoints, edges)):
        sim_prep._prepare_uc3b_pb_diag_bonds(origami)
    diag = [k for k, v in sim.harmonic_bonds.items() if v == 'p-b-diag']
    n = len(bases)
    # Each interior base has 2 phosphates * 2 neighbors (i-2, i+2); ends 0,1 lack i-2; ends n-2,n-1 lack i+2
    expected_count = 2 * (2 * n - 4)
    assert len(diag) == expected_count
    assert sim.pb_diag_bond_count == expected_count
    # Check specific symmetry on base index 4 (pf=1004, pr=2004, targets bases[2] and bases[6])
    assert sim.harmonic_bonds[(1004, bases[2])] == 'p-b-diag'
    assert sim.harmonic_bonds[(1004, bases[6])] == 'p-b-diag'
    assert sim.harmonic_bonds[(2004, bases[2])] == 'p-b-diag'
    assert sim.harmonic_bonds[(2004, bases[6])] == 'p-b-diag'
    # Original p-b bonds untouched in zone='all'
    assert sum(1 for v in sim.harmonic_bonds.values() if v == 'p-b') == 2 * n


def test_pb_diag_zone_indel_restricts_bonds_and_retypes_strained_pb():
    bases, slots, adj, locus, endpoints, edges, hbonds = _build_synthetic_helix_with_deletion()
    sim = make_sim(pb_diag_step=2, pb_diag_zone='indel', pb_strained_k=250.0)
    sim.harmonic_bonds = dict(hbonds)
    origami = SimpleNamespace(UC3B_simulation=sim)
    with patch.object(sim_prep, '_xo_strain_axis_graph', return_value=(adj, locus, endpoints, edges)):
        sim_prep._prepare_uc3b_pb_diag_bonds(origami)
    # Indel span is indices 0..6 (7 bases -> 14 phosphates). Unmodified span is 7..14 (8 bases -> 16 phosphates).
    strained_pb = [k for k, v in sim.harmonic_bonds.items() if v == 'p-b-strained']
    normal_pb = [k for k, v in sim.harmonic_bonds.items() if v == 'p-b']
    assert len(strained_pb) == 14
    assert len(normal_pb) == 16
    assert sim.pb_strained_bond_count == 14
    # Phosphate on unmodified base index 10 must have ZERO p-b-diag bonds
    assert all(k[0] not in (1010, 2010) for k, v in sim.harmonic_bonds.items() if v == 'p-b-diag')
    # Phosphate on deletion base index 3 must have both i-2 and i+2 p-b-diag bonds
    assert sim.harmonic_bonds[(1003, bases[1])] == 'p-b-diag'
    assert sim.harmonic_bonds[(1003, bases[5])] == 'p-b-diag'


def test_harmonic_bonds_mixin_pushes_pb_diag_and_pb_strained_to_hoomd():
    bsim = CGHarmonicBondsMixin()
    bsim.xo_strain_r0_scale = None
    bsim.pb_diag_step = 2
    bsim.pb_diag_zone = 'indel'
    bsim.pb_diag_bond_count = 20
    bsim.pb_strained_k = 250.0
    bsim.pb_strained_bond_count = 14
    bsim.sim_params = {
        'p-p-rigid': {'k': 1200.0, 'r0': 0.6805},
        'p-p-cross': {'k': 1000.0, 'r0': 0.68},
        'p-p-soft': {'k': 1000.0, 'r0': 0.6805},
        'b-b': {'k': 1000.0, 'r0': 0.2963},
        'p-b': {'k': 1000.0, 'r0': 0.9777},
        'b-b-cross': {'k': 1000.0, 'r0': 2.1598},
        'p-b-diag': {'k': 600.0, 'r0': 1.174},
    }
    bsim.harmonic_bond = SimpleNamespace(params={})
    bsim.params_to_harmonic_bonds()
    assert bsim.harmonic_bond.params['p-b-diag'] == {'k': 600.0, 'r0': 1.174}
    assert bsim.harmonic_bond.params['p-b-strained'] == {'k': 250.0, 'r0': 0.9777}
    assert bsim.harmonic_bond.params['p-b'] == {'k': 1000.0, 'r0': 0.9777}


def test_cli_settings_handoff_preserves_all_new_flags():
    source = Path(__file__).resolve().parents[1] / 'origamisim.py'
    function = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == '_apply_xo_strain_settings')
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    args = dict(
        cg_xo_strain_phi_scale=1.6, cg_xo_strain_r0_scale=None,
        cg_xo_strain_reference_bpt=10.4, cg_xo_strain_lattice_bpt=32 / 3,
        cg_xo_strain_bin_deg=10, cg_xo_strain_max_types=64,
        cg_xo_strain_allow_unmapped=False, cg_xo_indel_phi_scale=2.4,
        cg_xo_del_phi_scale=3.0, cg_xo_ins_phi_scale=2.0,
        cg_xo_indel_k=100.0, cg_xo_strain_combine='max-abs',
        cg_pb_diag_step=2, cg_pb_diag_zone='indel', cg_pb_strained_k=250.0,
    )
    sim = SimpleNamespace(sim_params={'p-b': {'k': 1000.0, 'r0': 1.0}})
    sim.set_pb_diag = lambda step, zone='all', strained_k=None: setattr(sim, '_pb_diag_called', (step, zone, strained_k))
    namespace['_apply_xo_strain_settings'](sim, args)
    assert sim.xo_del_phi_scale == 3.0
    assert sim.xo_ins_phi_scale == 2.0
    assert sim.xo_indel_k == 100.0
    assert sim.xo_strain_combine == 'max-abs'
    assert sim._pb_diag_called == (2, 'indel', 250.0)


def test_set_pb_diag_gates_sim_params_and_validation():
    from origamisimulations.simulations import UC3BodySimulation
    from origamisimulations.protocol_utils import validate_sim_parameter_overrides

    sim = UC3BodySimulation()
    assert 'p-b-diag' not in sim.sim_params
    with pytest.raises(ValueError):
        validate_sim_parameter_overrides(sim.sim_params, {'p-b-diag': {'k': 600.0, 'r0': 1.174}})

    with pytest.raises(ValueError, match='pb_diag_step'):
        sim.set_pb_diag(step=0, zone='indel', strained_k=250.0)
    with pytest.raises(ValueError, match='pb_diag_zone'):
        sim.set_pb_diag(step=2, zone='all', strained_k=250.0)

    sim.set_pb_diag(step=2, zone='all')
    assert 'p-b-diag' in sim.sim_params
    validate_sim_parameter_overrides(sim.sim_params, {'p-b-diag': {'k': 600.0, 'r0': 1.174}})

    sim.set_pb_diag(step=0)
    assert 'p-b-diag' not in sim.sim_params


def test_cli_validation_accepts_all_new_flags_and_rejects_invalid_values():
    from origamisimulations.validation import collect_problems

    base = {
        'input': 'x.json', 'output': '/tmp/out', 'rb': 'skip', 'cg': 'minimize',
        'cg_xo_strain_phi_scale': 1.6, 'cg_xo_strain_reference_bpt': 10.4,
        'cg_xo_strain_lattice_bpt': 32.0 / 3.0, 'cg_xo_strain_bin_deg': 10.0,
        'cg_xo_indel_k': 100.0, 'cg_xo_del_phi_scale': 2.8, 'cg_xo_ins_phi_scale': 2.0,
        'cg_xo_strain_combine': 'max-abs', 'cg_pb_diag_step': 2,
        'cg_pb_diag_zone': 'indel', 'cg_pb_strained_k': 250.0,
    }
    assert collect_problems(base, [], explicit_keys=set(base)) == []

    bad_k = {**base, 'cg_xo_indel_k': -1.0}
    assert collect_problems(bad_k, [], explicit_keys=set(bad_k))

    bad_zone = {**base, 'cg_pb_diag_zone': 'bogus'}
    assert collect_problems(bad_zone, [], explicit_keys=set(bad_zone))


def test_xo_indel_conserve_bg_preserves_background_torque_under_indel_k():
    """When xo_indel_conserve_bg=True and local_kappa != kappa, background
    lattice torque kappa*(theta0 - legacy_scale*lattice_rad) is conserved
    instead of being amplified by local_kappa/kappa."""
    dsim = CGDihedralsMixin()
    dsim._dihedral_width = 64
    dsim.dtable = SimpleNamespace(params={})
    dsim.dihedral_func = lambda theta, k, t0: (0.5 * k * (theta - t0) ** 2, -k * (theta - t0))
    dsim.xo_strain_phi_scale = 7.5
    dsim.xo_indel_phi_scale = None
    dsim.xo_del_phi_scale = 2.6
    dsim.xo_ins_phi_scale = 2.4
    dsim.xo_indel_k = 110.0
    dsim.xo_indel_conserve_bg = True
    lattice_rad = -0.062
    indel_rad = -0.30
    dsim.xo_strain_type_values = {
        'xo-unmod': lattice_rad,
        'xo-del': lattice_rad + indel_rad,
    }
    dsim.xo_indel_type_values = {'xo-unmod': 0.0, 'xo-del': indel_rad}
    dsim._set_xo_strain_dihedrals(40.0, -0.087, dsim.dihedral_func)

    bg_theta0 = -0.087 - 7.5 * lattice_rad
    assert dsim._dihedral_live_coefficients['xo-unmod']['kappa'] == pytest.approx(40.0)
    assert dsim._dihedral_live_coefficients['xo-unmod']['theta0'] == pytest.approx(bg_theta0)
    assert dsim._dihedral_live_coefficients['xo-del']['kappa'] == pytest.approx(110.0)
    expected_del_theta0 = (40.0 / 110.0) * bg_theta0 - 2.6 * indel_rad
    assert dsim._dihedral_live_coefficients['xo-del']['theta0'] == pytest.approx(expected_del_theta0)


def test_xo_indel_conserve_bg_does_not_amplify_when_kappa_exceeds_indel_k():
    """During Phase-1 minimization (kappa=1000 > local_kappa=130), conserve_bg
    must clamp the background ratio to <= 1.0 so bg_theta0 is never amplified
    by kappa/local_kappa (which previously produced theta0 > 10 rad in Phase 1)."""
    dsim = CGDihedralsMixin()
    dsim._dihedral_width = 64
    dsim.dtable = SimpleNamespace(params={})
    dsim.dihedral_func = lambda theta, k, t0: (0.5 * k * (theta - t0) ** 2, -k * (theta - t0))
    dsim.xo_strain_phi_scale = 6.5
    dsim.xo_indel_phi_scale = None
    dsim.xo_del_phi_scale = 3.0
    dsim.xo_ins_phi_scale = 2.8
    dsim.xo_indel_k = 130.0
    dsim.xo_indel_conserve_bg = True
    lattice_rad = -0.17
    indel_rad = -0.30
    dsim.xo_strain_type_values = {'xo-del': lattice_rad + indel_rad}
    dsim.xo_indel_type_values = {'xo-del': indel_rad}
    dsim._set_xo_strain_dihedrals(1000.0, 0.0, dsim.dihedral_func)

    bg_theta0 = 0.0 - 6.5 * lattice_rad
    expected = bg_theta0 - 3.0 * indel_rad
    assert dsim._dihedral_live_coefficients['xo-del']['theta0'] == pytest.approx(expected)
    assert abs(dsim._dihedral_live_coefficients['xo-del']['theta0']) < 2.5


def test_xo_strain_norm_bp_enforces_torsional_rod_length_scaling():
    """With xo_strain_norm_bp=7.0, unmodified 7-bp and 14-bp spans transmit the
    same constant lattice torque (C/L)*(L*d_omega)=C*d_omega, while a 1-bp
    deletion in a 14-bp span transmits half the indel torque of one in a 7-bp span."""
    # Helix 0: unmodified 7-bp span [0..7] and unmodified 14-bp span [7..21].
    # Helix 1: 1-del 7-bp raw (6-bp eff) span [0..7] and 1-del 14-bp raw (13-bp eff) span [7..21].
    arrays = [
        list(range(0, 22)),
        list(range(0, 3)) + list(range(4, 14)) + list(range(15, 22)),
    ]
    adjacency, locus, endpoints, edges = {}, {}, {}, {}
    keys = {}
    for vh, slots in enumerate(arrays):
        beads = list(range(vh * 100, vh * 100 + len(slots)))
        for i, bead in enumerate(beads):
            adjacency[bead] = set(beads[max(0, i - 1):i] + beads[i + 1:i + 2])
            locus[bead] = (vh, slots[i])
            if slots[i] in (0, 7, 21):
                key = ((vh, slots[i], 1), (vh + 10, slots[i], -1))
                keys[(vh, slots[i])] = key
                endpoints[bead] = [dict(edge_key=key, family='staple', helix_pair=(vh, vh + 10), partner_bead=-1)]
                edges[key] = dict(beads=(bead, -1))

    sim = make_sim(reference_bpt=10.66, indel_scale=2.5)
    sim.xo_strain_lattice_bpt = 10.5
    sim.xo_strain_norm_bp = 7.0
    with patch.object(sim_prep, '_xo_strain_axis_graph', return_value=(adjacency, locus, endpoints, edges)):
        res = sim_prep._xo_strain_by_edge(SimpleNamespace(UC3B_simulation=sim))

    const_lat = 7.0 * (360.0 / 10.66 - 360.0 / 10.5)
    # Endpoint (0, 0) borders only the 7-bp unmodified span; (0, 21) borders only the 14-bp span.
    assert res[keys[(0, 0)]] == pytest.approx(const_lat)
    assert res[keys[(0, 21)]] == pytest.approx(const_lat)
    # Indel term stays unamplified by 1/n_eff so short 3-4 bp spans never blow up,
    # while lattice background remains constant across both 7-bp and 14-bp spans.
    indel_1bp = -360.0 / 10.66
    assert sim.xo_indel_by_edge[keys[(1, 0)]] == pytest.approx(indel_1bp)
    assert sim.xo_indel_by_edge[keys[(1, 21)]] == pytest.approx(indel_1bp)
    assert res[keys[(1, 0)]] == pytest.approx(const_lat + indel_1bp)
    assert res[keys[(1, 21)]] == pytest.approx(const_lat + indel_1bp)


def test_xo_indel_deadband_soft_thresholds_small_indels():
    """Continuous local compliance deadband (--cg-xo-indel-deadband-deg) absorbs
    small single-deletion strain while passing full cooperative torque for paired indels."""
    dsim = CGDihedralsMixin()
    dsim._dihedral_width = 64
    dsim.dtable = SimpleNamespace(params={})
    dsim.dihedral_func = lambda theta, k, t0: (0.5 * k * (theta - t0) ** 2, -k * (theta - t0))
    dsim.xo_strain_phi_scale = 12.0
    dsim.xo_indel_phi_scale = None
    dsim.xo_del_phi_scale = 4.5
    dsim.xo_ins_phi_scale = 4.5
    dsim.xo_indel_k = 100.0
    dsim.xo_indel_conserve_bg = True
    dsim.xo_indel_deadband_deg = 7.0

    lat = math.radians(-4.0)
    del1 = math.radians(-8.4)
    del2 = math.radians(-16.9)
    del_sub = math.radians(-6.0)
    dsim.xo_strain_type_values = {
        'xo-sub': lat + del_sub,
        'xo-del1': lat + del1,
        'xo-del2': lat + del2,
    }
    dsim.xo_indel_type_values = {'xo-sub': del_sub, 'xo-del1': del1, 'xo-del2': del2}
    dsim._set_xo_strain_dihedrals(25.0, math.radians(-5.0), dsim.dihedral_func)

    bg_theta0 = math.radians(-5.0) - 12.0 * lat
    # Sub-threshold indel reverts cleanly to unmodified kappa and bg_theta0
    assert dsim._dihedral_live_coefficients['xo-sub']['kappa'] == pytest.approx(25.0)
    assert dsim._dihedral_live_coefficients['xo-sub']['theta0'] == pytest.approx(bg_theta0)
    # 1-del (8.4 deg) transmits only 1.4 deg effective indel; 2-del (16.9 deg) transmits 9.9 deg
    assert dsim._dihedral_live_coefficients['xo-del1']['kappa'] == pytest.approx(100.0)
    assert dsim._dihedral_live_coefficients['xo-del1']['theta0'] == pytest.approx(
        0.25 * bg_theta0 - 4.5 * math.radians(-1.4))
    assert dsim._dihedral_live_coefficients['xo-del2']['theta0'] == pytest.approx(
        0.25 * bg_theta0 - 4.5 * math.radians(-9.9))


def test_xo_single_k_factor_reduces_half_crossover_stiffness_only():
    """Single-strand half-crossovers (site multiplicity 1) receive
    xo_single_k_factor * kappa while full double Holliday junctions
    (site multiplicity 2) retain full stiffness."""
    # Helix 0 has a double crossover at slots (7, 8) and a single half-crossover at slot 14.
    arrays = [list(range(0, 22))]
    adjacency, locus, endpoints, edges = {}, {}, {}, {}
    double_a = ((0, 7, 1), (1, 7, -1))
    double_b = ((0, 8, 1), (1, 8, -1))
    single_c = ((0, 14, 1), (1, 14, -1))
    beads = list(range(22))
    for i, bead in enumerate(beads):
        adjacency[bead] = set(beads[max(0, i - 1):i] + beads[i + 1:i + 2])
        locus[bead] = (0, i)
    for slot, key in ((7, double_a), (8, double_b), (14, single_c)):
        endpoints[slot] = [dict(edge_key=key, family='staple', helix_pair=(0, 1), partner_bead=-1)]
        edges[key] = dict(beads=(slot, -1))

    sim = make_sim(reference_bpt=10.66, indel_scale=2.5)
    sim.xo_strain_lattice_bpt = 10.5
    sim.xo_single_k_factor = 0.2
    with patch.object(sim_prep, '_xo_strain_axis_graph', return_value=(adjacency, locus, endpoints, edges)):
        res = sim_prep._xo_strain_by_edge(SimpleNamespace(UC3B_simulation=sim))

    assert sim.xo_is_single_by_edge[double_a] is False
    assert sim.xo_is_single_by_edge[double_b] is False
    assert sim.xo_is_single_by_edge[single_c] is True

    t_double = sim_prep._xo_type_for_strain(sim, res[double_a], 0.0, is_single=False)
    t_single = sim_prep._xo_type_for_strain(sim, res[single_c], 0.0, is_single=True)
    assert '-single' not in t_double
    assert t_single.endswith('-single')
    assert t_single in sim.xo_single_types

    dsim = CGDihedralsMixin()
    dsim._dihedral_width = 64
    dsim.dtable = SimpleNamespace(params={})
    dsim.dihedral_func = lambda theta, k, t0: (0.5 * k * (theta - t0) ** 2, -k * (theta - t0))
    dsim.xo_strain_phi_scale = 12.0
    dsim.xo_single_k_factor = 0.2
    dsim.xo_strain_type_values = dict(sim.xo_strain_type_values)
    dsim.xo_indel_type_values = dict(sim.xo_indel_type_values)
    dsim.xo_single_types = set(sim.xo_single_types)
    dsim._set_xo_strain_dihedrals(25.0, math.radians(-5.0), dsim.dihedral_func)

    assert dsim._dihedral_live_coefficients[t_double]['kappa'] == pytest.approx(25.0)
    assert dsim._dihedral_live_coefficients[t_single]['kappa'] == pytest.approx(5.0)


def test_xo_single_strain_factor_relaxes_strain_while_keeping_release_dihedral():
    """Single-strand half-crossovers (site multiplicity 1) scale only their
    strain-induced shift and indel stiffness jump by xo_single_strain_factor
    while keeping the full baseline cross-helix dihedral (kappa, theta0)."""
    sim = make_sim(reference_bpt=10.666666666666666, indel_scale=2.8)
    sim.xo_strain_phi_scale = 15.0
    sim.xo_indel_k = 110.0
    sim.xo_indel_conserve_bg = True
    sim.xo_single_strain_factor = 0.0

    # Strained edge with both lattice (-4 deg) and indel (-10 deg) strain:
    t_double = sim_prep._xo_type_for_strain(sim, -14.0, -10.0, is_single=False)
    t_single = sim_prep._xo_type_for_strain(sim, -14.0, -10.0, is_single=True)
    assert '-single' not in t_double
    assert t_single.endswith('-single')
    assert t_single in sim.xo_single_types

    dsim = CGDihedralsMixin()
    dsim._dihedral_width = 64
    dsim.dtable = SimpleNamespace(params={})
    dsim.dihedral_func = lambda theta, k, t0: (0.5 * k * (theta - t0) ** 2, -k * (theta - t0))
    dsim.xo_strain_phi_scale = 15.0
    dsim.xo_indel_phi_scale = 2.8
    dsim.xo_indel_k = 110.0
    dsim.xo_indel_conserve_bg = True
    dsim.xo_single_strain_factor = 0.0
    dsim.xo_strain_type_values = dict(sim.xo_strain_type_values)
    dsim.xo_indel_type_values = dict(sim.xo_indel_type_values)
    dsim.xo_single_types = set(sim.xo_single_types)

    base_k = 24.82
    base_t0 = math.radians(-5.0)
    dsim._set_xo_strain_dihedrals(base_k, base_t0, dsim.dihedral_func)

    # Double Holliday junction gets full indel stiffness and strained equilibrium angle.
    assert dsim._dihedral_live_coefficients[t_double]['kappa'] == pytest.approx(110.0)
    assert dsim._dihedral_live_coefficients[t_double]['theta0'] > base_t0 + 0.5

    # Single-strand half-crossover keeps full baseline release dihedral (base_k, base_t0)
    # and transmits zero torsional strain.
    assert dsim._dihedral_live_coefficients[t_single]['kappa'] == pytest.approx(base_k)
    assert dsim._dihedral_live_coefficients[t_single]['theta0'] == pytest.approx(base_t0)

    # Intermediate factor (0.25) linearly interpolates between baseline and full strained state.
    dsim.xo_single_strain_factor = 0.25
    dsim._set_xo_strain_dihedrals(base_k, base_t0, dsim.dihedral_func)
    dbl = dsim._dihedral_live_coefficients[t_double]
    sgl = dsim._dihedral_live_coefficients[t_single]
    assert sgl['kappa'] == pytest.approx(base_k + 0.25 * (dbl['kappa'] - base_k))
    assert sgl['theta0'] == pytest.approx(base_t0 + 0.25 * (dbl['theta0'] - base_t0))


def test_xo_nick_span_factor_attenuates_nicked_inter_crossover_spans():
    """An inter-crossover span containing a nicked dsDNA step acts as a
    single-strand torsional swivel and scales its transmitted lattice and indel
    strain by xo_nick_span_factor, while intact unnicked spans are unchanged."""
    # Helix 0: three double-crossover stations at slots 0, 7, 14.
    # Span [0..7] is intact; span [7..14] has a nick between beads 10 and 11
    # AND a 1-bp deletion (n_eff=6, n_raw=7: beads 7..13 map to cols 7..14 with col 11 skipped).
    beads = list(range(14))  # 0..7 (8 beads, 7 steps), 7..13 (6 steps -> n_eff=6, n_raw=7)
    adjacency, locus, endpoints, edges = {}, {}, {}, {}
    for i, bead in enumerate(beads):
        adjacency[bead] = set(beads[max(0, i - 1):i] + beads[i + 1:i + 2])
    raw_cols = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14]
    for bead, col in zip(beads, raw_cols):
        locus[bead] = (0, col)

    k_left = ((0, 0, 1), (1, 0, -1))
    k_mid = ((0, 7, 1), (1, 7, -1))
    k_right = ((0, 14, 1), (1, 14, -1))
    for bead, key in ((0, k_left), (7, k_mid), (13, k_right)):
        endpoints[bead] = [dict(edge_key=key, family='staple', helix_pair=(0, 1), partner_bead=-1)]
        edges[key] = dict(beads=(bead, -1))

    # Baseline (nick_span_factor=None): nicked span [7..13] transmits full strain.
    sim_base = make_sim(reference_bpt=32.0 / 3.0, indel_scale=2.8)
    sim_base.xo_strain_lattice_bpt = 10.5
    sim_base.xo_strain_norm_bp = 7.0
    with patch.object(sim_prep, '_xo_strain_axis_graph', return_value=(adjacency, locus, endpoints, edges)), \
         patch.object(sim_prep, '_xo_strain_nick_edges', return_value={(10, 11)}):
        res_base = sim_prep._xo_strain_by_edge(SimpleNamespace(UC3B_simulation=sim_base))

    # With xo_nick_span_factor=0.0: intact span [0..7] is unchanged (k_left identical),
    # while nicked span [7..13] transmits zero strain and zero indel (k_right == 0).
    sim_nk = make_sim(reference_bpt=32.0 / 3.0, indel_scale=2.8)
    sim_nk.xo_strain_lattice_bpt = 10.5
    sim_nk.xo_strain_norm_bp = 7.0
    sim_nk.xo_nick_span_factor = 0.0
    with patch.object(sim_prep, '_xo_strain_axis_graph', return_value=(adjacency, locus, endpoints, edges)), \
         patch.object(sim_prep, '_xo_strain_nick_edges', return_value={(10, 11)}):
        res_nk = sim_prep._xo_strain_by_edge(SimpleNamespace(UC3B_simulation=sim_nk))

    assert res_nk[k_left] == pytest.approx(res_base[k_left])
    assert res_nk[k_right] == pytest.approx(0.0)
    assert sim_nk.xo_indel_by_edge[k_right] == pytest.approx(0.0)
    assert abs(res_base[k_right]) > 30.0
    # Middle junction averages intact left span and zeroed right span.
    assert res_nk[k_mid] == pytest.approx(0.5 * res_base[k_left])
    assert sim_nk.xo_indel_by_edge[k_mid] == pytest.approx(0.0)








