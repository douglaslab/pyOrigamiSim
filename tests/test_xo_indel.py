"""Local response must preserve release types and all unmodified coefficients."""
import math
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from test_xo_strain import FakeSim, sim_prep
from origamisimulations.cg.force_fields.dihedrals import CGDihedralsMixin
from origamitools.mathtools import harmonic_dihedral


def configured(scale):
    sim = FakeSim(phi_scale=1.6, reference_bpt=10.4)
    sim.xo_indel_phi_scale = scale
    sim.xo_indel_type_values = {}
    return sim


@pytest.mark.parametrize('scale', [None, 1.6, 2.4, 3.2])
def test_unmodified_edges_keep_exact_legacy_type(scale):
    sim = configured(scale)
    assert sim_prep._xo_type_for_strain(sim, 6.057692307692, indel_deg=0) == 'b-b-cross-dihedral-strain-p0100'
    assert sim.xo_strain_type_values == {'b-b-cross-dihedral-strain-p0100': math.radians(10)}
    assert sim.xo_indel_type_values == {}


@pytest.mark.parametrize('scale', [None, 1.6])
def test_off_or_equal_scale_preserves_modified_edge_type(scale):
    sim = configured(scale)
    assert sim_prep._xo_type_for_strain(sim, -28.5, indel_deg=-34.6153846) == 'b-b-cross-dihedral-strain-m0300'
    assert sim.xo_indel_type_values == {}


def test_same_total_strain_with_different_indels_gets_distinct_live_tables():
    sim = configured(2.4)
    first = sim_prep._xo_type_for_strain(sim, -20, indel_deg=-34.6153846)
    second = sim_prep._xo_type_for_strain(sim, -20, indel_deg=0)
    assert first != second
    assert sim.xo_indel_type_values[first] == pytest.approx(math.radians(-34.6))
    assert second not in sim.xo_indel_type_values


def test_indel_averaging_is_within_endpoint_then_across_endpoints():
    # Endpoint A: deletion on left, none on right; endpoint B: deletion only.
    # Hence (-360/10.4 / 2 + -360/10.4) / 2 = -25.961538..., not -23.076923...
    arrays = [list(range(3)) + list(range(4, 15)), list(range(3)) + list(range(4, 8))]
    adjacency, locus, endpoints, edges = {}, {}, {}, {}
    shared = ((0, 7, 1), (1, 7, -1))
    for vh, slots in enumerate(arrays):
        beads = list(range(vh*100, vh*100+len(slots)))
        for i, bead in enumerate(beads):
            adjacency[bead] = set(beads[max(0, i-1):i] + beads[i+1:i+2])
            locus[bead] = (vh, slots[i])
            if slots[i] in (0, 7, 14):
                key = shared if slots[i] == 7 else ((vh, slots[i], 1), (vh+2, slots[i], -1))
                endpoints[bead] = [dict(edge_key=key, family='staple', helix_pair=(vh, vh+2), partner_bead=-1)]
                edges[key] = dict(beads=(bead, -1))
    sim = configured(2.4)
    origami = SimpleNamespace(UC3B_simulation=sim)
    with patch.object(sim_prep, '_xo_strain_axis_graph', return_value=(adjacency, locus, endpoints, edges)):
        sim_prep._xo_strain_by_edge(origami)
    assert sim.xo_indel_by_edge[shared] == pytest.approx(-25.96153846153846)


@pytest.mark.parametrize('indel,expected_angle', [(-34.6, 54.68), (34.6, -0.68), (0, 27)])
def test_indel_scale_reaches_actual_energy_and_torque_tables(indel, expected_angle):
    sim = CGDihedralsMixin()
    sim.xo_strain_phi_scale = 1.6
    sim.xo_indel_phi_scale = 2.4
    sim.xo_strain_type_values = {'test-type': math.radians(-20)}
    sim.xo_indel_type_values = {'test-type': math.radians(indel)} if indel else {}
    sim._dihedral_width = 101
    sim.dtable = SimpleNamespace(params={})
    sim._set_xo_strain_dihedrals(24.82, math.radians(-5), harmonic_dihedral)
    assert sim._dihedral_live_coefficients['test-type']['theta0'] == pytest.approx(math.radians(expected_angle))
    theta = np.linspace(-np.pi, np.pi, 101)
    expected_tau = -24.82 * (theta-math.radians(expected_angle))
    np.testing.assert_allclose(sim.dtable.params['test-type']['tau'], expected_tau, atol=1e-12)


def test_active_indel_scale_requires_enabled_legacy_strain():
    sim = configured(2.4)
    sim.xo_strain_phi_scale = None
    with pytest.raises(ValueError, match='requires'):
        sim_prep._xo_strain_by_edge(SimpleNamespace(UC3B_simulation=sim, null_nucleotides_list=[]))


@pytest.mark.parametrize('value', [float('nan'), float('inf')])
def test_nonfinite_scale_is_rejected_before_building_topology(value):
    sim = configured(value)
    with pytest.raises(ValueError, match='finite'):
        sim_prep._xo_strain_by_edge(SimpleNamespace(UC3B_simulation=sim, null_nucleotides_list=[]))


@pytest.mark.parametrize('scale', [None, 2.4])
def test_cli_settings_handoff_preserves_optional_indel_scale(scale):
    source = Path(__file__).resolve().parents[1] / 'origamisim.py'
    function = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == '_apply_xo_strain_settings')
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    args = dict(cg_xo_strain_phi_scale=1.6, cg_xo_strain_r0_scale=None,
                cg_xo_strain_reference_bpt=10.4, cg_xo_strain_lattice_bpt=32/3,
                cg_xo_strain_bin_deg=10, cg_xo_strain_max_types=64,
                cg_xo_strain_allow_unmapped=False, cg_xo_indel_phi_scale=scale)
    sim = SimpleNamespace()
    namespace['_apply_xo_strain_settings'](sim, args)
    assert sim.xo_indel_phi_scale == scale
