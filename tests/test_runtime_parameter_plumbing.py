"""Tests that accepted protocol controls reach their live consumers."""

from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path

import gsd.hoomd
import numpy as np
import pytest


SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATOR_ROOT))

from origamisimulations.cg.protocols.simulation import CGProtocolsMixin  # noqa: E402
from origamisimulations.cg.force_fields.bonds import (  # noqa: E402
    CGHarmonicBondsMixin,
)
from origamisimulations.cg.force_fields.dihedrals import (  # noqa: E402
    CGDihedralsMixin,
)
from origamisimulations.cg.force_fields.lj_potentials import (  # noqa: E402
    CGLJPotentialsMixin,
)
from origamisimulations.cg.integrators.integration_methods import (  # noqa: E402
    CGIntegrationMethodsMixin, _snapshot_observables,
)
from origamisimulations.cg.utils.diagnostics import (  # noqa: E402
    CGDiagnosticsMixin,
    classify_cuda_error,
)
from origamisimulations.rb.integrators.integration_methods import (  # noqa: E402
    RBIntegrationMethodsMixin,
)
from origamisimulations.rb.protocols.initialization import (  # noqa: E402
    RBInitializationMixin, apply_initial_pose_guard_route,
    load_initial_pose_guard,
)
from origamisimulations.rb.protocols.simulation import (  # noqa: E402
    RBProtocolsMixin,
)
from origamisimulations.rb.force_fields.pair_potentials import (  # noqa: E402
    RBPairPotentialsMixin,
)
from origamisimulations.rb.force_fields.dummy_bonds import (  # noqa: E402
    RBDummyBondsMixin,
)
from origamisimulations.simulations import Simulation  # noqa: E402
from origamitools.mathtools import (  # noqa: E402
    cosine_dihedral,
    harmonic_dihedral,
    rigid_body_mass_properties,
)
from origamimodels.models import RigidBody  # noqa: E402
from origamimodels.sim_prep import (  # noqa: E402
    remove_collapsed_duplex_topology,
)


def test_same_slot_duplex_turn_omits_only_degenerate_axis_terms():
    first = types.SimpleNamespace()
    second = types.SimpleNamespace()
    first.pair_nucleotide = second
    second.pair_nucleotide = first
    simulation = types.SimpleNamespace(
        map2origami={7: [first, second]},
        harmonic_bonds={(7, 7): 'b-b-far', (3, 4): 'p-p-soft-far'},
        harmonic_angles={
            (7, 7, 8): 'b-b-p-angle-far',
            (5, 7, 7): 'axis-angle-far',
            (3, 4, 5): 'p-b-p-angle',
        },
        harmonic_dihedrals={
            (6, 7, 7, 8): 'backbone-dihedral-far',
            (1, 2, 3, 4): 'backbone-dihedral-near',
        },
    )
    origami = types.SimpleNamespace(UC3B_simulation=simulation)

    omitted = remove_collapsed_duplex_topology(origami)

    assert omitted == {'bonds': 1, 'angles': 2, 'dihedrals': 1}
    assert simulation.harmonic_bonds == {(3, 4): 'p-p-soft-far'}
    assert simulation.harmonic_angles == {(3, 4, 5): 'p-b-p-angle'}
    assert simulation.harmonic_dihedrals == {
        (1, 2, 3, 4): 'backbone-dihedral-near'}


def test_repeated_particle_outside_paired_base_turn_is_rejected():
    simulation = types.SimpleNamespace(
        map2origami={7: [types.SimpleNamespace()]},
        harmonic_bonds={(7, 7): 'p-b'},
        harmonic_angles={},
        harmonic_dihedrals={},
    )
    origami = types.SimpleNamespace(UC3B_simulation=simulation)

    with pytest.raises(ValueError, match='outside a same-slot paired-base turn'):
        remove_collapsed_duplex_topology(origami)


@pytest.mark.parametrize(
    ('message', 'expected'),
    (
        ('not a device failure', None),
        ('CUDA Error', 'cuda_unspecified'),
        (
            'cudaErrorMemoryAllocation (2): out of memory',
            'cuda_out_of_memory',
        ),
        (
            'cudaErrorInvalidAddressSpace (717): invalid address space',
            'cuda_invalid_address_space',
        ),
        (
            'cudaErrorIllegalAddress (700): illegal memory access',
            'cuda_illegal_address',
        ),
        ('cudaErrorInvalidValue (1): invalid argument', 'cuda_invalid_value'),
    ),
)
def test_cuda_error_reporting_categories(monkeypatch, message, expected):
    assert classify_cuda_error(message) == expected


def test_generic_cuda_error_is_not_reported_as_out_of_memory(monkeypatch):
    lines = []
    monkeypatch.setattr(
        sys.modules[CGDiagnosticsMixin.__module__].misctools,
        'color_print',
        lambda text, *args, **kwargs: lines.append(str(text)),
    )

    CGDiagnosticsMixin()._print_sim_diagnostics('CUDA Error')

    report = '\n'.join(lines).lower()
    assert 'unspecified' in report
    assert 'must not be reported as out of memory' in report
    assert 'reducing r_buff' not in report


def test_force_diagnostics_sum_the_active_hoomd2_group():
    sim = CGDiagnosticsMixin()
    state = object()
    sim.simulation = types.SimpleNamespace(state=state)
    sim._active_energy_filter = lambda candidate: [0, 2]
    force = types.SimpleNamespace(
        energy=14.0,
        energies=np.asarray([1.0, 10.0, 3.0]),
    )
    sim.lj_potential = force
    sim.dtable = force

    assert sim.get_lj_energy() == pytest.approx(4.0)
    assert sim.get_dihedral_energy() == pytest.approx(4.0)


def test_phase_keyed_crossover_r0_reaches_live_bond_coefficients(monkeypatch):
    harmonic = types.SimpleNamespace(params={})
    sim = CGHarmonicBondsMixin()
    sim.harmonic_bond = harmonic
    sim.xo_strain_r0_scale = 0.001
    sim.xo_strain_bond_type_values = {
        'b-b-cross-strain-m0200': -20.0,
        'b-b-cross-strain-p0100': 10.0,
    }
    sim.sim_params = {
        'p-p-rigid': {'k': 900.0, 'r0': 0.68},
        'p-p-cross': {'k': 1000.0, 'r0': 0.68},
        'p-p-soft': {'k': 1000.0, 'r0': 0.68},
        'b-b': {'k': 1000.0, 'r0': 0.30368},
        'p-b': {'k': 1000.0, 'r0': 1.0},
        'b-b-cross': {'k': 1000.0, 'r0': 2.18},
    }

    sim.params_to_harmonic_bonds()

    assert harmonic.params['b-b-cross'] == {
        'k': 1000.0, 'r0': 2.18}
    assert harmonic.params['b-b-cross-strain-m0200'] == {
        'k': 1000.0, 'r0': 2.16}
    assert harmonic.params['b-b-cross-strain-p0100'] == {
        'k': 1000.0, 'r0': 2.19}
    assert sim.xo_strain_bond_r0_values == {
        'b-b-cross-strain-m0200': 2.16,
        'b-b-cross-strain-p0100': 2.19,
    }


def test_phase_keyed_crossover_r0_rejects_nonphysical_live_values(
        monkeypatch):
    harmonic = types.SimpleNamespace(params={})
    sim = CGHarmonicBondsMixin()
    sim.harmonic_bond = harmonic
    sim.xo_strain_r0_scale = 1.0
    sim.xo_strain_bond_type_values = {
        'b-b-cross-strain-m0200': -20.0}
    with pytest.raises(ValueError, match='finite and positive'):
        sim._set_xo_strain_bonds(1000.0, 2.18)


def test_reused_rb_thermostats_receive_new_temperature(monkeypatch):
    sim = RBIntegrationMethodsMixin()
    sim.nvt = None
    sim.langevin = None

    sim.set_langevin_simulation_settings(time_step=2e-5, kT=0.8)
    created = sim.langevin
    assert created.kT(0) == pytest.approx(0.8)
    sim.set_langevin_simulation_settings(time_step=1e-5, kT=0.1)
    assert sim.langevin is created
    assert created.kT(0) == pytest.approx(0.1)
    assert sim._langevin_dt == pytest.approx(1e-5)

    sim.set_nvt_simulation_settings(time_step=3e-5, kT=0.6)
    nvt = sim.nvt
    sim.set_nvt_simulation_settings(time_step=4e-5, kT=0.2)
    assert sim.nvt is nvt
    assert nvt.thermostat.kT(0) == pytest.approx(0.2)
    assert nvt.thermostat.tau == pytest.approx(1.0)
    assert sim._nvt_dt == pytest.approx(4e-5)


def test_rb_fire_integrates_rotational_degrees_of_freedom(monkeypatch):
    sim = RBIntegrationMethodsMixin()
    sim._get_rb_filter = lambda: __import__('hoomd').filter.All()
    sim._swap_integrator_to_fire = lambda: None

    sim.set_nve_simulation_settings(time_step=1e-4)
    created = sim.mode_minimize_fire
    created_method = sim.nve
    sim.set_nve_simulation_settings(time_step=2e-4)

    assert sim.mode_minimize_fire.integrate_rotational_dof is True
    assert sim.mode_minimize_fire is created
    assert sim.nve is created_method
    assert sim.mode_minimize_fire.dt == pytest.approx(2e-4)


def test_external_rb_pose_state_reaches_seed_positions_and_orientations(tmp_path):
    initial_state = tmp_path / 'predicted.gsd'
    frame = gsd.hoomd.Frame()
    frame.configuration.box = [20, 20, 20, 0, 0, 0]
    frame.particles.N = 6
    frame.particles.types = [
        'rigidbody.0', 'rigidbody.1', 'phosphate', 'base', 'dummy']
    frame.particles.typeid = np.asarray([0, 1, 2, 4, 2, 3])
    frame.particles.position = np.asarray([
        [-2.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [-2.5, 0.0, 0.0],
        [2.5, 0.0, 0.0],
    ])
    angle = 0.4
    frame.particles.orientation = np.asarray([
        [np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ])
    with gsd.hoomd.open(name=str(initial_state), mode='w') as trajectory:
        trajectory.append(frame)

    sim = RBInitializationMixin()
    sim.num_particles = 4
    sim.num_rigid_bodies = 2
    sim.particle_types = list(frame.particles.types)
    sim.particle_type_ids = [0, 1, 2, 4]
    sim.particle_positions = np.zeros((4, 3))
    sim.particle_velocities = np.ones((4, 3))
    sim.rigid_bodies = [
        types.SimpleNamespace(sim_particle_types=['phosphate']),
        types.SimpleNamespace(sim_particle_types=['base']),
    ]

    details = sim.load_initial_pose_gsd(initial_state)

    assert details == {
        'particle_count': 6,
        'seed_particle_count': 4,
        'rigid_body_count': 2,
    }
    np.testing.assert_allclose(
        sim.particle_positions, frame.particles.position[:4])
    np.testing.assert_allclose(sim.particle_velocities, 0.0)
    np.testing.assert_allclose(
        sim.particle_orientations, frame.particles.orientation[:2])


def test_external_rb_pose_state_rejects_particle_identity_mismatch(tmp_path):
    initial_state = tmp_path / 'wrong-types.gsd'
    frame = gsd.hoomd.Frame()
    frame.configuration.box = [20, 20, 20, 0, 0, 0]
    frame.particles.N = 2
    frame.particles.types = ['rigidbody.0', 'phosphate', 'dummy']
    frame.particles.typeid = np.asarray([0, 1])
    frame.particles.position = np.zeros((2, 3))
    with gsd.hoomd.open(name=str(initial_state), mode='w') as trajectory:
        trajectory.append(frame)

    sim = RBInitializationMixin()
    sim.num_particles = 2
    sim.num_rigid_bodies = 1
    sim.particle_types = list(frame.particles.types)
    sim.particle_type_ids = [0, 2]
    sim.rigid_bodies = [types.SimpleNamespace(sim_particle_types=[])]

    with pytest.raises(ValueError, match='particle identity mismatch'):
        sim.load_initial_pose_gsd(initial_state)


@pytest.mark.parametrize(
    ('decision', 'passed'),
    (
        ('accept_for_native_refinement', True),
        ('route_to_native_sphere', False),
    ),
)
def test_external_rb_pose_guard_is_bound_and_fail_closed(
        tmp_path, decision, passed):
    pose_sha = 'a' * 64
    guard_path = tmp_path / 'guard.json'
    guard_path.write_text(json.dumps({
        'prediction_gsd_sha256': pose_sha,
        'deployment_guard': {
            'schema_version': 1,
            'uses_target_arrays': False,
            'uses_untrained_heads': False,
            'direct_rb_bypass_allowed': False,
            'guard_passed': passed,
            'decision': decision,
        },
    }))
    details = load_initial_pose_guard(guard_path, pose_sha)
    assert details['decision'] == decision
    assert details['guard_passed'] is passed
    args = {
        'rb': 'auto',
        'rb_resolved_protocol': 'auto',
        'rb_executed_protocol': None,
        'rb_effective_langevin_kT': 0.1,
        'rb_effective_langevin_dt': 1e-5,
        'rb_init_pose_applied': False,
    }
    apply_initial_pose_guard_route(args, details)
    assert args['rb_init_pose_applied'] is passed
    if passed:
        assert args['rb'] == 'auto'
        assert args['rb_route_reason'] == (
            'rb-init-guard-native-refinement')
    else:
        assert args['rb'] == 'minimize'
        assert args['rb_resolved_protocol'] == 'minimize'
        assert args['rb_executed_protocol'] == 'minimize'
        assert args['rb_route_reason'] == 'rb-init-guard-sphere-fallback'


def test_external_rb_pose_guard_rejects_hash_target_or_head_mismatch(tmp_path):
    pose_sha = 'a' * 64
    guard = {
        'prediction_gsd_sha256': pose_sha,
        'deployment_guard': {
            'schema_version': 1,
            'uses_target_arrays': False,
            'uses_untrained_heads': False,
            'direct_rb_bypass_allowed': False,
            'guard_passed': True,
            'decision': 'accept_for_native_refinement',
        },
    }
    guard_path = tmp_path / 'guard.json'
    guard_path.write_text(json.dumps(guard))
    with pytest.raises(ValueError, match='SHA mismatch'):
        load_initial_pose_guard(guard_path, 'b' * 64)
    guard['deployment_guard']['uses_target_arrays'] = True
    guard_path.write_text(json.dumps(guard))
    with pytest.raises(ValueError, match='target-free'):
        load_initial_pose_guard(guard_path, pose_sha)
    guard['deployment_guard']['uses_target_arrays'] = False
    guard['deployment_guard']['uses_untrained_heads'] = True
    guard_path.write_text(json.dumps(guard))
    with pytest.raises(ValueError, match='untrained heads'):
        load_initial_pose_guard(guard_path, pose_sha)


def test_rb_special_pair_preserves_legacy_pure_repulsion(monkeypatch):
    module = sys.modules[RBDummyBondsMixin.__module__]
    potential = types.SimpleNamespace(params={}, r_cut={})
    monkeypatch.setattr(
        module.md.special_pair, 'LJ', lambda: potential)

    sim = RBDummyBondsMixin()
    sim.set_special_pair_bonds(epsilon=0.1, sigma=3.0)

    assert potential.params['rb-rb-pair'] == {
        'epsilon': 0.1, 'sigma': 3.0, 'alpha': 0.0}
    assert potential.params['rb-ss-pair']['alpha'] == 0.0
    assert potential.params['ss-ss-pair']['alpha'] == 0.0

    sim.update_special_pair_bonds(
        pair_name='rb-rb-pair', epsilon=100.0, sigma=4.5)
    assert potential.params['rb-rb-pair'] == {
        'epsilon': 100.0, 'sigma': 4.5, 'alpha': 0.0}


def test_rb_gaussian_preserves_legacy_xplor_turn_on(monkeypatch):
    module = sys.modules[RBPairPotentialsMixin.__module__]
    potential = types.SimpleNamespace(params={}, r_cut={})
    constructor = {}

    def make_gaussian(**kwargs):
        constructor.update(kwargs)
        return potential

    monkeypatch.setattr(module.md.pair, 'Gaussian', make_gaussian)
    sim = RBPairPotentialsMixin()
    sim.particle_types = ['phosphate', 'base']
    sim.get_particle_density = lambda: 0.1
    sim._choose_nlist = lambda density, name: object()
    sim._initialize_pair_table = lambda force, params: None

    sim.set_gauss_potentials(sigma=10.0, epsilon=1.0)

    assert constructor['default_r_cut'] == pytest.approx(30.0)
    assert constructor['default_r_on'] == pytest.approx(30.0)
    assert constructor['mode'] == 'xplor'


def test_rigid_body_diameter_ignores_modern_free_particle_sentinel():
    particles = types.SimpleNamespace(
        body=np.asarray([0, 0, -1, -1], dtype=np.int64),
        position=np.asarray(
            [
                [0.0, 0.0, 0.0],
                [2.0, 3.0, 6.0],
                [-100.0, 0.0, 0.0],
                [100.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )
    sim = Simulation()
    sim.simulation = types.SimpleNamespace(
        state=types.SimpleNamespace(
            get_snapshot=lambda: types.SimpleNamespace(particles=particles)
        )
    )

    assert sim.get_max_rigid_body_diameter() == pytest.approx(7.0)


def test_rigid_body_mass_properties_sum_unit_sites_and_diagonal_inertia():
    center, mass, inertia = rigid_body_mass_properties([
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])

    np.testing.assert_allclose(center, [0.0, 0.0, 0.0])
    assert mass == 2.0
    np.testing.assert_allclose(inertia, [0.0, 2.0, 2.0])


def test_rigid_body_initialization_uses_h297_center_dynamics():
    group = types.SimpleNamespace(
        coordinates=np.asarray([
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
        ]),
        velocities=np.zeros((3, 3)),
        initialize=lambda: None,
    )
    body = RigidBody()
    body.nucleotide_groups = [group]
    body.determine_dimensions = lambda: None
    body.create_virtual_helices = lambda: None

    body.initialize()

    assert body.mass == 1.0
    np.testing.assert_allclose(body.center_mass, [0.0, 2.0 / 3.0, 0.0])
    np.testing.assert_allclose(body.moment_inertia, [1.0, 1.0, 1.0])


def test_rigid_body_center_preparation_uses_h297_center_dynamics():
    group = types.SimpleNamespace(
        coordinates=np.asarray([
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
        ]),
        initialize=lambda: None,
    )
    body = RigidBody()
    body.nucleotide_groups = [group]

    body.determine_center_mass()

    assert body.mass == 1.0
    np.testing.assert_allclose(body.center_mass, [0.0, 2.0 / 3.0, 0.0])
    np.testing.assert_allclose(body.moment_inertia, [1.0, 1.0, 1.0])


def test_rb_snapshot_receives_prepared_center_masses():
    particles = types.SimpleNamespace(
        position=np.zeros((2, 3)),
        mass=np.ones(2),
        moment_inertia=np.ones((2, 3)),
        typeid=np.zeros(2, dtype=int),
        velocity=np.zeros((2, 3)),
        charge=np.zeros(2),
    )
    snapshot = types.SimpleNamespace(particles=particles)
    initialized = []
    simulation = RBInitializationMixin()
    simulation.snapshot = snapshot
    simulation.expansion_factor = 1.0
    simulation.particle_positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    simulation.particle_masses = [2424.0, 1.0]
    simulation.particle_moment_inertia = [[4.0, 5.0, 6.0], [1.0, 1.0, 1.0]]
    simulation.particle_type_ids = [0, 1]
    simulation.particle_velocities = np.zeros((2, 3))
    simulation.particle_charges = [1.0, 0.0]
    simulation.simulation = types.SimpleNamespace(
        create_state_from_snapshot=initialized.append)

    simulation.initialize_particles()

    np.testing.assert_allclose(particles.mass, [2424.0, 1.0])
    np.testing.assert_allclose(particles.moment_inertia[0], [4.0, 5.0, 6.0])
    assert initialized == [snapshot]


def test_legacy_snapshot_restore_rounds_particle_fields_only():
    source = np.asarray(
        [1.234567890123, -8.765432109876], dtype=np.float64)
    particle_fields = (
        'position',
        'velocity',
        'acceleration',
        'mass',
        'charge',
        'diameter',
        'orientation',
        'angmom',
        'moment_inertia',
    )
    particles = types.SimpleNamespace(
        **{field: source.copy() for field in particle_fields})
    constraints = types.SimpleNamespace(value=source.copy())
    snapshot = types.SimpleNamespace(
        communicator=types.SimpleNamespace(rank=0),
        particles=particles,
        constraints=constraints,
        configuration=types.SimpleNamespace(box=source.copy()),
    )
    restored = []
    sim = Simulation()
    sim.simulation = types.SimpleNamespace(
        state=types.SimpleNamespace(
            set_snapshot=lambda value: restored.append(value)))

    sim._restore_legacy_float_snapshot(snapshot)

    expected = source.astype(np.float32).astype(np.float64)
    for field in particle_fields:
        np.testing.assert_array_equal(
            getattr(snapshot.particles, field), expected)
    np.testing.assert_array_equal(snapshot.constraints.value, expected)
    np.testing.assert_array_equal(snapshot.configuration.box, source)
    assert restored == [snapshot]


def test_native_snapshot_restore_preserves_float64_particle_fields():
    source = np.asarray(
        [1.234567890123, -8.765432109876], dtype=np.float64)
    particle_fields = (
        'position',
        'velocity',
        'acceleration',
        'mass',
        'charge',
        'diameter',
        'orientation',
        'angmom',
        'moment_inertia',
    )
    particles = types.SimpleNamespace(
        **{field: source.copy() for field in particle_fields})
    constraints = types.SimpleNamespace(value=source.copy())
    snapshot = types.SimpleNamespace(
        communicator=types.SimpleNamespace(rank=0),
        particles=particles,
        constraints=constraints,
        configuration=types.SimpleNamespace(box=source.copy()),
    )
    restored = []
    sim = Simulation()
    sim.legacy_snapshot_rounding = False
    sim.simulation = types.SimpleNamespace(
        state=types.SimpleNamespace(
            set_snapshot=lambda value: restored.append(value)))

    sim._restore_legacy_float_snapshot(snapshot)

    for field in particle_fields:
        np.testing.assert_array_equal(
            getattr(snapshot.particles, field), source)
    np.testing.assert_array_equal(snapshot.constraints.value, source)
    np.testing.assert_array_equal(snapshot.configuration.box, source)
    assert restored == [snapshot]


def test_cuboid_geometry_reaches_attached_gaussian_wall(monkeypatch):
    module = sys.modules[Simulation.__module__]
    class Plane:
        def __init__(self, origin, normal):
            self.origin = origin
            self.normal = normal

    monkeypatch.setattr(
        module.hoomd.wall,
        'Plane',
        Plane,
    )
    sim = Simulation()
    sim.walls = []
    wall_force = types.SimpleNamespace(walls=['stale sphere'])
    sim.wall_force_gauss = wall_force

    sim.add_cuboid_wall(20.0, 30.0, 40.0)

    assert len(sim.wall_force_gauss.walls) == 6
    assert sim.wall_force_gauss.walls[0].origin == (10.0, 0, 0)
    assert sim.wall_force_gauss.walls[-1].origin == (0, 0, -20.0)

    sim.update_cuboid_wall(24.0, 34.0, 44.0)

    assert sim.wall_force_gauss.walls[0].origin == (12.0, 0, 0)
    assert sim.wall_force_gauss.walls[-1].origin == (0, 0, -22.0)


def test_force_handoff_expands_cuboid_without_clipping_particles():
    sim = Simulation()
    boxes = []
    walls = []
    positions = np.asarray([
        [-16.0, -2.0, 0.0],
        [14.0, 3.0, 1.0],
    ])
    sim.determine_dimensions = lambda: setattr(
        sim, 'current_particle_positions', positions.copy())
    sim.set_cuboid_box = lambda dimensions: boxes.append(dimensions)
    sim.update_cuboid_wall = lambda *dimensions: walls.append(dimensions)

    box, wall = sim.enclose_current_particles_in_cuboid(
        [30.0, 30.0, 30.0], [20.0, 20.0, 20.0], 10.0)

    assert box == [46.0, 30.0, 30.0]
    assert wall == [36.0, 20.0, 20.0]
    assert boxes == [[46.0, 30.0, 30.0]]
    assert walls == [(36.0, 20.0, 20.0)]
    np.testing.assert_array_equal(sim.current_particle_positions, positions)


def test_adaptive_cg_box_honors_requested_scale_for_large_designs():
    sim = Simulation()
    boxes = []
    positions = np.asarray([
        [-70.0, -55.0, -75.0],
        [70.0, 55.0, 75.0],
    ])
    sim.center_particles = lambda: None

    def determine_dimensions():
        sim.current_particle_positions = positions.copy()
        sim.current_Lmax = np.ptp(positions, axis=0)

    sim.determine_dimensions = determine_dimensions
    sim.set_cuboid_box = lambda dimensions: boxes.append(dimensions)

    sim.scale_cuboid_box_adaptively(
        lj_box_scale=2.0, lj_buffer_distance=10.0)

    np.testing.assert_allclose(boxes, [[290.0, 230.0, 310.0]])


def test_reused_cg_thermostats_receive_new_temperature(monkeypatch):
    sim = CGIntegrationMethodsMixin()
    sim.nvt = {True: None, False: None}
    sim.langevin = {True: None, False: None}
    sim.crossover_particles = []
    sim.particle_types = ['phosphate.0', 'base.0']
    sim.particle_type_ids = [0, 0, 1]
    sim.particle_diameters = [0.7, 0.9, 0.4]

    sim.set_langevin_simulation_settings(
        time_step=2e-4, kT=0.7, include_crossover=True)
    created = sim.langevin[True]
    assert created.gamma['phosphate.0'] == pytest.approx(0.8)
    assert created.gamma['base.0'] == pytest.approx(0.4)
    sim.set_langevin_simulation_settings(
        time_step=3e-4, kT=0.15, include_crossover=True)
    assert sim.langevin[True] is created
    assert created.kT(0) == pytest.approx(0.15)
    assert sim._langevin_dt == pytest.approx(3e-4)

    sim.set_nvt_simulation_settings(
        time_step=2e-4, kT=0.8, include_crossover=True)
    nvt = sim.nvt[True]
    sim.set_nvt_simulation_settings(
        time_step=3e-4, kT=0.25, include_crossover=True)
    assert sim.nvt[True] is nvt
    assert nvt.thermostat.kT(0) == pytest.approx(0.25)
    assert nvt.thermostat.tau == pytest.approx(1.0)
    assert sim._nvt_dt == pytest.approx(3e-4)


def test_langevin_gamma_scale_multiplies_every_diameter_derived_drag():
    sim = CGIntegrationMethodsMixin()
    sim.particle_types = ['phosphate.0', 'base.0']
    sim.particle_type_ids = [0, 0, 1]
    sim.particle_diameters = [0.7, 0.9, 0.4]
    sim.langevin_gamma_scale = 4.0
    method = types.SimpleNamespace(gamma={})

    sim._configure_langevin_gamma(method)

    assert method.gamma['phosphate.0'] == pytest.approx(3.2)
    assert method.gamma['base.0'] == pytest.approx(1.6)


@pytest.mark.parametrize('scale', [0.0, -1.0, float('nan'), float('inf')])
def test_langevin_gamma_scale_fails_closed_for_invalid_values(scale):
    sim = CGIntegrationMethodsMixin()
    sim.particle_types = ['base.0']
    sim.particle_type_ids = [0]
    sim.particle_diameters = [0.4]
    sim.langevin_gamma_scale = scale
    with pytest.raises(RuntimeError, match='finite and positive'):
        sim._configure_langevin_gamma(types.SimpleNamespace(gamma={}))


def test_annealing_records_requested_timestep_schedule_and_stage(monkeypatch):
    module = sys.modules[CGIntegrationMethodsMixin.__module__]
    created = []

    class FakeLangevin:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.gamma = {}
            self.legacy_rng = False
            created.append(self)

    monkeypatch.setattr(module.md.methods, 'Langevin', FakeLangevin)
    stage_rows = []
    monkeypatch.setattr(
        module.misctools,
        'stage_end',
        lambda stage, started, **kwargs: stage_rows.append((stage, kwargs)),
    )

    sim = CGIntegrationMethodsMixin()
    sim.walltime_hit = False
    sim.num_steps = 10
    sim.simulation = types.SimpleNamespace(timestep=10)
    sim.particle_types = ['base.0']
    sim.particle_type_ids = [0]
    sim.particle_diameters = [0.4]
    sim.langevin_gamma_scale = 0.25
    sim.legacy_langevin_rng = False
    sim.profile_langevin = False
    sim._logged_production_nick_state = True
    sim.cg_converge_log = False
    sim.cg_converge_stop = False
    sim._get_cg_filter = lambda include: ('filter', include)
    swaps = []
    sim._swap_to_md = lambda method, time_step: swaps.append((method, time_step))
    sim.run_upto = lambda target, profile=False: None

    sim.run_annealing_langevin(
        total_steps=7,
        kT_start=1.0,
        kT_end=0.1,
        schedule='linear',
        time_step=3e-5,
        include_crossover=True,
        monitor=False,
    )

    assert sim.num_steps == 17
    assert sim._langevin_dt == pytest.approx(3e-5)
    assert sim._langevin_schedule == 'linear'
    assert created[0].gamma['base.0'] == pytest.approx(0.1)
    assert swaps[0][1] == pytest.approx(3e-5)
    assert stage_rows == [
        ('cg_langevin', {
            'requested_steps': 7,
            'executed_steps': 7,
            'call_index': 0,
            'include_crossover': True,
            'status': 'ok',
        })
    ]


def test_fire_quench_records_its_requested_and_executed_work(monkeypatch):
    module = sys.modules[CGIntegrationMethodsMixin.__module__]
    stage_rows = []
    monkeypatch.setattr(
        module.misctools,
        'stage_end',
        lambda stage, started, **kwargs: stage_rows.append((stage, kwargs)),
    )
    snapshot = types.SimpleNamespace(
        communicator=types.SimpleNamespace(rank=0),
        particles=types.SimpleNamespace(velocity=np.ones((2, 3))),
    )
    sim = CGIntegrationMethodsMixin()
    sim.walltime_hit = False
    sim.num_steps = 25
    sim.simulation = types.SimpleNamespace(
        state=types.SimpleNamespace(
            get_snapshot=lambda: snapshot,
            set_snapshot=lambda value: None,
        )
    )
    sim.mode_minimize_fire = types.SimpleNamespace(converged=True)
    sim.set_nve_simulation_settings = lambda **kwargs: None
    sim._swap_to_fire = lambda: None

    sim.fire_quench(time_step=1e-5, max_steps=100)

    np.testing.assert_array_equal(snapshot.particles.velocity, 0.0)
    assert stage_rows == [
        ('cg_fire_quench', {
            'requested_steps': 100,
            'executed_steps': 0,
            'include_crossover': True,
            'status': 'ok',
        })
    ]


def test_legacy_langevin_rng_is_opt_in_and_fails_closed_without_engine_patch():
    sim = CGIntegrationMethodsMixin()
    compatible_method = types.SimpleNamespace(legacy_rng=False)

    sim.legacy_langevin_rng = True
    sim._configure_legacy_langevin_rng(compatible_method)
    assert compatible_method.legacy_rng is True

    sim.legacy_langevin_rng = False
    sim._configure_legacy_langevin_rng(compatible_method)
    assert compatible_method.legacy_rng is False

    sim.legacy_langevin_rng = True
    with pytest.raises(RuntimeError, match='legacy-RNG source build'):
        sim._configure_legacy_langevin_rng(types.SimpleNamespace())


def test_unmonitored_cg_langevin_chunks_reach_the_exact_target(monkeypatch):
    integrator = object()
    targets = []
    sim = CGIntegrationMethodsMixin()
    sim.num_steps = 100
    sim.walltime_hit = False
    sim.langevin = {True: integrator}
    sim.profile_langevin = False
    sim.log_nick_state = lambda tag: None
    sim.run_upto = lambda target, profile=False: targets.append(target)
    sim._swap_to_md = lambda method, time_step: None
    sim.folding_protocol_run_upto(
        langevin_steps=23, include_crossover=True)
    assert sim.num_steps == 123
    assert targets[-1] == 123
    assert all(right > left for left, right in zip(targets, targets[1:]))


def test_walltime_stop_prevents_any_later_step_accounting(monkeypatch):
    sim = CGIntegrationMethodsMixin()
    sim.num_steps = 123
    sim.walltime_hit = True
    sim.folding_protocol_run_upto(
        nve_steps=10, nvt_steps=10, langevin_steps=10)
    assert sim.num_steps == 123


def test_absolute_walltime_deadline_can_transfer_between_stage_objects(
        monkeypatch):
    rb_stage = Simulation()
    cg_stage = Simulation()
    rb_stage.set_wall_time(0.5)

    cg_stage.set_wall_time_deadline(rb_stage._walltime_deadline)

    assert cg_stage._walltime_deadline == rb_stage._walltime_deadline
    assert float(__import__('os').environ['HOOMD_WALLTIME_STOP']) == pytest.approx(
        rb_stage._walltime_deadline)


def test_gpu_initialization_preserves_reference_error_checking(monkeypatch):
    module = sys.modules[Simulation.__module__]
    device = types.SimpleNamespace(gpu_error_checking=False)
    monkeypatch.setattr(
        module.hoomd.device, 'GPU', lambda **kwargs: device)
    monkeypatch.setattr(
        module.hoomd, 'Simulation',
        lambda device, seed: types.SimpleNamespace(device=device, seed=seed))

    sim = Simulation()
    sim.initialize_relax_md(gpu_id=0, force_cpu=False)

    assert device.gpu_error_checking is True


def test_integrator_handoff_does_not_destroy_force_objects():
    sim = Simulation()
    force = object()
    sim.harmonic_bond = force

    class OldForces(list):
        clear_called = False

        def clear(self):
            self.clear_called = True
            super().clear()

    old_forces = OldForces([force])
    old_integrator = types.SimpleNamespace(forces=old_forces)
    sim.simulation = types.SimpleNamespace(
        operations=types.SimpleNamespace(integrator=old_integrator))
    replacement = types.SimpleNamespace(forces=None)

    sim._apply_forces_to_integrator(replacement)

    assert not old_forces.clear_called
    assert old_forces == [force]
    assert replacement.forces == [force]


def test_h710_heavy_particle_logs_sum_active_forces():
    sim = Simulation()
    sim.num_particles = 2
    sim.harmonic_bond = types.SimpleNamespace(
        forces=np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        energies=np.asarray([7.0, 8.0]),
    )
    sim.harmonic_angle = types.SimpleNamespace(
        forces=np.asarray([[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]]),
        energies=np.asarray([0.25, 0.5]),
    )

    np.testing.assert_allclose(
        sim._particle_net_force(),
        [[1.5, 3.0, 4.5], [6.0, 7.5, 9.0]],
    )
    np.testing.assert_allclose(
        sim._particle_net_energy(),
        [7.25, 8.5],
    )

    sim._disabled_forces.add(id(sim.harmonic_angle))
    np.testing.assert_allclose(
        sim._particle_net_force(),
        sim.harmonic_bond.forces,
    )
    np.testing.assert_allclose(
        sim._particle_net_energy(),
        sim.harmonic_bond.energies,
    )


def test_lightlogs_disables_h710_particle_logger():
    sim = Simulation()
    sim.heavy_logs = False
    assert sim._make_particle_logger() is None


@pytest.mark.parametrize(
    ('requested', 'expected'),
    ((None, 'tree'), ('tree', 'tree'), ('cell', 'cell')),
)
def test_cg_neighbor_list_matches_legacy_default_exclusions(
        monkeypatch, requested, expected):
    module = sys.modules[CGLJPotentialsMixin.__module__]
    captured = {}
    marker = object()

    def make_neighbor_list(kind):
        def factory(**kwargs):
            captured['kind'] = kind
            captured['kwargs'] = kwargs
            return marker
        return factory

    monkeypatch.setattr(
        module.md.nlist, 'Tree', make_neighbor_list('tree'))
    monkeypatch.setattr(
        module.md.nlist, 'Cell', make_neighbor_list('cell'))
    if requested is None:
        monkeypatch.delenv('ORIGAMISIM_CG_NLIST', raising=False)
    else:
        monkeypatch.setenv('ORIGAMISIM_CG_NLIST', requested)
    sim = CGLJPotentialsMixin()
    sim.nlist_check_period = 7

    assert sim._make_lj_neighbor_list(0.25) is marker
    assert captured == {
        'kind': expected,
        'kwargs': {
            'buffer': 0.25,
            'exclusions': ['body', 'bond', 'constraint'],
            'rebuild_check_delay': 7,
            'check_dist': True,
        },
    }


def test_cg_neighbor_list_rejects_unknown_policy(monkeypatch):
    monkeypatch.setenv('ORIGAMISIM_CG_NLIST', 'unknown')
    sim = CGLJPotentialsMixin()
    sim.nlist_check_period = 7

    with pytest.raises(
            ValueError, match='ORIGAMISIM_CG_NLIST must be cell or tree'):
        sim._make_lj_neighbor_list(0.25)


def test_electrostatics_ramp_preserves_requested_box_policy():
    sim = CGLJPotentialsMixin()
    sim.sim_params = {
        'lj-p-p-intrin': {'r0': 0.5},
        'el-p-p': {'k': 2.0, 'r0': 0.8},
    }
    sim.update_lj_potentials = lambda *args, **kwargs: None
    minimize_calls = []
    sim.minimize = lambda **kwargs: minimize_calls.append(kwargs)

    sim.ramp_up_electrostatics(
        nsteps=3,
        simulation_steps=123,
        dt=0.0002,
        box_scale=2.5,
        buffer_distance=40.0)

    assert len(minimize_calls) == 3
    assert all(call['box_scale'] == pytest.approx(2.5)
               for call in minimize_calls)
    assert all(call['buffer_distance'] == pytest.approx(40.0)
               for call in minimize_calls)


@pytest.mark.parametrize(
    ('gpu', 'density', 'requested', 'detected_extreme', 'omitted_extreme',
     'expected'),
    (
        (True, 0.01, 'auto', 0, 0, 'cell'),
        (False, 0.01, 'auto', 0, 0, 'tree'),
        (False, 0.20, 'auto', 0, 0, 'cell'),
        (True, 0.01, 'auto', 1, 0, 'tree'),
        (False, 0.20, 'auto', 1, 0, 'tree'),
        (True, 0.01, 'auto', 1, 1, 'cell'),
        (False, 0.20, 'auto', 1, 1, 'cell'),
        (True, 0.01, 'tree', 0, 0, 'tree'),
        (False, 0.20, 'tree', 0, 0, 'tree'),
        (True, 0.01, 'cell', 1, 0, 'cell'),
    ),
)
def test_rb_neighbor_list_policy(
        monkeypatch, gpu, density, requested, detected_extreme,
        omitted_extreme, expected):
    module = sys.modules[RBPairPotentialsMixin.__module__]
    constructed = []

    def construct(kind):
        def factory(**kwargs):
            constructed.append((kind, kwargs))
            return kind
        return factory

    monkeypatch.setattr(module, '_is_gpu_device', lambda simulation: gpu)
    monkeypatch.setattr(module.md.nlist, 'Cell', construct('cell'))
    monkeypatch.setattr(module.md.nlist, 'Tree', construct('tree'))
    monkeypatch.setenv('ORIGAMISIM_RB_NLIST', requested)

    sim = RBPairPotentialsMixin()
    sim.simulation = object()
    sim.density_cutoff = 0.1
    sim.origami = types.SimpleNamespace(extreme_insertion_report={
        'detected_sites': detected_extreme,
        'omitted_sites': omitted_extreme,
    })

    assert sim._choose_nlist(density, 'test') == expected
    assert constructed == [
        (expected, {'buffer': 0.4,
                    'exclusions': ['bond', 'angle', 'body']})]


@pytest.mark.parametrize(
    ('requested', 'memory_high', 'expected'),
    (
        ('auto', True, 'tree'),
        ('auto', False, 'cell'),
        ('cell', True, 'cell'),
    ),
)
def test_rb_neighbor_list_uses_tree_when_cell_memory_estimate_is_high(
        monkeypatch, requested, memory_high, expected):
    module = sys.modules[RBPairPotentialsMixin.__module__]
    monkeypatch.setattr(module, '_is_gpu_device', lambda simulation: True)
    monkeypatch.setattr(module.md.nlist, 'Cell', lambda **kwargs: 'cell')
    monkeypatch.setattr(module.md.nlist, 'Tree', lambda **kwargs: 'tree')
    monkeypatch.setenv('ORIGAMISIM_RB_NLIST', requested)

    sim = RBPairPotentialsMixin()
    sim.simulation = object()
    sim.density_cutoff = 0.1
    sim._pair_memory_high = memory_high

    assert sim._choose_nlist(0.01, 'test') == expected


def test_neighbor_list_provenance_records_effective_buffer_and_nmax_history(
        monkeypatch, tmp_path):
    nlist = types.SimpleNamespace(
        buffer=0.2,
        allocated_nmax=[4, 4],
        allocated_nlist_bytes=128,
        num_builds=1)
    sim = CGDiagnosticsMixin()
    sim.nl_lj = nlist
    sim.num_steps = 0
    sim.simulation = types.SimpleNamespace(timestep=0)
    target = tmp_path / 'nlist_provenance.json'

    sim.configure_nlist_provenance(
        str(target), requested_r_buff=0.25, attempt_r_buff=0.2,
        python_backoff_count=1, nmax_cap=512, check_period=20)
    sim.record_nlist_provenance('initialized')

    nlist.buffer = 0.2 * 0.8 ** 2
    nlist.allocated_nmax = [64, 68]
    nlist.allocated_nlist_bytes = 4096
    nlist.num_builds = 3
    sim.num_steps = 100
    sim.simulation.timestep = 100
    sim.record_nlist_provenance('post-run')
    sim.record_nlist_provenance('final')

    payload = __import__('json').loads(target.read_text())
    assert payload['requested_r_buff'] == pytest.approx(0.25)
    assert payload['attempt_r_buff'] == pytest.approx(0.2)
    assert payload['python_backoff_count'] == 1
    assert payload['engine_r_buff_initial'] == pytest.approx(0.2)
    assert payload['engine_r_buff_final'] == pytest.approx(0.128)
    assert payload['engine_r_buff_shrink_count'] == 2
    assert [sample['event'] for sample in payload['nmax_history']] == [
        'initialized', 'post-run', 'final']
    assert payload['nmax_history'][-1]['nmax'] == [64, 68]

    nlist.buffer = object()
    sim.record_nlist_provenance('run-error')
    assert __import__('json').loads(target.read_text()) == payload


def test_energy_telemetry_reports_named_force_components():
    sim = Simulation()
    sim.num_particles = 4
    sim.simulation = types.SimpleNamespace(timestep=12)
    sim._thermo = types.SimpleNamespace(
        potential_energy=14.0,
        kinetic_energy=2.0,
        kinetic_temperature=0.75,
    )
    sim.harmonic_bond = types.SimpleNamespace(energy=6.0)
    sim.lj_potential = types.SimpleNamespace(energy=8.0)

    observed = sim._get_energy_telemetry()

    assert observed['potential_energy'] == pytest.approx(14.0)
    assert observed['potential_energy_per_particle'] == pytest.approx(3.5)
    assert observed['kinetic_temperature'] == pytest.approx(0.75)
    assert 'temperature' not in observed
    assert observed['component_energy'] == {
        'harmonic_bond': 6.0,
        'lj_potential': 8.0,
    }
    assert observed['component_sum_minus_total'] == pytest.approx(0.0)


def test_snapshot_observables_unwrap_periodic_images_for_rg():
    snapshot = types.SimpleNamespace(
        particles=types.SimpleNamespace(
            position=np.asarray([[4.0, 0.0, 0.0], [-4.0, 0.0, 0.0]]),
            image=np.asarray([[0, 0, 0], [1, 0, 0]]),
        ),
        configuration=types.SimpleNamespace(
            box=np.asarray([10.0, 20.0, 30.0, 0.0, 0.0, 0.0])),
    )

    observed = _snapshot_observables(snapshot)

    assert observed['radius_of_gyration_nm'] == pytest.approx(1.0)
    assert observed['max_radius_nm'] == pytest.approx(1.0)
    assert observed['box_lx_nm'] == pytest.approx(10.0)


def test_monitored_langevin_writes_initial_and_checkpoint_energy(tmp_path):
    snapshot = types.SimpleNamespace(
        communicator=types.SimpleNamespace(rank=0),
        particles=types.SimpleNamespace(
            position=np.asarray([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
            image=np.zeros((2, 3), dtype=int),
        ),
        configuration=types.SimpleNamespace(
            box=np.asarray([10.0, 10.0, 10.0, 0.0, 0.0, 0.0])),
    )

    class Recorder(CGIntegrationMethodsMixin):
        def __init__(self):
            self.walltime_hit = False
            self.num_steps = 0
            self.cg_converge_check_period = 5
            self.cg_converge_window = 1
            self.cg_converge_min_rel = 0.05
            self.cg_converge_patience = 3
            self.cg_converge_stop = False
            self.cg_energy_trace = True
            self._langevin_dt = 0.2
            self.movie_filename = str(tmp_path / 'phase_2.gsd')
            self.simulation = types.SimpleNamespace(
                state=types.SimpleNamespace(get_snapshot=lambda: snapshot))
            self.energy_reads = 0

        def run_upto(self, target, profile=False):
            assert target == self.num_steps

        def _windowed_drift(self, now, before):
            return float(np.mean(np.linalg.norm(now - before, axis=1)))

        def _get_energy_telemetry(self):
            self.energy_reads += 1
            return {
                'potential_energy': 4.0,
                'potential_energy_per_particle': 2.0,
                'component_energy': {'harmonic_bond': 4.0},
            }

    recorder = Recorder()
    recorder._run_langevin_monitored(10)

    payload = __import__('json').loads(
        (tmp_path / 'converge_trace.json').read_text())
    assert payload['schema'] == 'origamisim.langevin_checkpoint_trace/v1'
    assert payload['energy_trace_enabled'] is True
    assert payload['langevin_gamma_scale'] == pytest.approx(1.0)
    assert payload['langevin_temperature_schedule'] == 'constant'
    assert payload['initial_telemetry']['relative_step'] == 0
    assert [row['relative_step'] for row in payload['trace']] == [5, 10]
    assert payload['nominal_integrated_duration'] == pytest.approx(2.0)
    assert recorder.energy_reads == 3
    assert payload['energy_read_seconds'] >= 0.0


def test_monitored_langevin_stops_from_aligned_blocks(tmp_path):
    positions = np.asarray([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
    ])
    snapshot = types.SimpleNamespace(
        communicator=types.SimpleNamespace(rank=0),
        particles=types.SimpleNamespace(
            N=4,
            position=positions,
            image=np.zeros((4, 3), dtype=int),
        ),
        bonds=types.SimpleNamespace(
            N=3,
            group=np.asarray([[0, 1], [1, 2], [2, 3]], dtype=int),
        ),
        configuration=types.SimpleNamespace(
            box=np.asarray([10.0, 10.0, 10.0, 0.0, 0.0, 0.0])),
    )

    class Recorder(CGIntegrationMethodsMixin):
        def __init__(self):
            self.walltime_hit = False
            self.num_steps = 0
            self.cg_converge_check_period = 1
            self.cg_converge_window = 1
            self.cg_converge_min_rel = 0.05
            self.cg_converge_patience = 2
            self.cg_converge_stop = True
            self.cg_energy_trace = False
            self.cg_converge_rule = 'aligned_block'
            self.cg_converge_block_frames = 2
            self.cg_converge_min_steps = 4
            self.cg_converge_z_threshold = 8.0
            self._langevin_dt = 0.2
            self.movie_filename = str(tmp_path / 'phase_2.gsd')
            self.simulation = types.SimpleNamespace(
                state=types.SimpleNamespace(get_snapshot=lambda: snapshot))

        def run_upto(self, target, profile=False):
            assert target == self.num_steps

        def _windowed_drift(self, now, before):
            return float(np.mean(np.linalg.norm(now - before, axis=1)))

    recorder = Recorder()
    recorder._run_langevin_monitored(10)

    payload = __import__('json').loads(
        (tmp_path / 'converge_trace.json').read_text())
    assert payload['convergence_rule'] == 'aligned_block'
    assert payload['energy_trace_enabled'] is False
    assert payload['converged_at'] == 6
    assert payload['executed_steps'] == 6
    assert payload['aligned_block_config'] == {
        'block_frames': 2,
        'minimum_steps': 4,
        'z_threshold': 8.0,
        'patience': 2,
        'energy_z_threshold': None,
    }
    assert [row['end_relative_step']
            for row in payload['aligned_block_observations']] == [2, 4, 6]
    assert payload['aligned_block_observations'][-1]['would_stop'] is True


class _ProtocolRecorder(CGProtocolsMixin):
    def __init__(self):
        self.current_Lmax = [1.0, 1.0, 1.0]
        self.kT_langevin = 0.4
        self.anneal_schedule = None
        self.anneal_tmin = 0.1
        self.walltime_hit = False
        self.cycle_strategy = None
        self.quench_enabled = False
        self.select_frames = 0
        self._lj_deferred = False
        self.langevin_settings = []
        self.runs = []
        self.anneals = []
        self.minimize_calls = []
        self.far_fractions = []
        self.far_bond_fractions = []
        self.far_directional_fractions = []
        self.events = []
        self.cycling_dts = []
        self.endpoint_writes = []
        self.sidecars = []
        self.simulation = types.SimpleNamespace(
            state=types.SimpleNamespace(
                box=types.SimpleNamespace(Lx=10.0, Ly=11.0, Lz=12.0)))

    def determine_dimensions(self):
        pass

    def minimize(self, **kwargs):
        self.minimize_calls.append(kwargs)

    def set_langevin_simulation_settings(self, **kwargs):
        self.langevin_settings.append(kwargs)

    def set_nvt_simulation_settings(self, **kwargs):
        self.events.append(('nvt', kwargs))

    def folding_protocol_run_upto(self, **kwargs):
        self.runs.append(kwargs)

    def run_annealing_langevin(self, **kwargs):
        self.anneals.append(kwargs)

    def run_cycling_protocol(self, langevin_dt=0.0001):
        self.cycling_dts.append(langevin_dt)

    def write_movie_endpoint(self, force=False):
        self.endpoint_writes.append(force)

    def _write_protocol_sidecar(self, filename, payload):
        self.sidecars.append((filename, payload))
        return True

    def scale_far_potentials(self, fraction):
        self.far_fractions.append(fraction)

    def scale_far_bond_potentials(self, fraction):
        self.far_bond_fractions.append(fraction)
        self.events.append(('far_bond', fraction))

    def scale_far_directional_potentials(self, fraction):
        self.far_directional_fractions.append(fraction)
        self.events.append(('far_directional', fraction))

    def get_lj_energy(self):
        return 0.0

    def catch_sim_error(self, err):
        raise err

    def __getattr__(self, name):
        if name in {
            'clamp_particles_to_box', 'disable_far_potentials',
            'disable_near_backbone_dihedrals', 'enable_electrostatics_full',
            'enable_far_potentials', 'enable_near_backbone_dihedrals',
            'ramp_up_electrostatics', 'scale_all_lj',
            'scale_cuboid_box_adaptively', 'set_lj_potentials',
            'switch_movie_gsd', 'update_export_PDB', 'zero_velocities',
        }:
            return lambda *args, **kwargs: self.events.append(
                (name, args, kwargs))
        raise AttributeError(name)


class _NeverConvergedFire:
    def __init__(self):
        self._cpp_obj = object()
        self.converged = False
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1


class _SmallDisplacementMinimizeRecorder(CGProtocolsMixin):
    def __init__(self):
        self.walltime_hit = False
        self.unit_steps = 1000
        self.rmsd = 0.0
        self.mode_minimize_fire = _NeverConvergedFire()
        self._cg_run_count = 3
        self.run_steps = []
        self.logged_steps = None
        self.velocity_resets = 0
        self.box_rescales = 0

    def partition_simulation_times(self, total_steps, unit_steps):
        return [unit_steps] * (total_steps // unit_steps)

    def set_nve_simulation_settings(self, **kwargs):
        pass

    def zero_velocities(self):
        self.velocity_resets += 1

    def folding_protocol_run_upto(self, nve_steps, include_crossover):
        self.run_steps.append(nve_steps)

    def scale_cuboid_box_adaptively(self, *args):
        self.box_rescales += 1

    def take_snapshot(self):
        pass

    def calculate_rmsd(self):
        self.rmsd = 0.0

    def update_export_PDB(self):
        pass

    def _get_potential_energy(self):
        return 1.0

    def get_dihedral_energy(self):
        return 0.0

    def get_lj_energy(self):
        return 0.0

    def _log_fire_minimize(self, total_steps, converged_reason):
        self.logged_steps = (total_steps, converged_reason)

    def catch_sim_error(self, err):
        raise err


class _RBSmallDisplacementMinimizeRecorder(RBProtocolsMixin):
    def __init__(self):
        self.walltime_hit = False
        self.unit_steps = 1000
        self.num_steps = 0
        self.rmsd = 0.0
        self.mode_minimize_fire = _NeverConvergedFire()
        self.run_steps = []
        self.velocity_resets = 0

    def partition_simulation_times(self, total_steps, unit_steps):
        return [unit_steps] * (int(total_steps) // unit_steps)

    def set_nve_simulation_settings(self, **kwargs):
        pass

    def zero_velocities(self):
        self.velocity_resets += 1

    def folding_protocol_run_upto(self, nve_steps):
        self.run_steps.append(nve_steps)
        self.num_steps += nve_steps

    def take_snapshot(self):
        pass

    def calculate_rmsd(self):
        self.rmsd = 0.0

    def _get_potential_energy(self):
        return 1.0

    def log_custom_state(self, *args, **kwargs):
        pass

    def catch_sim_error(self, err):
        raise err


class _RBForceRampRecorder(RBProtocolsMixin):
    def __init__(self):
        self.num_steps = 0
        self.events = []
        self.minimize_calls = []

    def set_gauss_potentials(self, **kwargs):
        self.events.append(('set_gauss', kwargs))

    def update_gauss_potentials(self, **kwargs):
        self.events.append(('update_gauss', kwargs))

    def update_lj_potentials(self, **kwargs):
        self.events.append(('update_lj', kwargs))

    def set_lj_potentials(self, **kwargs):
        self.events.append(('set_lj', kwargs))

    def set_special_harmonic_bonds(self, **kwargs):
        self.events.append(('special_harmonic', kwargs))

    def set_dummy_bonds(self, **kwargs):
        self.events.append(('dummy', kwargs))

    def update_harmonic_bonds(self, **kwargs):
        self.events.append(('harmonic', kwargs))

    def update_special_pair_bonds(self, **kwargs):
        self.events.append(('special_pair', kwargs))

    def clamp_particles_to_box(self, **kwargs):
        self.events.append(('clamp', kwargs))

    def log_custom_state(self, *args, **kwargs):
        self.events.append(('log', args, kwargs))

    def minimize(self, **kwargs):
        self.minimize_calls.append(kwargs)

    def _compute_lj_ramp(self):
        return [0.001, 0.1, 1.0], [1e-6, 5e-5, 1e-4]


def test_small_chunk_displacement_does_not_claim_fire_convergence():
    sim = _SmallDisplacementMinimizeRecorder()

    sim.minimize(nve_steps=3000)

    assert sim.run_steps == [1000, 1000, 1000]
    assert sim.logged_steps == (3000, None)
    assert sim.mode_minimize_fire.reset_calls == 1
    assert sim.velocity_resets == 1
    assert sim.box_rescales == 0


def test_rb_small_chunk_displacement_does_not_claim_fire_convergence():
    sim = _RBSmallDisplacementMinimizeRecorder()

    sim.minimize(nve_steps=3000)

    assert sim.run_steps == [1000, 1000, 1000]
    assert sim.mode_minimize_fire.reset_calls == 1
    assert sim.velocity_resets == 1


def test_rb_h297_stage_can_exit_on_chunk_displacement():
    sim = _RBSmallDisplacementMinimizeRecorder()

    sim.minimize(nve_steps=3000, allow_displacement_exit=True)

    assert sim.run_steps == [1000]
    assert sim.mode_minimize_fire.reset_calls == 1
    assert sim.velocity_resets == 1


def test_rb_single_body_force_turn_on_uses_conservative_ramps():
    sim = _RBForceRampRecorder()

    sim._run_single_body_gauss_ramp(simulation_steps=12000)
    gauss = [event[1]['epsilon'] for event in sim.events
             if event[0] in ('set_gauss', 'update_gauss')]
    assert gauss == [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    assert [call['time_step'] for call in sim.minimize_calls] == [
        1e-6, 1e-5, 5e-5, 1e-4, 1e-4, 1e-4]
    assert all(call['nve_steps'] == pytest.approx(2000)
               for call in sim.minimize_calls)

    sim.events.clear()
    sim.minimize_calls.clear()
    sim._run_single_body_lj_ramp(simulation_steps=10000)
    assert [event[1]['epsilon'] for event in sim.events
            if event[0] == 'update_lj'] == [0.001, 0.1, 1.0]
    assert [call['time_step'] for call in sim.minimize_calls] == [
        1e-6, 5e-5, 1e-4]
    assert all(call['nve_steps'] == pytest.approx(2000)
               for call in sim.minimize_calls)


def test_rb_minimize_lj_force_cache_starts_at_first_ramp_strength():
    sim = _RBForceRampRecorder()

    ramp, timesteps = sim._prepare_minimize_lj_ramp()

    assert ramp == [0.001, 0.1, 1.0]
    assert timesteps == [1e-6, 5e-5, 1e-4]
    assert sim.events == [
        ('set_lj', {}),
        ('update_lj', {'epsilon': 0.001}),
        ('log', (0, 'lj_on'), {'lj_epsilon': 0.001}),
    ]


def test_extreme_rigid_body_keeps_stable_timestep_at_full_lj_strength():
    sim = RBPairPotentialsMixin()
    sim.get_max_rigid_body_diameter = lambda: 647.5

    ramp, timesteps = sim._compute_lj_ramp()

    assert ramp[-3:] == [0.75, 0.9, 1.0]
    assert timesteps[-3:] == [1e-5, 1e-5, 1e-5]


def test_rb_minimize_expansion_handoff_is_monotone_and_exact_at_endpoint():
    sim = _RBForceRampRecorder()

    sim._run_sphere_expansion_ramp(
        sphere_nn_distance=37.0, simulation_steps=8000)
    spring_constants = [
        event[1]['spring_constant'] for event in sim.events
        if event[0] == 'special_harmonic' and
        event[1]['bond_name'] == 'rb-rb-harmonic']
    assert spring_constants == [0.1, 1.0, 10.0, 100.0]
    assert all(call['nve_steps'] == pytest.approx(2000)
               for call in sim.minimize_calls)

    sim.events.clear()
    sim.minimize_calls.clear()
    sim._run_sphere_transition_ramp(
        sphere_maximum_radius=50.0,
        sphere_nn_distance=37.0,
        simulation_steps=8000)
    rb_special = [
        event[1] for event in sim.events
        if event[0] == 'special_harmonic' and
        event[1]['bond_name'] == 'rb-rb-harmonic']
    rb_dummy = [
        event[1] for event in sim.events
        if event[0] == 'dummy' and event[1]['bond_name'] == 'dummy-rb']
    rb_pair = [event[1] for event in sim.events
               if event[0] == 'special_pair']
    assert [row['spring_constant'] for row in rb_special] == pytest.approx(
        [99.9, 99.0, 90.0, 0.0])
    assert [row['spring_constant'] for row in rb_dummy] == pytest.approx(
        [0.1, 1.0, 10.0, 100.0])
    assert [row['epsilon'] for row in rb_pair] == pytest.approx(
        [0.0001, 0.001, 0.01, 0.1])
    assert rb_special[-1]['r0_constant'] == 0.0
    assert rb_dummy[-1] == {
        'bond_name': 'dummy-rb',
        'spring_constant': 100.0,
        'r0_constant': 50.0,
    }
    assert rb_pair[-1] == {
        'pair_name': 'rb-rb-pair',
        'sigma': 37.0,
        'epsilon': 0.1,
    }


def test_rb_h297_expansion_handoff_is_direct_and_displacement_bounded():
    sim = _RBForceRampRecorder()

    sim._run_h297_sphere_expansion(
        sphere_nn_distance=37.0, simulation_steps=8000)
    spring_constants = [
        event[1]['spring_constant'] for event in sim.events
        if event[0] == 'special_harmonic']
    assert spring_constants == [100, 100, 100]
    assert sim.minimize_calls == [{
        'time_step': 0.0001,
        'nve_steps': 8000,
        'allow_displacement_exit': True,
    }]

    sim.events.clear()
    sim.minimize_calls.clear()
    sim._run_h297_sphere_transition(
        sphere_maximum_radius=50.0,
        sphere_nn_distance=37.0,
        simulation_steps=8000)
    assert [event[1]['spring_constant'] for event in sim.events
            if event[0] == 'special_harmonic'] == [0.0, 0.0, 0.0]
    assert [event[1]['spring_constant'] for event in sim.events
            if event[0] == 'dummy'] == [100.0, 100.0]
    assert [event[1]['epsilon'] for event in sim.events
            if event[0] == 'special_pair'] == [0.1]
    assert sim.minimize_calls == [{
        'time_step': 0.0001,
        'nve_steps': 8000,
        'allow_displacement_exit': True,
    }]


@pytest.mark.parametrize(
    ('method_name', 'kwargs'),
    (
        ('short_protocol', {'simulation_steps': 10}),
        ('single_step_protocol', {'num_steps': 0, 'simulation_steps': 10}),
        ('multi_step_minimize_protocol',
         {'num_steps': 0, 'simulation_steps': 10}),
        ('fast_minimize_protocol', {'simulation_steps': 10}),
        ('langevin_only_protocol', {}),
        ('multi_step_simulate_protocol',
         {'num_steps': 0, 'simulation_steps': 10}),
    ),
)
def test_every_cg_langevin_route_uses_the_requested_timestep(method_name, kwargs):
    sim = _ProtocolRecorder()
    getattr(sim, method_name)(
        final_steps=7, langevin_dt=0.00037, **kwargs)
    assert sim.langevin_settings
    assert all(call['time_step'] == 0.00037
               for call in sim.langevin_settings)
    terminal = [run for run in sim.runs if run.get('langevin_steps') == 7]
    assert terminal and terminal[-1]['monitor'] is True
    assert all(not run.get('monitor', False) for run in sim.runs
               if run.get('langevin_steps') != 7)


def test_fast_route_honors_annealing_instead_of_running_constant_temperature():
    sim = _ProtocolRecorder()
    sim.anneal_schedule = 'linear'
    sim.fast_minimize_protocol(
        simulation_steps=10, final_steps=9, langevin_dt=0.00023)
    assert not sim.langevin_settings
    assert sim.anneals[-1]['time_step'] == 0.00023
    assert sim.anneals[-1]['monitor'] is True


def test_post_langevin_cycling_receives_the_requested_timestep():
    sim = _ProtocolRecorder()
    sim.cycle_strategy = 'greedy'
    sim.single_step_protocol(
        num_steps=0, simulation_steps=10, final_steps=9,
        langevin_dt=0.00023)
    assert sim.cycling_dts == [0.00023]
    assert sim.endpoint_writes == [True]


def test_frame_selection_persists_inputs_and_the_restored_winner():
    sim = _ProtocolRecorder()
    sim.select_frames = 3
    sim.movie_filename = 'phase2.gsd'
    sim.select_best_frame = lambda *args: sim.events.append(('select', args))
    sim._post_langevin_processing(0.00023)
    assert sim.endpoint_writes == [True, True]
    assert sim.events == [('select', ('phase2.gsd', 3))]


def test_far_ramp_count_changes_the_live_schedule():
    sim = _ProtocolRecorder()
    sim.multi_step_minimize_protocol(
        num_steps=1, simulation_steps=10, final_steps=0,
        far_ramp_steps=3)
    assert sim.far_fractions == pytest.approx([1e-4, 1e-2, 1.0])


def test_split_far_ramp_relaxes_bonds_before_directional_terms():
    sim = _ProtocolRecorder()
    sim.multi_step_minimize_protocol(
        num_steps=1, simulation_steps=10, final_steps=0,
        far_ramp_steps=3, split_far_ramp=True)

    expected = pytest.approx([1e-4, 1e-2, 1.0])
    assert sim.far_bond_fractions == expected
    assert sim.far_directional_fractions == expected
    component_events = [event[0] for event in sim.events
                        if event[0].startswith('far_')]
    assert component_events == ['far_bond'] * 3 + ['far_directional'] * 3
    assert sim.far_fractions == []


def test_final_force_step_override_changes_only_post_arrival_full_calls():
    sim = _ProtocolRecorder()
    sim.multi_step_minimize_protocol(
        num_steps=1,
        simulation_steps=10,
        final_steps=0,
        far_ramp_steps=1,
        final_force_steps=3,
    )

    full_force_calls = [
        call for call in sim.minimize_calls
        if call['time_step'] == pytest.approx(0.001)
        and call['include_crossover'] is True
    ]
    assert [call['nve_steps'] for call in full_force_calls][-2:] == [3, 3]
    assert sim.phase1_route['schedule']['simulation_steps'] == 10
    assert sim.phase1_route['schedule']['final_force_steps_per_call'] == 3


def test_final_force_step_override_must_be_positive():
    sim = _ProtocolRecorder()
    with pytest.raises(ValueError, match='final_force_steps must be positive'):
        sim.multi_step_minimize_protocol(
            num_steps=1,
            simulation_steps=10,
            final_steps=0,
            final_force_steps=0,
        )


def test_multistep_minimize_preserves_requested_box_policy_in_every_fire_call():
    sim = _ProtocolRecorder()
    sim.multi_step_minimize_protocol(
        box_scale=2.5,
        buffer_distance=80.0,
        num_steps=1,
        simulation_steps=10,
        final_steps=0,
        far_ramp_steps=3,
    )

    assert sim.minimize_calls
    assert all(call['box_scale'] == pytest.approx(2.5)
               for call in sim.minimize_calls)
    assert all(call['buffer_distance'] == pytest.approx(80.0)
               for call in sim.minimize_calls)
    electrostatics_calls = [
        event for event in sim.events
        if event[0] == 'ramp_up_electrostatics'
    ]
    assert len(electrostatics_calls) == 1
    assert electrostatics_calls[0][2]['box_scale'] == pytest.approx(2.5)
    assert electrostatics_calls[0][2]['buffer_distance'] == pytest.approx(80.0)


@pytest.mark.parametrize(
    ('method_name', 'kwargs'),
    (
        ('short_protocol', {'simulation_steps': 10, 'final_steps': 0}),
        ('single_step_protocol',
         {'num_steps': 0, 'simulation_steps': 10, 'final_steps': 0}),
        ('multi_step_minimize_protocol',
         {'num_steps': 0, 'simulation_steps': 10, 'final_steps': 0}),
        ('fast_minimize_protocol',
         {'simulation_steps': 10, 'final_steps': 0}),
        ('langevin_only_protocol', {'final_steps': 1}),
        ('multi_step_simulate_protocol',
         {'num_steps': 0, 'simulation_steps': 10, 'final_steps': 0}),
    ),
)
def test_every_cg_route_sizes_the_box_before_clamping_particles(
        method_name, kwargs):
    sim = _ProtocolRecorder()

    getattr(sim, method_name)(**kwargs)

    names = [event[0] for event in sim.events]
    assert names.index('scale_cuboid_box_adaptively') < names.index(
        'clamp_particles_to_box')


@pytest.mark.parametrize(
    ('method_name', 'kwargs'),
    (
        ('short_protocol', {'simulation_steps': 10, 'final_steps': 1}),
        ('single_step_protocol',
         {'num_steps': 0, 'simulation_steps': 10, 'final_steps': 1}),
        ('multi_step_minimize_protocol',
         {'num_steps': 0, 'simulation_steps': 10, 'final_steps': 1}),
        ('fast_minimize_protocol', {'simulation_steps': 10, 'final_steps': 1}),
        ('multi_step_simulate_protocol',
         {'num_steps': 0, 'simulation_steps': 10, 'final_steps': 1}),
    ),
)
def test_relaxed_coordinates_resize_box_before_terminal_langevin_clamp(
        method_name, kwargs):
    sim = _ProtocolRecorder()

    getattr(sim, method_name)(**kwargs)

    names = [event[0] for event in sim.events]
    final_clamp = len(names) - 1 - names[::-1].index('clamp_particles_to_box')
    assert names[final_clamp - 1] == 'scale_cuboid_box_adaptively'


def test_clamp_rejects_a_box_smaller_than_twice_the_margin():
    positions = np.asarray([[0.0, 0.0, 0.0]], dtype=float)
    snapshot = types.SimpleNamespace(
        particles=types.SimpleNamespace(position=positions))
    state = types.SimpleNamespace(
        box=types.SimpleNamespace(Lx=3.0, Ly=20.0, Lz=20.0),
        get_snapshot=lambda: snapshot,
    )
    sim = Simulation()
    sim.simulation = types.SimpleNamespace(state=state)

    with pytest.raises(RuntimeError, match='too small.*resize the box'):
        sim.clamp_particles_to_box(margin=2.0)

    assert positions.tolist() == [[0.0, 0.0, 0.0]]


def test_terminal_particle_check_rejects_nonfinite_coordinates():
    positions = np.asarray(
        [[0.0, 1.0, 2.0], [np.nan, 3.0, 4.0], [5.0, np.inf, 6.0]])
    snapshot = types.SimpleNamespace(
        particles=types.SimpleNamespace(position=positions))
    sim = Simulation()
    sim.simulation = types.SimpleNamespace(
        state=types.SimpleNamespace(get_snapshot=lambda: snapshot))

    with pytest.raises(RuntimeError, match='2 particle.*ids: 1, 2'):
        sim.assert_finite_particle_positions()


def test_terminal_particle_check_accepts_finite_coordinates_without_mutation():
    positions = np.asarray([[0.0, 1.0, 2.0], [-3.0, 4.0, 5.0]])
    original = positions.copy()
    snapshot = types.SimpleNamespace(
        particles=types.SimpleNamespace(position=positions))
    sim = Simulation()
    sim.simulation = types.SimpleNamespace(
        state=types.SimpleNamespace(get_snapshot=lambda: snapshot))

    sim.assert_finite_particle_positions()

    np.testing.assert_array_equal(positions, original)


def test_forced_lj_ramp_uses_conservative_schedule_below_extent_threshold():
    sim = _ProtocolRecorder()

    sim.multi_step_minimize_protocol(
        num_steps=0,
        simulation_steps=10,
        final_steps=0,
        force_lj_ramp=True,
    )

    assert sim.phase1_route['auto_lj_ramp'] is False
    assert sim.phase1_route['force_lj_ramp'] is True
    assert sim.phase1_route['needs_lj_ramp'] is True
    assert sim.phase1_route['schedule']['lj_ramp_fractions'] == pytest.approx(
        [0.001, 0.01, 0.1, 0.5, 1.0])
    assert len([call for call in sim.minimize_calls
                if call['time_step'] <= 0.0001]) >= 5


def test_run_segment_rejects_nonfinite_coordinates():
    positions = np.asarray([[0.0, 1.0, 2.0]], dtype=float)
    snapshot = types.SimpleNamespace(
        particles=types.SimpleNamespace(position=positions))

    class FakeRuntime:
        def __init__(self):
            self.timestep = 0
            self.tps = 1.0
            self.walltime = 0.0
            self.state = types.SimpleNamespace(get_snapshot=lambda: snapshot)

        def run(self, steps):
            self.timestep += int(steps)
            positions[0, 0] = np.nan

    sim = Simulation()
    sim.simulation = FakeRuntime()

    with pytest.raises(RuntimeError, match='Non-finite particle coordinates'):
        sim.run(10)

    assert sim.num_steps == 10


def test_omitted_far_ramp_count_preserves_historical_full_enable():
    sim = _ProtocolRecorder()
    sim.multi_step_minimize_protocol(
        num_steps=1, simulation_steps=10, final_steps=0)
    assert sim.far_fractions == [1.0]


def test_zero_staging_iterations_restore_the_full_terminal_model():
    sim = _ProtocolRecorder()
    sim.multi_step_minimize_protocol(
        num_steps=0, simulation_steps=10, final_steps=0)
    assert sim.far_fractions == [1.0]
    assert any(event[0] == 'enable_near_backbone_dihedrals'
               for event in sim.events)


def test_nodihedral_updates_every_live_near_and_far_table(monkeypatch):
    sim = CGDihedralsMixin()
    sim.dtable = types.SimpleNamespace(params={})
    sim._dihedral_width = 9
    sim.dihedral_func = (
        lambda theta, kappa, theta0: (kappa * theta, -kappa))
    sim.sim_params = {
        'backbone-dihedral': {'r0': 0.6},
        'backbone-dihedral-nick': {'r0': 0.7},
    }
    sim.disable_backbone_dihedrals()
    expected = {
        'backbone-dihedral-near', 'backbone-dihedral-far',
        'backbone-dihedral-near-nick', 'backbone-dihedral-far-nick',
    }
    assert set(sim.dtable.params) == expected
    assert set(sim._dihedral_live_coefficients) == expected
    assert all(
        value['kappa'] == 0.0
        for value in sim._dihedral_live_coefficients.values())
    assert all(
        not table['U'].any() and not table['tau'].any()
        for table in sim.dtable.params.values())


def test_dihedral_table_uses_hoomd7_inclusive_grid():
    sim = CGDihedralsMixin()
    sim._dihedral_width = 5
    visited = []

    def probe(theta, kappa, theta0):
        visited.append(theta)
        return theta, -theta

    table = sim._eval_dihedral_table(1.0, 0.0, func=probe)

    assert visited == pytest.approx(
        [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    assert table['U'].tolist() == pytest.approx(visited)
    assert table['tau'].tolist() == pytest.approx(
        [np.pi, np.pi / 2, 0, -np.pi / 2, -np.pi])


@pytest.mark.parametrize(
    'callback',
    [harmonic_dihedral, cosine_dihedral],
    ids=['harmonic-rad', 'legacy-cosine-deg'],
)
def test_dihedral_table_matches_frozen_hoomd2_callback_grid(callback):
    sim = CGDihedralsMixin()
    sim._dihedral_width = 7
    kappa = 7.25
    theta0 = 0.31

    table = sim._eval_dihedral_table(
        kappa, theta0, func=callback)
    theta = np.linspace(-np.pi, np.pi, sim._dihedral_width)
    expected = np.asarray(
        [callback(value, kappa, theta0) for value in theta])

    assert table['U'] == pytest.approx(expected[:, 0])
    assert table['tau'] == pytest.approx(expected[:, 1])


def test_lj_updates_skip_design_types_absent_from_live_snapshot():
    sim = CGLJPotentialsMixin()
    sim.particle_types = ['phosphate.0.-1']
    sim.lj_map = {
        'p-p-inter': [
            ['phosphate.0.-1', 'phosphate.0.-1'],
            ['phosphate.-1.-1', 'phosphate.-1.-1'],
        ],
    }
    sim.lj_potential = types.SimpleNamespace(params={}, r_cut={})

    sim.update_lj_potentials('p-p-inter', 2.0, 0.8)

    active_pair = ('phosphate.0.-1', 'phosphate.0.-1')
    assert sim.lj_potential.params == {
        active_pair: {'epsilon': 2.0, 'sigma': 0.8},
    }
    assert sim.lj_potential.r_cut[active_pair] == pytest.approx(
        0.8 * 2.0 ** (1.0 / 6))


def test_main_dispatch_forwards_each_timestep_and_ramp_control():
    tree = ast.parse((SIMULATOR_ROOT / 'origamisim.py').read_text())
    calls = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        name = node.func.attr
        if name.endswith('protocol'):
            calls.setdefault(name, []).append(
                {keyword.arg for keyword in node.keywords if keyword.arg})

    for name in (
        'short_protocol', 'single_step_protocol',
        'multi_step_minimize_protocol', 'fast_minimize_protocol',
        'langevin_only_protocol', 'multi_step_simulate_protocol',
    ):
        assert any('langevin_dt' in keywords for keywords in calls[name]), name

    for name in (
        'short_protocol', 'single_step_protocol',
        'multi_step_minimize_protocol', 'fast_minimize_protocol',
        'multi_step_simulate_protocol',
    ):
        assert any('dt' in keywords for keywords in calls[name]), name

    minimize_keywords = calls['multi_step_minimize_protocol']
    assert any({'far_ramp_steps', 'split_far_ramp', 'skip_far_ramp'} <= keywords
               for keywords in minimize_keywords)


def test_restart_loads_the_latest_checkpoint_frame():
    tree = ast.parse(
        (SIMULATOR_ROOT / 'origamisimulations/simulations.py').read_text())
    init_from_gsd = next(
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == 'init_from_gsd')
    read_gsd = next(
        node for node in ast.walk(init_from_gsd)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'create_state_from_gsd')
    keywords = {keyword.arg: keyword.value for keyword in read_gsd.keywords}
    assert ast.literal_eval(keywords['frame']) == -1
    called_methods = {
        node.func.attr for node in ast.walk(init_from_gsd)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert 'apply_mass_overrides' in called_methods


def test_dna_geometry_is_committed_before_lattice_overrides():
    tree = ast.parse((SIMULATOR_ROOT / 'origamisim.py').read_text())
    apply_geometry = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == '_apply_cg_geometry')
    calls = {
        node.func.attr: node.lineno for node in ast.walk(apply_geometry)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert calls['set_dna_geometry'] < calls['set_lattice_geometry']
    assert calls['set_dna_geometry'] < calls['set_lattice_spacing']
    assert calls['set_dna_geometry'] < calls['set_lattice_crossover_angles']


def test_phase_switches_preserve_restart_append_policy():
    tree = ast.parse(
        (SIMULATOR_ROOT / 'origamisimulations/simulations.py').read_text())
    switch = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == 'switch_movie_gsd')
    dump_call = next(
        node for node in ast.walk(switch)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'GSD')
    mode_value = next(keyword.value for keyword in dump_call.keywords
                      if keyword.arg == 'mode')
    dynamic_value = next(keyword.value for keyword in dump_call.keywords
                         if keyword.arg == 'dynamic')
    assert isinstance(mode_value, ast.Name)
    assert mode_value.id == 'mode'
    assert ast.literal_eval(dynamic_value) == ['property', 'particles/image']
    source = ast.unparse(switch)
    assert "getattr(self, 'overwrite_movie', True)" in source
    assert "'wb' if" in source and "else 'ab'" in source
    assert 'self.movie_dump.write_diameter = True' in source
    calls = {
        node.func.attr: node.lineno for node in ast.walk(switch)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert calls['write_movie_endpoint'] < calls['remove']


def test_fresh_run_clears_a_stale_langevin_phase_before_lazy_creation():
    source = (SIMULATOR_ROOT / 'origamisim.py').read_text()
    assert "if not restarting_cg and os.path.isfile(UC3B_lgvn_filename)" in source
    assert "os.remove(UC3B_lgvn_filename)" in source
    assert 'for stale_cg_output in (UC3B_output_filename, UC3B_lgvn_filename)' in source


def test_fresh_dump_resets_its_sparse_backup():
    source = (
        SIMULATOR_ROOT / 'origamisimulations/simulations.py').read_text()
    tree = ast.parse(source)
    dump_settings = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == 'dump_settings')
    removals = [
        node for node in ast.walk(dump_settings)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == 'os'
        and node.func.attr == 'remove'
    ]
    assert removals
    assert any(
        isinstance(call.args[0], ast.Attribute)
        and call.args[0].attr == 'backup_filename'
        for call in removals)
    dump_source = ast.unparse(dump_settings)
    for writer in ('restart_dump', 'backup_dump', 'movie_dump'):
        assert f'self.{writer}.write_diameter = True' in dump_source
    movie_assignment = next(
        node for node in ast.walk(dump_settings)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute)
            and target.attr == 'movie_dump'
            for target in node.targets)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == 'GSD')
    movie_keywords = {
        keyword.arg: keyword.value for keyword in movie_assignment.value.keywords
    }
    assert ast.literal_eval(movie_keywords['dynamic']) == [
        'property', 'particles/image']


def test_zero_velocities_also_zeros_angular_momentum():
    source = (
        SIMULATOR_ROOT / 'origamisimulations/simulations.py').read_text()
    tree = ast.parse(source)
    zero_velocities = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == 'zero_velocities')
    assignment = next(
        node for node in ast.walk(zero_velocities)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Attribute)
            and target.value.attr == 'angmom'
            for target in node.targets))
    assert ast.literal_eval(assignment.value) == (0.0, 0.0, 0.0, 0.0)


def test_main_persists_the_active_trajectory_endpoint():
    source = (SIMULATOR_ROOT / 'origamisim.py').read_text()
    assert 'UC3B_simulation.write_movie_endpoint()' in source

    diagnostics = (SIMULATOR_ROOT /
                   'origamisimulations/cg/utils/diagnostics.py').read_text()
    endpoint = diagnostics.index('hoomd.write.GSD.write(')
    readback = diagnostics.index(
        'self.origami.update_from_UC3B_simulation(tmp_gsd)')
    assert endpoint < readback


@pytest.mark.parametrize('phase', ['cg', 'rb'])
def test_metadata_sidecar_needs_no_unaccounted_integration_step(phase):
    source = (SIMULATOR_ROOT /
              f'origamisimulations/{phase}/utils/diagnostics.py').read_text()
    tree = ast.parse(source)
    method = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == 'log_particle_colors')
    calls = [node for node in ast.walk(method) if isinstance(node, ast.Call)]
    assert not any(isinstance(call.func, ast.Name) and call.func.id == 'run'
                   for call in calls)
    assert not calls

    main_source = (SIMULATOR_ROOT / 'origamisim.py').read_text()
    assert "'init_metadata.npz'" in main_source
    assert 'np.savez(' in main_source


def test_cuda_auto_backoff_cannot_branch_a_restart_trajectory():
    source = (SIMULATOR_ROOT / 'origamisim.py').read_text()
    assert "should_retry_cuda_oom(" in source
    assert "'CUDA' in str(err)" not in source
    assert "cg_init_coords_sha256" in source
    assert "cg_restart_source_sha256" in source
    restore = source.index('_restore_origami_cg_positions(\n                    UC3B_simulation')
    rebuild = source.index(
        'UC3B_simulation = _prepare_uc3b_topology', restore)
    assert restore < rebuild


def test_rb_resource_estimates_and_lj_errors_cannot_change_the_model_silently():
    source = (SIMULATOR_ROOT /
              'origamisimulations/rb/protocols/simulation.py').read_text()
    assert 'SKIPPING Gauss/LJ' not in source
    assert 'Keeping partial LJ compaction' not in source
    tree = ast.parse(source)
    assert not any(
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == 'pair_feasible'
        for node in ast.walk(tree))


def test_rb_auto_is_resolved_before_protocol_execution():
    source = (SIMULATOR_ROOT / 'origamisim.py').read_text()
    assert 'resolve_rigid_body_protocol(requested_rb_protocol)' in source
    assert "elif args_dict['rb'] == 'auto':" not in source
    assert "args_dict['rb_detected_body_count']" in source
    assert ("requested_rb_protocol == 'auto' and "
            "resolved_rb_protocol == 'skip'") in source
    assert "requested_status['rb_executed_protocol']" in source


def test_no_liborigami_flag_suppresses_the_optional_import_notice():
    source = (SIMULATOR_ROOT / 'origamisim.py').read_text()
    guard = source.index('if not _LIBORIGAMI_DISABLED_AT_STARTUP:')
    optional_import = source.index(
        'from origami_ctypes import build_uc3b', guard)
    assert guard < optional_import


@pytest.mark.parametrize(
    'relative_path',
    ('origamisimulations/rb/protocols/simulation.py',
     'origamisimulations/cg/protocols/simulation.py'),
)
def test_each_minimize_call_resets_its_rmsd_convergence_state(relative_path):
    tree = ast.parse((SIMULATOR_ROOT / relative_path).read_text())
    minimize = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == 'minimize')
    loop_line = min(node.lineno for node in ast.walk(minimize)
                    if isinstance(node, (ast.For, ast.While)))
    resets = [
        node for node in ast.walk(minimize)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Attribute)
                and target.attr == 'rmsd' for target in node.targets)
        and node.lineno < loop_line
    ]
    assert resets


def test_explicit_no_liborigami_skips_startup_library_load():
    tree = ast.parse((SIMULATOR_ROOT / 'origamisim.py').read_text())

    disabled_assignment = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name)
                and target.id == '_LIBORIGAMI_DISABLED_AT_STARTUP'
                for target in node.targets)
    )
    assert ast.unparse(disabled_assignment.value) == (
        "'--no-liborigami' in sys.argv[1:]")

    guarded_load = next(
        node for node in tree.body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == 'not _LIBORIGAMI_DISABLED_AT_STARTUP'
    )
    assert any(isinstance(node, ast.ImportFrom)
               and node.module == 'origami_ctypes'
               for node in ast.walk(guarded_load))
