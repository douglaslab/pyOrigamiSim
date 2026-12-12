"""Phase-1 minimization speed controls and convergence-criterion telemetry.

These cover the knobs the phase-1 speed campaign needs to vary, the exact FIRE
translational-force scalar, separate force-outlier diagnostics, and the
geometry-dependent LJ route record. Every control here exists to be changed
from the command line, so tests inspect the object or route that acts on it
rather than trusting the value recorded in ``args_dict``.
"""

from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest


SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATOR_ROOT))

from origamisimulations.cg.integrators.integration_methods import (  # noqa: E402
    CGIntegrationMethodsMixin,
)
from origamisimulations.cg.protocols.simulation import (  # noqa: E402
    CGProtocolsMixin,
)
from origamisimulations.cg.utils.diagnostics import (  # noqa: E402
    CGDiagnosticsMixin,
)
from origamisimulations.simulations import Simulation  # noqa: E402


class _NveRecorder(CGIntegrationMethodsMixin):
    """Minimal host for ``set_nve_simulation_settings``."""

    def __init__(self):
        self.nve = {}
        self.simulation = types.SimpleNamespace(
            operations=types.SimpleNamespace(integrator=None))
        self.applied = []

    def _get_cg_filter_no_soft(self, include_crossover):
        import hoomd
        return hoomd.filter.All()

    def _apply_forces_to_integrator(self, integrator):
        self.applied.append(integrator)


def test_fire_energy_tolerance_defaults_to_the_historical_literal():
    sim = _NveRecorder()

    sim.set_nve_simulation_settings(time_step=1e-4)

    assert sim.mode_minimize_fire.energy_tol == pytest.approx(1e-7)


def test_cgfire_etol_reaches_the_constructed_minimizer():
    sim = _NveRecorder()
    sim.fire_overrides = {'etol': 1e-3}

    sim.set_nve_simulation_settings(time_step=1e-4)

    assert sim.mode_minimize_fire.energy_tol == pytest.approx(1e-3)


def test_cgfire_notice_reports_constructed_scalar_controller(monkeypatch):
    module = sys.modules[CGIntegrationMethodsMixin.__module__]
    notices = []
    monkeypatch.setattr(
        module.misctools,
        'color_print',
        lambda text, *args, **kwargs: notices.append(str(text)),
    )
    sim = _NveRecorder()
    sim.fire_overrides = {
        'alpha_start': 0.25,
        'Nmin': 20,
        'finc': 1.1,
        'fdec': 0.5,
        'falpha': 0.99,
        'wtol': 0.01,
        'etol': 1e-7,
    }

    sim.set_nve_simulation_settings(time_step=1e-6)

    assert notices == [
        '[cgfire] ftol=0.01 etol=1e-07 wtol=0.01 dt=1e-06 '
        'alpha_start=0.25 nmin=20 finc=1.1 fdec=0.5 falpha=0.99 '
        'min_steps=10'
    ]
    fire = sim.mode_minimize_fire
    assert fire.alpha_start == pytest.approx(0.25)
    assert fire.min_steps_adapt == 20
    assert fire.finc_dt == pytest.approx(1.1)
    assert fire.fdec_dt == pytest.approx(0.5)
    assert fire.fdec_alpha == pytest.approx(0.99)


class _NeverConvergedFire:
    def __init__(self):
        self._cpp_obj = object()
        self.converged = False
        self.force_tol = 1e-2
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1


class _CriteriaMinimizeRecorder(CGProtocolsMixin):
    """Runs the real chunk loop with every device interaction stubbed."""

    def __init__(self, force_magnitudes, fire_force_metric=None):
        self.walltime_hit = False
        self.unit_steps = 1000
        self.rmsd = 0.0
        self.mode_minimize_fire = _NeverConvergedFire()
        self.fire_ftol = 1e-2
        self._cg_run_count = 3
        self.run_steps = []
        self.logged_steps = None
        self._force_magnitudes = np.asarray(force_magnitudes, dtype=float)
        self._fire_force_metric = (
            float(fire_force_metric) if fire_force_metric is not None
            else float(np.linalg.norm(self._force_magnitudes)
                       / np.sqrt(max(1, 3 * len(self._force_magnitudes)))))
        self.force_samples = 0
        self.sidecars = []

    def partition_simulation_times(self, total_steps, unit_steps):
        return [unit_steps] * (total_steps // unit_steps)

    def _fire_force_diagnostics(self):
        self.force_samples += 1
        return {
            'active_particle_count': len(self._force_magnitudes),
            'dimensions': 3,
            'fire_force_metric': self._fire_force_metric,
            'net_force_magnitudes': self._force_magnitudes,
            'acceleration_magnitudes': self._force_magnitudes,
        }

    def _write_protocol_sidecar(self, filename, payload):
        self.sidecars.append((filename, payload))
        return True

    def set_nve_simulation_settings(self, **kwargs):
        pass

    def zero_velocities(self):
        pass

    def folding_protocol_run_upto(self, nve_steps, include_crossover):
        self.run_steps.append(nve_steps)

    def scale_cuboid_box_adaptively(self, *args):
        pass

    def take_snapshot(self):
        pass

    def calculate_rmsd(self):
        self.rmsd = 0.0

    def update_export_PDB(self):
        pass

    def _get_potential_energy(self):
        return -12.5

    def get_dihedral_energy(self):
        return 0.0

    def get_lj_energy(self):
        return 0.0

    def _log_fire_minimize(self, total_steps, converged_reason):
        self.logged_steps = (total_steps, converged_reason)

    def catch_sim_error(self, err):
        raise err


class _UnavailableCriteriaRecorder(_CriteriaMinimizeRecorder):
    def _fire_force_diagnostics(self):
        self.force_samples += 1
        raise RuntimeError('not available for this execution layout')


class _FireRunTimingRecorder(CGIntegrationMethodsMixin):
    def __init__(self):
        self.walltime_hit = False
        self.num_steps = 0
        self.swaps = 0
        self.targets = []

    def _swap_to_fire(self):
        self.swaps += 1

    def run_upto(self, target):
        self.targets.append(target)


def test_criterion_telemetry_is_off_by_default():
    # Sampling per-particle forces costs a device sync per chunk, so it must
    # not fire unless it was asked for.
    sim = _CriteriaMinimizeRecorder([1.0, 2.0, 3.0])

    sim.minimize(nve_steps=3000)

    assert sim.run_steps == [1000, 1000, 1000]
    assert sim.force_samples == 0
    assert sim.fire_criteria_log == []
    assert sim.sidecars == []


def test_historical_rmsd_exit_is_opt_in_and_records_the_exit_state():
    sim = _CriteriaMinimizeRecorder([1.0])
    sim.historical_rmsd_exit_nm = 0.1

    sim.minimize(nve_steps=3000)

    assert sim.run_steps == [1000]
    assert sim.logged_steps == (1000, 'historical_rmsd')
    assert sim._last_fire_progress_rmsd_nm == pytest.approx(0.0)
    assert sim._last_fire_engine_converged_at_exit is False
    assert sim._last_fire_historical_rmsd_threshold_nm == pytest.approx(0.1)


def test_fire_chunk_timing_is_opt_in_and_covers_outer_chunks(monkeypatch):
    monkeypatch.setenv('ORIGAMISIM_FIRE_CHUNK_TIMING', '1')
    sim = _CriteriaMinimizeRecorder([1.0])

    sim.minimize(nve_steps=3000)

    filename, payload = sim.sidecars[-1]
    assert filename == 'fire_chunk_timing.json'
    assert payload['schema'] == 'origamisim.fire_chunk_timing/v1'
    assert len(payload['calls']) == 1
    call = payload['calls'][0]
    assert call['executed_steps'] == 3000
    assert [chunk['requested_steps'] for chunk in call['chunks']] == [
        1000, 1000, 1000]
    assert all(chunk['status'] == 'ok' for chunk in call['chunks'])
    for chunk in call['chunks']:
        assert chunk['loop_seconds'] >= 0
        assert chunk['unclassified_seconds'] >= 0
        assert chunk['snapshot_seconds'] >= 0
        assert chunk['rmsd_seconds'] >= 0
        assert chunk['potential_energy_seconds'] >= 0
        assert chunk['component_energy_seconds'] >= 0


def test_fire_run_timing_separates_assignment_from_run_upto():
    sim = _FireRunTimingRecorder()
    timing = {
        'integrator_assignment_seconds': 0.0,
        'run_upto_seconds': 0.0,
    }
    sim._active_fire_chunk_timing = timing

    sim.folding_protocol_run_upto(nve_steps=1000)

    assert sim.swaps == 1
    assert sim.targets == [1000]
    assert timing['integrator_assignment_seconds'] >= 0
    assert timing['run_upto_seconds'] >= 0


def test_fire_chunk_timing_counts_actual_hoomd_run_calls():
    class Engine:
        def __init__(self):
            self.timestep = 0
            self.calls = []
            self.state = types.SimpleNamespace(
                get_snapshot=lambda: types.SimpleNamespace(
                    particles=types.SimpleNamespace(
                        position=np.zeros((1, 3), dtype=float))))

        def run(self, steps):
            self.calls.append(steps)
            self.timestep += steps

    sim = Simulation.__new__(Simulation)
    sim.simulation = Engine()
    sim.num_steps = 0
    sim.walltime_hit = False
    timing = {
        'simulation_run_seconds': 0.0,
        'simulation_run_calls': 0,
    }
    sim._active_fire_chunk_timing = timing

    sim.run(1000)

    assert sim.simulation.calls == [100] * 10
    assert timing['simulation_run_calls'] == 10
    assert timing['simulation_run_seconds'] >= 0


def test_fire_step_log_retains_the_last_already_sampled_energy(tmp_path):
    logs = tmp_path / '4_gsd'
    logs.mkdir()
    host = CGProtocolsMixin()
    host.movie_filename = str(logs / 'phase1.gsd')
    host.minimize_energies = [-12.0, -12.5]

    host._log_fire_minimize(3000, None)

    payload = json.loads((logs / 'fire_steps.json').read_text())
    call = payload['fire_minimize_calls'][0]
    assert call['final_potential_energy_total'] == pytest.approx(-12.5)


def test_criterion_telemetry_separates_engine_metric_from_force_outliers():
    # The engine's normalized acceleration metric is below ftol even though
    # one net-force outlier is large. Maximum force is diagnostic; comparing it
    # directly with ftol would misreport the criterion as blocked.
    sim = _CriteriaMinimizeRecorder(
        [0.001] * 999 + [5.0], fire_force_metric=0.005)
    sim.fire_criteria_period = 1

    sim.minimize(nve_steps=3000)

    assert sim.force_samples == 3
    assert len(sim.fire_criteria_log) == 3

    record = sim.fire_criteria_log[-1]
    assert record['steps'] == 3000
    assert record['max_net_force'] == pytest.approx(5.0)
    assert record['force_tol'] == pytest.approx(1e-2)
    assert record['fire_force_metric'] == pytest.approx(0.005)
    assert record['fire_force_criterion_met'] is True
    # The 99.9th percentile sits below tolerance while the maximum does not.
    assert record['net_force_p999'] < record['max_net_force']
    assert record['potential_energy_total'] == pytest.approx(-12.5)
    assert record['potential_energy_per_particle'] == pytest.approx(-0.0125)
    assert record['converged'] is False
    filename, payload = sim.sidecars[-1]
    assert filename == 'fire_criteria.json'
    assert payload['schema_version'] == 2
    assert payload['semantics']['energy_delta_metric_available'] is False


def test_criterion_telemetry_period_controls_sampling_frequency():
    sim = _CriteriaMinimizeRecorder([1.0])
    sim.fire_criteria_period = 2

    sim.minimize(nve_steps=4000)

    assert sim.force_samples == 2
    assert [record['steps'] for record in sim.fire_criteria_log] == [2000, 4000]


def test_unavailable_criterion_telemetry_does_not_abort_minimization():
    sim = _UnavailableCriteriaRecorder([1.0])
    sim.fire_criteria_period = 1

    sim.minimize(nve_steps=3000)

    assert sim.run_steps == [1000, 1000, 1000]
    assert sim.force_samples == 1
    assert sim.fire_criteria_log == []
    assert sim._fire_criteria_disabled is True


def test_protocol_sidecar_uses_the_configured_movie_directory(tmp_path):
    logs = tmp_path / '2_logs'
    logs.mkdir()
    host = CGProtocolsMixin()
    host.movie_filename = str(logs / 'phase1.gsd')

    assert host._write_protocol_sidecar('diagnostic.json', {'value': 7})

    assert (logs / 'diagnostic.json').read_text().strip() == (
        '{\n  "value": 7\n}')
    assert not (logs / 'diagnostic.json.tmp').exists()


def test_phase1_route_records_auto_and_forced_lj_decisions(tmp_path):
    logs = tmp_path / '2_logs'
    logs.mkdir()
    host = CGProtocolsMixin()
    host.movie_filename = str(logs / 'phase1.gsd')
    host.simulation = types.SimpleNamespace(
        state=types.SimpleNamespace(
            box=types.SimpleNamespace(Lx=80.0, Ly=70.0, Lz=60.0)))

    payload = host._record_phase1_route(
        max_extent=49.5,
        auto_lj_ramp=False,
        force_lj_ramp=True,
        simulation_steps=62500,
        num_steps=1,
        dt=0.001,
        box_scale=1.2,
        buffer_distance=10.0,
        skip_dihedral_staging=False,
        skip_far_ramp=False,
        skip_elec_ramp=False,
        far_ramp_steps=None,
        final_force_steps=15625,
        elec_ramp_frac=None)

    assert payload['auto_lj_ramp'] is False
    assert payload['force_lj_ramp'] is True
    assert payload['needs_lj_ramp'] is True
    assert payload['schedule']['lj_ramp_steps_per_call'] == 3125
    assert payload['schedule']['final_force_steps_per_call'] == 15625
    assert payload['schedule']['lj_ramp_fractions'] == pytest.approx(
        [0.001, 0.01, 0.1, 0.5, 1.0])
    assert len(payload['schedule_sha256']) == 64
    assert (logs / 'phase1_route.json').exists()


@pytest.mark.parametrize('bond_types, expected', [
    ({}, 1),
    ({'a': 'b-b-near'}, 1),
    ({'a': 'b-b-near', 'b': 'p-p-soft-far'}, 6),
    ({'a': 'p-p-rigid-far'}, 6),
    ({'a': 'b-b-far'}, 6),
])
def test_far_ramp_defaults_to_six_stages_when_far_bonds_exist(
        tmp_path, bond_types, expected):
    logs = tmp_path / '2_logs'
    logs.mkdir()
    host = CGProtocolsMixin()
    host.movie_filename = str(logs / 'phase1.gsd')
    host.harmonic_bonds = bond_types
    host.simulation = types.SimpleNamespace(
        state=types.SimpleNamespace(
            box=types.SimpleNamespace(Lx=80.0, Ly=70.0, Lz=60.0)))
    kwargs = dict(
        max_extent=49.5, auto_lj_ramp=False, force_lj_ramp=True,
        simulation_steps=62500, num_steps=1, dt=0.001, box_scale=1.2,
        buffer_distance=10.0, skip_dihedral_staging=False,
        skip_far_ramp=False, skip_elec_ramp=False,
        final_force_steps=15625, elec_ramp_frac=None)

    payload = host._record_phase1_route(far_ramp_steps=None, **kwargs)
    assert len(payload['schedule']['far_ramp_fractions']) == expected

    explicit = host._record_phase1_route(far_ramp_steps=3, **kwargs)
    assert len(explicit['schedule']['far_ramp_fractions']) == 3


class _ForceCarrier:
    def __init__(self, forces):
        self.forces = forces


class _NetForceHost(CGDiagnosticsMixin):
    def __init__(self, force_arrays, masses=None, active_tags=None):
        self.mode_minimize_fire = types.SimpleNamespace(
            forces=[_ForceCarrier(array) for array in force_arrays])
        particle_count = (len(force_arrays[0])
                          if force_arrays and force_arrays[0] is not None else 0)
        masses = ([1.0] * particle_count if masses is None else masses)
        self.final_snapshot = types.SimpleNamespace(
            communicator=types.SimpleNamespace(rank=0),
            particles=types.SimpleNamespace(mass=np.asarray(masses, dtype=float)))
        self.simulation = types.SimpleNamespace(
            state=types.SimpleNamespace(
                box=types.SimpleNamespace(dimensions=3)))
        if active_tags is not None:
            self._active_energy_filter = lambda state: active_tags


def test_net_force_magnitudes_sum_every_active_force_term():
    # Two terms that cancel on one particle and reinforce on another. Summing
    # magnitudes instead of vectors would report 2.0 for the cancelling
    # particle rather than 0.0.
    bonded = [[1.0, 0.0, 0.0], [0.0, 3.0, 0.0]]
    nonbonded = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    host = _NetForceHost([bonded, nonbonded])

    magnitudes = host._net_force_magnitudes()

    assert magnitudes == pytest.approx([0.0, 4.0])


def test_fire_force_metric_matches_active_acceleration_l2_norm():
    # Active tags 0 and 2 have accelerations [1, 0, 0] and [0, 2, 0].
    # HOOMD divides their combined L2 norm by sqrt(3 dimensions * 2 tags).
    host = _NetForceHost(
        [[[1.0, 0.0, 0.0],
          [100.0, 0.0, 0.0],
          [0.0, 4.0, 0.0]]],
        masses=[1.0, 1.0, 2.0],
        active_tags=[0, 2])

    diagnostics = host._fire_force_diagnostics()

    assert diagnostics['active_particle_count'] == 2
    assert diagnostics['net_force_magnitudes'] == pytest.approx([1.0, 4.0])
    assert diagnostics['acceleration_magnitudes'] == pytest.approx([1.0, 2.0])
    assert diagnostics['fire_force_metric'] == pytest.approx(
        np.sqrt(5.0) / np.sqrt(6.0))


def test_net_force_magnitudes_refuse_a_rank_without_the_global_array():
    host = _NetForceHost([None])

    with pytest.raises(RuntimeError):
        host._net_force_magnitudes()


def test_cgfire_etol_is_accepted_and_forwarded_by_the_command_line():
    source = (SIMULATOR_ROOT / 'origamisim.py').read_text()
    tree = ast.parse(source)

    flags = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'add_argument'):
            flags.update(arg.value for arg in node.args
                         if isinstance(arg, ast.Constant)
                         and isinstance(arg.value, str))

    assert '--cgfire-etol' in flags
    assert '--cg-historical-rmsd-exit-nm' in flags
    # The chunk interval drives both the convergence poll and the per-chunk
    # telemetry block, and was previously a hardcoded 1e3.
    assert '--cg-unit-steps' in flags
    assert '--cg-fire-criteria-period' in flags
    assert '--cg-force-lj-ramp' in flags

    # Every construction site that configures the minimizer must configure all
    # of it. The restart route is a second such site, and a control that is set
    # on only one of them is inert on the other.
    def assignment_count(attribute):
        return sum(1 for node in ast.walk(tree)
                   if isinstance(node, ast.Assign)
                   and isinstance(node.targets[0], ast.Attribute)
                   and node.targets[0].attr == attribute)

    sites = assignment_count('fire_ftol')
    assert sites, 'no site configures fire_ftol'
    assert assignment_count('unit_steps') == sites
    assert assignment_count('fire_criteria_period') == sites

    # Every route that builds fire_overrides must carry the new key, or the
    # flag is inert on that route. Restart is a separate construction site.
    override_dicts = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        and any(isinstance(key, ast.Constant) and key.value == 'wtol'
                for key in node.keys)
    ]
    assert override_dicts, 'no fire_overrides dict found'
    for node in override_dicts:
        keys = {key.value for key in node.keys
                if isinstance(key, ast.Constant)}
        assert 'etol' in keys

    minimize_route_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'multi_step_minimize_protocol'
    ]
    assert minimize_route_calls
    assert all('force_lj_ramp' in {keyword.arg for keyword in node.keywords}
               for node in minimize_route_calls)
    assert all('final_force_steps' in {keyword.arg for keyword in node.keywords}
               for node in minimize_route_calls)
