"""Regression tests for protocol logic that does not require HOOMD."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATOR_ROOT))

from origamisimulations.protocol_utils import (  # noqa: E402
    annealing_schedule_points,
    enclosing_cuboid_dimensions,
    expected_topology_counts,
    expected_topology_entries,
    far_ramp_fractions,
    format_simulation_parameters,
    metropolis_accept,
    merge_parameter_sources,
    nonfinite_particle_ids,
    observed_topology_entries,
    rb_langevin_settings,
    should_retry_cuda_oom,
    step_chunks,
    topology_mismatches,
    validate_cg_parameter_conflicts,
    validate_sim_parameter_overrides,
)
from origamisimulations.run_status import (  # noqa: E402
    fail_running_run,
    file_sha256,
    source_identity,
    write_run_status,
    write_runtime_failure_status,
)
from origamitools.misctools import (  # noqa: E402
    parse_sim_parameters,
    read_yaml_config,
)


@pytest.mark.parametrize(
    ('total', 'limit', 'expected'),
    ((0, 10, []), (5, 10, [5]), (25, 10, [10, 10, 5]),
     (101, 10, [10] * 10 + [1])),
)
def test_step_chunks_preserve_every_requested_step(total, limit, expected):
    chunks = step_chunks(total, limit)
    assert chunks == expected
    assert sum(chunks) == total


def test_step_chunks_reject_invalid_inputs():
    with pytest.raises(ValueError, match='non-negative'):
        step_chunks(-1, 10)
    with pytest.raises(ValueError, match='positive'):
        step_chunks(10, 0)


@pytest.mark.parametrize(
    ('message', 'expected'),
    (
        ('CUDA Error in CachedAllocator out of memory', True),
        ('cudaErrorMemoryAllocation', True),
        ('CUDA Error', False),
        ('CUDA error: an illegal memory access was encountered', False),
        ('cudaErrorIllegalAddress (700)', False),
        ('CUDA error: invalid argument', False),
        ('out of memory', False),
        ('ordinary runtime error', False),
    ),
)
def test_cuda_backoff_requires_an_unambiguous_oom(message, expected):
    assert should_retry_cuda_oom(
        RuntimeError(message), attempt=0, max_retries=3,
        restarting=False) is expected


def test_cuda_backoff_stops_at_retry_limit_and_never_branches_a_restart():
    error = RuntimeError('CUDA Error in CachedAllocator out of memory')
    assert not should_retry_cuda_oom(
        error, attempt=3, max_retries=3, restarting=False)
    assert not should_retry_cuda_oom(
        error, attempt=0, max_retries=3, restarting=True)


def test_default_far_ramp_preserves_historical_schedule():
    assert far_ramp_fractions(6) == [0.0001, 0.001, 0.01, 0.1, 0.5, 1.0]


def test_custom_far_ramp_is_monotonic_and_reaches_full_strength():
    ramp = far_ramp_fractions(4)
    assert len(ramp) == 4
    assert ramp[0] == pytest.approx(1e-4)
    assert ramp[-1] == pytest.approx(1.0)
    assert ramp == sorted(ramp)
    assert far_ramp_fractions(1) == [1.0]


@pytest.mark.parametrize('schedule', ('linear', 'exponential', 'stepwise'))
@pytest.mark.parametrize('total_steps', (1, 2, 5, 20, 23))
def test_annealing_points_are_valid_for_short_and_remainder_legs(
        schedule, total_steps):
    points = annealing_schedule_points(
        100, total_steps, 1.0, 0.2, schedule)
    timesteps = [point[0] for point in points]
    assert timesteps[0] == 100
    assert timesteps[-1] == 100 + total_steps
    assert all(right > left
               for left, right in zip(timesteps, timesteps[1:]))
    assert points[-1][1] == pytest.approx(0.2)


def test_metropolis_uses_delta_from_current_state():
    assert metropolis_accept(-1.0, 0.5, 0.999999)
    threshold = math.exp(-2.0)
    assert metropolis_accept(1.0, 0.5, threshold - 1e-12)
    assert not metropolis_accept(1.0, 0.5, threshold + 1e-12)


def test_rb_langevin_route_defaults_and_overrides():
    assert rb_langevin_settings('single', 1.0, 1e-4) == (0.1, 1e-5)
    assert rb_langevin_settings(
        'single', 0.4, 2e-5, True, True) == (0.4, 2e-5)
    assert rb_langevin_settings('auto', 1.0, 1e-4) == (0.1, 1e-5)
    assert rb_langevin_settings('minimize', 1.0, 1e-4) == (0.1, 1e-5)
    assert rb_langevin_settings('multi', 1.0, 1e-4) == (1.0, 1e-4)


def test_enclosing_cuboids_cover_asymmetric_rigid_state():
    positions = [
        (107.299, -81.438, 11.104),
        (-18.000, 80.000, -100.000),
    ]
    box, walls = enclosing_cuboid_dimensions(
        positions,
        box_dimensions=(206.696, 259.032, 220.158),
        wall_dimensions=(186.696, 239.032, 200.158),
        buffer_distance=20.0,
        wall_margin=2.0,
    )

    for position in positions:
        for coordinate, wall in zip(position, walls):
            assert abs(coordinate) <= wall / 2.0 - 2.0 + 1e-12
    assert all(box_value >= wall_value + 20.0
               for box_value, wall_value in zip(box, walls))
    assert walls[0] == pytest.approx(218.598)
    assert box[0] == pytest.approx(238.598)


def test_enclosing_cuboids_do_not_shrink_valid_requested_dimensions():
    box, walls = enclosing_cuboid_dimensions(
        ((-1.0, 0.0, 1.0), (1.0, 0.0, -1.0)),
        box_dimensions=(30.0, 30.0, 30.0),
        wall_dimensions=(20.0, 20.0, 20.0),
        buffer_distance=5.0,
    )

    assert box == [30.0, 30.0, 30.0]
    assert walls == [20.0, 20.0, 20.0]


def test_parameter_overrides_reject_inert_terms_fields_and_values():
    params = {'bond': {'k': 10.0, 'r0': 1.0}, 'angle': {'k': 2.0}}
    validate_sim_parameter_overrides(params, {'bond': {'k': 12.0}})
    with pytest.raises(ValueError, match='Unknown.*missing'):
        validate_sim_parameter_overrides(params, {'missing': {'k': 1.0}})
    with pytest.raises(ValueError, match='Unsupported.*r0'):
        validate_sim_parameter_overrides(params, {'angle': {'r0': 1.0}})
    with pytest.raises(ValueError, match='finite number'):
        validate_sim_parameter_overrides(params, {'bond': {'k': True}})
    with pytest.raises(ValueError, match='finite number'):
        validate_sim_parameter_overrides(params, {'bond': {'k': float('nan')}})
    with pytest.raises(ValueError, match='does not override'):
        validate_sim_parameter_overrides(params, {'bond': {}})


def test_crossover_override_shape_can_reject_shelved_or_inactive_fields():
    inherited = {'b-b-cross-dihedral': {'k': 1000.0, 'r0': 0.0}}
    softcap = {
        'b-b-cross-dihedral': {'k': 1000.0, 'r0': 0.0, 'delta': 1e6}}
    with pytest.raises(ValueError, match='Unsupported.*delta'):
        validate_sim_parameter_overrides(
            inherited, {'b-b-cross-dihedral': {'delta': 0.5}})
    validate_sim_parameter_overrides(
        softcap, {'b-b-cross-dihedral': {'delta': 0.5}})
    with pytest.raises(ValueError, match='Unsupported.*g'):
        validate_sim_parameter_overrides(
            softcap, {'b-b-cross-dihedral': {'g': 1.0}})


def test_cg_conflicts_do_not_accept_values_that_are_overwritten():
    with pytest.raises(ValueError, match='nodihedral.*backbone-dihedral.k'):
        validate_cg_parameter_conflicts(
            {'backbone-dihedral': {'k': 500.0}},
            {'nodihedral': True})
    with pytest.raises(ValueError, match='nodihedral.*backbone-dihedral.r0'):
        validate_cg_parameter_conflicts(
            {'backbone-dihedral': {'r0': 0.25}},
            {'nodihedral': True})

    absolute = {
        'nodihedral': False,
        'cg_nick_axis_k': 1.0, 'cg_nick_bbp_k': 2.0,
        'cg_nick_twist_k': 3.0,
    }
    with pytest.raises(ValueError, match='nickfactor.*superseded'):
        validate_cg_parameter_conflicts({}, absolute, nickfactor_explicit=True)

    # Partial overrides still leave nickfactor authoritative for other terms.
    validate_cg_parameter_conflicts(
        {}, dict(absolute, cg_nick_twist_k=None), nickfactor_explicit=True)

    # A -cgparams nick k pin supersedes the factor for that term as well.
    with pytest.raises(ValueError, match='nickfactor.*superseded'):
        validate_cg_parameter_conflicts(
            {'backbone-dihedral-nick': {'k': 0.002}},
            dict(absolute, cg_nick_twist_k=None), nickfactor_explicit=True)


def test_parameter_parser_rejects_ambiguous_or_extra_fields():
    assert parse_sim_parameters('bond:12:1.25') == {
        'bond': {'k': 12.0, 'r0': 1.25}}
    with pytest.raises(ValueError, match='name cannot be empty'):
        parse_sim_parameters(':12:1.25')
    with pytest.raises(ValueError, match='Too many fields'):
        parse_sim_parameters('bond:1:2:3:4:5')
    with pytest.raises(ValueError, match='Duplicate'):
        parse_sim_parameters('bond:1:2/bond:3:4')


def test_yaml_config_loads_a_plain_mapping_with_pyyaml_6(tmp_path):
    config = tmp_path / 'args.yaml'
    config.write_text('cgtemp: 0.4\ncgcheck: 1\nlightlogs: true\n')

    assert read_yaml_config(config) == {
        'cgcheck': 1,
        'cgtemp': 0.4,
        'lightlogs': True,
    }


def test_yaml_config_rejects_python_object_constructors(tmp_path):
    config = tmp_path / 'unsafe.yaml'
    config.write_text(
        'value: !!python/object/apply:builtins.eval ["40 + 2"]\n')

    with pytest.raises(yaml.constructor.ConstructorError):
        read_yaml_config(config)


def test_cli_reads_yaml_config_before_input_preflight(tmp_path):
    config = tmp_path / 'args.yaml'
    config.write_text('cgtemp: 0.4\n')
    missing_input = tmp_path / 'missing-design.json'
    env = dict(os.environ)
    env['PYTHONPATH'] = str(SIMULATOR_ROOT)

    result = subprocess.run(
        [
            sys.executable,
            str(SIMULATOR_ROOT / 'origamisim.py'),
            '--config',
            str(config),
            '--input',
            str(missing_input),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )

    assert result.returncode != 0
    assert 'Input file does not exist!' in result.stderr
    assert 'yaml.load' not in result.stderr


def test_explicit_cli_values_have_highest_merge_priority():
    parsed = {'cgtemp': 0.4, 'cgrbuff': 0.25, 'cpu': False}
    merged = merge_parameter_sources(
        parsed,
        profile={'cgtemp': 0.7, 'cgrbuff': 0.3, 'cpu': True},
        config={'cgtemp': 0.8, 'cgrbuff': 0.4},
        cli_explicit_keys={'cgtemp'},
    )
    assert merged == {'cgtemp': 0.4, 'cgrbuff': 0.4, 'cpu': True}


def test_parameter_provenance_distinguishes_small_model_coefficients():
    previous = format_simulation_parameters({
        'backbone-dihedral-nick': {'k': 0.0015230871, 'r0': 0.6}},
        dihedral_form='harmonic-rad')
    candidate = format_simulation_parameters({
        'backbone-dihedral-nick': {'k': 0.0021323232, 'r0': 0.6}},
        dihedral_form='harmonic-rad')
    assert previous != candidate
    assert '0.0015230871' in previous
    assert '0.0021323232' in candidate
    assert 'dihedral-form' in candidate


def test_parameter_provenance_distinguishes_adjacent_binary_floats():
    lower = 1.0
    upper = math.nextafter(lower, math.inf)
    first = format_simulation_parameters({'bond': {'k': lower, 'r0': 1.0}})
    second = format_simulation_parameters({'bond': {'k': upper, 'r0': 1.0}})
    assert first != second
    assert float(first.split('k:', 1)[1].split()[0]) == lower
    assert float(second.split('k:', 1)[1].split()[0]) == upper


def test_nonfinite_coordinates_are_identified_without_replacement():
    positions = [[0.0, 1.0, 2.0], [float('nan'), 0.0, 0.0],
                 [0.0, float('inf'), 0.0], [1.0, 2.0, 3.0]]
    assert nonfinite_particle_ids(positions) == [1, 2]


def test_restart_topology_counts_match_fresh_construction_rules():
    bonds = {(0, 1): 'near', (1, None): 'incomplete'}
    expected = expected_topology_counts(
        3, bonds, {(0, 1, 2): 'bend'}, {(0, 1, 2, 0): 'twist'})
    assert expected == {'particles': 3, 'bonds': 1, 'angles': 1, 'dihedrals': 1}
    assert topology_mismatches(expected, dict(expected)) == []
    observed = dict(expected, bonds=0)
    assert topology_mismatches(expected, observed) == [
        'bonds expected=1 observed=0']


def test_restart_topology_identity_detects_same_count_wrong_connections():
    expected = expected_topology_entries(
        {(0, 1): 'near', (1, None): 'incomplete'},
        skip_incomplete=True)
    assert expected == [('near', (0, 1))]
    assert observed_topology_entries(
        ['near'], [0], [(0, 1)]) == expected
    assert observed_topology_entries(
        ['near'], [0], [(1, 2)]) != expected


def test_run_status_is_atomic_machine_readable_state(tmp_path):
    target = write_run_status(
        tmp_path, 'timeout', 'cg', actual_timestep=123,
        reason='HOOMD_WALLTIME_STOP', requested={'cg_final_steps': 1000})
    assert target == tmp_path / '2_logs' / 'run_status.json'
    assert not target.with_suffix('.json.tmp').exists()
    assert json.loads(target.read_text()) == {
        'actual_timestep': 123,
        'reason': 'HOOMD_WALLTIME_STOP',
        'requested': {'cg_final_steps': 1000},
        'stage': 'cg',
        'status': 'timeout',
    }


def test_running_status_transitions_to_failed_on_process_exit(tmp_path):
    write_run_status(
        tmp_path,
        'running',
        'startup',
        actual_timestep=123,
        requested={'cg_final_steps': 1000},
    )

    assert fail_running_run(tmp_path) is True
    assert json.loads(
        (tmp_path / '2_logs' / 'run_status.json').read_text()) == {
            'actual_timestep': 123,
            'reason': 'PROCESS_EXITED_WITHOUT_TERMINAL_STATUS',
            'requested': {'cg_final_steps': 1000},
            'stage': 'startup',
            'status': 'failed',
        }


@pytest.mark.parametrize(
    ('error', 'reason'),
    (
        (
            RuntimeError('Non-finite particle coordinates detected for 3 particles'),
            'NONFINITE_PARTICLE_COORDINATES',
        ),
        (RuntimeError('another runtime failure'), 'RUNTIME_ERROR'),
    ),
)
def test_runtime_failure_status_preserves_timestep_and_reason(
        tmp_path, error, reason):
    simulation = type('SimulationState', (), {'num_steps': 279125})()

    target = write_runtime_failure_status(
        tmp_path, 'cg', simulation, error,
        requested={'cg_final_steps': 0})

    assert json.loads(target.read_text()) == {
        'actual_timestep': 279125,
        'reason': reason,
        'requested': {'cg_final_steps': 0},
        'stage': 'cg',
        'status': 'failed',
    }


@pytest.mark.parametrize('terminal_status', ('completed', 'timeout', 'failed'))
def test_process_exit_does_not_overwrite_terminal_status(
        tmp_path, terminal_status):
    target = write_run_status(tmp_path, terminal_status, 'cg')

    assert fail_running_run(tmp_path) is False
    assert json.loads(target.read_text())['status'] == terminal_status


def test_source_identity_hashes_the_executed_entrypoint(tmp_path):
    entrypoint = tmp_path / 'sim.py'
    entrypoint.write_text('print("exact executable")\n')
    identity = source_identity(entrypoint)
    assert identity['simulator_entrypoint_sha256'].startswith('sha256:')
    assert len(identity['simulator_entrypoint_sha256']) == len('sha256:') + 64
    assert identity['simulator_commit'] == 'unknown'
    assert identity['simulator_worktree_dirty'] is None


def test_external_initial_state_hash_uses_every_input_byte(tmp_path):
    checkpoint = tmp_path / 'checkpoint.gsd'
    checkpoint.write_bytes(b'checkpoint-v1')
    first = file_sha256(checkpoint)
    assert len(first) == len('sha256:') + 64
    checkpoint.write_bytes(b'checkpoint-v2')
    assert file_sha256(checkpoint) != first
