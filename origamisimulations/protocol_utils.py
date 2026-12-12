"""Pure helpers shared by simulation protocols.

This module deliberately has no HOOMD dependency so protocol schedules and
acceptance decisions can be regression-tested on an ordinary CPU host.
"""

import math


def enclosing_cuboid_dimensions(
        positions, box_dimensions, wall_dimensions, buffer_distance,
        wall_margin=2.0):
    """Expand centered cuboids so every particle starts inside the walls.

    Centering by the particle mean does not guarantee symmetric coordinate
    extrema, especially when rigid bodies contain different particle counts.
    Preserve the requested dimensions when they already satisfy the invariant;
    otherwise add ``wall_margin`` on each wall side and keep the requested
    box-to-wall separation.
    """
    coordinates = [tuple(float(value) for value in row) for row in positions]
    if not coordinates or any(len(row) != 3 for row in coordinates):
        raise ValueError('positions must contain one or more 3D coordinates')
    if any(not math.isfinite(value)
           for row in coordinates for value in row):
        raise ValueError('positions must be finite')
    box = [float(value) for value in box_dimensions]
    walls = [float(value) for value in wall_dimensions]
    if len(box) != 3 or len(walls) != 3:
        raise ValueError('box and wall dimensions must be three-dimensional')
    buffer_distance = float(buffer_distance)
    wall_margin = float(wall_margin)
    if buffer_distance < 0 or wall_margin < 0:
        raise ValueError('buffer distance and wall margin must be non-negative')

    maximum_absolute = [
        max(abs(row[axis]) for row in coordinates)
        for axis in range(3)
    ]
    required_walls = [
        2.0 * value + 2.0 * wall_margin
        for value in maximum_absolute
    ]
    enclosed_walls = [
        max(requested, required)
        for requested, required in zip(walls, required_walls)
    ]
    enclosed_box = [
        max(requested, wall + buffer_distance)
        for requested, wall in zip(box, enclosed_walls)
    ]
    return enclosed_box, enclosed_walls


def should_retry_cuda_oom(error, attempt, max_retries, restarting):
    """Return whether a fresh run may retry an unambiguous CUDA OOM.

    HOOMD 2.9.7 often raises the bare message ``CUDA Error`` after checking
    asynchronous kernel state. That text does not distinguish allocation
    failure from illegal access, invalid arguments, or other correctness
    faults, so it must not change the execution configuration.
    """
    message = str(error).lower()
    explicit_oom = (
        'cuda' in message
        and ('cudaerrormemoryallocation' in message
             or 'out of memory' in message)
    )
    return (explicit_oom
            and int(attempt) < int(max_retries)
            and not bool(restarting))


def step_chunks(total_steps, maximum_chunk):
    """Return positive chunks that sum exactly to ``total_steps``."""
    total = int(total_steps)
    limit = int(maximum_chunk)
    if total < 0:
        raise ValueError('total_steps must be non-negative')
    if limit <= 0:
        raise ValueError('maximum_chunk must be positive')
    chunks = []
    remaining = total
    while remaining:
        chunk = min(limit, remaining)
        chunks.append(chunk)
        remaining -= chunk
    return chunks


def far_ramp_fractions(count):
    """Return a geometric far-potential ramp ending at full strength.

    Six steps reproduce the schedule used by the short and single protocols.
    Other positive counts span the same 1e-4-to-1 interval.
    """
    count = int(count)
    if count <= 0:
        raise ValueError('far ramp step count must be positive')
    if count == 1:
        return [1.0]
    if count == 6:
        return [0.0001, 0.001, 0.01, 0.1, 0.5, 1.0]
    return [10.0 ** (-4.0 + 4.0 * i / (count - 1))
            for i in range(count)]


def annealing_schedule_points(start_step, total_steps, kT_start, kT_end,
                              schedule):
    """Build strictly increasing HOOMD interpolation points for any leg size."""
    start = int(start_step)
    total = int(total_steps)
    if total <= 0:
        raise ValueError('annealing total_steps must be positive')
    end = start + total

    if schedule == 'linear':
        return [(start, kT_start), (end, kT_end)]
    if schedule == 'exponential':
        if kT_start <= 0 or kT_end <= 0:
            raise ValueError(
                'exponential annealing requires positive temperatures')
        segments = min(20, total)
        ratio = float(kT_end) / float(kT_start)
        return [
            (start + int(total * index / segments),
             kT_start * ratio ** (float(index) / segments))
            for index in range(segments + 1)
        ]
    if schedule == 'stepwise':
        stages = [kT_start, 0.5 * kT_start, 0.2 * kT_start,
                  0.1 * kT_start, 0.05 * kT_start, kT_end]
        step_per_stage = max(1, total // len(stages))
        raw = [(min(end, start + index * step_per_stage), value)
               for index, value in enumerate(stages)]
        raw.append((end, kT_end))
        points = []
        for point in raw:
            if points and point[0] == points[-1][0]:
                points[-1] = point
            else:
                points.append(point)
        return points
    raise ValueError('unknown annealing schedule: %s' % schedule)


def metropolis_accept(delta_energy, temperature, uniform_draw):
    """Return whether a Metropolis proposal should be accepted."""
    if delta_energy <= 0:
        return True
    temperature = max(float(temperature), 1e-10)
    return float(uniform_draw) < math.exp(-float(delta_energy) / temperature)


def rb_langevin_settings(route, requested_kT, requested_dt,
                          kT_explicit=False, dt_explicit=False):
    """Resolve route-specific RB defaults without discarding overrides."""
    if route in ('single', 'auto'):
        kT = requested_kT if kT_explicit else 0.1
        dt = requested_dt if dt_explicit else 0.00001
    elif route == 'minimize':
        # This route exposes separate rescue controls; its terminal polish has
        # fixed historical settings and validation rejects the general flags.
        kT = 0.1
        dt = 0.00001
    else:
        kT = requested_kT
        dt = requested_dt
    return float(kT), float(dt)


def validate_sim_parameter_overrides(sim_params, overrides):
    """Reject force-field overrides that have no live dictionary consumer."""
    unknown = sorted(set(overrides) - set(sim_params))
    if unknown:
        raise ValueError('Unknown simulation parameter term(s): %s'
                         % ', '.join(unknown))

    for term, fields in overrides.items():
        if not fields:
            raise ValueError(
                'Simulation parameter %s does not override any live field'
                % term)
        unknown_fields = sorted(set(fields) - set(sim_params[term]))
        if unknown_fields:
            raise ValueError(
                'Unsupported field(s) for %s: %s'
                % (term, ', '.join(unknown_fields)))
        for field, value in fields.items():
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise ValueError('%s.%s must be a finite number, got %r'
                                 % (term, field, value))


def validate_cg_parameter_conflicts(cg_parameters, args,
                                    nickfactor_explicit=False):
    """Reject lower-priority CG requests that are completely overwritten."""
    if args.get('nodihedral'):
        conflicting = [
            '%s.%s' % (term, field) for term in
            ('backbone-dihedral', 'backbone-dihedral-nick')
            for field in sorted(cg_parameters.get(term, {}))
        ]
        if conflicting:
            raise ValueError(
                '--nodihedral makes these -cgparams fields inert: %s'
                % ', '.join(conflicting))

    if not nickfactor_explicit:
        return

    nick_terms = {
        'axis-angle-nick': 'cg_nick_axis_k',
        'b-b-p-angle-nick': 'cg_nick_bbp_k',
        'backbone-dihedral-nick': 'cg_nick_twist_k',
    }
    superseded = {
        term for term, option_key in nick_terms.items()
        if args.get(option_key) is not None
    }
    superseded.update(
        term for term in nick_terms
        if term in cg_parameters and 'k' in cg_parameters[term])
    if args.get('nodihedral'):
        superseded.add('backbone-dihedral-nick')
    if superseded == set(nick_terms):
        raise ValueError(
            '--nickfactor is completely superseded by explicit nick-k '
            'overrides and/or --nodihedral')


def merge_parameter_sources(parsed, profile=None, config=None,
                            cli_explicit_keys=()):
    """Merge defaults/profile/config while keeping explicit CLI values highest.

    ``parsed`` contains both argparse defaults and CLI values, so blindly
    updating it from YAML makes a command-line request inert. The explicit key
    set identifies the values that must be restored after lower-priority YAML
    sources are applied.
    """
    merged = dict(parsed)
    merged.update(profile or {})
    merged.update(config or {})
    for key in cli_explicit_keys:
        if key in parsed:
            merged[key] = parsed[key]
    return merged


def nonfinite_particle_ids(positions):
    """Return sorted particle indices containing any NaN or infinity."""
    invalid = []
    for particle_id, coordinates in enumerate(positions):
        if any(not math.isfinite(float(value)) for value in coordinates):
            invalid.append(particle_id)
    return invalid


def expected_topology_counts(num_particles, bonds, angles, dihedrals):
    """Counts produced by the fresh-system topology construction path."""
    return {
        'particles': int(num_particles),
        # create_harmonic_bonds intentionally skips incomplete endpoint pairs.
        'bonds': sum(all(index is not None for index in endpoints)
                     for endpoints in bonds),
        'angles': len(angles),
        'dihedrals': len(dihedrals),
    }


def topology_mismatches(expected, observed):
    """Describe count mismatches between a design and a restart snapshot."""
    return ['%s expected=%d observed=%d'
            % (name, expected[name], observed.get(name, -1))
            for name in expected if expected[name] != observed.get(name)]


def expected_topology_entries(mapping, skip_incomplete=False):
    """Canonical ``(type, group)`` records from a prepared topology mapping."""
    entries = []
    for group, type_name in mapping.items():
        group = tuple(group)
        if skip_incomplete and any(index is None for index in group):
            continue
        entries.append((str(type_name), tuple(int(index) for index in group)))
    return sorted(entries)


def observed_topology_entries(type_names, type_ids, groups):
    """Canonical ``(type, group)`` records read from a GSD snapshot table."""
    return sorted(
        (str(type_names[int(type_id)]), tuple(int(index) for index in group))
        for type_id, group in zip(type_ids, groups)
    )


def format_simulation_parameters(sim_params, dihedral_form=None):
    """Serialize resolved force-field values with round-trip float identity."""
    lines = []
    for potential, values in sorted(sim_params.items()):
        fields = ''.join(
            '%8s:%-24s ' % (name, repr(float(values[name])))
            for name in sorted(values))
        lines.append('%-20s: %s\n' % (potential, fields))
    if dihedral_form:
        lines.append('%-20s: %s\n' % ('dihedral-form', dihedral_form))
    return ''.join(lines)
