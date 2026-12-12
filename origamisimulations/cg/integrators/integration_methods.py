#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Integration methods for the HOOMD 7 UC3B simulation."""

import time

import hoomd
from hoomd import md
import numpy as np

import origamitools.misctools as misctools
from ...protocol_utils import (
    annealing_schedule_points, metropolis_accept, step_chunks,
)
from ..convergence import AlignedBlockMonitor


def _snapshot_observables(snapshot):
    """Return finite box and image-unwrapped radius-of-gyration scalars."""
    positions = np.asarray(snapshot.particles.position, dtype=np.float64)
    images = np.asarray(snapshot.particles.image, dtype=np.float64)
    box = np.asarray(snapshot.configuration.box, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
        raise RuntimeError('Langevin telemetry requires an [N, 3] snapshot')
    if images.shape != positions.shape:
        raise RuntimeError('Langevin telemetry image array differs from positions')
    if box.shape != (6,) or not np.isfinite(box).all():
        raise RuntimeError('Langevin telemetry requires a finite triclinic box')

    lx, ly, lz, xy, xz, yz = box
    lattice_vectors = np.asarray(
        [[lx, 0.0, 0.0],
         [xy * ly, ly, 0.0],
         [xz * lz, yz * lz, lz]],
        dtype=np.float64)
    unwrapped = positions + images @ lattice_vectors
    if not np.isfinite(unwrapped).all():
        raise RuntimeError('Langevin telemetry found non-finite coordinates')
    centered = unwrapped - unwrapped.mean(axis=0)
    radii = np.sqrt(np.sum(centered * centered, axis=1))
    return {
        'radius_of_gyration_nm': float(np.sqrt(np.mean(radii * radii))),
        'max_radius_nm': float(np.max(radii)),
        'box_lx_nm': float(lx),
        'box_ly_nm': float(ly),
        'box_lz_nm': float(lz),
        'box_xy': float(xy),
        'box_xz': float(xz),
        'box_yz': float(yz),
    }


class _PiecewiseLinear(hoomd.variant.Variant):
    """Piecewise-linear temperature variant for annealing schedules.

    Replaces HOOMD 2's removed ``variant.linear_interp``.
    """

    def __init__(self, points):
        hoomd.variant.Variant.__init__(self)
        self._points = sorted(points)

    def __call__(self, timestep):
        if timestep <= self._points[0][0]:
            return self._points[0][1]
        if timestep >= self._points[-1][0]:
            return self._points[-1][1]
        for i in range(len(self._points) - 1):
            t0, v0 = self._points[i]
            t1, v1 = self._points[i + 1]
            if t0 <= timestep <= t1:
                frac = (timestep - t0) / (t1 - t0)
                return v0 + frac * (v1 - v0)
        return self._points[-1][1]

    @property
    def min(self):
        return min(v for _, v in self._points)

    @property
    def max(self):
        return max(v for _, v in self._points)


class CGIntegrationMethodsMixin:
    """UC3B integration method management for HOOMD 7."""

    def _get_cg_filter(self, include_crossover=True):
        """Get appropriate particle filter for UC3B integration."""
        if include_crossover:
            return hoomd.filter.All()
        else:
            cross_filter = hoomd.filter.Tags(self.crossover_particles)
            return hoomd.filter.SetDifference(hoomd.filter.All(), cross_filter)

    def _get_cg_filter_no_soft(self, include_crossover=True):
        """Get filter excluding crossover AND soft particles."""
        if include_crossover:
            return hoomd.filter.All()
        else:
            cross_filter = hoomd.filter.Tags(self.crossover_particles)
            soft_filter = hoomd.filter.Tags(self.soft_particles)
            no_cross = hoomd.filter.SetDifference(hoomd.filter.All(), cross_filter)
            return hoomd.filter.SetDifference(no_cross, soft_filter)

    def set_nvt_simulation_settings(self, time_step=0.0001, kT=1.0, include_crossover=True):
        particle_filter = self._get_cg_filter(include_crossover)
        self._active_energy_filter = particle_filter

        if self.nvt[include_crossover] is None:
            thermostat = md.methods.thermostats.MTTK(kT=kT, tau=1.0)
            self.nvt[include_crossover] = md.methods.ConstantVolume(
                filter=particle_filter, thermostat=thermostat)
        else:
            thermostat = self.nvt[include_crossover].thermostat
            thermostat.kT = kT
            thermostat.tau = 1.0
        self._nvt_dt = time_step

    def _configure_langevin_gamma(self, method):
        """Reproduce HOOMD 2 ``dscale=1`` with per-type drag values."""
        scale = float(getattr(self, 'langevin_gamma_scale', 1.0))
        if not np.isfinite(scale) or scale <= 0:
            raise RuntimeError('Langevin gamma scale must be finite and positive')
        diameters_by_type = {}
        for type_id, diameter in zip(
                self.particle_type_ids, self.particle_diameters):
            type_name = self.particle_types[int(type_id)]
            diameters_by_type.setdefault(type_name, []).append(float(diameter))

        for type_name, values in diameters_by_type.items():
            gamma = (sum(values) / len(values)) * scale
            method.gamma[type_name] = gamma
            if max(values) - min(values) > 1e-12:
                misctools.color_print(
                    'Langevin dscale compatibility: type %s contains '
                    'different diameters; using mean gamma %.8g'
                    % (type_name, gamma))

    def _configure_legacy_langevin_rng(self, method):
        """Select the opt-in HOOMD 2.9.7 Langevin stream when requested."""
        requested = bool(getattr(self, 'legacy_langevin_rng', False))
        if not hasattr(method, 'legacy_rng'):
            if requested:
                raise RuntimeError(
                    '--cg-legacy-rng requires the isolated HOOMD 7 '
                    'legacy-RNG source build')
            return
        method.legacy_rng = requested

    def set_langevin_simulation_settings(self, time_step=0.0001, kT=1.0, include_crossover=True):
        particle_filter = self._get_cg_filter(include_crossover)
        self._active_energy_filter = particle_filter

        if self.langevin[include_crossover] is None:
            self.langevin[include_crossover] = md.methods.Langevin(
                filter=particle_filter, kT=kT, default_gamma=1.0)
            self._configure_langevin_gamma(
                self.langevin[include_crossover])
        else:
            self.langevin[include_crossover].kT = kT
        self._configure_legacy_langevin_rng(
            self.langevin[include_crossover])
        self._langevin_dt = time_step
        self._langevin_schedule = 'constant'

    def set_nve_simulation_settings(self, time_step=0.001, include_crossover=True):
        ftol = getattr(self, 'fire_ftol', 1e-2)
        particle_filter = self._get_cg_filter_no_soft(include_crossover)
        self._active_energy_filter = particle_filter
        nve_method = md.methods.ConstantVolume(filter=particle_filter)

        overrides = getattr(self, 'fire_overrides', {}) or {}
        if overrides.get('half_step_back'):
            raise NotImplementedError(
                '--cgfire-half-step-back needs a HOOMD 7 engine patch')
        if overrides.get('deltaT_min') is not None:
            raise NotImplementedError(
                '--cgfire-dt-min needs a HOOMD 7 engine patch')

        fire_kwargs = {}
        mapping = {
            'alpha_start': 'alpha_start',
            'Nmin': 'min_steps_adapt',
            'finc': 'finc_dt',
            'fdec': 'fdec_dt',
            'falpha': 'fdec_alpha',
            'min_steps': 'min_steps_conv',
        }
        for old_name, new_name in mapping.items():
            value = overrides.get(old_name)
            if value is not None:
                fire_kwargs[new_name] = value
        if overrides.get('n_delay') is not None:
            fire_kwargs['min_steps_adapt'] = overrides['n_delay']
        angmom_tol = overrides.get('wtol')
        if angmom_tol is None:
            angmom_tol = ftol
        # Preserve the historical literal when no override is requested.
        # --cgfire-etol lets the phase-1 campaign measure whether this
        # criterion limits convergence instead of assuming that it does.
        energy_tol = overrides.get('etol')
        if energy_tol is None:
            energy_tol = 1e-7

        # Construct a new FIRE each time. This makes attach/reset behavior
        # explicit and avoids retaining internal minimizer state across stages.
        self.mode_minimize_fire = md.minimize.FIRE(
            dt=time_step,
            force_tol=ftol,
            angmom_tol=angmom_tol,
            energy_tol=energy_tol,
            methods=[nve_method],
            **fire_kwargs)
        # A value in args_dict is not evidence it reached the integrator
        # (docs/107, docs/108, docs/110). Report the properties of the object
        # HOOMD actually constructed, including the scalar controller.
        fire = self.mode_minimize_fire
        misctools.color_print(
            ('[cgfire] ftol=%g etol=%g wtol=%g dt=%g alpha_start=%g '
             'nmin=%d finc=%g fdec=%g falpha=%g min_steps=%d')
            % (fire.force_tol, fire.energy_tol, fire.angmom_tol, fire.dt,
               fire.alpha_start, fire.min_steps_adapt, fire.finc_dt,
               fire.fdec_dt, fire.fdec_alpha, fire.min_steps_conv),
            'yellow', None)
        self.nve[include_crossover] = nve_method
        self._apply_forces_to_integrator(self.mode_minimize_fire)
        self.simulation.operations.integrator = self.mode_minimize_fire

    def _swap_to_fire(self):
        """Switch the simulation to use FIRE integrator."""
        self._active_energy_filter = self.mode_minimize_fire.methods[0].filter
        self._apply_forces_to_integrator(self.mode_minimize_fire)
        self.simulation.operations.integrator = self.mode_minimize_fire

    def _swap_to_md(self, method, time_step=0.0001):
        """Switch the simulation to use a standard MD integrator with given method."""
        self._active_energy_filter = method.filter
        if not hasattr(self, '_md_integrator') or self._md_integrator is None:
            self._md_integrator = md.Integrator(dt=time_step, methods=[method])
        else:
            self._md_integrator.dt = time_step
            self._md_integrator.methods = [method]

        self._apply_forces_to_integrator(self._md_integrator)
        self.simulation.operations.integrator = self._md_integrator

    def folding_protocol_run_upto(self, nve_steps=0, nvt_steps=0,
                                  langevin_steps=0, include_crossover=True,
                                  monitor=False):
        '''
        Folding protocol run upto
        '''
        if self.walltime_hit:
            return

        # 1. Use FIRE
        if nve_steps > 0:
            chunk_timing = getattr(self, '_active_fire_chunk_timing', None)
            operation_started = (
                time.perf_counter() if chunk_timing is not None else None)
            try:
                self._swap_to_fire()
            finally:
                if chunk_timing is not None:
                    chunk_timing['integrator_assignment_seconds'] += (
                        time.perf_counter() - operation_started)
            self.num_steps += int(nve_steps)
            operation_started = (
                time.perf_counter() if chunk_timing is not None else None)
            try:
                self.run_upto(self.num_steps)
            finally:
                if chunk_timing is not None:
                    chunk_timing['run_upto_seconds'] += (
                        time.perf_counter() - operation_started)
            if self.walltime_hit:
                return

        # 2. Use nvt integrator
        if nvt_steps > 0:
            self._swap_to_md(
                self.nvt[include_crossover],
                time_step=getattr(self, '_nvt_dt', 0.0001))
            self.num_steps += int(nvt_steps)
            self.run_upto(self.num_steps)
            if self.walltime_hit:
                return

        # 3. Use langevin integrator
        if langevin_steps > 0:
            stage_started = misctools.stage_start()
            stage_start_step = int(self.num_steps)
            stage_call_index = getattr(self, '_langevin_stage_index', 0)
            # Telemetry: when self.profile_langevin is True,
            # pass profile=True to every chunked run_upto. HOOMD then prints a
            # per-kernel cost breakdown, average TPS, and neighborlist update
            # stats at the end of each chunk. The 10-chunk structure also
            # gives us per-chunk wall-clock from the surrounding time_event
            # calls. Set in origamisim.py from the --cgprofile CLI flag.
            profile_flag = getattr(self, 'profile_langevin', False)
            # Report the nick coefficients the production leg actually runs
            # with. Startup agreement is not sufficient evidence: the far ramp
            # rewrites them from sim_params in between. Once per run.
            if not getattr(self, '_logged_production_nick_state', False):
                self._logged_production_nick_state = True
                self.log_nick_state('pre-production-langevin')
            self._swap_to_md(
                self.langevin[include_crossover],
                time_step=getattr(self, '_langevin_dt', 0.0001))
            misctools.time_event(
                f'UC3B langevin start (steps={int(langevin_steps)} '
                f'profile={profile_flag} include_crossover={include_crossover})')
            # When convergence monitoring is requested, run the leg in fine
            # chunks and watch a reference-free structural-drift observable
            # rather than blindly running the full step count. Default off, so
            # the ten-chunk loop below is unchanged for every existing run.
            if monitor and (getattr(self, 'cg_converge_log', False)
                            or getattr(self, 'cg_converge_stop', False)):
                self._run_langevin_monitored(langevin_steps, profile_flag)
            else:
                requested = int(langevin_steps)
                chunk_limit = max(1, requested // 10)
                chunks = step_chunks(requested, chunk_limit)
                completed = 0
                for index, chunk_steps in enumerate(chunks, start=1):
                    self.num_steps += chunk_steps
                    self.run_upto(self.num_steps, profile=profile_flag)
                    if self.walltime_hit:
                        break
                    completed += chunk_steps
                    pct = int(round(100.0 * completed / requested))
                    misctools.color_print(
                        f'  Langevin progress: {pct}%  (step {self.num_steps})')
                    misctools.time_event(
                        f'UC3B langevin chunk {index}/{len(chunks)} done')
            self._langevin_stage_index = stage_call_index + 1
            misctools.stage_end(
                'cg_langevin',
                stage_started,
                requested_steps=int(langevin_steps),
                executed_steps=int(self.num_steps) - stage_start_step,
                call_index=stage_call_index,
                include_crossover=bool(include_crossover),
                status='walltime' if self.walltime_hit else 'ok')

    def _langevin_checkpoint_record(self, snapshot, start_step, read_energy):
        """Collect one checkpoint without changing the stopping observable."""
        record = {
            'step': int(self.num_steps),
            'relative_step': int(self.num_steps) - int(start_step),
            **_snapshot_observables(snapshot),
        }
        if read_energy:
            started = time.perf_counter()
            record.update(self._get_energy_telemetry())
            record['energy_read_seconds'] = time.perf_counter() - started
        return record

    def _run_langevin_monitored(self, langevin_steps, profile_flag=False):
        '''
        Run the terminal Langevin leg in fixed-size chunks, logging the windowed
        structural drift after each, and (optionally) stopping early once that
        drift has plateaued — the trailing window has stopped improving by more
        than a set fraction of its own value. `-cgfsteps` becomes the MAXIMUM
        leg length rather than a fixed one.

        The observable is windowed net displacement (positions now vs positions
        `window` checkpoints ago), not chunk-to-chunk drift, so it averages over
        the thermal jitter that never vanishes in a Langevin leg. Convergence is
        a plateau in that windowed drift, not its falling below an absolute
        threshold (the thermal floor is design- and temperature-dependent).

        The integrator is already enabled/disabled by the caller; this only
        drives the chunked run_upto loop.
        '''
        import json
        import os
        check_period = max(1, int(getattr(self, 'cg_converge_check_period', 50000)))
        window = max(1, int(getattr(self, 'cg_converge_window', 4)))
        min_rel = float(getattr(self, 'cg_converge_min_rel', 0.05))
        patience = max(1, int(getattr(self, 'cg_converge_patience', 3)))
        do_stop = bool(getattr(self, 'cg_converge_stop', False))
        read_energy = bool(getattr(self, 'cg_energy_trace', False))
        rule = str(getattr(self, 'cg_converge_rule', 'raw'))
        block_rule = rule in ('aligned_block', 'aligned_block_energy')
        if rule not in ('raw', 'aligned_block', 'aligned_block_energy'):
            raise RuntimeError('unknown Langevin convergence rule %r' % rule)
        if rule == 'aligned_block_energy' and not read_energy:
            raise RuntimeError(
                'aligned-block energy stopping requires energy telemetry')

        start_step = int(self.num_steps)
        trace_started = time.perf_counter()
        pos_history = []       # trailing positions, one per checkpoint
        drift_history = []     # windowed drift value per checkpoint
        self.cg_converge_trace = []
        converged_at = None
        initial_telemetry = None
        initial_snapshot = None
        if read_energy or block_rule:
            initial_snapshot = self.simulation.state.get_snapshot()
            if initial_snapshot.communicator.rank != 0:
                raise RuntimeError(
                    'Langevin checkpoint monitoring currently requires one MPI rank')
            initial_telemetry = self._langevin_checkpoint_record(
                initial_snapshot, start_step, read_energy=read_energy)
        block_monitor = None
        block_observations = []
        if block_rule:
            block_monitor = AlignedBlockMonitor(
                initial_snapshot,
                block_frames=int(getattr(
                    self, 'cg_converge_block_frames', 20)),
                minimum_steps=int(getattr(
                    self, 'cg_converge_min_steps', 400000)),
                z_threshold=float(getattr(
                    self, 'cg_converge_z_threshold', 8.0)),
                patience=patience,
                energy_z_threshold=(
                    float(getattr(self, 'cg_converge_energy_z_threshold'))
                    if rule == 'aligned_block_energy'
                    else None),
            )

        for chunk_steps in step_chunks(langevin_steps, check_period):
            self.num_steps += chunk_steps
            self.run_upto(self.num_steps, profile=profile_flag)
            if self.walltime_hit:
                break

            snap = self.simulation.state.get_snapshot()
            if snap.communicator.rank == 0:
                pos = np.array(snap.particles.position, dtype=float)
            else:
                raise RuntimeError(
                    'Langevin convergence telemetry currently requires one MPI rank')
            pos_history.append(pos)

            drift = None
            if len(pos_history) > window:
                drift = self._windowed_drift(pos_history[-1], pos_history[-1 - window])
                drift_history.append(drift)
                pos_history.pop(0)     # bound memory to `window` frames

            checkpoint = self._langevin_checkpoint_record(
                snap, start_step, read_energy=read_energy)
            checkpoint['windowed_drift'] = drift
            block_trigger = False
            if block_monitor is not None:
                block_observation, block_trigger = block_monitor.observe(
                    snap,
                    relative_step=int(self.num_steps) - start_step,
                    energy_telemetry=checkpoint if read_energy else None,
                )
                if block_observation is not None:
                    checkpoint['aligned_block'] = block_observation
                    block_observations.append(block_observation)
                    misctools.color_print(
                        '  Langevin [%s] block %d structural_z=%s rg_z=%s '
                        'max_energy_z=%s streak=%d' % (
                            rule,
                            block_observation['block_index'],
                            block_observation['structural_z'],
                            block_observation['rg_z'],
                            block_observation['max_energy_z'],
                            block_observation['streak']),
                        background_color='on_blue')
            self.cg_converge_trace.append(checkpoint)
            if drift is not None:
                misctools.color_print(
                    f'  Langevin [converge] step {self.num_steps}  '
                    f'windowed_drift={drift:.4f} nm', background_color='on_blue')

            # Plateau test: no meaningful improvement over the patience horizon.
            if do_stop and rule == 'raw' and len(drift_history) >= 2 * patience:
                recent = min(drift_history[-patience:])
                earlier = min(drift_history[-2 * patience:-patience])
                if earlier > 0 and recent >= earlier * (1.0 - min_rel):
                    converged_at = int(self.num_steps)
                    misctools.color_print(
                        f'UC3B LANGEVIN CONVERGED at step {converged_at} '
                        f'(windowed drift plateaued: {recent:.4f} vs {earlier:.4f} nm)',
                        background_color='on_green')
                    break
            if do_stop and block_trigger:
                converged_at = int(self.num_steps)
                misctools.color_print(
                    'UC3B LANGEVIN CONVERGED at step %d (%s passed for %d blocks)'
                    % (converged_at, rule, patience),
                    background_color='on_green')
                break

        self.cg_converge_converged_at = converged_at
        self.cg_converge_max_steps = int(langevin_steps)
        executed_steps = int(self.num_steps) - start_step
        energy_read_seconds = sum(
            float(row.get('energy_read_seconds', 0.0))
            for row in self.cg_converge_trace)
        if initial_telemetry is not None:
            energy_read_seconds += float(
                initial_telemetry.get('energy_read_seconds', 0.0))

        # Sidecar JSON next to the trajectory, mirroring fire_steps.json. Purely
        # additive instrumentation; never raises into the simulation.
        try:
            out_dir = os.path.dirname(self.movie_filename)
            payload = {
                'schema': 'origamisim.langevin_checkpoint_trace/v1',
                'check_period': check_period, 'window': window, 'min_rel': min_rel,
                'patience': patience, 'stop_enabled': do_stop,
                'convergence_rule': rule,
                'energy_trace_enabled': read_energy,
                'aligned_block_config': (
                    block_monitor.config() if block_monitor is not None else None),
                'aligned_block_observations': block_observations,
                'initial_telemetry': initial_telemetry,
                'converged_at': converged_at, 'max_steps': int(langevin_steps),
                'executed_steps': executed_steps,
                'langevin_dt': float(getattr(self, '_langevin_dt', 0.0001)),
                'langevin_gamma_scale': float(getattr(
                    self, 'langevin_gamma_scale', 1.0)),
                'langevin_temperature_schedule': str(getattr(
                    self, '_langevin_schedule', 'constant')),
                'nominal_integrated_duration': (
                    executed_steps * float(getattr(self, '_langevin_dt', 0.0001))),
                'energy_read_seconds': energy_read_seconds,
                'trace_wall_seconds': time.perf_counter() - trace_started,
                'walltime_hit': bool(getattr(self, 'walltime_hit', False)),
                'trace': self.cg_converge_trace,
            }
            with open(os.path.join(out_dir, 'converge_trace.json'), 'w') as fh:
                json.dump(payload, fh, indent=2)
        except Exception as err:
            misctools.color_print('CONVERGE TRACE WRITE FAILED: %s' % err)

    def fire_quench(self, time_step=0.0001, max_steps=1e5):
        """Post-Langevin FIRE quench to strip thermal noise.

        Zeroes particle velocities before FIRE to prevent thermal momentum
        from destabilizing the minimizer. Uses conservative dt (matching
        Langevin dt) instead of aggressive 0.001.
        """
        if self.walltime_hit:
            return

        misctools.color_print('UC3B FIRE QUENCH')
        stage_started = misctools.stage_start()
        stage_start_step = int(self.num_steps)

        # Zero velocities from Langevin before FIRE
        snap = self.simulation.state.get_snapshot()
        if snap.communicator.rank == 0:
            snap.particles.velocity[:] = 0
        self.simulation.state.set_snapshot(snap)
        misctools.color_print('  Velocities zeroed')

        self.set_nve_simulation_settings(time_step=time_step, include_crossover=True)
        self._swap_to_fire()

        requested = int(max_steps)
        chunk_limit = max(1, requested // 10)
        chunks = step_chunks(requested, chunk_limit)
        completed = 0
        for chunk_steps in chunks:
            if self.mode_minimize_fire.converged:
                pct = int(round(100.0 * completed / requested)) if requested else 100
                misctools.color_print(f'  FIRE quench converged at {pct}%')
                break
            self.folding_protocol_run_upto(nve_steps=chunk_steps, include_crossover=True)
            if self.walltime_hit:
                break
            completed += chunk_steps
            pe = self._get_potential_energy()
            pct = int(round(100.0 * completed / requested)) if requested else 100
            misctools.color_print(f'  Quench progress: {pct}%  PE={pe:.4e}')
        misctools.stage_end(
            'cg_fire_quench',
            stage_started,
            requested_steps=requested,
            executed_steps=int(self.num_steps) - stage_start_step,
            include_crossover=True,
            status='walltime' if self.walltime_hit else 'ok')

    def run_annealing_langevin(self, total_steps, kT_start, kT_end, schedule='linear',
                               time_step=0.0001, include_crossover=True,
                               monitor=False):
        """Run Langevin dynamics with temperature annealing."""
        if self.walltime_hit:
            return

        misctools.color_print(f'UC3B ANNEALING ({schedule}): kT {kT_start} -> {kT_end}')

        particle_filter = self._get_cg_filter(include_crossover)
        start_step = int(self.simulation.timestep)
        stage_started = misctools.stage_start()
        stage_start_step = int(self.num_steps)
        stage_call_index = getattr(self, '_langevin_stage_index', 0)
        points = annealing_schedule_points(
            start_step, total_steps, kT_start, kT_end, schedule)

        kT_variant = _PiecewiseLinear(points)

        anneal_langevin = md.methods.Langevin(
            filter=particle_filter, kT=kT_variant, default_gamma=1.0)
        self._configure_langevin_gamma(anneal_langevin)
        self._configure_legacy_langevin_rng(anneal_langevin)
        self._swap_to_md(anneal_langevin, time_step=time_step)
        self._langevin_dt = time_step
        self._langevin_schedule = str(schedule)

        profile_flag = getattr(self, 'profile_langevin', False)
        if not getattr(self, '_logged_production_nick_state', False):
            self._logged_production_nick_state = True
            self.log_nick_state('pre-production-annealing')

        if monitor and (getattr(self, 'cg_converge_log', False)
                        or getattr(self, 'cg_converge_stop', False)):
            self._run_langevin_monitored(total_steps, profile_flag)
        else:
            # Match the constant-temperature leg's ten progress chunks while
            # preserving every requested remainder and forwarding profiling.
            chunk_limit = max(1, int(total_steps) // 10)
            chunks = step_chunks(total_steps, chunk_limit)
            completed = 0
            for chunk_steps in chunks:
                self.num_steps += chunk_steps
                self.run_upto(self.num_steps, profile=profile_flag)
                if self.walltime_hit:
                    break
                completed += chunk_steps
                pct = int(round(100.0 * completed / int(total_steps)))
                misctools.color_print(
                    f'  Annealing progress: {pct}%  (step {self.num_steps})')
        self._langevin_stage_index = stage_call_index + 1
        misctools.stage_end(
            'cg_langevin',
            stage_started,
            requested_steps=int(total_steps),
            executed_steps=int(self.num_steps) - stage_start_step,
            call_index=stage_call_index,
            include_crossover=bool(include_crossover),
            status='walltime' if self.walltime_hit else 'ok')

    def select_best_frame(self, gsd_file, n_frames, quench_dt=0.0001, quench_steps=1e5):
        """Quench last N frames from GSD and select lowest PE."""
        import gsd.hoomd

        misctools.color_print(f'UC3B MULTI-FRAME SELECTION: quenching last {n_frames} frames')

        t = gsd.hoomd.open(name=gsd_file, mode='r')
        total_frames = len(t)
        start_frame = max(0, total_frames - n_frames)

        best_pe = None
        best_snapshot = None

        for frame_idx in range(start_frame, total_frames):
            if self.walltime_hit:
                break
            # Copy positions from GSD frame into current system (zero velocities for FIRE)
            gsd_snap = t[frame_idx]
            current_snap = self.simulation.state.get_snapshot()
            if current_snap.communicator.rank == 0:
                current_snap.particles.position[:] = gsd_snap.particles.position
                current_snap.particles.velocity[:] = 0
            self.simulation.state.set_snapshot(current_snap)

            self.set_nve_simulation_settings(time_step=quench_dt, include_crossover=True)
            self.folding_protocol_run_upto(nve_steps=int(quench_steps), include_crossover=True)
            if self.walltime_hit:
                break

            pe = self._get_potential_energy()
            misctools.color_print(f'  Frame {frame_idx}/{total_frames - 1}: PE={pe:.4e}')

            if best_pe is None or pe < best_pe:
                best_pe = pe
                best_snapshot = self.simulation.state.get_snapshot()

        # Restore best snapshot
        if best_snapshot is not None:
            self.simulation.state.set_snapshot(best_snapshot)
            misctools.color_print(f'  Selected frame with PE={best_pe:.4e}')

    def run_cycling_protocol(self, langevin_dt=0.0001):
        """Iterative Langevin-quench cycling for basin hopping optimization.

        Supports 4 strategies via self.cycle_strategy:
          - greedy: accept only if PE improves, else revert
          - anneal: per-cycle annealing with decreasing envelope
          - multitemp: hot burst + cool refine per cycle
          - metropolis: probabilistic acceptance with Boltzmann criterion

        Uses self.cycle_n, self.cycle_steps, self.cycle_kT_high, self.cycle_decay.
        """
        import random

        strategy = self.cycle_strategy
        n_cycles = getattr(self, 'cycle_n', 8)
        perturb_steps = getattr(self, 'cycle_steps', 50000)
        kT_high = getattr(self, 'cycle_kT_high', 2.0)
        decay = getattr(self, 'cycle_decay', 0.7)
        kT_accept = 0.5

        misctools.color_print(f'UC3B CYCLING PROTOCOL: strategy={strategy}, cycles={n_cycles}, '
                              f'steps/cycle={perturb_steps}')

        # Initial quench to establish baseline
        self.fire_quench()
        if self.walltime_hit:
            return
        best_snapshot = self.simulation.state.get_snapshot()
        best_pe = self._get_potential_energy()
        current_pe = best_pe
        current_snapshot = best_snapshot
        rng = random.Random(self.random_seed)
        misctools.color_print(f'  Cycle 0 (initial): PE={best_pe:.4e}')

        for cycle in range(1, n_cycles + 1):
            if self.walltime_hit:
                break
            # --- Perturbation phase ---
            if strategy == 'greedy':
                self.set_langevin_simulation_settings(time_step=langevin_dt, kT=self.kT_langevin,
                                                      include_crossover=True)
                self.folding_protocol_run_upto(langevin_steps=perturb_steps, include_crossover=True)

            elif strategy == 'anneal':
                kT_start = kT_high * (decay ** (cycle - 1))
                kT_end = max(0.1, kT_start * 0.1)
                self.run_annealing_langevin(total_steps=perturb_steps, kT_start=kT_start,
                                            kT_end=kT_end, schedule='exponential',
                                            time_step=langevin_dt, include_crossover=True)

            elif strategy == 'multitemp':
                kT_burst = kT_high * (decay ** (cycle - 1))
                hot_steps = int(perturb_steps * 0.2)
                cool_steps = perturb_steps - hot_steps
                # Hot burst
                self.set_langevin_simulation_settings(time_step=langevin_dt, kT=kT_burst,
                                                      include_crossover=True)
                self.folding_protocol_run_upto(langevin_steps=hot_steps, include_crossover=True)
                if self.walltime_hit:
                    break
                # Cool refine
                self.set_langevin_simulation_settings(time_step=langevin_dt, kT=0.3,
                                                      include_crossover=True)
                self.folding_protocol_run_upto(langevin_steps=cool_steps, include_crossover=True)

            elif strategy == 'metropolis':
                self.set_langevin_simulation_settings(time_step=langevin_dt, kT=self.kT_langevin,
                                                      include_crossover=True)
                self.folding_protocol_run_upto(langevin_steps=perturb_steps, include_crossover=True)

            if self.walltime_hit:
                break

            # --- Quench phase ---
            self.fire_quench()
            if self.walltime_hit:
                break
            cycle_pe = self._get_potential_energy()
            candidate_snapshot = self.simulation.state.get_snapshot()

            # --- Accept/reject ---
            accepted = False
            if strategy == 'metropolis':
                delta_pe = cycle_pe - current_pe
                if metropolis_accept(delta_pe, kT_accept, rng.random()):
                    current_pe = cycle_pe
                    current_snapshot = candidate_snapshot
                    accepted = True
                else:
                    # Reject to the last accepted state, which need not be the
                    # global best in a finite-temperature Markov chain.
                    self.simulation.state.set_snapshot(current_snapshot)
                kT_accept *= 0.9  # Cool acceptance criterion
            else:
                if cycle_pe < current_pe:
                    current_pe = cycle_pe
                    current_snapshot = candidate_snapshot
                    accepted = True
                else:
                    self.simulation.state.set_snapshot(current_snapshot)

            if cycle_pe < best_pe:
                best_pe = cycle_pe
                best_snapshot = candidate_snapshot

            status = 'ACCEPT' if accepted else 'REJECT'
            misctools.color_print(f'  Cycle {cycle}/{n_cycles}: PE={cycle_pe:.4e} '
                                  f'best={best_pe:.4e} [{status}]')

        # On a wall-time stop the current live state is the checkpoint to
        # resume. Restoring an older optimum here would silently roll it back.
        if self.walltime_hit:
            return

        # Restore global best
        self.simulation.state.set_snapshot(best_snapshot)
        misctools.color_print(f'  Cycling complete: best PE={best_pe:.4e}')

    def folding_protocol_run(self, nve_steps=0, nvt_steps=0, langevin_steps=0, include_crossover=True):
        '''
        Folding protocol run (non-upto version)
        '''
        if nve_steps > 0:
            self._swap_to_fire()
            self.simulation.run(int(nve_steps))
            self.num_steps += int(nve_steps)

        if nvt_steps > 0:
            self._swap_to_md(self.nvt[include_crossover],
                             time_step=getattr(self, '_nvt_dt', 0.0001))
            self.simulation.run(int(nvt_steps))
            self.num_steps += int(nvt_steps)

        if langevin_steps > 0:
            self._swap_to_md(self.langevin[include_crossover],
                             time_step=getattr(self, '_langevin_dt', 0.0001))
            self.simulation.run(int(langevin_steps))
            self.num_steps += int(langevin_steps)
