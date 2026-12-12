#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Folding Protocols Mixin for UC3B Simulation
HOOMD 7.1 compatible (migrated from 2.9.7)

Extracted from simulations.py UC3BodySimulation
"""

import hashlib
import json
import os
import time

import numpy as np

import origamitools.misctools as misctools
import origamitools.mathtools as mathtools
from ...protocol_utils import far_ramp_fractions


class CGProtocolsMixin:
    """UC3B folding protocol management for HOOMD 4.9.1"""

    def _write_protocol_sidecar(self, filename, payload):
        """Atomically write additive protocol telemetry next to the CG movie."""
        movie_filename = getattr(self, 'movie_filename', None)
        if movie_filename:
            out_dir = os.path.dirname(movie_filename) or '.'
        else:
            out_dir = getattr(self, 'output_directory', None)
        if not out_dir:
            misctools.color_print(
                'CG TELEMETRY WRITE FAILED: no movie/output directory')
            return False

        path = os.path.join(out_dir, filename)
        temporary = path + '.tmp'
        try:
            with open(temporary, 'w') as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
            os.replace(temporary, path)
        except Exception as err:
            misctools.color_print(
                'CG TELEMETRY WRITE FAILED (%s): %s' % (filename, err))
            try:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            except OSError:
                pass
            return False
        return True

    def _write_fire_criteria_log(self):
        """Persist cumulative opt-in FIRE diagnostics once per minimize call."""
        samples = getattr(self, 'fire_criteria_log', None)
        if not samples or not getattr(self, '_fire_criteria_dirty', False):
            return
        payload = {
            'schema_version': 2,
            'semantics': {
                'fire_force_metric': (
                    'sqrt(sum(active acceleration squared)) / sqrt(active ndof)'),
                'net_force_quantiles': (
                    'outlier diagnostics; not the HOOMD FIRE force criterion'),
                'potential_energy_total': (
                    'sampled total; not FIRE per-step energy delta'),
                'angular_momentum_metric_available': False,
                'energy_delta_metric_available': False,
            },
            'samples': samples,
        }
        if self._write_protocol_sidecar('fire_criteria.json', payload):
            self._fire_criteria_dirty = False

    def _write_fire_chunk_timing_log(self):
        """Persist opt-in attribution timing without affecting default runs."""
        calls = getattr(self, 'fire_chunk_timing_log', None)
        if not calls:
            return
        timed_fields = (
            'convergence_poll_seconds',
            'debug_snapshot_seconds',
            'integrator_assignment_seconds',
            'run_upto_seconds',
            'simulation_run_seconds',
            'snapshot_seconds',
            'rmsd_seconds',
            'potential_energy_seconds',
            'component_energy_seconds',
            'output_seconds',
            'criteria_seconds',
            'pdb_export_seconds',
            'loop_seconds',
            'unclassified_seconds',
        )
        serialized_calls = []
        for call in calls:
            serialized = dict(call)
            serialized['chunks'] = [dict(chunk) for chunk in call['chunks']]
            for chunk in serialized['chunks']:
                chunk['run_upto_overhead_seconds'] = max(
                    0.0,
                    chunk['run_upto_seconds']
                    - chunk['simulation_run_seconds'])
            serialized['chunk_totals_seconds'] = {
                field: float(sum(chunk[field] for chunk in call['chunks']))
                for field in timed_fields
            }
            serialized['chunk_totals_seconds']['run_upto_overhead_seconds'] = (
                float(sum(
                    chunk['run_upto_overhead_seconds']
                    for chunk in serialized['chunks'])))
            serialized['simulation_run_calls'] = int(sum(
                chunk['simulation_run_calls']
                for chunk in serialized['chunks']))
            serialized_calls.append(serialized)
        payload = {
            'schema': 'origamisim.fire_chunk_timing/v1',
            'clock': 'time.perf_counter',
            'enabled_by': 'ORIGAMISIM_FIRE_CHUNK_TIMING=1',
            'semantics': {
                'run_upto_seconds': (
                    'time inside run_upto, including its deadline checks and '
                    'lower-level simulation.run calls'),
                'simulation_run_seconds': (
                    'time only inside HOOMD simulation.run calls; nested within '
                    'run_upto_seconds and not additive with it'),
                'run_upto_overhead_seconds': (
                    'run_upto_seconds minus nested simulation_run_seconds'),
                'integrator_assignment_seconds': (
                    'time inside _swap_to_fire before each outer chunk'),
                'component_energy_seconds': (
                    'combined dihedral and Lennard-Jones energy reads'),
                'unclassified_seconds': (
                    'nonnegative outer-loop residual after the named fields'),
                'loop_seconds': (
                    'whole outer-chunk wall time; contains all named '
                    'non-nested chunk fields'),
                'call_wall_seconds': (
                    'minimize-call wall time through stage timing; excludes '
                    'serialization and writing of this sidecar'),
            },
            'calls': serialized_calls,
        }
        self._write_protocol_sidecar('fire_chunk_timing.json', payload)

    def _record_phase1_route(
            self, *, max_extent, auto_lj_ramp, force_lj_ramp,
            simulation_steps, num_steps, dt, box_scale, buffer_distance,
            skip_dihedral_staging, skip_far_ramp, skip_elec_ramp,
            far_ramp_steps, final_force_steps, elec_ramp_frac):
        """Write the geometry-dependent phase-1 route decision and schedule."""
        needs_lj_ramp = bool(auto_lj_ramp or force_lj_ramp)
        lj_fractions = [0.001, 0.01, 0.1, 0.5, 1.0] if needs_lj_ramp else []
        ramp_dts = []
        ramp_dt = 0.000001
        for _ in lj_fractions:
            ramp_dts.append(ramp_dt)
            ramp_dt = min(ramp_dt * 5, 0.1 * float(dt))
        has_far_bonds = any(
            btype in ('p-p-soft-far', 'p-p-rigid-far', 'b-b-far')
            for btype in getattr(self, 'harmonic_bonds', {}).values())
        resolved_far_steps = (
            (6 if has_far_bonds else 1) if far_ramp_steps is None
            else int(far_ramp_steps))
        resolved_elec_frac = 0.1 if elec_ramp_frac is None else float(elec_ramp_frac)
        box = self.simulation.state.box

        schedule = {
            'protocol': 'multi_step_minimize',
            'simulation_steps': int(simulation_steps),
            'iterations': int(num_steps),
            'final_force_steps_per_call': int(final_force_steps),
            'dt': float(dt),
            'skip_dihedral_staging': bool(skip_dihedral_staging),
            'skip_far_ramp': bool(skip_far_ramp),
            'far_ramp_fractions': (
                [] if skip_far_ramp
                else [float(value) for value in
                      far_ramp_fractions(resolved_far_steps)]),
            'skip_electrostatics_ramp': bool(skip_elec_ramp),
            'electrostatics_ramp_fraction': resolved_elec_frac,
            'lj_ramp_fractions': lj_fractions,
            'lj_ramp_steps_per_call': (
                int(max(1000, 0.05 * simulation_steps))
                if needs_lj_ramp else 0),
            'lj_ramp_time_steps': ramp_dts,
        }
        encoded = json.dumps(
            schedule, sort_keys=True, separators=(',', ':')).encode('utf-8')
        payload = {
            'schema_version': 1,
            'initial_max_extent_nm': float(max_extent),
            'lj_ramp_threshold_nm': 50.0,
            'auto_lj_ramp': bool(auto_lj_ramp),
            'force_lj_ramp': bool(force_lj_ramp),
            'needs_lj_ramp': needs_lj_ramp,
            'initial_box_lengths_nm': [
                float(box.Lx), float(box.Ly), float(box.Lz)],
            'requested_box_scale': float(box_scale),
            'requested_buffer_distance_nm': float(buffer_distance),
            'schedule': schedule,
            'schedule_sha256': hashlib.sha256(encoded).hexdigest(),
        }
        self.phase1_route = payload
        self._write_protocol_sidecar('phase1_route.json', payload)
        misctools.color_print(
            'UC3B PHASE1 ROUTE: extent=%.6g auto_lj_ramp=%s '
            'force_lj_ramp=%s schedule=%s'
            % (max_extent, bool(auto_lj_ramp), bool(force_lj_ramp),
               payload['schedule_sha256']))
        return payload

    def _post_langevin_processing(self, langevin_dt=0.0001):
        """Apply optional post-Langevin processing (cycling, quench, selection)."""
        if getattr(self, 'walltime_hit', False):
            return
        if getattr(self, 'cycle_strategy', None):
            self.run_cycling_protocol(langevin_dt=langevin_dt)
        elif getattr(self, 'quench_enabled', False):
            self.fire_quench()
        if getattr(self, 'walltime_hit', False):
            return
        if getattr(self, 'select_frames', 0) > 0:
            # Ensure a short terminal leg has at least one selectable frame,
            # and include a cycling/quench state restored at the same timestep.
            self.write_movie_endpoint(force=True)
            self.select_best_frame(self.movie_filename, self.select_frames)
            if getattr(self, 'walltime_hit', False):
                return
            # Selection restores a snapshot without advancing time; persist it
            # before update_export_PDB() reads the trajectory back.
            self.write_movie_endpoint(force=True)
        elif (getattr(self, 'cycle_strategy', None)
              or getattr(self, 'quench_enabled', False)):
            self.write_movie_endpoint(force=True)

    def minimize(self, time_step=0.001, nve_steps=1e6,
                 box_scale=2.0, buffer_distance=10.0,
                 include_crossover=True, pdb_save_steps=1e5):
        '''
        Minimization routine
        '''
        if self.walltime_hit:
            return

        stage_call_index = len(getattr(self, 'fire_minimize_log', []))
        stage_started = misctools.stage_start()
        stage_status = 'ok'
        timing_enabled = os.environ.get(
            'ORIGAMISIM_FIRE_CHUNK_TIMING', '') == '1'
        call_timing = None
        call_timing_started = None
        if timing_enabled:
            if not hasattr(self, 'fire_chunk_timing_log'):
                self.fire_chunk_timing_log = []
            call_timing_started = time.perf_counter()
            call_timing = {
                'call_index': int(stage_call_index),
                'requested_steps': int(nve_steps),
                'include_crossover': bool(include_crossover),
                'partition_seconds': 0.0,
                'setup_seconds': 0.0,
                'terminal_convergence_poll_seconds': 0.0,
                'chunks': [],
            }
            self.fire_chunk_timing_log.append(call_timing)

        # Simulation times
        operation_started = time.perf_counter() if timing_enabled else None
        simulation_times = self.partition_simulation_times(int(nve_steps), self.unit_steps)
        if timing_enabled:
            call_timing['partition_seconds'] = (
                time.perf_counter() - operation_started)

        # Set the minimizer (creates new FIRE, attaches forces, sets as integrator)
        operation_started = time.perf_counter() if timing_enabled else None
        self.set_nve_simulation_settings(time_step=time_step, include_crossover=include_crossover)

        # v4: reset FIRE only if already attached (i.e., _cpp_obj exists from prior run)
        if self.mode_minimize_fire._cpp_obj is not None:
            self.mode_minimize_fire.reset()
        # A new force-field stage must not inherit linear or angular momentum
        # accumulated by the preceding FIRE run. FIRE.reset() resets the
        # controller parameters, but not particle velocities.
        self.zero_velocities()
        if timing_enabled:
            call_timing['setup_seconds'] = (
                time.perf_counter() - operation_started)

        # RMSD convergence is local to this force-field stage. Carrying a low
        # value from the previous call can make a newly enabled/ramped stage
        # return before executing its first integration step.
        self.rmsd = mathtools.INFINITY

        # Store the energies
        self.minimize_energies = []
        self.minimize_numsteps = []

        # PDB step counter
        final_pdb_save_step = 0

        # Total step counter
        total_steps = 0
        converged_reason = None
        final_progress_rmsd = None
        engine_fire_converged_at_exit = None
        historical_rmsd_threshold = getattr(
            self, 'historical_rmsd_exit_nm', None)
        chunk_number = 0
        if not hasattr(self, 'fire_criteria_log'):
            self.fire_criteria_log = []
        if not hasattr(self, '_fire_criteria_dirty'):
            self._fire_criteria_dirty = False
        criteria_period = int(getattr(self, 'fire_criteria_period', 0) or 0)
        current_chunk_timing = None
        current_chunk_started = None

        def finish_chunk_timing(status):
            nonlocal current_chunk_timing, current_chunk_started
            if current_chunk_timing is None:
                return
            current_chunk_timing['status'] = status
            current_chunk_timing['loop_seconds'] = (
                time.perf_counter() - current_chunk_started)
            named_seconds = sum(
                current_chunk_timing[field]
                for field in (
                    'convergence_poll_seconds',
                    'debug_snapshot_seconds',
                    'integrator_assignment_seconds',
                    'run_upto_seconds',
                    'snapshot_seconds',
                    'rmsd_seconds',
                    'potential_energy_seconds',
                    'component_energy_seconds',
                    'output_seconds',
                    'criteria_seconds',
                    'pdb_export_seconds',
                )
            )
            current_chunk_timing['unclassified_seconds'] = max(
                0.0, current_chunk_timing['loop_seconds'] - named_seconds)
            current_chunk_timing = None
            current_chunk_started = None

        try:
            for chunk_steps in simulation_times:
                # Bail out cleanly if a prior run_upto tripped HOOMD_WALLTIME_STOP.
                # Subsequent run_upto calls are already no-ops, but skipping the
                # snapshot + RMSD + logging work here shortens the unwind.
                if self.walltime_hit:
                    break
                # The H710 default uses only HOOMD's FIRE conjunction. A7 can
                # explicitly restore H297's legacy displacement disjunct for
                # a causal historical control. The displacement is the prior
                # chunk's legacy progress metric, not a fitted structural RMSD.
                loop_started = time.perf_counter() if timing_enabled else None
                poll_started = time.perf_counter() if timing_enabled else None
                fire_converged = bool(self.mode_minimize_fire.converged)
                rmsd_converged = (
                    historical_rmsd_threshold is not None
                    and self.rmsd <= historical_rmsd_threshold)
                poll_seconds = (
                    time.perf_counter() - poll_started
                    if timing_enabled else 0.0)
                if fire_converged or rmsd_converged:
                    if timing_enabled:
                        call_timing['terminal_convergence_poll_seconds'] += (
                            poll_seconds)
                    why = 'FIRE' if fire_converged else 'historical_rmsd'
                    if rmsd_converged and not fire_converged:
                        detail = '%s %.6g <= %.6g nm' % (
                            why, self.rmsd, historical_rmsd_threshold)
                    else:
                        detail = why
                    misctools.color_print(
                        'UC3B STEP: MINIMIZE CONVERGED (%s)' % detail)

                    # Reset rmsd
                    final_progress_rmsd = float(self.rmsd)
                    engine_fire_converged_at_exit = fire_converged
                    self.rmsd = mathtools.INFINITY
                    converged_reason = why
                    break

                if timing_enabled:
                    current_chunk_started = loop_started
                    current_chunk_timing = {
                        'chunk_index': len(call_timing['chunks']),
                        'requested_steps': int(chunk_steps),
                        'executed_steps': 0,
                        'convergence_poll_seconds': poll_seconds,
                        'debug_snapshot_seconds': 0.0,
                        'integrator_assignment_seconds': 0.0,
                        'run_upto_seconds': 0.0,
                        'simulation_run_seconds': 0.0,
                        'simulation_run_calls': 0,
                        'snapshot_seconds': 0.0,
                        'rmsd_seconds': 0.0,
                        'potential_energy_seconds': 0.0,
                        'component_energy_seconds': 0.0,
                        'output_seconds': 0.0,
                        'criteria_seconds': 0.0,
                        'pdb_export_seconds': 0.0,
                        'loop_seconds': 0.0,
                        'unclassified_seconds': 0.0,
                    }
                    call_timing['chunks'].append(current_chunk_timing)

                # Debug: print box and particle range before run
                if not hasattr(self, '_cg_run_count'):
                    self._cg_run_count = 0
                self._cg_run_count += 1
                if self._cg_run_count <= 3:
                    operation_started = (
                        time.perf_counter() if timing_enabled else None)
                    import numpy as np
                    box = self.simulation.state.box
                    snap = self.simulation.state.get_snapshot()
                    pos = np.array(snap.particles.position[:snap.particles.N])
                    pmin, pmax = pos.min(axis=0), pos.max(axis=0)
                    n_oob = ((np.abs(pos[:,0]) > box.Lx/2) | (np.abs(pos[:,1]) > box.Ly/2) | (np.abs(pos[:,2]) > box.Lz/2)).sum()
                    misctools.color_print('PRE-RUN #%d: box=%.1f,%.1f,%.1f pos=[%.1f..%.1f, %.1f..%.1f, %.1f..%.1f] oob=%d N=%d' %
                                          (self._cg_run_count, box.Lx, box.Ly, box.Lz, pmin[0], pmax[0], pmin[1], pmax[1], pmin[2], pmax[2], n_oob, snap.particles.N))
                    if timing_enabled:
                        current_chunk_timing['debug_snapshot_seconds'] += (
                            time.perf_counter() - operation_started)

                previous_chunk_timing = getattr(
                    self, '_active_fire_chunk_timing', None)
                if timing_enabled:
                    self._active_fire_chunk_timing = current_chunk_timing
                try:
                    self.folding_protocol_run_upto(
                        nve_steps=chunk_steps,
                        include_crossover=include_crossover)
                finally:
                    if timing_enabled:
                        self._active_fire_chunk_timing = previous_chunk_timing
                if self.walltime_hit:
                    finish_chunk_timing('walltime')
                    break

                # Calculate RMSD
                operation_started = time.perf_counter() if timing_enabled else None
                self.take_snapshot()
                if timing_enabled:
                    current_chunk_timing['snapshot_seconds'] += (
                        time.perf_counter() - operation_started)
                operation_started = time.perf_counter() if timing_enabled else None
                self.calculate_rmsd()
                final_progress_rmsd = float(self.rmsd)
                if timing_enabled:
                    current_chunk_timing['rmsd_seconds'] += (
                        time.perf_counter() - operation_started)

                # Print RMSD
                operation_started = time.perf_counter() if timing_enabled else None
                misctools.color_print(
                    f'\u2193 RMSD: {self.rmsd:>6.3f} nm',
                    background_color='on_blue', end=' ')
                if timing_enabled:
                    current_chunk_timing['output_seconds'] += (
                        time.perf_counter() - operation_started)

                # Update total steps
                total_steps += chunk_steps
                if timing_enabled:
                    current_chunk_timing['executed_steps'] = int(chunk_steps)

                # Get energy
                operation_started = time.perf_counter() if timing_enabled else None
                potential_energy = self._get_potential_energy()
                if timing_enabled:
                    current_chunk_timing['potential_energy_seconds'] += (
                        time.perf_counter() - operation_started)

                operation_started = time.perf_counter() if timing_enabled else None
                misctools.color_print('\u2211 ENERGY: %e' % potential_energy, end=' ')
                if timing_enabled:
                    current_chunk_timing['output_seconds'] += (
                        time.perf_counter() - operation_started)

                # Get dihedral energy
                operation_started = time.perf_counter() if timing_enabled else None
                dihedral_energy = self.get_dihedral_energy()
                if timing_enabled:
                    current_chunk_timing['component_energy_seconds'] += (
                        time.perf_counter() - operation_started)

                operation_started = time.perf_counter() if timing_enabled else None
                misctools.color_print(
                    'DIHEDRAL ENERGY: %e' % dihedral_energy,
                    background_color='on_blue', end=' ')
                if timing_enabled:
                    current_chunk_timing['output_seconds'] += (
                        time.perf_counter() - operation_started)

                # Get LJ Energy
                operation_started = time.perf_counter() if timing_enabled else None
                lj_energy = self.get_lj_energy()
                if timing_enabled:
                    current_chunk_timing['component_energy_seconds'] += (
                        time.perf_counter() - operation_started)

                operation_started = time.perf_counter() if timing_enabled else None
                misctools.color_print('LJ ENERGY: %e' % lj_energy, 'yellow', None)

                # Append number of energy and number of steps to the list
                self.minimize_energies.append(potential_energy)
                self.minimize_numsteps.append(chunk_steps)
                if timing_enabled:
                    current_chunk_timing['output_seconds'] += (
                        time.perf_counter() - operation_started)

                # Convergence-criterion telemetry. Off unless asked for: it
                # costs a per-particle force read, and so a device sync, on
                # every sampled chunk.
                chunk_number += 1
                if criteria_period and chunk_number % criteria_period == 0:
                    operation_started = (
                        time.perf_counter() if timing_enabled else None)
                    self._record_fire_criteria(
                        stage_call_index, total_steps, potential_energy)
                    if timing_enabled:
                        current_chunk_timing['criteria_seconds'] += (
                            time.perf_counter() - operation_started)

                # Update and export PDB
                if total_steps >= final_pdb_save_step+pdb_save_steps:
                    operation_started = (
                        time.perf_counter() if timing_enabled else None)
                    self.update_export_PDB()
                    if timing_enabled:
                        current_chunk_timing['pdb_export_seconds'] += (
                            time.perf_counter() - operation_started)

                    # Update final PDB save step
                    final_pdb_save_step = total_steps

                finish_chunk_timing('ok')

            # Record FIRE steps-to-convergence for this minimize() call
            self._last_fire_progress_rmsd_nm = final_progress_rmsd
            self._last_fire_engine_converged_at_exit = (
                engine_fire_converged_at_exit)
            self._last_fire_historical_rmsd_threshold_nm = (
                historical_rmsd_threshold)
            self._log_fire_minimize(total_steps, converged_reason)
            self._write_fire_criteria_log()

        except RuntimeError as err:
            # Catch error
            stage_status = 'runtime_error'
            finish_chunk_timing('runtime_error')
            self.catch_sim_error(err)
        finally:
            if self.walltime_hit:
                stage_status = 'walltime'
            misctools.stage_end(
                'cg_fire',
                stage_started,
                requested_steps=int(nve_steps),
                executed_steps=int(total_steps),
                call_index=stage_call_index,
                include_crossover=bool(include_crossover),
                status=stage_status)
            if timing_enabled:
                call_timing['executed_steps'] = int(total_steps)
                call_timing['converged_reason'] = converged_reason
                call_timing['status'] = stage_status
                call_timing['call_wall_seconds'] = (
                    time.perf_counter() - call_timing_started)
                self._write_fire_chunk_timing_log()

    def _record_fire_criteria(self, call_index, total_steps,
                              potential_energy):
        """Record FIRE force convergence and outlier diagnostics per chunk.

        FIRE reports a single ``converged`` boolean, so a call that runs to its
        ceiling says nothing about *why*. This reproduces the engine's
        translational force scalar and samples the force distribution. The
        sidecar explicitly marks the per-step energy-delta and angular metrics
        unavailable; the aggregate ``converged`` field remains authoritative
        for their conjunction.
        """
        if getattr(self, '_fire_criteria_disabled', False):
            return
        try:
            diagnostics = self._fire_force_diagnostics()
        except Exception as err:
            # Instrumentation must never change the scientific trajectory.
            # Disable subsequent samples so an unsupported MPI layout or a
            # device-side read failure produces one warning, not one per chunk.
            self._fire_criteria_disabled = True
            misctools.color_print(
                'FIRE CRITERIA TELEMETRY DISABLED: %s' % err)
            return
        magnitudes = np.asarray(
            diagnostics['net_force_magnitudes'], dtype=float)
        acceleration_magnitudes = np.asarray(
            diagnostics['acceleration_magnitudes'], dtype=float)
        force_tol = float(getattr(
            self.mode_minimize_fire, 'force_tol',
            getattr(self, 'fire_ftol', 1e-2)))
        fire_force_metric = float(diagnostics['fire_force_metric'])
        max_force = float(magnitudes.max()) if magnitudes.size else 0.0
        particle_count = int(diagnostics['active_particle_count'])
        record = {
            'call_index': int(call_index),
            'steps': int(total_steps),
            'active_particle_count': particle_count,
            'dimensions': int(diagnostics['dimensions']),
            'potential_energy_total': float(potential_energy),
            'potential_energy_per_particle': (
                float(potential_energy) / particle_count
                if particle_count else None),
            'force_tol': force_tol,
            'fire_force_metric': fire_force_metric,
            'fire_force_criterion_met': bool(fire_force_metric < force_tol),
            'max_net_force': max_force,
            'max_acceleration': (
                float(acceleration_magnitudes.max())
                if acceleration_magnitudes.size else 0.0),
            'converged': bool(self.mode_minimize_fire.converged),
        }
        for quantile in (0.5, 0.99, 0.999):
            key = 'net_force_p%s' % (
                '%g' % (quantile * 100)).replace('.', '')
            record[key] = (float(np.quantile(magnitudes, quantile))
                           if magnitudes.size else 0.0)
        self.fire_criteria_log.append(record)
        self._fire_criteria_dirty = True

    def _log_fire_minimize(self, total_steps, converged_reason):
        '''
        Record FIRE steps-to-convergence for one minimize() call and write a
        cumulative sidecar JSON next to the trajectory GSD. Purely additive
        instrumentation; never raises into the simulation.
        '''
        if not hasattr(self, 'fire_minimize_log'):
            self.fire_minimize_log = []

        self.fire_minimize_log.append({
            'call_index': len(self.fire_minimize_log),
            'steps':      int(total_steps),
            'converged':  converged_reason is not None,
            'reason':     converged_reason,
            'engine_fire_converged_at_exit': getattr(
                self, '_last_fire_engine_converged_at_exit', None),
            'historical_rmsd_exit_threshold_nm': getattr(
                self, '_last_fire_historical_rmsd_threshold_nm', None),
            'final_progress_rmsd_nm': getattr(
                self, '_last_fire_progress_rmsd_nm', None),
            'final_potential_energy_total': (
                float(self.minimize_energies[-1])
                if self.minimize_energies else None),
        })

        try:
            out_dir = os.path.dirname(self.movie_filename)
            payload = {
                'fire_minimize_calls': self.fire_minimize_log,
                'total_fire_steps':    sum(c['steps'] for c in self.fire_minimize_log),
            }
            with open(os.path.join(out_dir, 'fire_steps.json'), 'w') as fh:
                json.dump(payload, fh, indent=2)
        except Exception as err:
            misctools.color_print('FIRE STEP LOG WRITE FAILED: %s' % err)

    def short_protocol(self, box_scale=1.2, buffer_distance=10.0,
                       simulation_steps=1e5, final_steps=1e7, dt=0.001, langevin_dt=None):
        '''
        Simple folding protocol
        '''
        # Honor --cglangevindt here too: designs with no dsDNA skips/inserts are
        # silently routed to this protocol (origamisim.py:516), so leaving it
        # hardcoded makes the flag a no-op for them.
        lgv_dt = langevin_dt if langevin_dt is not None else 0.0001

        misctools.color_print('UC3B SHORT PROTOCOL')

        self.determine_dimensions()
        max_extent = max(self.current_Lmax) if hasattr(self, 'current_Lmax') else 0
        needs_lj_ramp = max_extent > 50.0
        if needs_lj_ramp:
            # Large system: LJ was deferred in origamisim.py. Create it now
            # with low epsilon to prevent particle explosion from overlaps.
            misctools.color_print('UC3B LJ INIT (extent=%.1f nm)' % max_extent)
            self.set_lj_potentials()
            self.scale_all_lj(0.001)
            self.zero_velocities()
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
            self.clamp_particles_to_box(margin=2.0)
        else:
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
            self.clamp_particles_to_box(margin=2.0)

        # Disable far potentials
        self.disable_far_potentials()

        if needs_lj_ramp:
            ramp_dt = 0.000001
            for frac in [0.001, 0.01, 0.1, 0.5, 1.0]:
                misctools.color_print('UC3B LJ RAMP: fraction=%.4f dt=%.1e' % (frac, ramp_dt))
                self.scale_all_lj(frac)
                self.zero_velocities()
                self.clamp_particles_to_box(margin=2.0)
                self.minimize(time_step=ramp_dt, nve_steps=max(1000, 0.05*simulation_steps),
                              include_crossover=True)
                ramp_dt = min(ramp_dt * 5, 0.1*dt)

            # Topology relaxation
            misctools.color_print('UC3B TOPOLOGY RELAXATION')
            self.scale_all_lj(0.0001)
            self.zero_velocities()
            self.minimize(time_step=0.0001, nve_steps=0.5*simulation_steps, include_crossover=True)
            for frac in [0.001, 0.01, 0.1, 0.5, 1.0]:
                misctools.color_print('UC3B TOPO RE-RAMP: %.4f' % frac)
                self.scale_all_lj(frac)
                self.zero_velocities()
                self.clamp_particles_to_box(margin=2.0)
                self.minimize(time_step=0.0001, nve_steps=0.1*simulation_steps, include_crossover=True)

        # Turn on electrostatics repulsion
        misctools.color_print('UC3B ELECTROSTATICS REPULSION ON')
        self.ramp_up_electrostatics(simulation_steps=0.1*simulation_steps, dt=0.1*dt)
        self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

        # Write PDB output
        self.update_export_PDB()

        try:
            # Enable far potentials
            misctools.color_print('UC3B FAR POTENTIALS ON')
            self.clamp_particles_to_box(margin=2.0)
            self.zero_velocities()
            # Ramp up far potentials gradually to prevent particle escape.
            # Far bonds connect particles across former rigid body boundaries that may
            # be tens of nm from equilibrium — even small k produces large forces.
            # Clamp between each step to catch particles drifting past periodic boundaries.
            ramp = [0.0001, 0.001, 0.01, 0.1, 0.5, 1.0]
            ramp_dt = [0.000001, 0.00001, 0.0001, 0.0001, 0.0001, 0.0001]
            for frac, step_dt in zip(ramp, ramp_dt):
                self.scale_far_potentials(frac)
                self.clamp_particles_to_box(margin=2.0)
                self.zero_velocities()
                self.minimize(time_step=step_dt, nve_steps=max(1000, 0.05*simulation_steps),
                              include_crossover=True)
            self.minimize(time_step=min(dt, 0.005), nve_steps=0.1*simulation_steps, include_crossover=True)
            self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

            # Finally go for a longer run
            if final_steps > 0:
                misctools.color_print('UC3B FINAL LONG STEP')
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
                self.clamp_particles_to_box(margin=2.0)
                if hasattr(self, 'langevin_movie_filename') and self.langevin_movie_filename:
                    self.switch_movie_gsd(self.langevin_movie_filename)

                if getattr(self, 'anneal_schedule', None):
                    self.run_annealing_langevin(total_steps=final_steps, kT_start=self.kT_langevin,
                                                kT_end=self.anneal_tmin, schedule=self.anneal_schedule,
                                                time_step=lgv_dt, include_crossover=True,
                                                monitor=True)
                else:
                    self.set_langevin_simulation_settings(time_step=lgv_dt, kT=self.kT_langevin, include_crossover=True)
                    self.folding_protocol_run_upto(langevin_steps=final_steps,
                                                   include_crossover=True,
                                                   monitor=True)

                self._post_langevin_processing(lgv_dt)

                # Write PDB output
                self.update_export_PDB()

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)

    def single_step_protocol(self, box_scale=1.2, buffer_distance=10.0, num_steps=3,
                             simulation_steps=1e5, final_steps=1e7, dt=0.001, langevin_dt=None):
        '''
        Simple folding protocol
        '''
        # Honor --cglangevindt here too: designs with no dsDNA skips/inserts are
        # silently routed to this protocol (origamisim.py:516), so leaving it
        # hardcoded makes the flag a no-op for them.
        lgv_dt = langevin_dt if langevin_dt is not None else 0.0001

        misctools.color_print('UC3B SINGLE-STEP PROTOCOL')

        self.determine_dimensions()
        max_extent = max(self.current_Lmax) if hasattr(self, 'current_Lmax') else 0
        needs_lj_ramp = max_extent > 50.0
        if needs_lj_ramp:
            misctools.color_print('UC3B LJ INIT (extent=%.1f nm)' % max_extent)
            self.set_lj_potentials()
            self.scale_all_lj(0.001)
            self.zero_velocities()
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
            self.clamp_particles_to_box(margin=2.0)
        else:
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

        # Disable far potentials
        self.disable_far_potentials()

        # Disable near backbone dihedrals
        self.disable_near_backbone_dihedrals()

        if needs_lj_ramp:
            ramp_dt = 0.000001
            for frac in [0.001, 0.01, 0.1, 0.5, 1.0]:
                misctools.color_print('UC3B LJ RAMP: fraction=%.4f dt=%.1e' % (frac, ramp_dt))
                self.scale_all_lj(frac)
                self.zero_velocities()
                self.clamp_particles_to_box(margin=2.0)
                self.minimize(time_step=ramp_dt, nve_steps=max(1000, 0.05*simulation_steps),
                              include_crossover=True)
                ramp_dt = min(ramp_dt * 5, 0.1*dt)

            # Topology relaxation
            misctools.color_print('UC3B TOPOLOGY RELAXATION')
            self.scale_all_lj(0.0001)
            self.zero_velocities()
            self.minimize(time_step=0.0001, nve_steps=0.5*simulation_steps, include_crossover=True)
            for frac in [0.001, 0.01, 0.1, 0.5, 1.0]:
                misctools.color_print('UC3B TOPO RE-RAMP: %.4f' % frac)
                self.scale_all_lj(frac)
                self.zero_velocities()
                self.clamp_particles_to_box(margin=2.0)
                self.minimize(time_step=0.0001, nve_steps=0.1*simulation_steps, include_crossover=True)

        # Turn on electrostatics repulsion
        misctools.color_print('UC3B ELECTROSTATICS REPULSION ON')
        self.ramp_up_electrostatics(simulation_steps=0.1*simulation_steps, dt=0.1*dt)
        self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

        # Write PDB output
        self.update_export_PDB()

        try:
            for i in range(num_steps):
                if self.walltime_hit:
                    break
                # Enable near backbone dihedrals
                misctools.color_print('UC3B STEP %2d: DIHEDRALS ON-CROSSOVERS ON' % (i+1))
                self.enable_near_backbone_dihedrals()

                self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

                # Write PDB output
                self.update_export_PDB()

            # Enable far potentials
            misctools.color_print('UC3B FAR POTENTIALS ON')
            self.clamp_particles_to_box(margin=2.0)
            self.zero_velocities()
            # Ramp up far potentials gradually to prevent particle escape.
            # Far bonds connect particles across former rigid body boundaries that may
            # be tens of nm from equilibrium — even small k produces large forces.
            # Clamp between each step to catch particles drifting past periodic boundaries.
            ramp = [0.0001, 0.001, 0.01, 0.1, 0.5, 1.0]
            ramp_dt = [0.000001, 0.00001, 0.0001, 0.0001, 0.0001, 0.0001]
            for frac, step_dt in zip(ramp, ramp_dt):
                self.scale_far_potentials(frac)
                self.clamp_particles_to_box(margin=2.0)
                self.zero_velocities()
                self.minimize(time_step=step_dt, nve_steps=max(1000, 0.05*simulation_steps),
                              include_crossover=True)
            self.minimize(time_step=min(dt, 0.005), nve_steps=0.1*simulation_steps, include_crossover=True)
            self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

            # Finally go for a longer run
            if final_steps > 0:
                misctools.color_print('UC3B FINAL LONG STEP')
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
                self.clamp_particles_to_box(margin=2.0)
                if hasattr(self, 'langevin_movie_filename') and self.langevin_movie_filename:
                    self.switch_movie_gsd(self.langevin_movie_filename)

                if getattr(self, 'anneal_schedule', None):
                    self.run_annealing_langevin(total_steps=final_steps, kT_start=self.kT_langevin,
                                                kT_end=self.anneal_tmin, schedule=self.anneal_schedule,
                                                time_step=lgv_dt, include_crossover=True,
                                                monitor=True)
                else:
                    self.set_langevin_simulation_settings(time_step=lgv_dt, kT=self.kT_langevin, include_crossover=True)
                    self.folding_protocol_run_upto(langevin_steps=final_steps,
                                                   include_crossover=True,
                                                   monitor=True)

                self._post_langevin_processing(lgv_dt)

                # Write PDB output
                self.update_export_PDB()

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)

    def multi_step_minimize_protocol(self, box_scale=1.2, buffer_distance=10.0, num_steps=3,
                                     simulation_steps=1e6, final_steps=1e6, dt=0.001,
                                     langevin_dt=None,
                                     skip_dihedral_staging=False, skip_far_ramp=False,
                                     skip_elec_ramp=False, far_ramp_steps=None,
                                     split_far_ramp=False,
                                     final_force_steps=None, elec_ramp_frac=None,
                                     force_lj_ramp=False):
        '''
        Primary UC3B protocol: staged FIRE minimization followed by Langevin.

        Each potential/topology state is relaxed to a local energy minimum with
        FIRE.  An optional terminal Langevin leg then samples the fully enabled
        model.  This clean separation between deterministic Phase 1 relaxation
        and Phase 2 dynamics makes the protocol simpler to interpret and tune,
        so it is the primary approach.

        Args:
            skip_dihedral_staging: Skip 3-sub-phase dihedral cycling; enable all from start
            skip_far_ramp: Enable far potentials from the start (no disable/ramp cycle)
            skip_elec_ramp: Skip electrostatics ramp; enable at full strength immediately
            far_ramp_steps: Number of far potential ramp steps. None uses six
                steps when the model has far bonds and one step otherwise.
            split_far_ramp: Relax far bonds through the full schedule before
                introducing far angles and dihedrals through the same schedule.
            elec_ramp_frac: Electrostatics ramp fraction of simulation_steps (default: 0.1)
            force_lj_ramp: Run the conservative large-system LJ ramp even when
                the automatic extent threshold does not request it.
        '''

        # Resolve the Langevin dt once, mirroring multi_step_simulate_protocol.
        # None means "keep the historical 0.0001", so unset behaviour is unchanged.
        lgv_dt = langevin_dt if langevin_dt is not None else 0.0001
        resolved_final_force_steps = (
            int(simulation_steps) if final_force_steps is None
            else int(final_force_steps))
        if resolved_final_force_steps <= 0:
            raise ValueError('final_force_steps must be positive')

        def minimize_with_box_policy(**kwargs):
            """Keep nested FIRE chunks on the caller's requested box policy."""
            return self.minimize(
                box_scale=box_scale,
                buffer_distance=buffer_distance,
                **kwargs)

        misctools.color_print('UC3B MULTI STEP MINIMIZE PROTOCOL')

        # For designs with large rigid bodies (from degraded RB output),
        # particles may overlap heavily. Scale LJ to near-zero first,
        # then ramp up to prevent particle explosion on first FIRE step.
        self.determine_dimensions()
        max_extent = max(self.current_Lmax) if hasattr(self, 'current_Lmax') else 0
        auto_lj_ramp = max_extent > 50.0
        needs_lj_ramp = bool(auto_lj_ramp or force_lj_ramp)
        self._record_phase1_route(
            max_extent=max_extent,
            auto_lj_ramp=auto_lj_ramp,
            force_lj_ramp=force_lj_ramp,
            simulation_steps=simulation_steps,
            num_steps=num_steps,
            dt=dt,
            box_scale=box_scale,
            buffer_distance=buffer_distance,
            skip_dihedral_staging=skip_dihedral_staging,
            skip_far_ramp=skip_far_ramp,
            skip_elec_ramp=skip_elec_ramp,
            far_ramp_steps=far_ramp_steps,
            final_force_steps=resolved_final_force_steps,
            elec_ramp_frac=elec_ramp_frac)
        if needs_lj_ramp:
            # Large system: LJ was deferred in origamisim.py. Create it now
            # with low epsilon to prevent particle explosion from overlaps.
            misctools.color_print('UC3B LJ INIT (extent=%.1f nm)' % max_extent)
            if auto_lj_ramp or getattr(self, '_lj_deferred', False):
                self.set_lj_potentials()
                self._lj_deferred = False
            self.scale_all_lj(0.001)
            self.zero_velocities()
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
            self.clamp_particles_to_box(margin=2.0)
        else:
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
            self.clamp_particles_to_box(margin=2.0)

        # Disable far potentials (unless skipping far ramp)
        if not skip_far_ramp:
            self.disable_far_potentials()
        else:
            self.enable_far_potentials()

        # Disable near backbone dihedrals (unless skipping dihedral staging)
        if not skip_dihedral_staging:
            self.disable_near_backbone_dihedrals()

        if needs_lj_ramp:
            # Gradually ramp LJ from low epsilon. Must use very small dt
            # to prevent FIRE from launching bonded particles to infinity
            # (k=1000 harmonic bonds create enormous forces on overlapping atoms).
            ramp_dt = 0.000001  # 1000x smaller than normal UC3B dt
            for frac in [0.001, 0.01, 0.1, 0.5, 1.0]:
                misctools.color_print('UC3B LJ RAMP: fraction=%.4f dt=%.1e' % (frac, ramp_dt))
                self.scale_all_lj(frac)
                self.zero_velocities()
                self.clamp_particles_to_box(margin=2.0)
                minimize_with_box_policy(
                    time_step=ramp_dt,
                    nve_steps=max(1000, 0.05*simulation_steps),
                    include_crossover=True)
                ramp_dt = min(ramp_dt * 5, 0.1*dt)  # gradually increase dt

        # Turn on electrostatics repulsion
        misctools.color_print('UC3B ELECTROSTATICS REPULSION ON')
        _elec_frac = elec_ramp_frac if elec_ramp_frac is not None else 0.1
        if skip_elec_ramp:
            misctools.color_print('UC3B ELECTROSTATICS: skip ramp (full strength)')
            self.enable_electrostatics_full()
        else:
            self.ramp_up_electrostatics(
                simulation_steps=_elec_frac*simulation_steps,
                dt=0.1*dt,
                box_scale=box_scale,
                buffer_distance=buffer_distance)
        minimize_with_box_policy(
            time_step=dt,
            nve_steps=simulation_steps,
            include_crossover=True)

        # Write PDB output
        self.update_export_PDB()

        def ramp_far_potentials():
            """Bring every far table to full strength, preserving its schedule."""
            has_far_bonds = any(
                btype in ('p-p-soft-far', 'p-p-rigid-far', 'b-b-far')
                for btype in getattr(self, 'harmonic_bonds', {}).values())
            ramp_count = (
                (6 if has_far_bonds else 1) if far_ramp_steps is None
                else int(far_ramp_steps))
            fractions = far_ramp_fractions(ramp_count)

            def run_ramp(label, scaler):
                for ramp_index, fraction in enumerate(fractions, start=1):
                    if self.walltime_hit:
                        return
                    step_dt = (
                        dt if (ramp_count > 1 and fraction <= 0.01)
                        else 0.1 * dt)
                    misctools.color_print(
                        'UC3B FAR %s RAMP %d/%d: %.6g'
                        % (label, ramp_index, ramp_count, fraction))
                    scaler(fraction)
                    minimize_with_box_policy(
                        time_step=step_dt,
                        nve_steps=0.1*simulation_steps,
                        include_crossover=True)

            if split_far_ramp:
                run_ramp('BOND', self.scale_far_bond_potentials)
                if self.walltime_hit:
                    return
                run_ramp('DIRECTIONAL', self.scale_far_directional_potentials)
            else:
                run_ramp('POTENTIAL', self.scale_far_potentials)
            if self.walltime_hit:
                return
            minimize_with_box_policy(
                time_step=dt,
                nve_steps=resolved_final_force_steps,
                include_crossover=True)

        try:
            for i in range(num_steps):
                if self.walltime_hit:
                    break

                if skip_dihedral_staging:
                    # Single minimize with everything ON
                    misctools.color_print('UC3B STEP %2d: ALL ON (staging skipped)' % (i+1))
                    minimize_with_box_policy(
                        time_step=dt,
                        nve_steps=simulation_steps,
                        include_crossover=True)
                    misctools.color_print('LJ ENERGY: %e' % (self.get_lj_energy()))
                else:
                    # 1. Disable near backbone dihedrals
                    misctools.color_print('UC3B STEP %2d: DIHEDRALS OFF - CROSSOVERS ON' % (i+1))
                    self.disable_near_backbone_dihedrals()

                    minimize_with_box_policy(
                        time_step=dt,
                        nve_steps=simulation_steps,
                        include_crossover=True)
                    misctools.color_print('LJ ENERGY: %e' % (self.get_lj_energy()))

                    # 2. Enable near backbone dihedrals
                    misctools.color_print('UC3B STEP %2d: DIHEDRALS ON - CROSSOVERS OFF' % (i+1))
                    self.enable_near_backbone_dihedrals()

                    minimize_with_box_policy(
                        time_step=dt,
                        nve_steps=simulation_steps,
                        include_crossover=False)
                    misctools.color_print('LJ ENERGY: %e' % (self.get_lj_energy()))

                    # 3. Include all particles
                    misctools.color_print('UC3B STEP %2d: DIHEDRALS ON - CROSSOVERS ON' % (i+1))

                    minimize_with_box_policy(
                        time_step=dt,
                        nve_steps=simulation_steps,
                        include_crossover=True)
                    misctools.color_print('LJ ENERGY: %e' % (self.get_lj_energy()))

                if not skip_far_ramp:
                    # 4. Enable far potentials
                    ramp_far_potentials()

            # ``num_steps=0`` means no repeated staging iterations, not a
            # terminal production model with dihedrals/far interactions left
            # disabled. Restore every table before the final FIRE/Langevin leg.
            if num_steps == 0 and not self.walltime_hit:
                if not skip_dihedral_staging:
                    self.enable_near_backbone_dihedrals()
                if not skip_far_ramp:
                    ramp_far_potentials()

            misctools.color_print('LJ ENERGY: %e' % (self.get_lj_energy()))
            minimize_with_box_policy(
                time_step=dt,
                nve_steps=resolved_final_force_steps,
                include_crossover=True)

            # Write PDB output
            self.update_export_PDB()

            # Finally go for a longer run
            if final_steps > 0:
                misctools.color_print('UC3B FINAL LONG STEP')
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
                self.clamp_particles_to_box(margin=2.0)
                if hasattr(self, 'langevin_movie_filename') and self.langevin_movie_filename:
                    self.switch_movie_gsd(self.langevin_movie_filename)

                if getattr(self, 'anneal_schedule', None):
                    self.run_annealing_langevin(total_steps=final_steps, kT_start=self.kT_langevin,
                                                kT_end=self.anneal_tmin, schedule=self.anneal_schedule,
                                                time_step=lgv_dt, include_crossover=True,
                                                monitor=True)
                else:
                    self.set_langevin_simulation_settings(time_step=lgv_dt, kT=self.kT_langevin, include_crossover=True)
                    self.folding_protocol_run_upto(langevin_steps=final_steps,
                                                   include_crossover=True,
                                                   monitor=True)

                self._post_langevin_processing(lgv_dt)

                # Write PDB output
                self.update_export_PDB()

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)

    def fast_minimize_protocol(self, box_scale=1.2, buffer_distance=10.0,
                               simulation_steps=1e6, final_steps=0, dt=0.001, langevin_dt=None):
        '''
        Fast single-pass FIRE minimize: all potentials enabled, no staging.

        Skips dihedral staging, far potential ramp, and electrostatics ramp.
        Just enables everything and runs FIRE once. For testing whether the
        full protocol structure is necessary or just overhead.
        '''
        # Honor --cglangevindt here too: designs with no dsDNA skips/inserts are
        # silently routed to this protocol (origamisim.py:516), so leaving it
        # hardcoded makes the flag a no-op for them.
        lgv_dt = langevin_dt if langevin_dt is not None else 0.0001

        misctools.color_print('UC3B FAST MINIMIZE PROTOCOL')

        self.determine_dimensions()
        max_extent = max(self.current_Lmax) if hasattr(self, 'current_Lmax') else 0
        needs_lj_ramp = max_extent > 50.0

        if needs_lj_ramp:
            misctools.color_print('UC3B LJ INIT (extent=%.1f nm)' % max_extent)
            self.set_lj_potentials()
            self.scale_all_lj(0.001)
            self.zero_velocities()
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
            self.clamp_particles_to_box(margin=2.0)
            # Still need LJ ramp for large systems to prevent explosion
            ramp_dt = 0.000001
            for frac in [0.001, 0.01, 0.1, 0.5, 1.0]:
                misctools.color_print('UC3B LJ RAMP: fraction=%.4f dt=%.1e' % (frac, ramp_dt))
                self.scale_all_lj(frac)
                self.zero_velocities()
                self.clamp_particles_to_box(margin=2.0)
                self.minimize(time_step=ramp_dt, nve_steps=max(1000, 0.05*simulation_steps),
                              include_crossover=True)
                ramp_dt = min(ramp_dt * 5, 0.1*dt)
        else:
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
            self.clamp_particles_to_box(margin=2.0)

        # Enable everything at once
        misctools.color_print('UC3B FAST: all potentials ON')
        self.enable_electrostatics_full()

        try:
            # Single FIRE minimize with all potentials active
            misctools.color_print('UC3B FAST: FIRE minimize')
            self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

            misctools.color_print('LJ ENERGY: %e' % (self.get_lj_energy()))

            # Write PDB output
            self.update_export_PDB()

            # Optional Langevin refinement
            if final_steps > 0:
                misctools.color_print('UC3B FINAL LONG STEP')
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
                self.clamp_particles_to_box(margin=2.0)
                if hasattr(self, 'langevin_movie_filename') and self.langevin_movie_filename:
                    self.switch_movie_gsd(self.langevin_movie_filename)
                if getattr(self, 'anneal_schedule', None):
                    self.run_annealing_langevin(
                        total_steps=final_steps, kT_start=self.kT_langevin,
                        kT_end=self.anneal_tmin, schedule=self.anneal_schedule,
                        time_step=lgv_dt, include_crossover=True, monitor=True)
                else:
                    self.set_langevin_simulation_settings(
                        time_step=lgv_dt, kT=self.kT_langevin,
                        include_crossover=True)
                    self.folding_protocol_run_upto(
                        langevin_steps=final_steps, include_crossover=True,
                        monitor=True)
                self._post_langevin_processing(lgv_dt)
                self.update_export_PDB()

        except RuntimeError as err:
            self.catch_sim_error(err)

    def langevin_only_protocol(self, box_scale=1.2, buffer_distance=10.0,
                               final_steps=2e6, langevin_dt=None):
        '''
        Run ONLY the Langevin leg, starting from supplied coordinates.

        Purpose: when a sweep varies something that acts only during
        the Langevin leg -- leg length, `--cglangevindt`, temperature, thermostat,
        endpoint estimator -- every arm currently repeats the RB stage and the
        full FIRE minimisation to reach the SAME Phase-1 endpoint, then diverges.
        Building that endpoint once and starting each arm from it removes the
        redundant work and the redundant Phase-1 trajectory on disk.

        Intended use: pair with `--cg-init-coords <phase1.gsd>`. Without it the
        run starts from freshly built (un-minimised) coordinates and the result
        is meaningless, so origamisim.py refuses that combination.

        VALIDITY CONDITION -- this is only production-equivalent when the varied
        parameter does not act during Phase 1. A FORCE-FIELD change does act
        there: it alters the FIRE landscape, so the Phase-1 endpoint itself would
        have differed. Reusing a fixed endpoint for a force-field sweep turns it
        into a deliberate "Langevin response at fixed start" control, which is a
        defensible experiment but is NOT the same measurement and must not be
        compared against production-equivalent runs in one table.

        No staging is performed. The supplied coordinates are already a relaxed
        endpoint, so the ramps that exist to protect FIRE from overlapping
        particles are unnecessary; every potential is enabled at full strength
        before the leg starts. Far potentials and near backbone dihedrals are on
        by construction (the minimize protocols switch them OFF explicitly), so
        only electrostatics needs an explicit call.
        '''
        lgv_dt = langevin_dt if langevin_dt is not None else 0.0001

        misctools.color_print('UC3B LANGEVIN-ONLY PROTOCOL')

        self.determine_dimensions()
        max_extent = max(self.current_Lmax) if hasattr(self, 'current_Lmax') else 0
        if getattr(self, '_lj_deferred', False):
            # origamisim.py defers LJ creation above 50 nm extent to avoid a
            # cell-list build on overlapping particles. Starting coordinates are
            # relaxed here, so it is safe to create it directly at full strength.
            misctools.color_print('UC3B LJ INIT (deferred, extent=%.1f nm)' % max_extent)
            self.set_lj_potentials()

        self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
        self.clamp_particles_to_box(margin=2.0)

        misctools.color_print('UC3B LANGEVIN-ONLY: all potentials ON (no staging)')
        self.enable_electrostatics_full()

        try:
            if final_steps <= 0:
                raise RuntimeError('langevin protocol requires -cgfsteps > 0')

            misctools.color_print('UC3B LANGEVIN LEG (%g steps, dt=%g)'
                                  % (final_steps, lgv_dt))
            self.clamp_particles_to_box(margin=2.0)
            if hasattr(self, 'langevin_movie_filename') and self.langevin_movie_filename:
                self.switch_movie_gsd(self.langevin_movie_filename)

            if getattr(self, 'anneal_schedule', None):
                self.run_annealing_langevin(total_steps=final_steps, kT_start=self.kT_langevin,
                                            kT_end=self.anneal_tmin, schedule=self.anneal_schedule,
                                            time_step=lgv_dt, include_crossover=True,
                                            monitor=True)
            else:
                self.set_langevin_simulation_settings(time_step=lgv_dt, kT=self.kT_langevin,
                                                      include_crossover=True)
                self.folding_protocol_run_upto(langevin_steps=final_steps,
                                               include_crossover=True,
                                               monitor=True)

            self._post_langevin_processing(lgv_dt)
            self.update_export_PDB()

        except RuntimeError as err:
            self.catch_sim_error(err)

    def multi_step_simulate_protocol(self, box_scale=1.2, buffer_distance=10.0, num_steps=3,
                                     simulation_steps=1e6, final_steps=1e6, dt=0.0001,
                                     langevin_dt=None):
        '''
        Thermally relax the model throughout the staged UC3B protocol.

        After the initial collision safeguards and electrostatics minimization,
        each staging state runs an NVT segment followed by a Langevin segment:
        near dihedrals off with crossovers on, near dihedrals on with crossovers
        off, all local terms on, and finally far potentials on.  The box is
        rescaled between segments, and a final all-on Langevin leg follows the
        staged phase.

        The finite-temperature staging can explore configurations that repeated
        FIRE minimization may not reach, but it also makes Phase 1 stochastic,
        more expensive, and less cleanly separated from the terminal dynamics.
        ``multi_step_minimize_protocol`` is therefore the primary approach;
        this protocol remains available when thermal relaxation during staging
        is specifically desired.

        Parameters
        ----------
        dt : float
            Timestep for FIRE minimize + NVT equilibration phases (default 0.0001).
        langevin_dt : float or None
            If set, overrides the timestep for every Langevin segment, including
            the terminal leg. None means "use dt".
        '''
        # Resolve Langevin dt once so the rest of the protocol can just reference lgv_dt.
        lgv_dt = langevin_dt if langevin_dt is not None else dt

        misctools.color_print('UC3B MULTI STEP SIMULATE PROTOCOL')

        self.determine_dimensions()
        max_extent = max(self.current_Lmax) if hasattr(self, 'current_Lmax') else 0
        needs_lj_ramp = max_extent > 50.0
        if needs_lj_ramp:
            # Large system: LJ was deferred in origamisim.py. Create it now
            # with low epsilon to prevent particle explosion from overlaps.
            misctools.color_print('UC3B LJ INIT (extent=%.1f nm)' % max_extent)
            self.set_lj_potentials()
            self.scale_all_lj(0.001)
            self.zero_velocities()
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
            self.clamp_particles_to_box(margin=2.0)
        else:
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
            self.clamp_particles_to_box(margin=2.0)

        # Disable far potentials
        self.disable_far_potentials()

        # Disable near backbone dihedrals
        self.disable_near_backbone_dihedrals()

        if needs_lj_ramp:
            ramp_dt = 0.000001
            for frac in [0.001, 0.01, 0.1, 0.5, 1.0]:
                misctools.color_print('UC3B LJ RAMP: fraction=%.4f dt=%.1e' % (frac, ramp_dt))
                self.scale_all_lj(frac)
                self.zero_velocities()
                self.clamp_particles_to_box(margin=2.0)
                self.minimize(time_step=ramp_dt, nve_steps=max(1000, 0.05*simulation_steps),
                              include_crossover=True)
                ramp_dt = min(ramp_dt * 5, 0.1*dt)

            # Topology relaxation
            misctools.color_print('UC3B TOPOLOGY RELAXATION')
            self.scale_all_lj(0.0001)
            self.zero_velocities()
            self.minimize(time_step=0.0001, nve_steps=0.5*simulation_steps, include_crossover=True)
            for frac in [0.001, 0.01, 0.1, 0.5, 1.0]:
                misctools.color_print('UC3B TOPO RE-RAMP: %.4f' % frac)
                self.scale_all_lj(frac)
                self.zero_velocities()
                self.clamp_particles_to_box(margin=2.0)
                self.minimize(time_step=0.0001, nve_steps=0.1*simulation_steps, include_crossover=True)

        # Turn on electrostatics repulsion
        misctools.color_print('UC3B ELECTROSTATICS REPULSION ON')
        self.ramp_up_electrostatics(simulation_steps=0.1*simulation_steps, dt=0.1*dt)
        self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

        # Write PDB output
        self.update_export_PDB()

        try:
            for i in range(num_steps):

                # The distinguishing feature of ``multi`` is that every staging
                # state receives finite-temperature NVT + Langevin relaxation.
                # The primary ``minimize`` protocol uses FIRE at these states and
                # reserves Langevin dynamics for the terminal fully enabled leg.

                # 1.Disable near backbone dihedrals
                misctools.color_print('UC3B STEP %2d: DIHEDRALS OFF - CROSSOVERS ON' % (i+1))
                self.disable_near_backbone_dihedrals()

                self.set_nvt_simulation_settings(time_step=dt, include_crossover=True)
                self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                self.set_langevin_simulation_settings(time_step=lgv_dt, include_crossover=True)
                self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                # 2. Enable near backbone dihedrals
                misctools.color_print('UC3B STEP %2d: DIHEDRALS ON - CROSSOVERS OFF' % (i+1))
                self.enable_near_backbone_dihedrals()

                self.set_nvt_simulation_settings(time_step=dt, include_crossover=False)
                self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=False)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                self.set_langevin_simulation_settings(time_step=lgv_dt, include_crossover=False)
                self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=False)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                # 3. Include all particles
                misctools.color_print('UC3B STEP %2d: DIHEDRALS ON - CROSSOVERS ON' % (i+1))

                self.set_nvt_simulation_settings(time_step=dt, include_crossover=True)
                self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                self.set_langevin_simulation_settings(time_step=lgv_dt, include_crossover=True)
                self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                # 4. Activate electrostatics phosphate-phosphate repulsion
                misctools.color_print('UC3B FAR POTENTIALS ON')
                self.clamp_particles_to_box(margin=2.0)
                self.enable_far_potentials()

                self.set_nvt_simulation_settings(time_step=dt, include_crossover=True)
                self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                self.set_langevin_simulation_settings(time_step=lgv_dt, include_crossover=True)
                self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

            self.set_nvt_simulation_settings(time_step=dt, include_crossover=True)
            self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=True)
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

            self.set_langevin_simulation_settings(time_step=lgv_dt, include_crossover=True)
            self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=True)
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

            # Write PDB output
            self.update_export_PDB()

            # Finally go for a longer run
            if final_steps > 0:
                misctools.color_print('UC3B FINAL LONG STEP')
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
                self.clamp_particles_to_box(margin=2.0)
                if hasattr(self, 'langevin_movie_filename') and self.langevin_movie_filename:
                    self.switch_movie_gsd(self.langevin_movie_filename)

                if getattr(self, 'anneal_schedule', None):
                    self.run_annealing_langevin(total_steps=final_steps, kT_start=self.kT_langevin,
                                                kT_end=self.anneal_tmin, schedule=self.anneal_schedule,
                                                time_step=lgv_dt, include_crossover=True,
                                                monitor=True)
                else:
                    self.set_langevin_simulation_settings(time_step=lgv_dt, kT=self.kT_langevin, include_crossover=True)
                    self.folding_protocol_run_upto(langevin_steps=final_steps,
                                                   include_crossover=True,
                                                   monitor=True)

                self._post_langevin_processing(lgv_dt)

                # Write PDB output
                self.update_export_PDB()

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)
