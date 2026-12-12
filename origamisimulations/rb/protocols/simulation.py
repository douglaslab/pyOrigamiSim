#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Folding Protocols Mixin for Rigid Body Simulation
HOOMD 7.1 compatible (migrated from 2.9.7)
"""

import numpy as np

import origamitools.misctools as misctools
import origamitools.mathtools as mathtools
from origamisimulations.protocol_utils import enclosing_cuboid_dimensions


class RBProtocolsMixin:
    """Folding protocol methods for RB simulation"""

    def _run_rb_dynamics(self, stage, requested_steps, **run_steps):
        """Run one rigid-body dynamics leg and emit a common timing row."""
        if self.walltime_hit:
            return
        stage_started = misctools.stage_start()
        stage_start_step = int(self.num_steps)
        index_attribute = '_%s_stage_index' % stage
        stage_call_index = getattr(self, index_attribute, 0)
        stage_status = 'ok'
        try:
            self.folding_protocol_run_upto(**run_steps)
        except RuntimeError:
            stage_status = 'runtime_error'
            raise
        finally:
            if self.walltime_hit:
                stage_status = 'walltime'
            setattr(self, index_attribute, stage_call_index + 1)
            misctools.stage_end(
                stage,
                stage_started,
                requested_steps=int(requested_steps),
                executed_steps=int(self.num_steps) - stage_start_step,
                call_index=stage_call_index,
                status=stage_status)

    def minimize(self, time_step=0.001, nve_steps=1e6, rmsd_tol=1.0,
                 allow_displacement_exit=False):
        '''
        Minimization routine
        '''
        if self.walltime_hit:
            return

        stage_started = misctools.stage_start()
        stage_start_step = int(self.num_steps)
        stage_call_index = getattr(self, '_rb_fire_stage_index', 0)
        stage_status = 'ok'

        # Simulation times
        simulation_times = self.partition_simulation_times(nve_steps, self.unit_steps)

        # 2. Set the minimizer (creates new FIRE, attaches forces, sets as integrator)
        self.set_nve_simulation_settings(time_step=time_step)

        # 3. Reset minimizer (only if already attached from prior run)
        if self.mode_minimize_fire._cpp_obj is not None:
            self.mode_minimize_fire.reset()

        # FIRE.reset() resets controller state, but it does not clear particle
        # velocity or angular momentum.  Every call to minimize follows a new
        # force-field stage, so carrying momentum across the boundary can turn
        # an otherwise finite force change into a one-step box escape.
        self.zero_velocities()

        # Each call may follow a force-field or confinement change. A low RMSD
        # from the preceding call is not convergence evidence for this stage.
        self.rmsd = mathtools.INFINITY

        try:
            for chunk_steps in simulation_times:
                if self.walltime_hit:
                    break
                # Check if the minimization has converged
                # The H297 multi-body protocol also used displacement between
                # fixed-size chunks as a stage-transition condition.  Keep it
                # opt-in: tiny-dt safety ramps still require FIRE convergence,
                # while the compatible direct schedule retains its calibrated
                # stopping behavior.
                displacement_exit = (
                    allow_displacement_exit and self.rmsd <= rmsd_tol)
                if self.mode_minimize_fire.converged or displacement_exit:
                    why = ('FIRE' if self.mode_minimize_fire.converged
                           else 'RMSD %.3f' % self.rmsd)
                    misctools.color_print('RB STEP: MINIMIZE CONVERGED (%s)' % why)

                    # Reset rmsd
                    self.rmsd = mathtools.INFINITY

                    break

                self.folding_protocol_run_upto(nve_steps=chunk_steps)
                if self.walltime_hit:
                    break

                # Calculate RMSD
                self.take_snapshot()
                self.calculate_rmsd()

                # Print RMSD
                misctools.color_print(f'↓ RMSD: {self.rmsd:>6.3f} nm', background_color='on_blue', end=' ')

                # Get energy
                potential_energy = self._get_potential_energy()
                misctools.color_print('∑ ENERGY: %e' % (potential_energy))

                # Log custom state (RMSD, parameters, etc.)
                self.log_custom_state(self.num_steps, 'rb_minimize')

        except RuntimeError as err:
            # Catch error
            stage_status = 'runtime_error'
            self.catch_sim_error(err)
        finally:
            if self.walltime_hit:
                stage_status = 'walltime'
            self._rb_fire_stage_index = stage_call_index + 1
            misctools.stage_end(
                'rb_fire',
                stage_started,
                requested_steps=int(nve_steps),
                executed_steps=int(self.num_steps) - stage_start_step,
                call_index=stage_call_index,
                status=stage_status)

    @staticmethod
    def _soft_start_gauss_schedule():
        """Return the conservative single-body Gaussian turn-on schedule."""
        return (
            (0.001, 1e-6),
            (0.01, 1e-5),
            (0.1, 5e-5),
            (1.0, 1e-4),
            (10.0, 1e-4),
            (100.0, 1e-4),
        )

    @staticmethod
    def _sphere_expansion_schedule():
        """Return spring constants and timesteps for initial expansion."""
        return (
            (0.1, 1e-6),
            (1.0, 1e-5),
            (10.0, 5e-5),
            (100.0, 1e-4),
        )

    @staticmethod
    def _sphere_transition_schedule():
        """Return fractions and timesteps for the expansion-force handoff."""
        return (
            (0.001, 1e-6),
            (0.01, 1e-5),
            (0.1, 5e-5),
            (1.0, 1e-4),
        )

    @staticmethod
    def _ramp_stage_steps(simulation_steps, stage_count):
        """Split a historical stage budget across a monotone force ramp."""
        return max(1000, float(simulation_steps) / int(stage_count))

    def _run_single_body_gauss_ramp(self, simulation_steps):
        schedule = self._soft_start_gauss_schedule()
        stage_steps = self._ramp_stage_steps(simulation_steps, len(schedule))
        for stage_index, (epsilon, dt) in enumerate(schedule):
            misctools.color_print(
                'GAUSS EPSILON: %.4f (dt=%.6f)' % (epsilon, dt))
            if stage_index == 0:
                self.set_gauss_potentials(sigma=1, epsilon=epsilon)
            else:
                self.update_gauss_potentials(sigma=1, epsilon=epsilon)
            self.log_custom_state(
                self.num_steps, 'gauss_%.4f' % epsilon,
                gauss_epsilon=epsilon)
            self.minimize(time_step=dt, nve_steps=stage_steps)

    def _run_single_body_lj_ramp(self, simulation_steps):
        lj_ramp, lj_dt = self._compute_lj_ramp()
        for epsilon, dt in zip(lj_ramp, lj_dt):
            misctools.color_print(
                'LJ EPSILON: %.4f (dt=%.6f)' % (epsilon, dt))
            self.update_lj_potentials(epsilon=epsilon)
            self.clamp_particles_to_box(margin=2.0)
            self.log_custom_state(
                self.num_steps, 'lj_%.4f' % epsilon,
                lj_epsilon=epsilon)
            self.minimize(
                time_step=dt,
                nve_steps=max(1000, 0.2 * float(simulation_steps)),
                rmsd_tol=0.5 if epsilon < 1.0 else 0.1)

    def _prepare_minimize_lj_ramp(self):
        """Create LJ at the first ramp strength before force logging.

        ``log_custom_state`` reads the live force energy.  Logging immediately
        after constructing the potential at its default full strength primes
        HOOMD's same-timestep force cache with epsilon=1, so the first FIRE
        half-step can receive the full force even though the subsequent ramp
        update requests epsilon=0.001.  Set the first ramp value before any
        force read and return the exact schedule that was initialized.
        """
        lj_ramp, lj_dt = self._compute_lj_ramp()
        self.set_lj_potentials()
        self.update_lj_potentials(epsilon=lj_ramp[0])
        self.log_custom_state(
            self.num_steps, 'lj_on', lj_epsilon=lj_ramp[0])
        return lj_ramp, lj_dt

    def _run_sphere_expansion_ramp(self, sphere_nn_distance,
                                   simulation_steps):
        schedule = self._sphere_expansion_schedule()
        stage_steps = self._ramp_stage_steps(simulation_steps, len(schedule))
        for spring_constant, dt in schedule:
            misctools.color_print(
                'STEP 1: SPECIAL HARMONIC - K:%.3f (dt=%.6f)'
                % (spring_constant, dt))
            for bond_name in (
                    'rb-rb-harmonic', 'rb-ss-harmonic',
                    'ss-ss-harmonic'):
                self.set_special_harmonic_bonds(
                    bond_name=bond_name,
                    spring_constant=spring_constant,
                    r0_constant=sphere_nn_distance)
            self.minimize(time_step=dt, nve_steps=stage_steps)

    def _run_sphere_transition_ramp(self, sphere_maximum_radius,
                                    sphere_nn_distance, simulation_steps):
        schedule = self._sphere_transition_schedule()
        stage_steps = self._ramp_stage_steps(simulation_steps, len(schedule))
        for fraction, dt in schedule:
            soft_spring = 1.0 + 99.0 * fraction
            special_spring = 100.0 * (1.0 - fraction)
            dummy_spring = 100.0 * fraction
            pair_epsilon = 0.1 * fraction
            misctools.color_print(
                'STEP 2: FORCE RAMP f=%.3f (dt=%.6f)' % (fraction, dt))
            self.update_harmonic_bonds(
                soft_spring_constant=soft_spring)
            for bond_name in (
                    'rb-rb-harmonic', 'rb-ss-harmonic',
                    'ss-ss-harmonic'):
                self.set_special_harmonic_bonds(
                    bond_name=bond_name,
                    spring_constant=special_spring,
                    r0_constant=(sphere_nn_distance
                                 if special_spring else 0.0))
            for bond_name in ('dummy-rb', 'dummy-ss'):
                self.set_dummy_bonds(
                    bond_name=bond_name,
                    spring_constant=dummy_spring,
                    r0_constant=sphere_maximum_radius)
            self.update_special_pair_bonds(
                pair_name='rb-rb-pair', sigma=sphere_nn_distance,
                epsilon=pair_epsilon)
            self.minimize(time_step=dt, nve_steps=stage_steps)

    def _run_h297_sphere_expansion(self, sphere_nn_distance,
                                   simulation_steps):
        """Run the direct expansion stage used by the H297 protocol."""
        misctools.color_print('STEP 1: SPECIAL HARMONIC - K:100')
        for bond_name in (
                'rb-rb-harmonic', 'rb-ss-harmonic',
                'ss-ss-harmonic'):
            self.set_special_harmonic_bonds(
                bond_name=bond_name,
                spring_constant=100,
                r0_constant=sphere_nn_distance)
        self.minimize(
            time_step=0.0001,
            nve_steps=simulation_steps,
            allow_displacement_exit=True)

    def _run_h297_sphere_transition(self, sphere_maximum_radius,
                                    sphere_nn_distance, simulation_steps):
        """Run the direct force handoff used by the H297 protocol."""
        self.update_harmonic_bonds(soft_spring_constant=100.0)
        for bond_name in (
                'rb-rb-harmonic', 'rb-ss-harmonic',
                'ss-ss-harmonic'):
            self.set_special_harmonic_bonds(
                bond_name=bond_name,
                spring_constant=0.0,
                r0_constant=0)
        for bond_name in ('dummy-rb', 'dummy-ss'):
            self.set_dummy_bonds(
                bond_name=bond_name,
                spring_constant=100.0,
                r0_constant=sphere_maximum_radius)
        self.update_special_pair_bonds(
            pair_name='rb-rb-pair',
            sigma=sphere_nn_distance,
            epsilon=0.1)
        self.minimize(
            time_step=0.0001,
            nve_steps=simulation_steps,
            allow_displacement_exit=True)

    def single_step_protocol(self, box_scale=2.0, buffer_distance=10.0,
                             simulation_steps=1e5, final_steps=1e6,
                             langevin_kT=0.1, langevin_dt=0.00001,
                             **kwargs):
        # The defaults preserve the historical single-body terminal leg.
        # Explicit CLI values are resolved by origamisim.py and passed here.
        # kwargs still absorbs sphere_wall_mult in generic callers.
        '''
        Simple single body protocol
        '''

        misctools.color_print('RB SINGLE-BODY PROTOCOL')

        self.set_harmonic_bonds(soft_spring_constant=100.0)
        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=0.0, r0_constant=0)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=0.0, r0_constant=0)

        self.set_special_harmonic_bonds(bond_name='rb-rb-harmonic', spring_constant=0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='rb-ss-harmonic', spring_constant=0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='ss-ss-harmonic', spring_constant=0, r0_constant=0)

        # Center particles
        self.center_particles()

        # Change box dimensions
        self.determine_dimensions()

        # Use per-axis cuboid box sizing to reduce volume for elongated designs.
        # Enforce minimum box size for HOOMD neighborlist: box >= 2*rmax where
        # rmax = r_cut + r_buff + 0.5*max_d_comp (composite rigid body diameter).
        gauss_r_cut = 30.0   # 3 * sigma(10) for Gaussian pair potential
        r_buff = 0.4
        max_d_comp = self.get_max_rigid_body_diameter()
        rmax = gauss_r_cut + r_buff + 0.5 * max_d_comp
        min_box_dim = max(20.0, 2.0 * rmax + buffer_distance)
        misctools.color_print('Box sizing: min_box_dim=%.1f (rmax=%.1f, max_d_comp=%.1f)' %
                              (min_box_dim, rmax, max_d_comp))
        max_padding = 2 * gauss_r_cut + buffer_distance
        box_dims = [max(min(box_scale * L + buffer_distance, L + max_padding),
                        min_box_dim)
                    for L in self.current_Lmax]
        box_dims, _unused_walls = enclosing_cuboid_dimensions(
            self.current_particle_positions,
            box_dims,
            box_dims,
            buffer_distance=0.0)
        misctools.color_print('Box dims: %.1f x %.1f x %.1f nm' % tuple(box_dims))
        self.set_cuboid_box(box_dims)

        # The memory estimate is diagnostic only. It is deliberately not an
        # admission gate: silently replacing the requested pair-force model
        # with bonds-only dynamics produces a different scientific run.
        estimated_feasible, memory_score, _ = \
            self._assess_phase_feasibility(box_dims, gauss_sigma=1.0)
        self._pair_memory_high = not estimated_feasible
        if not estimated_feasible:
            misctools.color_print(
                'Pre-flight pair-memory estimate is high (score %d); '
                'attempting the requested pair potentials. A runtime resource '
                'failure will fail the run rather than change its force field.'
                % memory_score, background_color='on_yellow')

        # Set error handling for CUDA memory and particle escaping box
        try:
            misctools.color_print('RB GAUSS POTENTIALS ON')
            self._run_single_body_gauss_ramp(simulation_steps)

            self.disable_gauss_potentials()

            if self.skip_rb_final is False:
                self.clamp_particles_to_box(margin=2.0)

                misctools.color_print('RB LJ POTENTIALS ON')
                self.set_lj_potentials()
                self._run_single_body_lj_ramp(simulation_steps)

                misctools.color_print('ALL POTENTIALS ON')
                self.params_to_lj_potentials()
                self.params_to_harmonic_bonds()
                self.minimize(time_step=0.0001, nve_steps=simulation_steps)

                misctools.color_print('RB FINAL LONG STEP')
                self.clamp_particles_to_box(margin=2.0)
                self.set_langevin_simulation_settings(time_step=langevin_dt,
                                                      kT=langevin_kT)
                self._run_rb_dynamics('rb_langevin', final_steps, langevin_steps=final_steps)

        except RuntimeError as err:
            self.catch_sim_error(err)
        misctools.color_print('Completed RB simulation. Moving to UC3B simulation')

    def multi_body_protocol(self, box_scale=2.0, buffer_distance=10.0,
                            num_steps=10, bond_tolerance=10.0,
                            simulation_steps=1e5, final_steps=1e6,
                            langevin_kT=1.0, langevin_dt=0.0001,
                            sphere_wall_mult=1.1):
        # langevin_kT / langevin_dt apply to the compaction-loop Langevin
        # drives (the primary BO target). sphere_wall_mult replaces the
        # hardcoded 1.1 used for the initial sphere wall and per-iteration
        # wall refresh.
        '''
        Folding inside sphere protocol
        '''

        misctools.color_print('RB MULTI-BODY PROTOCOL')

        # Create wall group
        self.create_wall_group()

        # Get sphere parameters
        sphere_maximum_radius = self.get_sphere_maximum_radius()
        sphere_nn_distance    = self.get_sphere_nn_distance()

        # Add sphere wall
        self.add_sphere_wall(radius=sphere_wall_mult*sphere_maximum_radius)
        self.set_wall_potential(epsilon=1.0, sigma=3.0)

        # Step1. Start the RB simulation : Expand the system
        misctools.color_print('STEP 1: RB QUICK EXPANSION')
        self.set_harmonic_bonds(soft_spring_constant=1.0)

        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=0.0, r0_constant=0)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=0.0, r0_constant=0)

        self.set_special_harmonic_bonds(bond_name='rb-rb-harmonic', spring_constant=100.0, r0_constant=sphere_nn_distance)
        self.set_special_harmonic_bonds(bond_name='rb-ss-harmonic', spring_constant=100.0, r0_constant=sphere_nn_distance)
        self.set_special_harmonic_bonds(bond_name='ss-ss-harmonic', spring_constant=100.0, r0_constant=sphere_nn_distance)

        self.set_nvt_simulation_settings(time_step=langevin_dt)
        self._run_rb_dynamics('rb_nvt', 1e5, nvt_steps=1e5)

        # Step2. Turn off special harmonic bonds and switch to special pair bonds
        misctools.color_print('STEP 2: RB EXPAND TO SPHERE')
        self.update_harmonic_bonds(soft_spring_constant=100.0)

        self.set_special_harmonic_bonds(bond_name='rb-rb-harmonic', spring_constant=0.0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='rb-ss-harmonic', spring_constant=0.0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='ss-ss-harmonic', spring_constant=0.0, r0_constant=0)

        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=100.0, r0_constant=sphere_maximum_radius)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=100.0, r0_constant=sphere_maximum_radius)

        self.set_special_pair_bonds(sigma=0, epsilon=0)
        self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=sphere_nn_distance, epsilon=0.1)

        self.set_nvt_simulation_settings(time_step=langevin_dt)
        self._run_rb_dynamics('rb_nvt', 1e5, nvt_steps=1e5)

        # Step3. Continue expansion making the special lj bonds as stiff as the dummy bonds
        misctools.color_print('STEP 3: MAKE SPHERE RIGID')
        self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=1.5*sphere_nn_distance, epsilon=100)

        self.set_nvt_simulation_settings(time_step=langevin_dt)
        self._run_rb_dynamics('rb_nvt', 1e5, nvt_steps=1e5)

        self.set_langevin_simulation_settings(time_step=langevin_dt, kT=langevin_kT)
        self._run_rb_dynamics('rb_langevin', simulation_steps, langevin_steps=simulation_steps)

        # Set the radius and nn-distance lists for iterative protocol
        self.optim_radius_list      = np.linspace(sphere_maximum_radius, 0, num_steps+2)
        self.optim_nn_distance_list = np.linspace(sphere_nn_distance, 0, num_steps+2)

        misctools.color_print('RB COMPACTION STARTS')
        per_bond_r0 = getattr(self, 'interbody_r0_map', None) or None
        # Step3. Iterative folding
        for i in range(num_steps):

            # Read distances and get the minimum interbody distance
            self.read_distances()
            if self.get_min_max_interbody_distances():
                misctools.color_print(
                    'Current min interbody distance is %.1f nm' %
                    self.min_interbody_distance)

                # If minimum interbody distance is smaller than the cutoff
                # value, quit.
                if self.min_interbody_distance < bond_tolerance:
                    break
            elif i == 0:
                misctools.color_print(
                    'No interbody constraints; running the full RB '
                    'compaction schedule')

            # Per-bond r0 early exit (same as minimize_protocol)
            if per_bond_r0:
                gate_passed, gate_metrics = self.check_far_bond_convergence(
                    per_bond_r0_map=per_bond_r0)
                if gate_passed:
                    misctools.color_print(
                        'RB COMPACTION: per-bond r0 gate passed at iter %d '
                        '(n_far=%d, strain_max=%.3f)' %
                        (i, gate_metrics.get('n_far', 0),
                         gate_metrics.get('strain_max', 0)),
                        background_color='on_green')
                    break

            # Get new radius and nn-distance
            optim_radius = self.optim_radius_list[i+1]
            optim_nn_distance = self.optim_nn_distance_list[i+1]

            # Bring rigid bodies closer and set smaller boxsize
            self.update_harmonic_bonds(soft_spring_constant=100.0)
            self.set_dummy_bonds(spring_constant=100.0, r0_constant=optim_radius)
            self.update_special_pair_bonds(sigma=optim_nn_distance, epsilon=100.0)

            self.set_nvt_simulation_settings(time_step=langevin_dt)
            self._run_rb_dynamics('rb_nvt', 1e5, nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=langevin_dt, kT=langevin_kT)
            self._run_rb_dynamics('rb_langevin', simulation_steps, langevin_steps=simulation_steps)

            # Update the sphere wall
            self.set_sphere_wall(radius=sphere_wall_mult*optim_radius)

        # Delete sphere wall
        self.delete_sphere_wall()

        # Turn off special bonds
        self.disable_special_pair_bonds()

        # Turn off dummy bonds
        self.set_dummy_bonds(spring_constant=0.0)

        # Center particles
        self.center_particles()

        # Change box dimensions
        self.determine_dimensions()

        # Use per-axis cuboid box sizing to reduce volume for elongated designs.
        # Enforce minimum box size for HOOMD neighborlist: box >= 2*rmax where
        # rmax = r_cut + r_buff + 0.5*max_d_comp (composite rigid body diameter).
        gauss_r_cut = 30.0   # 3 * sigma(10) for Gaussian pair potential
        r_buff = 0.4
        max_d_comp = self.get_max_rigid_body_diameter()
        rmax = gauss_r_cut + r_buff + 0.5 * max_d_comp
        min_box_dim = max(20.0, 2.0 * rmax + buffer_distance)
        misctools.color_print('Box sizing: min_box_dim=%.1f (rmax=%.1f, max_d_comp=%.1f)' %
                              (min_box_dim, rmax, max_d_comp))
        max_padding = 2 * gauss_r_cut + buffer_distance
        box_dims = [max(min(box_scale * L + buffer_distance, L + max_padding),
                        min_box_dim)
                    for L in self.current_Lmax]
        wall_dims = [max(min(box_scale * L, L + 2 * gauss_r_cut),
                         min_box_dim)
                     for L in self.current_Lmax]
        box_dims, wall_dims = enclosing_cuboid_dimensions(
            self.current_particle_positions,
            box_dims,
            wall_dims,
            buffer_distance=buffer_distance)
        misctools.color_print('Box dims: %.1f x %.1f x %.1f nm' % tuple(box_dims))
        self.set_cuboid_box(box_dims)
        self.add_cuboid_wall(*wall_dims)

        # Update harmonic spring potentials
        self.update_harmonic_bonds(rigid_spring_constant=1000.0, soft_spring_constant=100.0)

        # Diagnostic only; never substitute a bonds-only model on an estimate.
        estimated_feasible, memory_score, _ = \
            self._assess_phase_feasibility(box_dims, gauss_sigma=1.0)
        self._pair_memory_high = not estimated_feasible
        if not estimated_feasible:
            misctools.color_print(
                'Pre-flight pair-memory estimate is high (score %d); '
                'attempting the requested pair potentials. A runtime resource '
                'failure will fail the run rather than change its force field.'
                % memory_score, background_color='on_yellow')

        # Set error handling for CUDA memory and particle escaping box
        try:
            misctools.color_print('RB GAUSS POTENTIALS ON')
            misctools.color_print('GAUSS EPSILON: %.1f' % (1.0))
            self.set_gauss_potentials(sigma=1, epsilon=1.0)

            self.set_nvt_simulation_settings(time_step=langevin_dt)
            self._run_rb_dynamics('rb_nvt', 1e5, nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=langevin_dt, kT=langevin_kT)
            self._run_rb_dynamics('rb_langevin', simulation_steps, langevin_steps=simulation_steps)

            misctools.color_print('GAUSS EPSILON: %.1f' % (10.0))
            self.update_gauss_potentials(sigma=1, epsilon=10.0)

            self.set_nvt_simulation_settings(time_step=langevin_dt)
            self._run_rb_dynamics('rb_nvt', 1e5, nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=langevin_dt, kT=langevin_kT)
            self._run_rb_dynamics('rb_langevin', simulation_steps, langevin_steps=simulation_steps)

            misctools.color_print('GAUSS EPSILON: %.1f' % (100.0))
            self.update_gauss_potentials(sigma=1, epsilon=100.0)

            self.set_nvt_simulation_settings(time_step=langevin_dt)
            self._run_rb_dynamics('rb_nvt', 1e5, nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=langevin_dt, kT=langevin_kT)
            self._run_rb_dynamics('rb_langevin', simulation_steps, langevin_steps=simulation_steps)

            self.disable_gauss_potentials()

            if self.skip_rb_final is False:
                self.clamp_particles_to_box(margin=2.0)

                misctools.color_print('RB LJ POTENTIALS ON')
                self.set_lj_potentials()
                misctools.color_print('LJ EPSILON: %.1f' % (1.0))
                self.update_lj_potentials(epsilon=1.00)

                self.set_nvt_simulation_settings(time_step=langevin_dt)
                self._run_rb_dynamics('rb_nvt', 1e5, nvt_steps=1e5)

                self.set_langevin_simulation_settings(time_step=langevin_dt, kT=langevin_kT)
                self._run_rb_dynamics('rb_langevin', simulation_steps, langevin_steps=simulation_steps)

                self.params_to_lj_potentials()
                self.params_to_harmonic_bonds()

                self.set_nvt_simulation_settings(time_step=langevin_dt)
                self._run_rb_dynamics('rb_nvt', 1e5, nvt_steps=1e5)

                self.set_langevin_simulation_settings(time_step=langevin_dt, kT=langevin_kT)
                self._run_rb_dynamics('rb_langevin', simulation_steps, langevin_steps=simulation_steps)

                misctools.color_print('RB FINAL LONG STEP')
                self.set_langevin_simulation_settings(time_step=langevin_dt, kT=langevin_kT)
                self._run_rb_dynamics('rb_langevin', final_steps, langevin_steps=final_steps)

        except RuntimeError as err:
            self.catch_sim_error(err)
        misctools.color_print('Completed RB simulation. Moving to UC3B simulation')

    def minimize_protocol(self, box_scale=2.0, buffer_distance=10.0,
                          num_steps=10, bond_tolerance=3.0,
                          simulation_steps=1e5, final_steps=1e6,
                          sphere_wall_mult=1.1,
                          rescue_kT=0.0, rescue_steps=0, rescue_dt=1e-4,
                          **kwargs):
        # sphere_wall_mult replaces the previously-divergent hardcoded
        # 1.1 (in initial add_sphere_wall) and 1.2 (in per-iteration
        # set_sphere_wall update). Unifying these reduces BO-surface
        # ambiguity. **kwargs absorbs langevin_kT/langevin_dt when
        # called generically — minimize has no Langevin drives.
        #
        # rescue_kT / rescue_steps / rescue_dt: when both kT and
        # steps are > 0, each compaction iteration runs a short Langevin
        # jostle after the FIRE minimize to escape kinetic traps (designs
        # where pure minimize fails: hinged_beam_v1, Ashwin, protractor
        # 90/120/150, Castro_5). At defaults (0, 0, 1e-4) behavior is
        # bit-identical to stock minimize.
        '''
        Folding inside sphere protocol
        '''

        misctools.color_print('RB MINIMIZE PROTOCOL')

        # Create wall group
        self.create_wall_group()

        # Get sphere parameters - Multiply by 2 to get an over estimation
        sphere_maximum_radius = self.get_sphere_maximum_radius()
        sphere_nn_distance    = self.get_sphere_nn_distance()

        misctools.color_print('STEP 1: SPHERE RADIUS %.1f' % (sphere_maximum_radius))
        misctools.color_print('STEP 1: SPHERE NN-DISTANCE %.1f' % (sphere_nn_distance))

        # Add sphere wall
        self.add_sphere_wall(radius=sphere_wall_mult*sphere_maximum_radius)
        self.set_wall_potential(epsilon=1.0, sigma=3.0)

        # Step1. Start the RB simulation : Expand the system
        misctools.color_print('STEP 1: RB QUICK EXPANSION')
        self.set_harmonic_bonds(soft_spring_constant=1.0)
        self.set_special_pair_bonds(sigma=0, epsilon=0)

        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=0, r0_constant=0)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=0, r0_constant=0)

        self._run_h297_sphere_expansion(
            sphere_nn_distance, simulation_steps)

        # Step2. Turn off special harmonic bonds and switch to special pair bonds
        misctools.color_print('STEP 2: RB EXPAND TO SPHERE')
        self._run_h297_sphere_transition(
            sphere_maximum_radius, sphere_nn_distance, simulation_steps)

        # Step3. Continue expansion making the special lj bonds as stiff as the dummy bonds
        misctools.color_print('STEP 3: MAKE SPHERE RIGID')
        self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=1.5*sphere_nn_distance, epsilon=100)
        self.update_special_pair_bonds(pair_name='rb-ss-pair', sigma=0, epsilon=0)
        self.update_special_pair_bonds(pair_name='rb-ss-pair', sigma=0, epsilon=0)

        self.minimize(
            time_step=0.0001,
            nve_steps=simulation_steps,
            allow_displacement_exit=True)

        # Set the radius and nn-distance lists for iterative protocol
        self.optim_radius_list      = np.linspace(sphere_maximum_radius, 0, num_steps+2)
        self.optim_nn_distance_list = np.linspace(sphere_nn_distance,    0, num_steps+2)

        misctools.color_print('RB COMPACTION STARTS')
        # Per-bond r0 map for design-specific early exit (populated by
        # sim_prep.prepare_rb_harmonic_bonds; None if not available).
        per_bond_r0 = getattr(self, 'interbody_r0_map', None) or None
        # Step3. Iterative folding
        for i in range(num_steps):

            # Read distances and get the minimum interbody distance
            self.read_distances()
            if self.get_min_max_interbody_distances():
                misctools.color_print(
                    'Current min interbody distance is %.1f nm' %
                    self.min_interbody_distance)

                # If minimum interbody distance is smaller than the cutoff
                # value, quit.
                if self.min_interbody_distance < bond_tolerance:
                    break
            elif i == 0:
                misctools.color_print(
                    'No interbody constraints; running the full RB '
                    'compaction schedule')

            # Per-bond r0 early exit: if all far bonds are within their
            # design-specific ceiling, compaction is at the geometric optimum
            # and further iterations just waste wall time.
            if per_bond_r0:
                gate_passed, gate_metrics = self.check_far_bond_convergence(
                    per_bond_r0_map=per_bond_r0)
                if gate_passed:
                    misctools.color_print(
                        'RB COMPACTION: per-bond r0 gate passed at iter %d '
                        '(n_far=%d, strain_max=%.3f)' %
                        (i, gate_metrics.get('n_far', 0),
                         gate_metrics.get('strain_max', 0)),
                        background_color='on_green')
                    break

            # Get new radius and nn-distance
            optim_radius = self.optim_radius_list[i+1]
            optim_nn_distance = self.optim_nn_distance_list[i+1]

            self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=100.0, r0_constant=optim_radius)
            self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=optim_nn_distance, epsilon=100.0)

            self.minimize(
                time_step=0.0001,
                nve_steps=simulation_steps,
                allow_displacement_exit=True)

            # Optional Langevin rescue: short jostle between FIRE iterations
            # to escape kinetic traps.
            if rescue_kT > 0 and rescue_steps > 0:
                misctools.color_print('RESCUE: Langevin kT=%.3f steps=%d dt=%.1e' %
                                      (rescue_kT, rescue_steps, rescue_dt))
                self.set_langevin_simulation_settings(time_step=rescue_dt, kT=rescue_kT)
                self._run_rb_dynamics('rb_langevin', rescue_steps, langevin_steps=rescue_steps)

            # Update the sphere wall
            self.set_sphere_wall(radius=sphere_wall_mult*optim_radius)

        # Delete sphere wall
        self.delete_sphere_wall()

        # Turn off special pair bonds
        self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=0.0, epsilon=0.0)

        # Turn off special bonds
        self.disable_special_pair_bonds()

        # Turn off dummy bonds
        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=0.0, r0_constant=0)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=0.0, r0_constant=0)

        # Center particles
        self.center_particles()

        # Change box dimensions
        self.determine_dimensions()

        # --- Box sizing ---
        # Enforce minimum box for HOOMD nlist: box >= 2*rmax where
        # rmax = r_cut + r_buff + 0.5*max_d_comp (composite rigid body diameter).
        gauss_r_cut = 30.0   # 3 * sigma(10) for Gaussian pair potential
        r_buff = 0.4
        max_d_comp = self.get_max_rigid_body_diameter()
        rmax = gauss_r_cut + r_buff + 0.5 * max_d_comp
        min_box_dim = max(20.0, 2.0 * rmax + buffer_distance)
        misctools.color_print('Box sizing: min_box_dim=%.1f (rmax=%.1f, max_d_comp=%.1f)' %
                              (min_box_dim, rmax, max_d_comp))
        # Cap per-axis padding to prevent excessively large boxes
        max_padding = 2 * gauss_r_cut + buffer_distance
        box_dims = [max(min(box_scale * L + buffer_distance, L + max_padding),
                        min_box_dim)
                    for L in self.current_Lmax]
        wall_dims = [max(min(box_scale * L, L + 2 * gauss_r_cut),
                         min_box_dim)
                     for L in self.current_Lmax]
        box_dims, wall_dims = enclosing_cuboid_dimensions(
            self.current_particle_positions,
            box_dims,
            wall_dims,
            buffer_distance=buffer_distance)
        misctools.color_print('Box dims: %.1f x %.1f x %.1f nm' % tuple(box_dims))
        self.set_cuboid_box(box_dims)
        self.add_cuboid_wall(*wall_dims)

        # Update harmonic spring potentials
        self.update_harmonic_bonds(rigid_spring_constant=1000.0, soft_spring_constant=100.0)

        # The heuristic estimate is useful telemetry, but it cannot decide to
        # run a different force field. Attempt the requested pair interactions
        # and let a real resource failure terminate the run nonzero.
        estimated_feasible, memory_score, feasibility_details = \
            self._assess_phase_feasibility(box_dims, gauss_sigma=10.0)
        self._pair_memory_high = not estimated_feasible

        if estimated_feasible:
            misctools.color_print('Pre-flight: pair potentials FEASIBLE (score %d)' % memory_score)
        else:
            misctools.color_print(
                'Pre-flight pair-memory estimate is high (score %d > 2M); '
                'attempting the requested pair potentials'
                % memory_score, background_color='on_yellow')
            misctools.color_print('  n_cells=%d, stencil_vol=%d, max_d_comp=%.1f, rmax=%.1f' %
                                  (feasibility_details['n_cells'], feasibility_details['stencil_vol'],
                                   feasibility_details['max_d_comp'], feasibility_details['rmax']))

        self.clamp_particles_to_box(margin=5.0)

        # Set error handling for CUDA memory and particle escaping box
        try:
            misctools.color_print('RB GAUSS POTENTIALS ON')

            misctools.color_print('GAUSS EPSILON: %.1f' % (1.0))
            self.set_gauss_potentials(sigma=10, epsilon=1.0)
            self.log_custom_state(self.num_steps, 'gauss_1.0', gauss_epsilon=1.0)
            self.minimize(
                time_step=0.0001,
                nve_steps=0.25*simulation_steps,
                allow_displacement_exit=True)

            misctools.color_print('GAUSS EPSILON: %.1f' % (10.0))
            self.update_gauss_potentials(sigma=10, epsilon=10.0)
            self.log_custom_state(self.num_steps, 'gauss_10.0', gauss_epsilon=10.0)
            self.minimize(
                time_step=0.0001,
                nve_steps=0.25*simulation_steps,
                allow_displacement_exit=True)

            misctools.color_print('GAUSS EPSILON: %.1f' % (100.0))
            self.update_gauss_potentials(sigma=10, epsilon=100.0)
            self.log_custom_state(self.num_steps, 'gauss_100.0', gauss_epsilon=100.0)
            self.minimize(
                time_step=0.0001,
                nve_steps=0.25*simulation_steps,
                allow_displacement_exit=True)

            self.disable_gauss_potentials()

            # RB final steps
            if self.skip_rb_final is False:
                # Gaussian confinement is finite and can be crossed. Refit
                # both the periodic box and cuboid walls to the live state
                # before switching the same planes to singular LJ walls.
                # Expanding preserves rigid-body geometry; clipping individual
                # constituent particles does not.
                box_dims, wall_dims = self.enclose_current_particles_in_cuboid(
                    box_dims, wall_dims, buffer_distance,
                    label='RB Gaussian-to-LJ handoff')
                self.zero_velocities()
                self.disable_wall_potential()
                self.set_lj_wall_potential(sigma=1.0, epsilon=10.0)

                misctools.color_print('RB LJ POTENTIALS ON')
                lj_ramp, lj_dt = self._prepare_minimize_lj_ramp()
                for eps, dt in zip(lj_ramp, lj_dt):
                    misctools.color_print('LJ EPSILON: %.4f (dt=%.6f)' % (eps, dt))
                    self.update_lj_potentials(epsilon=eps)
                    self.zero_velocities()
                    box_dims, wall_dims = self.enclose_current_particles_in_cuboid(
                        box_dims, wall_dims, buffer_distance,
                        label='RB LJ ramp %.4f' % eps)
                    self.minimize(time_step=dt,
                                  nve_steps=max(1000, 0.2*simulation_steps),
                                  rmsd_tol=0.5 if eps < 1.0 else 0.1,
                                  allow_displacement_exit=True)

                misctools.color_print('ALL POTENTIALS ON')
                self.params_to_lj_potentials()
                self.params_to_harmonic_bonds()
                self.minimize(time_step=lj_dt[-1], nve_steps=simulation_steps,
                              rmsd_tol=0.1,
                              allow_displacement_exit=True)

                misctools.color_print('RB FINAL LONG STEP')
                box_dims, wall_dims = self.enclose_current_particles_in_cuboid(
                    box_dims, wall_dims, buffer_distance,
                    label='RB terminal dynamics')
                self.set_langevin_simulation_settings(time_step=0.00001, kT=0.1)
                self._run_rb_dynamics('rb_langevin', final_steps, langevin_steps=final_steps)

        except RuntimeError as err:
            self.catch_sim_error(err)
        misctools.color_print('Completed RB simulation. Moving to UC3B simulation')
