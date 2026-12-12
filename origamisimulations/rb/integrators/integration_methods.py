#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Integration methods for the HOOMD 7 rigid-body simulation."""

import hoomd
from hoomd import md


class RBIntegrationMethodsMixin:
    """Manages integration methods (NVE, NVT, Langevin) for RB simulation"""

    def _get_rb_filter(self):
        """Get the combined filter for rigid body centers + non-rigid (excluding dummy)."""
        rigid_center = hoomd.filter.Rigid(("center",))
        free_particles = hoomd.filter.Rigid(("free",))
        dummy = hoomd.filter.Type(["dummy"])
        non_rigid_no_dummy = hoomd.filter.SetDifference(free_particles, dummy)
        return hoomd.filter.Union(rigid_center, non_rigid_no_dummy)

    def set_nvt_simulation_settings(self, time_step=0.0001, kT=1.0):
        combined_filter = self._get_rb_filter()

        if self.nvt is None:
            thermostat = md.methods.thermostats.MTTK(kT=kT, tau=1.0)
            self.nvt = md.methods.ConstantVolume(
                filter=combined_filter, thermostat=thermostat)
        else:
            self.nvt.thermostat.kT = kT
            self.nvt.thermostat.tau = 1.0
        self._nvt_dt = time_step

        # v4: NVT method created but not yet added to integrator
        # The protocol code will add/remove methods from self._integrator.methods

    def set_langevin_simulation_settings(self, time_step=0.0001, kT=1.0):
        combined_filter = self._get_rb_filter()

        if self.langevin is None:
            self.langevin = md.methods.Langevin(
                filter=combined_filter, kT=kT)
        else:
            # Reusing a method must not leak a rescue-stage temperature into
            # the final production leg.
            self.langevin.kT = kT
        self._langevin_dt = time_step

        # v4: Langevin method created but not yet added to integrator

    def set_nve_simulation_settings(self, time_step=0.0001):
        if getattr(self, 'mode_minimize_fire', None) is None:
            combined_filter = self._get_rb_filter()
            max_displacement = getattr(self, 'rb_fire_max_displacement', None)
            if max_displacement is None:
                self.nve = md.methods.ConstantVolume(filter=combined_filter)
            else:
                # Rigid-body centers carry unit mass, so a body released from a
                # stretched interbody bond can cross the short-range LJ core in
                # a single uncapped step.
                self.nve = md.methods.DisplacementCapped(
                    filter=combined_filter,
                    maximum_displacement=float(max_displacement))
            self.mode_minimize_fire = md.minimize.FIRE(
                dt=time_step,
                force_tol=1e-1,
                angmom_tol=1e-1,
                energy_tol=1e-6,
                integrate_rotational_dof=True,
                methods=[self.nve])
            self._swap_integrator_to_fire()
            return

        # HOOMD 2 created a fresh FIRE controller for each stage, but kept the
        # global force computes and NVE method attached. Consequently, a force
        # parameter change at an unchanged timestep retained the preceding
        # force cache for the first half-step. Detaching every force to create
        # a fresh HOOMD 7 FIRE object destroys those caches and refreshes the
        # new force field before the half-step. Reuse the attached FIRE object;
        # minimize() resets all controller, velocity, and angular-momentum
        # state immediately after this call.
        self.mode_minimize_fire.dt = time_step
        self.mode_minimize_fire.integrate_rotational_dof = True

        simulation = getattr(self, 'simulation', None)
        if simulation is None:
            return
        if simulation.operations.integrator is not self.mode_minimize_fire:
            self._swap_integrator_to_fire()
            return

        # Preserve still-active C++ force objects and their timestep caches.
        # Add or remove only forces whose protocol activation actually changed.
        desired = self._collect_forces()
        current = list(self.mode_minimize_fire.forces)
        for force in current:
            if not any(force is item for item in desired):
                self.mode_minimize_fire.forces.remove(force)
        current = list(self.mode_minimize_fire.forces)
        for force in desired:
            if not any(force is item for item in current):
                self.mode_minimize_fire.forces.append(force)
