#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tabulated dihedrals for the HOOMD 7 UC3B simulation.

HOOMD 2 evaluated a Python callback. HOOMD 7 accepts precomputed ``U`` and
``tau`` arrays on an inclusive ``[-pi, pi]`` grid.
"""

import math
import numpy as np
from hoomd import md


class CGDihedralsMixin:
    """UC3B dihedral management for HOOMD 7."""

    def _eval_dihedral_table(self, kappa, theta0, func=None, delta=None):
        """Pre-evaluate the dihedral callback at HOOMD table grid points.

        HOOMD 2 passed callback coordinates on an inclusive ``[-pi, pi]``
        radians grid. HOOMD 7 consumes arrays on that same grid, so preserving
        the callback input is required for both the radians-native harmonic
        form and the legacy cosine form's historical degree-scaling mismatch.

        Returns:
            dict with 'U' and 'tau' numpy arrays suitable for Table.params
        """
        width = self._dihedral_width
        theta_rad = np.linspace(-np.pi, np.pi, width, endpoint=True)
        U = np.zeros(width)
        tau = np.zeros(width)
        active_func = func if func is not None else self.dihedral_func
        for i, t in enumerate(theta_rad):
            if delta is None:
                v, f = active_func(t, kappa, theta0)
            else:
                v, f = active_func(t, kappa, theta0, delta)
            U[i] = v
            tau[i] = f
        return dict(U=U, tau=tau)

    def _set_dihedral_params(
            self, name, kappa, theta0, func=None, delta=None):
        """Set a table and retain its physical coefficients for diagnostics."""
        self.dtable.params[name] = self._eval_dihedral_table(
            kappa, theta0, func=func, delta=delta)
        if not hasattr(self, '_dihedral_live_coefficients'):
            self._dihedral_live_coefficients = {}
        self._dihedral_live_coefficients[name] = {
            'kappa': float(kappa),
            'theta0': float(theta0),
            'delta': None if delta is None else float(delta),
        }

    def _set_xo_strain_dihedrals(self, kappa, theta0, func, delta=None):
        '''Give every generated crossover-strain type its own equilibrium angle.

        theta0(junction) = shared theta0 - scale * strain(junction). The types
        exist only when the exp-214 rule is enabled, so with the rule off this
        is a no-op and every crossover keeps the single shared 'b-b-cross-dihedral'
        coefficient it has always had.
        '''
        if self.xo_strain_phi_scale is None:
            return
        for name, strain_rad in self.xo_strain_type_values.items():
            local_theta0 = theta0 - self.xo_strain_phi_scale * strain_rad
            local_kappa = kappa
            indel_scale = getattr(self, 'xo_indel_phi_scale', None)
            del_scale = getattr(self, 'xo_del_phi_scale', None)
            ins_scale = getattr(self, 'xo_ins_phi_scale', None)
            indel_k = getattr(self, 'xo_indel_k', None)
            conserve_bg = bool(getattr(self, 'xo_indel_conserve_bg', False))
            deadband_deg = float(getattr(self, 'xo_indel_deadband_deg', 0.0) or 0.0)
            deadband_rad = math.radians(deadband_deg) if deadband_deg > 0.0 else 0.0
            indel_rad = getattr(self, 'xo_indel_type_values', {}).get(name, 0.0)
            if indel_rad:
                eff_scale = indel_scale
                if indel_rad < 0 and del_scale is not None:
                    eff_scale = del_scale
                elif indel_rad > 0 and ins_scale is not None:
                    eff_scale = ins_scale
                eff_indel_rad = (
                    math.copysign(max(0.0, abs(indel_rad) - deadband_rad), indel_rad)
                    if deadband_rad > 0.0 else indel_rad)
                if deadband_rad > 0.0 and eff_indel_rad == 0.0:
                    lattice_rad = strain_rad - indel_rad
                    local_theta0 = theta0 - self.xo_strain_phi_scale * lattice_rad
                    local_kappa = kappa
                else:
                    if indel_k is not None:
                        local_kappa = float(indel_k)
                    if conserve_bg and local_kappa > 0.0:
                        lattice_rad = strain_rad - indel_rad
                        bg_theta0 = theta0 - self.xo_strain_phi_scale * lattice_rad
                        active_indel_scale = (
                            self.xo_strain_phi_scale if eff_scale is None else float(eff_scale))
                        bg_ratio = min(1.0, float(kappa) / local_kappa)
                        local_theta0 = bg_ratio * bg_theta0 - active_indel_scale * eff_indel_rad
                    elif deadband_rad > 0.0:
                        lattice_rad = strain_rad - indel_rad
                        active_indel_scale = (
                            self.xo_strain_phi_scale if eff_scale is None else float(eff_scale))
                        local_theta0 = (theta0 - self.xo_strain_phi_scale * lattice_rad
                                        - active_indel_scale * eff_indel_rad)
                    elif eff_scale is not None:
                        local_theta0 -= (eff_scale - self.xo_strain_phi_scale) * indel_rad
            single_strain_factor = getattr(self, 'xo_single_strain_factor', None)
            if (single_strain_factor is not None and
                    name in getattr(self, 'xo_single_types', ())):
                s_factor = float(single_strain_factor)
                local_theta0 = theta0 + s_factor * (local_theta0 - theta0)
                local_kappa = float(kappa) + s_factor * (float(local_kappa) - float(kappa))
            single_k_factor = getattr(self, 'xo_single_k_factor', None)
            if (single_k_factor is not None and
                    name in getattr(self, 'xo_single_types', ())):
                local_kappa = float(local_kappa) * float(single_k_factor)
            self._set_dihedral_params(
                name, local_kappa, local_theta0, func=func, delta=delta)
            if indel_rad:
                print('[xo-indel-live] type=%s kappa=%.10g theta0_rad=%.10g '
                      'indel_rad=%.10g eff_scale=%s legacy_scale=%.10g conserve_bg=%s' %
                      (name, local_kappa, local_theta0, indel_rad,
                       'None' if eff_scale is None else ('%.10g' % eff_scale),
                       self.xo_strain_phi_scale, conserve_bg), flush=True)

    def set_harmonic_dihedrals(self, spring_constant=1000.0):
        '''
        Set harmonic dihedral
        '''
        self._dihedral_width = 10000
        self.dtable = md.dihedral.Table(width=self._dihedral_width)
        self._dihedral_live_coefficients = {}
        self._set_dihedral_params(
            'backbone-dihedral-near',
            spring_constant, self.origami.angle_per_bp)
        self._set_dihedral_params(
            'backbone-dihedral-far',
            spring_constant, self.origami.angle_per_bp)
        self._set_dihedral_params(
            'b-b-cross-dihedral', spring_constant, 0.0)
        self._set_xo_strain_dihedrals(
            spring_constant, 0.0, self.dihedral_func)
        self._set_dihedral_params(
            'backbone-dihedral-near-nick',
            spring_constant * self.nick_factor, self.origami.angle_per_bp)
        self._set_dihedral_params(
            'backbone-dihedral-far-nick',
            spring_constant * self.nick_factor, self.origami.angle_per_bp)

    def update_harmonic_dihedrals(self, spring_constant=1000):
        '''
        Update harmonic dihedrals
        '''
        self._set_dihedral_params(
            'backbone-dihedral-near',
            spring_constant, self.origami.angle_per_bp)
        self._set_dihedral_params(
            'backbone-dihedral-far',
            spring_constant, self.origami.angle_per_bp)
        self._set_dihedral_params(
            'b-b-cross-dihedral', spring_constant, 0.0)
        self._set_xo_strain_dihedrals(
            spring_constant, 0.0, self.dihedral_func)
        self._set_dihedral_params(
            'backbone-dihedral-near-nick',
            spring_constant * self.nick_factor, self.origami.angle_per_bp)
        self._set_dihedral_params(
            'backbone-dihedral-far-nick',
            spring_constant * self.nick_factor, self.origami.angle_per_bp)

    def update_harmonic_dihedral(self, dihedral_name, spring_constant=None, dihedral_angle=None):
        '''
        Update harmonic angle
        '''
        if spring_constant is not None and dihedral_angle is not None:
            self._set_dihedral_params(
                dihedral_name, spring_constant, dihedral_angle)

    def params_to_harmonic_dihedrals(self):
        '''
        Update harmonic dihedral parameters from sim params
        '''
        self._set_dihedral_params(
            'backbone-dihedral-near',
            self.sim_params['backbone-dihedral']['k'],
            self.sim_params['backbone-dihedral']['r0'])
        self._set_dihedral_params(
            'backbone-dihedral-far',
            self.sim_params['backbone-dihedral']['k'],
            self.sim_params['backbone-dihedral']['r0'])
        # The crossover may select its own soft-capped callback.
        xo_func = (self.xo_dihedral_func
                   if self.xo_dihedral_func is not None
                   else self.dihedral_func)
        xo_delta = (self.sim_params['b-b-cross-dihedral']['delta']
                    if self.xo_dihedral_func is not None else None)
        self._set_dihedral_params(
            'b-b-cross-dihedral',
            self.sim_params['b-b-cross-dihedral']['k'],
            self.sim_params['b-b-cross-dihedral']['r0'],
            func=xo_func, delta=xo_delta)
        self._set_xo_strain_dihedrals(
            self.sim_params['b-b-cross-dihedral']['k'],
            self.sim_params['b-b-cross-dihedral']['r0'],
            xo_func, xo_delta)
        self._set_dihedral_params(
            'backbone-dihedral-near-nick',
            self.sim_params['backbone-dihedral-nick']['k'],
            self.sim_params['backbone-dihedral-nick']['r0'])
        self._set_dihedral_params(
            'backbone-dihedral-far-nick',
            self.sim_params['backbone-dihedral-nick']['k'],
            self.sim_params['backbone-dihedral-nick']['r0'])

    def disable_harmonic_dihedrals(self):
        '''
        Disable harmonic dihedrals
        '''
        self._disabled_forces.add(id(self.dtable))
        integrator = self.simulation.operations.integrator
        if integrator is not None and self.dtable in integrator.forces:
            integrator.forces.remove(self.dtable)

    def enable_harmonic_dihedrals(self):
        '''
        Enable harmonic dihedrals
        '''
        self._disabled_forces.discard(id(self.dtable))
        integrator = self.simulation.operations.integrator
        if integrator is not None and self.dtable not in integrator.forces:
            integrator.forces.append(self.dtable)

    def disable_near_backbone_dihedrals(self):
        '''
        Disable near-backbone dihedrals
        '''
        self._set_dihedral_params(
            'backbone-dihedral-near',
            0.0, self.sim_params['backbone-dihedral']['r0'])
        self._set_dihedral_params(
            'backbone-dihedral-near-nick',
            0.0, self.sim_params['backbone-dihedral-nick']['r0'])

    def disable_backbone_dihedrals(self):
        """Disable every near/far backbone and nick dihedral live table."""
        for name, param_name in (
                ('backbone-dihedral-near', 'backbone-dihedral'),
                ('backbone-dihedral-far', 'backbone-dihedral'),
                ('backbone-dihedral-near-nick', 'backbone-dihedral-nick'),
                ('backbone-dihedral-far-nick', 'backbone-dihedral-nick')):
            self._set_dihedral_params(
                name, 0.0, self.sim_params[param_name]['r0'])

    def enable_near_backbone_dihedrals(self):
        '''
        Enable near-backbone dihedrals
        '''
        self._set_dihedral_params(
            'backbone-dihedral-near',
            self.sim_params['backbone-dihedral']['k'],
            self.sim_params['backbone-dihedral']['r0'])
        self._set_dihedral_params(
            'backbone-dihedral-near-nick',
            self.sim_params['backbone-dihedral-nick']['k'],
            self.sim_params['backbone-dihedral-nick']['r0'])
