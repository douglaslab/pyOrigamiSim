#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Harmonic bonds for the HOOMD 7 UC3B simulation."""

import math

from hoomd import md


class CGHarmonicBondsMixin:
    """UC3B harmonic bond management for HOOMD 7."""

    def _set_xo_strain_bonds(self, k, r0):
        """Set phase-keyed crossover distances around the shared rest length."""
        if self.xo_strain_r0_scale is None:
            return
        self.xo_strain_bond_r0_values = {}
        for name, strain_deg in self.xo_strain_bond_type_values.items():
            local_r0 = r0 + self.xo_strain_r0_scale * strain_deg
            if not math.isfinite(local_r0) or local_r0 <= 0:
                raise ValueError(
                    "phase-keyed crossover r0 must be finite and positive: "
                    "%s=%r (shared=%r, scale=%r, strain_deg=%r)" %
                    (name, local_r0, r0, self.xo_strain_r0_scale,
                     strain_deg))
            self.harmonic_bond.params[name] = dict(k=k, r0=local_r0)
            self.xo_strain_bond_r0_values[name] = local_r0

    def log_xo_strain_bond_state(self, tag):
        """Print the values most recently pushed to the live bond table."""
        if self.xo_strain_r0_scale is None:
            return
        values = ", ".join(
            "%s=%.10g" % (name.rsplit("-", 1)[-1], r0)
            for name, r0 in sorted(self.xo_strain_bond_r0_values.items()))
        print("[xo-strain-r0-live] at=%s scale_nm_per_deg=%+.10g "
              "types=%d r0_nm={%s}" %
              (tag, self.xo_strain_r0_scale,
               len(self.xo_strain_bond_r0_values), values), flush=True)

    def _set_base_core(self):
        '''Repulsive core between stacked bases, as a special-pair WCA.'''
        self.special_lj = None
        state = self.simulation.state
        if state is None or 'b-b-core' not in state.special_pair_types:
            return
        core = self.sim_params['b-b-core']
        self.special_lj = md.special_pair.LJ()
        self.special_lj.params['b-b-core'] = dict(
            epsilon=core['k'], sigma=core['r0'])
        self.special_lj.r_cut['b-b-core'] = core['r0'] * 2.0**(1.0 / 6)

    def set_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=1000.0):
        '''
        Set harmonic bonds
        '''
        self.harmonic_bond = md.bond.Harmonic()
        self._set_base_core()
        self.harmonic_bond.params['p-p-rigid-near'] = dict(k=rigid_spring_constant, r0=0.680)
        self.harmonic_bond.params['p-p-rigid-far'] = dict(k=rigid_spring_constant, r0=0.680)

        self.harmonic_bond.params['p-p-cross'] = dict(k=soft_spring_constant, r0=0.680)
        self.harmonic_bond.params['p-p-soft-far'] = dict(k=soft_spring_constant, r0=0.680)
        self.harmonic_bond.params['p-p-soft-near'] = dict(k=soft_spring_constant, r0=0.680)
        self.harmonic_bond.params['b-b-far'] = dict(k=rigid_spring_constant, r0=0.340)
        self.harmonic_bond.params['b-b-near'] = dict(k=rigid_spring_constant, r0=0.340)
        self.harmonic_bond.params['p-b'] = dict(k=rigid_spring_constant, r0=1.000)

        self.harmonic_bond.params['b-b-cross'] = dict(k=soft_spring_constant, r0=3.000)
        self._set_xo_strain_bonds(soft_spring_constant, 3.000)
        if getattr(self, 'pb_diag_step', 0) > 0:
            diag_r0 = self.sim_params.get('p-b-diag', {}).get('r0', 1.174)
            self.harmonic_bond.params['p-b-diag'] = dict(k=0.0, r0=diag_r0)
        if getattr(self, 'pb_strained_bond_count', 0) > 0:
            self.harmonic_bond.params['p-b-strained'] = dict(k=rigid_spring_constant, r0=1.000)

    def update_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=1000.0):
        '''
        Set harmonic bonds
        '''
        self.harmonic_bond.params['p-p-rigid-near'] = dict(k=rigid_spring_constant, r0=0.680)
        self.harmonic_bond.params['p-p-rigid-far'] = dict(k=rigid_spring_constant, r0=0.680)

        self.harmonic_bond.params['p-p-cross'] = dict(k=soft_spring_constant, r0=0.680)
        self.harmonic_bond.params['p-p-soft-far'] = dict(k=soft_spring_constant, r0=0.680)
        self.harmonic_bond.params['p-p-soft-near'] = dict(k=soft_spring_constant, r0=0.680)
        self.harmonic_bond.params['b-b-near'] = dict(k=rigid_spring_constant, r0=0.340)
        self.harmonic_bond.params['b-b-far'] = dict(k=rigid_spring_constant, r0=0.340)
        self.harmonic_bond.params['p-b'] = dict(k=rigid_spring_constant, r0=1.000)

        self.harmonic_bond.params['b-b-cross'] = dict(k=soft_spring_constant, r0=3.000)
        self._set_xo_strain_bonds(soft_spring_constant, 3.000)
        if getattr(self, 'pb_diag_step', 0) > 0:
            diag_r0 = self.sim_params.get('p-b-diag', {}).get('r0', 1.174)
            self.harmonic_bond.params['p-b-diag'] = dict(k=0.0, r0=diag_r0)
        if getattr(self, 'pb_strained_bond_count', 0) > 0:
            self.harmonic_bond.params['p-b-strained'] = dict(k=rigid_spring_constant, r0=1.000)

    def update_harmonic_bond(self, bond_name, spring_constant=None, spring_distance=None):
        '''
        Update single harmonic bond
        '''
        current = dict(self.harmonic_bond.params[bond_name])
        if spring_constant is not None:
            current['k'] = spring_constant
        if spring_distance is not None:
            current['r0'] = spring_distance
        self.harmonic_bond.params[bond_name] = current

    def params_to_harmonic_bonds(self):
        '''
        Update harmonic bond parameters from the sim params dictionary
        '''
        self.harmonic_bond.params['p-p-rigid-near'] = dict(k=self.sim_params['p-p-rigid']['k'],
                                                            r0=self.sim_params['p-p-rigid']['r0'])
        self.harmonic_bond.params['p-p-rigid-far'] = dict(k=self.sim_params['p-p-rigid']['k'],
                                                           r0=self.sim_params['p-p-rigid']['r0'])

        self.harmonic_bond.params['p-p-cross'] = dict(k=self.sim_params['p-p-cross']['k'],
                                                       r0=self.sim_params['p-p-cross']['r0'])
        self.harmonic_bond.params['p-p-soft-far'] = dict(k=self.sim_params['p-p-soft']['k'],
                                                          r0=self.sim_params['p-p-soft']['r0'])
        self.harmonic_bond.params['p-p-soft-near'] = dict(k=self.sim_params['p-p-soft']['k'],
                                                           r0=self.sim_params['p-p-soft']['r0'])
        self.harmonic_bond.params['b-b-far'] = dict(k=self.sim_params['b-b']['k'],
                                                     r0=self.sim_params['b-b']['r0'])
        self.harmonic_bond.params['b-b-near'] = dict(k=self.sim_params['b-b']['k'],
                                                      r0=self.sim_params['b-b']['r0'])
        if getattr(self, 'special_lj', None) is not None:
            core = self.sim_params['b-b-core']
            self.special_lj.params['b-b-core'] = dict(
                epsilon=core['k'], sigma=core['r0'])
            self.special_lj.r_cut['b-b-core'] = core['r0'] * 2.0**(1.0 / 6)
        self.harmonic_bond.params['p-b'] = dict(k=self.sim_params['p-b']['k'],
                                                 r0=self.sim_params['p-b']['r0'])

        self.harmonic_bond.params['b-b-cross'] = dict(k=self.sim_params['b-b-cross']['k'],
                                                       r0=self.sim_params['b-b-cross']['r0'])
        self._set_xo_strain_bonds(
            self.sim_params['b-b-cross']['k'],
            self.sim_params['b-b-cross']['r0'])
        if getattr(self, 'pb_diag_step', 0) > 0:
            pbd = self.sim_params['p-b-diag']
            self.harmonic_bond.params['p-b-diag'] = dict(k=pbd['k'], r0=pbd['r0'])
            if getattr(self, 'pb_strained_bond_count', 0) > 0:
                self.harmonic_bond.params['p-b-strained'] = dict(
                    k=float(self.pb_strained_k), r0=self.sim_params['p-b']['r0'])
            print('[pb-diag-live] step=%d zone=%s n_bonds=%d k=%.10g r0=%.10g '
                  'pb_k=%.10g pb_strained_k=%s n_pb_strained=%d' % (
                      self.pb_diag_step, getattr(self, 'pb_diag_zone', 'all'),
                      getattr(self, 'pb_diag_bond_count', 0), pbd['k'], pbd['r0'],
                      self.sim_params['p-b']['k'],
                      'None' if getattr(self, 'pb_strained_k', None) is None else ('%.10g' % self.pb_strained_k),
                      getattr(self, 'pb_strained_bond_count', 0)), flush=True)

    def disable_bb_potentials(self):
        '''
        Disable all bb potentials setting spring constants to 0
        '''
        self.update_harmonic_angle('b-b-cross-angle', spring_constant=0)
        self.update_harmonic_bond('b-b-cross', spring_constant=0)

    def enable_bb_potentials(self, spring_constant=2000):
        '''
        Enable bb potentials setting the right spring constants
        '''
        self.update_harmonic_angle('b-b-cross-angle', spring_constant=spring_constant)
        self.update_harmonic_bond('b-b-cross', spring_constant=spring_constant)
