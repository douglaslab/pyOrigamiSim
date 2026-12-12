#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lennard-Jones potentials for the HOOMD 7 UC3B simulation."""

import os

from hoomd import md

import origamitools.misctools as misctools


class CGLJPotentialsMixin:
    """UC3B LJ potential management for HOOMD 7."""

    def _make_lj_neighbor_list(self, buffer):
        """Construct the requested CG list with legacy exclusions.

        Tree remains the production default. The Cell override is a diagnostic
        control for matched recovery of transition states that fail while the
        first CG neighbor list is built.
        """
        requested = os.environ.get(
            'ORIGAMISIM_CG_NLIST', 'tree').strip().lower()
        if requested not in ('cell', 'tree'):
            raise ValueError(
                'ORIGAMISIM_CG_NLIST must be cell or tree')
        constructor = (
            md.nlist.Cell if requested == 'cell' else md.nlist.Tree)
        misctools.color_print(
            'UC3B neighbor list: %s (diagnostic policy=%s)'
            % (requested, requested))
        return constructor(
            buffer=buffer,
            exclusions=['body', 'bond', 'constraint'],
            rebuild_check_delay=int(self.nlist_check_period),
            check_dist=True)

    def _active_lj_pairs(self, lj_name):
        """Yield mapped pairs whose types exist in the live snapshot.

        The design-level map always includes generic ssDNA type pairs. Fully
        duplex designs do not create those particle types. HOOMD 2 tolerated
        coefficients for absent types, while an attached HOOMD 7 TypeParameter
        correctly rejects them.
        """
        active_types = set(self.particle_types)
        for type_a, type_b in self.lj_map.get(lj_name, ()):
            if type_a in active_types and type_b in active_types:
                yield type_a, type_b

    def set_lj_potentials(self):
        '''
        Set LJ potentials - For the hardwall, sigma is equivalent to diameter of the particle
        '''
        # Use smaller r_buff to reduce neighbor list size and prevent GPU memory overflow
        # when both dihedrals and crossovers are enabled (many exclusions inflate neighbor counts)
        # r_buff reduces neighbor count significantly (scales as r^3)
        # check_period balances between safety (frequent checks) and performance
        # Defaults: r_buff=0.25, check_period=1 (configurable via -cgrbuff, -cgcheck)

        # Choose nlist parameters based on system size.
        # For large systems (extent > 50nm), the cell grid can become enormous
        # (millions of cells) because UC3B LJ sigmas are tiny (~0.3nm).
        # Increasing r_buff from 0.25 to 2.0nm makes cell_width = min_rcut + r_buff
        # larger, reducing cell count by ~20x. Tree nlist avoids cells entirely
        # but has LBVH bugs for large boxes in HOOMD 2.9.7. Use tree with
        # larger r_buff as the safest option for large systems.
        self.determine_dimensions()
        max_extent = max(self.current_Lmax) if hasattr(self, 'current_Lmax') else 0
        self._large_system = max_extent > 50.0
        r_buff = self.nlist_r_buff
        # Tree remains the default because cell nlists have GPU bugs for some
        # HOOMD 2.9.7 systems (particles can be reported out of bounds).
        # The diagnostic override retains the same large-system buffer.
        if self._large_system:
            r_buff = max(3.0, self.nlist_r_buff)
            misctools.color_print(
                'UC3B nlist: r_buff=%.1f (extent=%.1f nm)'
                % (r_buff, max_extent))
        self.nl_lj = self._make_lj_neighbor_list(r_buff)
        if self.nlist_nmax_cap > 0:
            misctools.color_print(
                'NLIST: HOOMD 7 does not expose the legacy nmax_cap; '
                'using dynamic neighbor-list storage with r_buff=%.3g' % r_buff,
                'cyan')
        if hasattr(self, 'record_nlist_provenance'):
            self.record_nlist_provenance('initialized')

        # Save sigma value
        self.lj_sigma   = {'p-p-intrin': self.sim_params['lj-p-p-intrin']['r0'],
                           'p-p-inter':  self.sim_params['lj-p-p-inter']['r0'],
                           'h-h': self.sim_params['lj-h-h']['r0'],
                           'p-b': self.sim_params['lj-p-b']['r0'],
                           'b-b': self.sim_params['lj-b-b']['r0']}

        self.lj_epsilon = {'p-p-intrin': self.sim_params['lj-p-p-intrin']['k'],
                           'p-p-inter':  self.sim_params['lj-p-p-inter']['k'],
                           'h-h': self.sim_params['lj-h-h']['k'],
                           'p-b': self.sim_params['lj-p-b']['k'],
                           'b-b': self.sim_params['lj-b-b']['k']}

        # Maximum sigma value in the system
        max_sigma = max(self.lj_sigma.values())

        # Prepare LJ potential
        self.lj_potential = md.pair.LJ(nlist=self.nl_lj,
                                        default_r_cut=max_sigma*2.0**(1.0/6),
                                        mode='shift')

        # Make all interactions off
        # HOOMD 6 changed two-sequence TypeParameter keys from a Cartesian
        # product to pairwise assignment. Set every unordered pair explicitly.
        for index, type_a in enumerate(self.particle_types):
            for type_b in self.particle_types[index:]:
                pair = (type_a, type_b)
                self.lj_potential.params[pair] = dict(
                    epsilon=0.0, sigma=max_sigma)
                self.lj_potential.r_cut[pair] = 0

        # Set LJ parameters for all pair types. For large systems, start with
        # very small epsilon but full r_cut; transitioning from r_cut=0 to the
        # real cutoff can leave HOOMD's internal neighbor-list state invalid.
        for lj_name in self.lj_map:
            sigma = self.lj_sigma[lj_name]
            r_cut = sigma * 2.0**(1.0/6)
            eps = 0.001 * self.lj_epsilon[lj_name] if self._large_system else self.lj_epsilon[lj_name]
            for type_a, type_b in self._active_lj_pairs(lj_name):
                self.lj_potential.params[(type_a, type_b)] = dict(
                    epsilon=eps, sigma=sigma)
                self.lj_potential.r_cut[(type_a, type_b)] = r_cut
        if self._large_system:
            misctools.color_print('UC3B LJ: low-epsilon init (large system)')

    def update_lj_potentials(self, lj_name, lj_epsilon, lj_sigma):
        '''
        Update lj parameters for an lj-pair
        '''
        # Set LJ parameters for all pair types
        if lj_name in self.lj_map:
            for type_a, type_b in self._active_lj_pairs(lj_name):
                self.lj_potential.params[(type_a, type_b)] = dict(
                    epsilon=lj_epsilon, sigma=lj_sigma)
                self.lj_potential.r_cut[(type_a, type_b)] = lj_sigma*2.0**(1.0/6)

    def scale_all_lj(self, fraction):
        '''
        Scale all LJ pair epsilon values by fraction (0.0 to 1.0).
        Also sets r_cut to the proper value (needed for deferred activation
        on large systems where set_lj_potentials starts with r_cut=0).
        '''
        for lj_name in self.lj_map:
            sigma = self.lj_sigma[lj_name]
            r_cut = sigma * 2.0**(1.0/6)
            for type_a, type_b in self._active_lj_pairs(lj_name):
                self.lj_potential.params[(type_a, type_b)] = dict(
                    epsilon=fraction * self.lj_epsilon[lj_name],
                    sigma=sigma)
                self.lj_potential.r_cut[(type_a, type_b)] = r_cut

    def turn_on_electrostatics(self):
        '''
        Turn on electrostatics repulsion between phosphates
        '''
        self.update_lj_potentials('p-p-intrin', self.sim_params['el-p-p']['k'], self.sim_params['el-p-p']['r0'])
        self.update_lj_potentials('p-p-inter',  self.sim_params['el-p-p']['k'], self.sim_params['el-p-p']['r0'])

    # Alias for protocol ablation experiments
    enable_electrostatics_full = turn_on_electrostatics

    def ramp_up_electrostatics(
            self, nsteps=2, simulation_steps=1e5, dt=0.001,
            box_scale=2.0, buffer_distance=10.0):
        '''
        Ramp up electrostatics gradually
        '''
        import numpy as np
        lj_r0_list = np.linspace(self.sim_params['lj-p-p-intrin']['r0'], self.sim_params['el-p-p']['r0'], num=nsteps)

        # Go through all the r0 in list
        for r0 in lj_r0_list:
            self.update_lj_potentials('p-p-intrin', self.sim_params['el-p-p']['k'], r0)
            self.update_lj_potentials('p-p-inter',  self.sim_params['el-p-p']['k'], r0)
            self.minimize(
                time_step=dt,
                nve_steps=simulation_steps,
                include_crossover=True,
                box_scale=box_scale,
                buffer_distance=buffer_distance)

    def disable_far_potentials(self):
        '''
        Disable far potentials
        '''
        self.harmonic_bond.params['b-b-far'] = dict(k=0,
                                                     r0=self.sim_params['b-b']['r0'])
        self.harmonic_bond.params['p-p-rigid-far'] = dict(k=0,
                                                           r0=self.sim_params['p-p-rigid']['r0'])
        self.harmonic_bond.params['p-p-soft-far'] = dict(k=0,
                                                          r0=self.sim_params['p-p-soft']['r0'])

        self.harmonic_angle.params['axis-angle-far'] = dict(k=0,
                                                             t0=self.sim_params['axis-angle']['r0'])
        self.harmonic_angle.params['b-b-p-angle-far'] = dict(k=0,
                                                              t0=self.sim_params['b-b-p-angle']['r0'])
        self.harmonic_angle.params['axis-angle-far-nick'] = dict(k=0,
                                                                  t0=self.sim_params['axis-angle-nick']['r0'])
        self.harmonic_angle.params['b-b-p-angle-far-nick'] = dict(k=0,
                                                                   t0=self.sim_params['b-b-p-angle-nick']['r0'])

        self._set_dihedral_params(
            'backbone-dihedral-far',
            0, self.sim_params['backbone-dihedral']['r0'])
        self._set_dihedral_params(
            'backbone-dihedral-far-nick',
            0, self.sim_params['backbone-dihedral-nick']['r0'])

    def enable_far_potentials(self):
        '''
        Enable far potentials
        '''
        self.harmonic_bond.params['b-b-far'] = dict(k=self.sim_params['b-b']['k'],
                                                     r0=self.sim_params['b-b']['r0'])
        self.harmonic_bond.params['p-p-rigid-far'] = dict(k=self.sim_params['p-p-rigid']['k'],
                                                           r0=self.sim_params['p-p-rigid']['r0'])
        self.harmonic_bond.params['p-p-soft-far'] = dict(k=self.sim_params['p-p-soft']['k'],
                                                          r0=self.sim_params['p-p-soft']['r0'])

        self.harmonic_angle.params['axis-angle-far'] = dict(k=self.sim_params['axis-angle']['k'],
                                                             t0=self.sim_params['axis-angle']['r0'])
        self.harmonic_angle.params['b-b-p-angle-far'] = dict(k=self.sim_params['b-b-p-angle']['k'],
                                                              t0=self.sim_params['b-b-p-angle']['r0'])
        self.harmonic_angle.params['axis-angle-far-nick'] = dict(k=self.sim_params['axis-angle-nick']['k'],
                                                                  t0=self.sim_params['axis-angle-nick']['r0'])
        self.harmonic_angle.params['b-b-p-angle-far-nick'] = dict(k=self.sim_params['b-b-p-angle-nick']['k'],
                                                                   t0=self.sim_params['b-b-p-angle-nick']['r0'])

        self._set_dihedral_params(
            'backbone-dihedral-far',
            self.sim_params['backbone-dihedral']['k'],
            self.sim_params['backbone-dihedral']['r0'])
        self._set_dihedral_params(
            'backbone-dihedral-far-nick',
            self.sim_params['backbone-dihedral-nick']['k'],
            self.sim_params['backbone-dihedral-nick']['r0'])

        # This call just restored the FAR nick coefficients from sim_params. In
        # 'legacy' resolution that is where near and far diverge, so the state
        # is reported here rather than only at startup.
        self.log_nick_state('post-far-ramp')

    def scale_far_bond_potentials(self, fraction):
        """Scale only the distance-bearing far bond potentials."""
        self.harmonic_bond.params['b-b-far'] = dict(k=fraction*self.sim_params['b-b']['k'],
                                                     r0=self.sim_params['b-b']['r0'])
        self.harmonic_bond.params['p-p-rigid-far'] = dict(k=fraction*self.sim_params['p-p-rigid']['k'],
                                                           r0=self.sim_params['p-p-rigid']['r0'])
        self.harmonic_bond.params['p-p-soft-far'] = dict(k=fraction*self.sim_params['p-p-soft']['k'],
                                                          r0=self.sim_params['p-p-soft']['r0'])

    def scale_far_directional_potentials(self, fraction):
        """Scale far angle and dihedral potentials without changing bonds."""
        self.harmonic_angle.params['axis-angle-far'] = dict(k=fraction*self.sim_params['axis-angle']['k'],
                                                             t0=self.sim_params['axis-angle']['r0'])
        self.harmonic_angle.params['b-b-p-angle-far'] = dict(k=fraction*self.sim_params['b-b-p-angle']['k'],
                                                              t0=self.sim_params['b-b-p-angle']['r0'])
        self.harmonic_angle.params['axis-angle-far-nick'] = dict(k=fraction*self.sim_params['axis-angle-nick']['k'],
                                                                  t0=self.sim_params['axis-angle-nick']['r0'])
        self.harmonic_angle.params['b-b-p-angle-far-nick'] = dict(k=fraction*self.sim_params['b-b-p-angle-nick']['k'],
                                                                   t0=self.sim_params['b-b-p-angle-nick']['r0'])

        self._set_dihedral_params(
            'backbone-dihedral-far',
            fraction*self.sim_params['backbone-dihedral']['k'],
            self.sim_params['backbone-dihedral']['r0'])
        self._set_dihedral_params(
            'backbone-dihedral-far-nick',
            fraction*self.sim_params['backbone-dihedral-nick']['k'],
            self.sim_params['backbone-dihedral-nick']['r0'])

    def scale_far_potentials(self, fraction):
        '''
        Set far potential spring constants to a fraction of their full values.
        Used for gradual ramp-up to prevent particle escape.
        '''
        self.scale_far_bond_potentials(fraction)
        self.scale_far_directional_potentials(fraction)
