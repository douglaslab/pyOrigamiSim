#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pair potentials for the HOOMD 7 rigid-body simulation."""

import math
import os
import numpy as np
import hoomd
from hoomd import md
import origamitools.misctools as misctools


def _is_gpu_device(simulation):
    """Return whether *simulation* is attached to a HOOMD GPU device."""
    return isinstance(simulation.device, hoomd.device.GPU)


class RBPairPotentialsMixin:
    """Manages LJ and Gaussian pair potentials for RB simulation"""

    def _assess_phase_feasibility(self, box_dims, gauss_sigma=10.0):
        '''
        Pre-flight check: estimate whether pair potentials can run in this box
        without exceeding GPU memory. Returns (feasible, score, details).

        The memory bottleneck is the stencil nlist, whose cost scales as
        n_cells × stencil_volume. Large rigid bodies (max_d_comp) inflate the
        stencil search radius far beyond the pair r_cut, creating huge stencils
        relative to the cell grid.

        Empirically calibrated: Castro_1 (score ~4M) OOMs on 24GB GPU.
        Threshold of 2M provides a conservative safety margin.
        '''
        N = self.simulation.state.N_particles
        max_d_comp = self.get_max_rigid_body_diameter()
        r_cut = 3.0 * gauss_sigma
        r_buff = 0.4
        rmax = r_cut + r_buff + 0.5 * max_d_comp

        cell_width = r_cut + r_buff
        n_cells = 1
        for L in box_dims:
            n_cells *= max(3, int(L / cell_width))
        stencil_r = math.ceil(rmax / cell_width)
        stencil_vol = (2 * stencil_r + 1) ** 3

        memory_score = n_cells * stencil_vol
        feasible = memory_score < 2_000_000

        details = {
            'n_cells': n_cells, 'stencil_vol': stencil_vol,
            'rmax': rmax, 'max_d_comp': max_d_comp,
            'memory_score': memory_score
        }
        return feasible, memory_score, details

    def _choose_nlist(self, particle_density, label=''):
        '''
        Choose neighbor list algorithm based on density.
        Original HOOMD 2.9.7 heuristic: stencil for dense, tree for sparse.

        ``ORIGAMISIM_RB_NLIST=cell|tree`` is a diagnostic override used to
        isolate engine-specific neighbor-list failures. ``auto`` routes
        designs with retained extreme insertions to Tree, whose storage does
        not scale with the insertion-inflated Cell stencil. Extreme unpaired
        loops omitted by policy do not trigger this route. ``auto`` also
        routes to Tree when the pre-flight Cell memory estimate is high
        (sparse designs with large rigid bodies). Otherwise CPU
        preserves the density heuristic and GPU uses Cell because HOOMD 7.1's
        Tree LBVH body-filter traversal can fail for small rigid-body designs.
        '''
        exclusions = ['bond', 'angle', 'body']
        requested = os.environ.get(
            'ORIGAMISIM_RB_NLIST', 'auto').strip().lower()
        if requested not in ('auto', 'cell', 'tree'):
            raise ValueError(
                'ORIGAMISIM_RB_NLIST must be auto, cell, or tree')
        extreme_report = getattr(
            getattr(self, 'origami', None),
            'extreme_insertion_report', {}) or {}
        retained_extreme_sites = (
            extreme_report.get('detected_sites', 0)
            - extreme_report.get('omitted_sites', 0))
        high_memory_auto_tree = (
            requested == 'auto'
            and getattr(self, '_pair_memory_high', False))
        extreme_auto_tree = (
            requested == 'auto'
            and (retained_extreme_sites > 0 or high_memory_auto_tree))
        gpu_auto_fallback = (
            requested == 'auto'
            and not extreme_auto_tree
            and _is_gpu_device(self.simulation))
        if (requested == 'cell'
                or gpu_auto_fallback
                or (requested == 'auto'
                    and not extreme_auto_tree
                    and particle_density > self.density_cutoff)):
            # HOOMD 7's Stencil requires a model-dependent cell_width. Cell is
            # the direct, parameter-free dense-system replacement here.
            reason = (
                'GPU Tree body-filter workaround'
                if gpu_auto_fallback else 'request=%s' % requested)
            misctools.color_print(
                'RB %s neighbor list: Cell (%s)' % (label, reason))
            return md.nlist.Cell(buffer=0.4, exclusions=exclusions)
        if high_memory_auto_tree:
            reason = 'automatic route, Cell memory estimate is high'
        elif extreme_auto_tree:
            reason = 'automatic extreme-insertion route'
        else:
            reason = 'request=%s' % requested
        misctools.color_print(
            'RB %s neighbor list: Tree (%s)' % (label, reason))
        return md.nlist.Tree(buffer=0.4, exclusions=exclusions)

    def _initialize_pair_table(self, potential, params):
        """Initialize every unordered particle-type pair explicitly.

        Since HOOMD 6, a key containing two type sequences performs pairwise
        assignment instead of the Cartesian product used by older ports.
        """
        for index, type_a in enumerate(self.particle_types):
            for type_b in self.particle_types[index:]:
                pair = (type_a, type_b)
                potential.params[pair] = dict(params)
                potential.r_cut[pair] = 0

    def _compute_lj_ramp(self):
        '''
        Compute adaptive LJ epsilon ramp based on max rigid body diameter.
        Larger bodies need finer steps and smaller dt to prevent particles
        from escaping the box. For d_comp > 80nm, use very conservative dt
        throughout — a GPU nlist crash from particle escape is unrecoverable
        (corrupts CUDA state for the rest of the process).
        '''
        max_d_comp = self.get_max_rigid_body_diameter()
        if max_d_comp > 80:
            # Ultra-conservative: large-body validation remained stable through
            # epsilon=0.75 at 1e-5, then escaped the box exactly when the old
            # schedule increased dt fivefold at epsilon=0.9. Keep the measured
            # stable timestep through full-strength LJ.
            ramp = [0.001, 0.005, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2,
                    0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0]
            dt =   [1e-6,  1e-6,  1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5,
                    1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5]
        elif max_d_comp > 50:
            ramp = [0.001, 0.005, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
            dt =   [1e-6,  1e-6,  1e-5, 3e-5, 3e-5, 5e-5, 5e-5, 5e-5, 5e-5, 5e-5, 1e-4, 1e-4]
        elif max_d_comp > 20:
            ramp = [0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
            dt =   [1e-6,  1e-5, 3e-5, 5e-5, 5e-5, 5e-5, 5e-5, 1e-4, 1e-4]
        else:
            ramp = [0.001, 0.01, 0.1, 0.5, 1.0]
            dt =   [1e-6,  1e-5, 5e-5, 1e-4, 1e-4]
        return ramp, dt

    def set_lj_potentials(self, sigma=1.0, epsilon=1.0):
        '''
        Set LJ potentials - For the hardwall, sigma is equivalent to diameter of the particle
        '''

        # Get particle density
        particle_density = self.get_particle_density()

        misctools.color_print('Particle density is %.2f' % (particle_density))

        # Set neighbor list
        self.nl_lj = self._choose_nlist(particle_density, 'LJ')

        # Save sigma value
        self.lj_sigma   = {'p-p': self.sim_params['lj-p-p']['r0'],
                           'b-b': self.sim_params['lj-b-b']['r0'],
                           'p-b': self.sim_params['lj-p-b']['r0']}

        self.lj_epsilon = {'p-p': self.sim_params['lj-p-p']['k'],
                           'b-b': self.sim_params['lj-b-b']['k'],
                           'p-b': self.sim_params['lj-p-b']['k']}

        # Maximum sigma value in the system
        max_sigma = max(self.lj_sigma.values())

        # Prepare LJ potential
        self.lj_potential = md.pair.LJ(nlist=self.nl_lj,
                                        default_r_cut=max_sigma*2.0**(1.0/6),
                                        mode='shift')

        # Make other interactions off
        self._initialize_pair_table(
            self.lj_potential, dict(epsilon=0.0, sigma=max_sigma))

        self.lj_potential.params[('phosphate', 'phosphate')] = dict(
            epsilon=self.lj_epsilon['p-p'], sigma=self.lj_sigma['p-p'])
        self.lj_potential.r_cut[('phosphate', 'phosphate')] = self.lj_sigma['p-p']*2.0**(1.0/6)

        self.lj_potential.params[('base', 'phosphate')] = dict(
            epsilon=self.lj_epsilon['p-b'], sigma=self.lj_sigma['p-b'])
        self.lj_potential.r_cut[('base', 'phosphate')] = self.lj_sigma['p-b']*2.0**(1.0/6)

        if self.lj_sigma['b-b'] > 0 and self.lj_epsilon['b-b'] != 0:
            self.lj_potential.params[('base', 'base')] = dict(
                epsilon=self.lj_epsilon['b-b'],
                sigma=self.lj_sigma['b-b'])
            self.lj_potential.r_cut[('base', 'base')] = (
                self.lj_sigma['b-b'] * 2.0**(1.0/6))
        else:
            self.lj_potential.params[('base', 'base')] = dict(
                epsilon=0.0, sigma=max_sigma)
            self.lj_potential.r_cut[('base', 'base')] = 0

    def update_lj_potentials(self, sigma=1.0, epsilon=1.0):
        '''
        Update LJ potentials - For the hardwall, sigma is equivalent to diameter of the particle
        '''
        self.lj_potential.params[('phosphate', 'phosphate')] = dict(
            epsilon=epsilon, sigma=sigma)
        self.lj_potential.r_cut[('phosphate', 'phosphate')] = sigma*2.0**(1.0/6)

        self.lj_potential.params[('base', 'phosphate')] = dict(
            epsilon=epsilon, sigma=sigma)
        self.lj_potential.r_cut[('base', 'phosphate')] = sigma*2.0**(1.0/6)

        # ``lj-b-b`` is optional (r0=0 disables it), but when enabled it must
        # follow the same staging ramp as the other LJ pairs. Leaving it at the
        # full user coefficient while p-p/p-b were ramped created an accidental
        # base-only force-field phase.
        if self.lj_sigma['b-b'] > 0 and self.lj_epsilon['b-b'] != 0:
            self.lj_potential.params[('base', 'base')] = dict(
                epsilon=epsilon, sigma=sigma)
            self.lj_potential.r_cut[('base', 'base')] = (
                sigma * 2.0**(1.0/6))
        else:
            safe_sigma = max(self.lj_sigma.values())
            self.lj_potential.params[('base', 'base')] = dict(
                epsilon=0.0, sigma=safe_sigma)
            self.lj_potential.r_cut[('base', 'base')] = 0

    def params_to_lj_potentials(self):
        '''
        Update LJ potentials - For the hardwall, sigma is equivalent to diameter of the particle
        '''

        # Save sigma value
        self.lj_sigma   = {'p-p': self.sim_params['lj-p-p']['r0'],
                           'b-b': self.sim_params['lj-b-b']['r0'],
                           'p-b': self.sim_params['lj-p-b']['r0']}

        self.lj_epsilon = {'p-p': self.sim_params['lj-p-p']['k'],
                           'b-b': self.sim_params['lj-b-b']['k'],
                           'p-b': self.sim_params['lj-p-b']['k']}

        self.lj_potential.params[('phosphate', 'phosphate')] = dict(
            epsilon=self.lj_epsilon['p-p'], sigma=self.lj_sigma['p-p'])
        self.lj_potential.r_cut[('phosphate', 'phosphate')] = self.lj_sigma['p-p']*2.0**(1.0/6)

        self.lj_potential.params[('base', 'phosphate')] = dict(
            epsilon=self.lj_epsilon['p-b'], sigma=self.lj_sigma['p-b'])
        self.lj_potential.r_cut[('base', 'phosphate')] = self.lj_sigma['p-b']*2.0**(1.0/6)

        safe_sigma = max(self.lj_sigma.values())
        if self.lj_sigma['b-b'] > 0 and self.lj_epsilon['b-b'] != 0:
            self.lj_potential.params[('base', 'base')] = dict(
                epsilon=self.lj_epsilon['b-b'],
                sigma=self.lj_sigma['b-b'])
            self.lj_potential.r_cut[('base', 'base')] = (
                self.lj_sigma['b-b'] * 2.0**(1.0/6))
        else:
            self.lj_potential.params[('base', 'base')] = dict(
                epsilon=0.0, sigma=safe_sigma)
            self.lj_potential.r_cut[('base', 'base')] = 0

    def set_gauss_potentials(self, sigma=3.0, epsilon=10.0):

        # Get particle density
        particle_density = self.get_particle_density()

        misctools.color_print('Particle density is %.2f' % (particle_density))

        # Set neighbor list
        self.nl_gauss = self._choose_nlist(particle_density, 'Gauss')

        # Save sigma value
        self.gauss_sigma   = sigma
        self.gauss_epsilon = epsilon

        # Prepare Gaussian potential
        self.gauss_potential = md.pair.Gaussian(nlist=self.nl_gauss,
                                                default_r_cut=3.0*sigma,
                                                default_r_on=3.0*sigma,
                                                mode='xplor')

        # Make other interactions off
        self._initialize_pair_table(
            self.gauss_potential, dict(epsilon=0.0, sigma=sigma))

        self.gauss_potential.params[('phosphate', 'phosphate')] = dict(
            epsilon=epsilon, sigma=sigma)
        self.gauss_potential.r_cut[('phosphate', 'phosphate')] = 3.0*sigma

        self.gauss_potential.params[('base', 'phosphate')] = dict(
            epsilon=epsilon, sigma=sigma)
        self.gauss_potential.r_cut[('base', 'phosphate')] = 3.0*sigma

    def update_gauss_potentials(self, sigma=3.0, epsilon=1000.0):
        '''
        Update gauss potentials
        '''
        self.gauss_potential.params[('phosphate', 'phosphate')] = dict(
            epsilon=epsilon, sigma=sigma)
        self.gauss_potential.r_cut[('phosphate', 'phosphate')] = 3.0*sigma

        self.gauss_potential.params[('base', 'phosphate')] = dict(
            epsilon=epsilon, sigma=sigma)
        self.gauss_potential.r_cut[('base', 'phosphate')] = 3.0*sigma

    def disable_gauss_potentials(self):
        '''
        Disable gauss potential
        '''
        self._disabled_forces.add(id(self.gauss_potential))
        integrator = self.simulation.operations.integrator
        if integrator is not None and self.gauss_potential in integrator.forces:
            integrator.forces.remove(self.gauss_potential)

    def disable_lj_potentials(self):
        '''
        Disable lj potentials
        '''
        self._disabled_forces.add(id(self.lj_potential))
        integrator = self.simulation.operations.integrator
        if integrator is not None and self.lj_potential in integrator.forces:
            integrator.forces.remove(self.lj_potential)
