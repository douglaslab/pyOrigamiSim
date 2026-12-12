#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dummy Bonds and Special Pairs Mixin for Rigid Body Simulation
HOOMD 7.1 compatible (migrated from 2.9.7)
"""

from hoomd import md


class RBDummyBondsMixin:
    """Manages dummy bonds and special pair potentials for RB simulation"""

    def set_dummy_bonds(self, bond_name='dummy-rb', spring_constant=100, r0_constant=50):
        '''
        Set dummy harmonic bonds
        '''
        self.dummy_spring_constant = spring_constant
        self.dummy_r0_constant     = r0_constant
        self.harmonic_bond.params[bond_name] = dict(k=spring_constant, r0=r0_constant)

    def set_special_harmonic_bonds(self, bond_name='rb-rb-harmonic', spring_constant=100, r0_constant=50):
        '''
        Set dummy harmonic bonds
        '''
        self.special_spring_constant = spring_constant
        self.special_r0_constant     = r0_constant
        self.harmonic_bond.params[bond_name] = dict(k=spring_constant, r0=r0_constant)

    def set_special_pair_bonds(self, epsilon=1.0, sigma=50.0):
        '''
        Create special bonds
        '''
        self.special_lj_sigma   = sigma
        self.special_lj_epsilon = epsilon
        self.special_lj         = md.special_pair.LJ()
        self.special_lj.params['rb-rb-pair'] = dict(
            epsilon=epsilon, sigma=sigma, alpha=0.0)
        self.special_lj.params['rb-ss-pair'] = dict(
            epsilon=epsilon, sigma=sigma, alpha=0.0)
        self.special_lj.params['ss-ss-pair'] = dict(
            epsilon=epsilon, sigma=sigma, alpha=0.0)
        self.special_lj.r_cut['rb-rb-pair'] = sigma
        self.special_lj.r_cut['rb-ss-pair'] = sigma
        self.special_lj.r_cut['ss-ss-pair'] = sigma

    def update_special_pair_bonds(self, pair_name='rb-rb-pair', epsilon=1.0, sigma=50.0):
        '''
        Set dummy harmonic bonds
        '''
        self.special_lj_sigma   = sigma
        self.special_lj_epsilon = epsilon
        self.special_lj.params[pair_name] = dict(
            epsilon=epsilon, sigma=sigma, alpha=0.0)
        self.special_lj.r_cut[pair_name] = sigma

    def disable_special_pair_bonds(self):
        '''
        Disable special bonds
        '''
        self._disabled_forces.add(id(self.special_lj))
        integrator = self.simulation.operations.integrator
        if integrator is not None and self.special_lj in integrator.forces:
            integrator.forces.remove(self.special_lj)
