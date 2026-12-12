#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Harmonic Bonds Mixin for Rigid Body Simulation
HOOMD 7.1 compatible (migrated from 2.9.7)
"""

from hoomd import md


class RBHarmonicBondsMixin:
    """Manages harmonic bond potentials for RB simulation"""

    def set_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=100.0):
        '''
        Set harmonic bonds
        '''
        self.harmonic_bond = md.bond.Harmonic()
        self.harmonic_bond.params['interbody'] = dict(k=soft_spring_constant, r0=0.68)
        self.harmonic_bond.params['p-b'] = dict(k=rigid_spring_constant, r0=1.0)

    def params_to_harmonic_bonds(self):
        '''
        Update harmonic bond parameters from the sim params dictionary
        '''
        self.harmonic_bond.params['interbody'] = dict(k=self.sim_params['interbody']['k'],
                                                       r0=self.sim_params['interbody']['r0'])
        self.harmonic_bond.params['p-b'] = dict(k=self.sim_params['p-b']['k'],
                                                 r0=self.sim_params['p-b']['r0'])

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

    def update_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=100.0):
        '''
        Update harmonic bonds
        '''
        self.harmonic_bond.params['interbody'] = dict(k=soft_spring_constant, r0=0.68)
        self.harmonic_bond.params['p-b'] = dict(k=rigid_spring_constant, r0=1.0)
