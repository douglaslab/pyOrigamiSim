#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Harmonic Angles Mixin for UC3B Simulation
HOOMD 7.1 compatible (migrated from 2.9.7)
"""

import numpy as np
from hoomd import md


class CGHarmonicAnglesMixin:
    """UC3B harmonic angle management for HOOMD 7.1."""

    def set_harmonic_angles(self, spring_constant=1000.0):
        '''
        Set harmonic angles
        '''
        self.harmonic_angle = md.angle.Harmonic()
        self.harmonic_angle.params['p-b-p-angle'] = dict(k=spring_constant, t0=120*np.pi/180)
        self.harmonic_angle.params['axis-angle-near'] = dict(k=spring_constant, t0=np.pi)
        self.harmonic_angle.params['b-b-p-angle-near'] = dict(k=spring_constant, t0=0.5*np.pi)

        self.harmonic_angle.params['axis-angle-far'] = dict(k=spring_constant, t0=np.pi)
        self.harmonic_angle.params['b-b-p-angle-far'] = dict(k=spring_constant, t0=0.5*np.pi)

        self.harmonic_angle.params['b-b-cross-angle'] = dict(k=spring_constant, t0=0.5*np.pi)
        self.harmonic_angle.params['p-p-cross-angle-departure'] = dict(k=spring_constant, t0=50*np.pi/180)
        self.harmonic_angle.params['p-p-cross-angle-arrival'] = dict(k=spring_constant, t0=50*np.pi/180)

        self.harmonic_angle.params['axis-angle-near-nick'] = dict(k=spring_constant*self.nick_factor, t0=np.pi)
        self.harmonic_angle.params['b-b-p-angle-near-nick'] = dict(k=spring_constant*self.nick_factor, t0=0.5*np.pi)
        self.harmonic_angle.params['axis-angle-far-nick'] = dict(k=spring_constant*self.nick_factor, t0=np.pi)
        self.harmonic_angle.params['b-b-p-angle-far-nick'] = dict(k=spring_constant*self.nick_factor, t0=0.5*np.pi)

    def update_harmonic_angles(self, spring_constant=1000.0):
        '''
        Update harmonic angles
        '''
        self.harmonic_angle.params['p-b-p-angle'] = dict(k=spring_constant, t0=120*np.pi/180)
        self.harmonic_angle.params['axis-angle-near'] = dict(k=spring_constant, t0=np.pi)
        self.harmonic_angle.params['b-b-p-angle-near'] = dict(k=spring_constant, t0=0.5*np.pi)

        self.harmonic_angle.params['axis-angle-far'] = dict(k=spring_constant, t0=np.pi)
        self.harmonic_angle.params['b-b-p-angle-far'] = dict(k=spring_constant, t0=0.5*np.pi)

        self.harmonic_angle.params['b-b-cross-angle'] = dict(k=spring_constant, t0=0.5*np.pi)
        self.harmonic_angle.params['p-p-cross-angle-departure'] = dict(k=spring_constant, t0=50*np.pi/180)
        self.harmonic_angle.params['p-p-cross-angle-arrival'] = dict(k=spring_constant, t0=50*np.pi/180)

        self.harmonic_angle.params['axis-angle-near-nick'] = dict(k=spring_constant*self.nick_factor, t0=np.pi)
        self.harmonic_angle.params['b-b-p-angle-near-nick'] = dict(k=spring_constant*self.nick_factor, t0=0.5*np.pi)
        self.harmonic_angle.params['axis-angle-far-nick'] = dict(k=spring_constant*self.nick_factor, t0=np.pi)
        self.harmonic_angle.params['b-b-p-angle-far-nick'] = dict(k=spring_constant*self.nick_factor, t0=0.5*np.pi)

    def update_harmonic_angle(self, angle_name, spring_constant=None, spring_angle=None):
        '''
        Update harmonic angle
        '''
        current = dict(self.harmonic_angle.params[angle_name])
        if spring_constant is not None:
            current['k'] = spring_constant
        if spring_angle is not None:
            current['t0'] = spring_angle
        self.harmonic_angle.params[angle_name] = current

    def params_to_harmonic_angles(self):
        '''
        Update harmonic angle parameters from the sim params dictionary
        '''
        self.harmonic_angle.params['p-b-p-angle'] = dict(k=self.sim_params['p-b-p-angle']['k'],
                                                          t0=self.sim_params['p-b-p-angle']['r0'])

        self.harmonic_angle.params['axis-angle-near'] = dict(k=self.sim_params['axis-angle']['k'],
                                                              t0=self.sim_params['axis-angle']['r0'])
        self.harmonic_angle.params['b-b-p-angle-near'] = dict(k=self.sim_params['b-b-p-angle']['k'],
                                                               t0=self.sim_params['b-b-p-angle']['r0'])

        self.harmonic_angle.params['axis-angle-far'] = dict(k=self.sim_params['axis-angle']['k'],
                                                             t0=self.sim_params['axis-angle']['r0'])
        self.harmonic_angle.params['b-b-p-angle-far'] = dict(k=self.sim_params['b-b-p-angle']['k'],
                                                              t0=self.sim_params['b-b-p-angle']['r0'])

        self.harmonic_angle.params['b-b-cross-angle'] = dict(k=self.sim_params['b-b-cross-angle']['k'],
                                                              t0=self.sim_params['b-b-cross-angle']['r0'])
        self.harmonic_angle.params['p-p-cross-angle-departure'] = dict(k=self.sim_params['p-p-cross-angle-departure']['k'],
                                                                        t0=self.sim_params['p-p-cross-angle-departure']['r0'])
        self.harmonic_angle.params['p-p-cross-angle-arrival'] = dict(k=self.sim_params['p-p-cross-angle-arrival']['k'],
                                                                      t0=self.sim_params['p-p-cross-angle-arrival']['r0'])

        self.harmonic_angle.params['axis-angle-near-nick'] = dict(k=self.sim_params['axis-angle-nick']['k'],
                                                                   t0=self.sim_params['axis-angle-nick']['r0'])
        self.harmonic_angle.params['b-b-p-angle-near-nick'] = dict(k=self.sim_params['b-b-p-angle-nick']['k'],
                                                                    t0=self.sim_params['b-b-p-angle-nick']['r0'])
        self.harmonic_angle.params['axis-angle-far-nick'] = dict(k=self.sim_params['axis-angle-nick']['k'],
                                                                  t0=self.sim_params['axis-angle-nick']['r0'])
        self.harmonic_angle.params['b-b-p-angle-far-nick'] = dict(k=self.sim_params['b-b-p-angle-nick']['k'],
                                                                   t0=self.sim_params['b-b-p-angle-nick']['r0'])

    def disable_harmonic_angles(self):
        '''
        Disable harmonic angles
        '''
        self._disabled_forces.add(id(self.harmonic_angle))
        integrator = self.simulation.operations.integrator
        if integrator is not None and self.harmonic_angle in integrator.forces:
            integrator.forces.remove(self.harmonic_angle)

    def enable_harmonic_angles(self):
        '''
        Enable harmonic angles
        '''
        self._disabled_forces.discard(id(self.harmonic_angle))
        integrator = self.simulation.operations.integrator
        if integrator is not None and self.harmonic_angle not in integrator.forces:
            integrator.forces.append(self.harmonic_angle)
