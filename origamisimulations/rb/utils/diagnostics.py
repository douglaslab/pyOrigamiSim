#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnostics for the HOOMD 7 rigid-body simulation."""

import numpy as np

import origamitools.misctools as misctools


class RBDiagnosticsMixin:
    """Diagnostic utilities for RB simulation"""

    def catch_sim_error(self, err):
        '''
        Catch the simulation error and guide user appropriately.
        Defensive — diagnostics are wrapped so error handling never causes
        a secondary crash.
        '''
        message = err.args[0] if err.args else str(err)

        try:
            self._print_sim_diagnostics(message)
        except Exception as diag_err:
            try:
                misctools.color_print(f'Error in catch_sim_error diagnostics: {diag_err}')
            except Exception:
                pass

        # Always re-raise the original error
        raise

    def _print_sim_diagnostics(self, message):
        '''Print diagnostic information for a simulation error.'''
        misctools.color_print('=' * 80, background_color='on_red')
        misctools.color_print('SIMULATION ERROR DETECTED', background_color='on_red')
        misctools.color_print('=' * 80, background_color='on_red')
        misctools.color_print(f'Error message: {message}')

        # System state at error
        if hasattr(self, 'simulation'):
            try:
                box = self.simulation.state.box
                misctools.color_print(f'Box dimensions: Lx={box.Lx:.2f}, Ly={box.Ly:.2f}, Lz={box.Lz:.2f} nm')
                misctools.color_print(f'Box volume: {box.volume:.2e} nm^3')
            except Exception as e:
                misctools.color_print(f'Could not read box info: {e}')

            # Try to get snapshot (may fail if GPU is in error state)
            try:
                snapshot = self.simulation.state.get_snapshot()
                misctools.color_print(f'Total particles: {snapshot.particles.N}')

                # Calculate particle density
                if hasattr(self, 'particle_diameters') and len(self.particle_diameters) > 0:
                    avg_diameter = np.mean(self.particle_diameters)
                    particle_vol = (4.0/3.0) * np.pi * (avg_diameter/2.0)**3 * snapshot.particles.N
                    density = particle_vol / box.volume
                    misctools.color_print(f'Particle density: {density:.6f}')
                    misctools.color_print(f'Average particle diameter: {avg_diameter:.2f} nm')
            except Exception as e:
                misctools.color_print(f'Could not take snapshot (GPU in error state): {e}')

            # Timestep info
            if hasattr(self, 'num_steps'):
                misctools.color_print(f'Simulation timestep: {self.num_steps}')

        misctools.color_print('=' * 80, background_color='on_red')

        # Provide specific guidance
        if message == 'Error computing cell list':
            misctools.color_print('RB LJ box size is too small. Increase RB lj box size (e.g. -rbljs 2.0)')
        elif message == 'CUDA Error':
            misctools.color_print('RB LJ box size is too big. Decrease RB lj box size (e.g. -rbljs 1.1)')
            misctools.color_print('CUDA ran out of memory during neighbor list construction.')
            misctools.color_print('This typically happens when box is too large for particle count.')
        elif message == 'scan failed to get memory buffer':
            misctools.color_print('Hoomd is built against CUDA version 9.x.' +
                                  ' In order not to see this error, compile hoomd againds CUDA version 8.0')

    def log_particle_colors(self):
        """RB color logging is not required by the structural-analysis path."""
        return None

    def get_particle_density(self):
        '''
        Determine particle density inside the simulation box
        '''

        # Get box volume
        self.box_volume = self.simulation.state.box.volume

        # Get particle volume
        self.particle_volume  = np.sum(4.0/3*np.pi *
                                       (0.5*np.array(self.particle_diameters[len(self.rigid_bodies)+1:]))**3)

        # Get particle density
        self.particle_density = self.particle_volume/self.box_volume

        return self.particle_density
