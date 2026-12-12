#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnostics for the HOOMD 7 UC3B simulation."""

import json
import math
import os

import numpy as np
import origamitools.misctools as misctools


def classify_cuda_error(message):
    """Return an observability-only category for a CUDA error message."""
    normalized = str(message).lower()
    if 'cuda' not in normalized:
        return None
    if ('cudaerrormemoryallocation' in normalized
            or 'out of memory' in normalized):
        return 'cuda_out_of_memory'
    if ('cudaerrorinvalidaddressspace' in normalized
            or '(717)' in normalized):
        return 'cuda_invalid_address_space'
    if ('cudaerrorillegaladdress' in normalized
            or '(700)' in normalized):
        return 'cuda_illegal_address'
    if ('cudaerrorinvalidvalue' in normalized
            or '(1)' in normalized):
        return 'cuda_invalid_value'
    return 'cuda_unspecified'


class CGDiagnosticsMixin:
    """UC3B diagnostics for HOOMD 7."""

    def _get_active_force_energy(self, force):
        """Match HOOMD 2 ``force.get_energy(active_group)`` diagnostics."""
        particle_filter = getattr(self, '_active_energy_filter', None)
        if particle_filter is None:
            return force.energy
        energies = force.energies
        if energies is None:
            raise RuntimeError(
                'Group-scoped force diagnostics require the root MPI rank')
        tags = np.asarray(
            particle_filter(self.simulation.state), dtype=np.intp)
        return float(np.asarray(energies)[tags].sum())

    def _net_force_vectors(self):
        """Return per-particle net-force vectors across active force objects."""
        total = None
        for force in self.mode_minimize_fire.forces:
            contribution = force.forces
            if contribution is None:
                raise RuntimeError(
                    'Per-particle force telemetry requires the root MPI rank')
            contribution = np.asarray(contribution, dtype=float)
            total = (contribution.copy() if total is None
                     else total + contribution)
        if total is None:
            return np.zeros((0, 3), dtype=float)
        return total

    def _net_force_magnitudes(self):
        """Per-particle net-force magnitudes for outlier diagnostics.

        HOOMD FIRE does not compare the maximum of this array with ``ftol``.
        It compares the L2 norm of active-particle accelerations, normalized by
        the square root of the active degrees of freedom. Use
        :meth:`_fire_force_diagnostics` when reproducing that criterion.
        """
        return np.linalg.norm(self._net_force_vectors(), axis=1)

    def _fire_force_diagnostics(self):
        """Reproduce HOOMD FIRE's translational force convergence scalar.

        HOOMD computes ``sqrt(sum(acceleration**2)) / sqrt(ndof)`` over the
        particles in the active integration method. Force magnitudes and their
        quantiles are returned separately because they diagnose local outliers
        but are not the engine's stopping criterion.
        """
        communicator = getattr(
            getattr(self.simulation, 'device', None), 'communicator', None)
        if int(getattr(communicator, 'num_ranks', 1)) != 1:
            raise RuntimeError(
                'Exact FIRE force telemetry currently requires one MPI rank')

        net_forces = self._net_force_vectors()
        if net_forces.size == 0:
            return {
                'active_particle_count': 0,
                'dimensions': 3,
                'fire_force_metric': 0.0,
                'net_force_magnitudes': np.zeros(0, dtype=float),
                'acceleration_magnitudes': np.zeros(0, dtype=float),
            }

        particle_filter = getattr(self, '_active_energy_filter', None)
        if particle_filter is None:
            tags = np.arange(net_forces.shape[0], dtype=np.intp)
        else:
            tags = np.asarray(
                particle_filter(self.simulation.state), dtype=np.intp)

        snapshot = getattr(self, 'final_snapshot', None)
        if snapshot is None:
            snapshot = self.simulation.state.get_snapshot()
        if snapshot.communicator.rank != 0:
            raise RuntimeError(
                'FIRE force telemetry requires the root MPI rank')

        masses = np.asarray(snapshot.particles.mass, dtype=float)[tags]
        if np.any(masses <= 0):
            raise RuntimeError(
                'FIRE force telemetry requires positive particle masses')

        active_forces = net_forces[tags]
        accelerations = active_forces / masses[:, np.newaxis]
        force_magnitudes = np.linalg.norm(active_forces, axis=1)
        acceleration_magnitudes = np.linalg.norm(accelerations, axis=1)
        dimensions = int(getattr(self.simulation.state.box, 'dimensions', 3))
        ndof = dimensions * len(tags)
        force_metric = (float(np.linalg.norm(accelerations) / np.sqrt(ndof))
                        if ndof else 0.0)

        return {
            'active_particle_count': int(len(tags)),
            'dimensions': dimensions,
            'fire_force_metric': force_metric,
            'net_force_magnitudes': force_magnitudes,
            'acceleration_magnitudes': acceleration_magnitudes,
        }

    def configure_nlist_provenance(self, path, requested_r_buff,
                                   attempt_r_buff, python_backoff_count,
                                   nmax_cap, check_period):
        """Start the machine-readable record for the active CG attempt."""
        self._nlist_provenance_path = path
        self._nlist_provenance = {
            'schema_version': 2,
            'requested_r_buff': float(requested_r_buff),
            'attempt_r_buff': float(attempt_r_buff),
            'python_backoff_count': int(python_backoff_count),
            'nmax_cap': int(nmax_cap),
            'check_period': int(check_period),
            'engine_r_buff_shrink_factor': 0.8,
            'engine_r_buff_initial': None,
            'engine_r_buff_final': None,
            'engine_r_buff_shrink_count': 0,
            'final_timestep': None,
            'last_event': 'configured',
            'nmax_history': [],
        }
        self._write_nlist_provenance()

    @staticmethod
    def _infer_rbuff_shrink_count(initial, final, factor):
        """Infer exact repeated-factor shrinks, or return None if unrelated."""
        if initial is None or final is None:
            return 0
        initial = float(initial)
        final = float(final)
        factor = float(factor)
        if math.isclose(initial, final, rel_tol=1e-7, abs_tol=1e-9):
            return 0
        if initial <= 0.0 or final <= 0.0 or final > initial or not 0.0 < factor < 1.0:
            return None
        steps = int(round(math.log(final / initial) / math.log(factor)))
        if steps < 1:
            return None
        expected = initial * factor ** steps
        if not math.isclose(final, expected, rel_tol=1e-5, abs_tol=1e-7):
            return None
        return steps

    def _write_nlist_provenance(self):
        """Atomically persist telemetry without affecting simulation control."""
        path = getattr(self, '_nlist_provenance_path', None)
        payload = getattr(self, '_nlist_provenance', None)
        if not path or payload is None:
            return
        try:
            temporary = path + '.tmp'
            with open(temporary, 'w') as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write('\n')
            os.replace(temporary, path)
        except Exception as err:
            misctools.color_print(
                'NLIST_PROVENANCE write failed: %s' % err)

    def record_nlist_provenance(self, event):
        """Sample effective r_buff and Nmax after a HOOMD execution boundary."""
        try:
            self._record_nlist_provenance(event)
        except Exception as err:
            try:
                misctools.color_print(
                    'NLIST_PROVENANCE sample failed: %s' % err)
            except Exception:
                pass

    def _record_nlist_provenance(self, event):
        """Implementation kept behind a no-throw observability boundary."""
        payload = getattr(self, '_nlist_provenance', None)
        if payload is None or not hasattr(self, 'nl_lj'):
            return
        effective_r_buff = float(self.nl_lj.buffer)
        try:
            nmax = [int(value) for value in self.nl_lj.allocated_nmax]
        except (AttributeError, RuntimeError):
            nmax = []
        try:
            allocated_bytes = int(self.nl_lj.allocated_nlist_bytes)
        except (AttributeError, RuntimeError):
            allocated_bytes = None
        try:
            num_builds = int(self.nl_lj.num_builds)
        except (AttributeError, RuntimeError):
            num_builds = None
        try:
            timestep = int(self.simulation.timestep)
        except (AttributeError, RuntimeError):
            timestep = int(getattr(self, 'num_steps', 0))

        if payload['engine_r_buff_initial'] is None:
            payload['engine_r_buff_initial'] = effective_r_buff
        payload['engine_r_buff_final'] = effective_r_buff
        payload['engine_r_buff_shrink_count'] = self._infer_rbuff_shrink_count(
            payload['engine_r_buff_initial'],
            payload['engine_r_buff_final'],
            payload['engine_r_buff_shrink_factor'])
        payload['final_timestep'] = timestep
        payload['last_event'] = str(event)

        sample = {
            'event': str(event),
            'timestep': timestep,
            'effective_r_buff': effective_r_buff,
            'nmax': nmax,
            'allocated_nlist_bytes': allocated_bytes,
            'num_builds': num_builds,
        }
        history = payload['nmax_history']
        state_changed = (
            not history
            or history[-1]['effective_r_buff'] != effective_r_buff
            or history[-1]['nmax'] != nmax
            or history[-1].get('allocated_nlist_bytes') != allocated_bytes
        )
        if state_changed or event in ('initialized', 'final', 'run-error'):
            history.append(sample)
        self._write_nlist_provenance()

        if state_changed or event in ('initialized', 'final', 'run-error'):
            misctools.color_print(
                'NLIST_PROVENANCE event=%s timestep=%d effective_r_buff=%.8g '
                'nmax=%s allocated_bytes=%s builds=%s engine_shrinks=%s '
                'python_backoffs=%d'
                % (event, timestep, effective_r_buff, nmax, allocated_bytes,
                   num_builds,
                   payload['engine_r_buff_shrink_count'],
                   payload['python_backoff_count']),
                'cyan')

    def catch_sim_error(self, err):
        '''
        Catch the simulation error and guide user appropriately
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
        # Print detailed diagnostic information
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

            # Nmax diagnostics
            if hasattr(self, 'nl_lj'):
                try:
                    nmax_vals = list(self.nl_lj.allocated_nmax)
                    misctools.color_print(f'Nmax per type: {nmax_vals}')
                    misctools.color_print(
                        'Allocated neighbor-list bytes: %d'
                        % self.nl_lj.allocated_nlist_bytes)
                    misctools.color_print(
                        'Requested legacy Nmax cap: %s (observability only)'
                        % getattr(self, 'nlist_nmax_cap', 0))
                    misctools.color_print(
                        f'Current r_buff: {self.nl_lj.buffer:.4f}')
                except Exception as e:
                    misctools.color_print(f'Could not read Nmax diagnostics: {e}')

        misctools.color_print('=' * 80, background_color='on_red')

        # Provide specific guidance
        cuda_category = classify_cuda_error(message)
        if message == 'Error computing cell list':
            misctools.color_print('CG LJ box size is too small. Increase CG lj box size (e.g. -cgljs 2.0)')
        elif cuda_category == 'cuda_out_of_memory':
            misctools.color_print('CUDA reported an out-of-memory failure.')
            misctools.color_print('')
            misctools.color_print(
                'If the engine location identifies neighbor-list construction, '
                'r_buff may create too many neighbor candidates.')
            misctools.color_print(
                'Preserve the engine location and measured memory use before '
                'changing the configuration.')
            misctools.color_print('')
            misctools.color_print('Neighbor-list-specific options:')
            misctools.color_print('  1. Reduce neighbor list buffer: -cgrbuff 0.25 (default is 0.4)')
            misctools.color_print('  2. If still failing, try: -cgrbuff 0.2')
            misctools.color_print('  3. If still failing, decrease box size: -cgljs 1.1 (reduces particle spacing)')
            misctools.color_print('  4. Adjust check_period if needed: -cgcheck 1 (safest, default)')
        elif cuda_category == 'cuda_invalid_address_space':
            misctools.color_print(
                'CUDA invalid-address-space failure (717); this is not an '
                'out-of-memory diagnosis.')
            misctools.color_print(
                'Preserve the engine error name, code, and location; reducing '
                'r_buff is not indicated by this error class.')
        elif cuda_category == 'cuda_illegal_address':
            misctools.color_print(
                'CUDA illegal-address failure (700); this is not an '
                'out-of-memory diagnosis.')
            misctools.color_print(
                'Preserve the engine error name, code, and location before '
                'changing simulation parameters.')
        elif cuda_category == 'cuda_invalid_value':
            misctools.color_print(
                'CUDA invalid-value failure (1); this is not an out-of-memory '
                'diagnosis.')
            misctools.color_print(
                'Preserve the engine error name, code, and location before '
                'changing simulation parameters.')
        elif cuda_category == 'cuda_unspecified':
            misctools.color_print(
                'CUDA failure category is unspecified by the exception; this '
                'must not be reported as out of memory.')
            misctools.color_print(
                'Use the engine log error name, numeric code, and location to '
                'classify the failure.')
        elif message == 'scan failed to get memory buffer':
            misctools.color_print('Hoomd is built against CUDA version 9.x.' +
                                  ' In order not to see this error, compile hoomd againds CUDA version 8.0')
        elif message == 'Error initializing integrator methods':
            misctools.color_print('No active integrator method. This usually means the simulation')
            misctools.color_print('crashed during a protocol transition (e.g. between FIRE and Langevin).')
            misctools.color_print('The force field parameters may produce an unstable configuration.')

    def get_lj_energy(self):
        '''
        Get lj energy
        '''
        if hasattr(self, 'lj_potential') and self.lj_potential is not None:
            try:
                return self._get_active_force_energy(self.lj_potential)
            except Exception:
                pass
        return 0.0

    def get_dihedral_energy(self):
        '''
        Get dihedral energy
        '''
        if hasattr(self, 'dtable') and self.dtable is not None:
            try:
                return self._get_active_force_energy(self.dtable)
            except Exception:
                pass
        return 0.0

    def update_export_PDB(self):
        '''
        Update origami particle positions and export PDB
        '''
        # Write current state to a temporary GSD. The periodic writer may not
        # have fired if minimization converged before its next trigger.
        # The periodic GSD writer may not have fired yet if minimization
        # converged before the dump period.
        import hoomd
        tmp_gsd = self.movie_filename + '.tmp'
        try:
            hoomd.write.GSD.write(
                state=self.simulation.state, filename=tmp_gsd, mode='wb')
            self.origami.update_from_UC3B_simulation(tmp_gsd)
        finally:
            if os.path.exists(tmp_gsd):
                os.remove(tmp_gsd)
        self.origami.update_UC3B_PDB_particles()
        self.origami.export_UC3B_PDB(self.uc3b_pdb_filename)

        # Full atom export option
        if self.full_pdb_filename is not None:
            self.origami.update_FULL_PDB_particles()
            self.origami.export_FULL_PDB(self.full_pdb_filename)

    def log_particle_colors(self):
        """Record that static metadata is supplied by ``init_metadata.npz``.

        HOOMD 7 writes custom logger quantities below ``log/`` rather than the
        legacy top-level particle chunks. The launch path writes an equivalent
        deterministic sidecar consumed by the current analysis code.
        """
        return None
