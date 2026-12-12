#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Date    : 2018-05-21 12:55:03
# @Author  : Your Name (you@example.org)
# @Link    : http://example.org
# @Version : $Id$

import sys
import subprocess
import datetime
import os
import math
import time
import numpy as np
import gsd.hoomd

import hoomd
from hoomd import md

import origamitools.misctools as misctools
from .protocol_utils import (
    enclosing_cuboid_dimensions,
    expected_topology_counts, expected_topology_entries,
    format_simulation_parameters, nonfinite_particle_ids,
    observed_topology_entries, topology_mismatches,
    step_chunks, validate_sim_parameter_overrides,
)
import origamitools.mathtools as mathtools

from .cg import nick_resolution

# Import RB mixins for modular composition
from .rb.force_fields.bonds import RBHarmonicBondsMixin
from .rb.force_fields.pair_potentials import RBPairPotentialsMixin
from .rb.force_fields.dummy_bonds import RBDummyBondsMixin
from .rb.integrators.integration_methods import RBIntegrationMethodsMixin
from .rb.protocols.simulation import RBProtocolsMixin
from .rb.protocols.initialization import RBInitializationMixin
from .rb.utils.geometry import RBGeometryMixin
from .rb.utils.diagnostics import RBDiagnosticsMixin

# Import UC3B mixins for modular composition
from .cg.force_fields.lj_potentials import CGLJPotentialsMixin
from .cg.force_fields.bonds import CGHarmonicBondsMixin
from .cg.force_fields.angles import CGHarmonicAnglesMixin
from .cg.force_fields.dihedrals import CGDihedralsMixin
from .cg.integrators.integration_methods import CGIntegrationMethodsMixin
from .cg.protocols.simulation import CGProtocolsMixin
from .cg.utils.diagnostics import CGDiagnosticsMixin



def unwrapped_positions(snapshot):
    """Particle positions with the snapshot's periodic image flags applied.

    Identical to the stored positions while every image flag is zero.
    """
    positions = np.array(snapshot.particles.position)
    images = np.asarray(snapshot.particles.image)
    if not np.any(images != 0):
        return positions
    box = snapshot.configuration.box
    if any(abs(float(tilt)) > 0.0 for tilt in box[3:6]):
        raise RuntimeError('unwrapping requires an orthorhombic box')
    return positions + images * np.asarray(box[:3], dtype=np.float64)


class Simulation:
    '''
    Parent simulation class
    '''
    _FORCE_COMPONENT_ATTRIBUTES = (
        'harmonic_bond',
        'harmonic_angle',
        'dtable',
        'lj_potential',
        'gauss_potential',
        'special_lj',
        'wall_force_gauss',
        'wall_force_lj',
    )

    def __init__(self):
        self.origami                  = None
        self.random_seed              = 42
        self.heavy_logs               = True
        self.num_steps                = 0

        self.particle_types           = []
        self.particle_type_ids        = []
        self.particle_positions       = []
        self.particle_masses          = []
        self.particle_moment_inertia  = []

        self.harmonic_bonds           = {}
        self.harmonic_angles          = {}
        self.harmonic_dihedrals       = {}

        self.harmonic_bond_types      = []
        self.harmonic_angle_types     = []
        self.harmonic_dihedral_types  = []

        self.harmonic_bond_params      = {}
        self.harmonic_angle_params     = {}
        self.harmonic_dihedral_params  = {}

        self.snapshot                 = None
        self.previous_snapshot        = None
        self.final_snapshot           = None

        self.rmsd                     = mathtools.INFINITY

        # Rigid bodies from Origami structure
        self.rigid_body_types         = []
        self.num_rigid_bodies         = 0
        self.rigid_bodies             = []
        self.num_particles            = 0

        # Soft bodies from Origami structure
        self.soft_bodies              = []
        self.num_soft_bodies          = 0

        # Box dimensions
        self.Lx                       = 0
        self.Ly                       = 0
        self.Lz                       = 0

        # Scaling factors
        self.expansion_factor        = 1.0

        # Volume parameters
        self.box_volume              = None
        self.particle_volume         = None
        self.particle_density        = None
        self.density_cutoff          = 0.1

        # Analyzer variables
        self.logger                  = None
        self.imd                     = None

        # Integrator parameters
        self.mode_standard           = None
        self.mode_minimize_fire      = None

        self.nve                     = None
        self.nvt                     = None
        self.langevin                = None

        # Minimization parameters
        self.unit_steps              = 1e3

        # Temperature for langevin dynamics
        self.kT_langevin             = 1.0

        # Graceful-stop flag: set True when HOOMD_WALLTIME_STOP fires during
        # run_upto. Callers (folding_protocol_run_upto, protocol loops, and
        # origamisim.py post-processing) check this to exit cleanly instead
        # of crashing on the raised WalltimeLimitReached exception.
        self.walltime_hit             = False

        # Telemetry: when True, the production Langevin
        # phase passes profile=True to hoomd.run_upto so HOOMD prints its
        # per-kernel cost breakdown + neighborlist update stats + average
        # TPS at the end of every chunk. Set in origamisim.py from the
        # --cgprofile CLI flag. Defaults to False everywhere else.
        self.profile_langevin         = False

        # Opt-in use of the HOOMD 2.9.7 Langevin random-number stream. Stock
        # HOOMD 7 does not expose this property, so the CG integrator plumbing
        # only requests it when the command-line flag is explicitly enabled.
        self.legacy_langevin_rng      = False

        # HOOMD 7 snapshots retain float64 particle values, while the default
        # HOOMD 2 snapshot/restore path rounded them through float32. Keep the
        # compatibility behavior by default and expose native precision only
        # as an explicit experimental arm.
        self.legacy_snapshot_rounding = True

        # Modern HOOMD requires force ownership on each active integrator.
        self._force_objects = []
        self._disabled_forces = set()
        self._particle_logger = None

    def _restore_legacy_float_snapshot(self, snapshot):
        """Restore a snapshot with HOOMD 2's default float precision.

        ``system.take_snapshot()`` in HOOMD 2 returned float particle arrays
        unless callers explicitly requested ``dtype='double'``. Restoring
        those snapshots rounded particle scalar fields to float32 while
        leaving the box unchanged. HOOMD 7 snapshots retain float64 values,
        so reproduce the legacy rounding only at ported ``restore_snapshot``
        call sites.
        """
        if (self.legacy_snapshot_rounding
                and snapshot.communicator.rank == 0):
            particle_fields = (
                'position',
                'velocity',
                'acceleration',
                'mass',
                'charge',
                'diameter',
                'orientation',
                'angmom',
                'moment_inertia',
            )
            for field in particle_fields:
                values = getattr(snapshot.particles, field, None)
                if values is not None:
                    values[:] = np.asarray(values, dtype=np.float32)

            constraints = getattr(snapshot, 'constraints', None)
            values = (
                getattr(constraints, 'value', None)
                if constraints is not None else None
            )
            if values is not None:
                values[:] = np.asarray(values, dtype=np.float32)

        self.simulation.state.set_snapshot(snapshot)

    def _active_force_components(self):
        """Return ``(stable_name, force)`` pairs for active forces."""
        components = []
        for attr in self._FORCE_COMPONENT_ATTRIBUTES:
            obj = getattr(self, attr, None)
            if obj is not None and id(obj) not in self._disabled_forces:
                components.append((attr, obj))
        return components

    def _collect_forces(self):
        """Return list of all active HOOMD force objects.

        HOOMD 7 requires forces to be explicitly added to integrator.forces.
        This gathers all force objects created by set_harmonic_bonds(),
        set_harmonic_angles(), set_harmonic_dihedrals(), set_lj_potentials(),
        and wall potentials.
        """
        return [force for _, force in self._active_force_components()]

    def _force_component_energies(self):
        """Read finite scalar energies for every active force component."""
        result = {}
        for name, force in self._active_force_components():
            value = float(force.energy)
            if not np.isfinite(value):
                raise RuntimeError(
                    'non-finite %s force energy at timestep %d'
                    % (name, int(self.simulation.timestep)))
            result[name] = value
        if not result:
            raise RuntimeError('no active force components for energy telemetry')
        return result

    def _get_energy_telemetry(self):
        """Read total, kinetic, kinetic-temperature, and component energies."""
        if not hasattr(self, '_thermo') or self._thermo is None:
            self._thermo = md.compute.ThermodynamicQuantities(
                filter=hoomd.filter.All())
            self.simulation.operations.computes.append(self._thermo)
            self.simulation.run(0)

        # HOOMD 7 exposes the instantaneous 2K/N_dof observable as
        # ``kinetic_temperature``. The older generic ``temperature`` name is
        # not part of ThermodynamicQuantities' API.
        scalar_names = (
            'potential_energy', 'kinetic_energy', 'kinetic_temperature')
        scalars = {name: float(getattr(self._thermo, name))
                   for name in scalar_names}
        if not all(np.isfinite(value) for value in scalars.values()):
            raise RuntimeError(
                'non-finite thermodynamic energy telemetry at timestep %d'
                % int(self.simulation.timestep))

        components = self._force_component_energies()
        component_sum = float(sum(components.values()))
        particle_count = int(self.num_particles)
        if particle_count <= 0:
            raise RuntimeError('energy telemetry requires active particles')
        return {
            **scalars,
            'potential_energy_per_particle': (
                scalars['potential_energy'] / particle_count),
            'kinetic_energy_per_particle': (
                scalars['kinetic_energy'] / particle_count),
            'component_energy': components,
            'component_energy_per_particle': {
                name: value / particle_count
                for name, value in components.items()
            },
            'component_energy_sum': component_sum,
            'component_sum_minus_total': (
                component_sum - scalars['potential_energy']),
            'particle_count': particle_count,
        }

    def _apply_forces_to_integrator(self, integrator):
        """Populate an integrator's forces list from all known force objects.

        HOOMD's attachment counter keeps a force's C++ object alive while the
        Operations setter attaches the replacement integrator and then
        detaches the old one. Preserving that object also preserves HOOMD 2's
        same-timestep force cache across integrator-stage handoffs.
        """
        integrator.forces = self._collect_forces()

    def _logged_particle_count(self):
        """Particles written per GSD frame (the writers use filter All).

        The rigid-body stage tracks its body count in ``num_particles`` while
        the HOOMD state also holds every constituent particle, so the state is
        the reference for per-particle log arrays.
        """
        sim = getattr(self, 'simulation', None)
        if sim is not None:
            return int(sim.state.N_particles)
        return int(self.num_particles)

    def _particle_net_force(self):
        """Sum active conservative-force vectors for GSD particle logging."""
        contributions = []
        for force in self._collect_forces():
            values = force.forces
            if values is not None:
                contributions.append(
                    np.asarray(values, dtype=np.float64))
        if not contributions:
            return np.zeros((self._logged_particle_count(), 3), dtype=np.float64)
        reference_shape = contributions[0].shape
        if reference_shape != (self._logged_particle_count(), 3):
            raise ValueError(
                'unexpected per-particle force shape %r for %d particles'
                % (reference_shape, self._logged_particle_count()))
        if any(values.shape != reference_shape for values in contributions):
            raise ValueError('per-particle force contributions differ in shape')
        return np.sum(contributions, axis=0)

    def _particle_net_energy(self):
        """Sum active conservative-energy contributions for GSD logging."""
        contributions = []
        for force in self._collect_forces():
            values = force.energies
            if values is not None:
                contributions.append(
                    np.asarray(values, dtype=np.float64))
        if not contributions:
            return np.zeros(self._logged_particle_count(), dtype=np.float64)
        reference_shape = contributions[0].shape
        if reference_shape != (self._logged_particle_count(),):
            raise ValueError(
                'unexpected per-particle energy shape %r for %d particles'
                % (reference_shape, self._logged_particle_count()))
        if any(values.shape != reference_shape for values in contributions):
            raise ValueError(
                'per-particle energy contributions differ in shape')
        return np.sum(contributions, axis=0)

    def _make_particle_logger(self):
        """Build the HOOMD 7 logger that replaces H297 heavy GSD fields."""
        if not self.heavy_logs:
            return None
        logger = hoomd.logging.Logger(categories=['particle'])
        logger['net_force'] = (self._particle_net_force, 'particle')
        logger['net_energy'] = (self._particle_net_energy, 'particle')
        return logger

    def set_temperature(self, kT=1.0):

        '''
        Set kT for final langevin dynamics simulations
        '''
        self.kT_langevin = kT

    def partition_simulation_times(self, total_time, unit_time=1000):
        '''
        Partition simulation times into chunks
        '''
        return step_chunks(int(total_time), int(unit_time))

    def start_vmd(self, start_file=None):
        '''
        Start VMD on command line with a start file
        '''
        try:
            args = ["vmd"]
            if start_file:
                args += ["-pdb", start_file]
            if hasattr(self, 'init_vmd_file'):
                args += ["-e", self.init_vmd_file]
            self.vmd_pipe = subprocess.Popen(args)
        except OSError as e:
            sys.exit("Execution failed: %s" % (e))

    def kill_vmd(self):
        '''
        Kill VMD
        '''
        self.vmd_pipe.kill()

    def set_wall_time(self, wall_time=0.5):
        '''
        Set wall time
        '''
        current_seconds = datetime.datetime.timestamp(datetime.datetime.now())
        self.set_wall_time_deadline(current_seconds + wall_time * 3600)

    def set_wall_time_deadline(self, deadline):
        """Use an existing absolute deadline for this simulation stage."""
        self._walltime_deadline = float(deadline)
        # Keep this for compatibility with the patched 2.9 engine. HOOMD 7 no
        # longer consumes it, so the Python run wrapper enforces the deadline.
        os.environ['HOOMD_WALLTIME_STOP'] = "%f" % self._walltime_deadline

    def set_imd(self, imd_port=10000, imd_rate=1000, imd_period=1, imd_pause=False):
        '''
        Set IMD connection for realtime VMD visualization
        '''
        # Save the port id
        self.imd_port = imd_port

        # Set imd connection
        # v4: IMD not directly available as analyze.imd; skip for now
        self.imd = None  # TODO: IMD support in HOOMD 4.x

    def enable_imd(self):
        '''
        Enable IMD analyzer
        '''
        if self.imd is not None:
            self.imd.enable()

    def disable_imd(self):
        '''
        Disable IMD analyzer
        '''
        if self.imd is not None:
            self.imd.disable()

    def set_logger(self, log_file=None, log_period=1000, include_angles=True, include_dihedrals=True):
        '''
        Set log analyzer to store basic simulation info

        Note: Energy logging removed to avoid "not registered" warnings in HOOMD v2.
        Use custom_logger for detailed protocol tracking instead.

        Args:
            log_file: Output log file path (None disables logging)
            log_period: Logging frequency (timesteps)
            include_angles: Unused (kept for API compatibility)
            include_dihedrals: Unused (kept for API compatibility)
        '''
        if log_file is None:
            self.logger = None
            return

        # v4: logging is done via hoomd.logging.Logger + hoomd.write.Table
        # Skip for now — protocol logging uses custom_logger instead
        self.logger = None  # TODO: hoomd.logging.Logger in v4

    def enable_logger(self):
        '''
        Enable logger
        '''
        if self.logger is not None:
            self.logger.enable()

    def disable_logger(self):
        '''
        Disable logger
        '''
        if self.logger is not None:
            self.logger.disable()

    def setup_custom_logger(self, custom_log_file):
        """
        Set up custom logging for protocol-specific variables.

        Logs variables that analyze.log cannot capture:
        - RMSD during minimization
        - Sphere radius during compression
        - Bond parameter changes
        - Force parameter changes
        """
        import csv

        self.custom_log_file = custom_log_file
        self.custom_log_writer = None
        self.custom_log_fp = None

        if custom_log_file:
            self.custom_log_fp = open(custom_log_file, 'w', newline='')
            self.custom_log_writer = csv.writer(self.custom_log_fp)
            # Write header
            self.custom_log_writer.writerow([
                'timestep',
                'phase',
                'rmsd',
                'sphere_radius',
                'interbody_k',
                'interbody_r0',
                'dummy_rb_k',
                'dummy_rb_r0',
                'gauss_epsilon',
                'lj_epsilon',
                'min_interbody_distance'
            ])
            self.custom_log_fp.flush()

    def log_custom_state(self, timestep, phase, **kwargs):
        """Log custom state variables."""
        if not hasattr(self, 'custom_log_writer') or self.custom_log_writer is None:
            return  # Custom logging not enabled

        # Extract current parameter values
        sphere_radius = 0.0
        if hasattr(self, 'wallstructure') and self.wallstructure and hasattr(self.wallstructure, 'spheres'):
            if len(self.wallstructure.spheres) > 0:
                sphere_radius = self.wallstructure.spheres[0].r

        # Get harmonic bond parameters from sim_params dictionary
        interbody_k = 0.0
        interbody_r0 = 0.0
        if hasattr(self, 'sim_params') and 'interbody' in self.sim_params:
            interbody_k = self.sim_params['interbody'].get('k', 0.0)
            interbody_r0 = self.sim_params['interbody'].get('r0', 0.0)

        # Get dummy bond parameters from instance variables
        dummy_k = getattr(self, 'dummy_spring_constant', 0.0)
        dummy_r0 = getattr(self, 'dummy_r0_constant', 0.0)

        # Get force parameters from kwargs or default to 0
        gauss_eps = kwargs.get('gauss_epsilon', 0.0)
        lj_eps = kwargs.get('lj_epsilon', 0.0)

        # Get RMSD, default to 0 if not available
        rmsd_value = getattr(self, 'rmsd', 0.0)

        self.custom_log_writer.writerow([
            timestep,
            phase,
            rmsd_value,
            sphere_radius,
            interbody_k,
            interbody_r0,
            dummy_k,
            dummy_r0,
            gauss_eps,
            lj_eps,
            getattr(self, 'min_interbody_distance', 0.0)
        ])
        self.custom_log_fp.flush()

    def close_custom_logger(self):
        """Close custom log file."""
        if hasattr(self, 'custom_log_fp') and self.custom_log_fp:
            self.custom_log_fp.close()

    def scale_cuboid_box_adaptively(self, lj_box_scale=1.0, lj_buffer_distance=0.0):
        '''
        Adaptive box scaling based on system dimensions.

        Honor the requested scale on H710. The original port retained an
        H297-specific 20 nm padding cap, which silently reduced the default
        twofold box to ``extent + 30 nm`` for large designs. Closed structures
        could then wind through the periodic boundary and interact with their
        own images even though the caller had requested a larger box.
        '''
        # Center particles first so the box is symmetric around the structure
        self.center_particles()

        # Determine system dimensions
        self.determine_dimensions()

        # Get system dimensions
        new_L = np.array(self.get_dimensions())

        # Ensure minimum box dimension to prevent particles near the boundary
        # from being out of bounds after periodic wrapping
        min_dim = 20.0
        scaled_L = lj_box_scale * new_L + lj_buffer_distance
        box_L = np.maximum(scaled_L, min_dim)

        # Ensure box actually covers all particles. center_particles() shifts
        # by COM, not geometric center, so particles can extend asymmetrically
        # around origin. Without this check, particles near the edges can be
        # outside [-box_L/2, +box_L/2].
        pos_max = np.max(self.current_particle_positions, axis=0)
        pos_min = np.min(self.current_particle_positions, axis=0)
        half_range = np.maximum(np.abs(pos_max), np.abs(pos_min))
        min_box_for_particles = 2.0 * half_range + 4.0  # 2nm margin per side
        box_L = np.maximum(box_L, min_box_for_particles)

        # Set a cuboid box
        self.set_cuboid_box(box_L)

    def scale_cube_box_adaptively(self, lj_box_scale=1.0, lj_buffer_distance=0.0):
        '''
        Adaptive box scaling based on system dimensions
        '''
        # Determine system dimensions
        self.determine_dimensions()

        # Get system dimensions
        new_L = np.array(self.get_dimensions())

        # Create max dimension cube
        max_L = np.max(new_L)*np.ones(3)

        # Set a cuboid box
        self.set_cuboid_box(lj_box_scale*max_L+lj_buffer_distance)

    def get_particle_density(self):
        '''
        Determine particle density inside the simulation box
        '''

        # Get box volume
        self.box_volume = self.simulation.state.box.volume

        # Get particle volume
        self.particle_volume  = np.sum(4.0/3*np.pi*(0.5*np.array(self.particle_diameters))**3)

        # Get particle density
        self.particle_density = self.particle_volume/self.box_volume

        return self.particle_density

    def get_max_rigid_body_diameter(self):
        '''
        Compute the maximum rigid body bounding diameter from constituent particle
        positions. This corresponds to HOOMD's getMaxCompositeParticleDiameter()
        which determines the effective neighborlist cutoff when filter_body is enabled.
        Returns 0.0 if no rigid bodies exist.
        '''
        snap = self.simulation.state.get_snapshot()
        bodies = snap.particles.body
        positions = snap.particles.position

        # HOOMD 2 exposed the free-particle sentinel as uint32 max. HOOMD 7
        # exposes the same sentinel as signed -1.
        body_ids = {int(body_id) for body_id in bodies}
        body_ids.discard(4294967295)
        body_ids.discard(-1)

        if not body_ids:
            return 0.0

        max_diameter = 0.0
        for bid in body_ids:
            mask = (bodies == bid)
            body_pos = positions[mask]
            if len(body_pos) < 2:
                continue
            # Bounding diameter = max pairwise distance among constituent particles
            # Approximate with max extent along each axis
            extents = body_pos.max(axis=0) - body_pos.min(axis=0)
            diameter = np.sqrt(np.sum(extents**2))
            if diameter > max_diameter:
                max_diameter = diameter

        return max_diameter

    def read_sim_parameters(self, parameters):
        '''
        Set potential parameters
        '''

        validate_sim_parameter_overrides(self.sim_params, parameters)
        for key in parameters:
            for field, value in parameters[key].items():
                self.sim_params[key][field] = value

    def write_simulation_parameters(self, fname):
        '''
        Write simulation parameters
        '''
        # Round-trip float text, not %.3f: the nick coefficients are O(1e-3),
        # so %.3f rendered the legacy twist 0.0015230871 and the exp-221 twist
        # 0.0021323232 both as "0.002". repr(float(...)) also distinguishes
        # adjacent binary floats rather than imposing a new precision cutoff.
        text = format_simulation_parameters(
            self.sim_params, getattr(self, 'dihedral_form', None))
        with open(fname, 'w') as handle:
            handle.write(text)

    def set_cuboid_box(self, L):
        '''
        Set cuboid box
        '''

        # Check the length of L
        if len(L) < 3:
            sys.exit('Requires 3 element array')

        new_box = hoomd.Box(Lx=L[0], Ly=L[1], Lz=L[2])
        self.simulation.state.set_box(new_box)

    def set_cube_box(self, L):
        '''
        Set cube box
        '''
        new_box = hoomd.Box(Lx=L, Ly=L, Lz=L)
        self.simulation.state.set_box(new_box)

    def get_dimensions(self):
        '''
        Get current dimensions
        '''
        return self.current_Lmax

    def get_max_dimension(self):
        '''
        Get maximum dimension
        '''
        return self.max_current_Lmax

    def determine_dimensions(self):
        '''
        Determine system dimensions in x,y,z
        '''
        snap = self.simulation.state.get_snapshot()
        if snap.communicator.rank == 0:
            self.current_particle_positions = unwrapped_positions(snap)
        else:
            self.current_particle_positions = np.zeros((0, 3))

        # Get the maximum dimensions
        self.current_Lmax = (np.max(self.current_particle_positions, axis=0) -
                             np.min(self.current_particle_positions, axis=0))

        # Get the maximum value of current Lmax
        self.max_current_Lmax = np.max(self.current_Lmax)

    def set_particle_diameter(self):
        '''
        Set particle diameter via snapshot
        '''
        snap = self.simulation.state.get_snapshot()
        if snap.communicator.rank == 0:
            for i in range(min(len(self.particle_diameters), snap.particles.N)):
                snap.particles.diameter[i] = self.particle_diameters[i]
        self.simulation.state.set_snapshot(snap)

    def initialize_velocities(self, kT=1.0):
        '''
        Initialize particle velocities via snapshot
        '''
        snap = self.simulation.state.get_snapshot()
        if snap.communicator.rank == 0:
            rng = np.random.default_rng(self.random_seed)
            N = snap.particles.N
            masses = snap.particles.mass
            for i in range(N):
                mass = masses[i] if masses[i] > 0 else 1.0
                vel_mean = np.sqrt(2.0*kT/(3*mass))
                vel_std = np.sqrt(3.0*kT/mass)
                vel_direction = 1.0 if rng.random() >= 0.5 else -1.0
                snap.particles.velocity[i] = vel_direction*rng.normal(vel_mean, vel_std, 3)
        self.simulation.state.set_snapshot(snap)

    def expand_box(self, scale=2.0):
        '''
        Expand box
        '''
        box = self.simulation.state.box
        new_box = hoomd.Box(Lx=scale*box.Lx, Ly=scale*box.Ly, Lz=scale*box.Lz)
        self.simulation.state.set_box(new_box)
        misctools.color_print('New box dimensions are: %d-%d-%d nm' % (new_box.Lx, new_box.Ly, new_box.Lz))

    def expand_simulation(self, scale=2.0):
        '''
        Expand the simulation by scale
        '''
        snap = self.simulation.state.get_snapshot()
        if snap.communicator.rank == 0:
            snap.particles.position[:] = np.array([scale, scale, 1]) * snap.particles.position
        self.simulation.state.set_snapshot(snap)
        self.expand_box(scale)

    def create_wall_group(self):
        '''
        Create wall list (v4: walls are a list of geometry objects)
        '''
        self.walls = []

    def _sync_wall_potential_geometry(self):
        """Publish application wall geometry without replacing force objects.

        The isolated HOOMD source build replaces the managed C++ wall field
        atomically when this property is assigned. Keeping the same force
        object preserves the current-timestep cache, matching HOOMD 2 wall
        group updates.
        """
        desired_walls = list(self.walls)
        for attribute in ('wall_force_gauss', 'wall_force_lj'):
            force = getattr(self, attribute, None)
            if force is None:
                continue
            force.walls = desired_walls

    def add_sphere_wall(self, radius=60):
        '''
        Add sphere wall
        '''
        self.walls.append(hoomd.wall.Sphere(radius=radius, origin=(0, 0, 0), inside=True))
        self._sync_wall_potential_geometry()

    def add_cube_wall(self, L):
        '''
        Add a cube wall with inward-pointing normals
        '''
        self.walls.append(hoomd.wall.Plane(origin=(0.5*L, 0, 0), normal=(-1, 0, 0)))
        self.walls.append(hoomd.wall.Plane(origin=(-0.5*L, 0, 0), normal=(1, 0, 0)))
        self.walls.append(hoomd.wall.Plane(origin=(0, 0.5*L, 0), normal=(0, -1, 0)))
        self.walls.append(hoomd.wall.Plane(origin=(0, -0.5*L, 0), normal=(0, 1, 0)))
        self.walls.append(hoomd.wall.Plane(origin=(0, 0, 0.5*L), normal=(0, 0, -1)))
        self.walls.append(hoomd.wall.Plane(origin=(0, 0, -0.5*L), normal=(0, 0, 1)))
        self._sync_wall_potential_geometry()

    def add_cuboid_wall(self, Lx, Ly, Lz):
        '''
        Add a cuboid wall with inward-pointing normals
        '''
        self.walls.append(hoomd.wall.Plane(origin=(0.5*Lx, 0, 0), normal=(-1, 0, 0)))
        self.walls.append(hoomd.wall.Plane(origin=(-0.5*Lx, 0, 0), normal=(1, 0, 0)))
        self.walls.append(hoomd.wall.Plane(origin=(0, 0.5*Ly, 0), normal=(0, -1, 0)))
        self.walls.append(hoomd.wall.Plane(origin=(0, -0.5*Ly, 0), normal=(0, 1, 0)))
        self.walls.append(hoomd.wall.Plane(origin=(0, 0, 0.5*Lz), normal=(0, 0, -1)))
        self.walls.append(hoomd.wall.Plane(origin=(0, 0, -0.5*Lz), normal=(0, 0, 1)))
        self._sync_wall_potential_geometry()

    def update_cuboid_wall(self, Lx, Ly, Lz):
        '''
        Replace existing cuboid planes and publish them to attached forces.

        HOOMD 7 wall geometries are immutable value objects. The legacy
        ``wallstructure.planes[i].origin`` mutation path no longer exists.
        '''
        origins = [
            (0.5*Lx, 0, 0), (-0.5*Lx, 0, 0),
            (0, 0.5*Ly, 0), (0, -0.5*Ly, 0),
            (0, 0, 0.5*Lz), (0, 0, -0.5*Lz),
        ]
        normals = [
            (-1, 0, 0), (1, 0, 0),
            (0, -1, 0), (0, 1, 0),
            (0, 0, -1), (0, 0, 1),
        ]
        plane_indices = [
            index for index, wall in enumerate(self.walls)
            if isinstance(wall, hoomd.wall.Plane)
        ]
        if len(plane_indices) != 6:
            raise RuntimeError(
                'Expected six cuboid wall planes, found %d' %
                len(plane_indices))
        for index, origin, normal in zip(plane_indices, origins, normals):
            self.walls[index] = hoomd.wall.Plane(
                origin=origin, normal=normal)
        self._sync_wall_potential_geometry()

    def enclose_current_particles_in_cuboid(
            self, box_dimensions, wall_dimensions, buffer_distance,
            label='force handoff'):
        """Expand a live cuboid without clipping rigid-body constituents."""
        self.determine_dimensions()
        new_box, new_walls = enclosing_cuboid_dimensions(
            self.current_particle_positions,
            box_dimensions,
            wall_dimensions,
            buffer_distance=buffer_distance)
        changed = any(
            new > old + 1e-12
            for new, old in zip(new_box, box_dimensions)) or any(
                new > old + 1e-12
                for new, old in zip(new_walls, wall_dimensions))
        if changed:
            self.set_cuboid_box(new_box)
            self.update_cuboid_wall(*new_walls)
            misctools.color_print(
                'Expanded cuboid at %s: box %.1f x %.1f x %.1f nm; '
                'walls %.1f x %.1f x %.1f nm' %
                ((label,) + tuple(new_box) + tuple(new_walls)))
        return new_box, new_walls

    def delete_sphere_wall(self):
        '''
        Delete the sphere wall (remove first sphere from walls list)
        '''
        for i, w in enumerate(self.walls):
            if isinstance(w, hoomd.wall.Sphere):
                self.walls.pop(i)
                break
        self._sync_wall_potential_geometry()

    def set_sphere_wall(self, radius):
        '''
        Update sphere wall radius
        '''
        for i, w in enumerate(self.walls):
            if isinstance(w, hoomd.wall.Sphere):
                self.walls[i] = hoomd.wall.Sphere(radius=radius, origin=w.origin, inside=w.inside)
                break
        self._sync_wall_potential_geometry()

    def set_wall_potential(self, r_cut=10, sigma=3.0, epsilon=1.0):
        '''
        Set Gaussian wall potential
        '''
        self.wall_force_gauss = md.external.wall.Gaussian(walls=self.walls)
        for ptype in self.particle_types:
            self.wall_force_gauss.params[ptype] = dict(epsilon=1.0, sigma=3.0, r_cut=r_cut)

    def update_wall_potential(self, sigma=3.0, epsilon=1.0):
        '''
        Update wall potential
        '''
        for ptype in self.particle_types:
            self.wall_force_gauss.params[ptype] = dict(epsilon=1.0, sigma=3.0, r_cut=10.0)

    def disable_wall_potential(self):
        '''
        Disable wall potential (remove from integrator forces)
        '''
        self._disabled_forces.add(id(self.wall_force_gauss))
        integrator = self.simulation.operations.integrator
        if integrator is not None and self.wall_force_gauss in integrator.forces:
            integrator.forces.remove(self.wall_force_gauss)

    def set_lj_wall_potential(self, r_cut=2.5, sigma=1.0, epsilon=10.0):
        '''
        Set LJ wall potential for strong confinement during LJ phase.
        '''
        self.wall_force_lj = md.external.wall.LJ(walls=self.walls)
        for ptype in self.particle_types:
            self.wall_force_lj.params[ptype] = dict(
                epsilon=epsilon, sigma=sigma,
                r_cut=sigma * 2.0**(1.0/6))

    def disable_lj_wall_potential(self):
        '''
        Disable LJ wall potential
        '''
        self._disabled_forces.add(id(self.wall_force_lj))
        integrator = self.simulation.operations.integrator
        if integrator is not None and self.wall_force_lj in integrator.forces:
            integrator.forces.remove(self.wall_force_lj)

    def zero_velocities(self):
        '''Zero all particle velocities and angular momenta.'''
        snap = self.simulation.state.get_snapshot()
        if snap.communicator.rank == 0:
            snap.particles.velocity[:] = 0.0
            if hasattr(snap.particles, 'angmom'):
                snap.particles.angmom[:] = (0.0, 0.0, 0.0, 0.0)
        self._restore_legacy_float_snapshot(snap)

    @staticmethod
    def _raise_for_nonfinite_particle_positions(positions):
        particle_ids = nonfinite_particle_ids(positions)
        if not particle_ids:
            return
        preview = ', '.join(map(str, particle_ids[:10]))
        if len(particle_ids) > 10:
            preview += ', ...'
        raise RuntimeError(
            'Non-finite particle coordinates detected for %d particle(s) '
            '(ids: %s); refusing to replace invalid dynamics with origin '
            'coordinates' % (len(particle_ids), preview))

    def assert_finite_particle_positions(self):
        """Fail if the current snapshot contains a NaN or infinity."""
        snapshot = self.simulation.state.get_snapshot()
        self._raise_for_nonfinite_particle_positions(
            snapshot.particles.position)

    def clamp_particles_to_box(self, margin=1.0):
        '''
        Clamp all particle positions to within the simulation box, with a margin
        from the walls.
        '''
        snap = self.simulation.state.get_snapshot()
        box = self.simulation.state.box
        Lx, Ly, Lz = box.Lx, box.Ly, box.Lz
        half_Lx = 0.5 * Lx - margin
        half_Ly = 0.5 * Ly - margin
        half_Lz = 0.5 * Lz - margin

        positions = snap.particles.position
        self._raise_for_nonfinite_particle_positions(positions)

        if min(half_Lx, half_Ly, half_Lz) <= 0:
            raise RuntimeError(
                'Simulation box %.6g x %.6g x %.6g nm is too small for a '
                '%.6g nm clamp margin; resize the box before clamping' %
                (Lx, Ly, Lz, margin))

        clamped = 0
        for i in range(len(positions)):
            changed = False
            if positions[i][0] > half_Lx:
                positions[i][0] = half_Lx
                changed = True
            elif positions[i][0] < -half_Lx:
                positions[i][0] = -half_Lx
                changed = True
            if positions[i][1] > half_Ly:
                positions[i][1] = half_Ly
                changed = True
            elif positions[i][1] < -half_Ly:
                positions[i][1] = -half_Ly
                changed = True
            if positions[i][2] > half_Lz:
                positions[i][2] = half_Lz
                changed = True
            elif positions[i][2] < -half_Lz:
                positions[i][2] = -half_Lz
                changed = True
            if changed:
                clamped += 1

        if clamped > 0:
            misctools.color_print('Clamped %d particles to box (margin=%.1f)' % (clamped, margin))
            snap.particles.position[:] = positions
            # Zero velocities of clamped particles to prevent immediate re-escape
            snap.particles.velocity[:] = 0.0
            self._restore_legacy_float_snapshot(snap)

    def set_distance_constraints(self):
        '''
        Create distance constraint potential
        '''
        # v4: distance constraints API changed
        self.distance_constraints = md.constrain.Distance(tolerance=0.0001)

    def enable_distance_constraints(self):
        integrator = self.simulation.operations.integrator
        if integrator is not None and self.distance_constraints not in integrator.constraints:
            integrator.constraints.append(self.distance_constraints)

    def disable_distance_constraints(self):
        integrator = self.simulation.operations.integrator
        if integrator is not None and self.distance_constraints in integrator.constraints:
            integrator.constraints.remove(self.distance_constraints)

    def read_distances(self):
        '''
        Read distances for the bonds via snapshot
        '''
        self.bond_distances = {}
        snap = self.simulation.state.get_snapshot()
        if snap.communicator.rank == 0:
            positions = snap.particles.position
            bond_types = snap.bonds.types
            for i in range(snap.bonds.N):
                a, b = snap.bonds.group[i]
                btype = bond_types[snap.bonds.typeid[i]]
                if btype not in self.bond_distances:
                    self.bond_distances[btype] = {}
                dist = mathtools.eular_distance(positions[a], positions[b])
                self.bond_distances[btype][(a, b)] = dist

    def check_far_bond_convergence(self,
                                   r0=0.68,
                                   max_strain_threshold=0.5,
                                   frac_gt_20pct_threshold=0.05,
                                   per_bond_r0_map=None):
        '''
        Convergence gate for the RB stage: measure the strain distribution
        of "far" interbody bonds (crossover / ssDNA-tether couplings between
        rigid bodies that are NOT backbone-adjacent on the same helix).

        Two modes:

          - Scalar r0 (default): strain = (L - r0) / r0, symmetric. Bond
            passes if |strain| < threshold. Used by legacy callers.

          - Per-bond r0 (per_bond_r0_map not None): upper-bounded strain
            strain_pos = max(0, (L - r0_pair) / r0_pair) with
            r0_pair = max(r0, per_bond_r0_map[pair]). A bond is penalized
            only when stretched beyond both the scalar floor and its own
            cadnano-predicted initial distance. Over-compaction contributes
            zero strain. See docs/071_design_specific_r0_gate.md.

        Returns (passed: bool, metrics: dict). `passed` requires:
          - max_strain_* < max_strain_threshold
          - frac_strained_gt_20pct < frac_gt_20pct_threshold

        Used as:
          - the early-exit predicate inside multi_body_protocol and
            minimize_protocol (replaces the legacy
            min_interbody_distance < bond_tolerance check).

        Requires that read_distances() has been called immediately prior to
        populate self.bond_distances['interbody'], and that sim_prep.py has
        populated self.interbody_near_map (via prepare_rb_harmonic_bonds).
        '''
        if not hasattr(self, 'bond_distances') or 'interbody' not in self.bond_distances:
            return False, {'error': 'no interbody bond_distances; call read_distances() first'}
        if not hasattr(self, 'interbody_near_map'):
            return False, {'error': 'no interbody_near_map; sim_prep did not populate it'}

        far_pairs = []
        lengths_far = []
        lengths_near = []
        # HOOMD may store bond.a/bond.b in a different order than sim_prep
        # recorded (e.g. after internal reordering on snapshot round-trip).
        # Fall back to the reversed pair when the direct lookup misses so
        # near/far classification stays stable regardless of tuple order.
        for pair, dist in self.bond_distances['interbody'].items():
            if pair in self.interbody_near_map:
                is_near = self.interbody_near_map[pair]
            else:
                is_near = self.interbody_near_map.get((pair[1], pair[0]), False)
            if is_near:
                lengths_near.append(dist)
            else:
                far_pairs.append(pair)
                lengths_far.append(dist)

        n_far = len(lengths_far)
        if n_far == 0:
            # No far contacts → nothing to fail the gate. Treat as passed.
            return True, {
                'n_far': 0,
                'n_near': len(lengths_near),
                'mean_nm': 0.0,
                'max_nm': 0.0,
                'strain_mean': 0.0,
                'strain_max': 0.0,
                'frac_strained_gt_20pct': 0.0,
                'frac_strained_gt_50pct': 0.0,
                'r0': r0,
                'strain_mode': ('scalar' if per_bond_r0_map is None
                                else 'per_bond'),
                'max_strain_threshold': max_strain_threshold,
                'frac_gt_20pct_threshold': frac_gt_20pct_threshold,
                'note': 'no far contacts',
            }

        import numpy as np
        arr = np.asarray(lengths_far)

        if per_bond_r0_map is None:
            strain = (arr - r0) / r0
            abs_strain = np.abs(strain)
            max_strain = float(abs_strain.max())
            strain_mean = float(strain.mean())
            strain_max = max_strain
            frac_gt_20 = float((abs_strain > 0.20).mean())
            frac_gt_50 = float((abs_strain > 0.50).mean())
            mode = 'scalar'
        else:
            def _r0_lookup(p: tuple) -> float:
                if p in per_bond_r0_map:
                    return float(per_bond_r0_map[p])
                return float(per_bond_r0_map.get((p[1], p[0]), r0))
            r0_pair = np.array([
                max(float(r0), _r0_lookup(p))
                for p in far_pairs
            ])
            strain_pos = np.maximum(0.0, (arr - r0_pair) / r0_pair)
            max_strain = float(strain_pos.max())
            strain_mean = float(strain_pos.mean())
            strain_max = max_strain
            frac_gt_20 = float((strain_pos > 0.20).mean())
            frac_gt_50 = float((strain_pos > 0.50).mean())
            mode = 'per_bond'

        passed = (max_strain < max_strain_threshold and
                  frac_gt_20 < frac_gt_20pct_threshold)

        metrics = {
            'n_far': n_far,
            'n_near': len(lengths_near),
            'mean_nm': float(arr.mean()),
            'max_nm': float(arr.max()),
            'strain_mean': strain_mean,
            'strain_max': strain_max,
            'frac_strained_gt_20pct': frac_gt_20,
            'frac_strained_gt_50pct': frac_gt_50,
            'r0': r0,
            'strain_mode': mode,
            'max_strain_threshold': max_strain_threshold,
            'frac_gt_20pct_threshold': frac_gt_20pct_threshold,
        }
        return passed, metrics

    def read_distance(self, particle_id_a, particle_id_b):
        '''
        Get the distance between two particles
        '''
        snap = self.simulation.state.get_snapshot()
        if snap.communicator.rank == 0:
            N = snap.particles.N
            if particle_id_a < N and particle_id_b < N:
                return mathtools.eular_distance(
                    snap.particles.position[particle_id_a],
                    snap.particles.position[particle_id_b])
        return None

    def center_particles(self):
        '''
        Center particles without resetting the live acceleration cache.

        HOOMD 2 updates particle positions in place, so the next velocity
        Verlet half-step uses the acceleration from the preceding force stage.
        A HOOMD 7 ``State.set_snapshot`` round trip marks acceleration unset
        and recomputes it before that half-step.
        '''
        snap = self.simulation.state.get_snapshot()
        if snap.communicator.rank == 0:
            wrapped = bool(np.any(np.asarray(snap.particles.image) != 0))
            positions = np.asarray(
                unwrapped_positions(snap), dtype=np.float64).copy()
            center_mass = np.mean(positions, axis=0)
            self.current_particle_positions = positions - center_mass
            self.current_Lmax = (np.max(self.current_particle_positions, axis=0) -
                                 np.min(self.current_particle_positions, axis=0))
        else:
            raise RuntimeError(
                'Rigid-body centering currently requires one MPI rank')

        if not wrapped:
            with self.simulation.state.cpu_local_snapshot as local:
                local.particles.position[:] -= center_mass
            return

        # A structure that crossed a periodic boundary is measured and centered
        # from its unwrapped coordinates; the wrapped ones would span the box
        # and put the mean between the two halves. HOOMD 3+ does not wrap in
        # set_box, so the box must already enclose the centered coordinates:
        # grow it first, then write them back with the image flags cleared.
        box = self.simulation.state.box
        required = 2.0 * np.max(np.abs(self.current_particle_positions), axis=0) + 4.0
        current = np.array([box.Lx, box.Ly, box.Lz], dtype=np.float64)
        if np.any(required > current):
            enclosing = np.maximum(current, required)
            self.simulation.state.set_box(hoomd.Box(
                Lx=enclosing[0], Ly=enclosing[1], Lz=enclosing[2]))
        with self.simulation.state.cpu_local_snapshot as local:
            order = np.asarray(local.particles.tag)
            local.particles.position[:] = self.current_particle_positions[order]
            local.particles.image[:] = 0

    def make_init_gsd(self, init_filename):
        '''
        Make init gsd file
        '''
        # v4: write a single-frame GSD using the GSD writer
        hoomd.write.GSD.write(state=self.simulation.state, filename=init_filename, mode='wb')

    def set_restart_gsd(self, gsd_file):
        '''
        Set restart gsd file
        '''
        self.restart_filename = gsd_file

    def set_movie_gsd(self, gsd_file):
        '''
        Set movie gsd file
        '''
        self.movie_filename = gsd_file

    def set_backup_gsd(self, gsd_file):
        '''
        Set backup movie gsd file
        '''
        self.backup_filename = gsd_file

    def set_langevin_movie_gsd(self, gsd_file):
        '''
        Set the GSD filename for phase_2 Langevin dynamics trajectory
        '''
        self.langevin_movie_filename = gsd_file

    def switch_movie_gsd(self, new_gsd_file):
        '''
        Switch movie dump to a new GSD file (for phase splitting).
        Disables current movie_dump and creates a new one pointing at new_gsd_file.
        '''
        if hasattr(self, 'movie_dump') and self.movie_dump:
            # HOOMD 2's phase-1 writer retained the terminal minimized state.
            # Preserve that boundary before detaching the aggressively
            # buffered HOOMD 7 writer.
            self.write_movie_endpoint(force=True)
            self.movie_dump.flush()
            self.simulation.operations.writers.remove(self.movie_dump)

        self.movie_filename = new_gsd_file
        self._movie_endpoint_written_step = None
        trigger = hoomd.trigger.Periodic(period=int(self.gsd_dump_period))
        mode = 'wb' if getattr(self, 'overwrite_movie', True) else 'ab'
        self.movie_dump = hoomd.write.GSD(
            filename=new_gsd_file,
            trigger=trigger,
            mode=mode,
            filter=hoomd.filter.All(),
            dynamic=['property', 'particles/image'],
            logger=self._particle_logger)
        self.movie_dump.write_diameter = True
        self.simulation.operations.writers.append(self.movie_dump)

    def write_movie_endpoint(self, force=False):
        """Ensure the active trajectory contains the current live timestep.

        Periodic GSD analyzers run only on their absolute cadence. A short
        terminal leg or convergence stop can therefore complete between dump
        points and leave phase 2 absent or missing its endpoint. ``force`` is
        used after snapshot restoration, where a cadence-aligned periodic frame
        can describe the state that was just rejected rather than the live one.
        """
        current_step = int(self.simulation.timestep)
        self.num_steps = current_step
        if getattr(self, '_movie_endpoint_written_step', None) == current_step:
            return False
        period = int(self.gsd_dump_period)
        if force or current_step == 0 or current_step % period:
            old_trigger = self.movie_dump.trigger
            try:
                self.movie_dump.trigger = hoomd.trigger.On(current_step)
                self.simulation.run(0, write_at_start=True)
                self.movie_dump.flush()
                self._movie_endpoint_written_step = current_step
                return True
            finally:
                self.movie_dump.trigger = old_trigger
        return False

    def set_UC3B_pdb_file(self, pdb_file):
        '''
        Set Pdb file name
        '''
        self.uc3b_pdb_filename = pdb_file

    def set_FULL_pdb_file(self, pdb_file):
        '''
        Set Pdb file name
        '''
        self.full_pdb_filename = pdb_file

    def save_backup_gsd(self, step_number):
        '''
        Save backup gsd
        '''
        if os.path.isfile(self.movie_filename):
            # Read movie trajectories
            movie_trajectories = gsd.hoomd.open(self.movie_filename, mode='r')

            # Open backup file for write
            if os.path.isfile(self.backup_filename):
                backup_trajectories = gsd.hoomd.open(self.backup_filename, mode='r+')
            else:
                backup_trajectories = gsd.hoomd.open(self.backup_filename, mode='w')

            # Append the backup file
            backup_trajectories.append(movie_trajectories[-1])

        return 1

    def determine_box_dimensions(self, scale=2.0):
        '''
        Estimate the box dimensions from particle coordinates
        '''
        self.Lx = math.ceil(scale*self.origami.Lx)
        self.Ly = math.ceil(scale*self.origami.Ly)
        self.Lz = math.ceil(scale*self.origami.Lz)

        self.Lmax = np.max([self.Lx, self.Ly, self.Lz])

    def set_box_dimensions(self, L=[]):
        '''
        Set box dimenstions
        '''
        if len(L) == 3:
            self.Lx = L[0]
            self.Ly = L[1]
            self.Lz = L[2]
        else:
            self.Lx = self.Lmax
            self.Ly = self.Lmax
            self.Lz = self.Lmax

        misctools.color_print('Box dimensions are: %d-%d-%d nm' % (self.Lx, self.Ly, self.Lz))

    def update_box_dimensions(self, new_Lx, new_Ly, new_Lz):
        '''
        Set box dimenstions
        '''

        new_box = hoomd.Box(Lx=new_Lx, Ly=new_Ly, Lz=new_Lz)
        self.simulation.state.set_box(new_box)

        misctools.color_print('Box dimensions are: %d-%d-%d nm' % (new_Lx, new_Ly, new_Lz))

    def initialize_relax_md(self, gpu_id=0, force_cpu=False, verbose_level=10, verbose_output=None):
        '''
        Initialize relaxation protocol
        '''
        notice_level = 1 if verbose_level == 0 else verbose_level
        message_filename = verbose_output if verbose_level == 0 else None
        if force_cpu:
            device = hoomd.device.CPU(
                notice_level=notice_level,
                message_filename=message_filename)
        else:
            device = hoomd.device.GPU(
                gpu_id=gpu_id,
                notice_level=notice_level,
                message_filename=message_filename)
            # Preserve the reference simulator's --gpu_error_checking mode.
            # This synchronizes after GPU calls so the first failing kernel is
            # reported as a Python exception instead of surfacing later as an
            # unclassified native crash.
            device.gpu_error_checking = True

        self.simulation = hoomd.Simulation(device=device, seed=self.random_seed)

    def reinitialize_relax_md(self):
        '''
        Reinitialize relaxation protocol
        '''
        # Preserve the selected device. The HOOMD 2 context reset did not
        # silently move a GPU run onto the CPU, and neither should this
        # compatibility entry point.
        if hasattr(self, 'simulation') and self.simulation is not None:
            device = self.simulation.device
        else:
            device = hoomd.device.auto_select()
        self.simulation = hoomd.Simulation(device=device, seed=self.random_seed)

    def set_new_simulation_context(self):
        '''
        Set new simulation context
        '''
        # v4: create new simulation object
        if hasattr(self, 'simulation') and self.simulation is not None:
            device = self.simulation.device
        else:
            device = hoomd.device.CPU()
        self.simulation = hoomd.Simulation(device=device, seed=self.random_seed)

    def take_snapshot(self):
        '''
        Take system synapshot and save it to initial configuration file
        '''
        # Store the previous snapshot
        self.previous_snapshot = self.final_snapshot

        # Take the new snapshot
        self.final_snapshot = self.simulation.state.get_snapshot()

    def calculate_rmsd(self, tolerance=0.1):
        '''
        Calculate rmsd between the previous and final(current) snapshots
        '''
        if self.final_snapshot and self.previous_snapshot:
            diff_coor = self.final_snapshot.particles.position - self.previous_snapshot.particles.position

            # Distance square
            root_diff2_dist = np.sqrt(np.sum(diff_coor**2, axis=1))

            # Pick only the significant difference
            significant = np.argwhere(root_diff2_dist >= tolerance)

            # Measure RMSD
            if len(significant) == 0:
                self.rmsd = 0
            else:
                self.rmsd = np.mean(root_diff2_dist[significant])

            return self.rmsd
        else:
            return mathtools.INFINITY

    def _add_topology_to_snapshot(self, snap):
        '''
        Add bonds, angles, dihedrals to snapshot before state creation.
        v4 requires all topology in snapshot — cannot add after create_state_from_snapshot().
        '''
        # Bonds
        valid_bonds = [(ids, btype) for ids, btype in self.harmonic_bonds.items()
                       if ids[0] is not None and ids[1] is not None]
        skipped = len(self.harmonic_bonds) - len(valid_bonds)
        if skipped > 0:
            misctools.color_print('Warning: skipped %d bonds with unassigned particle IDs' % skipped)

        snap.bonds.N = len(valid_bonds)
        bond_type_list = snap.bonds.types
        for i, (ids, btype) in enumerate(valid_bonds):
            snap.bonds.typeid[i] = bond_type_list.index(btype)
            snap.bonds.group[i] = [ids[0], ids[1]]

        # One repulsive-core pair per stacked base pair. Bonded pairs are
        # excluded from the neighbor list, so the core is a special pair.
        if 'b-b-core' in snap.pairs.types:
            core_pairs = sorted({tuple(sorted((int(ids[0]), int(ids[1]))))
                                 for ids, btype in valid_bonds
                                 if btype in ('b-b-near', 'b-b-far')})
            snap.pairs.N = len(core_pairs)
            core_type = snap.pairs.types.index('b-b-core')
            for i, ids in enumerate(core_pairs):
                snap.pairs.typeid[i] = core_type
                snap.pairs.group[i] = list(ids)

        # Angles
        snap.angles.N = len(self.harmonic_angles)
        angle_type_list = snap.angles.types
        for i, (ids, atype) in enumerate(self.harmonic_angles.items()):
            snap.angles.typeid[i] = angle_type_list.index(atype)
            snap.angles.group[i] = list(ids)

        # Dihedrals
        snap.dihedrals.N = len(self.harmonic_dihedrals)
        dih_type_list = snap.dihedrals.types
        for i, (ids, dtype) in enumerate(self.harmonic_dihedrals.items()):
            snap.dihedrals.typeid[i] = dih_type_list.index(dtype)
            snap.dihedrals.group[i] = list(ids)

        return snap

    def create_harmonic_bonds(self):
        '''
        Create interbody bonds — v4: must be added to snapshot before state creation.
        This method is kept for API compatibility but bonds should be added via
        _add_topology_to_snapshot() instead.
        '''
        pass  # Bonds added via snapshot in v4

    def create_harmonic_angles(self):
        '''
        Create harmonic angles — v4: added via snapshot
        '''
        pass

    def create_harmonic_dihedrals(self):
        '''
        Create harmonic dihedrals — v4: added via snapshot
        '''
        pass

    def run(self, num_steps=1e5, profile=False):
        """Advance a relative number of steps with deadline checks."""
        requested = int(num_steps)
        if requested < 0:
            raise ValueError('num_steps must be non-negative')
        if requested == 0:
            chunk_timing = getattr(self, '_active_fire_chunk_timing', None)
            operation_started = (
                time.perf_counter() if chunk_timing is not None else None)
            try:
                self.simulation.run(0)
            finally:
                if chunk_timing is not None:
                    chunk_timing['simulation_run_seconds'] += (
                        time.perf_counter() - operation_started)
                    chunk_timing['simulation_run_calls'] += 1
            self.num_steps = int(self.simulation.timestep)
            self.assert_finite_particle_positions()
            return
        chunks = step_chunks(requested, max(1, requested // 10))
        try:
            for chunk_steps in chunks:
                deadline = getattr(self, '_walltime_deadline', None)
                now = datetime.datetime.timestamp(datetime.datetime.now())
                if deadline is not None and now >= deadline:
                    self.walltime_hit = True
                    misctools.color_print(
                        'Simulation wall-time deadline reached; stopping at '
                        'timestep %d.' % self.simulation.timestep,
                        background_color='on_yellow')
                    break
                chunk_timing = getattr(
                    self, '_active_fire_chunk_timing', None)
                operation_started = (
                    time.perf_counter() if chunk_timing is not None else None)
                try:
                    self.simulation.run(chunk_steps)
                finally:
                    if chunk_timing is not None:
                        chunk_timing['simulation_run_seconds'] += (
                            time.perf_counter() - operation_started)
                        chunk_timing['simulation_run_calls'] += 1
                self.num_steps = int(self.simulation.timestep)
                if profile:
                    misctools.color_print(
                        'HOOMD profile: timestep=%d tps=%.8g '
                        'last_run_walltime_s=%.8g'
                        % (self.num_steps, self.simulation.tps,
                           self.simulation.walltime),
                        'cyan')
            self.assert_finite_particle_positions()
        except Exception:
            recorder = getattr(self, 'record_nlist_provenance', None)
            if recorder is not None:
                recorder('run-error')
            raise
        recorder = getattr(self, 'record_nlist_provenance', None)
        if recorder is not None:
            recorder('post-run')

    def run_upto(self, num_steps=1e5, profile=False):
        if self.walltime_hit:
            return
        current = int(self.simulation.timestep)
        target = int(num_steps)
        if target > current:
            self.run(target - current, profile=profile)
        else:
            self.num_steps = current

    def read_gsd(self):
        '''
        Read gsd file
        '''
        self.trajectory     = gsd.hoomd.open(self.gsd_filename, 'r')
        self.final_snapshot = self.trajectory[-1]

    def _swap_integrator_to_fire(self):
        '''Switch simulation to use FIRE integrator.'''
        self._apply_forces_to_integrator(self.mode_minimize_fire)
        # Transfer rigid constraint from old integrator
        if hasattr(self, 'rigid_constraint') and self.rigid_constraint is not None:
            old = self.simulation.operations.integrator
            if old is not None and old is not self.mode_minimize_fire and old.rigid is not None:
                old.rigid = None
            self.mode_minimize_fire.rigid = self.rigid_constraint
        self.simulation.operations.integrator = self.mode_minimize_fire

    def _swap_integrator_to_method(self, method, time_step=0.0001):
        '''Switch simulation to use standard MD integrator with given method.'''
        if not hasattr(self, '_md_integrator') or self._md_integrator is None:
            self._md_integrator = md.Integrator(dt=time_step, methods=[method])
        else:
            self._md_integrator.dt = time_step
            self._md_integrator.methods = [method]
        self._apply_forces_to_integrator(self._md_integrator)
        # Transfer rigid constraint from old integrator
        if hasattr(self, 'rigid_constraint') and self.rigid_constraint is not None:
            old = self.simulation.operations.integrator
            if old is not None and old is not self._md_integrator and old.rigid is not None:
                old.rigid = None
            self._md_integrator.rigid = self.rigid_constraint
        self.simulation.operations.integrator = self._md_integrator

    def folding_protocol_run_upto(self, nve_steps=0, nvt_steps=0, langevin_steps=0):
        '''
        Folding protocol run — swap integrators instead of enable/disable.
        '''
        if self.walltime_hit:
            return

        if nve_steps > 0:
            self._swap_integrator_to_fire()
            self.num_steps += int(nve_steps)
            self.run_upto(self.num_steps)
            if self.walltime_hit:
                return

        if nvt_steps > 0:
            self._swap_integrator_to_method(
                self.nvt, time_step=getattr(self, '_nvt_dt', 0.0001))
            self.num_steps += int(nvt_steps)
            self.run_upto(self.num_steps)
            if self.walltime_hit:
                return

        if langevin_steps > 0:
            self._swap_integrator_to_method(
                self.langevin,
                time_step=getattr(self, '_langevin_dt', 0.0001))
            requested = int(langevin_steps)
            chunks = step_chunks(requested, max(1, requested // 10))
            completed = 0
            for chunk_steps in chunks:
                self.num_steps += chunk_steps
                self.run_upto(self.num_steps)
                if self.walltime_hit:
                    break
                completed += chunk_steps
                pct = int(round(100.0 * completed / requested))
                misctools.color_print(
                    f'  Langevin progress: {pct}%  (step {self.num_steps})')

    def _windowed_drift(self, positions_now, positions_then, tolerance=0.1):
        '''
        Reference-free convergence observable: the mean displacement of the
        particles that moved appreciably between two snapshots taken a fixed
        number of steps apart. This needs no cryo-EM reference — it measures how
        much the structure is still moving, which is exactly what a stopping rule
        for a novel design can see. Mirrors calculate_rmsd's significant-mask so
        thermal jitter of near-stationary particles does not dominate.
        '''
        diff = positions_now - positions_then
        dist = np.sqrt(np.sum(diff**2, axis=1))
        significant = dist >= tolerance
        if not np.any(significant):
            return 0.0
        return float(np.mean(dist[significant]))


    def folding_protocol_run(self, nve_steps=0, nvt_steps=0, langevin_steps=0):
        '''
        Folding protocol run (non-upto version)
        '''
        if self.walltime_hit:
            return

        if nve_steps:
            self._swap_integrator_to_fire()
            self.run(int(nve_steps))
            if self.walltime_hit:
                return

        if nvt_steps:
            self._swap_integrator_to_method(
                self.nvt, time_step=getattr(self, '_nvt_dt', 0.0001))
            self.run(int(nvt_steps))
            if self.walltime_hit:
                return

        if langevin_steps:
            self._swap_integrator_to_method(
                self.langevin,
                time_step=getattr(self, '_langevin_dt', 0.0001))
            self.run(int(langevin_steps))

    def create_dummy_bonds(self):
        '''
        Create dummy bonds — v4: added via snapshot
        '''
        pass  # Added via _add_rb_topology_to_snapshot()

    def create_special_pair_bonds(self):
        '''
        Create special pair bonds — v4: added via snapshot
        '''
        pass  # Added via _add_rb_topology_to_snapshot()

    def create_special_harmonic_bonds(self):
        '''
        Create special harmonic bonds — v4: added via snapshot
        '''
        pass  # Added via _add_rb_topology_to_snapshot()

    def _add_rb_topology_to_snapshot(self, snap):
        '''
        Add all RB-stage bonds and pairs to snapshot before state creation.
        Must be called after harmonic_bonds, dummy_bonds, special_harmonic_bonds,
        and special_pair_bonds are populated.
        '''
        # Collect all bonds
        all_bonds = {}
        for d in [self.harmonic_bonds, getattr(self, 'dummy_bonds', {}),
                  getattr(self, 'special_harmonic_bonds', {})]:
            all_bonds.update(d)

        snap.bonds.N = len(all_bonds)
        bond_type_list = snap.bonds.types
        for i, (ids, btype) in enumerate(all_bonds.items()):
            snap.bonds.typeid[i] = bond_type_list.index(btype)
            snap.bonds.group[i] = list(ids)

        # Special pairs
        pairs = getattr(self, 'special_pair_bonds', {})
        snap.pairs.N = len(pairs)
        pair_type_list = snap.pairs.types
        for i, (ids, ptype) in enumerate(pairs.items()):
            snap.pairs.typeid[i] = pair_type_list.index(ptype)
            snap.pairs.group[i] = list(ids)

        return snap

    def dump_settings(self, save_period=1e4, overwrite_movie=False):
        '''
        Dump settings
        '''
        # Save dump period
        self.gsd_dump_period = int(save_period)
        # Phase switches must follow the same fresh-vs-restart policy. Using
        # overwrite=True unconditionally in switch_movie_gsd() erased the old
        # phase-2 trajectory during an otherwise append-mode restart.
        self.overwrite_movie = bool(overwrite_movie)
        self._movie_endpoint_written_step = None

        # A fresh attempt replaces the trajectory it backs up. Reset the
        # sparse backup at the same boundary so it cannot retain frames from
        # a failed auto-backoff attempt or an older invocation.
        if (overwrite_movie and hasattr(self, 'backup_filename')
                and self.backup_filename
                and os.path.isfile(self.backup_filename)):
            os.remove(self.backup_filename)

        trigger = hoomd.trigger.Periodic(period=int(save_period))
        self._particle_logger = self._make_particle_logger()

        # Restart dump (only if restart filename was set)
        self.restart_dump = None
        if hasattr(self, 'restart_filename') and self.restart_filename:
            self.restart_dump = hoomd.write.GSD(
                filename=self.restart_filename,
                trigger=trigger,
                mode='wb',
                truncate=True,
                filter=hoomd.filter.All())
            self.restart_dump.write_diameter = True
            self.simulation.operations.writers.append(self.restart_dump)

        # Backup dump (periodic crash recovery)
        self.backup_dump = None
        if hasattr(self, 'backup_filename') and self.backup_filename:
            self.backup_dump = hoomd.write.GSD(
                filename=self.backup_filename,
                trigger=trigger,
                mode='wb',
                truncate=True,
                filter=hoomd.filter.All())
            self.backup_dump.write_diameter = True
            self.simulation.operations.writers.append(self.backup_dump)

        # Movie dump
        mode = 'wb' if overwrite_movie else 'ab'
        self.movie_dump = hoomd.write.GSD(
            filename=self.movie_filename,
            trigger=trigger,
            mode=mode,
            filter=hoomd.filter.All(),
            dynamic=['property', 'particles/image'],
            logger=self._particle_logger,
        )
        self.movie_dump.write_diameter = True
        self.simulation.operations.writers.append(self.movie_dump)

        # The particle logger resolves the active forces lazily when a frame is
        # written; scalar protocol telemetry uses custom_logger.

    def set_nvt_simulation_settings(self, time_step=0.0001, kT=1.0):
        # v4: create MD integrator with MTTK thermostat
        particle_filter = hoomd.filter.All()
        thermostat = md.methods.thermostats.MTTK(kT=kT, tau=1.0)
        if self.nvt is None:
            self.nvt = md.methods.ConstantVolume(filter=particle_filter, thermostat=thermostat)

    def set_langevin_simulation_settings(self, time_step=0.0001, kT=1.0):
        # v4: create Langevin method
        particle_filter = hoomd.filter.All()
        if self.langevin is None:
            self.langevin = md.methods.Langevin(filter=particle_filter, kT=kT)

    def set_nve_simulation_settings(self, time_step=0.001):
        # v4: FIRE is the integrator
        particle_filter = hoomd.filter.All()
        nve_method = md.methods.ConstantVolume(filter=particle_filter)
        if self.mode_minimize_fire is None:
            self.mode_minimize_fire = md.minimize.FIRE(
                dt=time_step,
                force_tol=1e-1,
                angmom_tol=1e-1,
                energy_tol=1e-6,
                methods=[nve_method]
            )
            self._apply_forces_to_integrator(self.mode_minimize_fire)
        else:
            self.mode_minimize_fire.dt = time_step
            self.mode_minimize_fire.methods = [nve_method]
            if self.mode_minimize_fire._cpp_obj is not None:
                self.mode_minimize_fire.reset()
        self.simulation.operations.integrator = self.mode_minimize_fire
        if self.nve is None:
            self.nve = nve_method

    def _get_potential_energy(self):
        '''Get total potential energy from ThermodynamicQuantities.'''
        if not hasattr(self, '_thermo') or self._thermo is None:
            self._thermo = md.compute.ThermodynamicQuantities(
                filter=hoomd.filter.All())
            self.simulation.operations.computes.append(self._thermo)
            self.simulation.run(0)
        try:
            return self._thermo.potential_energy
        except (AttributeError, RuntimeError, hoomd.error.DataAccessError):
            return 0.0


class RigidBodySimulation(RBHarmonicBondsMixin,
                           RBPairPotentialsMixin,
                           RBDummyBondsMixin,
                           RBIntegrationMethodsMixin,
                           RBProtocolsMixin,
                           RBInitializationMixin,
                           RBGeometryMixin,
                           RBDiagnosticsMixin,
                           Simulation):
    '''
    Rigid body simulation class for Cadnano designs

    Modular composition using mixins for improved maintainability:
    - Force fields: Harmonic bonds, pair potentials (LJ/Gaussian), dummy bonds
    - Integration: NVE, NVT, Langevin methods
    - Protocols: Folding protocols
    - Initialization: Snapshot and rigid body creation
    - Utils: Geometry and diagnostics
    '''

    def __init__(self):
        # Initialize the parent simulation class
        super().__init__()

        # Keep the default simulation parameters
        # Only externally configurable terms belong here. Sphere/dummy/special
        # potentials are protocol staging controls, not final force-field
        # parameters; accepting them in -rbparams previously recorded values
        # that no live consumer ever read.
        self.sim_params = {'interbody': {'k': 100, 'r0': 0.68},
                           'p-b': {'k': 1000, 'r0': 1.000},
                           'lj-b-b': {'k': 1.0, 'r0': 0.0},
                           'lj-p-p': {'k': 1.0, 'r0': 1.0},
                           'lj-p-b': {'k': 1.0, 'r0': 1.0}}

        self.skip_rb_final = False

    def set_skiprbfinal(self, skip_rb_final):
        '''
        Set rb final
        '''
        self.skip_rb_final = skip_rb_final

    def make_init_vmd(self, init_vmd_file, imd_port):
        '''
        Write vmd initialization Tcl script
        '''
        # Store init vmd file
        self.init_vmd_file = init_vmd_file

        # Open file and write vmd commands
        f = open(init_vmd_file, 'w')

        # VMD Tcl lines
        vmd_commands = ['imd connect localhost %d' % (imd_port),
                        'display resize 800 600',
                        'color Display Background white',
                        'mol delrep 0 top',
                        'mol representation Bonds 0.1 12',
                        'mol color ColorID 0',
                        'mol selection {name phosphate or name base}',
                        'mol material Opaque',
                        'mol addrep top',
                        'mol representation VDW 1.4 12',
                        'mol color ColorID 7',
                        'mol selection {name phosphate}',
                        'mol material Opaque',
                        'mol addrep top',
                        'mol representation VDW 1.4 12',
                        'mol color ColorID 9',
                        'mol selection {name base}',
                        'mol material Opaque',
                        'mol addrep top'
                        ]

        # Write vmd commands
        for command in vmd_commands:
            f.write(command+"\n")

        # Close the file
        f.close()

    def update_sim_parameters(self, parameters):
        '''
        Update sim parameters from parameters dictionary
        '''

        # Read the parameters into dictionary
        self.read_sim_parameters(parameters)

        # Update the all simulation parameters
        self.params_to_harmonic_bonds()


class UC3BodySimulation(CGLJPotentialsMixin,
                        CGHarmonicBondsMixin,
                        CGHarmonicAnglesMixin,
                        CGDihedralsMixin,
                        CGIntegrationMethodsMixin,
                        CGProtocolsMixin,
                        CGDiagnosticsMixin,
                        Simulation):
    '''
    Phosphate - Base - Phosphate CG simulation class
    '''
    def __init__(self):
        # Initialize the parent simulation class
        super().__init__()

        # DNA geometry parameters
        self.dna_r = 1.0
        self.dna_a = 0.34                               # B-DNA canonical: 0.34 nm
        self.dna_gamma = 360/10.5*np.pi/180             # B-DNA solution: 10.5 bp/turn
        self.dna_alpha = 120.0*np.pi/180
        self.nick_factor = 0.01
        self.lattice_type = None

        self.dna_pp = np.sqrt(2*self.dna_r**2*(1-np.cos(self.dna_gamma))+self.dna_a**2)
        self.dna_hh = 2.12*self.dna_r
        self.dna_el = self.dna_r

        # Release defaults. Lattice-dependent values: cg/release_defaults.py
        self.sim_params = {'p-p-rigid': {'k': 1200.0, 'r0': self.dna_pp},
                           'p-p-cross': {'k': 1000.0, 'r0': 0.68},
                           'p-p-soft':  {'k': 1000.0, 'r0': self.dna_pp},
                           'p-b': {'k': 1000.0,       'r0': 0.9776873275},
                           'b-b': {'k': 1000.0,       'r0': 0.2962962204},
                           # Repulsive core between stacked bases (k = epsilon,
                           # r0 = sigma). It acts only below sigma*2^(1/6), well
                           # under the normal base spacing, and stops two bonded
                           # bases from collapsing onto each other.
                           'b-b-core': {'k': 1.0, 'r0': 0.2},

                           'axis-angle':  {'k': 800.0, 'r0': np.pi},
                           'p-b-p-angle': {'k': 200.0, 'r0': self.dna_alpha},
                           'b-b-p-angle': {'k': 1000.0, 'r0': 0.5*np.pi},

                           'backbone-dihedral': {'k': 0.0761544, 'r0': self.dna_gamma},

                           'axis-angle-nick':        {'k': 80.0, 'r0': np.pi},
                           'b-b-p-angle-nick':       {'k': 0.0, 'r0': 0.5*np.pi},
                           'backbone-dihedral-nick': {'k': 0.0021323232, 'r0': self.dna_gamma},

                           'lj-p-p-intrin': {'k': 1.0, 'r0': self.dna_pp},
                           'lj-p-p-inter':  {'k': 1.0, 'r0': self.dna_pp},
                           'lj-p-b':        {'k': 1.0, 'r0': self.dna_pp},
                           'lj-b-b':        {'k': 1.0, 'r0': 0.000},

                           'b-b-cross':         {'k': 1000.0, 'r0': 2.159805511},
                           'b-b-cross-angle':   {'k': 1000.0, 'r0': 1.658062789},
                           'p-p-cross-angle-departure': {'k': 100.0, 'r0': 0.5},
                           'p-p-cross-angle-arrival':   {'k': 100.0, 'r0': 1.1},
                           # Soft-cap forms add their live ``delta``
                           # field in set_xo_dihedral_form(). The abandoned
                           # geometry-scale ``g`` lever has no consumer and is
                           # deliberately absent, so strict override validation
                           # rejects it instead of recording an inert value.
                           'b-b-cross-dihedral': {'k': 24.82, 'r0': -0.0872664626, 'delta': 1.2},

                           'lj-h-h':          {'k': 1.0, 'r0': 0.85},           # Stacking excluded volume

                           'el-p-p':        {'k': 0.11723, 'r0': 0.951}}

        # Integrator parameters
        self.nve = {True: None, False: None}
        self.nvt = {True: None, False: None}
        self.langevin = {True: None, False: None}

        self.mode_minimize_fire = None
        self.fire_ftol = 1e-2

        # Steps per unit of execution
        self.unit_steps = 1e3

        # Dihedral functional form (see mathtools.DIHEDRAL_FORMS).
        # 'harmonic-rad' is the frozen PUB_R4 publication model.
        self.dihedral_form = 'harmonic-rad'
        self.dihedral_func = mathtools.harmonic_dihedral

        # Form for the CROSSOVER dihedral only. 'inherit' (func None)
        # reuses self.dihedral_func for the crossover term, so an un-flagged run
        # is unchanged. A softcap form additionally consumes the
        # 'delta' coeff of 'b-b-cross-dihedral'.
        self.xo_dihedral_form = 'softcap-cos'
        self.xo_dihedral_func = mathtools.XO_DIHEDRAL_FORMS['softcap-cos']

        # Topology-aware crossover-strain rule. Each instantiated
        # crossover gets theta0 = shared_theta0 - scale * designed phase strain,
        # so junctions whose adjacent spans carry different helical-phase strain
        # stop sharing one equilibrium angle. Default off (scale None) means no
        # types are generated and the model is unchanged; scale 0.0 exercises the
        # classification path with the shared angle as a code-path control.
        self.xo_strain_phi_scale = 12.0
        # Optional independent indel response, preserving legacy quantization.
        self.xo_indel_phi_scale = None
        self.xo_del_phi_scale = 5.4
        self.xo_ins_phi_scale = 2.3
        self.xo_indel_k = 110.0
        self.xo_indel_conserve_bg = True
        self.xo_indel_deadband_deg = 7.5
        self.xo_single_k_factor = None
        self.xo_single_strain_factor = 0.0
        self.xo_nick_span_factor = None
        self.xo_strain_norm_bp = 7.0
        self.xo_strain_combine = 'mean'
        self.xo_indel_type_values = {}
        self.xo_indel_by_edge = {}
        self.xo_is_single_by_edge = {}
        self.xo_single_types = set()
        # Optional axial-diagonal phosphate-to-base bond (twist-stretch coupling).
        self.pb_diag_step = 0
        self.pb_diag_zone = 'all'
        self.pb_strained_k = None
        self.pb_diag_bond_count = 0
        self.pb_strained_bond_count = 0
        # Experimental phase-localized crossover-spacing rule. The scale is
        # nm/degree and is applied around the live b-b-cross r0. None keeps the
        # historical single bond type; 0.0 is a classification-path control.
        self.xo_strain_r0_scale = None
        self.xo_strain_reference_bpt = 10.66666667  # reference pitch
        self.xo_strain_lattice_bpt = 32.0 / 3.0  # caDNAno slot requirement
        self.xo_strain_bin_deg = 2.0
        self.xo_strain_max_types = 64
        self.xo_strain_max_site_span = 1
        self.xo_strain_allow_unmapped = False
        self.xo_strain_type_values = {}
        self.xo_strain_type_counts = {}
        self.xo_strain_bond_type_values = {}
        self.xo_strain_bond_type_counts = {}
        self.xo_strain_bond_r0_values = {}
        self.xo_strain_mapped = 0
        self.xo_strain_unmapped = 0
        self.xo_strain_unmapped_beads = []
        self.xo_strain_spanless = 0
        self.xo_strain_spanless_edges = []

        # Pdb filenames
        self.uc3b_pdb_filename = None
        self.full_pdb_filename = None

        # Post-Langevin processing defaults
        self.quench_enabled = False
        self.anneal_schedule = None
        self.anneal_tmin = 0.01
        self.select_frames = 0

        # Neighbor list parameters (can be overridden via command-line)
        self.nlist_r_buff = 0.25  # Buffer radius (default reduces GPU overflow risk)
        self.nlist_check_period = 1  # Check period (1 = maximum safety, rebuild every step)
        self.nlist_nmax_cap = 512  # Cap on Nmax per type to prevent GPU OOM (0 = disabled)

    def set_dihedral_form(self, form):
        '''
        Select the UC3B dihedral functional form. Must be called before
        set_harmonic_dihedrals() so the tabulated potential is built from the
        chosen callback.
        '''
        if form not in mathtools.DIHEDRAL_FORMS:
            sys.exit('Unknown dihedral form %s (choices: %s)'
                     % (form, ', '.join(sorted(mathtools.DIHEDRAL_FORMS))))
        self.dihedral_form = form
        self.dihedral_func = mathtools.DIHEDRAL_FORMS[form]

    def set_xo_dihedral_form(self, form):
        '''
        Select the functional form of the CROSSOVER dihedral only.
        'inherit' reuses the backbone --cgdihedralform selection; 'softcap-cos'
        / 'softcap-gauss' apply a bounded-torque well (with the 'delta' coeff of
        b-b-cross-dihedral) to the crossover term while backbone dihedrals keep
        their form. Must be called before set_harmonic_dihedrals().
        '''
        if form not in mathtools.XO_DIHEDRAL_FORMS:
            sys.exit('Unknown crossover dihedral form %s (choices: %s)'
                     % (form, ', '.join(sorted(mathtools.XO_DIHEDRAL_FORMS))))
        self.xo_dihedral_form = form
        self.xo_dihedral_func = mathtools.XO_DIHEDRAL_FORMS[form]
        cross = self.sim_params['b-b-cross-dihedral']
        if self.xo_dihedral_func is None:
            # ``delta`` is not an input to inherited harmonic/cosine forms.
            # Removing it makes an explicit delta override fail validation
            # rather than appear in provenance without affecting HOOMD.
            cross.pop('delta', None)
        else:
            cross.setdefault('delta', 1e6)

    def set_pb_diag(self, step, zone='all', strained_k=None):
        """Enable or disable optional axial-diagonal phosphate-to-base bonds.

        When step == 0 (default), sim_params is untouched and no bonds are added.
        When step > 0, registers 'p-b-diag' in sim_params so -cgparams
        p-b-diag:k:r0 passes validation and reaches HOOMD.
        """
        step = int(step or 0)
        if step < 0:
            raise ValueError('pb_diag_step must be non-negative, got %r' % (step,))
        zone = str(zone or 'all')
        if zone not in ('all', 'indel', 'strained'):
            raise ValueError("pb_diag_zone must be 'all', 'indel', or 'strained', got %r" % (zone,))
        if strained_k is not None:
            strained_k = float(strained_k)
            if not math.isfinite(strained_k) or strained_k < 0:
                raise ValueError('pb_strained_k must be finite and non-negative')
            if step <= 0:
                raise ValueError('pb_strained_k requires pb_diag_step > 0')
            if zone == 'all':
                raise ValueError("pb_strained_k requires pb_diag_zone != 'all'")
        self.pb_diag_step = step
        self.pb_diag_zone = zone
        self.pb_strained_k = strained_k
        if step > 0:
            default_r0 = math.sqrt(self.dna_r ** 2 + (step * self.dna_a) ** 2)
            self.sim_params.setdefault('p-b-diag', {'k': 0.0, 'r0': default_r0})
        else:
            self.sim_params.pop('p-b-diag', None)

    def read_nick_state(self):
        '''Read the live near/far nick coefficients back out of HOOMD.

        Reading the tables rather than trusting the dictionary is the whole
        point: the two disagreeing is exactly the defect this machinery exists
        to make visible.
        '''
        live = {}
        for name in ('axis-angle-near-nick', 'axis-angle-far-nick',
                     'b-b-p-angle-near-nick', 'b-b-p-angle-far-nick'):
            live[name] = self.harmonic_angle.params[name]['k']
        for name in ('backbone-dihedral-near-nick', 'backbone-dihedral-far-nick'):
            live[name] = self._dihedral_live_coefficients[name]['kappa']
        return live

    def log_nick_state(self, tag):
        '''Emit the live-versus-dictionary nick diagnostic for one run phase.'''
        try:
            live = self.read_nick_state()
        except Exception as exc:                       # tables not built yet
            print('[nick-resolved] at=%s unavailable (%r)' % (tag, exc), flush=True)
            return None
        print(nick_resolution.format_nick_state(tag, live, self.sim_params),
              flush=True)
        return live

    def resolve_nick_coefficients(self, cg_parameters, nick_factor, overrides):
        '''Read -cgparams and resolve the nick spring constants into sim_params.

        Priority is nickfactor x parent < -cgparams pin < absolute override.
        Nothing is pushed to HOOMD here; the caller pushes the complete
        dictionary once with push_sim_parameters(), after every nick input has
        been folded in.
        '''
        pinned = nick_resolution.pinned_nick_k_keys(cg_parameters)
        self.read_sim_parameters(cg_parameters)
        self.nick_factor = nick_factor
        resolved = nick_resolution.resolve_nick_k(
            self.sim_params, nick_factor, pinned, overrides)
        for nick_key, value in resolved.items():
            self.sim_params[nick_key]['k'] = value
        return resolved

    def push_sim_parameters(self):
        '''Push the resolved parameter dictionary to every live table.'''
        self.params_to_harmonic_bonds()
        self.params_to_harmonic_angles()
        self.params_to_harmonic_dihedrals()

    def set_dna_geometry(self, dna_a=None, dna_r=None, dna_gamma_deg=None):
        '''
        Set DNA geometry parameters and recompute all derived values.
        dna_gamma_deg is in degrees (e.g. 34.3 for 10.5 bp/turn).
        '''
        if dna_a is not None:
            self.dna_a = dna_a
        if dna_r is not None:
            self.dna_r = dna_r
        if dna_gamma_deg is not None:
            self.dna_gamma = dna_gamma_deg * np.pi / 180

        # Recompute dependent parameters
        self.dna_pp = np.sqrt(2*self.dna_r**2*(1-np.cos(self.dna_gamma))+self.dna_a**2)
        self.dna_hh = 2.12*self.dna_r
        self.dna_el = self.dna_r

        # Update all sim_params entries that depend on geometry
        self.sim_params['p-p-rigid']['r0'] = self.dna_pp
        self.sim_params['p-p-cross']['r0'] = self.dna_pp
        self.sim_params['p-p-soft']['r0'] = self.dna_pp
        self.sim_params['p-b']['r0'] = self.dna_r
        self.sim_params['b-b']['r0'] = self.dna_a
        self.sim_params['backbone-dihedral']['r0'] = self.dna_gamma
        self.sim_params['backbone-dihedral-nick']['r0'] = self.dna_gamma
        self.sim_params['p-p-cross-angle-departure']['r0'] = 50 * np.pi / 180
        self.sim_params['p-p-cross-angle-arrival']['r0'] = 50 * np.pi / 180
        self.sim_params['b-b-cross']['r0'] = self.dna_hh
        self.sim_params['el-p-p']['r0'] = self.dna_el
        self.sim_params['lj-p-p-intrin']['r0'] = self.dna_pp
        self.sim_params['lj-p-p-inter']['r0'] = self.dna_pp
        self.sim_params['lj-p-b']['r0'] = self.dna_pp
        self.sim_params['lj-h-h']['r0'] = self.dna_a

    def set_lattice_geometry(self, lattice_type):
        '''
        Apply all lattice-specific geometry defaults (spacing + crossover angles).
        Convenience method that calls both set_lattice_spacing() and
        set_lattice_crossover_angles().
        '''
        self.set_lattice_spacing(lattice_type)
        self.set_lattice_crossover_angles(lattice_type)
        self.lattice_type = lattice_type

    def set_lattice_spacing(self, lattice_type):
        '''
        Apply lattice-specific inter-helix spacing.

        Inter-helix spacing from cryo-EM internal helix measurements (Kube et al. 2020):
          square lattice:   2.53 nm (mean of 4V5X, 7ARE, 7ARV, 7ARY interior pairs)
          honeycomb lattice: 2.33 nm (7ART interior pairs)

        Previous crystallographic values (Ke 2009 / Douglas 2009): square 2.73, honeycomb 2.54.
        Cryo-EM values are smaller because origami crossover constraints compress helices
        relative to free B-DNA crystal packing.
        '''
        lattice_hh = {'square': 2.53, 'honeycomb': 2.33}
        if lattice_type in lattice_hh:
            self.dna_hh = lattice_hh[lattice_type]
            self.sim_params['b-b-cross']['r0'] = self.dna_hh
            print(f"  Lattice spacing ({lattice_type}): b-b-cross r0 = {self.dna_hh:.2f} nm")

    def set_lattice_crossover_angles(self, lattice_type):
        '''
        Apply lattice-specific crossover P-B-P angle rest values.

        Under minor-groove 120-deg phosphate placement, departure and arrival
        angles mirror-swap relative to the legacy major-groove layout
        (docs/021_crossover_angle_measurement.md):
          square:    departure 46°, arrival 52°
          honeycomb: departure 54°, arrival 59°
        '''
        crossover_angles = {
            'square':    {'departure': 46 * np.pi / 180, 'arrival': 52 * np.pi / 180},
            'honeycomb': {'departure': 54 * np.pi / 180, 'arrival': 59 * np.pi / 180},
        }
        if lattice_type in crossover_angles:
            angles = crossover_angles[lattice_type]
            self.sim_params['p-p-cross-angle-departure']['r0'] = angles['departure']
            self.sim_params['p-p-cross-angle-arrival']['r0'] = angles['arrival']
            print(f"  Lattice crossover angles ({lattice_type}): departure r0 = {np.degrees(angles['departure']):.0f}°, arrival r0 = {np.degrees(angles['arrival']):.0f}°")

    def make_init_vmd(self, init_vmd_file, imd_port):
        '''
        Write vmd initialization Tcl script
        '''
        # Store init vmd file
        self.init_vmd_file = init_vmd_file

        # Open file and write vmd commands
        f = open(init_vmd_file, 'w')

        # VMD Tcl lines
        vmd_commands = ['imd connect localhost %d' % (imd_port),
                        'display resize 800 600',
                        'color Display Background white',
                        'mol delrep 0 top',
                        'mol representation Bonds 0.1 12',
                        'mol color ColorID 0',
                        'mol selection all',
                        'mol material Opaque',
                        'mol addrep top',
                        'mol representation VDW 1.4 12',
                        'mol color ColorID 7',
                        'mol selection {name "phosphate.*"}',
                        'mol material Opaque',
                        'mol addrep top',
                        'mol representation VDW 1.4 12',
                        'mol color ColorID 9',
                        'mol selection {name "base.*"}',
                        'mol material Opaque',
                        'mol addrep top',
                        'mol representation VDW 1.4 12',
                        'mol color ColorID 1',
                        'mol selection {name "phosphate.-1.-1"}',
                        'mol material Opaque',
                        'mol addrep top'
                        ]

        # Write vmd commands
        for command in vmd_commands:
            f.write(command+"\n")

        # Close the file
        f.close()

    def update_sim_parameters(self, parameters):
        '''
        Update sim parameters from parameters dictionary
        '''

        # Read the parameters into dictionary
        self.read_sim_parameters(parameters)

        # Update the all simulation parameters
        self.params_to_harmonic_bonds()
        self.params_to_harmonic_angles()
        self.params_to_harmonic_dihedrals()

    def init_from_gsd(self, restart_file):
        """Restore a complete UC3B checkpoint without replacing this object.

        Restart GSDs are written from the live system and therefore carry the
        populated topology registry. The historical two-file path used an
        empty pre-topology init GSD as its template and then replaced
        ``origami.UC3B_simulation`` behind the caller's back.
        """
        self.simulation.create_state_from_gsd(
            filename=restart_file, frame=-1)
        snapshot = self.simulation.state.get_snapshot()

        expected = expected_topology_counts(
            self.num_particles, self.harmonic_bonds,
            self.harmonic_angles, self.harmonic_dihedrals)
        observed = {
            'particles': int(snapshot.particles.N),
            'bonds': int(snapshot.bonds.N),
            'angles': int(snapshot.angles.N),
            'dihedrals': int(snapshot.dihedrals.N),
        }
        mismatches = topology_mismatches(expected, observed)
        expected_particle_types = [
            self.particle_types[int(type_id)]
            for type_id in self.particle_type_ids
        ]
        observed_particle_types = [
            snapshot.particles.types[int(type_id)]
            for type_id in snapshot.particles.typeid
        ]
        if expected_particle_types != observed_particle_types:
            mismatches.append(
                'particle type/order differs from the requested design')

        for label, expected_mapping, table, skip_incomplete in (
                ('bond', self.harmonic_bonds, snapshot.bonds, True),
                ('angle', self.harmonic_angles, snapshot.angles, False),
                ('dihedral', self.harmonic_dihedrals,
                 snapshot.dihedrals, False)):
            expected_entries = expected_topology_entries(
                expected_mapping, skip_incomplete=skip_incomplete)
            observed_entries = observed_topology_entries(
                table.types, table.typeid, table.group)
            if expected_entries != observed_entries:
                mismatches.append(
                    '%s type/group entries differ from the requested design'
                    % label)
        if mismatches:
            raise RuntimeError(
                'UC3B restart topology does not match the requested design: %s'
                % '; '.join(mismatches))

        # Mass controls are normally committed while constructing a fresh
        # snapshot. A restart bypasses initialize_particles(), so reapply any
        # explicit overrides to the live checkpoint instead of merely
        # recording them in args.yaml.
        self.apply_mass_overrides()
        self.origami.update_from_UC3B_simulation(restart_file)
        self.num_steps = int(self.simulation.timestep)

    def make_snapshot(self, expansion_factor=1.0):
        '''
        Initialize particle positions, moment of inertia and velocities
        '''
        self.expansion_factor = expansion_factor

        # The crossover-strain types are minted during dihedral topology prep,
        # which runs before this point, so the registry is complete here. With
        # the rule off the list is empty and the type inventory is unchanged.
        dihedral_types = ['backbone-dihedral-near', 'backbone-dihedral-far',
                          'b-b-cross-dihedral', 'backbone-dihedral-near-nick',
                          'backbone-dihedral-far-nick']
        dihedral_types.extend(sorted(self.xo_strain_type_values))

        bond_types = ['p-p-rigid-near', 'p-p-rigid-far',
                      'p-p-soft-far', 'p-p-soft-near', 'p-p-cross',
                      'b-b-far', 'b-b-near', 'p-b', 'b-b-cross']
        bond_types.extend(sorted(self.xo_strain_bond_type_values))
        if getattr(self, 'pb_diag_step', 0) > 0:
            bond_types.append('p-b-diag')
        if getattr(self, 'pb_strained_bond_count', 0) > 0:
            bond_types.append('p-b-strained')

        self.snapshot = hoomd.Snapshot(
            self.simulation.device.communicator)
        L = math.ceil(self.expansion_factor * self.Lmax)
        self.snapshot.configuration.box = [L, L, L, 0, 0, 0]

        self.snapshot.particles.N = self.num_particles
        self.snapshot.particles.types = self.particle_types

        self.snapshot.bonds.types = bond_types
        self.snapshot.angles.types = ['axis-angle-near', 'b-b-p-angle-near',
                                      'axis-angle-far', 'b-b-p-angle-far', 'p-b-p-angle',
                                      'b-b-cross-angle', 'p-p-cross-angle-departure', 'p-p-cross-angle-arrival',
                                      'axis-angle-near-nick', 'b-b-p-angle-near-nick',
                                      'axis-angle-far-nick', 'b-b-p-angle-far-nick']
        self.snapshot.dihedrals.types = dihedral_types
        self.snapshot.pairs.types = ['b-b-core']

    def initialize_particles(self):
        '''
        Initialize rigid body centers and velocities
        '''
        self.snapshot.particles.position[:] = self.expansion_factor * np.array(self.particle_positions)
        self.snapshot.particles.moment_inertia[:] = self.particle_moment_inertia
        self.snapshot.particles.typeid[:] = self.particle_type_ids

        self.apply_mass_overrides(self.snapshot)

        # Assign velocities using seeded RNG for reproducibility
        rng = np.random.default_rng(self.random_seed)
        self.snapshot.particles.velocity[:] = rng.normal(0.0, np.sqrt(0.8 / 1.0), [self.snapshot.particles.N, 3])

        # Assign charges
        self.snapshot.particles.charge[:] = self.particle_charges

        # v4: Add topology to snapshot before state creation
        self._add_topology_to_snapshot(self.snapshot)

        self.simulation.create_state_from_snapshot(self.snapshot)

    def apply_mass_overrides(self, snapshot=None):
        """Commit optional P/B masses to a fresh snapshot or live restart."""
        mass_overrides = getattr(self, 'mass_overrides', None) or {}
        m_P = mass_overrides.get('P')
        m_B = mass_overrides.get('B')
        if m_P is None and m_B is None:
            return 0

        restore_live = snapshot is None
        if restore_live:
            snapshot = self.simulation.state.get_snapshot()

        tids = np.asarray(snapshot.particles.typeid[:])
        masses = np.array(snapshot.particles.mass[:], copy=True)
        changed = 0
        for type_id, type_name in enumerate(snapshot.particles.types):
            mask = tids == type_id
            if m_P is not None and type_name.startswith('phosphate.'):
                masses[mask] = m_P
                changed += int(np.count_nonzero(mask))
            elif m_B is not None and type_name.startswith('base.'):
                masses[mask] = m_B
                changed += int(np.count_nonzero(mask))
        snapshot.particles.mass[:] = masses
        if restore_live:
            self.simulation.state.set_snapshot(snapshot)
        misctools.color_print(
            'UC3B mass override applied: P=%s B=%s (%d particles)'
            % (m_P, m_B, changed))
        return changed
