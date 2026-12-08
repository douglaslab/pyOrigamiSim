#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Date    : 2018-05-21 12:55:03
# @Author  : Your Name (you@example.org)
# @Link    : http://example.org
# @Version : $Id$

import sys
import subprocess
import datetime
import itertools
import os
import math
import numpy as np
import gsd.hoomd
from scipy.spatial.transform import Rotation as scipy_rotation

import hoomd
from hoomd import md

import origamitools.misctools as misctools
import origamitools.mathtools as mathtools

# HOOMD-blue 2 used a single global execution context. HOOMD-blue >= 3 uses explicit
# device and Simulation objects. The device is shared by the RB and CG3B simulations.
_DEVICE = None

# Wall time stop (seconds since epoch). Replaces the HOOMD 2 HOOMD_WALLTIME_STOP variable.
_WALLTIME_STOP = None

# HOOMD 2 neighbor lists excluded these interactions by default (HOOMD >= 3 only excludes bonds)
NLIST_EXCLUSIONS = ('bond', 'constraint', 'body')

# HOOMD 2 default neighbor list buffer distance (r_buff)
NLIST_BUFFER = 0.4

# Maximum displacement per step for the rigid body FIRE minimizations (nm). Must be well below the LJ sigma.
RB_MAX_DISPLACEMENT = 0.1

# DNA geometry of the CG3B model. The default is oxDNA2's geometry measured in CG3B terms
# (parameters/oxdna_geometry.yaml, docs/oxdna_geometry.md); 'original' is pyOrigamiSim's
# original geometry. PYORIGAMISIM_GEOMETRY (a file or 'original') overrides the default.
DEFAULT_GEOMETRY_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     'parameters', 'oxdna_geometry.yaml')
ORIGINAL_GEOMETRY = {'dna_r': 1.0, 'dna_a': 0.3, 'bp_per_turn': 10.1, 'dna_alpha_deg': 120.0}


def read_dna_geometry(source=None):
    '''
    CG3B geometric constants (nm, radians) from a geometry YAML file (its `pyorigamisim` block),
    'original' for pyOrigamiSim's original geometry, or None/'' for the default.
    Returns dna_r, dna_a, dna_gamma, dna_alpha and, when the source gives one, dna_hh.
    '''
    if not source:
        source = os.environ.get('PYORIGAMISIM_GEOMETRY') or DEFAULT_GEOMETRY_FILE
    if source == 'original':
        values = ORIGINAL_GEOMETRY
    else:
        import yaml
        with open(source, 'r') as stream:
            doc = yaml.safe_load(stream)
        values = doc.get('pyorigamisim', doc)
    geometry = {'dna_r': float(values['dna_r']),
                'dna_a': float(values['dna_a']),
                'dna_gamma': 2*np.pi/float(values['bp_per_turn']),
                'dna_alpha': float(values['dna_alpha_deg'])*np.pi/180}
    if values.get('dna_hh') is not None:
        geometry['dna_hh'] = float(values['dna_hh'])
    geometry['source'] = source
    return geometry


class WalltimeLimitReached(Exception):
    '''
    Raised when the wall time set with Simulation.set_wall_time is exceeded
    (replaces hoomd.WalltimeLimitReached from HOOMD 2)
    '''


def _set_param(type_parameter, key, **kwargs):
    '''
    Update a subset of the parameters for a type key.
    HOOMD >= 3 requires assigning the complete parameter dictionary.
    '''
    values = dict(type_parameter[key])
    values.update(kwargs)
    type_parameter[key] = values


def _type_pairs(types):
    '''
    All unique type pairs (HOOMD >= 7 no longer accepts lists of types in pair keys)
    '''
    return list(itertools.combinations_with_replacement(types, 2))


def _contains(objects, obj):
    '''
    Identity based membership test (HOOMD objects define value based equality)
    '''
    return any(item is obj for item in objects)


class Simulation:
    '''
    Parent simulation class
    '''
    def __init__(self):
        self.origami                  = None
        self.num_steps                = 0

        self.particle_types           = []
        self.particle_type_ids        = []
        self.particle_positions       = []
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
        self.log_file                = None
        self.thermo                  = None
        self.imd                     = None

        # HOOMD objects
        self.device                  = None
        self.simulation              = None
        self.system                  = None
        self.rand_seed               = 42

        # Active integrator, forces and constraints
        self.integrator              = None
        self.forces                  = []
        self.constraints             = []
        self.rigid_constraint        = None
        self.integrate_rotational_dof = False

        # Topology added with create_* methods {kind: {source: {particle_ids: type}}}
        self.topology                = {'bonds': {}, 'angles': {}, 'dihedrals': {}, 'pairs': {}}

        # Walls
        self.walls                   = []
        self.wall_params             = None
        self.wall_force_gauss        = None

        # GSD writers
        self.gsd_dump_period         = None
        self.restart_dump            = None
        self.movie_dump              = None
        self.movie_filename          = None
        self.backup_filename         = None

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

    def set_temperature(self, kT=1.0):

        '''
        Set kT for final langevin dynamics simulations
        '''
        self.kT_langevin = kT

    def partition_simulation_times(self, total_time, unit_time=1000):
        '''
        Partition simulation times into chunks
        '''
        n_chunks  = int(total_time/unit_time)
        left_over = total_time - unit_time*n_chunks

        return n_chunks*[unit_time] + [left_over]

    def start_vmd(self, start_file=None):
        '''
        Start VMD on command line with a start file
        '''
        raise NotImplementedError('Realtime VMD visualization (IMD) was removed in HOOMD-blue 3. '
                                  'Open the GSD trajectories in VMD (gsd-vmd plugin) or OVITO instead.')

    def kill_vmd(self):
        '''
        Kill VMD
        '''
        if getattr(self, 'vmd_pipe', None) is not None:
            self.vmd_pipe.kill()

    def set_wall_time(self, wall_time=0.5):
        '''
        Set wall time in hours
        '''
        global _WALLTIME_STOP
        current_seconds = datetime.datetime.timestamp(datetime.datetime.now())
        _WALLTIME_STOP = current_seconds + wall_time*3600

    def check_wall_time(self):
        '''
        Raise WalltimeLimitReached if the wall time is exceeded
        '''
        if _WALLTIME_STOP is not None and datetime.datetime.timestamp(datetime.datetime.now()) > _WALLTIME_STOP:
            raise WalltimeLimitReached('Wall time limit reached at timestep %d' % (self.simulation.timestep))

    def make_init_xml(self, init_xml_file):
        '''
        Write xml init for VMD IMD connection
        '''
        raise NotImplementedError('HOOMD XML output was removed in HOOMD-blue 3. Use make_init_gsd instead.')

    def set_imd(self, imd_port=10000, imd_rate=1000, imd_period=1, imd_pause=False):
        '''
        Set IMD connection for realtime VMD visualization
        '''
        raise NotImplementedError('IMD was removed in HOOMD-blue 3.')

    def enable_imd(self):
        '''
        Enable IMD analyzer
        '''
        raise NotImplementedError('IMD was removed in HOOMD-blue 3.')

    def disable_imd(self):
        '''
        Disable IMD analyzer
        '''
        raise NotImplementedError('IMD was removed in HOOMD-blue 3.')

    def set_logger(self, log_file=None, log_period=1000):
        '''
        Set log analyzer to store energies
        '''
        self.ensure_state()

        # Potential energy compute
        if self.thermo is None:
            self.thermo = md.compute.ThermodynamicQuantities(filter=hoomd.filter.All())
            self.simulation.operations.computes.append(self.thermo)

        # Log the timestep and potential energy
        logger = hoomd.logging.Logger(categories=['scalar'])
        logger.add(self.simulation, quantities=['timestep'])
        logger.add(self.thermo, quantities=['potential_energy'])

        # Close the previous log file
        self.disable_logger()
        if self.log_file is not None and self.log_file is not sys.stdout:
            self.log_file.close()

        self.log_file = open(log_file, 'w') if log_file else sys.stdout
        self.logger   = hoomd.write.Table(trigger=hoomd.trigger.Periodic(int(log_period)),
                                          logger=logger, output=self.log_file)
        self.enable_logger()

    def enable_logger(self):
        '''
        Enable logger
        '''
        if self.logger is not None and not _contains(self.simulation.operations.writers, self.logger):
            self.simulation.operations.writers.append(self.logger)

    def disable_logger(self):
        '''
        Disable logger
        '''
        if self.logger is not None and _contains(self.simulation.operations.writers, self.logger):
            self.simulation.operations.writers.remove(self.logger)

        if self.log_file is not None:
            self.log_file.flush()

    def scale_cuboid_box_adaptively(self, lj_box_scale=1.0, lj_buffer_distance=0.0):
        '''
        Adaptive box scaling based on system dimensions
        '''
        # Determine system dimensions
        self.determine_dimensions()

        # Get system dimensions
        new_L = np.array(self.get_dimensions())

        # Set a cuboid box
        self.set_cuboid_box(lj_box_scale*new_L+lj_buffer_distance)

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
        self.box_volume = self.system.box.volume

        # Get particle volume
        self.particle_volume  = np.sum(4.0/3*np.pi*(0.5*np.array(self.particle_diameters))**3)

        # Get particle density
        self.particle_density = self.particle_volume/self.box_volume

        return self.particle_density

    def read_sim_parameters(self, parameters):
        '''
        Set potential parameters
        '''

        for key in parameters:
            if key in self.sim_params:
                if 'k' in parameters[key]:
                    self.sim_params[key]['k']  = parameters[key]['k']
                if 'r0' in parameters[key]:
                    self.sim_params[key]['r0'] = parameters[key]['r0']

    def write_simulation_parameters(self, fname):
        '''
        Write simulation parameters
        '''
        # Open file to write
        f = open(fname, 'w')
        for potential, value in sorted(self.sim_params.items(), key=lambda x: x[0]):
            f.write('%-20s: ' % (potential))
            for param in sorted(self.sim_params[potential]):
                f.write('%8s:%-12.3f ' % (param, self.sim_params[potential][param]))
            f.write('\n')
        f.close()

    def ensure_state(self):
        '''
        Create the HOOMD state from the snapshot if it does not exist yet
        '''
        if self.system is None:
            self.simulation.create_state_from_snapshot(self.snapshot)
            self.system = self.simulation.state

    def get_snapshot(self):
        '''
        Get the current system snapshot
        '''
        self.ensure_state()
        return self.system.get_snapshot()

    def modify_snapshot(self, modify_function):
        '''
        Apply modify_function to the system snapshot. Before the state is created, the
        initialization snapshot is modified in place.
        '''
        if self.system is None:
            modify_function(self.snapshot)
        else:
            snapshot = self.system.get_snapshot()
            modify_function(snapshot)
            self.system.set_snapshot(snapshot)

    def set_box(self, Lx, Ly, Lz):
        '''
        Set an orthorhombic box. As in HOOMD 2, particle positions are not scaled.
        '''
        self.ensure_state()
        self.system.set_box(hoomd.Box(Lx=Lx, Ly=Ly, Lz=Lz))

    def set_cuboid_box(self, L):
        '''
        Set cuboid box
        '''

        # Check the length of L
        if len(L) < 3:
            sys.exit('Requires 3 element array')

        self.set_box(L[0], L[1], L[2])

    def set_cube_box(self, L):
        '''
        Set cube box
        '''
        self.set_box(L, L, L)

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
        self.current_particle_positions = np.array(self.get_snapshot().particles.position)

        # Get the maximum dimensions
        self.current_Lmax = (np.max(self.current_particle_positions, axis=0) -
                             np.min(self.current_particle_positions, axis=0))

        # Get the maximum value of current Lmax
        self.max_current_Lmax = np.max(self.current_Lmax)

    def set_particle_diameter(self):
        '''
        Set particle diameter
        '''
        def assign_diameters(snapshot):
            snapshot.particles.diameter[:] = self.particle_diameters[:snapshot.particles.N]

        # Fix diameters for visualization
        self.modify_snapshot(assign_diameters)

    def initialize_velocities(self, kT=1.0):
        '''
        Initialize particle velocities
        '''
        def assign_velocities(snapshot):
            for i in range(snapshot.particles.N):

                # Get particle masses
                mass = snapshot.particles.mass[i]
                vel_mean = np.sqrt(2.0*kT/(3*mass))
                vel_std  = np.sqrt(3.0*kT/mass)

                # Velocity direction
                vel_direction = 1.0
                if np.random.random() < 0.5:
                    vel_direction = -1.0

                # Assign velocities
                snapshot.particles.velocity[i] = vel_direction*np.random.normal(vel_mean, vel_std, 3)

        self.modify_snapshot(assign_velocities)

    def expand_box(self, scale=2.0):
        '''
        Expand box
        '''
        old_box = self.system.box

        self.set_box(scale*old_box.Lx, scale*old_box.Ly, scale*old_box.Lz)

        new_box = self.system.box
        misctools.color_print('New box dimensions are: %d-%d-%d nm' % (new_box.Lx, new_box.Ly, new_box.Lz))

    def expand_simulation(self, scale=2.0):
        '''
        Expand the simulation by scale
        '''
        self.ensure_state()

        # 1. Expand particle positions
        def expand_positions(snapshot):
            snapshot.particles.position[:] = np.array([scale, scale, 1])*np.array(snapshot.particles.position)

        # 2. Update box size before moving the particles so that they stay inside the box
        self.expand_box(scale)
        self.modify_snapshot(expand_positions)

    def create_wall_group(self):
        '''
        Create wall group
        '''
        self.walls = []
        self.sync_walls()

    def sync_walls(self):
        '''
        Rebuild the wall potential with the current wall list.

        The wall potential is replaced instead of modifying its walls in place: emptying the wall
        list of an attached wall potential and adding walls again crashes HOOMD-blue 7.2.2.
        '''
        if self.wall_params is None:
            return

        # Remove the previous wall potential
        self.disable_force(self.wall_force_gauss)
        self.wall_force_gauss = None

        # A wall potential without walls exerts no force
        if len(self.walls) == 0:
            return

        self.wall_force_gauss = md.external.wall.Gaussian(walls=list(self.walls))
        self.wall_force_gauss.params[self.particle_types] = dict(self.wall_params)
        self.enable_force(self.wall_force_gauss)

    def add_sphere_wall(self, radius=60):
        '''
        Add sphere wall
        '''
        self.walls.insert(0, hoomd.wall.Sphere(radius=radius, origin=(0, 0, 0), inside=True))
        self.sync_walls()

    def add_cube_wall(self, L):
        '''
        Add a cube wall
        '''
        self.add_cuboid_wall(L, L, L)

    def add_cuboid_wall(self, Lx, Ly, Lz):
        '''
        Add a cuboid wall

        The HOOMD 2 implementation added planes with a zero normal vector, (0, 0, 0). HOOMD
        normalizes the normal, so these planes never produced a force. The behavior is kept
        by not adding any planes.
        '''
        misctools.color_print('Cuboid walls had zero normals in the HOOMD 2 version and exerted no force. '
                              'They are not added.')

    def delete_sphere_wall(self):
        '''
        Delete the sphere wall
        '''
        del self.walls[0]
        self.sync_walls()

    def set_sphere_wall(self, radius):
        '''
        Create a lj sphere wall
        '''
        self.walls[0] = hoomd.wall.Sphere(radius=radius, origin=(0, 0, 0), inside=True)
        self.sync_walls()

    def set_wall_potential(self, r_cut=10, sigma=3.0, epsilon=1.0):
        '''
        Set wall potential
        '''
        self.wall_params = dict(epsilon=epsilon, sigma=sigma, r_cut=r_cut, r_extrap=0.0)
        self.sync_walls()

    def update_wall_potential(self, sigma=3.0, epsilon=1.0):
        '''
        Set wall potential
        '''
        self.wall_params.update(epsilon=epsilon, sigma=sigma)
        self.sync_walls()

    def disable_wall_potential(self):
        '''
        Disable wall potential
        '''
        self.disable_force(self.wall_force_gauss)
        self.wall_force_gauss = None
        self.wall_params      = None

    def set_distance_constraints(self):
        '''
        Create distance constraint potential
        '''
        self.distance_constraints = md.constrain.Distance(tolerance=0.0001)
        self.enable_distance_constraints()

    def enable_distance_constraints(self):
        if not _contains(self.constraints, self.distance_constraints):
            self.constraints.append(self.distance_constraints)
        self.sync_integrator()

    def disable_distance_constraints(self):
        if _contains(self.constraints, self.distance_constraints):
            self.constraints.remove(self.distance_constraints)
        self.sync_integrator()

    def read_distances(self):
        '''
        Read distances for the bonds
        '''
        # Initialize bond sdistances
        self.bond_distances = {}

        # Get the current snapshot
        snapshot  = self.get_snapshot()
        positions = snapshot.particles.position
        types     = snapshot.bonds.types

        for (particle_id_a, particle_id_b), bond_typeid in zip(snapshot.bonds.group, snapshot.bonds.typeid):
            particle_id_a = int(particle_id_a)
            particle_id_b = int(particle_id_b)
            bond_type     = types[bond_typeid]

            # Initialize the distance list for the bond type if necessary
            if bond_type not in self.bond_distances:
                self.bond_distances[bond_type] = {}

            # Get particle positions and measure the distance
            particle_pos_a = positions[particle_id_a]
            particle_pos_b = positions[particle_id_b]

            distance_a_b = mathtools.eular_distance(particle_pos_a, particle_pos_b)

            # Add distance to list
            self.bond_distances[bond_type][(particle_id_a, particle_id_b)] = distance_a_b

    def read_distance(self, particle_id_a, particle_id_b):
        '''
        Get the distance between two particles
        '''
        snapshot = self.get_snapshot()

        if(particle_id_a < snapshot.particles.N and
           particle_id_b < snapshot.particles.N):

            particle_pos_a = snapshot.particles.position[particle_id_a]
            particle_pos_b = snapshot.particles.position[particle_id_b]

            distance_a_b = mathtools.eular_distance(particle_pos_a, particle_pos_b)

            return distance_a_b
        else:
            return None

    def center_particles(self):
        '''
        Center the particles
        '''
        self.current_particle_positions = np.array(self.get_snapshot().particles.position)
        self.current_center_mass        = np.mean(self.current_particle_positions, axis=0)

        # Update particle positions
        def shift_positions(snapshot):
            snapshot.particles.position[:] = np.array(snapshot.particles.position) - self.current_center_mass

        self.modify_snapshot(shift_positions)

        # Get the maximum dimensions
        self.current_Lmax = (np.max(self.current_particle_positions, axis=0) -
                             np.min(self.current_particle_positions, axis=0))

    def make_init_gsd(self, init_filename):
        '''
        Make init gsd file
        '''
        self.ensure_state()
        hoomd.write.GSD.write(state=self.system, filename=init_filename, filter=hoomd.filter.All(), mode='wb')

    def write_current_frame(self, filename, append=False):
        '''
        Write the current state to a GSD file, appending a frame if append is True
        '''
        self.ensure_state()

        if not append or not os.path.isfile(filename):
            hoomd.write.GSD.write(state=self.system, filename=filename, filter=hoomd.filter.All(), mode='wb')
            return

        # GSD.write can only create files. Write a temporary file and append its frame.
        temp_filename = filename + '.tmp'
        hoomd.write.GSD.write(state=self.system, filename=temp_filename, filter=hoomd.filter.All(), mode='wb')
        with gsd.hoomd.open(temp_filename, mode='r') as temp_trajectory:
            with gsd.hoomd.open(filename, mode='a') as trajectory:
                trajectory.append(temp_trajectory[0])
        os.remove(temp_filename)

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

    def set_CG3B_pdb_file(self, pdb_file):
        '''
        Set Pdb file name
        '''
        self.cg3b_pdb_filename = pdb_file

    def set_FULL_pdb_file(self, pdb_file):
        '''
        Set Pdb file name
        '''
        self.full_pdb_filename = pdb_file

    def flush_gsd(self):
        '''
        Flush GSD writers so that the files can be read
        '''
        for writer in [self.restart_dump, self.movie_dump]:
            if writer is not None and _contains(self.simulation.operations.writers, writer):
                writer.flush()

    def save_backup_gsd(self, step_number):
        '''
        Save backup gsd
        '''
        if self.movie_filename is None or self.backup_filename is None:
            return 1

        # Make sure the movie frames are written to disk
        self.flush_gsd()

        if os.path.isfile(self.movie_filename):
            # Read movie trajectories
            with gsd.hoomd.open(self.movie_filename, mode='r') as movie_trajectories:
                if len(movie_trajectories) == 0:
                    return 1

                # Append the last movie frame to the backup file
                with gsd.hoomd.open(self.backup_filename, mode='a') as backup_trajectories:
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

        self.set_box(new_Lx, new_Ly, new_Lz)

        misctools.color_print('Box dimensions are: %d-%d-%d nm' % (new_Lx, new_Ly, new_Lz))

    def initialize_relax_md(self, gpu_id=0, force_cpu=False, verbose_level=10, verbose_output=None):
        '''
        Initialize relaxation protocol
        '''
        global _DEVICE

        # Verbose level and output
        notice_level   = verbose_level
        message_file   = None
        if verbose_level == 0:
            notice_level = 1
            message_file = verbose_output

        # Fall back to the CPU when HOOMD is built without GPU support
        if not force_cpu and not hoomd.version.gpu_enabled:
            misctools.color_print('HOOMD-blue is built without GPU support. Running on the CPU.')
            force_cpu = True

        # CPU/GPU Mode
        if force_cpu:
            _DEVICE = hoomd.device.CPU(notice_level=notice_level, message_filename=message_file)
        else:
            _DEVICE = hoomd.device.GPU(gpu_id=gpu_id, notice_level=notice_level, message_filename=message_file)
            _DEVICE.gpu_error_checking = True

        self.device = _DEVICE
        self.set_new_simulation_context()

    def reinitialize_relax_md(self):
        '''
        Reinitialize relaxation protocol
        '''
        if _DEVICE is None:
            sys.exit('initialize_relax_md must be called before reinitialize_relax_md')

        self.device = _DEVICE
        self.set_new_simulation_context()

    def set_new_simulation_context(self):
        '''
        Set new simulation context
        '''
        self.simulation = hoomd.Simulation(device=self.device, seed=self.rand_seed)
        self.system     = None
        self.integrator = None

    def take_snapshot(self):
        '''
        Take system synapshot and save it to initial configuration file
        '''
        # Store the previous snapshot
        self.previous_snapshot = self.final_snapshot

        # Take the new snapshot
        self.final_snapshot = self.get_snapshot()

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

    def add_topology(self, kind, source, entries):
        '''
        Add bonds, angles, dihedrals or pairs to the system.

        Entries are stored per source and the complete topology is rewritten, so calling a
        create_* method again (e.g. after restarting from a GSD file that already contains
        the topology) does not duplicate entries.
        '''
        self.topology[kind][source] = dict(entries)

        # Combine all the sources
        items = [item for source_entries in self.topology[kind].values() for item in source_entries.items()]

        def write_topology(snapshot):
            group    = getattr(snapshot, kind)
            type_ids = {name: i for i, name in enumerate(group.types)}

            group.N = len(items)
            if len(items) > 0:
                group.group[:]  = [particle_ids for particle_ids, _ in items]
                group.typeid[:] = [type_ids[topology_type] for _, topology_type in items]

        self.modify_snapshot(write_topology)

    def create_harmonic_bonds(self):
        '''
        Create interbody bonds
        '''
        self.add_topology('bonds', 'harmonic', self.harmonic_bonds)

    def create_harmonic_angles(self):
        '''
        Create harmonic angles
        '''
        self.add_topology('angles', 'harmonic', self.harmonic_angles)

    def create_harmonic_dihedrals(self):
        '''
        #Create harmonic angles
        '''
        self.add_topology('dihedrals', 'harmonic', self.harmonic_dihedrals)

    def enable_force(self, force):
        '''
        Add a force to the active force list
        '''
        if force is not None and not _contains(self.forces, force):
            self.forces.append(force)
        self.sync_integrator()

    def disable_force(self, force):
        '''
        Remove a force from the active force list
        '''
        if force is not None and _contains(self.forces, force):
            self.forces.remove(force)
        self.sync_integrator()

    def sync_integrator(self):
        '''
        Copy the active forces and constraints to the active integrator
        '''
        if self.integrator is None:
            return

        if [id(force) for force in self.integrator.forces] != [id(force) for force in self.forces]:
            self.integrator.forces.clear()
            self.integrator.forces.extend(self.forces)

        if [id(c) for c in self.integrator.constraints] != [id(c) for c in self.constraints]:
            self.integrator.constraints.clear()
            self.integrator.constraints.extend(self.constraints)

    def activate_integrator(self, integrator, method):
        '''
        Make integrator the active integrator with a single integration method.
        Replaces enabling/disabling integration methods in HOOMD 2.
        '''
        # Release the forces, constraints and methods of the previous integrator
        if self.integrator is not None and self.integrator is not integrator:
            self.integrator.forces.clear()
            self.integrator.constraints.clear()
            self.integrator.methods.clear()
            if self.integrator.rigid is not None:
                self.integrator.rigid = None

        # Set the integration method
        if [id(m) for m in integrator.methods] != [id(method)]:
            integrator.methods.clear()
            integrator.methods.append(method)

        # Set rigid body constraint
        if integrator.rigid is not self.rigid_constraint:
            integrator.rigid = self.rigid_constraint

        self.integrator = integrator
        self.sync_integrator()

        if self.simulation.operations.integrator is not integrator:
            self.simulation.operations.integrator = integrator

    def minimizer_energy(self):
        '''
        Energy of the FIRE minimizer (NaN if it has not run yet, e.g. when restarting)
        '''
        try:
            return self.mode_minimize_fire.energy
        except hoomd.error.DataAccessError:
            return float('nan')

    def standard_integrator(self, time_step):
        '''
        Get the standard integrator with the time step (replaces md.integrate.mode_standard)
        '''
        if self.mode_standard is None:
            self.mode_standard = md.Integrator(dt=time_step,
                                               integrate_rotational_dof=self.integrate_rotational_dof)
        else:
            self.mode_standard.dt = time_step

        return self.mode_standard

    def run_steps(self, num_steps):
        '''
        Run num_steps steps in chunks of gsd_dump_period, saving the backup GSD at the end of each
        chunk and checking the wall time. Replaces the callback arguments of HOOMD 2 run().
        '''
        self.ensure_state()
        self.sync_integrator()

        num_steps = int(num_steps)
        period    = int(self.gsd_dump_period) if self.gsd_dump_period else num_steps

        while num_steps > 0:
            # Run up to the next multiple of the callback period
            chunk_steps = min(period - self.simulation.timestep % period, num_steps)
            self.simulation.run(chunk_steps)
            num_steps -= chunk_steps

            # Callback
            if self.simulation.timestep % period == 0:
                self.save_backup_gsd(self.simulation.timestep)

            # Check wall time
            self.check_wall_time()

    def run(self, num_steps=1e5):
        self.run_steps(num_steps)

    def run_upto(self, num_steps=1e5):
        self.ensure_state()
        self.run_steps(int(num_steps) - self.simulation.timestep)

    def read_gsd(self):
        '''
        Read gsd file
        '''
        with gsd.hoomd.open(self.gsd_filename, 'r') as trajectory:
            self.final_snapshot = trajectory[-1]

    def folding_protocol_run_upto(self, nve_steps=0, nvt_steps=0, langevin_steps=0):
        '''
        Folding protocol run upto
        '''
        # 1. Use nve integrator
        if nve_steps > 0:
            self.num_steps += nve_steps

            self.activate_integrator(self.mode_minimize_fire, self.nve)
            self.run_upto(self.num_steps)

        # 2. Use nvt integrator
        if nvt_steps > 0:
            self.num_steps += nvt_steps

            self.activate_integrator(self.mode_standard, self.nvt)
            self.run_upto(self.num_steps)

        # 3. Use langevin integrator
        if langevin_steps > 0:
            self.num_steps += langevin_steps

            self.activate_integrator(self.mode_standard, self.langevin)
            self.run_upto(self.num_steps)

    def folding_protocol_run(self, nve_steps=0, nvt_steps=0, langevin_steps=0):
        '''
        Folding protocol run upto
        '''
        # 1. Use nve integrator
        if nve_steps:
            self.activate_integrator(self.mode_minimize_fire, self.nve)
            self.run(nve_steps)

        # 2. Use nvt integrator
        if nvt_steps:
            self.activate_integrator(self.mode_standard, self.nvt)
            self.run(nvt_steps)

        # 3. Use langevin integrator
        if langevin_steps:
            self.activate_integrator(self.mode_standard, self.langevin)
            self.run(langevin_steps)

    def create_dummy_bonds(self):
        '''
        Create dummy bonds
        '''
        self.add_topology('bonds', 'dummy', self.dummy_bonds)

    def create_special_pair_bonds(self):
        '''
        Create dummy bonds
        '''
        self.add_topology('pairs', 'special', self.special_pair_bonds)

    def create_special_harmonic_bonds(self):
        '''
        Create dummy bonds
        '''
        self.add_topology('bonds', 'special_harmonic', self.special_harmonic_bonds)

    def dump_settings(self, save_period=1e4, overwrite_movie=False):
        '''
        Dump settings
        '''
        self.ensure_state()

        # Save dump period
        self.gsd_dump_period = save_period

        # Remove the previous writers
        for writer in [self.restart_dump, self.movie_dump]:
            if writer is not None and _contains(self.simulation.operations.writers, writer):
                self.simulation.operations.writers.remove(writer)

        # HOOMD 2 wrote the current frame when the dump was created. HOOMD >= 3 writers only
        # write on later trigger steps, so write the current frame explicitly.
        self.write_current_frame(self.restart_filename, append=False)
        self.write_current_frame(self.movie_filename, append=not overwrite_movie)

        # Restart dump
        self.restart_dump = hoomd.write.GSD(trigger=hoomd.trigger.Periodic(int(save_period)),
                                            filename=self.restart_filename,
                                            filter=hoomd.filter.All(),
                                            mode='ab',
                                            truncate=True)
        # Movie dump
        self.movie_dump   = hoomd.write.GSD(trigger=hoomd.trigger.Periodic(int(save_period)),
                                            filename=self.movie_filename,
                                            filter=hoomd.filter.All(),
                                            mode='ab')

        self.simulation.operations.writers.append(self.restart_dump)
        self.simulation.operations.writers.append(self.movie_dump)

    def set_nvt_simulation_settings(self, time_step=0.0001, kT=1.0):

        self.mode_standard = self.standard_integrator(time_step)

        # Get all particles
        self.nvt = md.methods.ConstantVolume(filter=hoomd.filter.All(),
                                             thermostat=md.methods.thermostats.MTTK(kT=kT, tau=1.0))

    def set_langevin_simulation_settings(self, time_step=0.0001, kT=1.0, rand_seed=42):

        self.mode_standard = self.standard_integrator(time_step)
        self.simulation.seed = rand_seed

        # Get all the particles
        self.langevin = md.methods.Langevin(filter=hoomd.filter.All(), kT=kT)

    def set_nve_simulation_settings(self, time_step=0.001):
        self.mode_minimize_fire = md.minimize.FIRE(dt=time_step, force_tol=1e-1, angmom_tol=1e-1, energy_tol=1e-6,
                                                   integrate_rotational_dof=self.integrate_rotational_dof)

        # Set the integrator
        self.nve = md.methods.ConstantVolume(filter=hoomd.filter.All())


class RigidBodySimulation(Simulation):
    '''
    Rigid body simulation class for Cadnano designs
    '''

    def __init__(self):
        # Initialize the parent simulation class
        super().__init__()

        # Rigid bodies require integration of the rotational degrees of freedom
        self.integrate_rotational_dof = True

        # Keep the default simulation parameters
        self.sim_params = {'interbody': {'k': 100, 'r0': 0.68},
                           'p-b': {'k': 1000, 'r0': 1.000},

                           'rb-rb-harmonic': {'k': 100, 'r0': 50},
                           'rb-ss-harmonic': {'k': 100, 'r0': 50},
                           'ss-ss-harmonic': {'k': 100, 'r0': 50},

                           'rb-rb-pair': {'k': 100, 'r0': 50},
                           'rb-ss-pair': {'k': 100, 'r0': 50},
                           'ss-ss-pair': {'k': 100, 'r0': 50},

                           'dummy-rb': {'k': 100, 'r0': 50},
                           'dummy-ss': {'k': 100, 'r0': 50},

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

    def catch_sim_error(self, err):
        '''
        Catch the simulation error and guide user appropriately
        '''
        message = str(err.args[0]) if err.args else str(err)
        if 'Error computing cell list' in message:
            misctools.color_print('RB LJ box size is too small. Increase RB lj box size (e.g. -rbljs 2.0)')
        elif 'CUDA Error' in message or 'out of memory' in message:
            misctools.color_print('RB LJ box size is too big. Decrease RB lj box size (e.g. -rbljs 1.1)')
        else:
            misctools.color_print('RB simulation error: %s' % (message))

    def minimize(self, time_step=0.001, nve_steps=1e6, rmsd_tol=1.0):
        '''
        Minimization routine
        '''
        # Simulation times
        simulation_times = self.partition_simulation_times(nve_steps, self.unit_steps)

        # 2. Set the minimizer (a new FIRE minimizer starts from a reset state)
        self.set_nve_simulation_settings(time_step=time_step)

        try:
            for chunk_steps in simulation_times:
                # Check if the minimization has converged
                if self.mode_minimize_fire.converged or self.rmsd <= rmsd_tol:
                    misctools.color_print('RB STEP: MINIMIZE CONVERGED')

                    # Reset rmsd
                    self.rmsd = mathtools.INFINITY

                    break

                self.folding_protocol_run_upto(nve_steps=chunk_steps)

                # Calculate RMSD
                self.take_snapshot()
                self.calculate_rmsd()

                # Print RMSD
                if self.rmsd:
                    misctools.color_print('MINIMIZE RMSD: %.2f nm' % (self.rmsd), background_color='on_blue')

                # Get energy
                potential_energy = self.minimizer_energy()
                misctools.color_print('TOTAL ENERGY: %e' % (potential_energy))

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)

    def get_particle_density(self):
        '''
        Determine particle density inside the simulation box
        '''

        # Get box volume
        self.box_volume = self.system.box.volume

        # Get particle volume
        self.particle_volume  = np.sum(4.0/3*np.pi *
                                       (0.5*np.array(self.particle_diameters[len(self.rigid_bodies)+1:]))**3)

        # Get particle density
        self.particle_density = self.particle_volume/self.box_volume

        return self.particle_density

    def update_sim_parameters(self, parameters):
        '''
        Update sim parameters from parameters dictionary
        '''

        # Read the parameters into dictionary
        self.read_sim_parameters(parameters)

        # Update the all simulation parameters
        self.params_to_harmonic_bonds()

    def single_step_protocol(self, box_scale=2.0, buffer_distance=10.0,
                             simulation_steps=1e5, final_steps=1e6):
        '''
        Simple single body protocol
        '''

        misctools.color_print('RB SINGLE-BODY PROTOCOL')

        self.set_harmonic_bonds(soft_spring_constant=100.0)
        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=0.0, r0_constant=0)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=0.0, r0_constant=0)

        self.set_special_harmonic_bonds(bond_name='rb-rb-harmonic', spring_constant=0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='rb-ss-harmonic', spring_constant=0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='ss-ss-harmonic', spring_constant=0, r0_constant=0)

        # Center particles
        self.center_particles()

        # Change box dimensions
        self.determine_dimensions()

        # Get max dimension
        max_dimension = self.get_max_dimension()

        self.set_cube_box(box_scale*max_dimension+buffer_distance)

        # Set error handling for CUDA memory and particle escaping box
        try:
            # 1. Set gaussian potentials
            misctools.color_print('RB GAUSS POTENTIALS ON')

            misctools.color_print('GAUSS EPSILON: %.1f' % (0.1))
            self.set_gauss_potentials(sigma=1, epsilon=0.1)
            self.minimize(time_step=0.0001, nve_steps=0.25*simulation_steps)

            misctools.color_print('GAUSS EPSILON: %.1f' % (1.0))
            self.update_gauss_potentials(sigma=1, epsilon=1.0)
            self.minimize(time_step=0.0001, nve_steps=0.25*simulation_steps)

            misctools.color_print('GAUSS EPSILON: %.1f' % (10.0))
            self.update_gauss_potentials(sigma=1, epsilon=10.0)
            self.minimize(time_step=0.0001, nve_steps=0.25*simulation_steps)

            misctools.color_print('GAUSS EPSILON: %.1f' % (100.0))
            self.update_gauss_potentials(sigma=1, epsilon=100.0)
            self.minimize(time_step=0.0001, nve_steps=0.25*simulation_steps)

            self.disable_gauss_potentials()

            # RB final steps
            if self.skip_rb_final is False:

                # 2. Turn lj potentials on
                misctools.color_print('RB LJ POTENTIALS ON')

                self.set_lj_potentials()

                misctools.color_print('LJ EPSILON: %.1f' % (1.0))
                self.update_lj_potentials(epsilon=1.0)
                self.minimize(time_step=0.0001, nve_steps=simulation_steps)

                misctools.color_print('ALL POTENTIALS ON')
                # 3. Update potential parameters from dictionary
                self.params_to_lj_potentials()
                self.params_to_harmonic_bonds()

                self.minimize(time_step=0.0001, nve_steps=simulation_steps)

                # Finally go for a longer run
                misctools.color_print('RB FINAL LONG STEP')

                # 5. Do a final run
                self.set_langevin_simulation_settings(time_step=0.0001)
                self.folding_protocol_run_upto(langevin_steps=final_steps)

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)
        finally:
            misctools.color_print('Completed RB simulation. Moving to CG3B simulation')

    def multi_body_protocol(self, box_scale=2.0, buffer_distance=10.0,
                            num_steps=10, bond_tolerance=10.0,
                            simulation_steps=1e5, final_steps=1e6):
        '''
        Folding inside sphere protocol
        '''

        misctools.color_print('RB MULTI-BODY PROTOCOL')

        # Create wall group
        self.create_wall_group()

        # Get sphere parameters
        sphere_maximum_radius = self.get_sphere_maximum_radius()
        sphere_nn_distance    = self.get_sphere_nn_distance()

        # Add sphere wall
        self.add_sphere_wall(radius=1.1*sphere_maximum_radius)
        self.set_wall_potential(epsilon=1.0, sigma=3.0)

        # Step1. Start the RB simulation : Expand the system
        misctools.color_print('STEP 1: RB QUICK EXPANSION')
        self.set_harmonic_bonds(soft_spring_constant=1.0)

        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=0.0, r0_constant=0)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=0.0, r0_constant=0)

        self.set_special_harmonic_bonds(bond_name='rb-rb-harmonic', spring_constant=100.0, r0_constant=sphere_nn_distance)
        self.set_special_harmonic_bonds(bond_name='rb-ss-harmonic', spring_constant=100.0, r0_constant=sphere_nn_distance)
        self.set_special_harmonic_bonds(bond_name='ss-ss-harmonic', spring_constant=100.0, r0_constant=sphere_nn_distance)

        self.set_nvt_simulation_settings(time_step=0.0001)
        self.folding_protocol_run_upto(nvt_steps=1e5)

        # Step2. Turn off special harmonic bonds and switch to special pair bonds
        misctools.color_print('STEP 2: RB EXPAND TO SPHERE')
        self.update_harmonic_bonds(soft_spring_constant=100.0)

        self.set_special_harmonic_bonds(bond_name='rb-rb-harmonic', spring_constant=0.0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='rb-ss-harmonic', spring_constant=0.0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='ss-ss-harmonic', spring_constant=0.0, r0_constant=0)

        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=100.0, r0_constant=sphere_maximum_radius)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=100.0, r0_constant=sphere_maximum_radius)

        self.set_special_pair_bonds(sigma=0, epsilon=0)
        self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=sphere_nn_distance, epsilon=0.1)

        self.set_nvt_simulation_settings(time_step=0.0001)
        self.folding_protocol_run_upto(nvt_steps=1e5)

        # Step3. Continue expansion making the special lj bonds as stiff as the dummy bonds
        misctools.color_print('STEP 3: MAKE SPHERE RIGID')
        self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=1.5*sphere_nn_distance, epsilon=100)

        self.set_nvt_simulation_settings(time_step=0.0001)
        self.folding_protocol_run_upto(nvt_steps=1e5)

        self.set_langevin_simulation_settings(time_step=0.0001)
        self.folding_protocol_run_upto(langevin_steps=simulation_steps)

        # Set the radius and nn-distance lists for iterative protocol
        self.optim_radius_list      = np.linspace(sphere_maximum_radius, 0, num_steps+2)
        self.optim_nn_distance_list = np.linspace(sphere_nn_distance, 0, num_steps+2)

        misctools.color_print('RB COMPACTION STARTS')
        # Step3. Iterative folding
        for i in range(num_steps):

            # Read distances and get the minimum interbody distance
            self.read_distances()
            self.get_min_max_interbody_distances()

            misctools.color_print('Current min interbody distance is %.1f nm' % (self.min_interbody_distance))

            # If minimum interbody distance is smaller than the cutoff value, quit
            if self.min_interbody_distance < bond_tolerance:
                break

            # Get new radius and nn-distance
            optim_radius = self.optim_radius_list[i+1]
            optim_nn_distance = self.optim_nn_distance_list[i+1]

            # Bring rigid bodies closer and set smaller boxsize
            self.update_harmonic_bonds(soft_spring_constant=100.0)
            self.set_dummy_bonds(spring_constant=100.0, r0_constant=optim_radius)
            self.update_special_pair_bonds(sigma=optim_nn_distance, epsilon=100.0)

            self.set_nvt_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(langevin_steps=simulation_steps)

            # Update the sphere wall
            self.set_sphere_wall(radius=1.1*optim_radius)

        # Delete sphere wall
        self.delete_sphere_wall()

        # Turn off special bonds
        self.disable_special_pair_bonds()

        # Turn off dummy bonds
        self.set_dummy_bonds(spring_constant=0.0)

        # Center particles
        self.center_particles()

        # Change box dimensions
        self.determine_dimensions()

        # Get max dimension
        max_dimension = self.get_max_dimension()

        self.set_cube_box(box_scale*max_dimension+buffer_distance)

        # Add cube wall
        self.add_cube_wall(box_scale*max_dimension)

        # Update harmonic spring potentials
        self.update_harmonic_bonds(rigid_spring_constant=1000.0, soft_spring_constant=100.0)

        # Set error handling for CUDA memory and particle escaping box
        try:
            # 1. Set gaussian potentials
            misctools.color_print('RB GAUSS POTENTIALS ON')

            misctools.color_print('GAUSS EPSILON: %.1f' % (1.0))
            self.set_gauss_potentials(sigma=1, epsilon=1.0)

            self.set_nvt_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(langevin_steps=simulation_steps)

            misctools.color_print('GAUSS EPSILON: %.1f' % (10.0))
            self.update_gauss_potentials(sigma=1, epsilon=10.0)

            self.set_nvt_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(langevin_steps=simulation_steps)

            misctools.color_print('GAUSS EPSILON: %.1f' % (100.0))
            self.update_gauss_potentials(sigma=1, epsilon=100.0)

            self.set_nvt_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(langevin_steps=simulation_steps)

            self.disable_gauss_potentials()

            # RB final steps
            if self.skip_rb_final is False:
                # 2. Turn lj potentials on
                misctools.color_print('RB LJ POTENTIALS ON')
                self.set_lj_potentials()

                misctools.color_print('LJ EPSILON: %.1f' % (1.0))
                self.update_lj_potentials(epsilon=1.00)

                self.set_nvt_simulation_settings(time_step=0.0001)
                self.folding_protocol_run_upto(nvt_steps=1e5)

                self.set_langevin_simulation_settings(time_step=0.0001)
                self.folding_protocol_run_upto(langevin_steps=simulation_steps)

                # 4. Update potential parameters from dictionary
                self.params_to_lj_potentials()
                self.params_to_harmonic_bonds()

                self.set_nvt_simulation_settings(time_step=0.0001)
                self.folding_protocol_run_upto(nvt_steps=1e5)

                self.set_langevin_simulation_settings(time_step=0.0001)
                self.folding_protocol_run_upto(langevin_steps=simulation_steps)

                # Finally go for a longer run
                misctools.color_print('RB FINAL LONG STEP')
                self.set_langevin_simulation_settings(time_step=0.0001)
                self.folding_protocol_run_upto(langevin_steps=final_steps)

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)
        finally:
            misctools.color_print('Completed RB simulation. Moving to CG3B simulation')

    def minimize_protocol(self, box_scale=2.0, buffer_distance=10.0,
                          num_steps=10, bond_tolerance=3.0,
                          simulation_steps=1e5, final_steps=1e6):
        '''
        Folding inside sphere protocol
        '''

        misctools.color_print('RB MINIMIZE PROTOCOL')

        # Create wall group
        self.create_wall_group()

        # Get sphere parameters - Multiply by 2 to get an over estimation
        sphere_maximum_radius = self.get_sphere_maximum_radius()
        sphere_nn_distance    = self.get_sphere_nn_distance()

        misctools.color_print('STEP 1: SPHERE RADIUS %.1f' % (sphere_maximum_radius))
        misctools.color_print('STEP 1: SPHERE NN-DISTANCE %.1f' % (sphere_nn_distance))

        # Add sphere wall
        self.add_sphere_wall(radius=1.1*sphere_maximum_radius)
        self.set_wall_potential(epsilon=1.0, sigma=3.0)

        # Step1. Start the RB simulation : Expand the system
        misctools.color_print('STEP 1: RB QUICK EXPANSION')
        self.set_harmonic_bonds(soft_spring_constant=1.0)
        self.set_special_pair_bonds(sigma=0, epsilon=0)

        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=0, r0_constant=0)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=0, r0_constant=0)

        misctools.color_print('STEP 1: SPECIAL HARMONIC - K:100')
        self.set_special_harmonic_bonds(bond_name='rb-rb-harmonic', spring_constant=100, r0_constant=sphere_nn_distance)
        self.set_special_harmonic_bonds(bond_name='rb-ss-harmonic', spring_constant=100, r0_constant=sphere_nn_distance)
        self.set_special_harmonic_bonds(bond_name='ss-ss-harmonic', spring_constant=100, r0_constant=sphere_nn_distance)

        # Then perform minimize
        self.minimize(time_step=0.0001, nve_steps=simulation_steps)

        # Step2. Turn off special harmonic bonds and switch to special pair bonds
        misctools.color_print('STEP 2: RB EXPAND TO SPHERE')
        self.update_harmonic_bonds(soft_spring_constant=100.0)

        self.set_special_harmonic_bonds(bond_name='rb-rb-harmonic', spring_constant=0.0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='rb-ss-harmonic', spring_constant=0.0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='ss-ss-harmonic', spring_constant=0.0, r0_constant=0)

        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=100.0, r0_constant=sphere_maximum_radius)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=100.0, r0_constant=sphere_maximum_radius)

        self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=sphere_nn_distance, epsilon=0.1)

        self.minimize(time_step=0.0001, nve_steps=simulation_steps)

        # Step3. Continue expansion making the special lj bonds as stiff as the dummy bonds
        misctools.color_print('STEP 3: MAKE SPHERE RIGID')
        self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=1.5*sphere_nn_distance, epsilon=100)
        self.update_special_pair_bonds(pair_name='rb-ss-pair', sigma=0, epsilon=0)
        self.update_special_pair_bonds(pair_name='rb-ss-pair', sigma=0, epsilon=0)

        self.minimize(time_step=0.0001, nve_steps=simulation_steps)

        # Set the radius and nn-distance lists for iterative protocol
        self.optim_radius_list      = np.linspace(sphere_maximum_radius, 0, num_steps+2)
        self.optim_nn_distance_list = np.linspace(sphere_nn_distance,    0, num_steps+2)

        misctools.color_print('RB COMPACTION STARTS')
        # Step3. Iterative folding
        for i in range(num_steps):

            # Read distances and get the minimum interbody distance
            self.read_distances()
            self.get_min_max_interbody_distances()

            misctools.color_print('Current min interbody distance is %.1f nm' % (self.min_interbody_distance))

            # If minimum interbody distance is smaller than the cutoff value, quit
            if self.min_interbody_distance < bond_tolerance:
                break

            # Get new radius and nn-distance
            optim_radius = self.optim_radius_list[i+1]
            optim_nn_distance = self.optim_nn_distance_list[i+1]

            self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=100.0, r0_constant=optim_radius)
            self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=optim_nn_distance, epsilon=100.0)

            self.minimize(time_step=0.0001, nve_steps=simulation_steps)

            # Update the sphere wall
            self.set_sphere_wall(radius=1.2*optim_radius)

        # Delete sphere wall
        self.delete_sphere_wall()

        # Turn off special pair bonds
        self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=0.0, epsilon=0.0)

        # Turn off special bonds
        self.disable_special_pair_bonds()

        # Turn off dummy bonds
        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=0.0, r0_constant=0)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=0.0, r0_constant=0)

        # Center particles
        self.center_particles()

        # Change box dimensions
        self.determine_dimensions()

        # Get max dimension
        max_dimension = self.get_max_dimension()

        self.set_cube_box(box_scale*max_dimension+buffer_distance)

        # Add cube wall
        self.add_cube_wall(box_scale*max_dimension)

        # Update harmonic spring potentials
        self.update_harmonic_bonds(rigid_spring_constant=1000.0, soft_spring_constant=100.0)

        # Set error handling for CUDA memory and particle escaping box
        try:
            # 1. Set gaussian potentials
            misctools.color_print('RB GAUSS POTENTIALS ON')

            misctools.color_print('GAUSS EPSILON: %.1f' % (1.0))
            self.set_gauss_potentials(sigma=10, epsilon=1.0)
            self.minimize(time_step=0.0001, nve_steps=2*simulation_steps)

            misctools.color_print('GAUSS EPSILON: %.1f' % (10.0))
            self.update_gauss_potentials(sigma=10, epsilon=10.0)
            self.minimize(time_step=0.0001, nve_steps=2*simulation_steps)

            misctools.color_print('GAUSS EPSILON: %.1f' % (100.0))
            self.update_gauss_potentials(sigma=10, epsilon=100.0)
            self.minimize(time_step=0.0001, nve_steps=2*simulation_steps)

            self.disable_gauss_potentials()

            # RB final steps
            if self.skip_rb_final is False:
                # 2. Turn lj potentials on
                misctools.color_print('RB LJ POTENTIALS ON')

                self.set_lj_potentials()

                misctools.color_print('LJ EPSILON: %.1f' % (1.0))
                self.update_lj_potentials(epsilon=1.0)
                self.minimize(time_step=0.0001, nve_steps=simulation_steps, rmsd_tol=0.1)

                misctools.color_print('ALL POTENTIALS ON')
                # 3. Update potential parameters from dictionary
                self.params_to_lj_potentials()
                self.params_to_harmonic_bonds()

                self.minimize(time_step=0.0001, nve_steps=simulation_steps, rmsd_tol=0.1)

                # Finally go for a longer run
                misctools.color_print('RB FINAL LONG STEP')

                # 5. Do a final run
                self.set_langevin_simulation_settings(time_step=0.0001)
                self.folding_protocol_run_upto(langevin_steps=final_steps)

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)
        finally:
            misctools.color_print('Completed RB simulation. Moving to CG3B simulation')

    def estimate_spherical_proj_params(self):
        '''
        Estimate spherical projection parameters for rigid body simulation
        '''

        # Number of points to place on the sphare
        num_sphere_points = len(self.rigid_bodies)

        # Get the maximum sides for the rigid bodies
        max_rigid_body_dimensions = max([rigid_body.Lmax for rigid_body in self.origami.rigid_bodies])

        # Determine maximum radius and maximum vertices
        maximum_radius, maximum_vertices = (mathtools.overestimate_sphere_radius(
                                            num_sphere_points, max_rigid_body_dimensions))

        # Determine nn-distance for the fiven sphere radius
        nn_distance = mathtools.nn_dist_on_sphere(maximum_radius, num_sphere_points)

        # Assign the values to class parameters
        self.sphere_maximum_radius = maximum_radius
        self.sphere_nn_distance    = nn_distance

    def get_sphere_maximum_radius(self):
        '''
        Get sphere maximum radius
        '''
        return self.sphere_maximum_radius

    def get_sphere_nn_distance(self):
        '''
        Get sphere nn distance
        '''
        return self.sphere_nn_distance

    def get_min_max_interbody_distances(self):
        '''
        Get min and max interbody distances
        '''
        distance_list = [self.bond_distances['interbody'][key] for key in self.bond_distances['interbody']]
        self.min_interbody_distance = min(distance_list)
        self.max_interbody_distance = max(distance_list)

    def init_from_gsd(self, init_file, restart_file):
        '''
        Init from gsd file
        '''

        # Init system from gsd (restart file if it exists)
        gsd_file = restart_file if os.path.isfile(restart_file) else init_file
        self.simulation.create_state_from_gsd(filename=gsd_file)
        self.system = self.simulation.state

        # Update particle positions
        self.origami.update_from_RB_simulation(restart_file)

        # Reinitialize rigid body centers and particle positions
        self.origami.prepare_RB_rigid_body_centers()
        self.origami.prepare_RB_rigid_body_particles()

    def make_snapshot(self, expansion_factor=1.0):
        '''
        Initialize particle positions, moment of inertia and velocities
        '''

        # Assign expansion factor
        self.expansion_factor = expansion_factor

        # Make a snapshat from rigid body particle centers
        self.snapshot = hoomd.Snapshot()
        self.snapshot.configuration.box = [math.ceil(self.expansion_factor*self.Lx),
                                           math.ceil(self.expansion_factor*self.Ly),
                                           math.ceil(self.expansion_factor*self.Lz),
                                           0, 0, 0]
        self.snapshot.particles.N         = self.num_particles
        self.snapshot.particles.types     = self.particle_types
        self.snapshot.bonds.types         = ['interbody', 'dummy-rb', 'dummy-ss', 'p-b',
                                             'rb-rb-harmonic', 'rb-ss-harmonic', 'ss-ss-harmonic']
        self.snapshot.pairs.types         = ['rb-rb-pair', 'rb-ss-pair', 'ss-ss-pair']
        self.snapshot.angles.types        = []
        self.snapshot.dihedrals.types     = []

    def initialize_particles(self):
        '''
        Initialize rigid body centers and velocities
        '''
        # Assign particle positions and moment inertia
        self.snapshot.particles.position[:]       = self.expansion_factor*np.array(self.particle_positions)
        self.snapshot.particles.moment_inertia[:] = self.particle_moment_inertia

        # Assign particle type ids
        self.snapshot.particles.typeid[:]     = self.particle_type_ids

        # Assign velocities
        self.snapshot.particles.velocity[:]   = self.particle_velocities

        # Assign charges
        self.snapshot.particles.charge[:]     = self.particle_charges

        # The state is created from the snapshot when it is first needed (see ensure_state)
        self.system = None

    def assign_soft_bodies(self):
        '''
        Assign the soft bodies from origami design
        '''
        self.soft_bodies = self.origami.central_ssDNA_nucleotides

    def body_principal_frame(self, relative_positions):
        '''
        Principal moments of inertia and orientation of a rigid body with unit mass distributed
        evenly over its constituent particles (relative_positions are measured from the center).

        Returns the principal moments, the body orientation quaternion (w, x, y, z) and the
        constituent positions in the principal (body) frame.
        '''
        positions = np.asarray(relative_positions, dtype=float)
        mass      = 1.0/len(positions)

        # Inertia tensor
        inertia = mass*(np.sum(positions**2)*np.eye(3) - positions.T @ positions)

        # Principal axes (columns of the rotation matrix)
        moments, rotation = np.linalg.eigh(inertia)
        if np.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1

        # Body frame positions and orientation quaternion (scipy returns x, y, z, w)
        body_positions = positions @ rotation
        x, y, z, w     = scipy_rotation.from_matrix(rotation).as_quat()

        return np.clip(moments, 0.0, None), (w, x, y, z), body_positions

    def create_rigid_bodies(self):

        # Create rigid particles
        self.rigid_constraint = md.constrain.Rigid()

        # Moments of inertia and orientations of the rigid body centers
        center_moments      = {}
        center_orientations = {}

        for rigid_body in self.rigid_bodies:

            # Get rigid body type
            rigid_body_type = rigid_body.sim_rigid_body_type

            # Subtract rigid body center of mass from every particle position
            particle_positions = [particle_position-rigid_body.center_mass
                                  for particle_position in rigid_body.sim_particle_positions]

            # The origami model assigns a unit moment of inertia, which lets large bodies spin up
            # unphysically fast under large torques in HOOMD >= 3. Use the moment of inertia of
            # the body (unit mass) and express the constituents in its principal frame.
            moments, orientation, body_positions = self.body_principal_frame(particle_positions)

            center_moments[rigid_body.sim_rigid_body_id]      = moments
            center_orientations[rigid_body.sim_rigid_body_id] = orientation

            # Set rigid body parameters
            self.rigid_constraint.body[rigid_body_type] = {
                'constituent_types': rigid_body.sim_particle_types,
                'positions': [tuple(position) for position in body_positions],
                'orientations': [(1.0, 0.0, 0.0, 0.0)]*len(body_positions)}

        # Assign the moments of inertia and orientations to the rigid body centers
        def assign_body_frames(snapshot):
            for center_id in center_moments:
                snapshot.particles.moment_inertia[center_id] = center_moments[center_id]
                snapshot.particles.orientation[center_id]    = center_orientations[center_id]

        self.modify_snapshot(assign_body_frames)

        # Create rigid bodies. The constituent particles are appended after the existing
        # particles in the order of the rigid body centers, as in HOOMD 2.
        self.ensure_state()
        self.rigid_constraint.create_bodies(self.system)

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

        HOOMD 2 used alpha=0 (purely repulsive 4*epsilon*(sigma/r)^12 term). HOOMD >= 3 removed
        alpha; with r_cut=sigma the LJ potential is still purely repulsive.
        '''
        self.special_lj_sigma   = sigma
        self.special_lj_epsilon = epsilon

        self.disable_force(getattr(self, 'special_lj', None))
        self.special_lj         = md.special_pair.LJ()
        for pair_name in ['rb-rb-pair', 'rb-ss-pair', 'ss-ss-pair']:
            self.special_lj.params[pair_name] = dict(sigma=sigma, epsilon=epsilon)
            self.special_lj.r_cut[pair_name]  = sigma
        self.enable_force(self.special_lj)

    def update_special_pair_bonds(self, pair_name='rb-rb-pair', epsilon=1.0, sigma=50.0):
        '''
        Set dummy harmonic bonds
        '''
        self.special_lj_sigma   = sigma
        self.special_lj_epsilon = epsilon
        self.special_lj.params[pair_name] = dict(sigma=sigma, epsilon=epsilon)
        self.special_lj.r_cut[pair_name]  = sigma

    def disable_special_pair_bonds(self):
        '''
        Disable special bonds
        '''
        self.disable_force(self.special_lj)

    def set_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=100.0):
        '''
        Set harmonic bonds
        '''
        self.disable_force(getattr(self, 'harmonic_bond', None))
        self.harmonic_bond                 = md.bond.Harmonic()
        self.harmonic_bond.params['interbody'] = dict(k=soft_spring_constant, r0=0.68)
        self.harmonic_bond.params['p-b']       = dict(k=rigid_spring_constant, r0=1.0)
        self.enable_force(self.harmonic_bond)

    def params_to_harmonic_bonds(self):
        '''
        Update harmonic bond parameters from the sim params dictionary
        '''
        self.harmonic_bond.params['interbody'] = dict(k=self.sim_params['interbody']['k'],
                                                      r0=self.sim_params['interbody']['r0'])
        self.harmonic_bond.params['p-b']       = dict(k=self.sim_params['p-b']['k'],
                                                      r0=self.sim_params['p-b']['r0'])

    def update_harmonic_bond(self, bond_name, spring_constant=None, spring_distance=None):
        '''
        Update single harmonic bond
        '''
        if spring_constant is not None:
            _set_param(self.harmonic_bond.params, bond_name, k=spring_constant)

        if spring_distance is not None:
            _set_param(self.harmonic_bond.params, bond_name, r0=spring_distance)

    def update_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=100.0):
        '''
        Update harmonic bonds
        '''
        self.harmonic_bond.params['interbody'] = dict(k=soft_spring_constant, r0=0.68)
        self.harmonic_bond.params['p-b']       = dict(k=rigid_spring_constant, r0=1.0)

    def make_neighbor_list(self):
        '''
        Make a neighbor list based on particle density (HOOMD 2: stencil for dense, tree for sparse)
        '''
        # Get partcile density
        particle_density = self.get_particle_density()

        misctools.color_print('Particle density is %.2f' % (particle_density))

        # Set neighbor list
        if particle_density > self.density_cutoff:
            return md.nlist.Cell(buffer=NLIST_BUFFER, exclusions=NLIST_EXCLUSIONS)
        else:
            return md.nlist.Tree(buffer=NLIST_BUFFER, exclusions=NLIST_EXCLUSIONS)

    def set_lj_potentials(self, sigma=1.0, epsilon=1.0):
        '''
        Set LJ potentials - For the hardwall, sigma is equivalent to diameter of the particle
        '''

        # Set neighbor list
        self.nl_lj = self.make_neighbor_list()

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
        self.disable_force(getattr(self, 'lj_potential', None))
        self.lj_potential = md.pair.LJ(nlist=self.nl_lj, default_r_cut=max_sigma*2.0**(1.0/6), mode='shift')

        # Make other interactions off
        for type_pair in _type_pairs(self.particle_types):
            self.lj_potential.params[type_pair] = dict(epsilon=0.0, sigma=max_sigma)
            self.lj_potential.r_cut[type_pair]  = 0

        self.lj_potential.params[('phosphate', 'phosphate')] = dict(epsilon=self.lj_epsilon['p-p'],
                                                                    sigma=self.lj_sigma['p-p'])
        self.lj_potential.r_cut[('phosphate', 'phosphate')]  = self.lj_sigma['p-p']*2.0**(1.0/6)

        self.lj_potential.params[('base', 'phosphate')] = dict(epsilon=self.lj_epsilon['p-b'],
                                                               sigma=self.lj_sigma['p-b'])
        self.lj_potential.r_cut[('base', 'phosphate')]  = self.lj_sigma['p-b']*2.0**(1.0/6)

        self.enable_force(self.lj_potential)

    def update_lj_potentials(self, sigma=1.0, epsilon=1.0):
        '''
        Update LJ potentials - For the hardwall, sigma is equivalent to diameter of the particle
        '''

        self.lj_potential.params[('phosphate', 'phosphate')] = dict(epsilon=epsilon, sigma=sigma)
        self.lj_potential.r_cut[('phosphate', 'phosphate')]  = sigma*2.0**(1.0/6)

        self.lj_potential.params[('base', 'phosphate')] = dict(epsilon=epsilon, sigma=sigma)
        self.lj_potential.r_cut[('base', 'phosphate')]  = sigma*2.0**(1.0/6)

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

        self.lj_potential.params[('phosphate', 'phosphate')] = dict(epsilon=self.lj_epsilon['p-p'],
                                                                    sigma=self.lj_sigma['p-p'])
        self.lj_potential.r_cut[('phosphate', 'phosphate')]  = self.lj_sigma['p-p']*2.0**(1.0/6)

        self.lj_potential.params[('base', 'phosphate')] = dict(epsilon=self.lj_epsilon['p-b'],
                                                               sigma=self.lj_sigma['p-b'])
        self.lj_potential.r_cut[('base', 'phosphate')]  = self.lj_sigma['p-b']*2.0**(1.0/6)

    def set_gauss_potentials(self, sigma=3.0, epsilon=10.0):

        # Set neighbor list
        self.nl_gauss = self.make_neighbor_list()

        # Save sigma value
        self.gauss_sigma   = sigma
        self.gauss_epsilon = epsilon

        # Prepare Gaussian potential. HOOMD 2 set r_on to the global r_cut, which makes xplor
        # smoothing equivalent to shifting. Keep the same r_on.
        self.gauss_r_on = 3.0*sigma

        self.disable_force(getattr(self, 'gauss_potential', None))
        self.gauss_potential = md.pair.Gaussian(nlist=self.nl_gauss, default_r_cut=3.0*sigma,
                                                default_r_on=self.gauss_r_on, mode='xplor')

        # Make other interactions off
        for type_pair in _type_pairs(self.particle_types):
            self.gauss_potential.params[type_pair] = dict(epsilon=0.0, sigma=sigma)
            self.gauss_potential.r_cut[type_pair]  = 0

        self.update_gauss_potentials(sigma=sigma, epsilon=epsilon)

        self.enable_force(self.gauss_potential)

    def update_gauss_potentials(self, sigma=3.0, epsilon=1000.0):
        '''
        Update gauss potentials
        '''
        for type_pair in [('phosphate', 'phosphate'), ('base', 'phosphate')]:
            self.gauss_potential.params[type_pair] = dict(epsilon=epsilon, sigma=sigma)
            self.gauss_potential.r_cut[type_pair]  = 3.0*sigma
            self.gauss_potential.r_on[type_pair]   = self.gauss_r_on

    def disable_gauss_potentials(self):
        '''
        Disable gauss potential
        '''
        self.disable_force(self.gauss_potential)

    def disable_lj_potentials(self):
        '''
        Disable lj potentials
        '''
        self.disable_force(self.lj_potential)

    def integration_filter(self):
        '''
        Rigid body centers and free particles except the dummy particle
        '''
        # Get the first rigid body
        self.dummy_particle = hoomd.filter.Type(['dummy'])

        # Get all the rigid body centers
        self.rigid          = hoomd.filter.Rigid(flags=('center',))

        # Get the non-rigid particle group
        self.non_rigid      = hoomd.filter.SetDifference(hoomd.filter.Rigid(flags=('free',)), self.dummy_particle)

        self.combined_group = hoomd.filter.Union(self.rigid, self.non_rigid)

        return self.combined_group

    def set_nvt_simulation_settings(self, time_step=0.0001, kT=1.0):

        self.mode_standard = self.standard_integrator(time_step)

        self.nvt = md.methods.ConstantVolume(filter=self.integration_filter(),
                                             thermostat=md.methods.thermostats.MTTK(kT=kT, tau=1.0))

    def set_langevin_simulation_settings(self, time_step=0.0001, kT=1.0, rand_seed=42):

        self.mode_standard = self.standard_integrator(time_step)
        self.simulation.seed = rand_seed

        self.langevin = md.methods.Langevin(filter=self.integration_filter(), kT=kT)

    def set_nve_simulation_settings(self, time_step=0.0001):
        self.mode_minimize_fire = md.minimize.FIRE(dt=time_step, force_tol=1e-1, angmom_tol=1e-1, energy_tol=1e-6,
                                                   integrate_rotational_dof=self.integrate_rotational_dof)

        # Set the integrator. The rigid body centers have unit mass but collect the bond forces of
        # all their constituents. When a repulsive stage that balanced stretched interbody bonds is
        # switched off (e.g. Gauss -> LJ), bodies can gain enough speed to pass through each other in
        # one step and blow up the short-range LJ. Cap the displacement per step below the LJ sigma.
        self.nve = md.methods.DisplacementCapped(filter=self.integration_filter(),
                                                 maximum_displacement=RB_MAX_DISPLACEMENT)


class CG3BodySimulation(Simulation):
    '''
    Phosphate - Base - Phosphate CG simulation class
    '''
    def __init__(self, geometry=None):
        # Initialize the parent simulation class
        super().__init__()

        # Independent parameters: the DNA geometry (see read_dna_geometry). Default: oxDNA2's
        # geometry (parameters/oxdna_geometry.yaml); 'original': dna_r 1.0, dna_a 0.3, 10.1 bp/turn,
        # dna_alpha 120, dna_hh 2.12*dna_r.
        self.geometry = geometry if isinstance(geometry, dict) else read_dna_geometry(geometry)
        self.dna_r = self.geometry['dna_r']
        self.dna_a = self.geometry['dna_a']
        self.dna_gamma = self.geometry['dna_gamma']
        self.dna_alpha = self.geometry['dna_alpha']
        self.nick_factor = 0.01                         # Original: 0.01

        # Dependent parameters. The interhelix distance is measured in oxDNA when the geometry gives
        # one; otherwise it scales with the radius as before.
        self.dna_pp = np.sqrt(2*self.dna_r**2*(1-np.cos(self.dna_gamma))+self.dna_a**2)
        self.dna_hh = self.geometry.get('dna_hh', 2.12*self.dna_r)
        self.dna_el = self.dna_r

        # Keep the default simulation parameters
        self.sim_params = {'p-p-rigid': {'k': 1000, 'r0': self.dna_pp},     # Original k:1000, r0:0.676
                           'p-p-cross': {'k': 1000, 'r0': self.dna_pp},     # Original k:1000
                           'p-p-soft':  {'k': 1000, 'r0': self.dna_pp},     # Original k:1000
                           'p-b': {'k': 1000,       'r0': self.dna_r},      # Original k:1000
                           'b-b': {'k': 1000,       'r0': self.dna_a},      # Original k:1000, r0:0.332

                           'axis-angle':  {'k': 1000, 'r0': np.pi},           # Original k: 1000  r0: np.pi
                           'p-b-p-angle': {'k': 1000, 'r0': self.dna_alpha},  # Original k: 1000  r0: 120*np.pi/180
                           'b-b-p-angle': {'k': 1000, 'r0': 0.5*np.pi},       # Original k: 1000  r0: 0.5*np.pi

                           'backbone-dihedral': {'k': 1000, 'r0': self.dna_gamma},      # * k:220 (axis-angle:1000)-harm (Default r0:34.3)
                                                                                        #   k:300 (axis-angle:1000)-harm
                                                                                        #   k:500 (axis-angle:1000)-harm
                                                                                        # * k:1E6 (axis-angle:500)-gauss75
                                                                                        # * k:1E6 (axis-angle:500)-cosine1
                                                                                        # * k:1E4 (axis-angle:500)-cosine1
                           'axis-angle-nick': {'k': 1000*self.nick_factor, 'r0': np.pi},
                           'b-b-p-angle-nick': {'k': 1000*self.nick_factor, 'r0': 0.5*np.pi},
                           'backbone-dihedral-nick': {'k': 1000*self.nick_factor, 'r0': self.dna_gamma},

                           'lj-p-p-intrin': {'k': 1.0, 'r0': self.dna_pp},  # Original k:1 r0:0.68
                           'lj-p-p-inter':  {'k': 1.0, 'r0': self.dna_pp},  # Original k:1 r0:0.68
                           'lj-p-b':        {'k': 1.0, 'r0': self.dna_pp},  # Original k:1 r0:0.68
                           'lj-b-b':        {'k': 1.0, 'r0': self.dna_pp},

                           'b-b-cross':         {'k': 1000,  'r0': self.dna_hh},       # Original k: 2000  r0: 2.120
                           'b-b-cross-angle':   {'k': 1000,  'r0': 0.5*np.pi},         # Original k: 2000  r0: 0.5*np.pi
                           'p-p-cross-angle':   {'k': 1000,  'r0': self.dna_gamma},    # Original k: 1E4   r0: 0.0*np.pi/180
                           'b-b-cross-dihedral':{'k': 1000,   'r0': 0.0*np.pi/180},     # Original k: 1E7   r0: 0.0*np.pi/180 

                           'lj-h-h':          {'k': 1.0, 'r0': 0.000},          # Original k:1 r0:3.00

                           'el-p-p':        {'k': 1.0, 'r0': self.dna_el}}  # Original k:1 r0:1.00

        # Integrator parameters
        self.nve = {True: None, False: None}
        self.nvt = {True: None, False: None}
        self.langevin = {True: None, False: None}

        self.mode_minimize_fire = None

        # Steps per unit of execution
        self.unit_steps = 1e3

        # Dihedral function
        self.dihedral_func = mathtools.harmonic_dihedral

        # Pdb filenames
        self.cg3b_pdb_filename = None
        self.full_pdb_filename = None

    def parameter_sweep(self, sim_params):
        '''
        Do a parameter sweep and save final configuration corresponding to a parameter set in subfolder
        '''

    def set_nickfactor(self, nick_factor=0.01):
        '''
        Set the nick factor and update relevant parameters
        '''
        self.nick_factor = nick_factor
        self.sim_params['axis-angle-nick']['k'] = self.nick_factor*self.sim_params['axis-angle']['k']
        self.sim_params['b-b-p-angle-nick']['k'] = self.nick_factor*self.sim_params['b-b-p-angle']['k']
        self.sim_params['backbone-dihedral-nick']['k'] = self.nick_factor*self.sim_params['backbone-dihedral']['k']

    def get_unwrapped_positions(self, snapshot):
        '''
        Particle positions unwrapped with the image flags of the snapshot box
        '''
        box_L = np.array(snapshot.configuration.box[:3], dtype=float)
        return (np.array(snapshot.particles.position, dtype=float) +
                np.array(snapshot.particles.image, dtype=float)*box_L)

    def determine_dimensions(self):
        '''
        Determine system dimensions in x,y,z from the unwrapped particle positions, so that a
        structure crossing a periodic boundary is not measured as spanning the whole box
        '''
        self.current_particle_positions = self.get_unwrapped_positions(self.get_snapshot())

        # Get the maximum dimensions
        self.current_Lmax = (np.max(self.current_particle_positions, axis=0) -
                             np.min(self.current_particle_positions, axis=0))

        # Get the maximum value of current Lmax
        self.max_current_Lmax = np.max(self.current_Lmax)

    def set_box(self, Lx, Ly, Lz):
        '''
        Set an orthorhombic box with the particles unwrapped inside it.

        The box is sized from the particle span, but center_particles centers on the mean position.
        For asymmetric structures, particles then fall outside the new box, which HOOMD-blue 3+
        rejects (nlist: particle out of bounds) instead of wrapping them as HOOMD 2 did. In that
        case the particles are centered on the midpoint of their bounding box. Otherwise their
        positions are kept, as in HOOMD 2.
        '''
        self.ensure_state()
        snapshot = self.system.get_snapshot()
        positions = self.get_unwrapped_positions(snapshot)

        new_L = np.array([Lx, Ly, Lz], dtype=float)
        if np.any(np.abs(positions) >= 0.5*new_L):
            positions -= 0.5*(np.max(positions, axis=0) + np.min(positions, axis=0))

        snapshot.configuration.box = [Lx, Ly, Lz, 0, 0, 0]
        snapshot.particles.position[:] = positions
        snapshot.particles.image[:] = 0
        self.system.set_snapshot(snapshot)

    def update_export_PDB(self):
        '''
        Update origami particle positions and export PDB
        '''
        # Write buffered GSD frames to disk before reading the movie
        self.flush_gsd()

        self.origami.update_from_CG3B_simulation(self.movie_filename)
        self.origami.update_CG3B_PDB_particles()
        self.origami.export_CG3B_PDB(self.cg3b_pdb_filename)

        # Full atom export option
        if self.full_pdb_filename is not None:
            self.origami.update_FULL_PDB_particles()
            self.origami.export_FULL_PDB(self.full_pdb_filename)

    def minimize(self, time_step=0.001, nve_steps=1e6,
                 box_scale=2.0, buffer_distance=10.0,
                 include_crossover=True, pdb_save_steps=1e5,
                 rmsd_tol=0.1):
        '''
        Minimization routine
        '''
        # Simulation times
        simulation_times = self.partition_simulation_times(int(nve_steps), self.unit_steps)

        # Set the minimizer (a new FIRE minimizer starts from a reset state)
        self.set_nve_simulation_settings(time_step=time_step, include_crossover=include_crossover)

        # Store the energies
        self.minimize_energies = []
        self.minimize_numsteps = []

        # PDB step counter
        final_pdb_save_step = 0

        # Total step counter
        total_steps = 0
        try:
            for chunk_steps in simulation_times:
                # Check if the minimization has converged
                if self.mode_minimize_fire.converged or self.rmsd <= rmsd_tol:
                    misctools.color_print('CG3B STEP: MINIMIZE CONVERGED')

                    # Reset rmsd
                    self.rmsd = mathtools.INFINITY
                    break

                self.folding_protocol_run_upto(nve_steps=chunk_steps, include_crossover=include_crossover)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                # Calculate RMSD
                self.take_snapshot()
                self.calculate_rmsd()

                # Print RMSD
                if self.rmsd:
                    misctools.color_print('MINIMIZE RMSD: %.2f nm' % (self.rmsd), background_color='on_blue')

                # Update total steps
                total_steps += chunk_steps

                # Get energy
                potential_energy = self.minimizer_energy()
                misctools.color_print('TOTAL ENERGY: %e' % (potential_energy))

                # Get dihedral energy
                misctools.color_print('DIHEDRAL ENERGY: %e' % (self.get_dihedral_energy()), background_color='on_blue')

                # Get LJ Energy
                misctools.color_print('LJ ENERGY: %e' % (self.get_lj_energy()))

                # Append number of energy and number of steps to the list
                self.minimize_energies.append(potential_energy)
                self.minimize_numsteps.append(chunk_steps)

                # Update and export PDB
                if total_steps >= final_pdb_save_step+pdb_save_steps:
                    self.update_export_PDB()

                    # Update final PDB save step
                    final_pdb_save_step = total_steps

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)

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

    def catch_sim_error(self, err):
        '''
        Catch the simulation error and guide user appropriately
        '''
        message = str(err.args[0]) if err.args else str(err)
        if 'Error computing cell list' in message:
            misctools.color_print('CG LJ box size is too small. Increase CGlj box size (e.g. -cgljs 2.0)')
        elif 'CUDA Error' in message or 'out of memory' in message:
            misctools.color_print('CG LJ box size is too big. Decrease CG lj box size (e.g. -cgljs 1.1)')
        else:
            misctools.color_print('CG3B simulation error: %s' % (message))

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

    def init_from_gsd(self, init_file, restart_file):
        '''
        Init from gsd file
        '''

        # Init system from gsd (restart file if it exists)
        gsd_file = restart_file if os.path.isfile(restart_file) else init_file
        self.simulation.create_state_from_gsd(filename=gsd_file)
        self.system = self.simulation.state

        # Update particle positions
        self.origami.update_from_CG3B_simulation(restart_file)

        # Reinitialize rigid body centers and particle positions
        self.origami.prepare_CG3B_particles()

    def make_snapshot(self, expansion_factor=1.0):
        '''
        Initialize particle positions, moment of inertia and velocities
        '''
        # Assign expansion factor along z-axis
        self.expansion_factor = expansion_factor

        # Make a snapshat from rigid body particle centers
        self.snapshot = hoomd.Snapshot()
        self.snapshot.configuration.box = [math.ceil(self.expansion_factor*self.Lmax),
                                           math.ceil(self.expansion_factor*self.Lmax),
                                           math.ceil(self.expansion_factor*self.Lmax),
                                           0, 0, 0]
        self.snapshot.particles.N       = self.num_particles
        self.snapshot.particles.types   = self.particle_types
        self.snapshot.bonds.types       = ['p-p-rigid-near', 'p-p-rigid-far',
                                           'p-p-soft-far', 'p-p-soft-near', 'p-p-cross',
                                           'b-b-far', 'b-b-near', 'p-b', 'b-b-cross']
        self.snapshot.angles.types      = ['axis-angle-near', 'b-b-p-angle-near',
                                           'axis-angle-near-nick', 'b-b-p-angle-near-nick',
                                           'axis-angle-far', 'b-b-p-angle-far',
                                           'axis-angle-far-nick', 'b-b-p-angle-far-nick',
                                           'p-b-p-angle',
                                           'b-b-cross-angle', 'p-p-cross-angle']
        self.snapshot.dihedrals.types   = ['backbone-dihedral-near', 'backbone-dihedral-far',
                                           'backbone-dihedral-near-nick', 'backbone-dihedral-far-nick',
                                           'b-b-cross-dihedral']

    def short_protocol(self, box_scale=1.2, buffer_distance=10.0,
                       simulation_steps=1e5, final_steps=1e7, dt=0.001):
        '''
        Simple folding protocol
        '''
        misctools.color_print('CG3B SHORT PROTOCOL')

        # Set box size
        self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

        # Disable far potentials
        self.disable_far_potentials()

        # Turn on electrostatics repulsion
        misctools.color_print('CG3B ELECTROSTATICS REPULSION ON')
        self.ramp_up_electrostatics(simulation_steps=0.1*simulation_steps, dt=0.1*dt)
        self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

        # Write PDB output
        self.update_export_PDB()

        try:
            # Enable far potentials
            misctools.color_print('CG3B FAR POTENTIALS ON')
            self.enable_far_potentials()
            self.minimize(time_step=0.1*dt, nve_steps=0.1*simulation_steps, include_crossover=True)
            self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

            # Finally go for a longer run
            misctools.color_print('CG3B FINAL LONG STEP')
            self.set_langevin_simulation_settings(time_step=0.0001, kT=self.kT_langevin, include_crossover=True)
            self.folding_protocol_run_upto(langevin_steps=final_steps, include_crossover=True)

            # Write PDB output
            self.update_export_PDB()

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)

    def single_step_protocol(self, box_scale=1.2, buffer_distance=10.0, num_steps=3,
                             simulation_steps=1e5, final_steps=1e7, dt=0.001):
        '''
        Simple folding protocol
        '''
        misctools.color_print('CG3B SINGLE-STEP PROTOCOL')

        # Set box size
        self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

        # Disable far potentials
        self.disable_far_potentials()

        # Disable near backbone dihedrals
        self.disable_near_backbone_dihedrals()

        # Turn on electrostatics repulsion
        misctools.color_print('CG3B ELECTROSTATICS REPULSION ON')
        self.ramp_up_electrostatics(simulation_steps=0.1*simulation_steps, dt=0.1*dt)
        self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

        # Write PDB output
        self.update_export_PDB()

        try:
            for i in range(num_steps):
                # Enable near backbone dihedrals
                misctools.color_print('CG3B STEP %2d: DIHEDRALS ON-CROSSOVERS ON' % (i+1))
                self.enable_near_backbone_dihedrals()

                self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

                # Write PDB output
                self.update_export_PDB()

            # Enable far potentials
            misctools.color_print('CG3B FAR POTENTIALS ON')
            self.enable_far_potentials()
            self.minimize(time_step=0.1*dt, nve_steps=0.1*simulation_steps, include_crossover=True)
            self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

            # Finally go for a longer run
            misctools.color_print('CG3B FINAL LONG STEP')
            self.set_langevin_simulation_settings(time_step=0.0001, kT=self.kT_langevin, include_crossover=True)
            self.folding_protocol_run_upto(langevin_steps=final_steps, include_crossover=True)

            # Write PDB output
            self.update_export_PDB()

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)

    def multi_step_minimize_protocol(self, box_scale=1.2, buffer_distance=10.0, num_steps=3,
                                     simulation_steps=1e6, final_steps=1e6, dt=0.001):
        '''
        Multistep minimization protocol
        '''

        misctools.color_print('CG3B MULTI STEP MINIMIZE PROTOCOL')
        # Set box size
        self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

        # Disable far potentials
        self.disable_far_potentials()

        # Disable near backbone dihedrals
        self.disable_near_backbone_dihedrals()

        # Turn on electrostatics repulsion
        misctools.color_print('CG3B ELECTROSTATICS REPULSION ON')
        self.ramp_up_electrostatics(simulation_steps=0.1*simulation_steps, dt=0.1*dt)
        self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

        # Write PDB output
        self.update_export_PDB()

        try:
            for i in range(num_steps):

                # 1. Disable near backbone dihedrals
                misctools.color_print('CG3B STEP %2d: DIHEDRALS OFF - CROSSOVERS ON' % (i+1))
                self.disable_near_backbone_dihedrals()

                self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)
                misctools.color_print('LJ ENERGY: %e' % (self.get_lj_energy()))

                # 2. Enable near backbone dihedrals
                misctools.color_print('CG3B STEP %2d: DIHEDRALS ON - CROSSOVERS OFF' % (i+1))
                self.enable_near_backbone_dihedrals()

                self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=False)
                misctools.color_print('LJ ENERGY: %e' % (self.get_lj_energy()))

                # 3. Include all particles
                misctools.color_print('CG3B STEP %2d: DIHEDRALS ON - CROSSOVERS ON' % (i+1))

                self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)
                misctools.color_print('LJ ENERGY: %e' % (self.get_lj_energy()))

                # 4. Enable far potentials
                misctools.color_print('CG3B FAR POTENTIALS ON')
                self.enable_far_potentials()
                self.minimize(time_step=0.1*dt, nve_steps=0.1*simulation_steps, include_crossover=True)
                self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

            misctools.color_print('LJ ENERGY: %e' % (self.get_lj_energy()))
            self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

            # Write PDB output
            self.update_export_PDB()

            # Finally go for a longer run
            misctools.color_print('CG3B FINAL LONG STEP')

            self.set_langevin_simulation_settings(time_step=0.0001, kT=self.kT_langevin, include_crossover=True)
            self.folding_protocol_run_upto(langevin_steps=final_steps,
                                           include_crossover=True)

            # Write PDB output
            self.update_export_PDB()

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)

    def multi_step_simulate_protocol(self, box_scale=1.2, buffer_distance=10.0, num_steps=3,
                                     simulation_steps=1e6, final_steps=1e6, dt=0.0001):
        '''
        Multistep minimization protocol
        '''

        misctools.color_print('CG3B MULTI STEP SIMULATE PROTOCOL')
        # Set box size
        self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

        # Disable far potentials
        self.disable_far_potentials()

        # Disable near backbone dihedrals
        self.disable_near_backbone_dihedrals()

        # Turn on electrostatics repulsion
        misctools.color_print('CG3B ELECTROSTATICS REPULSION ON')
        self.ramp_up_electrostatics(simulation_steps=0.1*simulation_steps, dt=0.1*dt)
        self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

        # Write PDB output
        self.update_export_PDB()

        try:
            for i in range(num_steps):

                # 1.Disable near backbone dihedrals
                misctools.color_print('CG3B STEP %2d: DIHEDRALS OFF - CROSSOVERS ON' % (i+1))
                self.disable_near_backbone_dihedrals()

                self.set_nvt_simulation_settings(time_step=dt, include_crossover=True)
                self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                self.set_langevin_simulation_settings(time_step=dt, include_crossover=True)
                self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                # 2. Enable near backbone dihedrals
                misctools.color_print('CG3B STEP %2d: DIHEDRALS ON - CROSSOVERS OFF' % (i+1))
                self.enable_near_backbone_dihedrals()

                self.set_nvt_simulation_settings(time_step=dt, include_crossover=False)
                self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=False)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                self.set_langevin_simulation_settings(time_step=dt, include_crossover=False)
                self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=False)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                # 3. Include all particles
                misctools.color_print('CG3B STEP %2d: DIHEDRALS ON - CROSSOVERS ON' % (i+1))

                self.set_nvt_simulation_settings(time_step=dt, include_crossover=True)
                self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                self.set_langevin_simulation_settings(time_step=dt, include_crossover=True)
                self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                # 4. Activate electrostatics phosphate-phosphate repulsion
                misctools.color_print('CG3B FAR POTENTIALS ON')
                self.enable_far_potentials()

                self.set_nvt_simulation_settings(time_step=dt, include_crossover=True)
                self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                self.set_langevin_simulation_settings(time_step=dt, include_crossover=True)
                self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

            self.set_nvt_simulation_settings(time_step=dt, include_crossover=True)
            self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=True)
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

            self.set_langevin_simulation_settings(time_step=dt, include_crossover=True)
            self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=True)
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

            # Write PDB output
            self.update_export_PDB()

            # Finally go for a longer run
            misctools.color_print('CG3B FINAL LONG STEP')

            self.set_langevin_simulation_settings(time_step=dt, kT=self.kT_langevin, include_crossover=True)
            self.folding_protocol_run_upto(langevin_steps=final_steps, include_crossover=True)

            # Write PDB output
            self.update_export_PDB()

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)

    def initialize_particles(self):
        '''
        Initialize rigid body centers and velocities
        '''
        # Assign particle positions, moment inertia and type id
        self.snapshot.particles.position[:]       = self.expansion_factor*np.array(self.particle_positions)
        self.snapshot.particles.moment_inertia[:] = self.particle_moment_inertia
        self.snapshot.particles.typeid[:]         = self.particle_type_ids

        # Assign velocities
        self.snapshot.particles.velocity[:] = np.random.normal(0.0, np.sqrt(0.8 / 1.0), [self.snapshot.particles.N, 3])

        # Assign charges
        self.snapshot.particles.charge[:]  = self.particle_charges

        # Read the snapshot
        self.system = None
        self.ensure_state()

    def turn_on_electrostatics(self):
        '''
        Turn on electrostatics repulsion between phosphates
        '''
        self.update_lj_potentials('p-p-intrin', self.sim_params['el-p-p']['k'], self.sim_params['el-p-p']['r0'])
        self.update_lj_potentials('p-p-inter',  self.sim_params['el-p-p']['k'], self.sim_params['el-p-p']['r0'])

    def ramp_up_electrostatics(self, nsteps=2, simulation_steps=1e5, dt=0.001):
        '''
        Ramp up eceltrostatics gradually
        '''
        lj_r0_list = np.linspace(self.sim_params['lj-p-p-intrin']['r0'], self.sim_params['el-p-p']['r0'], num=nsteps)

        # Go through all the r0 in list
        for r0 in lj_r0_list:
            self.update_lj_potentials('p-p-intrin', self.sim_params['el-p-p']['k'], r0)
            self.update_lj_potentials('p-p-inter',  self.sim_params['el-p-p']['k'], r0)
            self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

    def group_energy(self, force, group_filter):
        '''
        Sum of the per-particle energies of force over the particles in group_filter
        (replaces force.get_energy(group) from HOOMD 2)
        '''
        try:
            energies = force.energies
        except hoomd.error.DataAccessError:
            # The force has not been computed yet (e.g. when restarting)
            return float('nan')

        tags = group_filter(self.system)

        return float(np.sum(energies[tags]))

    def get_lj_energy(self):
        '''
        Get lj energy
        '''
        return self.group_energy(self.lj_potential, self.final_group)

    def get_dihedral_energy(self):
        '''
        Get dihedral energy
        '''
        return self.group_energy(self.dtable, self.final_group)

    def lj_type_pairs(self, lj_name):
        '''
        Type pairs of an lj-pair that exist in the system. HOOMD 2 ignored coefficients for
        types that are not in the system (e.g. phosphate.-1.-1); HOOMD >= 3 raises an error.
        '''
        types = set(self.system.particle_types)
        return [(type_a, type_b) for type_a, type_b in self.lj_map[lj_name]
                if type_a in types and type_b in types]

    def set_lj_potentials(self):
        '''
        Set LJ potentials - For the hardwall, sigma is equivalent to diameter of the particle
        '''
        self.nl_lj = md.nlist.Tree(buffer=NLIST_BUFFER, exclusions=NLIST_EXCLUSIONS)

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
        self.disable_force(getattr(self, 'lj_potential', None))
        self.lj_potential = md.pair.LJ(nlist=self.nl_lj, default_r_cut=max_sigma*2.0**(1.0/6), mode='shift')

        # Make all interactions off
        for type_pair in _type_pairs(self.particle_types):
            self.lj_potential.params[type_pair] = dict(epsilon=0.0, sigma=max_sigma)
            self.lj_potential.r_cut[type_pair]  = 0

        # Set LJ parameters for all pair types
        for lj_name in self.lj_map:
            for type_a, type_b in self.lj_type_pairs(lj_name):
                self.lj_potential.params[(type_a, type_b)] = dict(epsilon=self.lj_epsilon[lj_name],
                                                                  sigma=self.lj_sigma[lj_name])
                self.lj_potential.r_cut[(type_a, type_b)]  = self.lj_sigma[lj_name]*2.0**(1.0/6)

        self.enable_force(self.lj_potential)

    def update_lj_potentials(self, lj_name, lj_epsilon, lj_sigma):
        '''
        Update lj parameters for an lj-pair
        '''
        # Set LJ parameters for all pair types
        if lj_name in self.lj_map:
            for type_a, type_b in self.lj_type_pairs(lj_name):
                self.lj_potential.params[(type_a, type_b)] = dict(epsilon=lj_epsilon, sigma=lj_sigma)
                self.lj_potential.r_cut[(type_a, type_b)]  = lj_sigma*2.0**(1.0/6)

    def set_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=1000.0):
        '''
        Set harmonic bonds
        '''
        self.disable_force(getattr(self, 'harmonic_bond', None))
        self.harmonic_bond = md.bond.Harmonic()
        self.update_harmonic_bonds(rigid_spring_constant=rigid_spring_constant,
                                   soft_spring_constant=soft_spring_constant)
        self.enable_force(self.harmonic_bond)

    def disable_bb_potentials(self):
        '''
        Disable all bb potentials setting spring constants t0 0
        '''
        self.update_harmonic_angle('b-b-cross-angle', spring_constant=0)

        self.update_harmonic_bond('b-b-cross', spring_constant=0)

    def enable_bb_potentials(self, spring_constant=2000):
        '''
        Enable bb potentials setting the right spring constants
        '''
        self.update_harmonic_angle('b-b-cross-angle', spring_constant=spring_constant)

        self.update_harmonic_bond('b-b-cross', spring_constant=spring_constant)

    def update_harmonic_bond(self, bond_name, spring_constant=None, spring_distance=None):
        '''
        Update single harmonic bond
        '''
        if spring_constant is not None:
            _set_param(self.harmonic_bond.params, bond_name, k=spring_constant)

        if spring_distance is not None:
            _set_param(self.harmonic_bond.params, bond_name, r0=spring_distance)

    def update_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=1000.0):
        '''
        Set harmonic bonds
        '''
        bond_params = self.harmonic_bond.params

        bond_params['p-p-rigid-near'] = dict(k=rigid_spring_constant, r0=0.680)
        bond_params['p-p-rigid-far']  = dict(k=rigid_spring_constant, r0=0.680)

        bond_params['p-p-cross']      = dict(k=soft_spring_constant,  r0=0.680)
        bond_params['p-p-soft-far']   = dict(k=soft_spring_constant,  r0=0.680)
        bond_params['p-p-soft-near']  = dict(k=soft_spring_constant,  r0=0.680)
        bond_params['b-b-near']       = dict(k=rigid_spring_constant, r0=0.340)
        bond_params['b-b-far']        = dict(k=rigid_spring_constant, r0=0.340)
        bond_params['p-b']            = dict(k=rigid_spring_constant, r0=1.000)

        bond_params['b-b-cross']      = dict(k=soft_spring_constant, r0=3.000)

    def params_to_harmonic_bonds(self):
        '''
        Update harmonic bond parameters from the sim params dictionary
        '''
        bond_params = self.harmonic_bond.params
        sim_params  = self.sim_params

        bond_params['p-p-rigid-near'] = dict(k=sim_params['p-p-rigid']['k'], r0=sim_params['p-p-rigid']['r0'])
        bond_params['p-p-rigid-far']  = dict(k=sim_params['p-p-rigid']['k'], r0=sim_params['p-p-rigid']['r0'])

        bond_params['p-p-cross']      = dict(k=sim_params['p-p-cross']['k'], r0=sim_params['p-p-cross']['r0'])
        bond_params['p-p-soft-far']   = dict(k=sim_params['p-p-soft']['k'],  r0=sim_params['p-p-soft']['r0'])
        bond_params['p-p-soft-near']  = dict(k=sim_params['p-p-soft']['k'],  r0=sim_params['p-p-soft']['r0'])
        bond_params['b-b-far']        = dict(k=sim_params['b-b']['k'],       r0=sim_params['b-b']['r0'])
        bond_params['b-b-near']       = dict(k=sim_params['b-b']['k'],       r0=sim_params['b-b']['r0'])
        bond_params['p-b']            = dict(k=sim_params['p-b']['k'],       r0=sim_params['p-b']['r0'])

        bond_params['b-b-cross']      = dict(k=sim_params['b-b-cross']['k'], r0=sim_params['b-b-cross']['r0'])

    def set_harmonic_angles(self, spring_constant=1000.0):
        '''
        Set harmonic bonds
        '''
        self.disable_force(getattr(self, 'harmonic_angle', None))
        self.harmonic_angle = md.angle.Harmonic()
        self.update_harmonic_angles(spring_constant=spring_constant)
        self.enable_force(self.harmonic_angle)

    def update_harmonic_angles(self, spring_constant=1000.0):
        '''
        Set harmonic bonds
        '''
        angle_params = self.harmonic_angle.params

        angle_params['p-b-p-angle']           = dict(k=spring_constant, t0=120*np.pi/180)
        angle_params['axis-angle-near']       = dict(k=spring_constant, t0=np.pi)
        angle_params['b-b-p-angle-near']      = dict(k=spring_constant, t0=0.5*np.pi)
        angle_params['axis-angle-near-nick']  = dict(k=spring_constant, t0=np.pi)
        angle_params['b-b-p-angle-near-nick'] = dict(k=spring_constant, t0=0.5*np.pi)

        angle_params['axis-angle-far']        = dict(k=spring_constant, t0=np.pi)
        angle_params['b-b-p-angle-far']       = dict(k=spring_constant, t0=0.5*np.pi)
        angle_params['axis-angle-far-nick']   = dict(k=spring_constant, t0=np.pi)
        angle_params['b-b-p-angle-far-nick']  = dict(k=spring_constant, t0=0.5*np.pi)

        angle_params['b-b-cross-angle']       = dict(k=spring_constant, t0=0.5*np.pi)
        angle_params['p-p-cross-angle']       = dict(k=spring_constant, t0=720/21*np.pi/180)

    def update_harmonic_angle(self, angle_name, spring_constant=None, spring_angle=None):
        '''
        Update harmonic angle
        '''
        if spring_constant is not None:
            _set_param(self.harmonic_angle.params, angle_name, k=spring_constant)

        if spring_angle is not None:
            _set_param(self.harmonic_angle.params, angle_name, t0=spring_angle)

    def params_to_harmonic_angles(self):
        '''
        Update harmonic angle parameters from the sim params dicionary
        '''
        angle_params = self.harmonic_angle.params
        sim_params   = self.sim_params

        angle_params['p-b-p-angle'] = dict(k=sim_params['p-b-p-angle']['k'], t0=sim_params['p-b-p-angle']['r0'])

        angle_params['axis-angle-near']  = dict(k=sim_params['axis-angle']['k'],
                                                t0=sim_params['axis-angle']['r0'])

        angle_params['b-b-p-angle-near'] = dict(k=sim_params['b-b-p-angle']['k'],
                                                t0=sim_params['b-b-p-angle']['r0'])

        angle_params['axis-angle-near-nick']  = dict(k=sim_params['axis-angle-nick']['k'],
                                                     t0=sim_params['axis-angle-nick']['r0'])

        angle_params['b-b-p-angle-near-nick'] = dict(k=sim_params['b-b-p-angle-nick']['k'],
                                                     t0=sim_params['b-b-p-angle-nick']['r0'])

        angle_params['axis-angle-far']  = dict(k=sim_params['axis-angle']['k'],
                                               t0=sim_params['axis-angle']['r0'])

        angle_params['b-b-p-angle-far'] = dict(k=sim_params['b-b-p-angle']['k'],
                                               t0=sim_params['b-b-p-angle']['r0'])

        angle_params['axis-angle-far-nick']  = dict(k=sim_params['axis-angle-nick']['k'],
                                                    t0=sim_params['axis-angle-nick']['r0'])

        angle_params['b-b-p-angle-far-nick'] = dict(k=sim_params['b-b-p-angle-nick']['k'],
                                                    t0=sim_params['b-b-p-angle-nick']['r0'])

        angle_params['b-b-cross-angle'] = dict(k=sim_params['b-b-cross-angle']['k'],
                                               t0=sim_params['b-b-cross-angle']['r0'])
        angle_params['p-p-cross-angle'] = dict(k=sim_params['p-p-cross-angle']['k'],
                                               t0=sim_params['p-p-cross-angle']['r0'])

    def disable_harmonic_angles(self):
        '''
        Disable harmonic angles
        '''
        self.disable_force(self.harmonic_angle)

    def enable_harmonic_angles(self):
        '''
        Enable harmonic angles
        '''
        self.enable_force(self.harmonic_angle)

    def dihedral_table(self, kappa, theta0):
        '''
        Tabulate the dihedral function (replaces func/coeff arguments of HOOMD 2 dihedral.table)
        '''
        theta = np.linspace(-np.pi, np.pi, self.dtable_width)
        V, T  = self.dihedral_func(theta, kappa=kappa, theta0=theta0)

        return dict(U=np.asarray(V, dtype=float), tau=np.asarray(T, dtype=float))

    def set_dihedral(self, dihedral_name, kappa, theta0):
        '''
        Set the tabulated dihedral parameters
        '''
        self.dtable.params[dihedral_name] = self.dihedral_table(kappa, theta0)

    def set_harmonic_dihedrals(self, spring_constant=1000.0):
        '''
        Set harmonic dihedral
        '''
        self.dtable_width = 10000

        self.disable_force(getattr(self, 'dtable', None))
        self.dtable = md.dihedral.Table(width=self.dtable_width)
        self.update_harmonic_dihedrals(spring_constant=spring_constant)
        self.enable_force(self.dtable)

    def update_harmonic_dihedrals(self, spring_constant=1000):
        '''
        Update harmonic dihedrals
        '''
        self.set_dihedral('backbone-dihedral-near',      spring_constant, self.origami.angle_per_bp)
        self.set_dihedral('backbone-dihedral-near-nick', spring_constant, self.origami.angle_per_bp)

        self.set_dihedral('backbone-dihedral-far',       spring_constant, self.origami.angle_per_bp)
        self.set_dihedral('backbone-dihedral-far-nick',  spring_constant, self.origami.angle_per_bp)

        self.set_dihedral('b-b-cross-dihedral',          spring_constant, 0.0)

    def update_harmonic_dihedral(self, dihedral_name, spring_constant=None, dihedral_angle=None):
        '''
        Update harmonic angle
        '''
        if spring_constant is not None and dihedral_angle is not None:
            self.set_dihedral(dihedral_name, spring_constant, dihedral_angle)

    def params_to_harmonic_dihedrals(self):
        '''
        Update harmonic dihedral parameters from sim params
        '''
        sim_params = self.sim_params

        self.set_dihedral('backbone-dihedral-near', sim_params['backbone-dihedral']['k'],
                          sim_params['backbone-dihedral']['r0'])
        self.set_dihedral('backbone-dihedral-near-nick', sim_params['backbone-dihedral-nick']['k'],
                          sim_params['backbone-dihedral-nick']['r0'])

        self.set_dihedral('backbone-dihedral-far', sim_params['backbone-dihedral']['k'],
                          sim_params['backbone-dihedral']['r0'])
        self.set_dihedral('backbone-dihedral-far-nick', sim_params['backbone-dihedral-nick']['k'],
                          sim_params['backbone-dihedral-nick']['r0'])

        self.set_dihedral('b-b-cross-dihedral', sim_params['b-b-cross-dihedral']['k'],
                          sim_params['b-b-cross-dihedral']['r0'])

    def disable_far_potentials(self):
        '''
        Disable far potentials
        '''
        sim_params = self.sim_params

        self.harmonic_bond.params['b-b-far']       = dict(k=0, r0=sim_params['b-b']['r0'])
        self.harmonic_bond.params['p-p-rigid-far'] = dict(k=0, r0=sim_params['p-p-rigid']['r0'])
        self.harmonic_bond.params['p-p-soft-far']  = dict(k=0, r0=sim_params['p-p-soft']['r0'])

        self.harmonic_angle.params['axis-angle-far']  = dict(k=0, t0=sim_params['axis-angle']['r0'])
        self.harmonic_angle.params['b-b-p-angle-far'] = dict(k=0, t0=sim_params['b-b-p-angle']['r0'])

        self.set_dihedral('backbone-dihedral-far', 0, sim_params['backbone-dihedral']['r0'])

        self.harmonic_angle.params['axis-angle-far-nick']  = dict(k=0, t0=sim_params['axis-angle']['r0'])
        self.harmonic_angle.params['b-b-p-angle-far-nick'] = dict(k=0, t0=sim_params['b-b-p-angle']['r0'])

        self.set_dihedral('backbone-dihedral-far-nick', 0, sim_params['backbone-dihedral']['r0'])

    def enable_far_potentials(self):
        '''
        Enable far potentials
        '''
        sim_params = self.sim_params

        self.harmonic_bond.params['b-b-far']       = dict(k=sim_params['b-b']['k'],
                                                          r0=sim_params['b-b']['r0'])
        self.harmonic_bond.params['p-p-rigid-far'] = dict(k=sim_params['p-p-rigid']['k'],
                                                          r0=sim_params['p-p-rigid']['r0'])
        self.harmonic_bond.params['p-p-soft-far']  = dict(k=sim_params['p-p-soft']['k'],
                                                          r0=sim_params['p-p-soft']['r0'])

        self.harmonic_angle.params['axis-angle-far']  = dict(k=sim_params['axis-angle']['k'],
                                                             t0=sim_params['axis-angle']['r0'])
        self.harmonic_angle.params['b-b-p-angle-far'] = dict(k=sim_params['b-b-p-angle']['k'],
                                                             t0=sim_params['b-b-p-angle']['r0'])

        self.set_dihedral('backbone-dihedral-far', sim_params['backbone-dihedral']['k'],
                          sim_params['backbone-dihedral']['r0'])

        self.harmonic_angle.params['axis-angle-far-nick']  = dict(k=sim_params['axis-angle-nick']['k'],
                                                                  t0=sim_params['axis-angle-nick']['r0'])
        self.harmonic_angle.params['b-b-p-angle-far-nick'] = dict(k=sim_params['b-b-p-angle-nick']['k'],
                                                                  t0=sim_params['b-b-p-angle-nick']['r0'])

        self.set_dihedral('backbone-dihedral-far-nick', sim_params['backbone-dihedral-nick']['k'],
                          sim_params['backbone-dihedral-nick']['r0'])

    def disable_harmonic_dihedrals(self):
        '''
        Disable harmonic dihedrals
        '''
        self.disable_force(self.dtable)

    def enable_harmonic_dihedrals(self):
        '''
        Enable harmonic dihedrals
        '''
        self.enable_force(self.dtable)

    def disable_near_backbone_dihedrals(self):
        '''
        Disable near-backbone dihedrals
        '''
        self.set_dihedral('backbone-dihedral-near', 0.0, self.sim_params['backbone-dihedral']['r0'])
        self.set_dihedral('backbone-dihedral-near-nick', 0.0, self.sim_params['backbone-dihedral-nick']['r0'])

    def enable_near_backbone_dihedrals(self):
        '''
        Disable near-backbone dihedrals
        '''
        self.set_dihedral('backbone-dihedral-near', self.sim_params['backbone-dihedral']['k'],
                          self.sim_params['backbone-dihedral']['r0'])
        self.set_dihedral('backbone-dihedral-near-nick', self.sim_params['backbone-dihedral-nick']['k'],
                          self.sim_params['backbone-dihedral-nick']['r0'])

    def crossover_filter(self, include_crossover=True, include_soft=True):
        '''
        Particle filter for the integration group
        '''
        if include_crossover:
            return hoomd.filter.All()

        # Crossover group
        self.cross_group   = hoomd.filter.Tags([int(tag) for tag in self.crossover_particles])

        # Get the non-crossover particle group
        self.nocross_group = hoomd.filter.SetDifference(hoomd.filter.All(), self.cross_group)

        if include_soft:
            return self.nocross_group

        # Soft group
        self.soft_group    = hoomd.filter.Tags([int(tag) for tag in self.soft_particles])

        # Get the non-crossover non-soft particle group
        return hoomd.filter.SetDifference(self.nocross_group, self.soft_group)

    def set_nvt_simulation_settings(self, time_step=0.0001, kT=1.0, include_crossover=True):

        self.mode_standard = self.standard_integrator(time_step)

        self.final_group = self.crossover_filter(include_crossover)

        # Set the integrator
        self.nvt[include_crossover] = md.methods.ConstantVolume(
            filter=self.final_group, thermostat=md.methods.thermostats.MTTK(kT=kT, tau=1.0))

    def set_langevin_simulation_settings(self, time_step=0.0001, kT=1.0, include_crossover=True,
                                         rand_seed=42):

        self.mode_standard = self.standard_integrator(time_step)
        self.simulation.seed = rand_seed

        self.final_group = self.crossover_filter(include_crossover)

        # Set the integrator
        langevin = md.methods.Langevin(filter=self.final_group, kT=kT)

        # HOOMD 2 dscale=1: gamma is equal to the particle diameter
        snapshot = self.get_snapshot()
        for typeid, particle_type in enumerate(snapshot.particles.types):
            diameters = snapshot.particles.diameter[snapshot.particles.typeid == typeid]
            if len(diameters) > 0:
                langevin.gamma[particle_type] = float(diameters[0])

        self.langevin[include_crossover] = langevin

    def set_nve_simulation_settings(self, time_step=0.001, include_crossover=True):

        self.mode_minimize_fire = md.minimize.FIRE(dt=time_step, force_tol=1e-2, angmom_tol=1e-1, energy_tol=1e-7,
                                                   integrate_rotational_dof=self.integrate_rotational_dof)

        self.final_group = self.crossover_filter(include_crossover, include_soft=False)

        # Set the integrator
        self.nve[include_crossover] = md.methods.ConstantVolume(filter=self.final_group)

    def folding_protocol_run_upto(self, nve_steps=0, nvt_steps=0, langevin_steps=0, include_crossover=True):
        '''
        Folding protocol run upto
        '''
        # 1. Use nve integrator
        if nve_steps > 0:
            self.num_steps += nve_steps

            self.activate_integrator(self.mode_minimize_fire, self.nve[include_crossover])
            self.run_upto(self.num_steps)

        # 2. Use nvt integrator
        if nvt_steps > 0:
            self.num_steps += nvt_steps

            self.activate_integrator(self.mode_standard, self.nvt[include_crossover])
            self.run_upto(self.num_steps)

        # 3. Use langevin integrator
        if langevin_steps > 0:
            self.num_steps += langevin_steps

            self.activate_integrator(self.mode_standard, self.langevin[include_crossover])
            self.run_upto(self.num_steps)

    def folding_protocol_run(self, nve_steps=0, nvt_steps=0, langevin_steps=0, include_crossover=True):
        '''
        Folding protocol run upto
        '''
        # 1. Use nve integrator
        if nve_steps > 0:
            self.num_steps += nve_steps

            self.activate_integrator(self.mode_minimize_fire, self.nve[include_crossover])
            self.run(self.num_steps)

        # 2. Use nvt integrator
        if nvt_steps > 0:
            self.activate_integrator(self.mode_standard, self.nvt[include_crossover])
            self.run(nvt_steps)

        # 3. Use langevin integrator
        if langevin_steps > 0:
            self.activate_integrator(self.mode_standard, self.langevin[include_crossover])
            self.run(langevin_steps)
