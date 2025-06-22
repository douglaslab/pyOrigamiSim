#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Date    : 2018-05-21 12:55:03
# @Author  : Your Name (you@example.org)
# @Link    : http://example.org
# @Version : $Id$

from re import S
import sys
import subprocess
import datetime
import os
import math
from tkinter import TRUE
import numpy as np
import gsd.hoomd
import hoomd
import itertools

from hoomd import data
from hoomd import md

import origamitools.misctools as misctools
import origamitools.mathtools as mathtools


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

        # Simulation device mode
        self.device_mode             = 'gpu'
        self.device                  = None
        self.simulation              = None

        # Integrator
        self.integrator              = None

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
        try:
            self.vmd_pipe = subprocess.Popen(["vmd",
                                              "-hoomd", self.init_xml_file,
                                              "-e", self.init_vmd_file,
                                              "&"])
            if self.vmd_pipe.returncode is None:
                print("Process is not terminated", file=sys.stderr)
            elif self.vmd_pipe.returncode < 0:
                print("Child was terminated by signal %d" % (-self.vmd_pipe.returncode), file=sys.stderr)
            else:
                print("Child returned %d" % (self.vmd_pipe.returncode), file=sys.stderr)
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
        os.environ['HOOMD_WALLTIME_STOP'] = "%f" % (current_seconds+wall_time*3600)

    def deprecated_make_init_xml(self, init_xml_file):
        '''
        Write xml init for VMD IMD connection
        '''
        # Set init xml file
        self.init_xml_file = init_xml_file

        # Write the init xml file
        self.xml = deprecated.dump.xml(group=hoomd.filter.All(), filename=init_xml_file, vis=True)

    def deprecated_set_imd(self, imd_port=10000, imd_rate=1000, imd_period=1, imd_pause=False):
        '''
        Set IMD connection for realtime VMD visualization
        '''
        # Save the port id
        self.imd_port = imd_port

        # Set imd connection
        self.imd = analyze.imd(port=imd_port, rate=imd_rate, period=imd_period, pause=imd_pause)

    def deprecated_enable_imd(self):
        '''
        Enable IMD analyzer
        '''
        self.imd.enable()

    def deprecated_disable_imd(self):
        '''
        Disable IMD analyzer
        '''
        self.imd.disable()

    def deprecated_set_logger(self, log_file=None, log_period=1000):
        '''
        Set log analyzer to store energies
        '''
        self.logger = analyze.log(filename=log_file, quantities=['potential_energy'], period=log_period)

    def deprecated_enable_logger(self):
        '''
        Enable logger
        '''
        self.logger.enable()

    def deprecated_disable_logger(self):
        '''
        Disable logger
        '''
        self.logger.disable()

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
        self.box_volume = self.simulation.state.get_snapshot().configuration.box.get_volume()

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

    def set_cuboid_box(self, L):
        '''
        Set cuboid box
        '''

        # Check the length of L
        if len(L) < 3:
            sys.exit('Requires 3 element array')

        new_box = data.boxdim(Lx=L[0], Ly=L[1], Lz=L[2])
        self.system.box = new_box

    def set_cube_box(self, L):
        '''
        Set cube box
        '''
        self.current_snapshot = self.simulation.state.get_snapshot()
        new_box = [L, L, L]
        self.current_snapshot.configuration.box = new_box
        self.simulation.state.set_snapshot(self.current_snapshot)
        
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
        self.current_snapshot = self.simulation.state.get_snapshot()
        self.current_particle_positions = np.array([position for position in self.current_snapshot.particles.position])

        # Get the maximum dimensions
        self.current_Lmax = (np.max(self.current_particle_positions, axis=0) -
                             np.min(self.current_particle_positions, axis=0))

        # Get the maximum value of current Lmax
        self.max_current_Lmax = np.max(self.current_Lmax)

    def set_particle_diameter(self):
        '''
        Set particle diameter
        '''
        # Fix diameters for visualization
        for i in range(0, self.snapshot.particles.N):
            self.snapshot.particles.diameter[i] = self.particle_diameters[i]

    def initialize_velocities(self, kT=1.0):
        '''
        Initialize particle velocities
        '''

        # Fix diameters for visualization
        for i in range(0, len(self.system.particles)):

            # Get particle masses
            mass = self.system.particles[i].mass
            vel_mean = np.sqrt(2.0*kT/(3*mass))
            vel_std  = np.sqrt(3.0*kT/mass)

            # Velocity direction
            vel_direction = 1.0
            if np.random.random() < 0.5:
                vel_direction = -1.0

            # Assign velocities
            self.system.particles[i].velocity = vel_direction*np.random.normal(vel_mean, vel_std, 3)

    def expand_box(self, scale=2.0):
        '''
        Expand box
        '''
        old_Lx = self.snapshot.configuration.box[0]
        old_Ly = self.snapshot.configuration.box[1]
        old_Lz = self.snapshot.configuration.box[2]

        new_box = [scale*old_Lx, scale*old_Ly, scale*old_Lz]
        self.snapshot.configuration.box = new_box

        misctools.color_print('New box dimensions are: %d-%d-%d nm' % (new_box[0], new_box[1], new_box[2]))

    def expand_simulation(self, scale=2.0):
        '''
        Expand the simulation by scale
        '''
        # 1. Expand particle positions
        for i in range(0, self.snapshot.particles.N):
            self.snapshot.particles.position[i] = np.array([scale, scale, 1])*np.array(self.snapshot.particles.position[i])

        # 2. Update box size
        self.expand_box(scale)

    def create_wall_group(self):
        '''
        Create wall group
        '''
        self.walls = []

    def add_sphere_wall(self, radius=60):
        '''
        Add sphere wall
        '''
        self.walls.append(hoomd.wall.Sphere(radius=radius, origin=(0, 0, 0)))

    def add_cube_wall(self, L):
        '''
        Add a cube wall
        '''
        self.walls.append(hoomd.wall.Plane(origin=(0.5*L, 0, 0), normal=(0, 0, 0), open=True))
        self.walls.append(hoomd.wall.Plane(origin=(-0.5*L, 0, 0), normal=(0, 0, 0), open=True))

        self.walls.append(hoomd.wall.Plane(origin=(0, 0.5*L, 0), normal=(0, 0, 0), open=True))
        self.walls.append(hoomd.wall.Plane(origin=(0, -0.5*L, 0), normal=(0, 0, 0), open=True))

        self.walls.append(hoomd.wall.Plane(origin=(0, 0, 0.5*L), normal=(0, 0, 0), open=True))
        self.walls.append(hoomd.wall.Plane(origin=(0, 0, -0.5*L), normal=(0, 0, 0), open=True))

    def add_cuboid_wall(self, Lx, Ly, Lz):
        '''
        Add a cuboid wall
        '''
        self.walls.append(hoomd.wall.Plane(origin=(0.5*Lx, 0, 0), normal=(0, 0, 0), open=True))
        self.walls.append(hoomd.wall.Plane(origin=(-0.5*Lx, 0, 0), normal=(0, 0, 0), open=True))

        self.walls.append(hoomd.wall.Plane(origin=(0, 0.5*Ly, 0), normal=(0, 0, 0), open=True))
        self.walls.append(hoomd.wall.Plane(origin=(0, -0.5*Ly, 0), normal=(0, 0, 0), open=True))

        self.walls.append(hoomd.wall.Plane(origin=(0, 0, 0.5*Lz), normal=(0, 0, 0), open=True))
        self.walls.append(hoomd.wall.Plane(origin=(0, 0, -0.5*Lz), normal=(0, 0, 0), open=True))

    def delete_sphere_wall(self):
        '''
        Delete the sphere wall
        '''
        self.walls.pop(0)

    def set_sphere_wall(self, radius):
        '''
        Create a lj sphere wall
        '''
        self.walls[0].radius = radius

    def set_wall_potential(self, r_cut=10, sigma=3.0, epsilon=1.0):
        '''
        Set wall potential
        '''

        self.wall_force_gauss= hoomd.md.external.wall.Gaussian(walls=self.walls)
        self.wall_force_gauss.params[self.particle_types] = {
            "epsilon": 1.0,
            "sigma": 3.0,
            "r_cut": r_cut,
        }

    def update_wall_potential(self, sigma=3.0, epsilon=1.0):
        '''
        Set wall potential
        '''

        self.wall_force_gauss.force_coeff.set(self.particle_types, epsilon=1.0, sigma=3.0)

    def disable_wall_potential(self):
        '''
        Disable wall potential
        '''
        self.wall_force_gauss.disable()

    def set_distance_constraints(self):
        '''
        Create distance constraint potential
        '''
        self.distance_constraints = md.constrain.distance()
        self.distance_constraints.set_params(rel_tol=0.0001)

    def enable_distance_constraints(self):
        self.distance_constraints.enable()

    def disable_distance_constraints(self):
        self.distance_constraints.disable()

    def read_distances(self):
        '''
        Read distances for the bonds
        '''
        # Initialize bond sdistances
        self.bond_distances = {}

        for i in range(len(self.simulation.state.get_snapshot().bonds.group)):
            particle_id_a = self.simulation.state.get_snapshot().bonds.group[i][0]
            particle_id_b = self.simulation.state.get_snapshot().bonds.group[i][1]
            bond_type     = self.simulation.state.get_snapshot().bonds.typeid[i]
            

            # Initialize the distance list for the bond type if necessary
            if bond_type not in self.bond_distances:
                self.bond_distances[bond_type] = {}

            # Get particle positions and measure the distance
            particle_pos_a = self.simulation.state.get_snapshot().particles.position[particle_id_a]
            particle_pos_b = self.simulation.state.get_snapshot().particles.position[particle_id_b]

            distance_a_b = mathtools.eular_distance(particle_pos_a, particle_pos_b)

            # Add distance to list
            self.bond_distances[bond_type][(particle_id_a, particle_id_b)] = distance_a_b

    def read_distance(self, particle_id_a, particle_id_b):
        '''
        Get the distance between two particles
        '''
        if(particle_id_a < len(self.system_particles) and
           particle_id_b < len(self.system_particles)):

            particle_pos_a = self.system.particles[particle_id_a].position
            particle_pos_b = self.system.particles[particle_id_b].position

            distance_a_b = mathtools.eular_distance(particle_pos_a, particle_pos_b)

            return distance_a_b
        else:
            return None

    def center_particles(self):
        '''
        Center the particles
        '''
        self.current_snapshot = self.simulation.state.get_snapshot()
        self.current_particle_positions = np.array([position for position in self.current_snapshot.particles.position])
        self.current_center_mass        = np.mean(self.current_particle_positions, axis=0)

        # Update particle positions
        for i in range(len(self.current_snapshot.particles.position)):
            self.current_snapshot.particles.position[i] = self.current_snapshot.particles.position[i] - self.current_center_mass

        # Get the maximum dimensions
        self.current_Lmax = (np.max(self.current_particle_positions, axis=0) -
                             np.min(self.current_particle_positions, axis=0))

        self.simulation.state.set_snapshot(self.current_snapshot)

    def make_init_gsd(self, init_filename):
        '''
        Make init gsd file
        '''

        with gsd.hoomd.open(name=init_filename, mode="x") as f:
            f.append(self.snapshot)
            f.close()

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

    def save_backup_gsd(self, step_number):
        '''
        Save backup gsd
        '''
        if os.path.isfile(self.movie_filename):
            # Read movie trajectories
            movie_trajectories = gsd.hoomd.open(self.movie_filename, mode='rb')

            # Open backup file for write
            if os.path.isfile(self.backup_filename):
                backup_trajectories = gsd.hoomd.open(self.backup_filename, mode='rb+')
            else:
                backup_trajectories = gsd.hoomd.open(self.backup_filename, mode='wb')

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

        new_box = data.boxdim(Lx=new_Lx, Ly=new_Ly, Lz=new_Lz)
        self.system.box = new_box

        misctools.color_print('Box dimensions are: %d-%d-%d nm' % (new_Lx, new_Ly, new_Lz))

    def deprecated_initialize_relax_md(self, gpu_id=0, force_cpu=False, verbose_level=10, verbose_output=None):
        '''
        Initialize relaxation protocol
        '''
        # CPU/GPU Mode
        sim_mode = "--mode=gpu --gpu=%d" % (gpu_id)
        if force_cpu:
            sim_mode = "--mode=cpu"

        # Verbose level
        sim_verbose = "--notice-level=%d" % (verbose_level)

        # Verbose output
        sim_message = ""
        if verbose_level == 0:
            sim_verbose = "--notice-level=%d" % (1)
            sim_message = "--msg-file=%s" % (verbose_output)

        # Final parameter list
        sim_init = sim_mode + ' ' + sim_verbose + ' ' + sim_message + ' ' + '--gpu_error_checking'
        context.initialize(sim_init)
    
    def initialize_relax_md(self, gpu_id=0, force_cpu=False, verbose_level=10, verbose_output=None):
        '''
        Updated device initialization
        '''
        # CPU/GPU Mode
        if force_cpu:
            self.device = hoomd.device.CPU(notice_level=verbose_level, message_filename=verbose_output)
        else:
            self.device = hoomd.device.GPU(gpu_id=gpu_id, notice_level=4, message_filename=verbose_output)
        
        self.simulation = hoomd.Simulation(device=self.device)
    
    def initialize_integrator(self, time_step=0.001):
        '''
        Initialize integrator
        '''
        self.integrator = md.Integrator(dt=time_step)

    def deprecated_reinitialize_relax_md(self):
        '''
        Reinitialize relaxation protocol
        '''
        context.initialize()

    def deprecated_set_new_simulation_context(self):
        '''
        Set new simulation context
        '''
        context.SimulationContext()

    def take_snapshot(self):
        '''
        Take system synapshot and save it to initial configuration file
        '''

        # Store the previous snapshot
        self.previous_snapshot = self.final_snapshot

        # Take the new snapshot
        self.final_snapshot = self.system.get_snapshot()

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

    def create_harmonic_bonds(self):
        '''
        Create harmonic bonds
        '''
        self.snapshot.bonds.N = len(self.harmonic_bonds.items()) + len(self.dummy_bonds.items()) + len(self.special_harmonic_bonds.items())

        # Harmonic bonds
        for i, (particle_ids, bond_type) in enumerate(self.harmonic_bonds.items()):
            particle_id_1, particle_id_2 = particle_ids

            self.snapshot.bonds.group[i]  = [particle_id_1, particle_id_2]
            self.snapshot.bonds.typeid[i] = self.bond_types_to_id[bond_type]
        
        N_counter = len(self.harmonic_bonds.items())
        
        # Dummy bonds
        for i, (particle_ids, bond_type) in enumerate(self.dummy_bonds.items()):
            particle_id_1, particle_id_2 = particle_ids

            self.snapshot.bonds.group[i+N_counter]  = [particle_id_1, particle_id_2]
            self.snapshot.bonds.typeid[i+N_counter] = self.bond_types_to_id[bond_type]
        
        N_counter += len(self.dummy_bonds.items())
        #Special harmonic bonds
        for i, (particle_ids, bond_type) in enumerate(self.special_harmonic_bonds.items()):
            particle_id_1, particle_id_2 = particle_ids
            
            self.snapshot.bonds.group[i+N_counter]  = [particle_id_1, particle_id_2]
            self.snapshot.bonds.typeid[i+N_counter] = self.bond_types_to_id[bond_type]

    def create_harmonic_angles(self):
        '''
        Create harmonic angles
        '''

        # Nucleotide number offset
        for particle_ids, bond_type in self.harmonic_angles.items():
            particle_id_1, particle_id_2, particle_id_3 = particle_ids
            self.system.angles.add(bond_type, particle_id_1, particle_id_2, particle_id_3)

    def create_harmonic_dihedrals(self):
        '''
        #Create harmonic angles
        '''

        # Nucleotide number offset
        for particle_ids, bond_type in self.harmonic_dihedrals.items():
            particle_id_1, particle_id_2, particle_id_3, particle_id_4 = particle_ids
            self.system.dihedrals.add(bond_type, particle_id_1, particle_id_2, particle_id_3, particle_id_4)

    def run(self, num_steps=1e5):
        limit_steps  = int(num_steps/10)

        run(num_steps, limit_multiple=limit_steps, callback_period=int(self.gsd_dump_period),
            callback=self.save_backup_gsd)

    def run_upto(self, num_steps=1e5):
        limit_steps  = int(num_steps/10)

        run_upto(num_steps, limit_multiple=limit_steps, callback_period=int(self.gsd_dump_period),
                 callback=self.save_backup_gsd)

    def read_gsd(self):
        '''
        Read gsd file
        '''
        self.trajectory     = gsd.hoomd.open(self.gsd_filename, 'rb')
        self.final_snapshot = self.trajectory[-1]

    def deprecated_folding_protocol_run_upto(self, nve_steps=0, nvt_steps=0, langevin_steps=0):
        '''
        Folding protocol run upto
        '''
        # 1. Use nve integrator
        if nve_steps > 0:
            self.num_steps += nve_steps

            self.nve.enable()
            self.run_upto(self.num_steps)
            self.nve.disable()

        # 2. Use nvt integrator
        if nvt_steps > 0:
            self.num_steps += nvt_steps

            self.nvt.enable()
            self.run_upto(self.num_steps)
            self.nvt.disable()

        # 3. Use langevin integrator
        if langevin_steps > 0:
            self.num_steps += langevin_steps

            self.langevin.enable()
            self.run_upto(self.num_steps)
            self.langevin.disable()

    def folding_protocol_run(self, nve_steps=0, nvt_steps=0, langevin_steps=0):
        '''
        Folding protocol run
        '''
        # 1. Use nve integrator
        if nve_steps:
            self.nve.enable()
            self.simulation.run(nve_steps)
            self.nve.disable()

        # 2. Use nvt integrator
        if nvt_steps:
            self.nvt.enable()
            self.simulation.run(nvt_steps)
            self.nvt.disable()

        # 3. Use langevin integrator
        if langevin_steps:

            self.langevin.enable()
            self.simulation.run(langevin_steps)
            self.langevin.disable()

    def deprecated_create_dummy_bonds(self):
        '''
        Create dummy bonds
        '''
        

    def create_special_pair_bonds(self):
        '''
        Create special pair bonds
        '''
        # Nucleotide number offset

        self.snapshot.pairs.N = len(self.special_pair_bonds.items())

        for i, (particle_ids, bond_type) in enumerate(self.special_pair_bonds.items()):

            particle_id_1, particle_id_2 = particle_ids
            self.snapshot.pairs.group[i]  = [particle_id_1, particle_id_2]
            self.snapshot.pairs.typeid[i] = self.pair_types_to_id[bond_type]

    def deprecated_create_special_harmonic_bonds(self):
        '''
        Create dummy bonds
        '''
        # Nucleotide number offset
        for particle_ids, bond_type in self.special_harmonic_bonds.items():
            particle_id_1, particle_id_2 = particle_ids
            self.system.bonds.add(bond_type, particle_id_1, particle_id_2)

    def dump_settings(self, save_period=int(1e4), overwrite_movie=False):
        '''
        Dump settings
        '''
        # Save dump period
        self.gsd_dump_period = save_period

        # Restart dump
        self.restart_dump = hoomd.write.GSD(filename=self.restart_filename,
                                     trigger=hoomd.trigger.Periodic(save_period),
                                     filter=hoomd.filter.All(),
                                     truncate=True)
        if overwrite_movie:
            write_mode = 'wb'
        else:
            write_mode = 'ab'

        # Movie dump
        self.movie_dump   = hoomd.write.GSD(filename=self.movie_filename,
                                     trigger=hoomd.trigger.Periodic(save_period),
                                     filter=hoomd.filter.All(),
                                     mode=write_mode)

    def set_nvt_simulation_settings(self, time_step=0.0001, kT=1.0):

        self.mode_standard = md.integrate.mode_standard(dt=time_step, aniso=None)

        # Get all particles
        if self.nvt is None:
            self.nvt = md.integrate.nvt(group=hoomd.filter.All(), kT=kT, tau=1.0)

        self.nvt.disable()

    def set_langevin_simulation_settings(self, time_step=0.0001, kT=1.0, rand_seed=42):

        self.mode_standard = md.integrate.mode_standard(dt=time_step, aniso=None)

        # Get all the particles
        if self.langevin is None:
            self.langevin = md.integrate.langevin(group=hoomd.filter.All(), kT=kT, seed=rand_seed)

        self.langevin.disable()

    def set_nve_simulation_settings(self, time_step=0.001):
        self.mode_minimize_fire = md.integrate.mode_minimize_fire(dt=time_step, aniso=None, ftol=1e-1, Etol=1e-6)

        # Set the integrator
        if self.nve is None:
            self.nve = md.integrate.nve(group=hoomd.filter.All())


class RigidBodySimulation(Simulation):
    '''
    Rigid body simulation class for Cadnano designs
    '''

    def __init__(self):
        # Initialize the parent simulation class
        super().__init__()

        # Keep the default simulation parameters
        self.sim_params = {'interbody': {'k': 100, 'r0': 0.68},
                           'p-b': {'k': 1000, 'r0': 1.000},

                           'rb-rb-harmonic': {'k': 100, 'r0': 50},
                           'rb-ss-harmonic': {'k': 100, 'r0': 50},
                           'ss-ss-harmonic': {'k': 100, 'r0': 50},

                           'dummy-rb': {'k': 100, 'r0': 50},
                           'dummy-ss': {'k': 100, 'r0': 50},

                           'rb-rb-pair': {'k': 100, 'r0': 50},
                           'rb-ss-pair': {'k': 100, 'r0': 50},
                           'ss-ss-pair': {'k': 100, 'r0': 50},

                           'lj-b-b': {'k': 1.0, 'r0': 0.0},
                           'lj-p-p': {'k': 1.0, 'r0': 1.0},
                           'lj-p-b': {'k': 1.0, 'r0': 1.0}}
        
        self.bond_types_to_id = {'interbody': 0,
                                 'p-b': 1,
                                 'rb-rb-harmonic': 2,
                                 'rb-ss-harmonic': 3,
                                 'ss-ss-harmonic': 4,
                                 'dummy-rb': 5,
                                 'dummy-ss': 6}
        
        self.pair_types_to_id = {'rb-rb-pair': 0,
                                 'rb-ss-pair': 1,
                                 'ss-ss-pair': 2}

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
        message = err.args[0]
        if message == 'Error computing cell list':
            misctools.color_print('RB LJ box size is too small. Increase RB lj box size (e.g. -rbljs 2.0)')
        elif message == 'CUDA Error':
            misctools.color_print('RB LJ box size is too big. Decrease RB lj box size (e.g. -rbljs 1.1)')
        elif message == 'scan failed to get memory buffer':
            misctools.color_print('Hoomd is built against CUDA version 9.x.' +
                                  ' In order not to see this error, compile hoomd againds CUDA version 8.0')

    def minimize(self, time_step=0.001, nve_steps=1e6, rmsd_tol=1.0):
        '''
        Minimization routine
        '''
        # Simulation times
        simulation_times = self.partition_simulation_times(nve_steps, self.unit_steps)

        try:
            for chunk_steps in simulation_times:
                # Check if the minimization has converged
                if self.mode_minimize_fire.converged or self.rmsd <= rmsd_tol:
                    misctools.color_print('RB STEP: MINIMIZE CONVERGED')

                    # Reset rmsd
                    self.rmsd = mathtools.INFINITY

                    break

                self.simulation.run(chunk_steps)

                # Calculate RMSD
                self.take_snapshot()

                self.calculate_rmsd()
                
                # Print RMSD
                if self.rmsd:
                    misctools.color_print('MINIMIZE RMSD: %.2f nm' % (self.rmsd), background_color='on_blue')

                # Get energy
                potential_energy = self.mode_minimize_fire.energy
                misctools.color_print('TOTAL ENERGY: %e' % (potential_energy))

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)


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

    def update_sim_parameters(self, parameters):
        '''
        Update sim parameters from parameters dictionary
        '''

        # Read the parameters into dictionary
        self.read_sim_parameters(parameters)

        # Update the all simulation parameters
        self.params_to_harmonic_bonds()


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

        # 2. Set the minimizer
        self.set_nve_simulation_settings(time_step=0.0001)

        self.mode_minimize_fire.forces = [self.harmonic_bond, self.special_lj, self.wall_force_gauss]

        self.minimize(time_step=0.0001, nve_steps=simulation_steps)

        # 3. Reset minimizer
        self.mode_minimize_fire.reset()

        # Step2. Turn off special harmonic bonds and switch to special pair bonds
        misctools.color_print('STEP 2: RB EXPAND TO SPHERE')
        self.update_harmonic_bonds(soft_spring_constant=100.0)

        self.set_special_harmonic_bonds(bond_name='rb-rb-harmonic', spring_constant=0.0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='rb-ss-harmonic', spring_constant=0.0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='ss-ss-harmonic', spring_constant=0.0, r0_constant=0)

        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=100.0, r0_constant=sphere_maximum_radius)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=100.0, r0_constant=sphere_maximum_radius)

        self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=sphere_nn_distance, epsilon=0.1)

        self.mode_minimize_fire.forces = [self.harmonic_bond, self.special_lj, self.wall_force_gauss]
        self.minimize(time_step=0.0001, nve_steps=simulation_steps)
        
        # 3. Reset minimizer
        self.mode_minimize_fire.reset()

        # Step3. Continue expansion making the special lj bonds as stiff as the dummy bonds
        misctools.color_print('STEP 3: MAKE SPHERE RIGID')
        self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=1.5*sphere_nn_distance, epsilon=100)
        self.update_special_pair_bonds(pair_name='rb-ss-pair', sigma=0, epsilon=0)
        self.update_special_pair_bonds(pair_name='rb-ss-pair', sigma=0, epsilon=0)

        self.mode_minimize_fire.forces = [self.harmonic_bond, self.special_lj, self.wall_force_gauss]
        self.minimize(time_step=0.0001, nve_steps=simulation_steps)

        self.mode_minimize_fire.reset()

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

            self.mode_minimize_fire.forces = [self.harmonic_bond, self.special_lj, self.wall_force_gauss]
            self.minimize(time_step=0.0001, nve_steps=simulation_steps)
            self.mode_minimize_fire.reset()

            # Update the sphere wall
            self.set_sphere_wall(radius=1.2*optim_radius)
        
        # Delete sphere wall
        self.delete_sphere_wall()

        # Turn off special pair bonds
        self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=0.0, epsilon=0.0)

        # Turn off special bonds
        self.mode_minimize_fire.forces = [self.harmonic_bond, self.wall_force_gauss]

        # Turn off dummy bonds
        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=0.0, r0_constant=0)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=0.0, r0_constant=0)

        # Center particles
        self.center_particles()

        # Change box dimensions
        self.determine_dimensions()

        # Get max dimension
        max_dimension = self.get_max_dimension()

        self.set_cube_box(1.5*max_dimension+buffer_distance)

        # Add cube wall
        self.add_cube_wall(1.5*max_dimension)

        # Assign the walls to the wall force
        self.wall_force_gauss.walls = self.walls

        # Update harmonic spring potentials
        self.update_harmonic_bonds(rigid_spring_constant=1000.0, soft_spring_constant=100.0)
        
        # Set error handling for CUDA memory and particle escaping box
        try:
            # 1. Set gaussian potentials
            
            misctools.color_print('RB GAUSS POTENTIALS ON')

            misctools.color_print('GAUSS EPSILON: %.1f' % (1.0))
            self.set_gauss_potentials(sigma=10, epsilon=1.0)
            self.mode_minimize_fire.forces = [self.harmonic_bond, self.gauss_potential]
            self.minimize(time_step=0.001, nve_steps=simulation_steps)

            self.mode_minimize_fire.reset()

            misctools.color_print('GAUSS EPSILON: %.1f' % (10.0))
            self.update_gauss_potentials(sigma=10, epsilon=10.0)
            self.mode_minimize_fire.forces = [self.harmonic_bond, self.gauss_potential]
            self.minimize(time_step=0.001, nve_steps=simulation_steps)

            self.mode_minimize_fire.reset()

            misctools.color_print('GAUSS EPSILON: %.1f' % (100.0))
            self.update_gauss_potentials(sigma=10, epsilon=100.0)
            self.mode_minimize_fire.forces = [self.harmonic_bond, self.gauss_potential]
            self.minimize(time_step=0.001, nve_steps=simulation_steps)

            self.mode_minimize_fire.reset()
            
            # RB final steps
            if self.skip_rb_final is False:
                # 2. Turn lj potentials on
                misctools.color_print('RB LJ POTENTIALS ON')

                self.set_lj_potentials()

                misctools.color_print('LJ EPSILON: %.1f' % (1.0))
                self.update_lj_potentials(epsilon=1.0)
                self.mode_minimize_fire.forces = [self.harmonic_bond, self.lj_potential]
                self.minimize(time_step=0.0001, nve_steps=simulation_steps, rmsd_tol=0.1)
                self.mode_minimize_fire.reset()

                misctools.color_print('ALL POTENTIALS ON')
                # 3. Update potential parameters from dictionary
                self.params_to_lj_potentials()
                self.params_to_harmonic_bonds()

                self.mode_minimize_fire.forces = [self.harmonic_bond, self.lj_potential]
                self.minimize(time_step=0.0001, nve_steps=simulation_steps, rmsd_tol=0.1)
                self.mode_minimize_fire.reset()

                # Finally go for a longer run
                misctools.color_print('RB FINAL LONG STEP')
            
                # 5. Do a final run
                #self.set_langevin_simulation_settings(time_step=0.0001)
                #self.simulation.run(final_steps) 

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
        distance_list = [self.bond_distances[self.bond_types_to_id['interbody']][key] for key in self.bond_distances[self.bond_types_to_id['interbody']]]
        self.min_interbody_distance = min(distance_list)
        self.max_interbody_distance = max(distance_list)

    def init_from_gsd(self, init_file, restart_file):
        '''
        Init from gsd file
        '''

        # Init system from gsd
        self.system = self.simulation.create_state_from_gsd(filename=init_file, restart=restart_file)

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
        self.snapshot.particles.N = self.num_particles
        self.snapshot.particles.types = self.particle_types
        self.snapshot.configuration.box = [self.expansion_factor*self.Lx, self.expansion_factor*self.Ly, self.expansion_factor*self.Lz, 0, 0, 0]
        self.snapshot.bonds.types = ['interbody', 'p-b', 
                                     'rb-rb-harmonic', 'rb-ss-harmonic', 'ss-ss-harmonic',
                                     'dummy-rb', 'dummy-ss']

        self.snapshot.pairs.types = ['rb-rb-pair', 'rb-ss-pair', 'ss-ss-pair']
        self.snapshot.angles.types = []
        self.snapshot.dihedrals.types = []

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


    def initialize_system(self):
        '''
        Initialize system
        '''
        # Read the snapshot
        self.simulation.state.set_snapshot(self.snapshot)

        # Get current state
        self.system = self.simulation.state

    def assign_soft_bodies(self):
        '''
        Assign the soft bodies from origami design
        '''
        self.soft_bodies = self.origami.central_ssDNA_nucleotides

    def create_rigid_bodies(self):

        # Create rigid particles
        self.rigid = md.constrain.Rigid()

        for rigid_body in self.rigid_bodies:

            # Get rigid body type
            rigid_body_type = rigid_body.sim_rigid_body_type

            # Subtract rigid body center of mass from every particle position
            particle_positions = [particle_position-rigid_body.center_mass
                                  for particle_position in rigid_body.sim_particle_positions]


            # Set rigid body parameters
            self.rigid.body[rigid_body_type] = {
                "constituent_types": rigid_body.sim_particle_types,
                "positions": particle_positions,
                "orientations": rigid_body.sim_particle_orientations
            }

        # Read the snapshot
        self.simulation.create_state_from_snapshot(self.snapshot)

        # Get current state
        self.system = self.simulation.state

        # Create rigid bodies
        self.rigid.create_bodies(self.system)
        
        # Update snapshot
        self.snapshot = self.system.get_snapshot()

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
        self.harmonic_bond.params[bond_name] = dict(k=spring_constant, r0=r0_constant)

    def set_special_pair_bonds(self, epsilon=1.0, sigma=50.0):
        '''
        Create special bonds
        '''
        self.special_lj_sigma   = sigma
        self.special_lj_epsilon = epsilon
        self.special_lj         = md.special_pair.LJ()
        self.special_lj.params['rb-rb-pair'] = dict(sigma=sigma, epsilon=epsilon)
        self.special_lj.params['rb-ss-pair'] = dict(sigma=sigma, epsilon=epsilon)
        self.special_lj.params['ss-ss-pair'] = dict(sigma=sigma, epsilon=epsilon)

        self.special_lj.r_cut['rb-rb-pair'] = sigma
        self.special_lj.r_cut['rb-ss-pair'] = sigma
        self.special_lj.r_cut['ss-ss-pair'] = sigma

    def update_special_pair_bonds(self, pair_name='rb-rb-pair', epsilon=1.0, sigma=50.0):
        '''
        Set dummy harmonic bonds
        '''
        self.special_lj_sigma   = sigma
        self.special_lj_epsilon = epsilon
        self.special_lj.params[pair_name]['sigma'] = sigma
        self.special_lj.params[pair_name]['epsilon'] = epsilon
        self.special_lj.r_cut[pair_name] = sigma

    
    def set_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=100.0):
        '''
        Set harmonic bonds
        '''
        self.harmonic_bond                 = md.bond.Harmonic()
        self.harmonic_bond.params['interbody'] = dict(k=soft_spring_constant, r0=0.68)
        self.harmonic_bond.params['p-b']       = dict(k=rigid_spring_constant, r0=1.0)

    def params_to_harmonic_bonds(self):
        '''
        Update harmonic bond parameters from the sim params dictionary
        '''
        self.harmonic_bond.params['interbody'] = dict(k=self.sim_params['interbody']['k'], r0=self.sim_params['interbody']['r0'])
        self.harmonic_bond.params['p-b']       = dict(k=self.sim_params['p-b']['k'], r0=self.sim_params['p-b']['r0'])

    def update_harmonic_bond(self, bond_name, spring_constant=None, spring_distance=None):
        '''
        Update single harmonic bond
        '''
        if spring_constant is not None:
            self.harmonic_bond.params[bond_name]['k'] = spring_constant

        if spring_distance is not None:
            self.harmonic_bond.params[bond_name]['r0'] = spring_distance

    def update_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=100.0):
        '''
        Update harmonic bonds
        '''
        self.harmonic_bond.params['interbody']['k'] = soft_spring_constant
        self.harmonic_bond.params['p-b']['k']       = rigid_spring_constant

    def set_lj_potentials(self, sigma=1.0, epsilon=1.0):
        '''
        Set LJ potentials - For the hardwall, sigma is equivalent to diameter of the particle
        '''

        # Get partcile density
        particle_density = self.get_particle_density()

        misctools.color_print('Particle density is %.2f' % (particle_density))

        # Set neighbor list
        if particle_density > self.density_cutoff:
            self.nl_lj = md.nlist.Stencil(buffer=0.0, exclusions=["body"])
        else:
            self.nl_lj = md.nlist.Tree(buffer=0.0, exclusions=["body"])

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
        self.lj_potential = md.pair.LJ(default_r_cut=max_sigma*2.0**(1.0/6), nlist=self.nl_lj, mode='shift')

        combinations = list(itertools.product(self.particle_types, self.particle_types))
        
        for combination in combinations:
            self.lj_potential.params[combination] = dict(epsilon=0, sigma=max_sigma)
            self.lj_potential.r_cut[combination] = 0

        # Make other interactions off
        self.lj_potential.params[('phosphate', 'phosphate')] = dict(epsilon=self.lj_epsilon['p-p'], sigma=self.lj_sigma['p-p'])
        self.lj_potential.r_cut[('phosphate', 'phosphate')] = self.lj_sigma['p-p']*2.0**(1.0/6)
        self.lj_potential.params[('base', 'phosphate')] = dict(epsilon=self.lj_epsilon['p-b'], sigma=self.lj_sigma['p-b'])
        self.lj_potential.r_cut[('base', 'phosphate')] = self.lj_sigma['p-b']*2.0**(1.0/6)


    def update_lj_potentials(self, sigma=1.0, epsilon=1.0):
        '''
        Update LJ potentials - For the hardwall, sigma is equivalent to diameter of the particle
        '''

        self.lj_potential.params[('phosphate', 'phosphate')] = dict(epsilon=self.lj_epsilon['p-p'], sigma=self.lj_sigma['p-p'])
        self.lj_potential.r_cut[('phosphate', 'phosphate')] = self.lj_sigma['p-p']*2.0**(1.0/6)
        self.lj_potential.params[('base', 'phosphate')] = dict(epsilon=self.lj_epsilon['p-b'], sigma=self.lj_sigma['p-b'])
        self.lj_potential.r_cut[('base', 'phosphate')] = self.lj_sigma['p-b']*2.0**(1.0/6)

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

        self.lj_potential.params[('phosphate', 'phosphate')] = dict(epsilon=self.lj_epsilon['p-p'], sigma=self.lj_sigma['p-p'])
        self.lj_potential.r_cut[('phosphate', 'phosphate')] = self.lj_sigma['p-p']*2.0**(1.0/6)
        self.lj_potential.params[('base', 'phosphate')] = dict(epsilon=self.lj_epsilon['p-b'], sigma=self.lj_sigma['p-b'])
        self.lj_potential.r_cut[('base', 'phosphate')] = self.lj_sigma['p-b']*2.0**(1.0/6)

    def set_gauss_potentials(self, sigma=3.0, epsilon=10.0):

        # Get partcile density
        particle_density = self.get_particle_density()

        misctools.color_print('Particle density is %.2f' % (particle_density))

        # Set neighbor list
        if particle_density > self.density_cutoff:
            self.nl_gauss = md.nlist.Stencil(buffer=0.0, exclusions=["body"])
        else:
            self.nl_gauss = md.nlist.Tree(buffer=0.0, exclusions=["body"])
        

        # Save sigma value
        self.gauss_sigma   = sigma
        self.gauss_epsilon = epsilon

        # Prepare LJ potential
        self.gauss_potential = md.pair.Gaussian(default_r_cut=0, nlist=self.nl_gauss)

        # Make other interactions off
        combinations = list(itertools.product(self.particle_types, self.particle_types))
        
        for combination in combinations:
            self.gauss_potential.params[combination] = dict(epsilon=0, sigma=sigma)
            self.gauss_potential.r_cut[combination] = 0
        
        self.gauss_potential.params[('phosphate', 'phosphate')] = dict(epsilon=epsilon, sigma=sigma)
        self.gauss_potential.r_cut[('phosphate', 'phosphate')] = 3.0*sigma
        self.gauss_potential.params[('phosphate', 'base')] = dict(epsilon=epsilon, sigma=sigma)
        self.gauss_potential.r_cut[('phosphate', 'base')] = 3.0*sigma

    def update_gauss_potentials(self, sigma=3.0, epsilon=1000.0):
        '''
        Update gauss potentials
        '''
        self.gauss_potential.params[('phosphate', 'phosphate')] = dict(epsilon=epsilon, sigma=sigma)
        self.gauss_potential.r_cut[('phosphate', 'phosphate')] = 3.0*sigma
        self.gauss_potential.params[('phosphate', 'base')] = dict(epsilon=epsilon, sigma=sigma)
        self.gauss_potential.r_cut[('phosphate', 'base')] = 3.0*sigma

    def disable_gauss_potentials(self):
        '''
        Disable gauss potential
        '''
        self.gauss_potential.disable()

    def disable_lj_potentials(self):
        '''
        Disable lj potentials
        '''
        self.lj_potential.disable()

    def set_nvt_simulation_settings(self, time_step=0.0001, kT=1.0):

        self.mode_standard = md.integrate.mode_standard(dt=time_step, aniso=None)

        # Get the first rigid body
        self.dummy_particle = hoomd.filter.Type(['dummy'])

        # Get all the rigid body centers
        self.rigid          = hoomd.filter.Rigid(flags=("center",))

        # Get the non-rigid particle group
        self.non_rigid      = hoomd.filter.SetDifference(hoomd.filter.Rigid(flags=('free',)), self.dummy_particle)

        self.combined_group = hoomd.filter.Union(self.rigid, self.non_rigid)

        if self.nvt is None:
            self.nvt = md.integrate.nvt(group=self.combined_group, kT=kT, tau=1.0)

        self.nvt.disable()

    def set_langevin_simulation_settings(self, time_step=0.0001, kT=1.0, rand_seed=42):

        self.mode_minimize_fire = hoomd.md.Integrator(dt=time_step, integrate_rotational_dof=True, rigid=self.rigid)

        # Get the first rigid body
        self.dummy_particle = hoomd.filter.Type(['dummy'])

        # Get all the rigid body centers
        self.rigid_filter   = hoomd.filter.Rigid(flags=("center",))

        # Get the non-rigid particle group
        self.non_rigid      = hoomd.filter.SetDifference(hoomd.filter.Rigid(flags=('free',)), self.dummy_particle)

        self.combined_group = hoomd.filter.Union(self.rigid_filter, self.non_rigid)

        self.mode_minimize_fire.methods = [hoomd.md.methods.Langevin(filter=self.combined_group, kT=kT, seed=rand_seed)]

        #self.simulation.operations.integrator = self.mode_standard

    def set_nve_simulation_settings(self, time_step=0.0001, kT=1.0, rand_seed=42):

        self.mode_minimize_fire = md.minimize.FIRE(dt=time_step, force_tol=1e-2, angmom_tol=1e-2, energy_tol=1e-7,
                                                    forces=[self.harmonic_bond, self.special_lj, self.wall_force_gauss],
                                                    rigid=self.rigid,
                                                    integrate_rotational_dof=True)
  
        # Get the first rigid body
        self.dummy_particle = hoomd.filter.Type(["dummy"])

        # Get all the rigid body centers
        self.rigid_filter   = hoomd.filter.Rigid(flags=("center","free"))

        # Get the non-rigid particle group
        self.combined_group = hoomd.filter.SetDifference(self.rigid_filter, self.dummy_particle)

        self.mode_minimize_fire.methods = [md.methods.ConstantVolume(filter=self.combined_group)]

        self.simulation.operations.integrator = self.mode_minimize_fire

        gsd_writer = hoomd.write.GSD(
            filename="molecular_trajectory.gsd", trigger=hoomd.trigger.Periodic(100), mode="wb"
        )
        self.simulation.operations.writers.append(gsd_writer)

