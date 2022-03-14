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
import numpy as np
import gsd.hoomd

from hoomd import dump, context, data, group, init, run, run_upto, analyze, deprecated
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

    def make_init_xml(self, init_xml_file):
        '''
        Write xml init for VMD IMD connection
        '''
        # Set init xml file
        self.init_xml_file = init_xml_file

        # Write the init xml file
        self.xml = deprecated.dump.xml(group=group.all(), filename=init_xml_file, vis=True)

    def set_imd(self, imd_port=10000, imd_rate=1000, imd_period=1, imd_pause=False):
        '''
        Set IMD connection for realtime VMD visualization
        '''
        # Save the port id
        self.imd_port = imd_port

        # Set imd connection
        self.imd = analyze.imd(port=imd_port, rate=imd_rate, period=imd_period, pause=imd_pause)

    def enable_imd(self):
        '''
        Enable IMD analyzer
        '''
        self.imd.enable()

    def disable_imd(self):
        '''
        Disable IMD analyzer
        '''
        self.imd.disable()

    def set_logger(self, log_file=None, log_period=1000):
        '''
        Set log analyzer to store energies
        '''
        self.logger = analyze.log(filename=log_file, quantities=['potential_energy'], period=log_period)

    def enable_logger(self):
        '''
        Enable logger
        '''
        self.logger.enable()

    def disable_logger(self):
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
        self.box_volume = self.system.box.get_volume()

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
        new_box = data.boxdim(Lx=L, Ly=L, Lz=L)
        self.system.box = new_box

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
        self.current_particle_positions = np.array([particle.position for particle in self.system.particles])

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
        for i in range(0, len(self.system.particles)):
            self.system.particles[i].diameter = self.particle_diameters[i]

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
        old_Lx = self.system.box.Lx
        old_Ly = self.system.box.Ly
        old_Lz = self.system.box.Lz

        new_box = data.boxdim(Lx=scale*old_Lx, Ly=scale*old_Ly, Lz=scale*old_Lz)
        self.system.box = new_box

        misctools.color_print('New box dimensions are: %d-%d-%d nm' % (new_box.Lx, new_box.Ly, new_box.Lz))

    def expand_simulation(self, scale=2.0):
        '''
        Expand the simulation by scale
        '''
        # 1. Expand particle positions
        for particle in self.system.particles:
            particle.position = np.array([scale, scale, 1])*np.array(particle.position)

        # 2. Update box size
        self.expand_box(scale)

    def create_wall_group(self):
        '''
        Create wall group
        '''
        self.wallstructure        = md.wall.group()

    def add_sphere_wall(self, radius=60):
        '''
        Add sphere wall
        '''
        self.wallstructure.add_sphere(r=radius, origin=(0, 0, 0))

    def add_cube_wall(self, L):
        '''
        Add a cube wall
        '''
        self.wallstructure.add_plane(origin=(0.5*L, 0, 0), normal=(0, 0, 0), inside=True)
        self.wallstructure.add_plane(origin=(-0.5*L, 0, 0), normal=(0, 0, 0), inside=True)

        self.wallstructure.add_plane(origin=(0, 0.5*L, 0), normal=(0, 0, 0), inside=True)
        self.wallstructure.add_plane(origin=(0, -0.5*L, 0), normal=(0, 0, 0), inside=True)

        self.wallstructure.add_plane(origin=(0, 0, 0.5*L), normal=(0, 0, 0), inside=True)
        self.wallstructure.add_plane(origin=(0, 0, -0.5*L), normal=(0, 0, 0), inside=True)

    def add_cuboid_wall(self, Lx, Ly, Lz):
        '''
        Add a cuboid wall
        '''
        self.wallstructure.add_plane(origin=(0.5*Lx, 0, 0), normal=(0, 0, 0), inside=True)
        self.wallstructure.add_plane(origin=(-0.5*Lx, 0, 0), normal=(0, 0, 0), inside=True)

        self.wallstructure.add_plane(origin=(0, 0.5*Ly, 0), normal=(0, 0, 0), inside=True)
        self.wallstructure.add_plane(origin=(0, -0.5*Ly, 0), normal=(0, 0, 0), inside=True)

        self.wallstructure.add_plane(origin=(0, 0, 0.5*Lz), normal=(0, 0, 0), inside=True)
        self.wallstructure.add_plane(origin=(0, 0, -0.5*Lz), normal=(0, 0, 0), inside=True)

    def delete_sphere_wall(self):
        '''
        Delete the sphere wall
        '''
        self.wallstructure.del_sphere(0)

    def set_sphere_wall(self, radius):
        '''
        Create a lj sphere wall
        '''
        self.wallstructure.spheres[0].r = radius

    def set_wall_potential(self, r_cut=10, sigma=3.0, epsilon=1.0):
        '''
        Set wall potential
        '''
        self.nl_wall          = md.nlist.cell()
        self.wall_force_gauss = md.wall.gauss(self.wallstructure, r_cut=r_cut)
        self.wall_force_gauss.force_coeff.set(self.particle_types, epsilon=1.0, sigma=3.0)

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

        for bond in self.system.bonds:
            particle_id_a = bond.a
            particle_id_b = bond.b
            bond_type     = bond.type

            # Initialize the distance list for the bond type if necessary
            if bond_type not in self.bond_distances:
                self.bond_distances[bond_type] = {}

            # Get particle positions and measure the distance
            particle_pos_a = self.system.particles[particle_id_a].position
            particle_pos_b = self.system.particles[particle_id_b].position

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
        self.current_particle_positions = np.array([particle.position for particle in self.system.particles])
        self.current_center_mass        = np.mean(self.current_particle_positions, axis=0)

        # Update particle positions
        for particle in self.system.particles:
            particle.position = np.array(particle.position) - self.current_center_mass

        # Get the maximum dimensions
        self.current_Lmax = (np.max(self.current_particle_positions, axis=0) -
                             np.min(self.current_particle_positions, axis=0))

    def make_init_gsd(self, init_filename):
        '''
        Make init gsd file
        '''
        dump.gsd(init_filename, period=None, overwrite=True, truncate=True, group=group.all())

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

    def initialize_relax_md(self, gpu_id=0, force_cpu=False, verbose_level=10, verbose_output=None):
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

    def reinitialize_relax_md(self):
        '''
        Reinitialize relaxation protocol
        '''
        context.initialize()

    def set_new_simulation_context(self):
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
        self.final_snapshot = self.system.take_snapshot()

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
        Create interbody bonds
        '''

        # Nucleotide number offset
        for particle_ids, bond_type in self.harmonic_bonds.items():
            particle_id_1, particle_id_2 = particle_ids
            self.system.bonds.add(bond_type, particle_id_1, particle_id_2)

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

    def folding_protocol_run_upto(self, nve_steps=0, nvt_steps=0, langevin_steps=0):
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
        Folding protocol run upto
        '''
        # 1. Use nve integrator
        if nve_steps:
            self.nve.enable()
            self.run(nve_steps)
            self.nve.disable()

        # 2. Use nvt integrator
        if nvt_steps:
            self.nvt.enable()
            self.run(nvt_steps)
            self.nvt.disable()

        # 3. Use langevin integrator
        if langevin_steps:

            self.langevin.enable()
            self.run(langevin_steps)
            self.langevin.disable()

    def create_dummy_bonds(self):
        '''
        Create dummy bonds
        '''
        # Nucleotide number offset
        for particle_ids, bond_type in self.dummy_bonds.items():
            particle_id_1, particle_id_2 = particle_ids
            self.system.bonds.add(bond_type, particle_id_1, particle_id_2)

    def create_special_pair_bonds(self):
        '''
        Create dummy bonds
        '''
        # Nucleotide number offset
        for particle_ids, bond_type in self.special_pair_bonds.items():
            particle_id_1, particle_id_2 = particle_ids
            self.system.pairs.add(bond_type, particle_id_1, particle_id_2)

    def create_special_harmonic_bonds(self):
        '''
        Create dummy bonds
        '''
        # Nucleotide number offset
        for particle_ids, bond_type in self.special_harmonic_bonds.items():
            particle_id_1, particle_id_2 = particle_ids
            self.system.bonds.add(bond_type, particle_id_1, particle_id_2)

    def dump_settings(self, save_period=1e4, overwrite_movie=False):
        '''
        Dump settings
        '''
        # Save dump period
        self.gsd_dump_period = save_period

        # Restart dump
        self.restart_dump = dump.gsd(self.restart_filename,
                                     period=save_period,
                                     group=group.all(),
                                     truncate=True)
        # Movie dump
        self.movie_dump   = dump.gsd(self.movie_filename,
                                     period=save_period,
                                     group=group.all(),
                                     overwrite=overwrite_movie)

    def set_nvt_simulation_settings(self, time_step=0.0001, kT=1.0):

        self.mode_standard = md.integrate.mode_standard(dt=time_step, aniso=None)

        # Get all particles
        if self.nvt is None:
            self.nvt = md.integrate.nvt(group=group.all(), kT=kT, tau=1.0)

        self.nvt.disable()

    def set_langevin_simulation_settings(self, time_step=0.0001, kT=1.0, rand_seed=42):

        self.mode_standard = md.integrate.mode_standard(dt=time_step, aniso=None)

        # Get all the particles
        if self.langevin is None:
            self.langevin = md.integrate.langevin(group=group.all(), kT=kT, seed=rand_seed)

        self.langevin.disable()

    def set_nve_simulation_settings(self, time_step=0.001):
        self.mode_minimize_fire = md.integrate.mode_minimize_fire(dt=time_step, aniso=None, ftol=1e-1, Etol=1e-6)

        # Set the integrator
        if self.nve is None:
            self.nve = md.integrate.nve(group=group.all())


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

        # 2. Set the minimizer
        self.set_nve_simulation_settings(time_step=time_step)

        # 3. Reset minimizer
        self.mode_minimize_fire.reset()

        try:
            for chunk_steps in simulation_times:
                # Check if the minimization has converged
                if self.mode_minimize_fire.has_converged() or self.rmsd <= rmsd_tol:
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
                potential_energy = self.mode_minimize_fire.get_energy()
                misctools.color_print('TOTAL ENERGY: %e' % (potential_energy))

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)

    def get_particle_density(self):
        '''
        Determine particle density inside the simulation box
        '''

        # Get box volume
        self.box_volume = self.system.box.get_volume()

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
            self.minimize(time_step=0.0001, nve_steps=0.25*simulation_steps)

            misctools.color_print('GAUSS EPSILON: %.1f' % (10.0))
            self.update_gauss_potentials(sigma=10, epsilon=10.0)
            self.minimize(time_step=0.0001, nve_steps=0.25*simulation_steps)

            misctools.color_print('GAUSS EPSILON: %.1f' % (100.0))
            self.update_gauss_potentials(sigma=10, epsilon=100.0)
            self.minimize(time_step=0.0001, nve_steps=0.25*simulation_steps)

            misctools.color_print('GAUSS EPSILON: %.1f' % (1000.0))
            self.update_gauss_potentials(sigma=10, epsilon=1000.0)
            self.minimize(time_step=0.0001, nve_steps=0.25*simulation_steps)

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

        # Init system from gsd
        self.system = init.read_gsd(filename=init_file, restart=restart_file)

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
        self.snapshot = data.make_snapshot(N=self.num_particles,
                                           box=data.boxdim(Lx=math.ceil(self.expansion_factor*self.Lx),
                                                           Ly=math.ceil(self.expansion_factor*self.Ly),
                                                           Lz=math.ceil(self.expansion_factor*self.Lz)),
                                           particle_types=self.particle_types,
                                           bond_types=['interbody', 'dummy-rb', 'dummy-ss', 'p-b',
                                                       'rb-rb-harmonic', 'rb-ss-harmonic', 'ss-ss-harmonic'],
                                           pair_types=['rb-rb-pair', 'rb-ss-pair', 'ss-ss-pair'],
                                           angle_types=[],
                                           dihedral_types=[]
                                           )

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

        # Read the snapshot
        self.system = init.read_snapshot(self.snapshot)

    def assign_soft_bodies(self):
        '''
        Assign the soft bodies from origami design
        '''
        self.soft_bodies = self.origami.central_ssDNA_nucleotides

    def create_rigid_bodies(self):

        # Create rigid particles
        self.rigid = md.constrain.rigid()

        for rigid_body in self.rigid_bodies:

            # Get rigid body type
            rigid_body_type = rigid_body.sim_rigid_body_type

            # Subtract rigid body center of mass from every particle position
            particle_positions = [particle_position-rigid_body.center_mass
                                  for particle_position in rigid_body.sim_particle_positions]

            # Set rigid body parameters
            self.rigid.set_param(rigid_body_type,
                                 types=rigid_body.sim_particle_types,
                                 positions=particle_positions)

        # Create rigid bodies
        self.rigid.create_bodies()

    def set_dummy_bonds(self, bond_name='dummy-rb', spring_constant=100, r0_constant=50):
        '''
        Set dummy harmonic bonds
        '''
        self.dummy_spring_constant = spring_constant
        self.dummy_r0_constant     = r0_constant
        self.harmonic_bond.bond_coeff.set(bond_name, k=spring_constant, r0=r0_constant)

    def set_special_harmonic_bonds(self, bond_name='rb-rb-harmonic', spring_constant=100, r0_constant=50):
        '''
        Set dummy harmonic bonds
        '''
        self.special_spring_constant = spring_constant
        self.special_r0_constant     = r0_constant
        self.harmonic_bond.bond_coeff.set(bond_name, k=spring_constant, r0=r0_constant)

    def set_special_pair_bonds(self, epsilon=1.0, sigma=50.0):
        '''
        Create special bonds
        '''
        self.special_lj_sigma   = sigma
        self.special_lj_epsilon = epsilon
        self.special_lj         = md.special_pair.lj(name="special_lj")
        self.special_lj.pair_coeff.set('rb-rb-pair', alpha=0.0, r_cut=sigma, sigma=sigma, epsilon=epsilon)
        self.special_lj.pair_coeff.set('rb-ss-pair', alpha=0.0, r_cut=sigma, sigma=sigma, epsilon=epsilon)
        self.special_lj.pair_coeff.set('ss-ss-pair', alpha=0.0, r_cut=sigma, sigma=sigma, epsilon=epsilon)

    def update_special_pair_bonds(self, pair_name='rb-rb-pair', epsilon=1.0, sigma=50.0):
        '''
        Set dummy harmonic bonds
        '''
        self.special_lj_sigma   = sigma
        self.special_lj_epsilon = epsilon
        self.special_lj.pair_coeff.set(pair_name, alpha=0.0, r_cut=sigma, sigma=sigma, epsilon=epsilon)

    def disable_special_pair_bonds(self):
        '''
        Disable special bonds
        '''
        self.special_lj.disable()

    def set_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=100.0):
        '''
        Set harmonic bonds
        '''
        self.harmonic_bond                 = md.bond.harmonic()
        self.harmonic_bond.bond_coeff.set('interbody', k=soft_spring_constant, r0=0.68)
        self.harmonic_bond.bond_coeff.set('p-b', k=rigid_spring_constant, r0=1.0)

    def params_to_harmonic_bonds(self):
        '''
        Update harmonic bond parameters from the sim params dictionary
        '''
        self.harmonic_bond.bond_coeff.set('interbody', k=self.sim_params['interbody']['k'],
                                          r0=self.sim_params['interbody']['r0'])
        self.harmonic_bond.bond_coeff.set('p-b', k=self.sim_params['p-b']['k'],
                                          r0=self.sim_params['p-b']['r0'])

    def update_harmonic_bond(self, bond_name, spring_constant=None, spring_distance=None):
        '''
        Update single harmonic bond
        '''
        if spring_constant is not None:
            self.harmonic_bond.bond_coeff.set(bond_name, k=spring_constant)

        if spring_distance is not None:
            self.harmonic_bond.bond_coeff.set(bond_name, r0=spring_distance)

    def update_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=100.0):
        '''
        Update harmonic bonds
        '''
        self.harmonic_bond.bond_coeff.set('interbody', k=soft_spring_constant, r0=0.68)
        self.harmonic_bond.bond_coeff.set('p-b', k=rigid_spring_constant, r0=1.0)

    def set_lj_potentials(self, sigma=1.0, epsilon=1.0):
        '''
        Set LJ potentials - For the hardwall, sigma is equivalent to diameter of the particle
        '''

        # Get partcile density
        particle_density = self.get_particle_density()

        misctools.color_print('Particle density is %.2f' % (particle_density))

        # Set neighbor list
        if particle_density > self.density_cutoff:
            self.nl_lj = md.nlist.stencil()
        else:
            self.nl_lj = md.nlist.tree()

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
        self.lj_potential = md.pair.lj(r_cut=max_sigma*2.0**(1.0/6), nlist=self.nl_lj)
        self.lj_potential.set_params(mode='shift')

        # Make other interactions off
        self.lj_potential.pair_coeff.set(self.particle_types, self.particle_types,
                                         epsilon=0.0, sigma=max_sigma, r_cut=0)

        self.lj_potential.pair_coeff.set('phosphate', 'phosphate',
                                         epsilon=self.lj_epsilon['p-p'], sigma=self.lj_sigma['p-p'],
                                         r_cut=self.lj_sigma['p-p']*2.0**(1.0/6))

        self.lj_potential.pair_coeff.set('base', 'phosphate',
                                         epsilon=self.lj_epsilon['p-b'], sigma=self.lj_sigma['p-b'],
                                         r_cut=self.lj_sigma['p-b']*2.0**(1.0/6))

    def update_lj_potentials(self, sigma=1.0, epsilon=1.0):
        '''
        Update LJ potentials - For the hardwall, sigma is equivalent to diameter of the particle
        '''

        self.lj_potential.pair_coeff.set('phosphate', 'phosphate',
                                         epsilon=epsilon, sigma=sigma, r_cut=sigma*2.0**(1.0/6))

        self.lj_potential.pair_coeff.set('base', 'phosphate',
                                         epsilon=epsilon, sigma=sigma, r_cut=sigma*2.0**(1.0/6))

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

        self.lj_potential.pair_coeff.set('phosphate', 'phosphate',
                                         epsilon=self.lj_epsilon['p-p'], sigma=self.lj_sigma['p-p'],
                                         r_cut=self.lj_sigma['p-p']*2.0**(1.0/6))

        self.lj_potential.pair_coeff.set('base', 'phosphate',
                                         epsilon=self.lj_epsilon['p-b'], sigma=self.lj_sigma['p-b'],
                                         r_cut=self.lj_sigma['p-b']*2.0**(1.0/6))

    def set_gauss_potentials(self, sigma=3.0, epsilon=10.0):

        # Get partcile density
        particle_density = self.get_particle_density()

        misctools.color_print('Particle density is %.2f' % (particle_density))

        # Set neighbor list
        if particle_density > self.density_cutoff:
            self.nl_gauss = md.nlist.stencil()
        else:
            self.nl_gauss = md.nlist.tree()

        # Save sigma value
        self.gauss_sigma   = sigma
        self.gauss_epsilon = epsilon

        # Prepare LJ potential
        self.gauss_potential = md.pair.gauss(r_cut=3.0*sigma, nlist=self.nl_gauss)
        self.gauss_potential.set_params(mode='xplor')

        # Make other interactions off
        self.gauss_potential.pair_coeff.set(self.particle_types, self.particle_types, epsilon=0.0, sigma=sigma, r_cut=0)
        self.gauss_potential.pair_coeff.set('phosphate', 'phosphate', epsilon=epsilon, sigma=sigma, r_cut=3.0*sigma)
        self.gauss_potential.pair_coeff.set('base', 'phosphate', epsilon=epsilon, sigma=sigma, r_cut=3.0*sigma)

    def update_gauss_potentials(self, sigma=3.0, epsilon=1000.0):
        '''
        Update gauss potentials
        '''
        self.gauss_potential.pair_coeff.set('phosphate', 'phosphate', epsilon=epsilon, sigma=sigma, r_cut=3.0*sigma)
        self.gauss_potential.pair_coeff.set('base', 'phosphate', epsilon=epsilon, sigma=sigma, r_cut=3.0*sigma)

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
        self.dummy_particle = group.type(type='dummy')

        # Get all the rigid body centers
        self.rigid          = group.rigid_center()

        # Get the non-rigid particle group
        self.non_rigid      = group.difference('nonrigid', a=group.nonrigid(), b=self.dummy_particle)

        self.combined_group = group.union('combined_nvt', self.rigid, self.non_rigid)

        if self.nvt is None:
            self.nvt = md.integrate.nvt(group=self.combined_group, kT=kT, tau=1.0)

        self.nvt.disable()

    def set_langevin_simulation_settings(self, time_step=0.0001, kT=1.0, rand_seed=42):

        self.mode_standard = md.integrate.mode_standard(dt=time_step, aniso=None)

        # Get the first rigid body
        self.dummy_particle = group.type(type='dummy')

        # Get all the rigid body centers
        self.rigid          = group.rigid_center()

        # Get the non-rigid particle group
        self.non_rigid      = group.difference('nonrigid', a=group.nonrigid(), b=self.dummy_particle)

        self.combined_group = group.union('combined_langevin', self.rigid, self.non_rigid)

        if self.langevin is None:
            self.langevin = md.integrate.langevin(group=self.combined_group, kT=kT, seed=rand_seed)

        self.langevin.disable()

    def set_nve_simulation_settings(self, time_step=0.0001):
        self.mode_minimize_fire = md.integrate.mode_minimize_fire(dt=time_step, aniso=None, ftol=1e-1, Etol=1e-6)

        # Get the first rigid body
        self.dummy_particle = group.type(type='dummy')

        # Get all the rigid body centers
        self.rigid          = group.rigid_center()

        # Get the non-rigid particle group
        self.non_rigid      = group.difference('nonrigid', a=group.nonrigid(), b=self.dummy_particle)

        self.combined_group = group.union('combined_nve', self.rigid, self.non_rigid)

        # Set the integrator
        if self.nve is None:
            self.nve = md.integrate.nve(group=self.combined_group)

        self.nve.disable()


class CG3BodySimulation(Simulation):
    '''
    Phosphate - Base - Phosphate CG simulation class
    '''
    def __init__(self):
        # Initialize the parent simulation class
        super().__init__()

        # Independent parameters
        self.dna_r = 1.0                                # Original:  1.0
        self.dna_a = 0.3                                # Original:  0.3
        self.dna_gamma = 360/10.50*np.pi/180            # Originial: 10.50       
        self.dna_alpha = 130.0*np.pi/180
        self.nick_factor = 0.01

        # Dependent parameters
        self.dna_pp = np.sqrt(2*self.dna_r**2*(1-np.cos(self.dna_gamma))+self.dna_a**2)
        self.dna_hh = 2.12*self.dna_r
        self.dna_el = self.dna_r

        # Keep the default simulation parameters
        self.sim_params = {'p-p-rigid': {'k': 1000, 'r0': self.dna_pp},     # Original k:1000, r0:0.676
                           'p-p-cross': {'k': 1000, 'r0': self.dna_pp},     # Original k:1000
                           'p-p-soft':  {'k': 1000, 'r0': self.dna_pp},     # Original k:1000
                           'p-b': {'k': 1000,       'r0': self.dna_r},      # Original k:1000
                           'b-b': {'k': 1000,       'r0': self.dna_a},      # Original k:1000, r0:0.332

                           'axis-angle':  {'k': 1000, 'r0': np.pi},           # Original k: 500   r0: np.pi
                           'p-b-p-angle': {'k': 1000, 'r0': self.dna_alpha},  # Original k: 1000  r0: 120*np.pi/180
                           'b-b-p-angle': {'k': 1000, 'r0': 0.5*np.pi},       # Original k: 1000  r0: 0.5*np.pi

                           'backbone-dihedral': {'k': 10000, 'r0': self.dna_gamma},     # * k:220 (axis-angle:1000)-harm (Default r0:34.3)
                                                                                        #   k:300 (axis-angle:1000)-harm
                                                                                        #   k:500 (axis-angle:1000)-harm
                                                                                        # * k:1E6 (axis-angle:500)-gauss75
                                                                                        # * k:1E6 (axis-angle:500)-cosine1
                                                                                        # * k:1E4 (axis-angle:500)-cosine1
                           'axis-angle-nick': {'k': 1000*self.nick_factor, 'r0': np.pi},
                           'b-b-p-angle-nick': {'k': 1000*self.nick_factor, 'r0': 0.5*np.pi},
                           'backbone-dihedral-nick': {'k': 10000*self.nick_factor, 'r0': self.dna_gamma},

                           'lj-p-p-intrin': {'k': 1.0, 'r0': self.dna_pp},  # Original k:1 r0:0.68
                           'lj-p-p-inter':  {'k': 1.0, 'r0': self.dna_pp},  # Original k:1 r0:0.68
                           'lj-p-b':        {'k': 1.0, 'r0': self.dna_pp},  # Original k:1 r0:0.68
                           'lj-b-b':        {'k': 1.0, 'r0': self.dna_pp},

                           'b-b-cross':         {'k': 1000,  'r0': self.dna_hh},        # Original k: 2000  r0: 2.120
                           'b-b-cross-angle':   {'k': 1000,  'r0': 0.5*np.pi},         # Original k: 2000  r0: 0.5*np.pi
                           'p-p-cross-angle':   {'k': 1000,  'r0': self.dna_gamma},    # Original k: 1E4   r0: 0.0*np.pi/180
                           'b-b-cross-dihedral':{'k': 1000,  'r0': 0.0*np.pi/180},     # Original k: 1E7   r0: 0.0*np.pi/180 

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

    def update_export_PDB(self):
        '''
        Update origami particle positions and export PDB
        '''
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

        # Set the minimizer
        self.set_nve_simulation_settings(time_step=time_step, include_crossover=include_crossover)

        # Reset the fire minimizer
        self.mode_minimize_fire.reset()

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
                if self.mode_minimize_fire.has_converged() or self.rmsd <= rmsd_tol:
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
                potential_energy = self.mode_minimize_fire.get_energy()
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
        message = err.args[0]
        if message == 'Error computing cell list':
            misctools.color_print('CG LJ box size is too small. Increase CGlj box size (e.g. -cgljs 2.0)')
        elif message == 'CUDA Error':
            misctools.color_print('CG LJ box size is too big. Decrease CG lj box size (e.g. -cgljs 1.1)')
        elif message == 'scan failed to get memory buffer':
            misctools.color_print('Hoomd is built against CUDA version 9.x.' +
                                  ' In order not to see this error, compile hoomd againds CUDA version 8.0')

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

        # Init system from gsd
        self.system = init.read_gsd(filename=init_file, restart=restart_file)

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
        self.snapshot = data.make_snapshot(N=self.num_particles,
                                           box=data.boxdim(Lx=math.ceil(self.expansion_factor*self.Lmax),
                                                           Ly=math.ceil(self.expansion_factor*self.Lmax),
                                                           Lz=math.ceil(self.expansion_factor*self.Lmax)),
                                           particle_types=self.particle_types,
                                           bond_types=['p-p-rigid-near', 'p-p-rigid-far',
                                                       'p-p-soft-far', 'p-p-soft-near', 'p-p-cross', 
                                                       'b-b-far', 'b-b-near', 'p-b', 'b-b-cross'],
                                           angle_types=['axis-angle-near', 'b-b-p-angle-near',
                                                        'axis-angle-near-nick', 'b-b-p-angle-near-nick',
                                                        'axis-angle-far', 'b-b-p-angle-far',
                                                        'axis-angle-far-nick', 'b-b-p-angle-far-nick',
                                                        'p-b-p-angle', 
                                                        'b-b-cross-angle', 'p-p-cross-angle'],
                                           dihedral_types=['backbone-dihedral-near', 'backbone-dihedral-far',
                                                           'backbone-dihedral-near-nick', 'backbone-dihedral-far-nick', 
                                                           'b-b-cross-dihedral']
                                           )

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

        # Read the snapshot and create neighbor list
        self.system = init.read_snapshot(self.snapshot)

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

    def get_lj_energy(self):
        '''
        Get lj energy
        '''
        return self.lj_potential.get_energy(self.final_group)

    def get_dihedral_energy(self):
        '''
        Get dihedral energy
        '''
        return self.dtable.get_energy(self.final_group)

    def set_lj_potentials(self):
        '''
        Set LJ potentials - For the hardwall, sigma is equivalent to diameter of the particle
        '''
        self.nl_lj = md.nlist.tree()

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
        self.lj_potential = md.pair.lj(r_cut=max_sigma*2.0**(1.0/6), nlist=self.nl_lj)
        self.lj_potential.set_params(mode='shift')

        # Make all interactions off
        self.lj_potential.pair_coeff.set(self.particle_types, self.particle_types,
                                         epsilon=0.0, sigma=max_sigma, r_cut=0)
        # Set LJ parameters for all pair types
        for lj_name in self.lj_map:
            for type_a, type_b in self.lj_map[lj_name]:
                self.lj_potential.pair_coeff.set(type_a, type_b, epsilon=self.lj_epsilon[lj_name],
                                                 sigma=self.lj_sigma[lj_name],
                                                 r_cut=self.lj_sigma[lj_name]*2.0**(1.0/6))

    def update_lj_potentials(self, lj_name, lj_epsilon, lj_sigma):
        '''
        Update lj parameters for an lj-pair
        '''
        # Set LJ parameters for all pair types
        if lj_name in self.lj_map:
            for type_a, type_b in self.lj_map[lj_name]:
                self.lj_potential.pair_coeff.set(type_a, type_b, epsilon=lj_epsilon,
                                                 sigma=lj_sigma,
                                                 r_cut=lj_sigma*2.0**(1.0/6))

    def set_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=1000.0):
        '''
        Set harmonic bonds
        '''
        self.harmonic_bond = md.bond.harmonic()
        self.harmonic_bond.bond_coeff.set('p-p-rigid-near', k=rigid_spring_constant, r0=0.680)
        self.harmonic_bond.bond_coeff.set('p-p-rigid-far',  k=rigid_spring_constant, r0=0.680)

        self.harmonic_bond.bond_coeff.set('p-p-cross',      k=soft_spring_constant,  r0=0.680)
        self.harmonic_bond.bond_coeff.set('p-p-soft-far',   k=soft_spring_constant,  r0=0.680)
        self.harmonic_bond.bond_coeff.set('p-p-soft-near',  k=soft_spring_constant,  r0=0.680)
        self.harmonic_bond.bond_coeff.set('b-b-far',        k=rigid_spring_constant, r0=0.340)
        self.harmonic_bond.bond_coeff.set('b-b-near',       k=rigid_spring_constant, r0=0.340)
        self.harmonic_bond.bond_coeff.set('p-b',            k=rigid_spring_constant, r0=1.000)

        self.harmonic_bond.bond_coeff.set('b-b-cross',      k=soft_spring_constant, r0=3.000)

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
            self.harmonic_bond.bond_coeff.set(bond_name, k=spring_constant)

        if spring_distance is not None:
            self.harmonic_bond.bond_coeff.set(bond_name, r0=spring_distance)

    def update_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=1000.0):
        '''
        Set harmonic bonds
        '''
        self.harmonic_bond.bond_coeff.set('p-p-rigid-near', k=rigid_spring_constant, r0=0.680)
        self.harmonic_bond.bond_coeff.set('p-p-rigid-far',  k=rigid_spring_constant, r0=0.680)

        self.harmonic_bond.bond_coeff.set('p-p-cross',      k=soft_spring_constant,  r0=0.680)
        self.harmonic_bond.bond_coeff.set('p-p-soft-far',   k=soft_spring_constant,  r0=0.680)
        self.harmonic_bond.bond_coeff.set('p-p-soft-near',  k=soft_spring_constant,  r0=0.680)
        self.harmonic_bond.bond_coeff.set('b-b-near',       k=rigid_spring_constant, r0=0.340)
        self.harmonic_bond.bond_coeff.set('b-b-far',        k=rigid_spring_constant, r0=0.340)
        self.harmonic_bond.bond_coeff.set('p-b',            k=rigid_spring_constant, r0=1.000)

        self.harmonic_bond.bond_coeff.set('b-b-cross',      k=soft_spring_constant, r0=3.000)

    def params_to_harmonic_bonds(self):
        '''
        Update harmonic bond parameters from the sim params dictionary
        '''
        self.harmonic_bond.bond_coeff.set('p-p-rigid-near', k=self.sim_params['p-p-rigid']['k'],
                                          r0=self.sim_params['p-p-rigid']['r0'])
        self.harmonic_bond.bond_coeff.set('p-p-rigid-far', k=self.sim_params['p-p-rigid']['k'],
                                          r0=self.sim_params['p-p-rigid']['r0'])

        self.harmonic_bond.bond_coeff.set('p-p-cross', k=self.sim_params['p-p-cross']['k'],
                                          r0=self.sim_params['p-p-cross']['r0'])
        self.harmonic_bond.bond_coeff.set('p-p-soft-far', k=self.sim_params['p-p-soft']['k'],
                                          r0=self.sim_params['p-p-soft']['r0'])
        self.harmonic_bond.bond_coeff.set('p-p-soft-near', k=self.sim_params['p-p-soft']['k'],
                                          r0=self.sim_params['p-p-soft']['r0'])
        self.harmonic_bond.bond_coeff.set('b-b-far', k=self.sim_params['b-b']['k'],
                                          r0=self.sim_params['b-b']['r0'])
        self.harmonic_bond.bond_coeff.set('b-b-near', k=self.sim_params['b-b']['k'],
                                          r0=self.sim_params['b-b']['r0'])
        self.harmonic_bond.bond_coeff.set('p-b', k=self.sim_params['p-b']['k'],
                                          r0=self.sim_params['p-b']['r0'])

        self.harmonic_bond.bond_coeff.set('b-b-cross', k=self.sim_params['b-b-cross']['k'],
                                          r0=self.sim_params['b-b-cross']['r0'])

    def set_harmonic_angles(self, spring_constant=1000.0):
        '''
        Set harmonic bonds
        '''
        self.harmonic_angle = md.angle.harmonic()
        self.harmonic_angle.angle_coeff.set('p-b-p-angle',      k=spring_constant, t0=120*np.pi/180)
        self.harmonic_angle.angle_coeff.set('axis-angle-near',  k=spring_constant, t0=np.pi)
        self.harmonic_angle.angle_coeff.set('b-b-p-angle-near', k=spring_constant, t0=0.5*np.pi)
        self.harmonic_angle.angle_coeff.set('axis-angle-near-nick',  k=spring_constant, t0=np.pi)
        self.harmonic_angle.angle_coeff.set('b-b-p-angle-near-nick', k=spring_constant, t0=0.5*np.pi)

        self.harmonic_angle.angle_coeff.set('axis-angle-far',   k=spring_constant, t0=np.pi)
        self.harmonic_angle.angle_coeff.set('b-b-p-angle-far',  k=spring_constant, t0=0.5*np.pi)
        self.harmonic_angle.angle_coeff.set('axis-angle-far-nick',  k=spring_constant, t0=np.pi)
        self.harmonic_angle.angle_coeff.set('b-b-p-angle-far-nick', k=spring_constant, t0=0.5*np.pi)

        self.harmonic_angle.angle_coeff.set('b-b-cross-angle',  k=spring_constant, t0=0.5*np.pi)
        self.harmonic_angle.angle_coeff.set('p-p-cross-angle',  k=spring_constant, t0=720/21*np.pi/180)

    def update_harmonic_angles(self, spring_constant=1000.0):
        '''
        Set harmonic bonds
        '''
        self.harmonic_angle.angle_coeff.set('p-b-p-angle',      k=spring_constant, t0=120*np.pi/180)
        self.harmonic_angle.angle_coeff.set('axis-angle-near',  k=spring_constant, t0=np.pi)
        self.harmonic_angle.angle_coeff.set('b-b-p-angle-near', k=spring_constant, t0=0.5*np.pi)
        self.harmonic_angle.angle_coeff.set('axis-angle-near-nick',  k=spring_constant, t0=np.pi)
        self.harmonic_angle.angle_coeff.set('b-b-p-angle-near-nick', k=spring_constant, t0=0.5*np.pi)

        self.harmonic_angle.angle_coeff.set('axis-angle-far',   k=spring_constant, t0=np.pi)
        self.harmonic_angle.angle_coeff.set('b-b-p-angle-far',  k=spring_constant, t0=0.5*np.pi)
        self.harmonic_angle.angle_coeff.set('axis-angle-far-nick',   k=spring_constant, t0=np.pi)
        self.harmonic_angle.angle_coeff.set('b-b-p-angle-far-nick',  k=spring_constant, t0=0.5*np.pi)

        self.harmonic_angle.angle_coeff.set('b-b-cross-angle',  k=spring_constant, t0=0.5*np.pi)
        self.harmonic_angle.angle_coeff.set('p-p-cross-angle',  k=spring_constant, t0=720/21*np.pi/180)

    def update_harmonic_angle(self, angle_name, spring_constant=None, spring_angle=None):
        '''
        Update harmonic angle
        '''
        if spring_constant is not None:
            self.harmonic_angle.angle_coeff.set(angle_name,  k=spring_constant)

        if spring_angle is not None:
            self.harmonic_angle.angle_coeff.set(angle_name,  t0=spring_angle)

    def params_to_harmonic_angles(self):
        '''
        Update harmonic angle parameters from the sim params dicionary
        '''
        self.harmonic_angle.angle_coeff.set('p-b-p-angle', k=self.sim_params['p-b-p-angle']['k'],
                                            t0=self.sim_params['p-b-p-angle']['r0'])

        self.harmonic_angle.angle_coeff.set('axis-angle-near',  k=self.sim_params['axis-angle']['k'],
                                            t0=self.sim_params['axis-angle']['r0'])

        self.harmonic_angle.angle_coeff.set('b-b-p-angle-near', k=self.sim_params['b-b-p-angle']['k'],
                                            t0=self.sim_params['b-b-p-angle']['r0'])

        self.harmonic_angle.angle_coeff.set('axis-angle-near-nick',  k=self.sim_params['axis-angle-nick']['k'],
                                            t0=self.sim_params['axis-angle-nick']['r0'])

        self.harmonic_angle.angle_coeff.set('b-b-p-angle-near-nick', k=self.sim_params['b-b-p-angle-nick']['k'],
                                            t0=self.sim_params['b-b-p-angle-nick']['r0'])

        self.harmonic_angle.angle_coeff.set('axis-angle-far',  k=self.sim_params['axis-angle']['k'],
                                            t0=self.sim_params['axis-angle']['r0'])

        self.harmonic_angle.angle_coeff.set('b-b-p-angle-far', k=self.sim_params['b-b-p-angle']['k'],
                                            t0=self.sim_params['b-b-p-angle']['r0'])

        self.harmonic_angle.angle_coeff.set('axis-angle-far-nick',  k=self.sim_params['axis-angle-nick']['k'],
                                            t0=self.sim_params['axis-angle-nick']['r0'])

        self.harmonic_angle.angle_coeff.set('b-b-p-angle-far-nick', k=self.sim_params['b-b-p-angle-nick']['k'],
                                            t0=self.sim_params['b-b-p-angle-nick']['r0'])

        self.harmonic_angle.angle_coeff.set('b-b-cross-angle', k=self.sim_params['b-b-cross-angle']['k'],
                                            t0=self.sim_params['b-b-cross-angle']['r0'])
        self.harmonic_angle.angle_coeff.set('p-p-cross-angle', k=self.sim_params['p-p-cross-angle']['k'],
                                            t0=self.sim_params['p-p-cross-angle']['r0'])

    def disable_harmonic_angles(self):
        '''
        Disable harmonic angles
        '''
        self.harmonic_angle.disable()

    def enable_harmonic_angles(self):
        '''
        Enable harmonic angles
        '''
        self.harmonic_angle.enable()

    def set_harmonic_dihedrals(self, spring_constant=1000.0):
        '''
        Set harmonic dihedral
        '''
        self.dtable = md.dihedral.table(width=10000)
        self.dtable.dihedral_coeff.set('backbone-dihedral-near', func=self.dihedral_func,
                                       coeff=dict(kappa=spring_constant, theta0=self.origami.angle_per_bp))
        self.dtable.dihedral_coeff.set('backbone-dihedral-near-nick', func=self.dihedral_func,
                                       coeff=dict(kappa=spring_constant, theta0=self.origami.angle_per_bp))
        self.dtable.dihedral_coeff.set('backbone-dihedral-far', func=self.dihedral_func,
                                       coeff=dict(kappa=spring_constant, theta0=self.origami.angle_per_bp))
        self.dtable.dihedral_coeff.set('backbone-dihedral-far-nick', func=self.dihedral_func,
                                       coeff=dict(kappa=spring_constant, theta0=self.origami.angle_per_bp))
        
        self.dtable.dihedral_coeff.set('b-b-cross-dihedral', func=self.dihedral_func,
                                       coeff=dict(kappa=spring_constant, theta0=0.0))

    def update_harmonic_dihedrals(self, spring_constant=1000):
        '''
        Update harmonic dihedrals
        '''
        self.dtable.dihedral_coeff.set('backbone-dihedral-near', func=self.dihedral_func,
                                       coeff=dict(kappa=spring_constant, theta0=self.origami.angle_per_bp))
        self.dtable.dihedral_coeff.set('backbone-dihedral-near-nick', func=self.dihedral_func,
                                       coeff=dict(kappa=spring_constant, theta0=self.origami.angle_per_bp))
        
        self.dtable.dihedral_coeff.set('backbone-dihedral-far', func=self.dihedral_func,
                                       coeff=dict(kappa=spring_constant, theta0=self.origami.angle_per_bp))
        self.dtable.dihedral_coeff.set('backbone-dihedral-far-nick', func=self.dihedral_func,
                                       coeff=dict(kappa=spring_constant, theta0=self.origami.angle_per_bp))
        
        self.dtable.dihedral_coeff.set('b-b-cross-dihedral', func=self.dihedral_func,
                                       coeff=dict(kappa=spring_constant, theta0=0.0))

    def update_harmonic_dihedral(self, dihedral_name, spring_constant=None, dihedral_angle=None):
        '''
        Update harmonic angle
        '''
        if spring_constant is not None and dihedral_angle is not None:
            self.dtable.dihedral_coeff.set(dihedral_name, func=self.dihedral_func,
                                           coeff=dict(kappa=spring_constant, theta0=dihedral_angle))

    def params_to_harmonic_dihedrals(self):
        '''
        Update harmonic dihedral parameters from sim params
        '''

        self.dtable.dihedral_coeff.set('backbone-dihedral-near', func=self.dihedral_func,
                                       coeff=dict(kappa=self.sim_params['backbone-dihedral']['k'],
                                                  theta0=self.sim_params['backbone-dihedral']['r0']))
        self.dtable.dihedral_coeff.set('backbone-dihedral-near-nick', func=self.dihedral_func,
                                       coeff=dict(kappa=self.sim_params['backbone-dihedral-nick']['k'],
                                                  theta0=self.sim_params['backbone-dihedral-nick']['r0']))
        
        self.dtable.dihedral_coeff.set('backbone-dihedral-far', func=self.dihedral_func,
                                       coeff=dict(kappa=self.sim_params['backbone-dihedral']['k'],
                                                  theta0=self.sim_params['backbone-dihedral']['r0']))
        self.dtable.dihedral_coeff.set('backbone-dihedral-far-nick', func=self.dihedral_func,
                                       coeff=dict(kappa=self.sim_params['backbone-dihedral-nick']['k'],
                                                  theta0=self.sim_params['backbone-dihedral-nick']['r0']))
        
        self.dtable.dihedral_coeff.set('b-b-cross-dihedral', func=self.dihedral_func,
                                       coeff=dict(kappa=self.sim_params['b-b-cross-dihedral']['k'],
                                                  theta0=self.sim_params['b-b-cross-dihedral']['r0']))

    def disable_far_potentials(self):
        '''
        Disable far potentials
        '''

        self.harmonic_bond.bond_coeff.set('b-b-far', k=0,
                                          r0=self.sim_params['b-b']['r0'])

        self.harmonic_bond.bond_coeff.set('p-p-rigid-far', k=0,
                                          r0=self.sim_params['p-p-rigid']['r0'])

        self.harmonic_bond.bond_coeff.set('p-p-soft-far', k=0,
                                          r0=self.sim_params['p-p-soft']['r0'])

        self.harmonic_angle.angle_coeff.set('axis-angle-far',  k=0,
                                            t0=self.sim_params['axis-angle']['r0'])
        self.harmonic_angle.angle_coeff.set('b-b-p-angle-far', k=0,
                                            t0=self.sim_params['b-b-p-angle']['r0'])

        self.dtable.dihedral_coeff.set('backbone-dihedral-far', func=self.dihedral_func,
                                       coeff=dict(kappa=0,
                                                  theta0=self.sim_params['backbone-dihedral']['r0']))

        self.harmonic_angle.angle_coeff.set('axis-angle-far-nick',  k=0,
                                            t0=self.sim_params['axis-angle']['r0'])
        self.harmonic_angle.angle_coeff.set('b-b-p-angle-far-nick', k=0,
                                            t0=self.sim_params['b-b-p-angle']['r0'])

        self.dtable.dihedral_coeff.set('backbone-dihedral-far-nick', func=self.dihedral_func,
                                       coeff=dict(kappa=0,
                                                  theta0=self.sim_params['backbone-dihedral']['r0']))

    def enable_far_potentials(self):
        '''
        Enable far potentials
        '''

        self.harmonic_bond.bond_coeff.set('b-b-far', k=self.sim_params['b-b']['k'],
                                          r0=self.sim_params['b-b']['r0'])
        self.harmonic_bond.bond_coeff.set('p-p-rigid-far', k=self.sim_params['p-p-rigid']['k'],
                                          r0=self.sim_params['p-p-rigid']['r0'])

        self.harmonic_bond.bond_coeff.set('p-p-soft-far', k=self.sim_params['p-p-soft']['k'],
                                          r0=self.sim_params['p-p-soft']['r0'])

        self.harmonic_angle.angle_coeff.set('axis-angle-far',  k=self.sim_params['axis-angle']['k'],
                                            t0=self.sim_params['axis-angle']['r0'])

        self.harmonic_angle.angle_coeff.set('b-b-p-angle-far', k=self.sim_params['b-b-p-angle']['k'],
                                            t0=self.sim_params['b-b-p-angle']['r0'])

        self.dtable.dihedral_coeff.set('backbone-dihedral-far', func=self.dihedral_func,
                                       coeff=dict(kappa=self.sim_params['backbone-dihedral']['k'],
                                                  theta0=self.sim_params['backbone-dihedral']['r0']))

        self.harmonic_angle.angle_coeff.set('axis-angle-far-nick',  k=self.sim_params['axis-angle-nick']['k'],
                                            t0=self.sim_params['axis-angle-nick']['r0'])

        self.harmonic_angle.angle_coeff.set('b-b-p-angle-far-nick', k=self.sim_params['b-b-p-angle-nick']['k'],
                                            t0=self.sim_params['b-b-p-angle-nick']['r0'])

        self.dtable.dihedral_coeff.set('backbone-dihedral-far-nick', func=self.dihedral_func,
                                       coeff=dict(kappa=self.sim_params['backbone-dihedral-nick']['k'],
                                                  theta0=self.sim_params['backbone-dihedral-nick']['r0']))

    def disable_harmonic_dihedrals(self):
        '''
        Disable harmonic dihedrals
        '''
        self.dtable.disable()

    def enable_harmonic_dihedrals(self):
        '''
        Enable harmonic dihedrals
        '''
        self.dtable.enable()

    def disable_near_backbone_dihedrals(self):
        '''
        Disable near-backbone dihedrals
        '''
        self.dtable.dihedral_coeff.set('backbone-dihedral-near', func=self.dihedral_func,
                                       coeff=dict(kappa=0.0,
                                                  theta0=self.sim_params['backbone-dihedral']['r0']))
        self.dtable.dihedral_coeff.set('backbone-dihedral-near-nick', func=self.dihedral_func,
                                       coeff=dict(kappa=0.0,
                                                  theta0=self.sim_params['backbone-dihedral-nick']['r0']))

    def enable_near_backbone_dihedrals(self):
        '''
        Disable near-backbone dihedrals
        '''
        self.dtable.dihedral_coeff.set('backbone-dihedral-near', func=self.dihedral_func,
                                       coeff=dict(kappa=self.sim_params['backbone-dihedral']['k'],
                                                  theta0=self.sim_params['backbone-dihedral']['r0']))
        self.dtable.dihedral_coeff.set('backbone-dihedral-near-nick', func=self.dihedral_func,
                                       coeff=dict(kappa=self.sim_params['backbone-dihedral-nick']['k'],
                                                  theta0=self.sim_params['backbone-dihedral-nick']['r0']))

    def set_nvt_simulation_settings(self, time_step=0.0001, kT=1.0, include_crossover=True):

        self.mode_standard = md.integrate.mode_standard(dt=time_step, aniso=None)

        if include_crossover:
            self.final_group = group.all()
        else:
            # Crossover group
            self.cross_group = group.tag_list(name='cross_nvt', tags=self.crossover_particles)

            # Get the non-rigid particle group
            self.final_group  = group.difference('nocross_nvt', a=group.all(), b=self.cross_group)

        # Set the integrator
        if self.nvt[include_crossover] is None:
            self.nvt[include_crossover] = md.integrate.nvt(group=self.final_group, kT=kT, tau=1.0)

        self.nvt[include_crossover].disable()

    def set_langevin_simulation_settings(self, time_step=0.0001, kT=1.0, include_crossover=True,
                                         rand_seed=42):

        self.mode_standard = md.integrate.mode_standard(dt=time_step, aniso=None)

        if include_crossover:
            self.final_group = group.all()
        else:
            # Crossover group
            self.cross_group = group.tag_list(name='cross_langevin', tags=self.crossover_particles)

            # Get the non-rigid particle group
            self.final_group = group.difference('nocross_langevin', a=group.all(), b=self.cross_group)

        # Set the integrator
        if self.langevin[include_crossover] is None:
            self.langevin[include_crossover] = md.integrate.langevin(group=self.final_group, dscale=1, kT=kT,
                                                                     seed=rand_seed)

        self.langevin[include_crossover].disable()

    def set_nve_simulation_settings(self, time_step=0.001, include_crossover=True):

        self.mode_minimize_fire = md.integrate.mode_minimize_fire(dt=time_step, aniso=None,
                                                                  ftol=1e-2, Etol=1e-7)
        self.mode_minimize_fire.reset()

        if include_crossover:
            self.final_group = group.all()
        else:
            # Crossover group
            self.cross_group   = group.tag_list(name='cross_nve', tags=self.crossover_particles)

            # Soft group
            self.soft_group    = group.tag_list(name='soft_nve', tags=self.soft_particles)

            # Get the non-rigid particle group
            self.nocross_group = group.difference('nocross_nve', a=group.all(), b=self.cross_group)

            # Get the non-rigid particle group
            self.final_group   = group.difference('nocross_nosoft_nve', a=self.nocross_group, b=self.soft_group)
        # Set the integrator
        if self.nve[include_crossover] is None:
            self.nve[include_crossover] = md.integrate.nve(group=self.final_group)

        self.nve[include_crossover].disable()

    def folding_protocol_run_upto(self, nve_steps=0, nvt_steps=0, langevin_steps=0, include_crossover=True):
        '''
        Folding protocol run upto
        '''
        # 1. Use nve integrator
        if nve_steps > 0:
            self.num_steps += nve_steps

            self.nve[include_crossover].enable()
            self.run_upto(self.num_steps)
            self.nve[include_crossover].disable()

        # 2. Use nvt integrator
        if nvt_steps > 0:
            self.num_steps += nvt_steps

            self.nvt[include_crossover].enable()
            self.run_upto(self.num_steps)
            self.nvt[include_crossover].disable()

        # 3. Use langevin integrator
        if langevin_steps > 0:
            self.num_steps += langevin_steps

            self.langevin[include_crossover].enable()
            self.run_upto(self.num_steps)
            self.langevin[include_crossover].disable()

    def folding_protocol_run(self, nve_steps=0, nvt_steps=0, langevin_steps=0, include_crossover=True):
        '''
        Folding protocol run upto
        '''
        # 1. Use nve integrator
        if nve_steps > 0:
            self.num_steps += nve_steps

            self.nve[include_crossover].enable()
            self.run(self.num_steps)
            self.nve[include_crossover].disable()

        # 2. Use nvt integrator
        if nvt_steps > 0:
            self.nvt[include_crossover].enable()
            self.run(nvt_steps)
            self.nvt[include_crossover].disable()

        # 3. Use langevin integrator
        if langevin_steps > 0:

            self.langevin[include_crossover].enable()
            self.run(langevin_steps)
            self.langevin[include_crossover].disable()
