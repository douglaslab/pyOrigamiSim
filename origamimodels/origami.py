#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Date    : 2018-05-21 12:29:39
# @Author  : Your Name (you@example.org)
# @Link    : http://example.org
# @Version : $Id$

import os
import numpy as np
import glob
import gsd.hoomd

from shutil import copyfile

import origamitools.mathtools as mathtools
import fileio.origamipdb as PDB
from fileio.origamipdb import REFAAA, REFTTT, REFCCC, REFGGG

from origamisimulations.simulations import RigidBodySimulation, UC3BodySimulation
from origamimodels.models import (
    NucleotideGroupSet, VirtualHelix, Connection,
    NucleotideGroup, Nucleotide, RigidBody
)
from origamimodels import export as _export
from origamimodels import sim_prep as _sim_prep

# Initial layout of insertions. A site with up to INSERT_GAP_MAX inserted
# nucleotides places them inside its 0.34 nm column gap. A longer insertion is
# laid out as a loop: a circle in the lattice plane that leaves the helix at the
# insertion site, pointing away from the centre of the design.
INSERT_GAP_MAX = 2
INSERT_LOOP_SPACING_NM = 0.5
# Paired insertions longer than INSERT_GAP_MAX: True lays them out as a loop,
# False keeps them on the helix axis at INSERT_MIN_SPACING_NM and shifts the
# rest of that helix by the added length.
INSERT_LOOP_PAIRED = True
INSERT_MIN_SPACING_NM = 0.17
# Layouts for an insertion longer than the gap maximum: 'loop' for every site,
# 'axis' keeps paired insertions on the helix axis (unpaired ones still loop),
# 'error' stops before simulation and names the sites.
INSERT_LONG_LAYOUTS = ('loop', 'axis', 'error')

# A single-stranded stretch whose two ends attach to the same rigid body is
# merged into that body when it is this long or shorter. A longer stretch stays
# flexible so it can relax during the rigid-body stage. Set the environment
# variable SS_LOOP_RIGID_MAX to change the limit.
SS_LOOP_RIGID_MAX = int(os.environ.get('SS_LOOP_RIGID_MAX', '40'))


class UnsupportedInsertionError(ValueError):
    '''An insertion that the selected layout policy refuses to place.'''


def describe_insertion_sites(events, limit=8):
    '''One-line listing of insertion sites, longest first.'''
    ordered = sorted(events, key=lambda event: -event['insertion_length'])
    text = ', '.join(
        'helix %d index %d (%d nt, %s)' % (
            event['virtual_helix'], event['base_index'],
            event['insertion_length'],
            'paired' if event['classification'] == 'paired_duplex'
            else 'unpaired')
        for event in ordered[:limit])
    if len(ordered) > limit:
        text += ', and %d more' % (len(ordered) - limit)
    return text


class Origami:
    '''
    Parent DNA origami model  class
    '''

    def __init__(self):
        # Rigid body variables
        self.rigid_bodies                  = []
        self.soft_bodies                   = []
        self.soft_body_segments            = []
        self.num_rigid_bodies              = 0

        # Cadnano parameters
        self.part                          = None
        self.oligos                        = None
        self.strands                       = None
        self.interbody_connections         = []

        # Color map parameters
        self.colors_hex                    = {'base': '#ffffff', 'dummy': '#ff00ff', 'rigidbody.*': '#0066cc'}
        self.colors_rgb                    = {k: self.color_hex_to_rgb(v) for k, v in self.colors_hex.items()}

        # Geometrical parameters
        self.rise_per_bp                   =  1.00
        self.angle_per_bp                  =  360.0/10.5*np.pi/180 # B-DNA solution: 10.5 bp/turn

        self.null_nucleotides_list         = []

        self.nucleotide_list               = []
        self.nucleotide_map                = {}

        self.nucleotide_group_list         = []
        self.nucleotide_group_map          = {}

        # Distance constraints
        self.crossover_distance            = 1.5

        # Coordinates list
        self.coordinates                   = []

        # Coordinates dictionary
        self.center_coordinates            = {}

        # Central ssDNA nucleotides
        self.central_ssDNA_nucleotides     = []

        # Origami dimensions
        self.Lx                            = 0
        self.Ly                            = 0
        self.Lz                            = 0

        self.max_idx                       = 0
        self.max_vh                        = 0

        # vh connectivity map
        self.vh_neighbor_map               = {}

        # Clustering parameters
        self.num_groups_per_set           = 7
        self.radius_per_set               = 1.0

        # Number of inserts/skips
        self.num_inserts                  = {'ssDNA': 0, 'dsDNA': 0}
        self.num_skips                    = {'ssDNA': 0, 'dsDNA': 0}

        # Far-near soft distance cutoff
        self.soft_far_distance_cutoff     = 5.0

        # Origami PDB object
        self.UC3B_PDB                     = None
        self.FULL_PDB                     = None

        # Reference PDB structures
        self.REF_RES                      = {'DA': {'5prime': REFAAA.Fprime_res, 'Int': REFAAA.Int_res, '3prime': REFAAA.Tprime_res},
                                             'DT': {'5prime': REFTTT.Fprime_res, 'Int': REFTTT.Int_res, '3prime': REFTTT.Tprime_res},
                                             'DC': {'5prime': REFCCC.Fprime_res, 'Int': REFCCC.Int_res, '3prime': REFCCC.Tprime_res},
                                             'DG': {'5prime': REFGGG.Fprime_res, 'Int': REFGGG.Int_res, '3prime': REFGGG.Tprime_res}}

        # Number of chains per character
        self.NUM_CHAINS                  = 26

    def set_soft_far_distance_cutoff(self, distance_cutoff=5.0):
        '''
        Set soft far-near distance cutoff
        '''
        self.soft_far_distance_cutoff = distance_cutoff

    def expand_bodies(self, scale=1.0):
        '''
        Expand rigid body and soft segment centers
        '''
        # No-op if scale is 1.0
        if scale == 1.0:
            return

        # 1. Center the origami
        self.center_origami()

        # 2. Initialize the rigid bodies
        for rigid_body in self.rigid_bodies+self.soft_body_segments:
            rigid_body.determine_center_mass()

        # 3. Shift the rigid body centers
        for rigid_body in self.rigid_bodies+self.soft_body_segments:
            # Shift in center of mass
            cmass_shift = (scale-1.0)*rigid_body.center_mass

            for nucleotide_group in rigid_body.nucleotide_groups:
                for direction in [-1, +1]:
                    if nucleotide_group.nucleotides[direction]:
                        nucleotide_group.nucleotides[direction].coordinates["base"] += cmass_shift
                        nucleotide_group.nucleotides[direction].coordinates["phosphate"] += cmass_shift

    def expand_lattice(self, scale=1.0):
        '''
        Expand the lattice by scaling the virtual helix centers
        '''
        # 1. Center the origami
        self.center_origami()

        # 2. Adjust helix centers
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:

                # Get the next nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get the vector from base to phosphate
                base_to_phosphate = (current_nucleotide.coordinates["phosphate"][:2] -
                                     current_nucleotide.coordinates["base"][:2])

                # Scale base positions
                current_nucleotide.coordinates["base"][:2] *= scale

                # Determine the new phosphate position
                current_nucleotide.coordinates["phosphate"][:2] = (current_nucleotide.coordinates["base"][:2] +
                                                                   base_to_phosphate)

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

    def expand_helices(self, scale=1.0):
        '''
        Expand the lattice by scaling the virtual helix diameters keeping the centers fixed
        '''

        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:

                # Get the next nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get the vector from base to phosphate
                base_to_phosphate = (current_nucleotide.coordinates["phosphate"][:2] -
                                     current_nucleotide.coordinates["base"][:2])

                # Determine the new phosphate position
                current_nucleotide.coordinates["phosphate"][:2] = (current_nucleotide.coordinates["base"][:2] +
                                                                   scale*base_to_phosphate)

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

    def set_circularize(self, circular=True):
        '''
        Set circularize scaffold
        '''
        self.circularize = circular

    def set_output_directory(self, input_filename, output_directory=None):
        '''
        Set output directory
        '''

        # Parse input file
        head, tail       = os.path.split(os.path.abspath(input_filename))
        root, ext        = os.path.splitext(tail)

        if output_directory:
            self.output_directory = output_directory
        else:
            # List existing output directories
            potential_directories = list(filter(lambda x: os.path.isdir(x),
                                         glob.glob(head+'/'+root+'_sim_[0-9][0-9][0-9]')))

            # Get the number extensions
            number_extensions = [int(x[-3:]) for x in potential_directories]

            # Get the counter
            output_counter = 1
            if len(number_extensions) > 0:
                output_counter = max(number_extensions)+1

            self.output_directory = head+'/'+root+"_sim_%03d" % (output_counter)

        # Make directory
        os.makedirs(self.output_directory, exist_ok=True)

        # Create numbered subdirectories
        self.dirs = {}
        for subdir in ('1_inputs', '2_logs', '3_snapshots', '4_gsd', '5_pdb', '6_analysis'):
            path = os.path.join(self.output_directory, subdir)
            os.makedirs(path, exist_ok=True)
            self.dirs[subdir] = path

        # Copy input file to 1_inputs/
        copyfile(input_filename, os.path.join(self.dirs['1_inputs'], tail))

    def get_grid_type(self):
        '''
        Get grid type
        '''
        if self.part.getGridType() == 2:
            self.grid_type = 'HONEYCOMB'
        elif self.part.getGridType() == 1:
            self.grid_type = 'SQUARE'
        else:
            self.grid_type = None

    def reset_nucleotide_groups(self):
        '''
        Reser nucleotide groups
        '''
        for nucleotide_group in self.nucleotide_group_list:
            nucleotide_group.visited = False

    def sort_rigid_soft_bodies(self):
        '''
        Sort rigid and soft bodies
        '''
        # Sort nucleotide groups within bodies
        for body in self.rigid_bodies+self.soft_bodies:
            body.sort_nucleotide_groups()

        self.rigid_bodies.sort(key=lambda body: tuple(body.nucleotide_groups[0].key))
        self.soft_bodies.sort(key=lambda body: tuple(body.nucleotide_groups[0].key))

        # Combine the two groups to get all bodies
        self.all_bodies = self.rigid_bodies+self.soft_bodies

    def center_origami(self):
        '''
        Center the structure
        '''
        # 1. Get all the coordinates
        self.coordinates = []
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:

                # Get the next nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get the coordinates
                self.coordinates.append(current_nucleotide.coordinates["phosphate"])
                self.coordinates.append(current_nucleotide.coordinates["base"])

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

        # Make it a numpy array
        self.coordinates = np.array(self.coordinates)

        # Determine center of mass
        self.center_mass = np.mean(self.coordinates, axis=0)

        # 2. Update the coordinates
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:

                # Get the next nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Update the coordinates
                current_nucleotide.coordinates["phosphate"] -= self.center_mass
                current_nucleotide.coordinates["base"]      -= self.center_mass

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

    def determine_box_dimensions(self):
        '''
        Determine origami box dimensions
        '''
        self.Lx = np.max(self.coordinates[:, 0]) - np.min(self.coordinates[:, 0])
        self.Ly = np.max(self.coordinates[:, 1]) - np.min(self.coordinates[:, 1])
        self.Lz = np.max(self.coordinates[:, 2]) - np.min(self.coordinates[:, 2])

        self.Lmax = np.max([self.Lx, self.Ly, self.Lz])

    def depth_first_search(self, start_nucleotide_group):
        '''
        Depth-first-search graph traverse algorithm to find connected components
        '''
        # Initialize the set and stack
        visited, stack = set(), [start_nucleotide_group]
        while stack:
            # Pop the nucleotide group
            new_nucleotide_group = stack.pop()
            if new_nucleotide_group not in visited:
                # Add the nucleotide group to visited list
                visited.add(new_nucleotide_group)

                # Make the nucleotide group visited
                new_nucleotide_group.visited = True

                # Prepare the connections
                connections = new_nucleotide_group.get_rigid_connected_groups()

                # Extend the group with rigid connections
                stack.extend(set(connections) - visited)

        return list(visited)

    def read_oligo(self, oligo):
        '''
        Read oligo from 5' to 3'
        '''
        # Oligo strand generator
        generator = oligo.strand5p().generator3pStrand()
        color_str = oligo.getColor()

        # Create a null nucleotide
        prev_nucleotide = Nucleotide()

        # Add the null nucleotide to null nucleotides list
        self.null_nucleotides_list.append(prev_nucleotide)

        for strand in generator:
            vh     = strand.idNum()
            idx5p  = strand.idx5Prime()
            idx3p  = strand.idx3Prime()

            # -1 if backwards, 1 if fwd
            direction = -1 + 2*strand.isForward()

            # Update maximum indexes for vh and idx
            if vh    > self.max_vh:
                self.max_vh = vh

            if idx5p > self.max_idx:
                self.max_idx = idx5p

            if idx3p > self.max_idx:
                self.max_idx = idx3p

            for idx in range(idx5p, idx3p + direction, direction):
                # Create new nucleotide
                new_nucleotide           = Nucleotide()
                new_nucleotide.vh        = vh
                new_nucleotide.idx       = idx
                new_nucleotide.direction = direction
                new_nucleotide.strand    = strand
                new_nucleotide.oligo     = oligo
                new_nucleotide.insert    = 0
                new_nucleotide.color_rgb = self.color_hex_to_rgb(color_str)
                new_nucleotide.key       = (vh, idx, direction)
                new_nucleotide.origami   = self

                # Read and assign coordinates
                coordinates = self.get_coordinates(vh, idx)
                new_nucleotide.coordinates['phosphate'] = coordinates[direction].copy()
                new_nucleotide.coordinates['base']      = coordinates[0].copy()

                new_nucleotide.coordinates_preshift['phosphate'] = coordinates[direction].copy()
                new_nucleotide.coordinates_preshift['base']      = coordinates[0].copy()

                # Store center coordinates
                self.center_coordinates[(vh, idx)] = coordinates[0].copy()

                # Determine skips and inserts
                if strand.hasInsertionAt(idx):
                    new_nucleotide.insert = strand.insertionLengthBetweenIdxs(idx, idx)

                # Make the connections
                prev_nucleotide.next_nucleotide = new_nucleotide
                new_nucleotide.prev_nucleotide  = prev_nucleotide

                # Record the nucleotide in nucleotide map
                self.nucleotide_map[(vh, idx, direction)] = new_nucleotide

                # Update the nucleotides
                prev_nucleotide = new_nucleotide

    def cluster_nucleotide_groups(self):
        '''
        Cluster nucleotide groups in to rigid and soft bodies using depth-first-search
        '''

        # Valid nucleotide group list
        valid_nucleotide_group_list = [nucleotide_group for nucleotide_group in self.nucleotide_group_list
                                       if nucleotide_group.valid]

        # Sort nucleotide group list
        valid_nucleotide_group_list.sort(key=lambda group: group.key)

        # initialize the numbers and the lists
        self.num_rigid_bodies = 0

        self.rigid_bodies = []
        self.ssDNA_bodies = []

        # Reset the visit status of nucleotide groups
        self.reset_nucleotide_groups()

        # Go through each nucleotide group to distinguish between
        for nucleotide_group in valid_nucleotide_group_list:

            # If nucleotide is visited, skip
            if nucleotide_group.visited:
                continue

            # Return the connected sub-group
            visited_group_list = self.depth_first_search(nucleotide_group)

            # Create the body and assign the rigid body number
            new_rigid_body = RigidBody()
            new_rigid_body.nucleotide_groups = visited_group_list
            new_rigid_body.rigid_body_num = -1

            # Assign origami to rigid body
            new_rigid_body.origami = self

            # Determine rigid body type
            if len(visited_group_list) > 1:

                # Assign body type
                new_rigid_body.type = 'dsDNA'

                # Add rigid body to the list
                self.rigid_bodies.append(new_rigid_body)

                # Assign rigid body number
                new_rigid_body.rigid_body_num = self.num_rigid_bodies

                # Update rigid body number
                self.num_rigid_bodies += 1
            else:
                # Assign body type
                new_rigid_body.type = 'ssDNA'

                # Add rigid body to ssDNA list
                self.ssDNA_bodies.append(new_rigid_body)

            # Assign nucleotide groups to rigid body
            new_rigid_body.assign_rigid_body_to_nucleotide_groups()

    def initialize_rigid_bodies(self):
        '''
        Initialize rigid bodies
        '''
        for rigid_body in self.rigid_bodies+self.soft_bodies:
            rigid_body.initialize()

    def count_interbody_connections(self):
        """Count soft constraints whose endpoints belong to different bodies.

        This mirrors ``sim_prep.prepare_rb_harmonic_bonds`` before particle
        IDs exist. Multiple disconnected DNA components can produce several
        rigid bodies without producing an interbody bond. This count remains a
        diagnostic only: automatic routing still minimizes every topology with
        more than one detected rigid body.
        """
        count = 0
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:
                current_nucleotide = previous_nucleotide.next_nucleotide
                connection = current_nucleotide.forward_connection
                if connection and connection.type == 'soft':
                    current_body = connection.current_nucleotide.rigid_body
                    next_body = connection.next_nucleotide.rigid_body
                    if current_body is not next_body:
                        count += 1
                previous_nucleotide = current_nucleotide
        return count

    def resolve_rigid_body_protocol(self, requested_protocol):
        """Resolve automatic RB routing from the ingested body topology.

        ``cluster_nucleotide_groups`` is the source of truth for the rigid-body
        count.  A design with zero or one rigid body needs no inter-body
        relaxation, while every multi-body design sent through ``auto`` must
        enter the full RB minimization protocol.  Explicit non-auto protocols
        remain available for controlled protocol experiments.
        """
        detected_count = len(self.rigid_bodies)
        if detected_count != self.num_rigid_bodies:
            raise RuntimeError(
                'Rigid-body topology count mismatch: num_rigid_bodies=%d, '
                'len(rigid_bodies)=%d' %
                (self.num_rigid_bodies, detected_count))

        if requested_protocol == 'auto':
            if detected_count <= 1:
                return 'skip', 'single-rigid-body-fast-path'
            return 'minimize', 'multi-rigid-body-detected'
        if requested_protocol == 'skip':
            return 'skip', 'requested'
        return requested_protocol, 'requested-explicit-protocol'

    def assign_ssDNA_cluster_groups(self):
        # Initialize lists and values
        self.soft_bodies        = []
        self.soft_body_segments = []
        self.num_soft_bodies    = 0

        # 1. Reset nucleotide groups visit label
        self.reset_nucleotide_groups()

        # 2. Determine if the soft bodies are on a loop within a rigid body
        for ssDNA_body in self.ssDNA_bodies:

            # Initialize stacks
            group_stack = []

            # Get nucleotide group
            nucleotide_group = ssDNA_body.nucleotide_groups[0]

            # If nucleotide group is visited, skip
            if nucleotide_group.visited:
                continue

            # Get the nucleotide
            nucleotide = nucleotide_group.nucleotides[-1] or nucleotide_group.nucleotides[+1]

            # Add group to stack
            group_stack.append(nucleotide.nucleotide_group)

            # Make the current group visited
            nucleotide.nucleotide_group.visited = True

            # Get the reverse connection
            reverse_connection = nucleotide.reverse_connection

            # Get the current nucleotide
            if reverse_connection:
                current_nucleotide = reverse_connection.next_nucleotide
            else:
                current_nucleotide = nucleotide.prev_nucleotide

            # Termini rigid body
            rigid_body_5p = None
            rigid_body_3p = None

            # Move in reverse direction
            while(current_nucleotide and current_nucleotide.nucleotide_group and
                  not current_nucleotide.nucleotide_group.visited and
                  current_nucleotide.nucleotide_group.type == 'ssDNA'):

                # Add current nucleotide group list
                group_stack.append(current_nucleotide.nucleotide_group)

                # Make the nucleotide group visited
                current_nucleotide.nucleotide_group.visited = True

                # Get reverse connection
                reverse_connection = current_nucleotide.reverse_connection

                # Update current nucleotide
                if reverse_connection:
                    current_nucleotide = reverse_connection.next_nucleotide
                else:
                    current_nucleotide = current_nucleotide.prev_nucleotide

            # Get 5p rigid body
            if current_nucleotide:
                rigid_body_5p = current_nucleotide.rigid_body

            # Get forward connection
            forward_connection = nucleotide.forward_connection

            # Update current nucleotide
            if forward_connection:
                current_nucleotide = forward_connection.next_nucleotide
            else:
                current_nucleotide = nucleotide.next_nucleotide

            # Move in forward direction
            while(current_nucleotide and current_nucleotide.nucleotide_group and
                  not current_nucleotide.nucleotide_group.visited and
                  current_nucleotide.nucleotide_group.type == 'ssDNA'):

                # Add current nucleotide group to list
                group_stack.append(current_nucleotide.nucleotide_group)

                # Make the nucleotide group visited
                current_nucleotide.nucleotide_group.visited = True

                # Get forward connection
                forward_connection = current_nucleotide.forward_connection

                # Update current nucleotide
                if forward_connection:
                    current_nucleotide = forward_connection.next_nucleotide
                else:
                    current_nucleotide = current_nucleotide.next_nucleotide

            # Get 3p rigid body
            if current_nucleotide:
                rigid_body_3p = current_nucleotide.rigid_body

            # This is a loop, add nucleotide groups to list
            closed_loop = bool(rigid_body_5p and rigid_body_3p and rigid_body_5p == rigid_body_3p)
            long_loop = closed_loop and len(group_stack) > SS_LOOP_RIGID_MAX
            if long_loop:
                print('[ss-loop] %d-nt single-stranded loop kept flexible (limit %d)'
                      % (len(group_stack), SS_LOOP_RIGID_MAX))
            if(not long_loop and (closed_loop or
               (rigid_body_5p is None and rigid_body_3p) or (rigid_body_5p and rigid_body_3p is None))):

                # Get the rigid body and add new groups to list
                rigid_body = rigid_body_5p or rigid_body_3p
                rigid_body.nucleotide_groups.extend(group_stack)

                # Update the membership of nucleotide groups
                rigid_body.assign_rigid_body_to_nucleotide_groups()
            else:
                new_soft_bodies = [group.rigid_body for group in group_stack]

                # Create new soft body segment
                new_soft_body_segment = RigidBody()
                new_soft_body_segment.nucleotide_groups = [group.rigid_body.nucleotide_groups[0] for group in group_stack]
                self.soft_body_segments.append(new_soft_body_segment)

                # Extend soft bodies
                self.soft_bodies.extend(new_soft_bodies)
                self.num_soft_bodies += len(new_soft_bodies)

    def prepare_RB_particle_colors(self, N):
        '''
        Returns np array of colormap values, indexed by particle_id.
        Base, dummy, and rigidbody.* particles are assigne default colors.
        Phosphate particles get their nucleotide's original oligo color.
        '''
        # initialize list of size N, the hoomd snapshot particle count
        particle_colors_rgb = [(0.0, 0.0, 0.0) for i in range(N)]

        # assign default color for RB center particles
        for rigid_body in self.rigid_bodies:
            rb_center_pid = rigid_body.sim_rigid_body_id
            particle_colors_rgb[rb_center_pid] = self.colors_rgb['rigidbody.*']

        # assign default color for RB dummy particle
        dummy_pid = self.RB_simulation.dummy_particle_id
        particle_colors_rgb[dummy_pid] = self.colors_rgb['dummy']

        # set default color for base particle
        base_color_rgb = self.colors_rgb['base']

        # assign base and phosphate colors
        for prev_nuc in self.null_nucleotides_list:
            while prev_nuc.next_nucleotide:
                curr_nuc = prev_nuc.next_nucleotide  # Get current nucleotide
                phos_pid = curr_nuc.RB_sim_particle_ids["phosphate"]
                base_pid = curr_nuc.RB_sim_particle_ids["base"]
                particle_colors_rgb[phos_pid] = curr_nuc.color_rgb
                particle_colors_rgb[base_pid] = base_color_rgb
                prev_nuc = curr_nuc

        # convert to numpy array
        np_particle_colors_rgb = np.array(particle_colors_rgb, dtype=np.float32)
        return np_particle_colors_rgb

    def prepare_CG_particle_colors(self, N):
        '''
        Returns np array of colormap values, indexed by particle_id.
        Phosphate particles are assigned their nucleotide's original oligo color.
        Base particles are assigned the default base color.
        '''
        # initialize list of size N, the hoomd snapshot particle count
        particle_colors_rgb = [(0.0, 0.0, 0.0) for i in range(N)]

        base_color_rgb = self.colors_rgb['base']

        for prev_nuc in self.null_nucleotides_list:
            while prev_nuc.next_nucleotide:
                curr_nuc = prev_nuc.next_nucleotide  # Get current nucleotide
                phos_pid = curr_nuc.UC3B_sim_particle_ids["phosphate"]
                base_pid = curr_nuc.UC3B_sim_particle_ids["base"]
                particle_colors_rgb[phos_pid] = curr_nuc.color_rgb
                particle_colors_rgb[base_pid] = base_color_rgb
                prev_nuc = curr_nuc

        # convert to numpy array
        np_particle_colors_rgb = np.array(particle_colors_rgb, dtype=np.float32)
        return np_particle_colors_rgb

    def prepare_CG_particle_cadnano_map(self, N):
        '''
        Build per-particle cadnano metadata arrays for GSD logging.

        Returns dict of arrays keyed by GSD log name:
          particles/cadnano_vh:  int16[N]  - virtual helix ID (-1 if unmapped)
          particles/cadnano_idx: int16[N]  - base index along helix
          particles/cadnano_dir: int8[N]   - strand direction (+1/-1, 0 for shared base)
          particles/is_dsdna:    uint8[N]  - 1 if dsDNA, 0 if ssDNA
        '''
        vh_arr  = np.full(N, -1, dtype=np.int16)
        idx_arr = np.full(N, -1, dtype=np.int16)
        dir_arr = np.zeros(N, dtype=np.int8)
        ds_arr  = np.zeros(N, dtype=np.uint8)

        for pid, nuc_list in self.UC3B_simulation.map2origami.items():
            if pid >= N:
                continue
            nuc = nuc_list[0]
            vh_arr[pid]  = nuc.vh
            idx_arr[pid] = nuc.idx
            dir_arr[pid] = nuc.direction

            # Base beads shared by two nucleotides (fwd + rev) are dsDNA
            if len(nuc_list) == 2:
                dir_arr[pid] = 0  # shared base bead
                ds_arr[pid] = 1
            elif len(nuc_list) == 1:
                # Phosphate bead — check if nucleotide group is dsDNA
                if nuc.nucleotide_group and nuc.nucleotide_group.type == 'dsDNA':
                    ds_arr[pid] = 1

        return {
            'particles/cadnano_vh':  vh_arr,
            'particles/cadnano_idx': idx_arr,
            'particles/cadnano_dir': dir_arr,
            'particles/is_dsdna':    ds_arr,
        }

    def color_hex_to_rgb(self, color_str):
        '''
        Converts color hex-code string into a tuple of float RGB values (0.0-1.0)
        For example, "#0066cc" -> (0.0, 0.4, 0.8)
        '''
        # Convert the string to integer, base 16
        color_int = int(color_str.replace("#", ""), 16)
        # Use bitwise operations to extract each channel, normalize to 0.0-1.0
        r = ((color_int >> 16) & 0xFF) / 255.0
        g = ((color_int >> 8) & 0xFF) / 255.0
        b = (color_int & 0xFF) / 255.0
        return r, g, b

    def read_oligos(self):
        '''
        Read all the oligos
        '''

        # Initialize maximum indexes for vh and idx
        self.max_vh  = 0
        self.max_idx = 0

        for oligo in self.oligos:
            self.read_oligo(oligo)

    def apply_extreme_insertion_policy(
            self, threshold=150, policy='omit-unpaired'):
        """Classify extreme insertions and optionally omit unpaired loops.

        caDNAno records one insertion length per virtual-helix slot. When only
        one strand occupies that slot, the inserted nucleotides form an
        unpaired ssDNA loop; when both strands occupy it, the insertion is a
        duplex extension and must remain part of the represented structure.
        The default 150-nt boundary follows the measured corpus gap between
        the largest ordinary insertion (144 nt) and the extreme cohort
        (168--260 nt).
        """
        threshold = int(threshold)
        if threshold < 1:
            raise ValueError('extreme insertion threshold must be positive')
        if policy not in ('route-ssdna', 'omit-unpaired'):
            raise ValueError(
                'extreme insertion policy must be route-ssdna or '
                'omit-unpaired')

        sites = {}
        for key, nucleotide in self.nucleotide_map.items():
            if len(key) != 3 or nucleotide.insert < threshold:
                continue
            sites.setdefault((nucleotide.vh, nucleotide.idx), []).append(
                nucleotide)

        events = []
        for (vh, idx), nucleotides in sorted(sites.items()):
            lengths = [int(nucleotide.insert) for nucleotide in nucleotides]
            paired = (
                len({nucleotide.direction for nucleotide in nucleotides}) > 1)
            classification = 'paired_duplex' if paired else 'unpaired_ssdna'
            action = 'retained'
            if policy == 'omit-unpaired' and not paired:
                for nucleotide in nucleotides:
                    nucleotide.insert = 0
                action = 'omitted'
            events.append({
                'virtual_helix': int(vh),
                'base_index': int(idx),
                'insertion_length': max(lengths),
                'represented_nucleotides': sum(lengths),
                'strand_count': len(nucleotides),
                'classification': classification,
                'action': action,
            })

        report = {
            'schema': 'origamisim.extreme_insertion_policy/v1',
            'threshold_nt': threshold,
            'policy': policy,
            'detected_sites': len(events),
            'detected_nucleotides': sum(
                event['represented_nucleotides'] for event in events),
            'omitted_sites': sum(
                event['action'] == 'omitted' for event in events),
            'omitted_nucleotides': sum(
                event['represented_nucleotides'] for event in events
                if event['action'] == 'omitted'),
            'retained_paired_sites': sum(
                event['classification'] == 'paired_duplex' for event in events),
            'events': events,
        }
        self.extreme_insertion_report = report
        return report

    def count_skips_inserts(self):
        '''
        Count skips and inserts
        '''
        self.num_skips   = {'ssDNA': 0, 'dsDNA': 0}
        self.num_inserts = {'ssDNA': 0, 'dsDNA': 0}

        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:
                # Get current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get current group type
                group_type = current_nucleotide.nucleotide_group.type

                # Skip
                if current_nucleotide.insert == -1:
                    self.num_skips[group_type] += 1

                else:
                    self.num_inserts[group_type] += current_nucleotide.insert

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

        # Divide the dsDNA counts by 2, since each dsDNA skip/insert is counted twice
        self.num_skips['dsDNA'] /= 2
        self.num_inserts['dsDNA'] /= 2

    def get_dsDNA_skips_inserts(self):
        '''
        Get total number of dsDNA skips and inserts
        '''
        return self.num_skips['dsDNA']+self.num_inserts['dsDNA']

    def create_nucleotide_groups(self):
        '''
        Create nucleotide groups
        '''
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:

                # Get the next nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get the map key
                current_key        = current_nucleotide.key

                # Current vh
                current_vh         = current_nucleotide.vh

                # Current idx
                current_idx        = current_nucleotide.idx

                # Current direction
                current_direction  = current_nucleotide.direction

                # Nucleotide group key
                group_key          = (current_key[0], current_key[1])

                # Update the current nucleotide
                previous_nucleotide = current_nucleotide

                # Check if the dsDNA group already exists
                if group_key in self.nucleotide_group_map:
                    new_nucleotide_group      = self.nucleotide_group_map[group_key]
                    new_nucleotide_group.type = 'dsDNA'
                else:
                    new_nucleotide_group      = NucleotideGroup()
                    new_nucleotide_group.key  = group_key
                    new_nucleotide_group.type = 'ssDNA'
                    new_nucleotide_group.vh   = current_vh
                    new_nucleotide_group.idx  = current_idx

                    # Add nucleotide group to group list
                    self.nucleotide_group_list.append(new_nucleotide_group)

                    # Assign the dsDNA group to nucleotide group map
                    self.nucleotide_group_map[group_key] = new_nucleotide_group

                    # Assign center base
                    new_nucleotide_group.base_coordinate = current_nucleotide.coordinates['base']

                # Assign the nucleotides and nucleotide groups
                new_nucleotide_group.nucleotides[current_direction] = current_nucleotide
                current_nucleotide.nucleotide_group = new_nucleotide_group

    def incorporate_skips(self):
        '''
        Incorporate skips in the connection graph
        '''
        # Count number of consecutive skips
        skip_counter = 0

        # Iterate over every nucleotide
        for previous_nucleotide in self.null_nucleotides_list:

            # Keep the non skip nucleotide
            non_skip_nucleotide = previous_nucleotide

            while previous_nucleotide.next_nucleotide:

                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Check current if current nucleotide has skip
                if not current_nucleotide.insert == -1:
                    # Store the non skip nucleotide
                    non_skip_nucleotide = current_nucleotide

                    # Update previous nucleotide
                    previous_nucleotide = current_nucleotide

                    # Reset skip counter
                    skip_counter = 0

                    continue

                # Update skip counter
                skip_counter += 1

                # Connect previous nucleotide to next nucleotide
                non_skip_nucleotide.next_nucleotide                = current_nucleotide.next_nucleotide

                if current_nucleotide.next_nucleotide:
                    current_nucleotide.next_nucleotide.prev_nucleotide = non_skip_nucleotide

                non_skip_nucleotide.skips_to_next_nucleotide       = skip_counter

                # Make current nucleotide and nucleotide group invalid
                current_nucleotide.valid = False
                current_nucleotide.nucleotide_group.valid = False

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

    def shrink_helices(self, scale=0.95):
        '''
        Shrink helice diamters to prevent phosphates colliding prior to simulation
        '''
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:

                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Shrink diameter
                current_nucleotide.shrink_diameter(scale)

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

    def incorporate_inserts(self):
        '''
        Incorporate inserts
        '''

        # Per-helix insert shift vectors. Unpaired ssDNA insertions are loops
        # between fixed lattice slots and must not translate every downstream
        # helix. Duplex insertions extend only their own virtual helix.
        self.insert_shift_vector = {}

        # Centre of the design in the lattice plane, for loop directions
        _xy = [n.coordinates['base'][:2] for n in
               getattr(self, 'nucleotide_list', [])
               if n.coordinates.get('base') is not None]
        _centre_xy = np.mean(_xy, axis=0) if _xy else np.zeros(2)

        _gap_max = int(getattr(self, 'insert_gap_max', INSERT_GAP_MAX))
        _long_layout = getattr(
            self, 'insert_long_layout',
            'loop' if INSERT_LOOP_PAIRED else 'axis')
        if _gap_max < 1:
            raise ValueError('insertion gap maximum must be at least 1')
        if _long_layout not in INSERT_LONG_LAYOUTS:
            raise ValueError(
                'long-insertion layout must be one of %s'
                % ', '.join(INSERT_LONG_LAYOUTS))
        _events = {}

        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:
                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get current direction
                current_direction = current_nucleotide.direction

                # Get current nucleotide group
                current_nucleotide_group  = current_nucleotide.nucleotide_group

                # Check current if current nucleotide has insert
                if not current_nucleotide.insert > 0:
                    # Update previous nucleotide
                    previous_nucleotide = current_nucleotide
                    continue

                # Get next nucleotide
                next_nucleotide = current_nucleotide.next_nucleotide

                # Get vh and idx for the current nucleotide
                current_vh  = current_nucleotide.vh
                current_idx = current_nucleotide.idx

                # Add a paired insertion to this virtual helix's axial shift.
                # max_idx is the largest inclusive caDNAno base index, so a
                # terminal insertion needs an array entry at max_idx itself.
                _n_ins = current_nucleotide.insert
                _paired = current_nucleotide_group.type == 'dsDNA'
                _as_loop = (_n_ins > _gap_max
                            and (_long_layout != 'axis' or not _paired))
                _event = _events.setdefault(
                    (int(current_vh), int(current_idx)), {
                        'virtual_helix': int(current_vh),
                        'base_index': int(current_idx),
                        'insertion_length': int(_n_ins),
                        'strand_count': 0,
                    })
                _event['strand_count'] += 1
                _event['classification'] = (
                    'paired_duplex' if _paired else 'unpaired_ssdna')
                _event['layout'] = (
                    'loop' if _as_loop
                    else 'gap' if _n_ins <= _gap_max else 'axis')
                if _as_loop:
                    # Loop: nothing downstream moves
                    _site = current_nucleotide.coordinates['base'].copy()
                    _radial = _site[:2] - _centre_xy
                    _norm = np.linalg.norm(_radial)
                    _radial = (_radial/_norm if _norm > 1e-6
                               else np.array([1.0, 0.0]))
                    _tangent = np.array([-_radial[1], _radial[0]])
                    _radius = (_n_ins + 1)*INSERT_LOOP_SPACING_NM/(2*np.pi)
                    _prev_offset = np.zeros(3)
                elif _n_ins <= _gap_max:
                    # Inside the column gap: nothing downstream moves
                    _ins_step = 0.34/(_n_ins + 1)
                else:
                    # On the helix axis; the rest of the helix shifts by the
                    # length that no longer fits in the gap.
                    _ins_step = INSERT_MIN_SPACING_NM
                    shift_vector = self.insert_shift_vector.setdefault(
                        current_vh, np.zeros(self.max_idx + 1))
                    shift_vector[current_idx] = max(
                        shift_vector[current_idx],
                        (_n_ins + 1)*_ins_step - 0.34)
                if _paired:
                    self.insert_shift_vector.setdefault(
                        current_vh, np.zeros(self.max_idx + 1))

                # Create new nucleotides
                for i in range(current_nucleotide.insert):

                    # Insert id
                    insert_id = i+1

                    # Nucleotide key
                    nucleotide_key = (current_vh, current_idx, current_direction, insert_id)

                    # Nucleotide group key
                    nucleotide_group_key = (current_vh, current_idx, insert_id)

                    # Create forward and reverse nucleotides
                    new_forward_nucleotide = Nucleotide()
                    new_forward_nucleotide.vh  = current_vh
                    new_forward_nucleotide.idx = current_idx
                    new_forward_nucleotide.direction = current_direction
                    new_forward_nucleotide.insert    = 0
                    new_forward_nucleotide.key       = nucleotide_key
                    new_forward_nucleotide.coordinates['phosphate'] = current_nucleotide.coordinates['phosphate'].copy()
                    new_forward_nucleotide.coordinates['base']      = current_nucleotide.coordinates['base'].copy()
                    new_forward_nucleotide.origami = self
                    new_forward_nucleotide.oligo   = current_nucleotide.oligo
                    new_forward_nucleotide.color_rgb = current_nucleotide.color_rgb

                    # Place the inserted nucleotide
                    if _as_loop:
                        _theta = 2*np.pi*insert_id/(_n_ins + 1)
                        _offset = np.zeros(3)
                        _offset[:2] = _radius*((1 - np.cos(_theta))*_radial
                                               + np.sin(_theta)*_tangent)
                        _offset[2] = 0.34*insert_id/(_n_ins + 1)
                        _delta = _offset - _prev_offset
                        _prev_offset = _offset
                    else:
                        _delta = np.array([0.0, 0.0, _ins_step])
                    new_forward_nucleotide.coordinates['phosphate'] += _delta
                    new_forward_nucleotide.coordinates['base']      += _delta

                    # Create nucleotide group and make assignments
                    if nucleotide_group_key in self.nucleotide_group_map:
                        new_nucleotide_group      = self.nucleotide_group_map[nucleotide_group_key]
                        new_nucleotide_group.type = 'dsDNA'
                    else:
                        new_nucleotide_group      = NucleotideGroup()
                        new_nucleotide_group.type = 'ssDNA'
                        new_nucleotide_group.key  = nucleotide_group_key
                        new_nucleotide_group.vh   = current_vh
                        new_nucleotide_group.idx  = current_idx

                        # Assign center base coordinate
                        new_nucleotide_group.base_coordinate = new_forward_nucleotide.coordinates['base']

                        # Add nucleotide group to map
                        self.nucleotide_group_map[new_nucleotide_group.key] = new_nucleotide_group
                        self.nucleotide_group_list.append(new_nucleotide_group)

                        # Add nucleotide group to inserted group list
                        current_nucleotide_group.inserted_groups.append(new_nucleotide_group)

                    # Make nucleotide group and nucleotide assignments
                    new_forward_nucleotide.nucleotide_group  = new_nucleotide_group
                    new_nucleotide_group.nucleotides[current_direction] = new_forward_nucleotide

                    # Make the connections for forward nucleotide
                    if current_direction == 1:
                        current_nucleotide.next_nucleotide     = new_forward_nucleotide
                        new_forward_nucleotide.prev_nucleotide = current_nucleotide
                    else:
                        current_nucleotide.prev_nucleotide     = new_forward_nucleotide
                        new_forward_nucleotide.next_nucleotide = current_nucleotide

                    # Update current nucleotide
                    current_nucleotide = new_forward_nucleotide

                    # Add the new nucleotides and the new group to the list
                    self.nucleotide_list.append(new_forward_nucleotide)

                    # Add the new nucleotides and the new group to the maps
                    self.nucleotide_map[new_forward_nucleotide.key]     = new_forward_nucleotide

                # Pull out the original current nucleotide to update the original previous nucleotide
                new_current_nucleotide = previous_nucleotide.next_nucleotide

                # Make the final connections
                if current_direction == 1:
                    current_nucleotide.next_nucleotide  = next_nucleotide
                    if next_nucleotide:
                        next_nucleotide.prev_nucleotide     = current_nucleotide
                else:
                    current_nucleotide.prev_nucleotide  = previous_nucleotide
                    if previous_nucleotide:
                        previous_nucleotide.next_nucleotide = current_nucleotide

                # Update previous nucleotide
                previous_nucleotide = new_current_nucleotide

        _events = [_events[key] for key in sorted(_events)]
        _long = [event for event in _events
                 if event['insertion_length'] > _gap_max]
        self.insertion_layout_report = {
            'schema': 'origamisim.insertion_layout/v1',
            'gap_max_nt': _gap_max,
            'long_layout': _long_layout,
            'insertion_sites': len(_events),
            'long_sites': len(_long),
            'longest_nt': max(
                [event['insertion_length'] for event in _events], default=0),
            'events': _long,
        }
        if _long and _long_layout == 'error':
            raise UnsupportedInsertionError(
                '%d insertion site(s) exceed %d nt: %s' % (
                    len(_long), _gap_max, describe_insertion_sites(_long)))

    def shift_nucleotides(self):
        '''
        Shift nucleotides using insert vector
        '''
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:

                # Get the current nucleotide
                current_nucleotide           = previous_nucleotide.next_nucleotide

                # Determine shift in z-direction
                shift_vector = self.insert_shift_vector.get(
                    current_nucleotide.vh)
                if shift_vector is None:
                    current_nucleotide.shift_z = 0.0
                else:
                    current_nucleotide.shift_z = float(
                        np.sum(shift_vector[:current_nucleotide.idx]))

                # Shift the coordinates
                current_nucleotide.coordinates['phosphate'][2] += current_nucleotide.shift_z
                current_nucleotide.coordinates['base'][2]      += current_nucleotide.shift_z

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

    def create_vh_neighbor_map(self):
        '''
        Create vh neighbor map
        '''

        # Initilaize vh neighbormap
        self.vh_neighbor_map = {}

        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:
                # Get the current nucleotide
                current_nucleotide  = previous_nucleotide.next_nucleotide

                # Get the vh
                current_vh          = current_nucleotide.vh

                # Current idx
                current_idx         = current_nucleotide.idx

                # Current xy
                current_xy          = current_nucleotide.coordinates['base'][:2]

                # Next nucleotide
                next_nucleotide     = current_nucleotide.next_nucleotide

                # Assign previous nucleotide
                previous_nucleotide = current_nucleotide

                # Abort if next nucleotide doesn't exist
                if next_nucleotide is None:
                    continue

                # Get the vh
                next_vh             = next_nucleotide.vh

                # Get the idx
                next_idx            = next_nucleotide.idx

                # Next xy
                next_xy             = next_nucleotide.coordinates['base'][:2]

                # If the vh is same
                if current_vh == next_vh:
                    continue

                # Initialize the sets if necessary
                if current_vh not in self.vh_neighbor_map.keys():
                    self.vh_neighbor_map[current_vh] = set()
                if next_vh not in self.vh_neighbor_map.keys():
                    self.vh_neighbor_map[next_vh]    = set()

                # Add to connectivity map
                if current_idx == next_idx and mathtools.eular_distance(current_xy, next_xy) < 2.5:
                    self.vh_neighbor_map[current_vh].add(next_vh)
                    self.vh_neighbor_map[next_vh].add(current_vh)

    def is_crossover(self, current_key=None, neighbor_key=None):
        '''
        Check if the connection is crossover
        '''

        # Get the current and neighbor keys
        if current_key and neighbor_key:
            current_idNum, current_idx, current_direction = current_key[:3]
            neighbor_idNum, neighbor_idx, neighbor_direction = neighbor_key[:3]
        else:
            return False

        # Determine index ids
        if current_direction == -1 and neighbor_direction == +1:
            list_index = 1
            direction_index = 1
        elif current_direction == +1 and neighbor_direction == -1:
            list_index = 2
            direction_index = 0
        else:
            return False

        # Get neighbor list
        neighbor_lists, pairs = self.part.potentialCrossoverMap(current_idNum, current_idx)

        # Check if the neighbor vh exists
        if neighbor_idNum not in neighbor_lists:
            return False

        # Check if the neighbor is in the list
        results = [item[0] == current_idx and neighbor_idx in item[list_index]
                   for item in neighbor_lists[neighbor_idNum][direction_index]]

        # Return true if the sum is more than 1
        if sum(results) > 0:
            return True
        else:
            return False

    def create_connections(self):
        '''
        Create nucleotide group connections
        '''
        for previous_nucleotide in self.null_nucleotides_list:
            # Get current oligo
            current_oligo = previous_nucleotide.next_nucleotide.oligo

            # Get the oligo state circular/broken
            circular_oligo = current_oligo.isCircular()

            # Get the first nucleotide
            first_nucleotide = previous_nucleotide.next_nucleotide

            while previous_nucleotide.next_nucleotide:

                # Get the current nucleotide
                current_nucleotide           = previous_nucleotide.next_nucleotide

                # Current nucleotide group
                current_nucleotide_group     = current_nucleotide.nucleotide_group

                # Next nucleotide
                next_nucleotide              = current_nucleotide.next_nucleotide

                # Update previous nucleotide
                previous_nucleotide          = current_nucleotide

                # Abort if next nucleotide doesn't exist
                if next_nucleotide is None:
                    if circular_oligo:
                        next_nucleotide = first_nucleotide
                    else:
                        continue

                # Next nucleotide group
                next_nucleotide_group        = next_nucleotide.nucleotide_group

                # Next nucleotide group
                next_nucleotide_group        = next_nucleotide.nucleotide_group

                # Make forward connection
                forward_connection = Connection()
                forward_connection.current_nucleotide       = current_nucleotide
                forward_connection.current_nucleotide_group = current_nucleotide_group

                forward_connection.next_nucleotide_group    = next_nucleotide_group
                forward_connection.next_nucleotide          = next_nucleotide

                forward_connection.nucleotide_direction     = current_nucleotide.direction
                forward_connection.strand_direction         = '5pto3p'

                # Keep number of skips on the path to next nucleotide
                forward_connection.skip_difference          = current_nucleotide.skips_to_next_nucleotide

                # Determine connection properties
                forward_connection.determine_connection_code()
                forward_connection.determine_connection_type()

                # Assign the connection to current nucleotide
                current_nucleotide.forward_connection      = forward_connection

                # Make reverse connection
                reverse_connection = Connection()
                reverse_connection.current_nucleotide       = next_nucleotide
                reverse_connection.current_nucleotide_group = next_nucleotide_group

                reverse_connection.next_nucleotide_group    = current_nucleotide_group
                reverse_connection.next_nucleotide          = current_nucleotide

                reverse_connection.nucleotide_direction     = next_nucleotide.direction
                reverse_connection.strand_direction         = '3pto5p'

                # Keep number of skips on the path to previous nucleotide
                reverse_connection.skip_difference          = current_nucleotide.skips_to_next_nucleotide

                # Determine connection properties
                reverse_connection.determine_connection_code()
                reverse_connection.determine_connection_type()

                # Assign the connection to current nucleotide
                next_nucleotide.reverse_connection       = reverse_connection

                # Add the forward connection to current nucleotide group
                current_nucleotide_group.connections.append(forward_connection)
                current_nucleotide_group.forward_connections.append(forward_connection)

                # Add the reverse connection to next nucleotide group
                next_nucleotide_group.reverse_connections.append(reverse_connection)
                next_nucleotide_group.connections.append(reverse_connection)

    def get_oligos(self):
        '''
        Get oligos
        '''
        self.oligos = list(self.part.oligos())

        # In place sort based on vh and idx5p and oligo direction
        self.oligos.sort(key=lambda x: (x.strand5p().idNum(), x.strand5p().idx5Prime(), int(x.strand5p().isForward())))

        return self.oligos

    def get_scaffolds(self):
        '''
        Get scaffolds
        '''
        self.scaffolds = []

        # Iterate over oligos
        for oligo in self.oligos:
            strand5p  = oligo.strand5p()
            vh        = strand5p.idNum()
            isForward = strand5p.isForward()

            # Scaffold criteria: (forward and even-number helix) or (reverse and odd-number helix)
            if int(isForward) + vh % 2 == 1:
                self.scaffolds.append(oligo)

    def check_interbody_connections(self, cutoff_dist=2.0):
        '''
        Check if there is any topological bottleneck with the interbody connections
        '''
        for connection in self.interbody_connections:
            # Get the phosphate coordinates for interbody connection
            base1 = connection.current_nucleotide.coordinates["base"]
            base2 = connection.next_nucleotide.coordinates["base"]

            # Check only the far contacts
            if connection.is_near_contact():
                continue

            # Get connection length
            connection_length = mathtools.vector_length(base2-base1)

            for rigid_body in self.rigid_bodies:
                norm_dist, proj_dist = mathtools.dist_to_vec(rigid_body.coordinates, base1, base2)
                valid = (norm_dist <= cutoff_dist) & (proj_dist >= 0) & (proj_dist <= 1.0)

                # Number of intersected particles
                num_intersected = np.sum(valid) 
                print(connection.current_nucleotide.vh,
                      connection.current_nucleotide.idx,
                      connection.next_nucleotide.vh,
                      connection.next_nucleotide.idx,
                      num_intersected, rigid_body.center_mass)

    def circularize_scaffolds(self):
        '''
        Circularize scaffolds
        '''
        scaffold_circularized = False

        # Iterate over all the scaffolds
        for scaffold in self.scaffolds:
            # Get the termini strands
            strand5p = scaffold.strand5p()
            strand3p = scaffold.strand3p()

            # Connect strand5p and strand3p
            if self.circularize and not scaffold.isCircular():

                # Update broken scaffold value
                scaffold_circularized = True

                if(strand5p.idNum() == strand3p.idNum() and
                   abs(strand5p.idx5Prime() - strand3p.idx3Prime()) == 1):
                    strand3p.merge(strand3p.idx3Prime())
                else:
                    strand3p.setConnection3p(strand5p)

        # Read cadnano oligos and get scaffolds again
        if scaffold_circularized:

            # Get oligos
            self.get_oligos()

            # Get scaffolds
            self.get_scaffolds()

    def set_nucleotide_group_connections(self):
        '''
        Set nucleotide group connections
        '''
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:
                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get current nucleotide direction
                current_direction = current_nucleotide.direction

                # Get the forward connection
                forward_connection = current_nucleotide.forward_connection

                # Current and next nucleotide groups
                current_group = forward_connection.current_nucleotide.nucleotide_group if forward_connection else None
                next_group = forward_connection.next_nucleotide.nucleotide_group if forward_connection else None

                # 1. Create phosphate-phosphate and base-base bond
                if forward_connection:

                    # Determine p-p distance
                    forward_connection.determine_p_p_distance()

                    # Determine nucleotide group connections
                    if forward_connection.is_near_dsDNA_connection():
                        current_group.near_dsDNA_connected_groups[current_direction] = next_group
                        next_group.near_dsDNA_connected_groups[-current_direction]   = current_group
                    elif forward_connection.is_far_dsDNA_connection():
                        current_group.far_dsDNA_connected_groups[current_direction]  = next_group
                        next_group.far_dsDNA_connected_groups[-current_direction]    = current_group

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

    def find_central_ssDNA_nucleotides(self, include_all=False, max_bodies=1):
        '''
        Determine center soft bodies for system expansion
        '''
        # Initialize central ssDNA nucleotides
        self.central_ssDNA_nucleotides = []

        for soft_body in self.soft_bodies:
            # Get current nucleotide group
            current_nucleotide_group = soft_body.nucleotide_groups[0]

            # Check if the nucleotide exists
            current_nucleotide = current_nucleotide_group.nucleotides[-1] or current_nucleotide_group.nucleotides[+1]

            # Temporary storage
            temp_nucleotides = []

            # Start only from 5-prime starting ssDNA soft bodies
            if(current_nucleotide.reverse_connection and
               current_nucleotide.reverse_connection.next_nucleotide.nucleotide_group.type == 'dsDNA'):
                while current_nucleotide and current_nucleotide.nucleotide_group.type == 'ssDNA':

                    # Add nucleotide to the list
                    temp_nucleotides.append(current_nucleotide)

                    if include_all:
                        self.central_ssDNA_nucleotides.append(current_nucleotide)

                    # Update current nucleotide
                    current_nucleotide = current_nucleotide.next_nucleotide

                # Add the central ssDNA to the list
                if not include_all and len(temp_nucleotides) >= max_bodies:
                    # Get central ssDNA nucleotide
                    central_ssDNA = temp_nucleotides[int(len(temp_nucleotides)/2)]
                    self.central_ssDNA_nucleotides.append(central_ssDNA)

    def get_coordinates(self, vh, index):
        '''
        Given a vh and an index, returns right-handed (x, y, z) coordinates
        for the axis bead and fwd/rev phosphate beads with the 120-degree
        phosphate pair straddling the physical minor groove.
        '''

        # Reverse y to convert caDNAno's left-handed frame to right-handed B-DNA.
        # In caDNAno's raw angles, the 120-deg arc between fwd and rev faces the
        # major groove after y-inversion; reflecting (raw_fwd, raw_rev) across
        # axis_pts and swapping strands rotates fwd by +60 deg and rev by -60 deg
        # so the 120-deg P-B-P cleft straddles the physical minor groove while
        # preserving right-handed twist and antiparallel crossover distances.
        axis_pts = self.part.getCoordinates(vh)[0][index]*(1, -1, 1)
        raw_fwd  = self.part.getCoordinates(vh)[1][index]*(1, -1, 1)
        raw_rev  = self.part.getCoordinates(vh)[2][index]*(1, -1, 1)

        fwd_pts  = 2.0 * axis_pts - raw_rev
        rev_pts  = 2.0 * axis_pts - raw_fwd

        return {-1: rev_pts, 0: axis_pts, 1: fwd_pts}

    def set_nucleotide_sequences(self, scaffold_sequence=None):
        '''
        Set the DNA sequence for the nucleotides

        With scaffold_sequence None this is the historical behaviour exactly:
        every forward nucleotide becomes DA and every reverse one DT, a
        placeholder that exists for PDB output. No force-field term reads it,
        so the UC3B model is sequence-blind either way.

        With a scaffold_sequence supplied, scaffold nucleotides receive
        successive bases in 5'-to-3' order and each base-paired partner
        receives the Watson-Crick complement. Nothing in the force field
        consumes this yet; it is carried so that a later sequence-dependent
        base-pair-step term is a force-field change rather than a plumbing
        change.

        Counts are recorded as bases are actually written onto Nucleotide
        objects, never derived from the argument, so that
        sequence_arrival_report() is evidence the sequence reached the model.
        This repository has an established defect class in which a value
        present in args_dict and in a written parameter file never reached the
        live integrator; see docs/107, docs/108, docs/110.
        '''
        base_to_name = {'A': 'DA', 'T': 'DT', 'G': 'DG', 'C': 'DC'}
        complement = {'DA': 'DT', 'DT': 'DA', 'DG': 'DC', 'DC': 'DG'}

        if scaffold_sequence is not None:
            scaffold_sequence = scaffold_sequence.strip().upper()
            unknown = set(scaffold_sequence) - set(base_to_name)
            if unknown:
                raise ValueError(
                    'scaffold sequence has non-ACGT characters: %s'
                    % ''.join(sorted(unknown)))
            if not scaffold_sequence:
                raise ValueError('scaffold sequence is empty')

        # Reset the arrival record for this call.
        self._sequence_arrival = {
            'scaffold_length_supplied': (0 if scaffold_sequence is None
                                         else len(scaffold_sequence)),
            'scaffold_nucleotides_assigned': 0,
            'bases_assigned': set(),
            'placeholder_only': scaffold_sequence is None,
        }
        record = self._sequence_arrival

        scaffold_oligos = set()
        if scaffold_sequence is not None:
            for scaffold in getattr(self, 'scaffolds', []) or []:
                scaffold_oligos.add(id(scaffold))

        cursor = 0
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:
                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get current nucleotide direction
                current_direction = current_nucleotide.direction

                on_scaffold = (scaffold_sequence is not None
                               and id(current_nucleotide.oligo) in scaffold_oligos)

                if on_scaffold:
                    # Wrap rather than truncate: a scaffold shorter than the
                    # routed path is a design/scaffold mismatch worth seeing in
                    # the report, not a crash midway through ingestion.
                    base = scaffold_sequence[cursor % len(scaffold_sequence)]
                    cursor += 1
                    name = base_to_name[base]
                    current_nucleotide.name = name
                    record['scaffold_nucleotides_assigned'] += 1
                    record['bases_assigned'].add(name)

                    pair = current_nucleotide.pair_nucleotide
                    if pair is not None:
                        pair.name = complement[name]
                        record['bases_assigned'].add(pair.name)
                else:
                    # Set A for forward, T for reverse direction
                    if current_direction > 0:
                        current_nucleotide.name = 'DA'
                    else:
                        current_nucleotide.name = 'DT'
                    if scaffold_sequence is None:
                        record['bases_assigned'].add(current_nucleotide.name)

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

    def sequence_arrival_report(self):
        '''
        Evidence that a supplied scaffold sequence reached nucleotide objects.

        Every field is accumulated during assignment, so a report showing all
        four bases cannot be produced by a sequence that was parsed but never
        applied.
        '''
        record = getattr(self, '_sequence_arrival', None)
        if record is None:
            raise RuntimeError(
                'sequence_arrival_report() called before set_nucleotide_sequences()')
        return {
            'scaffold_length_supplied': record['scaffold_length_supplied'],
            'scaffold_nucleotides_assigned': record['scaffold_nucleotides_assigned'],
            'distinct_bases_assigned': len(record['bases_assigned']),
            'placeholder_only': record['placeholder_only'],
        }

    def set_nucleotide_types(self):
        '''
        Set nucleotide types
        '''
        for previous_nucleotide in self.null_nucleotides_list:

            # 1. Set 5prime type
            if previous_nucleotide.next_nucleotide:
                # Get current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get current oligo
                current_oligo = previous_nucleotide.next_nucleotide.oligo

                # Check if circular
                if current_oligo.isCircular():
                    current_nucleotide.type = 'Int'
                else:
                    current_nucleotide.type = '5prime'

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

            # 2. Set internal types
            while previous_nucleotide.next_nucleotide:
                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Set nucleotide type
                current_nucleotide.type = 'Int'

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

            # 3. Set 3prime type
            if previous_nucleotide:

                # Get oligo
                current_oligo = previous_nucleotide.oligo

                # Check if circular
                if current_oligo.isCircular():
                    previous_nucleotide.type = 'Int'
                else:
                    previous_nucleotide.type = '3prime'

    def export_UC3B_PDB(self, fname):
        _export.export_uc3b_pdb(self, fname)

    def export_FULL_PDB(self, fname):
        _export.export_full_pdb(self, fname)

    def update_UC3B_PDB_particles(self):
        _export.update_uc3b_pdb_particles(self)

    def update_FULL_PDB_particles(self):
        _export.update_full_pdb_particles(self)

    def prepare_FULL_PDB_particles(self):
        _export.prepare_full_pdb_particles(self)

    def prepare_UC3B_PDB_particles(self):
        _export.prepare_uc3b_pdb_particles(self)


    # Rigid body simulation preparation utilities
    def prepare_RB_rigid_body_centers(self):
        _sim_prep.prepare_rb_rigid_body_centers(self)

    def prepare_RB_rigid_body_particles(self):
        _sim_prep.prepare_rb_rigid_body_particles(self)

    def prepare_RB_harmonic_bonds(self):
        _sim_prep.prepare_rb_harmonic_bonds(self)

    def prepare_RB_dummy_bonds(self):
        _sim_prep.prepare_rb_dummy_bonds(self)

    def prepare_RB_special_bonds(self):
        _sim_prep.prepare_rb_special_bonds(self)

    # UC3B simulation preparation utilities
    def prepare_UC3B_lj_map(self):
        _sim_prep.prepare_uc3b_lj_map(self)

    def prepare_UC3B_particles(self):
        _sim_prep.prepare_uc3b_particles(self)

    def prepare_UC3B_harmonic_bonds(self):
        _sim_prep.prepare_uc3b_harmonic_bonds(self)

    def prepare_UC3B_harmonic_dihedrals(self):
        _sim_prep.prepare_uc3b_harmonic_dihedrals(self)

    def prepare_UC3B_harmonic_angles(self):
        _sim_prep.prepare_uc3b_harmonic_angles(self)

    def remove_collapsed_UC3B_topology(self):
        return _sim_prep.remove_collapsed_duplex_topology(self)

    def apply_extreme_backbone_policy(self, cutoff_nm=100.0,
                                      policy='attempt'):
        return _sim_prep.apply_extreme_backbone_policy(
            self, cutoff_nm=cutoff_nm, policy=policy)

    def update_from_RB_simulation(self, output_gsd_file):
        '''
        Update particle coordinates from RB simulation snapshot
        '''
        # Read the trajectory
        t = gsd.hoomd.open(name=output_gsd_file, mode='r')

        # Get the final snapshot
        self.RB_final_snapshot = t[-1]

        # Assign the particle positions
        num_rigid_bodies = self.RB_simulation.num_rigid_bodies
        num_particles    = self.RB_final_snapshot.particles.N

        # Get positions,velocity and types
        RB_simulation_particle_positions  = self.RB_final_snapshot.particles.position
        RB_simulation_particle_velocities = self.RB_final_snapshot.particles.velocity
        RB_simulation_particle_types      = self.RB_final_snapshot.particles.types
        RB_simulation_particle_typeids    = self.RB_final_snapshot.particles.typeid

        # Update rigid body particle positions
        for particle_id in range(num_rigid_bodies):

            # Get rigid body
            rigid_body = self.RB_simulation.map2origami[particle_id]

            # Update rigid body center of mass
            rigid_body.center_mass = RB_simulation_particle_positions[particle_id]

            # Update rigid body velocity
            rigid_body.center_velocity = RB_simulation_particle_velocities[particle_id]

        # Update only the non-rigid body particle positions
        for particle_id in range(num_rigid_bodies, num_particles):

            # If particle id doesn't exist continue
            if particle_id not in self.RB_simulation.map2origami:
                continue

            # Get nucleotides
            nucleotides   = self.RB_simulation.map2origami[particle_id]

            # Get the particle typeid
            particle_type_id = RB_simulation_particle_typeids[particle_id]

            # Particle type
            particle_type = RB_simulation_particle_types[particle_type_id]

            # Update the positions of particles
            for nucleotide in nucleotides:
                nucleotide.coordinates[particle_type] = np.array(RB_simulation_particle_positions[particle_id])
                nucleotide.velocities[particle_type]  = np.array(RB_simulation_particle_velocities[particle_id])

    def update_from_UC3B_simulation(self, output_gsd_file):
        '''
        Update particle coordinates from RB simulation snapshot
        '''
        # Read the trajectory
        t = gsd.hoomd.open(name=output_gsd_file, mode='r')

        # Get the final snapshot
        self.UC3B_final_snapshot = t[-1]

        # Assign the particle positions
        num_particles = self.UC3B_final_snapshot.particles.N

        # Get positions,velocity and types
        UC3B_simulation_particle_positions  = self.UC3B_final_snapshot.particles.position
        UC3B_simulation_particle_velocities = self.UC3B_final_snapshot.particles.velocity
        UC3B_simulation_particle_types      = self.UC3B_final_snapshot.particles.types
        UC3B_simulation_particle_typeids    = self.UC3B_final_snapshot.particles.typeid

        # Update only the non-rigid body particle positions
        for particle_id in range(num_particles):

            # If particle id doesn't exist continue
            if particle_id not in self.UC3B_simulation.map2origami:
                continue

            # Get nucleotides
            nucleotides   = self.UC3B_simulation.map2origami[particle_id]

            # Get the particle typeid
            particle_type_id = UC3B_simulation_particle_typeids[particle_id]

            # Particle type
            particle_type = UC3B_simulation_particle_types[particle_type_id].split('.')[0]

            # Update the positions of particles
            for nucleotide in nucleotides:
                nucleotide.coordinates[particle_type] = np.array(UC3B_simulation_particle_positions[particle_id])
                nucleotide.velocities[particle_type]  = np.array(UC3B_simulation_particle_velocities[particle_id])

    def update_ref_vectors(self):
        # Initialize PDB start id
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:
                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Update the base and axis vectors
                if current_nucleotide.nucleotide_group.type == 'dsDNA' and current_nucleotide.direction > 0:
                    current_nucleotide.nucleotide_group.update_ref_frames()
                elif current_nucleotide.nucleotide_group.type == 'ssDNA':
                    current_nucleotide.update_ref_frame()

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide
