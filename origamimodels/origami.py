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

from collections import defaultdict
from math import floor
import png

from shutil import copyfile

import origamitools.mathtools as mathtools
import fileio.origamipdb as PDB
from fileio.origamipdb import REFAAA, REFTTT

from origamisimulations.simulations import RigidBodySimulation, CG3BodySimulation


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
        self.colors_hex                    = []
        self.colormap_width                = 32
        self.colormap_height               = 256
        self.colormap                      = {}
        self.color_default                 = {'base':        '#ffffff',
                                              'dummy':       '#ff00ff',
                                              'rigidbody.*': '#0066cc'}

        # Geometrical parameters
        self.rise_per_bp                   =  1.00
        self.angle_per_bp                  =  34.3/180.0*np.pi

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
        self.CG3B_PDB                     = None
        self.FULL_PDB                     = None

        # Reference PDB structures
        self.REF_RES                      = {'DA': {'5prime': REFAAA.Fprime_res, 'Int': REFAAA.Int_res, '3prime': REFAAA.Tprime_res},
                                             'DT': {'5prime': REFTTT.Fprime_res, 'Int': REFTTT.Int_res, '3prime': REFTTT.Tprime_res}}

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

        # Copy input file to output directory
        copyfile(input_filename, self.output_directory+'/'+tail)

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
                new_nucleotide.color     = self.colormap[color_str]
                new_nucleotide.color_int = int(color_str.replace("#", ""), 16)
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
            if((rigid_body_5p and rigid_body_3p and rigid_body_5p == rigid_body_3p) or
               (rigid_body_5p is None and rigid_body_3p) or (rigid_body_5p and rigid_body_3p is None)):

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

    def create_color_map(self):
        '''
        Read oligo colors from design and save as list, sorted by frequency.
        Calculate expected PNG color map values to be logged to gsd files.
        '''
        colors = defaultdict(int)

        # Add default colors to the map
        for c in self.color_default.values():
            colors[c] += 1000

        # Add oligo colors to the map
        for oligo in self.part.oligos():
            colors[oligo.getColor()] += 1

        # Sort map colors by frequency
        sorted_colors = sorted(colors.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
        self.colors_hex = [c for c, freq in sorted_colors]

        # Store map position of each color, scaled from 0 to 1.
        count = len(self.colors_hex)
        for index, c in enumerate(self.colors_hex):
            self.colormap[c] = index/count

    def prepare_RB_particle_colors(self, N):
        '''
        Returns np array of colormap values, indexed by particle_id.
        Base, dummy, and rigidbody.* particles are assigne default colors.
        Phosphate particles get their nucleotide's original oligo color.
        '''
        # initialize list of size N, the hoomd snapshot particle count
        particle_colors = [0 for i in range(N)]
        particle_colors_int = [0 for i in range(N)]

        # assign default color for RB center particles
        for rigid_body in self.rigid_bodies:
            rb_center_pid = rigid_body.sim_rigid_body_id
            particle_colors[rb_center_pid] = self.colormap[self.color_default['rigidbody.*']]
            particle_colors_int[rb_center_pid] = int(self.color_default['rigidbody.*'].replace("#", ""), 16)

        # assign default color for RB dummy particle
        dummy_pid = self.RB_simulation.dummy_particle_id
        particle_colors[dummy_pid] = self.colormap[self.color_default['dummy']]
        particle_colors_int[dummy_pid] = int(self.color_default['dummy'].replace("#", ""), 16)

        # set default color for base particle
        base_color = self.colormap[self.color_default['base']]
        base_hexint = int(self.color_default['base'].replace("#", ""), 16)

        # assign base and phosphate colors
        for prev_nuc in self.null_nucleotides_list:
            while prev_nuc.next_nucleotide:
                curr_nuc = prev_nuc.next_nucleotide  # Get current nucleotide
                phos_pid = curr_nuc.RB_sim_particle_ids["phosphate"]
                base_pid = curr_nuc.RB_sim_particle_ids["base"]
                particle_colors[phos_pid] = curr_nuc.color
                particle_colors[base_pid] = base_color
                particle_colors_int[phos_pid] = curr_nuc.color_int
                particle_colors_int[base_pid] = base_hexint
                prev_nuc = curr_nuc

        # convert to numpy array
        np_particle_colors = np.array(particle_colors, dtype=np.float32)
        np_particle_colors_int = np.array(particle_colors_int, dtype=np.uint32)
        return np_particle_colors, np_particle_colors_int

    def prepare_CG_particle_colors(self, N):
        '''
        Returns np array of colormap values, indexed by particle_id.
        Phosphate particles are assigned their nucleotide's original oligo color.
        Base particles are assigned the default base color.
        '''
        # initialize list of size N, the hoomd snapshot particle count
        particle_colors = [0 for i in range(N)]
        particle_colors_int = [0 for i in range(N)]

        base_color = self.colormap[self.color_default['base']]
        base_hexint = int(self.color_default['base'].replace("#", ""), 16)

        for prev_nuc in self.null_nucleotides_list:
            while prev_nuc.next_nucleotide:
                curr_nuc = prev_nuc.next_nucleotide  # Get current nucleotide
                phos_pid = curr_nuc.CG3B_sim_particle_ids["phosphate"]
                base_pid = curr_nuc.CG3B_sim_particle_ids["base"]
                particle_colors[phos_pid] = curr_nuc.color
                particle_colors[base_pid] = base_color
                particle_colors_int[phos_pid] = curr_nuc.color_int
                particle_colors_int[base_pid] = base_hexint
                prev_nuc = curr_nuc

        # convert to numpy array
        np_particle_colors = np.array(particle_colors, dtype=np.float32)
        np_particle_colors_int = np.array(particle_colors_int, dtype=np.uint32)
        return np_particle_colors, np_particle_colors_int

    def color_str_to_rgb(self, color_str):
        '''
        Converts color hex-code string into tuple of 8-bit RGB values (0-255)
        For example, "#0066cc" -> (0, 102, 204)
        '''
        # Convert the string to integer, base 16
        color_int = int(color_str.replace("#", ""), 16)
        # Use bitwise operations to extract each channel
        r = (color_int >> 16) & 0xFF
        g = (color_int >> 8) & 0xFF
        b = color_int & 0xFF
        return r, g, b

    def write_color_map_file(self, colormap_output_path):
        '''
        Exports the color map in PNG format.
        '''
        # Initialize map colors and dimensions
        colors_rgb = list(map(self.color_str_to_rgb, self.colors_hex))
        rgb_tuple_size = len(colors_rgb[0])
        color_count = len(colors_rgb)
        w = self.colormap_width
        h = self.colormap_height
        band_height = floor(h / color_count)
        last_band_height = h % color_count

        # Begin with array of (r,b,g) elements
        rgb_pixels = np.zeros((color_count, 1, w, rgb_tuple_size), dtype='int')

        # Assign each oligo color to a pixel
        for i in range(color_count):
            rgb_pixels[i, 0] = colors_rgb[i]

        # Expand each pixel to 1px lines of correct width
        color_1px_lines = rgb_pixels.reshape(color_count, rgb_tuple_size*w)

        # Expand 1px lines to bands of correct height to fill map
        color_bands = np.repeat(color_1px_lines, band_height, axis=0)

        # Fill any empty band at the bottom
        if last_band_height > 0:
            black_pixels = np.full((1, 1, w, rgb_tuple_size), 0, dtype='int')
            black_1px_line = black_pixels.reshape(1, rgb_tuple_size*w)
            black_band = np.repeat(black_1px_line, last_band_height, axis=0)
            final_map = np.append(color_bands, black_band, axis=0)
        else:
            final_map = color_bands

        # Write to PNG file
        with open(colormap_output_path, 'wb') as f:
            # print('Writing', colormap_output_path)
            w = png.Writer(width=w, height=256, greyscale=False)
            w.write_packed(f, final_map.tolist())

    def read_oligos(self):
        '''
        Read all the oligos
        '''

        # Initialize maximum indexes for vh and idx
        self.max_vh  = 0
        self.max_idx = 0

        for oligo in self.oligos:
            self.read_oligo(oligo)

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

        # Insert shift vector
        self.insert_shift_vector = np.zeros(self.max_idx)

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

                # Add insert value to shift vector
                self.insert_shift_vector[current_idx] = current_nucleotide.insert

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

                    # Update the z-axis for the inserted nucleotide
                    new_forward_nucleotide.coordinates['phosphate'][2] += self.rise_per_bp
                    new_forward_nucleotide.coordinates['base'][2]      += self.rise_per_bp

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

    def shift_nucleotides(self):
        '''
        Shift nucleotides using insert vector
        '''
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:

                # Get the current nucleotide
                current_nucleotide           = previous_nucleotide.next_nucleotide

                # Determine shift in z-direction
                current_nucleotide.shift_z = np.sum(self.insert_shift_vector[:current_nucleotide.idx])*self.rise_per_bp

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
        Given a vh and a index, returns (x,y,z)
        for the sidechain pts and backbones fwd and rev
        '''

        # Need to reverse the sign of y-axis(it could be any axis) to make the coordinate system right-handed
        # Cadnano coordinate system is left-handed, not compatible with right-handed A-DNA

        axis_pts = self.part.getCoordinates(vh)[0][index]*(1, -1, 1)
        fwd_pts  = self.part.getCoordinates(vh)[1][index]*(1, -1, 1)
        rev_pts  = self.part.getCoordinates(vh)[2][index]*(1, -1, 1)

        return {-1: rev_pts, 0: axis_pts, 1: fwd_pts}

    def set_nucleotide_sequences(self):
        '''
        Set the DNA sequence for the nucleotides
        '''
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:
                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get current nucleotide direction
                current_direction = current_nucleotide.direction

                # Set A for forward, T for reverse direction
                if current_direction > 0:
                    current_nucleotide.name = 'DA'
                else:
                    current_nucleotide.name = 'DT'

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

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

    def export_CG3B_PDB(self, fname):
        '''
        Export PDB for the current state
        '''
        f = open(fname, 'w')
        self.CG3B_PDB.write_atoms(f)
        self.CG3B_PDB.write_bonds(f)
        f.close()

    def export_FULL_PDB(self, fname):
        '''
        Export PDB for the current state
        '''
        self.FULL_PDB.residues_to_data_frame()
        self.FULL_PDB.reset_serialId()
        self.FULL_PDB.write_atoms_df(fname)

    def update_CG3B_PDB_particles(self):
        '''
        Update CG3B particle locations
        '''
        if self.CG3B_PDB is None:
            self.prepare_CG3B_PDB_particles()
        else:
            for atom in self.CG3B_PDB.atoms:
                current_nucleotide = atom.nucleotide
                CG3B_name          = atom.CG3B_name

                # Update the coordinates
                atom.x             = 10.0*current_nucleotide.coordinates[CG3B_name][0]
                atom.y             = 10.0*current_nucleotide.coordinates[CG3B_name][1]
                atom.z             = 10.0*current_nucleotide.coordinates[CG3B_name][2]

            # Update full atom pdb coordinates
            self.update_FULL_PDB_particles()

    def update_FULL_PDB_particles(self):
        '''
        Update FULL atom pdb
        '''

        if self.FULL_PDB is None:
            self.prepare_FULL_PDB_particles()
        else:
            # Update reference vectors and frames
            self.update_ref_vectors()

            # Now update the coordinates
            for previous_nucleotide in self.null_nucleotides_list:

                while previous_nucleotide.next_nucleotide:
                    # Get the current nucleotide
                    current_nucleotide = previous_nucleotide.next_nucleotide

                    # Get current residue
                    current_residue = current_nucleotide.residue

                    # Get reference residue
                    ref_residue = current_nucleotide.ref_residue

                    # Get reference frame from reference residue
                    ref_frame = ref_residue.get_ref_frame()

                    # Set transform matrix for the nucleotide
                    current_nucleotide.set_transform_M(ref_frame)

                    # Set new coordinates
                    current_residue.atoms_df    = ref_residue.transform_xyz(current_nucleotide.transform_M,
                                                                            current_nucleotide.origin_vec)

                    # Set atom props
                    current_residue.set_atom_props()

                    # Update previous nucleotide
                    previous_nucleotide = current_nucleotide

    def prepare_FULL_PDB_particles(self):
        '''
        Prepare full atom PDB
        '''
        # Update reference vectors and frames
        self.update_ref_vectors()

        # PDB object and initialize the residues
        self.FULL_PDB = PDB.OrigamiPDB()
        self.FULL_PDB.residues = []

        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:
                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get reference residue
                ref_residue = self.REF_RES[current_nucleotide.name][current_nucleotide.type]

                # Get reference frame from reference residue
                ref_frame = ref_residue.get_ref_frame()

                # Set transform matrix for the nucleotide
                current_nucleotide.set_transform_M(ref_frame)

                # Create new residue
                new_residue = PDB.OrigamiResidue()
                new_residue.resName     = current_nucleotide.name
                new_residue.type        = current_nucleotide.type
                new_residue.resSeq      = current_nucleotide.CG3B_PDB_resId
                new_residue.chainID     = current_nucleotide.CG3B_PDB_chainId
                new_residue.nucleotide  = current_nucleotide
                new_residue.atoms_df    = ref_residue.transform_xyz(current_nucleotide.transform_M,
                                                                    current_nucleotide.origin_vec)
                # Set atom props from residue values
                new_residue.set_atom_props()

                # Assign new residue to nucleotide
                current_nucleotide.residue     = new_residue
                current_nucleotide.ref_residue = ref_residue

                self.FULL_PDB.residues.append(new_residue)

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

    # Prepare variables for PDB export
    def prepare_CG3B_PDB_particles(self):
        '''
        Prepare CG3B PDB particles
        '''
        # Create PDB objects
        self.CG3B_PDB = PDB.OrigamiPDB()

        # Initialize the atoms list
        self.CG3B_PDB.atoms    = []

        # Initialize PDB start id
        pdb_serial_id  =  1
        pdb_chain_num  = -1
        one_letter_chain_id = 'S'
        for previous_nucleotide in self.null_nucleotides_list:
            pdb_residue_id  = 1
            pdb_chain_num  += 1

            # Determine pdb chain id from chain num
            pdb_chain_id = self.CG3B_PDB.chainnum_to_ID(pdb_chain_num)

            while previous_nucleotide.next_nucleotide:
                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Check if nucleotide is ssDNA or dsDNA / PYMOL only reads single character chainID
                if current_nucleotide.nucleotide_group.is_dsDNA():
                    one_letter_chain_id = 'D'
                else:
                    one_letter_chain_id = 'S'

                # Assign serial ids
                current_nucleotide.CG3B_PDB_serialId["phosphate"] = pdb_serial_id
                current_nucleotide.CG3B_PDB_serialId["base"]      = pdb_serial_id+1
                pdb_serial_id += 2

                # Create two atoms
                new_phosphate = PDB.OrigamiAtom()
                new_phosphate.CG3B_name  = "phosphate"
                new_phosphate.name       = 'P'
                new_phosphate.serial     = current_nucleotide.CG3B_PDB_serialId["phosphate"]
                new_phosphate.resName    = current_nucleotide.name
                new_phosphate.chainID    = one_letter_chain_id
                new_phosphate.resSeq     = pdb_residue_id
                new_phosphate.x          = 10.0*current_nucleotide.coordinates["phosphate"][0]
                new_phosphate.y          = 10.0*current_nucleotide.coordinates["phosphate"][1]
                new_phosphate.z          = 10.0*current_nucleotide.coordinates["phosphate"][2]
                new_phosphate.nucleotide = current_nucleotide
                self.CG3B_PDB.atoms.append(new_phosphate)

                new_base = PDB.OrigamiAtom()
                new_base.CG3B_name  = "base"
                new_base.name       = 'C'
                new_base.serial     = current_nucleotide.CG3B_PDB_serialId["base"]
                new_base.resName    = current_nucleotide.name
                new_base.chainID    = one_letter_chain_id
                new_base.resSeq     = pdb_residue_id
                new_base.x          = 10.0*current_nucleotide.coordinates["base"][0]
                new_base.y          = 10.0*current_nucleotide.coordinates["base"][1]
                new_base.z          = 10.0*current_nucleotide.coordinates["base"][2]
                new_base.nucleotide = current_nucleotide
                self.CG3B_PDB.atoms.append(new_base)

                # Assign chain id
                current_nucleotide.CG3B_PDB_chainId = pdb_chain_id

                # Assign residue name
                current_nucleotide.CG3B_PDB_resName  = ' DA'

                # Assign residue id
                current_nucleotide.CG3B_PDB_resId    = pdb_residue_id
                pdb_residue_id += 1

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

        # Prepare the bonds
        self._prepare_CG3B_PDB_bonds()

    def _prepare_CG3B_PDB_bonds(self):
        '''
        Prepare CG3B bonds
        '''
        # Initialize the bonds
        self.CG3B_PDB.bonds = []

        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:
                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                current_phosphate_id = current_nucleotide.CG3B_PDB_serialId["phosphate"]
                current_base_id      = current_nucleotide.CG3B_PDB_serialId["base"]

                # Get the forward connection
                forward_connection = current_nucleotide.forward_connection

                # 1. Create the p-p and p-b bonds
                if forward_connection:

                    # Get the simulation particle ids
                    next_phosphate_id    = forward_connection.next_nucleotide.CG3B_PDB_serialId["phosphate"]

                    # Create new bonds
                    new_bonds = PDB.OrigamiBond()
                    new_bonds.serial1 = current_phosphate_id
                    new_bonds.serial2 = next_phosphate_id
                    new_bonds.serial3 = current_base_id

                    self.CG3B_PDB.bonds.append(new_bonds)
                else:
                    # Create new bonds
                    new_bonds = PDB.OrigamiBond()
                    new_bonds.serial1 = current_phosphate_id
                    new_bonds.serial2 = current_base_id

                    self.CG3B_PDB.bonds.append(new_bonds)

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

    # Rigid body simulation preparation utilities
    def prepare_RB_rigid_body_centers(self):
        '''
        Prepare RB rigid body centers
        '''

        # Rigid body simulation
        self.RB_simulation    = RigidBodySimulation()

        # Make rigid body simulation map
        self.RB_simulation.map2origami = {}

        # Initialize particle id
        particle_id = 0

        # Initialize particle and rigid body types
        self.RB_simulation.particle_types          = []
        self.RB_simulation.rigid_body_types        = []

        # Initialize particle positions, moment inertia and type ids
        self.RB_simulation.particle_positions      = []
        self.RB_simulation.particle_velocities     = []
        self.RB_simulation.particle_charges        = []
        self.RB_simulation.particle_moment_inertia = []
        self.RB_simulation.particle_type_ids       = []
        self.RB_simulation.particle_diameters      = []

        # 1. Create central rigid body particles
        for rigid_body in self.rigid_bodies:

            # Assign particle type and ids
            rigid_body_particle_type       = "rigidbody.%d" % (particle_id)
            rigid_body.sim_rigid_body_id   = particle_id
            rigid_body.sim_rigid_body_type = rigid_body_particle_type

            # 1. Add rigid body to particles list
            self.RB_simulation.rigid_body_types.append(rigid_body.sim_rigid_body_type)

            # 2. Add rigid center mass
            self.RB_simulation.particle_positions.append(rigid_body.center_mass)

            # 3. Add rigid velocity
            self.RB_simulation.particle_velocities.append(rigid_body.center_velocity)

            # 4. Add particle charge
            self.RB_simulation.particle_charges.append(+1)

            # 5. Add rigid moment inertia
            self.RB_simulation.particle_moment_inertia.append(rigid_body.moment_inertia)

            # 6. Add particle type id
            self.RB_simulation.particle_type_ids.append(particle_id)

            # 7. Add particle diameter
            self.RB_simulation.particle_diameters.append(2)

            # 8. Add rigid body to rigid body list
            self.RB_simulation.rigid_bodies.append(rigid_body)

            # 9. Add rigid body to map
            self.RB_simulation.map2origami[particle_id] = rigid_body

            # Update particle id
            particle_id += 1

        # Add base and phosphate to particle types
        self.RB_simulation.particle_types   = self.RB_simulation.rigid_body_types + ['phosphate', 'base', 'dummy']

        # Update number of rigid bodies for simulation
        self.RB_simulation.num_rigid_bodies = self.num_rigid_bodies

        # 2. Add soft body atoms to particles list
        for soft_body in self.soft_bodies:

            # Soft body has a single nucleotide group
            nucleotide_group = soft_body.nucleotide_groups[0]

            # Check if the nucleotide exists
            nucleotide = nucleotide_group.nucleotides[-1] or nucleotide_group.nucleotides[+1]

            # Update particle ids for nucleotide group
            nucleotide.RB_sim_particle_ids["phosphate"] = particle_id

            # Add particle position to list
            self.RB_simulation.particle_positions.append(nucleotide.coordinates["phosphate"])

            # Add particle velocity to list
            self.RB_simulation.particle_velocities.append(nucleotide.velocities["phosphate"])

            # Add particle charge
            self.RB_simulation.particle_charges.append(0)

            # Add particle dimeter
            self.RB_simulation.particle_diameters.append(0.6)

            # Add particle moment inertia to list
            self.RB_simulation.particle_moment_inertia.append(np.array([1.0, 1.0, 1.0]))

            # Add particle type id to list
            self.RB_simulation.particle_type_ids.append(self.num_rigid_bodies)

            # Update the map
            self.RB_simulation.map2origami[particle_id] = [nucleotide]

            # Update particle id
            particle_id += 1

            # Update particle ids for nucleotide group
            nucleotide.RB_sim_particle_ids["base"] = particle_id

            # Add particle position to list
            self.RB_simulation.particle_positions.append(nucleotide.coordinates["base"])

            # Add particle velocity to list
            self.RB_simulation.particle_velocities.append(nucleotide.velocities["base"])

            # Add particle charge
            self.RB_simulation.particle_charges.append(0)

            # Add particle dimeter
            self.RB_simulation.particle_diameters.append(0.3)

            # Add particle moment inertia to list
            self.RB_simulation.particle_moment_inertia.append(np.array([1.0, 1.0, 1.0]))

            # Add particle type id to list
            self.RB_simulation.particle_type_ids.append(self.num_rigid_bodies+1)

            # Update the map
            self.RB_simulation.map2origami[particle_id] = [nucleotide]

            # Update particle id
            particle_id += 1

        # 3. Make dummy particle at the center=(0,0,0)
        self.RB_simulation.particle_moment_inertia.append([1, 1, 1])
        self.RB_simulation.particle_positions.append([0, 0, 0])
        self.RB_simulation.particle_velocities.append(np.array([0.0, 0.0, 0.0]))
        self.RB_simulation.particle_type_ids.append(self.num_rigid_bodies+2)
        self.RB_simulation.particle_charges.append(0)
        self.RB_simulation.particle_diameters.append(1.0)

        # Assign dummy particle id
        self.RB_simulation.dummy_particle_id = particle_id

        # Update particle id
        particle_id += 1

        # Update number of particles
        self.RB_simulation.num_particles = particle_id

    def prepare_RB_rigid_body_particles(self):
        '''
        Prepare rigid body particles
        '''

        # Initialize particle id
        particle_id = self.RB_simulation.num_particles

        for rigid_body in self.rigid_bodies:

            # Initialize rigid body particle types and positions
            rigid_body.sim_particle_types      = []
            rigid_body.sim_particle_positions  = []
            rigid_body.sim_particle_velocities = []
            rigid_body.sim_particle_charges    = []

            # Iterate over each nucleotide group in rigid body
            for nucleotide_group in rigid_body.nucleotide_groups:

                # Base nucleotide list
                base_nucleotide_list = []

                # Iterate over both nucleotides
                for direction in [-1, +1]:

                    # Check if the nucleotide exists
                    if nucleotide_group.nucleotides[direction]:

                        # Nucleotide
                        nucleotide = nucleotide_group.nucleotides[direction]

                        # Update particle ids for nucleotide group
                        nucleotide.RB_sim_particle_ids["phosphate"] = particle_id

                        # Add particle type and position to list
                        rigid_body.sim_particle_types.append("phosphate")
                        rigid_body.sim_particle_positions.append(nucleotide.coordinates["phosphate"])
                        rigid_body.sim_particle_velocities.append(nucleotide.velocities["phosphate"])
                        rigid_body.sim_particle_charges.append(0)
                        self.RB_simulation.particle_diameters.append(0.6)

                        # Update the map
                        self.RB_simulation.map2origami[particle_id] = [nucleotide]

                        # Update base list
                        base_nucleotide_list.append(nucleotide)

                        # Update particle id
                        particle_id += 1

                # Add the base particle type and positions to the list
                rigid_body.sim_particle_types.append("base")
                rigid_body.sim_particle_positions.append(base_nucleotide_list[0].coordinates["base"])
                rigid_body.sim_particle_velocities.append(base_nucleotide_list[0].velocities["base"])
                rigid_body.sim_particle_charges.append(0)
                self.RB_simulation.particle_diameters.append(0.3)

                # Update nucleotide base particle ids
                for nucleotide in base_nucleotide_list:
                    nucleotide.RB_sim_particle_ids["base"] = particle_id

                # Update the map
                self.RB_simulation.map2origami[particle_id] = base_nucleotide_list

                # Update particle id
                particle_id += 1

    def prepare_RB_harmonic_bonds(self):
        '''
        Prepare RB simulation bonds
        '''
        # Initialize harmonic bonds list
        self.RB_simulation.harmonic_bonds  = {}
        self.interbody_connections         = []

        # 1. Prepare the phosphate-phosphate backbone bonds
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:
                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get the forward connection
                forward_connection = current_nucleotide.forward_connection

                # Check if forward connection exists
                if forward_connection and forward_connection.type == 'soft':
                    # Get the simulation particle ids
                    current_particle_id = forward_connection.current_nucleotide.RB_sim_particle_ids["phosphate"]
                    next_particle_id    = forward_connection.next_nucleotide.RB_sim_particle_ids["phosphate"]

                    # Get rigid bodies
                    current_rigid_body = forward_connection.current_nucleotide.rigid_body
                    next_rigid_body = forward_connection.next_nucleotide.rigid_body

                    # If the soft bond connects different rigid bodies, set the bond as interbody
                    if not current_rigid_body == next_rigid_body:
                        self.RB_simulation.harmonic_bonds[(current_particle_id, next_particle_id)] = "interbody"
                        self.interbody_connections.append(forward_connection)

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

        # 2. Prepare base-phosphate bonds for the soft bodies
        for soft_body in self.soft_bodies:

            # Get the nucleotide group
            for nucleotide_group in soft_body.nucleotide_groups:

                # Get the nucleotide
                nucleotide = nucleotide_group.nucleotides[-1] or nucleotide_group.nucleotides[+1]

                # Get the particle ids
                phosphate_id = nucleotide.RB_sim_particle_ids["phosphate"]
                base_id      = nucleotide.RB_sim_particle_ids["base"]

                # Add the bond to dictionary
                self.RB_simulation.harmonic_bonds[(phosphate_id, base_id)] = "p-b"

    def prepare_RB_dummy_bonds(self):
        '''
        Prepare RB special pairs
        '''
        # Initialize special pairs list
        self.RB_simulation.dummy_bonds  = {}

        for i in range(len(self.rigid_bodies)):
            # Get first rigid boy
            rigid_body_current = self.rigid_bodies[i]

            # Get rigid body sim id
            rigid_id_current = rigid_body_current.sim_rigid_body_id

            # Add pair to list
            self.RB_simulation.dummy_bonds[(self.RB_simulation.dummy_particle_id, rigid_id_current)] = "dummy-rb"

        for i in range(len(self.central_ssDNA_nucleotides)):
            # Get the nucleotide
            current_nucleotide = self.central_ssDNA_nucleotides[i]

            # Get phosphate id
            phosphate_id = current_nucleotide.RB_sim_particle_ids["phosphate"]

            # Add pair to list
            self.RB_simulation.dummy_bonds[(self.RB_simulation.dummy_particle_id, phosphate_id)] = "dummy-ss"

    def prepare_RB_special_bonds(self):
        '''
        Prepare RB special bonds
        '''
        # Initialize special pairs list
        self.RB_simulation.special_harmonic_bonds = {}
        self.RB_simulation.special_pair_bonds = {}

        # Iterate through all rigid body pairs
        for i in range(len(self.rigid_bodies)):
            # Get first rigid boy
            rigid_body_current = self.rigid_bodies[i]

            # Get rigid body sim id
            rigid_id_current = rigid_body_current.sim_rigid_body_id

            for j in range(i+1, len(self.rigid_bodies)):
                # Get first rigid boy
                rigid_body_other = self.rigid_bodies[j]

                # Get rigid body sim id
                rigid_id_other   = rigid_body_other.sim_rigid_body_id

                # Add harmonic pair to list
                self.RB_simulation.special_harmonic_bonds[(rigid_id_current, rigid_id_other)] = "rb-rb-harmonic"

                # Add special pair to list
                self.RB_simulation.special_pair_bonds[(rigid_id_current, rigid_id_other)] = "rb-rb-pair"

            for j in range(len(self.central_ssDNA_nucleotides)):
                # Get the nucleotide
                current_nucleotide = self.central_ssDNA_nucleotides[j]

                # Get phosphate id
                current_phosphate_id = current_nucleotide.RB_sim_particle_ids["phosphate"]

                # Add harmonic pair to list
                self.RB_simulation.special_harmonic_bonds[(rigid_id_current, current_phosphate_id)] = "rb-ss-harmonic"

                # Add special pair to list
                self.RB_simulation.special_pair_bonds[(rigid_id_current, current_phosphate_id)] = "rb-ss-pair"

        # Iterate over the central ssDNA nucleotides
        for i in range(len(self.central_ssDNA_nucleotides)):
            # Get the nucleotide
            current_nucleotide = self.central_ssDNA_nucleotides[i]

            # Get phosphate id
            current_phosphate_id = current_nucleotide.RB_sim_particle_ids["phosphate"]

            for j in range(i+1, len(self.central_ssDNA_nucleotides)):

                # Get the nucleotide
                other_nucleotide = self.central_ssDNA_nucleotides[j]

                # Get phosphate id
                other_phosphate_id = other_nucleotide.RB_sim_particle_ids["phosphate"]

                # Add harmonic pair to list
                self.RB_simulation.special_harmonic_bonds[(current_phosphate_id, other_phosphate_id)] = "ss-ss-harmonic"

                # Add special pair to list
                self.RB_simulation.special_pair_bonds[(current_phosphate_id, other_phosphate_id)] = "ss-ss-pair"

    def prepare_CG3B_lj_map(self):
        '''
        Prepare CG3B rigid body lj map
        '''
        self.CG3B_simulation.lj_map = {'b-b': [], 'p-b': [], 'p-p-intrin': [], 'p-p-inter': [], 'h-h': []}

        # Iterate over particle pairs
        for i in range(len(self.CG3B_simulation.particle_types)):

            # Get first particle
            particle_type_a = self.CG3B_simulation.particle_types[i]

            # Parse particle type a
            type_a_atom, type_a_rb, type_a_vh = particle_type_a.split('.')

            # Add self phosphate-phosphate interactions
            if type_a_atom == 'phosphate':
                # Add interaction to list
                self.CG3B_simulation.lj_map['p-p-intrin'].append([particle_type_a, particle_type_a])

            for j in range(i+1, len(self.CG3B_simulation.particle_types)):

                # Get second particle
                particle_type_b = self.CG3B_simulation.particle_types[j]

                # Parse particle type b
                type_b_atom, type_b_rb, type_b_vh = particle_type_b.split('.')

                # 1. Add bases within the same rigid body
                if(type_a_atom == 'base' and type_b_atom == 'base' and
                   int(type_a_rb) >= 0 and int(type_b_rb) >= 0 and
                   type_a_rb == type_b_rb):

                    # Add interaction to list
                    self.CG3B_simulation.lj_map['h-h'].append([particle_type_a, particle_type_b])
                # 2. Add all phosphate interactions
                elif(type_a_atom == 'phosphate' and type_b_atom == 'phosphate'):

                    # Add interaction to list
                    self.CG3B_simulation.lj_map['p-p-inter'].append([particle_type_a, particle_type_b])
                # 3. Add phosphate-base interactions
                elif((type_a_atom == 'phosphate' and type_b_atom == 'base') or
                     (type_a_atom == 'base' and type_b_atom == 'phosphate')):

                    # Add interaction to list
                    self.CG3B_simulation.lj_map['p-b'].append([particle_type_a, particle_type_b])

        # Finally add the self soft body interactions
        self.CG3B_simulation.lj_map['p-p-inter'].append(['phosphate.-1.-1', 'phosphate.-1.-1'])
        self.CG3B_simulation.lj_map['p-b'].append(['phosphate.-1.-1', 'base.-1.-1'])
        self.CG3B_simulation.lj_map['b-b'].append(['base.-1.-1', 'base.-1.-1'])

    def prepare_CG3B_particles(self):
        '''
        Prepare CG3B rigid body particles
        '''
        # Rigid body simulation
        self.CG3B_simulation = CG3BodySimulation()

        # Make rigid body simulation map
        self.CG3B_simulation.map2origami = {}

        # Initialize particle id
        particle_id = 0

        # Initialize particle and rigid body types
        self.CG3B_simulation.particle_types   = []
        self.CG3B_simulation.particle_dict    = {}

        # Initialize particle positions, moment inertia and type ids
        self.CG3B_simulation.particle_positions      = []
        self.CG3B_simulation.particle_moment_inertia = []
        self.CG3B_simulation.particle_type_ids       = []
        self.CG3B_simulation.particle_charges        = []
        self.CG3B_simulation.particle_diameters      = []

        # Initialize number of particles
        self.CG3B_simulation.num_particles = 0

        # Iterate over every rigid body
        for body in self.rigid_bodies+self.soft_bodies:

            # Iterate over each nucleotide group in rigid body
            for nucleotide_group in body.nucleotide_groups:

                # Base nucleotide list
                base_nucleotide_list = []

                # Virtual helix id
                vh_id = nucleotide_group.vh

                # Phosphate and base type names. -1 is a dummy number
                phosphate_type = "phosphate.%d.-1" % (0)
                base_type      = "base.%d.%d" % (0, vh_id % 2)

                # Make soft body types identical
                if nucleotide_group.type == 'ssDNA':
                    phosphate_type = "phosphate.-1.-1"
                    base_type      = "base.-1.-1"

                # If the types are not in the list, add them to the particle lists
                if phosphate_type not in self.CG3B_simulation.particle_dict:
                    self.CG3B_simulation.particle_dict[phosphate_type] = len(self.CG3B_simulation.particle_types)
                    self.CG3B_simulation.particle_types.append(phosphate_type)

                if base_type not in self.CG3B_simulation.particle_dict:
                    self.CG3B_simulation.particle_dict[base_type] = len(self.CG3B_simulation.particle_types)
                    self.CG3B_simulation.particle_types.append(base_type)

                for direction in [-1, +1]:

                    # Check if the nucleotide exists
                    if nucleotide_group.nucleotides[direction]:

                        # Get nucleotide
                        nucleotide = nucleotide_group.nucleotides[direction]

                        # Update particle ids for nucleotide group
                        nucleotide.CG3B_sim_particle_ids["phosphate"] = particle_id

                        # Add particle type and position to list
                        self.CG3B_simulation.particle_positions.append(nucleotide.coordinates["phosphate"])
                        self.CG3B_simulation.particle_moment_inertia.append(np.array([1.0, 1.0, 1.0]))
                        self.CG3B_simulation.particle_type_ids.append(self.CG3B_simulation.particle_dict[phosphate_type]
                                                                      )
                        self.CG3B_simulation.particle_charges.append(-1)
                        self.CG3B_simulation.particle_diameters.append(0.6)

                        # Update the map
                        self.CG3B_simulation.map2origami[particle_id] = [nucleotide]

                        # Update base list
                        base_nucleotide_list.append(nucleotide)

                        # Update particle id
                        particle_id += 1

                # Add the base particle type and positions to the list
                self.CG3B_simulation.particle_positions.append(nucleotide.coordinates["base"])
                self.CG3B_simulation.particle_moment_inertia.append(np.array([1.0, 1.0, 1.0]))
                self.CG3B_simulation.particle_type_ids.append(self.CG3B_simulation.particle_dict[base_type])
                self.CG3B_simulation.particle_charges.append(0)
                self.CG3B_simulation.particle_diameters.append(0.3)

                # Update nucleotide base particle ids
                for nucleotide in base_nucleotide_list:
                    nucleotide.CG3B_sim_particle_ids["base"] = particle_id

                # Update the map
                self.CG3B_simulation.map2origami[particle_id] = base_nucleotide_list

                # Update particle id
                particle_id += 1

        # Assign num particles
        self.CG3B_simulation.num_particles = particle_id

    def prepare_CG3B_harmonic_bonds(self):
        '''
        Prepare CG3B harmonic bonds
        '''
        # Initialize harmonic bonds list
        self.CG3B_simulation.harmonic_bonds  = {}

        # Crossover particles
        self.CG3B_simulation.crossover_particles = []

        # Soft connection particles
        self.CG3B_simulation.soft_particles = []

        # Expansion factor
        self.CG3B_simulation.expansion_factor = 1.0

        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:
                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get the forward connection
                forward_connection = current_nucleotide.forward_connection

                # 1. Create phosphate-phosphate and base-base bond
                if forward_connection:

                    # Determine p-p distance
                    forward_connection.determine_p_p_distance()

                    # Get the simulation particle ids
                    current_phosphate_id = forward_connection.current_nucleotide.CG3B_sim_particle_ids["phosphate"]
                    next_phosphate_id    = forward_connection.next_nucleotide.CG3B_sim_particle_ids["phosphate"]

                    current_base_id = forward_connection.current_nucleotide.CG3B_sim_particle_ids["base"]
                    next_base_id    = forward_connection.next_nucleotide.CG3B_sim_particle_ids["base"]

                    # Bond type
                    p_p_bond_type = None
                    b_b_bond_type = None

                    # Add the phosphate bond to dictionary
                    if forward_connection.is_near_dsDNA_connection():
                        p_p_bond_type = 'p-p-rigid-near'
                        b_b_bond_type = 'b-b-near'
                    elif forward_connection.is_far_dsDNA_connection():
                        p_p_bond_type = 'p-p-rigid-far'
                        b_b_bond_type = 'b-b-far'
                    elif forward_connection.is_crossover():
                        p_p_bond_type = 'p-p-cross'
                        b_b_bond_type = 'b-b-cross'

                        #  Add crossover particles to list
                        self.CG3B_simulation.crossover_particles.append(current_phosphate_id)
                        self.CG3B_simulation.crossover_particles.append(next_phosphate_id)

                    else:
                        # Set soft-bond type
                        p_p_bond_type = "p-p-soft-near"

                        # Check if the distance is above the cutoff value
                        if forward_connection.get_p_p_distance() > self.soft_far_distance_cutoff:
                            p_p_bond_type = "p-p-soft-far"

                        #  Add soft particles to list
                        self.CG3B_simulation.soft_particles.append(current_phosphate_id)
                        self.CG3B_simulation.soft_particles.append(next_phosphate_id)

                    if p_p_bond_type is not None:
                        self.CG3B_simulation.harmonic_bonds[(current_phosphate_id, next_phosphate_id)] = p_p_bond_type

                    if b_b_bond_type is not None:
                        self.CG3B_simulation.harmonic_bonds[(current_base_id, next_base_id)] = b_b_bond_type

                # 2. Create phosphate-base bond
                phosphate_id = current_nucleotide.CG3B_sim_particle_ids["phosphate"]
                base_id      = current_nucleotide.CG3B_sim_particle_ids["base"]

                # Add phosphate-base bond to dictionary
                self.CG3B_simulation.harmonic_bonds[(phosphate_id, base_id)] = "p-b"

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

    def prepare_CG3B_harmonic_dihedrals(self):
        '''
        Prepare CG3B harmonic dihedrals
        '''
        # Initialize harmonic bonds list
        self.CG3B_simulation.harmonic_dihedrals = {}
        self.CG3B_simulation.harmonic_angles    = {}

        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:

                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get the forward connection
                forward_connection = current_nucleotide.forward_connection

                # Create backbone:phosphate-base-base-phosphate dihedral
                if forward_connection:
                    # Get the next nucleotide
                    next_nucleotide = current_nucleotide.forward_connection.next_nucleotide

                    # Get the simulation particle ids
                    current_phosphate_id = forward_connection.current_nucleotide.CG3B_sim_particle_ids["phosphate"]
                    current_base_id      = forward_connection.current_nucleotide.CG3B_sim_particle_ids["base"]

                    next_phosphate_id    = forward_connection.next_nucleotide.CG3B_sim_particle_ids["phosphate"]
                    next_base_id         = forward_connection.next_nucleotide.CG3B_sim_particle_ids["base"]

                    # Set dihedral and angle bond name
                    dihedral_bond_type = None
                    angle_bond_type    = None

                    # Nucleotide group is dsDNA type, get the pair nucleotide phosphate info
                    if current_nucleotide.nucleotide_group.is_dsDNA() and next_nucleotide.nucleotide_group.is_dsDNA():

                        # Get the base paired nucleotides
                        current_pair_nucleotide = current_nucleotide.pair_nucleotide
                        next_pair_nucleotide = next_nucleotide.pair_nucleotide

                        # Get the current pair phosphate id
                        current_pair_phosphate_id = current_pair_nucleotide.CG3B_sim_particle_ids["phosphate"]
                        next_pair_phosphate_id = next_pair_nucleotide.CG3B_sim_particle_ids["phosphate"]

                    # Add the phosphate bond to dictionary
                    if forward_connection.is_near_dsDNA_connection():
                        dihedral_bond_type = "backbone-dihedral-near"
                        angle_bond_type    = "b-b-p-angle-near"
                    elif forward_connection.is_far_dsDNA_connection():
                        dihedral_bond_type = "backbone-dihedral-far"
                        angle_bond_type    = "b-b-p-angle-far"

                    # Create the bonds
                    if dihedral_bond_type is not None and angle_bond_type is not None:

                        # Dihedral angles
                        self.CG3B_simulation.harmonic_dihedrals[(current_phosphate_id,
                                                                 current_base_id,
                                                                 next_base_id,
                                                                 next_phosphate_id)]         = dihedral_bond_type

                        self.CG3B_simulation.harmonic_dihedrals[(next_pair_phosphate_id,
                                                                 next_base_id,
                                                                 current_base_id,
                                                                 current_pair_phosphate_id)] = dihedral_bond_type

                        # b-b-p angles

                        self.CG3B_simulation.harmonic_angles[(current_base_id,
                                                              next_base_id,
                                                              next_phosphate_id)]         = angle_bond_type

                        self.CG3B_simulation.harmonic_angles[(next_base_id,
                                                              current_base_id,
                                                              current_phosphate_id)]      = angle_bond_type

                        self.CG3B_simulation.harmonic_angles[(current_base_id,
                                                              next_base_id,
                                                              next_pair_phosphate_id)]    = angle_bond_type

                        self.CG3B_simulation.harmonic_angles[(next_base_id,
                                                              current_base_id,
                                                              current_pair_phosphate_id)] = angle_bond_type

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

    def prepare_CG3B_harmonic_angles(self):
        '''
        Prepare CG3B harmonic angles
        '''

        # 1. Create base-base-base harmonic angle
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:

                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get the forward connection
                forward_connection = current_nucleotide.forward_connection

                # Get the reverse connection
                reverse_connection = current_nucleotide.reverse_connection

                if forward_connection and reverse_connection:

                    # Get the simulation particle ids
                    previous_base_id     = reverse_connection.next_nucleotide.CG3B_sim_particle_ids["base"]
                    current_base_id      = forward_connection.current_nucleotide.CG3B_sim_particle_ids["base"]
                    next_base_id         = forward_connection.next_nucleotide.CG3B_sim_particle_ids["base"]

                    # Set axis bond type
                    axis_bond_type = None

                    if(forward_connection.is_near_dsDNA_connection() and reverse_connection.is_near_dsDNA_connection()):
                        # Add the base-base-base bond to dictionary
                        axis_bond_type = "axis-angle-near"

                    elif forward_connection.is_dsDNA_connection() and reverse_connection.is_dsDNA_connection():
                        axis_bond_type = "axis-angle-far"

                    elif(forward_connection.is_crossover() and
                         reverse_connection.next_nucleotide.nucleotide_group.is_dsDNA()):
                        axis_bond_type = "b-b-cross-angle"

                    # Set axis bond type
                    if axis_bond_type is not None:
                        self.CG3B_simulation.harmonic_angles[(previous_base_id,
                                                              current_base_id,
                                                              next_base_id)] = axis_bond_type

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

        # 2. Create phosphate-base-phosphate harmonic angle
        for rigid_body in self.rigid_bodies:
            for nucleotide_group in rigid_body.nucleotide_groups:
                # Get the forward and reverse nucleotides
                forward_nucleotide = nucleotide_group.nucleotides[+1]
                reverse_nucleotide = nucleotide_group.nucleotides[-1]

                # Check if both nucleotides exist
                if forward_nucleotide and reverse_nucleotide:
                    # Get the particle ids
                    forward_phosphate_id = forward_nucleotide.CG3B_sim_particle_ids["phosphate"]
                    reverse_phosphate_id = reverse_nucleotide.CG3B_sim_particle_ids["phosphate"]
                    base_id = forward_nucleotide.CG3B_sim_particle_ids["base"]

                    # Add the phosphate bond to dictionary
                    self.CG3B_simulation.harmonic_angles[(forward_phosphate_id,
                                                          base_id,
                                                          reverse_phosphate_id)] = "p-b-p-angle"

    def update_from_RB_simulation(self, output_gsd_file):
        '''
        Update particle coordinates from RB simulation snapshot
        '''
        # Read the trajectory
        t = gsd.hoomd.open(name=output_gsd_file, mode='rb')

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

    def update_from_CG3B_simulation(self, output_gsd_file):
        '''
        Update particle coordinates from RB simulation snapshot
        '''
        # Read the trajectory
        t = gsd.hoomd.open(name=output_gsd_file, mode='rb')

        # Get the final snapshot
        self.CG3B_final_snapshot = t[-1]

        # Assign the particle positions
        num_particles = self.CG3B_final_snapshot.particles.N

        # Get positions,velocity and types
        CG3B_simulation_particle_positions  = self.CG3B_final_snapshot.particles.position
        CG3B_simulation_particle_velocities = self.CG3B_final_snapshot.particles.velocity
        CG3B_simulation_particle_types      = self.CG3B_final_snapshot.particles.types
        CG3B_simulation_particle_typeids    = self.CG3B_final_snapshot.particles.typeid

        # Update only the non-rigid body particle positions
        for particle_id in range(num_particles):

            # If particle id doesn't exist continue
            if particle_id not in self.CG3B_simulation.map2origami:
                continue

            # Get nucleotides
            nucleotides   = self.CG3B_simulation.map2origami[particle_id]

            # Get the particle typeid
            particle_type_id = CG3B_simulation_particle_typeids[particle_id]

            # Particle type
            particle_type = CG3B_simulation_particle_types[particle_type_id].split('.')[0]

            # Update the positions of particles
            for nucleotide in nucleotides:
                nucleotide.coordinates[particle_type] = np.array(CG3B_simulation_particle_positions[particle_id])
                nucleotide.velocities[particle_type]  = np.array(CG3B_simulation_particle_velocities[particle_id])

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


class NucleotideGroupSet:
    '''
    Nucleotide group Set
    '''
    def __init__(self):
        self.num_groups            = 0
        self.origami               = None
        self.rigid_body            = None
        self.nucleotide_groups     = []
        self.center_mass           = None
        self.center_velocity       = None
        self.center_idx            = None
        self.radius                = None


class VirtualHelix:
    '''
    Virtual helix class
    '''
    def __init__(self):
        self.origami               = None
        self.rigid_body            = None
        self.vh                    = -1
        self.nucleotide_groups     = []
        self.nucleotide_group_sets = []
        self.min_idx               = None
        self.max_idx               = None
        self.idx_list              = None

    def sort_nucleotide_groups(self):
        '''
        Sort nucleotide groups based on idx
        '''
        self.nucleotide_groups.sort(key=lambda x: x.idx)

        # Assign min and max idx values
        self.min_idx = self.nucleotide_groups[0].idx
        self.max_idx = self.nucleotide_groups[-1].idx

        # Keep idx list
        self.idx_dict = {group.idx: group for group in self.nucleotide_groups}

    def create_nucleotide_group_sets(self):
        '''
        Create Nucleotide group sets
        '''
        self.num_groups_per_set    = self.origami.num_groups_per_set
        self.radius_per_set        = self.origami.radius_per_set

        # Initialize group sets
        self.nucleotide_group_sets = []

        # Initialize num elements in the stack
        num_elements_in_group = 0

        # Create nucleotide group sets
        for current_idx in range(self.min_idx, self.max_idx):

            # Check if idx exists in the list
            if current_idx not in self.idx_dict:
                num_elements_in_group = 0
                continue

            # If there is no element in the stack create new NucleotideGroupSet
            if num_elements_in_group == 0:

                # Create nucleotide group set
                new_nucleotide_group_set = NucleotideGroupSet()

                # Assign vh
                new_nucleotide_group_set.vh = self

                # Assign radius
                new_nucleotide_group_set.radius = self.radius_per_set

                # Initialize group list
                new_nucleotide_group_set.nucleotide_groups = []

                # Add new nucleotide group to the list
                self.nucleotide_group_sets.append(new_nucleotide_group_set)

            # Add nucleotide group to the most recent set
            self.nucleotide_group_sets[-1].nucleotide_groups.append(self.idx_dict[current_idx])

            # Update number of elements
            num_elements_in_group += 1

            # If number of elements match the maximum number of elements per set, reset the number
            if num_elements_in_group is self.num_groups_per_set:
                num_elements_in_group = 0


class Connection:
    '''
    Connection
    '''
    def __init__(self):
        self.current_nucleotide       = None
        self.current_nucleotide_group = None

        self.next_nucleotide          = None
        self.next_nucleotide_group    = None

        self.nucleotide_direction     = None
        self.strand_direction         = None
        self.code                     = None

        self.skip_difference          = 0

        self.type                     = None
        self.crossover_distance       = 1.5

        self.p_p_distance             = None

    def determine_p_p_distance(self):
        '''
        Get the distance for the connection
        '''
        current_coordinate = self.current_nucleotide.coordinates["phosphate"]
        next_coordinate    = self.next_nucleotide.coordinates["phosphate"]

        self.p_p_distance  = mathtools.eular_distance(current_coordinate, next_coordinate)

        return self.p_p_distance

    def get_p_p_distance(self):
        '''
        Get p-p distance
        '''
        return self.p_p_distance

    def is_near_contact(self):
        if(self.current_nucleotide.vh == self.next_nucleotide.vh and
           np.abs(self.current_nucleotide.idx-self.next_nucleotide.idx) == 1):
            return True
        else:
            return False

    def is_distant_contact(self):
        '''
        Is it a distant or nearest neighbor contact
        '''
        return not self.is_near_contact()

    def is_far_dsDNA_connection(self):
        '''
        Criteria for far dsDNA connection
        '''
        if(self.is_soft() and
           self.current_nucleotide_group.is_dsDNA() and
           self.next_nucleotide_group.is_dsDNA()):

            # Get directions
            current_direction = self.current_nucleotide.direction
            next_direction    = self.next_nucleotide.direction

            # Get partner nucleotides
            current_partner_nucleotide = self.current_nucleotide_group.nucleotides[-current_direction]
            next_partner_nucleotide    = self.next_nucleotide_group.nucleotides[-next_direction]

            # 1. Partner nucleotides should have no connection or
            # 2. They would be connected to each other or
            # 3. The connection coming to partner nucleotide is a crossover

            if((current_partner_nucleotide.prev_nucleotide and
                current_partner_nucleotide.prev_nucleotide.prev_nucleotide is None and
               next_partner_nucleotide.next_nucleotide is None) or
               (current_partner_nucleotide.prev_nucleotide == next_partner_nucleotide) or
               (current_partner_nucleotide and current_partner_nucleotide.reverse_connection and
               current_partner_nucleotide.reverse_connection.is_crossover())):
                return True
            else:
                return False
        else:
            return False

    def is_near_dsDNA_connection(self):
        if self.is_rigid():
            return True
        else:
            return False

    def is_dsDNA_connection(self):
        if self.is_near_dsDNA_connection() or self.is_far_dsDNA_connection():
            return True
        else:
            return False

    def is_rigid(self):
        return self.type == 'rigid'

    def is_crossover(self):
        return self.type == 'cross'

    def is_soft(self):
        return self.type == 'soft'

    def determine_connection_code(self):
        '''
        1: short range
        2: crossover
        3: long range
        '''

        # Get the current and neighbor keys

        # Vh difference
        vh_diff        = self.next_nucleotide.vh - self.current_nucleotide.vh

        # Absolute vh difference
        abs_vh_diff    = np.abs(vh_diff)

        # Idx difference
        idx_diff       = self.next_nucleotide.idx - self.current_nucleotide.idx

        # Absolutde idx difference corrected by the skip difference
        abs_idx_diff   = np.abs(np.abs(idx_diff) - self.skip_difference)

        # Direction difference
        direction_diff = self.next_nucleotide.direction - self.current_nucleotide.direction

        # Absolute direction difference
        abs_direction_diff = np.abs(direction_diff)

        # Measure the distance between two nucleotides
        self.distance  = mathtools.eular_distance(self.current_nucleotide.coordinates['phosphate'],
                                                  self.next_nucleotide.coordinates['phosphate'])

        # Get origami object
        origami = self.current_nucleotide.origami

        if abs_vh_diff  == 0 and abs_idx_diff <= 1 and abs_direction_diff == 0:
            self.code = 1
        elif(abs_idx_diff == 0 and abs_direction_diff == 2 and
             origami.is_crossover(self.current_nucleotide.key, self.next_nucleotide.key)):
            self.code = 2
        else:
            self.code = 3

    def determine_connection_type(self):
        '''
        Rigid or soft
        '''
        if(self.code   == 1 and self.current_nucleotide_group.type == 'dsDNA' and
           self.next_nucleotide_group.type == 'dsDNA'):
            self.type = 'rigid'
        elif(self.code == 2 and self.current_nucleotide_group.type == 'dsDNA' and
             self.next_nucleotide_group.type == 'dsDNA'):
            self.type = 'cross'
        else:
            self.type = 'soft'


class NucleotideGroup:
    '''
    Nucleotide group
    '''
    def __init__(self):
        self.type                = 'ssDNA'
        self.key                 = None
        self.nucleotides         = {-1: None, +1: None}
        self.rigid               = False
        self.visited             = False
        self.skip                = False
        self.valid               = True
        self.connections         = []
        self.forward_connections = []
        self.reverse_connections = []

        # far, near dsDNA connected nucleotide group list
        self.far_dsDNA_connected_groups  = {-1: None, +1: None}
        self.near_dsDNA_connected_groups = {-1: None, +1: None}

        # Vh, idx values
        self.vh                  = -1
        self.idx                 = -1

        # Get the base coordinate
        self.base_coordinate     = None

        # Simulation parameters
        self.center_mass         = None              # Center of mass
        self.moment_inertia      = None              # Moment of intertia
        self.quaternion          = (1, 0, 0, 0)      # Quaternion

        self.sim_rigid_body_id   = None             # Rigid Body Simulation rigid body id
        self.sim_rigid_body_type = None             # Rigid Body Simulation rigid body type

        # Insert list
        self.inserted_groups     = []

        # Reference frame parameters
        self.ref_axis_vec        = None

    def set_origin_vecs(self):
        '''
        Set origin vectors
        '''
        if self.nucleotides[-1] is not None:
            self.nucleotides[-1].set_origin_vec()

        if self.nucleotides[+1] is not None:
            self.nucleotides[+1].set_origin_vec()

    def set_base_vecs(self):
        '''
        Set base vectors
        '''
        if self.nucleotides[+1]:
            self.nucleotides[+1].set_base_vec()
        if self.nucleotides[-1]:
            self.nucleotides[-1].set_base_vec()

    def set_axis_vecs(self):
        '''
        Set axis vector
        '''
        if self.type == 'dsDNA':
            self.ref_axis_vec = mathtools.unit_vector(np.cross(self.nucleotides[+1].ref_base_vec,
                                                               self.nucleotides[-1].ref_base_vec))
            self.nucleotides[+1].ref_axis_vec =  self.ref_axis_vec
            self.nucleotides[-1].ref_axis_vec = -self.ref_axis_vec
        elif self.nucleotides[-1]:
            self.nucleotides[-1].set_axis_vec()
        elif self.nucleotides[+1]:
            self.nucleotides[+1].set_axis_vec()

    def set_ortho_vecs(self):
        '''
        Set orthogonal vectors
        '''
        if self.nucleotides[-1]:
            self.nucleotides[-1].set_ortho_vec()
        if self.nucleotides[+1]:
            self.nucleotides[+1].set_ortho_vec()

    def set_ref_frames(self):
        '''
        Set reference frames
        '''
        if self.nucleotides[-1]:
            self.nucleotides[-1].set_ref_frame()
        if self.nucleotides[+1]:
            self.nucleotides[+1].set_ref_frame()

    def update_ref_frames(self):
        '''
        Update ref frames
        '''
        self.set_base_vecs()
        self.set_axis_vecs()
        self.set_ortho_vecs()
        self.set_ref_frames()
        self.set_origin_vecs()

    def is_ssDNA(self):
        return self.type == 'ssDNA'

    def is_dsDNA(self):
        return self.type == 'dsDNA'

    def get_rigid_connected_groups(self):
        '''
        Return rigidly connected nucleotide groups
        '''
        return [connection.next_nucleotide_group for connection in self.connections
                if connection.type in ['rigid', 'cross']]

    def get_soft_connected_groups(self):
        '''
        Return soft connected nucleotide groups
        '''
        return [connection.next_nucleotide_group for connection in self.connections
                if connection.type == 'soft']

    def assign_pair_nucleotides(self):
        '''
        Assign pair nucleotides
        '''
        if self.is_dsDNA():
            # Make the two way connection
            self.nucleotides[-1].pair_nucleotide = self.nucleotides[+1]
            self.nucleotides[+1].pair_nucleotide = self.nucleotides[-1]

    def initialize(self):
        '''
        Calculate center of mass and moment intertia
        '''
        self.coordinates = []
        self.velocities  = []

        # Store base nucleotides
        base_list = []

        # Assign pair nucleotides
        self.assign_pair_nucleotides()

        # Get the phosphate coordinate for forward nucleotide
        forward_nucleotide = self.nucleotides[+1]
        if forward_nucleotide:
            self.coordinates.append(forward_nucleotide.coordinates['phosphate'])
            self.velocities.append(forward_nucleotide.velocities['phosphate'])
            base_list.append(forward_nucleotide)

        # Get the phosphate coordinate for reverse nucleotide
        reverse_nucleotide = self.nucleotides[-1]
        if reverse_nucleotide:
            self.coordinates.append(reverse_nucleotide.coordinates['phosphate'])
            self.velocities.append(reverse_nucleotide.velocities['phosphate'])
            base_list.append(reverse_nucleotide)

        # Add the base coordinate
        self.coordinates.append(base_list[0].coordinates['base'])

        # Add base velocity
        self.velocities.append(base_list[0].velocities['base'])

        # Convert the coordinates to array
        self.coordinates = np.array(self.coordinates)

        # Convert velocities to array
        self.velocities  = np.array(self.velocities)

        # Calculate center of mass
        self.center_mass    = mathtools.center_mass(self.coordinates)

        # Center velocity
        self.center_velocity = np.array([0.0, 0.0, 0.0])

        # Calculate moment inertia
        self.moment_inertia = np.array([1.0, 1.0, 1.0])


class Nucleotide:
    '''
    Nucleotide
    '''
    def __init__(self):
        self.strand                       = None      # Strand object
        self.key                          = None      # Key for the
        self.vh                           = None      # Nucleotide's virtual helix
        self.idx                          = None      # Id along x-axis
        self.direction                    = None      # 1 is fwd, -1 is reverse
        self.insert                       = None      # Insert variable
        self.color                        = None      # color map value [0,1]
        self.color_int                    = None      # hex code as string ('#RRGGBB')
        self.coordinates                  = {'base': None, 'phosphate': None}
        self.coordinates_preshift         = {'base': None, 'phosphate': None}
        self.velocities                   = {'base': np.array([0.0, 0.0, 0.0]), 'phosphate': np.array([0.0, 0.0, 0.0])}
        self.type                         = None      # Nucleotide type (choices: Int, 5prime, 3prime)
        self.name                         = None      # Nucleotide name (choices: DA, DT, DG, DC)

        # Base paired nucleotide within the same nucleotide group
        self.pair_nucleotide              = None

        # Previous and next nucleotides
        self.next_nucleotide              = None
        self.prev_nucleotide              = None

        # Forward and reverse connections
        self.forward_connection           = None
        self.reverse_connection           = None

        # Number of skips to next nucleotide
        self.skips_to_next_nucleotide     = 0

        # Nucleotide group
        self.nucleotide_group             = None

        # Body / simulation variables
        self.rigid_body                   = None      # body this nucleotide belongs to
        self.rigid_body_num               = -1        # body number

        # Rigid Body simulation parameters
        self.RB_sim_particle_ids          = {'base': None, 'phosphate': None}

        # Coarse Grain Phosphate-Base-Phosphate simulation parameters
        self.CG3B_sim_particle_ids        = {'base': None, 'phosphate': None}

        # Coarse Grain Single Bead simulation parameters
        self.CG1B_sim_particle_ids        = {'base': None}

        # CG3B simulation parameters
        self.CG3B_PDB_serialId            = {'base': None, 'phosphate': None}

        # PDB variables
        self.CG3B_PDB_resId               = None
        self.CG3B_PDB_chainId             = None
        self.CG3B_PDB_resName             = None

        # Reference frame data structures
        self.ref_axis_vec  = None
        self.ref_base_vec  = None
        self.ref_ortho_vec = None
        self.origin_vec    = None
        self.ref_frame     = None
        self.transform_M   = None

        # Phosphate vectors
        self.next_phosphate_vec = np.zeros(3)
        self.prev_phosphate_vec = np.zeros(3)
        self.avg_phosphate_vec  = np.zeros(3)

    def update_ref_frame(self):
        '''
        Update ref frame
        '''
        self.set_base_vec()
        self.set_axis_vec()
        self.set_ortho_vec()
        self.set_ref_frame()
        self.set_origin_vec()

    def set_origin_vec(self):
        '''
        Set origin vec
        '''
        self.origin_vec = 10.0*self.coordinates['base']

    def set_axis_vec(self):
        '''
        Set axis vector
        '''
        self.set_phosphate_vecs()
        self.ref_axis_vec = np.cross(self.ref_base_vec, self.avg_phosphate_vec)
        self.ref_axis_vec = np.cross(self.ref_axis_vec, self.ref_base_vec)
        self.ref_axis_vec = mathtools.unit_vector(self.ref_axis_vec)

    def set_ortho_vec(self):
        '''
        Set ortohgonal vector
        '''
        self.ref_ortho_vec = mathtools.unit_vector(np.cross(self.ref_axis_vec, self.ref_base_vec))

    def set_ref_frame(self):
        '''
        Set reference frame
        '''
        self.ref_frame = np.vstack((self.ref_axis_vec, self.ref_base_vec, self.ref_ortho_vec))

    def set_transform_M(self, init_frame):
        '''
        Set Transform M
        '''
        self.transform_M = mathtools.get_rot_matrix(init_frame, self.ref_frame)

    def set_phosphate_vecs(self):
        if self.next_nucleotide is not None and self.next_nucleotide.coordinates['phosphate'] is not None:
            self.next_phosphate_vec = 10.0*(self.next_nucleotide.coordinates['phosphate'] - self.coordinates['phosphate'])
        if self.prev_nucleotide is not None and self.prev_nucleotide.coordinates['phosphate'] is not None:
            self.prev_phosphate_vec = 10.0*(self.coordinates['phosphate'] - self.prev_nucleotide.coordinates['phosphate'])

        # Set average phosphate vec
        self.avg_phosphate_vec = mathtools.unit_vector(self.next_phosphate_vec + self.prev_phosphate_vec)

    def set_base_vec(self):
        '''
        Create reference frame
        '''
        self.ref_base_vec = mathtools.unit_vector(10.0*self.coordinates['phosphate'] - 10.0*self.coordinates['base'])

    def shrink_diameter(self, scale=0.9):
        '''
        Shrink diameter
        '''
        phosphate_vector = self.coordinates['phosphate']-self.coordinates['base']
        self.coordinates['phosphate'] = scale*phosphate_vector + self.coordinates['base']


class RigidBody:
    '''
    Body Class
    '''
    def __init__(self):
        # Simulation parameters
        self.center_mass           = None                 # Center of mass
        self.moment_inertia        = None                 # Moment inertia
        self.quaternion            = (1, 0, 0, 0)         # Quaternion
        self.radius                = 0.1                  # Rigid body particle radius

        self.nucleotide_groups     = []                   # Nucleotide groups
        self.nucleotide_group_keys = []
        self.coordinates           = []                   # Coordinates
        self.rigid_body_num        = -1                   # Rigid body num

        self.sim_rigid_body_id     = None                 # Rigid Body Simulation rigid body id
        self.sim_rigid_body_type   = None                 # Rigid Body Simulation rigid body type

        # Rigid body type: soft or rigid
        self.type                  = None                 # rigid or soft

        # Origami object
        self.origami               = None

        # Vh objects
        self.vhs                   = {}
        self.vh_idNums             = []

        # Dimension parameters
        self.Lx                    = None
        self.Ly                    = None
        self.Lz                    = None
        self.Lmax                  = None

    def check_bond_topology(self, start_point, end_point):
        '''
        Check if a bond goes through the rigid body
        '''

    def determine_center_mass(self):
        self.coordinates = []

        for nucleotide_group in self.nucleotide_groups:
            # Initialize nucleotide group
            nucleotide_group.initialize()

            # Add coordinates and velocities
            for i in range(len(nucleotide_group.coordinates)):
                self.coordinates.append(nucleotide_group.coordinates[i])

        # Coordinates
        self.coordinates    = np.array(self.coordinates)

        # Calculate center of mass
        self.center_mass     = mathtools.center_mass(self.coordinates)

    def sort_nucleotide_groups(self):
        '''
        Sort nucleotide groups based on their key
        '''

        self.nucleotide_groups.sort(key=lambda group: group.key)

    def determine_dimensions(self):
        '''
        Determine dimensions
        '''
        self.Lx, self.Ly, self.Lz = np.max(self.coordinates, axis=0) - np.min(self.coordinates, axis=0)
        self.Lmax = max(self.Lx, self.Ly, self.Lz)

    def create_virtual_helices(self):
        '''
        Create virtual helices
        '''

        # Virtual helix dictionary
        self.vhs = {}

        for nucleotide_group in self.nucleotide_groups:
            # Get current vh
            current_vh = nucleotide_group.vh

            # Initialize virtual helix
            if current_vh not in self.vhs:
                new_vh = VirtualHelix()
                new_vh.nucleotide_groups = []
                new_vh.rigid_body        = self
                new_vh.origami           = self.origami
                new_vh.vh                = current_vh
                self.vhs[current_vh]     = new_vh

            new_vh.nucleotide_groups.append(nucleotide_group)

        # Store vh idNums
        self.vh_idNums = sorted(self.vhs.keys())

        # Initialize virtual helices
        self.initialize_virtual_helices()

    def initialize_virtual_helices(self):
        '''
        Initialize virtual helices
        '''
        for current_vh in self.vhs:
            # Sort nucleotide groups
            self.vhs[current_vh].sort_nucleotide_groups()

            # Create sets
            self.vhs[current_vh].create_nucleotide_group_sets()

    def assign_rigid_body_to_nucleotide_groups(self):
        '''
        Assign rigid body number to nucleotide groups
        '''

        for nucleotide_group in self.nucleotide_groups:
            nucleotide_group.rigid_body_num = self.rigid_body_num
            nucleotide_group.rigid_body = self
            for direction, nucleotide in nucleotide_group.nucleotides.items():
                if nucleotide:
                    nucleotide.rigid_body_num = self.rigid_body_num
                    nucleotide.rigid_body = self

    def get_nucleotide_group_keys(self):
        '''
        Store nucleotide group keys in an array
        '''
        self.nucleotide_group_keys = []

        for nucleotide_group in self.nucleotide_groups:
            self.nucleotide_group_keys.append(nucleotide_group.key)

    def initialize(self):
        '''
        Calculate center of mass and moment inertia
        '''
        self.coordinates = []
        self.velocities  = []

        for nucleotide_group in self.nucleotide_groups:
            # Initialize nucleotide group
            nucleotide_group.initialize()

            # Add coordinates and velocities
            for i in range(len(nucleotide_group.coordinates)):
                self.coordinates.append(nucleotide_group.coordinates[i])
                self.velocities.append(nucleotide_group.velocities[i])

        # Coordinates
        self.coordinates    = np.array(self.coordinates)

        # Velocities
        self.velocities     = np.array(self.velocities)

        # Calculate center of mass
        self.center_mass     = mathtools.center_mass(self.coordinates)

        # Center velocity
        self.center_velocity = np.array([0.0, 0.0, 0.0])

        # Calculate moment inertia
        self.moment_inertia  = np.array([1.0, 1.0, 1.0])

        # Determine dimensions
        self.determine_dimensions()

        # Create virtual helices
        self.create_virtual_helices()
