#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Date    : 2017-12-09 13:25:51
# @Author  : Tural Aksel (turalaksel@gmail.com)
# @Link    : http://example.org
# @Version : $Id$

import argparse
import os
import sys
import cadnano
from cadnano.document import Document

import origamitools.misctools as misctools
from origamimodels.origami import Origami


class Origami:
    '''
    Parent DNA origami model  class
    '''

    def __init__(self):
        # Rigid body variables
        self.rigid_bodies                  = []
        self.soft_bodies                   = []
        self.num_rigid_bodies              = 0

        # Cadnano parameters
        self.part                          = None
        self.oligos                        = None
        self.strands                       = None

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

    def set_circularize(self, circularize=False):
        '''
        Set circularize scaffold
        '''
        self.circularize = circularize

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
        self.soft_bodies = []
        self.num_soft_bodies = 0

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
                self.soft_bodies.extend(new_soft_bodies)
                self.num_soft_bodies += len(new_soft_bodies)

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
                if current_idx == next_idx and origamisimtools.eular_distance(current_xy, next_xy) < 2.5:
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

    def find_central_ssDNA_nucleotides(self, num_bodies=1):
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

            # Initialzie number of ssDNA nucleotides along the path
            num_ssDNA_nucleotides = 0

            # Start only from 5-prime starting ssDNA soft bodies
            if(current_nucleotide.prev_nucleotide and
               current_nucleotide.prev_nucleotide.nucleotide_group.type == 'dsDNA'):
                while current_nucleotide and current_nucleotide.nucleotide_group.type == 'ssDNA':
                    # Update number of ssDNA nucleotides
                    num_ssDNA_nucleotides += 1

                    # Check if the number reached the period
                    if num_ssDNA_nucleotides % num_bodies == 0:
                        # Add current nucleotide to ssDNA list
                        self.central_ssDNA_nucleotides.append(current_nucleotide)

                    # Update current nucleotide
                    current_nucleotide = current_nucleotide.next_nucleotide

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
            # Body id
            body_id = body.rigid_body_num

            # Iterate over each nucleotide group in rigid body
            for nucleotide_group in body.nucleotide_groups:

                # Base nucleotide list
                base_nucleotide_list = []

                # Virtual helix id
                vh_id = nucleotide_group.vh

                # Phosphate and base type names. -1 is a dummy number
                phosphate_type = "phosphate.%d.-1" % (body_id)
                base_type      = "base.%d.%d" % (body_id, vh_id % 2)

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

                # Current and next nucleotide groups
                current_group = forward_connection.current_nucleotide.nucleotide_group if forward_connection else None
                next_group = forward_connection.next_nucleotide.nucleotide_group if forward_connection else None

                # 1. Create phosphate-phosphate bond
                if forward_connection:

                    # Get the simulation particle ids
                    current_phosphate_id = forward_connection.current_nucleotide.CG3B_sim_particle_ids["phosphate"]
                    next_phosphate_id    = forward_connection.next_nucleotide.CG3B_sim_particle_ids["phosphate"]

                    current_base_id = forward_connection.current_nucleotide.CG3B_sim_particle_ids["base"]
                    next_base_id    = forward_connection.next_nucleotide.CG3B_sim_particle_ids["base"]
                    # Add the phosphate bond to dictionary
                    if forward_connection.is_dsDNA_connection():
                        self.CG3B_simulation.harmonic_bonds[(current_phosphate_id, next_phosphate_id)] = "p-p-rigid"
                    elif forward_connection.is_crossover():
                        self.CG3B_simulation.harmonic_bonds[(current_phosphate_id, next_phosphate_id)] = "p-p-cross"
                        self.CG3B_simulation.harmonic_bonds[(current_base_id, next_base_id)] = "b-b-cross"

                        #  Add crossover particles to list
                        self.CG3B_simulation.crossover_particles.append(current_phosphate_id)
                        self.CG3B_simulation.crossover_particles.append(next_phosphate_id)
                    else:
                        self.CG3B_simulation.harmonic_bonds[(current_phosphate_id, next_phosphate_id)] = "p-p-soft"

                        #  Add soft particles to list
                        self.CG3B_simulation.soft_particles.append(current_phosphate_id)
                        self.CG3B_simulation.soft_particles.append(next_phosphate_id)

                        # Make b-b-soft connections only between dsDNA segments
                        if(current_group and next_group and
                           current_group.type == 'dsDNA' and next_group.type == 'dsDNA'):
                            self.CG3B_simulation.harmonic_bonds[(current_base_id, next_base_id)] = "b-b-soft"

                # 2. Create base-base bond
                if forward_connection and forward_connection.is_dsDNA_connection():

                    # Get the simulation particle ids
                    current_particle_id = forward_connection.current_nucleotide.CG3B_sim_particle_ids["base"]
                    next_particle_id    = forward_connection.next_nucleotide.CG3B_sim_particle_ids["base"]

                    # Add the phosphate bond to dictionary
                    self.CG3B_simulation.harmonic_bonds[(current_particle_id, next_particle_id)] = "b-b"

                # 3. Create phosphate-base bond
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

        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:

                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get the forward connection
                forward_connection = current_nucleotide.forward_connection

                # Create backbone:phosphate-base-base-phosphate dihedral
                if forward_connection and forward_connection.is_dsDNA_connection():

                    # Get the simulation particle ids
                    current_phosphate_id = forward_connection.current_nucleotide.CG3B_sim_particle_ids["phosphate"]
                    current_base_id      = forward_connection.current_nucleotide.CG3B_sim_particle_ids["base"]

                    next_phosphate_id    = forward_connection.next_nucleotide.CG3B_sim_particle_ids["phosphate"]
                    next_base_id         = forward_connection.next_nucleotide.CG3B_sim_particle_ids["base"]

                    # Add the phosphate bond to dictionary
                    self.CG3B_simulation.harmonic_dihedrals[(current_phosphate_id,
                                                             current_base_id,
                                                             next_base_id,
                                                             next_phosphate_id)] = "backbone-dihedral"

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide

    def prepare_CG3B_harmonic_angles(self):
        '''
        Prepare CG3B harmonic angles
        '''
        # Initialize harmonic bonds list
        self.CG3B_simulation.harmonic_angles = {}

        # 1. Create base-base-base harmonic angle
        for previous_nucleotide in self.null_nucleotides_list:
            while previous_nucleotide.next_nucleotide:

                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get the forward connection
                forward_connection = current_nucleotide.forward_connection

                # Get the reverse connection
                reverse_connection = current_nucleotide.reverse_connection

                if(forward_connection and reverse_connection and
                   forward_connection.is_dsDNA_connection() and
                   reverse_connection.is_dsDNA_connection()):

                    # Get the simulation particle ids
                    previous_base_id     = reverse_connection.next_nucleotide.CG3B_sim_particle_ids["base"]
                    current_base_id      = forward_connection.current_nucleotide.CG3B_sim_particle_ids["base"]
                    current_phosphate_id = forward_connection.current_nucleotide.CG3B_sim_particle_ids["phosphate"]
                    next_base_id         = forward_connection.next_nucleotide.CG3B_sim_particle_ids["base"]

                    # Add the base-base-base bond to dictionary
                    self.CG3B_simulation.harmonic_angles[(previous_base_id,
                                                          current_base_id,
                                                          next_base_id)] = "axis-angle"
                    # Add base-base-phosphate bonds
                    self.CG3B_simulation.harmonic_angles[(previous_base_id,
                                                          current_base_id,
                                                          current_phosphate_id)] = "b-b-p-angle"

                    # Add base-base-phosphate bonds
                    self.CG3B_simulation.harmonic_angles[(next_base_id,
                                                          current_base_id,
                                                          current_phosphate_id)] = "b-b-p-angle"
                elif(forward_connection and reverse_connection and
                     forward_connection.is_crossover() and
                     reverse_connection.next_nucleotide.nucleotide_group.is_dsDNA()):

                    previous_base_id     = reverse_connection.next_nucleotide.CG3B_sim_particle_ids["base"]
                    current_base_id      = forward_connection.current_nucleotide.CG3B_sim_particle_ids["base"]
                    next_base_id         = forward_connection.next_nucleotide.CG3B_sim_particle_ids["base"]

                    # Add the base-base-base bond to dictionary
                    self.CG3B_simulation.harmonic_angles[(previous_base_id,
                                                          current_base_id,
                                                          next_base_id)] = "b-b-cross-angle"
                # Add b-b-soft-angle only if all three consecutive nucleotide groups are dsDNA
                elif(forward_connection and reverse_connection and forward_connection.is_soft() and
                     forward_connection.current_nucleotide.nucleotide_group.is_dsDNA() and
                     forward_connection.next_nucleotide.nucleotide_group.is_dsDNA() and
                     reverse_connection.next_nucleotide.nucleotide_group.is_dsDNA()):

                    previous_base_id     = reverse_connection.next_nucleotide.CG3B_sim_particle_ids["base"]
                    current_base_id      = forward_connection.current_nucleotide.CG3B_sim_particle_ids["base"]
                    next_base_id         = forward_connection.next_nucleotide.CG3B_sim_particle_ids["base"]

                    # Add the base-base-base bond to dictionary
                    self.CG3B_simulation.harmonic_angles[(previous_base_id,
                                                          current_base_id,
                                                          next_base_id)] = "b-b-soft-angle"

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
            particle_type = CG3B_simulation_particle_types[particle_type_id]

            # Update the positions of particles
            for nucleotide in nucleotides:
                nucleotide.coordinates[particle_type] = np.array(CG3B_simulation_particle_positions[particle_id])
                nucleotide.velocities[particle_type]  = np.array(CG3B_simulation_particle_velocities[particle_id])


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

    def is_dsDNA_connection(self):
        if self.is_rigid():
            return True
        elif(self.is_soft() and
             self.current_nucleotide_group.is_dsDNA() and
             self.next_nucleotide_group.is_dsDNA()):

            # Get directions
            current_direction = self.current_nucleotide.direction
            next_direction    = self.next_nucleotide.direction

            # Get partner nucleotides
            current_partner_nucleotide = self.current_nucleotide_group.nucleotides[-current_direction]
            next_partner_nucleotide    = self.next_nucleotide_group.nucleotides[-next_direction]

            # Partner nucleotides should have no connection or they would be connected to each other
            if((current_partner_nucleotide.prev_nucleotide is None and
               next_partner_nucleotide.next_nucleotide is None) or
               current_partner_nucleotide.prev_nucleotide == next_partner_nucleotide):
                return True
            else:
                return False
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
        self.distance  = origamisimtools.eular_distance(self.current_nucleotide.coordinates['phosphate'],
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

    def initialize(self):
        '''
        Calculate center of mass and moment intertia
        '''
        self.coordinates = []
        self.velocities  = []

        # Store base nucleotides
        base_list = []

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
        self.center_mass    = origamisimtools.center_mass(self.coordinates)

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
        self.coordinates                  = {'base': None, 'phosphate': None}
        self.coordinates_preshift         = {'base': None, 'phosphate': None}
        self.velocities                   = {'base': np.array([0.0, 0.0, 0.0]), 'phosphate': np.array([0.0, 0.0, 0.0])}

        # Next nucleotide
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
        self.center_mass     = origamisimtools.center_mass(self.coordinates)

        # Center velocity
        self.center_velocity = np.array([0.0, 0.0, 0.0])

        # Calculate moment inertia
        self.moment_inertia  = np.array([1.0, 1.0, 1.0])

        # Determine dimensions
        self.determine_dimensions()

        # Create virtual helices
        self.create_virtual_helices()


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

        # Rigid bodies from Origami structure
        self.rigid_body_types         = []
        self.num_rigid_bodies         = 0
        self.rigid_bodies             = []
        self.num_particles            = 0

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

        color_print('New box dimensions are: %d-%d-%d nm' % (new_box.Lx, new_box.Ly, new_box.Lz))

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

            distance_a_b = origamisimtools.eular_distance(particle_pos_a, particle_pos_b)

            # Add distance to list
            self.bond_distances[bond_type][(particle_id_a, particle_id_b)] = distance_a_b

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

        color_print('Box dimensions are: %d-%d-%d nm' % (self.Lx, self.Ly, self.Lz))

    def update_box_dimensions(self, new_Lx, new_Ly, new_Lz):
        '''
        Set box dimenstions
        '''

        new_box = data.boxdim(Lx=new_Lx, Ly=new_Ly, Lz=new_Lz)
        self.system.box = new_box

        color_print('Box dimensions are: %d-%d-%d nm' % (new_Lx, new_Ly, new_Lz))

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
        sim_init = sim_mode + ' ' + sim_verbose + ' ' + sim_message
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
        self.final_snapshot = self.system.take_snapshot()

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
        run(num_steps, limit_multiple=1e4)

    def run_upto(self, num_steps=1e5):
        run_upto(num_steps, limit_multiple=1e4)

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
            run_upto(self.num_steps)
            self.nve.disable()

        # 2. Use nvt integrator
        if nvt_steps > 0:
            self.num_steps += nvt_steps

            self.nvt.enable()
            run_upto(self.num_steps)
            self.nvt.disable()

        # 3. Use langevin integrator
        if langevin_steps > 0:
            self.num_steps += langevin_steps

            self.langevin.enable()
            run_upto(self.num_steps)
            self.langevin.disable()

    def folding_protocol_run(self, nve_steps=0, nvt_steps=0, langevin_steps=0):
        '''
        Folding protocol run upto
        '''
        # 1. Use nve integrator
        if nve_steps:
            self.nve.enable()
            run(nve_steps)
            self.nve.disable()

        # 2. Use nvt integrator
        if nvt_steps:
            self.nvt.enable()
            run(nvt_steps)
            self.nvt.disable()

        # 3. Use langevin integrator
        if langevin_steps:

            self.langevin.enable()
            run(langevin_steps)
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

                           'lj-b-b': {'k': 1.0, 'r0': 1.0},
                           'lj-p-p': {'k': 1.0, 'r0': 1.0},
                           'lj-p-b': {'k': 1.0, 'r0': 1.0}}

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
            color_print('RB LJ box size is too small. Increase RB lj box size (e.g. -rbljs 2.0)')
        elif message == 'CUDA Error':
            color_print('RB LJ box size is too big. Decrease RB lj box size (e.g. -rbljs 1.1)')
        elif message == 'scan failed to get memory buffer':
            color_print('Hoomd is built against CUDA version 9.x.' +
                        ' In order not to see this error, compile hoomd againds CUDA version 8.0')

    def minimize(self, time_step=0.001, nve_steps=1e6):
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
                if self.mode_minimize_fire.has_converged():
                    color_print('RB STEP: MINIMIZE CONVERGED')
                    break

                self.folding_protocol_run_upto(nve_steps=chunk_steps)

                # Get energy
                potential_energy = self.mode_minimize_fire.get_energy()
                color_print('ENERGY: %e' % (potential_energy))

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

    def single_body_protocol(self, box_scale=2.0, buffer_distance=10.0, simulation_steps=1e6):
        '''
        Simple single body protocol
        '''
        # Center particles
        self.center_particles()

        # Update box dimensions
        self.determine_dimensions()

        # Get max dimension
        max_dimension = self.get_max_dimension()

        # Set cube box
        self.set_cube_box(box_scale*max_dimension+buffer_distance)

        # Create wall group
        self.create_wall_group()

        # Add cube wall
        self.add_cube_wall(box_scale*max_dimension)

        # Set harmonic bonds
        self.set_harmonic_bonds(rigid_spring_constant=1000.0)
        self.set_special_harmonic_bonds(spring_constant=0.0)
        self.set_dummy_bonds(spring_constant=0.0)

        color_print('RB SINGLE-BODY PROTOCOL')
        # Exception handling
        try:
            # 1, Set gaussian potentials
            self.set_gauss_potentials(epsilon=1000)

            self.set_nvt_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(langevin_steps=1e5)

            # 2. Turn on lj potentials at 1% strength
            self.disable_gauss_potentials()
            self.set_lj_potentials()
            self.update_lj_potentials(epsilon=0.01)

            self.set_nvt_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(langevin_steps=1e5)

            # 3. Set lj potentials at 10% strength
            self.update_lj_potentials(epsilon=0.1)

            self.set_nvt_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(langevin_steps=1e5)

            # 4. Increase strength of lj potentials and update all the potential parameters
            self.update_lj_potentials(epsilon=1.0)

            self.set_nvt_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(langevin_steps=1e5)

            # 5. Perform a quick run with the right settings for the potentials
            self.params_to_harmonic_bonds()
            self.params_to_lj_potentials()

            self.set_nvt_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(langevin_steps=1e5)

            # 6. Update simulation step size and run the simulation for longer time
            self.set_nvt_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(langevin_steps=simulation_steps)
        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)
        finally:
            color_print('Completed RB simulation. Moving to CG3B simulation')

    def multi_body_protocol(self, box_scale=2.0, buffer_distance=10.0,
                            num_steps=10, bond_tolerance=10.0,
                            simulation_steps=1e5, final_steps=1e6):
        '''
        Folding inside sphere protocol
        '''

        color_print('RB MULTI-BODY PROTOCOL')

        # Create wall group
        self.create_wall_group()

        # Get sphere parameters
        sphere_maximum_radius = self.get_sphere_maximum_radius()
        sphere_nn_distance    = self.get_sphere_nn_distance()

        # Add sphere wall
        self.add_sphere_wall(radius=1.2*sphere_maximum_radius)

        # Step1. Start the RB simulation : Expand the system
        self.set_harmonic_bonds(soft_spring_constant=100.0)
        self.set_dummy_bonds(spring_constant=100.0, r0_constant=sphere_maximum_radius)
        self.set_special_harmonic_bonds(spring_constant=100.0, r0_constant=sphere_nn_distance)
        self.set_wall_potential(epsilon=1.0, sigma=3.0)

        self.set_nvt_simulation_settings(time_step=0.0001)
        self.folding_protocol_run_upto(nvt_steps=1e5)

        # Step2. Turn off special harmonic bonds and switch to special pair bonds
        self.set_special_harmonic_bonds(spring_constant=0.0, r0_constant=0.0)
        self.set_special_pair_bonds(sigma=sphere_nn_distance, epsilon=0.1)

        self.set_nvt_simulation_settings(time_step=0.0001)
        self.folding_protocol_run_upto(nvt_steps=1e5)

        # Step3. Continue expansion making the special lj bonds as stiff as the dummy bonds
        self.update_special_pair_bonds(sigma=1.5*sphere_nn_distance, epsilon=100)

        self.set_nvt_simulation_settings(time_step=0.0001)
        self.folding_protocol_run_upto(nvt_steps=1e5)

        self.set_langevin_simulation_settings(time_step=0.0001)
        self.folding_protocol_run_upto(langevin_steps=simulation_steps)

        # Set the radius and nn-distance lists for iterative protocol
        self.optim_radius_list      = np.linspace(sphere_maximum_radius, 0, num_steps+2)
        self.optim_nn_distance_list = np.linspace(sphere_nn_distance, 0, num_steps+2)

        color_print('RB COMPACTION STARTS')
        # Step3. Iterative folding
        for i in range(num_steps):

            # Read distances and get the minimum interbody distance
            self.read_distances()
            self.get_min_max_interbody_distances()

            color_print('Current min interbody distance is %.1f nm' % (self.min_interbody_distance))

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
            self.set_sphere_wall(radius=1.2*optim_radius)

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
            color_print('RB GAUSS POTENTIALS ON')
            self.set_gauss_potentials(epsilon=1000.0)

            self.set_nvt_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(langevin_steps=simulation_steps)

            self.disable_gauss_potentials()

            # 2. Turn lj potentials on
            color_print('RB LJ POTENTIALS ON')

            self.set_lj_potentials()

            # Keep the LJ 1% as strong for start
            self.update_lj_potentials(epsilon=0.01)

            self.set_nvt_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(langevin_steps=1e5)

            # 3. Keep the LJ 10% as strong for start
            self.update_lj_potentials(epsilon=0.1)

            self.set_nvt_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(langevin_steps=1e5)

            # 4. Update potential parameters from dictionary
            self.params_to_lj_potentials()
            self.params_to_harmonic_bonds()

            self.set_nvt_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(nvt_steps=1e5)

            self.set_langevin_simulation_settings(time_step=0.00001)
            self.folding_protocol_run_upto(langevin_steps=1e5)

            # 5. Do a final run
            self.set_nvt_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(nvt_steps=simulation_steps)

            # Finally go for a longer run
            color_print('RB FINAL LONG STEP')

            self.set_langevin_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(langevin_steps=final_steps)

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)
        finally:
            color_print('Completed RB simulation. Moving to CG3B simulation')

    def minimize_protocol(self, box_scale=2.0, buffer_distance=10.0,
                          num_steps=10, bond_tolerance=10.0,
                          simulation_steps=1e5, final_steps=1e6):
        '''
        Folding inside sphere protocol
        '''

        color_print('RB MINIMIZE PROTOCOL')

        # Create wall group
        self.create_wall_group()

        # Get sphere parameters
        sphere_maximum_radius = self.get_sphere_maximum_radius()
        sphere_nn_distance    = self.get_sphere_nn_distance()

        # Add sphere wall
        self.add_sphere_wall(radius=1.1*sphere_maximum_radius)
        self.set_wall_potential(epsilon=1.0, sigma=3.0)

        # Step1. Start the RB simulation : Expand the system
        color_print('STEP 1: RB QUICK EXPANSION')
        self.set_harmonic_bonds(soft_spring_constant=1.0)

        self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=0.0, r0_constant=0)
        self.set_dummy_bonds(bond_name='dummy-ss', spring_constant=0.0, r0_constant=0)

        self.set_special_harmonic_bonds(bond_name='rb-rb-harmonic', spring_constant=100, r0_constant=sphere_nn_distance)
        self.set_special_harmonic_bonds(bond_name='rb-ss-harmonic', spring_constant=100, r0_constant=sphere_nn_distance)
        self.set_special_harmonic_bonds(bond_name='ss-ss-harmonic', spring_constant=100, r0_constant=sphere_nn_distance)
        self.minimize(time_step=0.001, nve_steps=simulation_steps)

        # Step2. Turn off special harmonic bonds and switch to special pair bonds
        color_print('STEP 2: RB EXPAND TO SPHERE')
        self.update_harmonic_bonds(soft_spring_constant=100.0)

        self.set_special_harmonic_bonds(bond_name='rb-rb-harmonic', spring_constant=0.0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='rb-ss-harmonic', spring_constant=0.0, r0_constant=0)
        self.set_special_harmonic_bonds(bond_name='ss-ss-harmonic', spring_constant=0.0, r0_constant=0)

        self.set_dummy_bonds(bond_name='dummy-rb',spring_constant=100.0, r0_constant=sphere_maximum_radius)
        self.set_dummy_bonds(bond_name='dummy-ss',spring_constant=0.0,   r0_constant=0)

        self.set_special_pair_bonds(sigma=0, epsilon=0)
        self.update_special_pair_bonds(pair_name='rb-rb-pair',sigma=sphere_nn_distance, epsilon=0.1)

        self.minimize(time_step=0.001, nve_steps=simulation_steps)

        # Step3. Continue expansion making the special lj bonds as stiff as the dummy bonds
        color_print('STEP 3: MAKE SPHERE RIGID')
        self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=1.5*sphere_nn_distance, epsilon=100)
        self.minimize(time_step=0.001, nve_steps=simulation_steps)

        # Set the radius and nn-distance lists for iterative protocol
        self.optim_radius_list      = np.linspace(sphere_maximum_radius, 0, num_steps+2)
        self.optim_nn_distance_list = np.linspace(sphere_nn_distance,    0, num_steps+2)

        color_print('RB COMPACTION STARTS')
        # Step3. Iterative folding
        for i in range(num_steps):

            # Read distances and get the minimum interbody distance
            self.read_distances()
            self.get_min_max_interbody_distances()

            color_print('Current min interbody distance is %.1f nm' % (self.min_interbody_distance))

            # If minimum interbody distance is smaller than the cutoff value, quit
            if self.min_interbody_distance < bond_tolerance:
                break

            # Get new radius and nn-distance
            optim_radius = self.optim_radius_list[i+1]
            optim_nn_distance = self.optim_nn_distance_list[i+1]

            self.set_dummy_bonds(bond_name='dummy-rb', spring_constant=100.0, r0_constant=optim_radius)
            self.update_special_pair_bonds(pair_name='rb-rb-pair', sigma=optim_nn_distance, epsilon=100.0)

            self.minimize(time_step=0.001, nve_steps=simulation_steps)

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
            color_print('RB GAUSS POTENTIALS ON')

            color_print('GAUSS EPSILON: %.1f' % (1.0))
            self.set_gauss_potentials(sigma=10, epsilon=1.0)
            self.minimize(time_step=0.0001, nve_steps=0.25*simulation_steps)

            color_print('GAUSS EPSILON: %.1f' % (10.0))
            self.update_gauss_potentials(sigma=10, epsilon=10.0)
            self.minimize(time_step=0.0001, nve_steps=0.25*simulation_steps)

            color_print('GAUSS EPSILON: %.1f' % (100.0))
            self.update_gauss_potentials(sigma=10, epsilon=100.0)
            self.minimize(time_step=0.0001, nve_steps=0.25*simulation_steps)

            color_print('GAUSS EPSILON: %.1f' % (1000.0))
            self.update_gauss_potentials(sigma=10, epsilon=1000.0)
            self.minimize(time_step=0.0001, nve_steps=0.25*simulation_steps)

            self.disable_gauss_potentials()

            # 2. Turn lj potentials on
            color_print('RB LJ POTENTIALS ON')

            self.set_lj_potentials()

            color_print('LJ EPSILON: %.1f' % (1.0))
            self.update_lj_potentials(epsilon=1.0)
            self.minimize(time_step=0.0001, nve_steps=simulation_steps)

            color_print('ALL POTENTIALS ON')
            # 3. Update potential parameters from dictionary
            self.params_to_lj_potentials()
            self.params_to_harmonic_bonds()

            self.minimize(time_step=0.0001, nve_steps=simulation_steps)

            # Finally go for a longer run
            color_print('RB FINAL LONG STEP')

            # 5. Do a final run
            self.set_langevin_simulation_settings(time_step=0.0001)
            self.folding_protocol_run_upto(langevin_steps=final_steps)

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)
        finally:
            color_print('Completed RB simulation. Moving to CG3B simulation')

    def estimate_spherical_proj_params(self):
        '''
        Estimate spherical projection parameters for rigid body simulation
        '''

        # Get the maximum sides for the rigid bodies
        max_rigid_body_dimensions = max([rigid_body.Lmax for rigid_body in self.origami.rigid_bodies])

        # Determine maximum radius and maximum vertices
        maximum_radius, maximum_vertices = (origamisimtools.overestimate_sphere_radius(
                                            len(self.rigid_bodies), max_rigid_body_dimensions))

        # Determine nn-distance for the fiven sphere radius
        nn_distance = origamisimtools.nn_dist_on_sphere(maximum_radius, len(self.rigid_bodies))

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
                                           bond_types=['interbody', 'dummy-rb','dummy-ss', 'p-b', 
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

        color_print('Particle density is %.2f' % (particle_density))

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

        color_print('Particle density is %.2f' % (particle_density))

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

        # Keep the default simulation parameters
        self.sim_params = {'p-p-rigid': {'k': 1000, 'r0': 0.68},     # Original k:1000
                           'p-p-cross': {'k': 1000, 'r0': 0.68},     # Original k:1000
                           'p-p-soft':  {'k': 1000, 'r0': 0.68},     # Original k:1000
                           'p-b': {'k': 1000,       'r0': 1.00},     # Original k:1000
                           'b-b': {'k': 1000,       'r0': 0.34},     # Original k:1000

                           'b-b-cross': {'k': 2000, 'r0': 2.68},     # Original k:2000 r0:2.68
                           'b-b-soft':  {'k': 2000, 'r0': 2.68},     # Original k:2000 r0:2.68

                           'axis-angle':  {'k': 500,  'r0': np.pi},           # Original k: 1000  r0: np.pi
                           'p-b-p-angle': {'k': 1000, 'r0': 150*np.pi/180},   # Original k: 1000  r0: 150*np.pi/180
                           'b-b-p-angle': {'k': 1000, 'r0': 0.5*np.pi},       # Original k: 1000  r0: 0.5*np.pi

                           'b-b-cross-angle': {'k': 2000, 'r0': 0.5*np.pi},   # Original k: 2000  r0: 0.5*np.pi
                           'b-b-soft-angle':  {'k': 2000, 'r0': 0.5*np.pi},   # Original k: 2000  r0: 0.5*np.pi

                           'backbone-dihedral': {'k': 1E6, 'r0': 34.3*np.pi/180},    # * k:220 (axis-angle:1000)-harm (Default r0:34.3)
                                                                                     #   k:300 (axis-angle:1000)-harm
                                                                                     #   k:500 (axis-angle:1000)-harm
                                                                                     # * k:1E6 (axis-angle:500)-gauss75
                                                                                     # * k:1E6 (axis-angle:500)-cosine1

                           'lj-h-h':        {'k': 1.0, 'r0': 2.680},  # Original k:1 r0:2.68
                           'lj-p-p-intrin': {'k': 1.0, 'r0': 1.000},  # Original k:1 r0:1.00
                           'lj-p-p-inter':  {'k': 1.0, 'r0': 1.000},  # Original k:1 r0:1.00
                           'lj-p-b':        {'k': 1.0, 'r0': 1.000},  # Original k:1 r0:1.00
                           'lj-b-b':        {'k': 1.0, 'r0': 0.000}}

        # Integrator parameters
        self.nve = {True: None, False: None}
        self.nvt = {True: None, False: None}
        self.langevin = {True: None, False: None}

        self.mode_minimize_fire = None

        # Steps per unit of execution
        self.unit_steps = 1e3

    def minimize(self, time_step=0.001, nve_steps=1e6,
                 box_scale=2.0, buffer_distance=10.0,
                 include_crossover=True):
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
        try:
            for chunk_steps in simulation_times:
                # Check if the minimization has converged
                if self.mode_minimize_fire.has_converged():
                    color_print('CG3B STEP: MINIMIZE CONVERGED')
                    break
                self.folding_protocol_run_upto(nve_steps=chunk_steps, include_crossover=include_crossover)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                # Get energy
                potential_energy = self.mode_minimize_fire.get_energy()
                color_print('ENERGY: %e' % (potential_energy))

                # Append number of energy and number of steps to the list
                self.minimize_energies.append(potential_energy)
                self.minimize_numsteps.append(chunk_steps)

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
            color_print('CG LJ box size is too small. Increase CGlj box size (e.g. -cgljs 2.0)')
        elif message == 'CUDA Error':
            color_print('CG LJ box size is too big. Decrease CG lj box size (e.g. -cgljs 1.1)')
        elif message == 'scan failed to get memory buffer':
            color_print('Hoomd is built against CUDA version 9.x.' +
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
                                           bond_types=['p-p-rigid', 'p-p-soft', 'p-p-cross', 'b-b', 'p-b',
                                                       'b-b-soft', 'b-b-cross'],
                                           angle_types=['axis-angle', 'p-b-p-angle', 'b-b-p-angle',
                                                        'b-b-cross-angle', 'b-b-soft-angle'],
                                           dihedral_types=['backbone-dihedral']
                                           )

    def single_step_protocol(self, box_scale=1.2, buffer_distance=10.0, num_steps=3,
                             simulation_steps=1e5, final_steps=1e7, dt=0.001):
        '''
        Simple folding protocol
        '''
        color_print('CG3B SINGLE-STEP PROTOCOL')

        # Set box size
        self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

        # Disable bb-potentials
        self.disable_bb_potentials()
        try:
            for i in range(num_steps):
                color_print('CG3B STEP %2d: DIHEDRALS ON-CROSSOVERS ON' % (i+1))
                self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

            # Finally go for a longer run
            color_print('CG3B FINAL LONG STEP')
            self.set_langevin_simulation_settings(time_step=0.0001, include_crossover=True)
            self.folding_protocol_run_upto(langevin_steps=final_steps, include_crossover=True)

        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)

    def multi_step_minimize_protocol(self, box_scale=1.2, buffer_distance=10.0, num_steps=3,
                                     simulation_steps=1e6, final_steps=1e6, dt=0.001):
        '''
        Multistep minimization protocol
        '''

        color_print('CG3B MULTI STEP MINIMIZE PROTOCOL')
        # Set box size
        self.scale_cuboid_box_adaptively(box_scale, buffer_distance)
        try:
            for i in range(num_steps):

                # 1. Disable harmonic dihedrals
                color_print('CG3B STEP %2d: DIHEDRALS OFF - CROSSOVERS ON' % (i+1))
                self.disable_harmonic_dihedrals()

                self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)
                color_print('LJ ENERGY: %e' % (self.get_lj_energy()))

                # 2. Enable harmonic dihedrals
                color_print('CG3B STEP %2d: DIHEDRALS ON - CROSSOVERS OFF' % (i+1))
                self.enable_harmonic_dihedrals()

                self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=False)
                color_print('LJ ENERGY: %e' % (self.get_lj_energy()))

                # 3. Include all particles
                color_print('CG3B STEP %2d: DIHEDRALS ON - CROSSOVERS ON' % (i+1))

                self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)
                color_print('LJ ENERGY: %e' % (self.get_lj_energy()))

            # 3. Turn off b-b-cross and b-b-soft bonds
            color_print('b-b-cross & b-b-soft OFF')

            self.update_harmonic_bond('b-b-cross', spring_constant=0)
            self.update_harmonic_bond('b-b-soft',  spring_constant=0)

            self.update_harmonic_angle('b-b-cross-angle', spring_constant=0)
            self.update_harmonic_angle('b-b-soft-angle',  spring_constant=0)

            color_print('LJ ENERGY: %e' % (self.get_lj_energy()))

            self.minimize(time_step=dt, nve_steps=simulation_steps, include_crossover=True)

            # Finally go for a longer run
            color_print('CG3B FINAL LONG STEP')

            self.set_langevin_simulation_settings(time_step=0.0001, include_crossover=True)
            self.folding_protocol_run_upto(langevin_steps=final_steps,
                                           include_crossover=True)
        except RuntimeError as err:
            # Catch error
            self.catch_sim_error(err)

    def multi_step_simulate_protocol(self, box_scale=1.2, buffer_distance=10.0, num_steps=3,
                                     simulation_steps=1e6, final_steps=1e6, dt=0.0001):
        '''
        Multistep minimization protocol
        '''

        color_print('CG3B MULTI STEP SIMULATE PROTOCOL')
        # Set box size
        self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

        try:
            for i in range(num_steps):

                # 1.Disable harmonic dihedrals
                color_print('CG3B STEP %2d: DIHEDRALS OFF - CROSSOVERS ON' % (i+1))
                self.disable_harmonic_dihedrals()

                self.set_nvt_simulation_settings(time_step=dt, include_crossover=True)
                self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                self.set_langevin_simulation_settings(time_step=dt, include_crossover=True)
                self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                # 2. Enable harmonic dihedrals
                color_print('CG3B STEP %2d: DIHEDRALS ON - CROSSOVERS OFF' % (i+1))
                self.enable_harmonic_dihedrals()

                self.set_nvt_simulation_settings(time_step=dt, include_crossover=False)
                self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=False)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                self.set_langevin_simulation_settings(time_step=dt, include_crossover=False)
                self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=False)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                # 3. Include all particles
                color_print('CG3B STEP %2d: DIHEDRALS ON - CROSSOVERS ON' % (i+1))

                self.set_nvt_simulation_settings(time_step=dt, include_crossover=True)
                self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

                self.set_langevin_simulation_settings(time_step=dt, include_crossover=True)
                self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=True)
                self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

            # 3. Turn off b-b-cross and b-b-soft bonds
            color_print('b-b-cross & b-b-soft OFF')

            self.update_harmonic_bond('b-b-cross', spring_constant=0)
            self.update_harmonic_bond('b-b-soft',  spring_constant=0)

            self.update_harmonic_angle('b-b-cross-angle', spring_constant=0)
            self.update_harmonic_angle('b-b-soft-angle',  spring_constant=0)

            self.set_nvt_simulation_settings(time_step=dt, include_crossover=True)
            self.folding_protocol_run_upto(nvt_steps=1e5, include_crossover=True)
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

            self.set_langevin_simulation_settings(time_step=dt, include_crossover=True)
            self.folding_protocol_run_upto(langevin_steps=simulation_steps, include_crossover=True)
            self.scale_cuboid_box_adaptively(box_scale, buffer_distance)

            # Finally go for a longer run
            color_print('CG3B FINAL LONG STEP')

            self.set_langevin_simulation_settings(time_step=dt, include_crossover=True)
            self.folding_protocol_run_upto(langevin_steps=final_steps, include_crossover=True)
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

    def get_lj_energy(self):
        '''
        Get lj energy
        '''
        return self.lj_potential.get_energy(self.final_group)

    def set_lj_potentials(self):
        '''
        Set LJ potentials - For the hardwall, sigma is equivalent to diameter of the particle
        '''

        # Set neighbor list
        self.nl_lj = md.nlist.stencil()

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
                self.lj_potential.pair_coeff.set(type_a, type_b, epsilon=self.lj_epsilon[lj_name],
                                                 sigma=self.lj_sigma[lj_name],
                                                 r_cut=self.lj_sigma[lj_name]*2.0**(1.0/6))

    def set_harmonic_bonds(self, rigid_spring_constant=1000.0, soft_spring_constant=1000.0):
        '''
        Set harmonic bonds
        '''
        self.harmonic_bond = md.bond.harmonic()
        self.harmonic_bond.bond_coeff.set('p-p-rigid', k=rigid_spring_constant, r0=0.680)
        self.harmonic_bond.bond_coeff.set('p-p-cross', k=soft_spring_constant,  r0=0.680)
        self.harmonic_bond.bond_coeff.set('p-p-soft',  k=soft_spring_constant,  r0=0.680)
        self.harmonic_bond.bond_coeff.set('b-b',       k=rigid_spring_constant, r0=0.340)
        self.harmonic_bond.bond_coeff.set('p-b',       k=rigid_spring_constant, r0=1.000)

        self.harmonic_bond.bond_coeff.set('b-b-cross', k=soft_spring_constant, r0=2.680)
        self.harmonic_bond.bond_coeff.set('b-b-soft',  k=soft_spring_constant, r0=2.680)

    def disable_bb_potentials(self):
        '''
        Disable all bb potentials setting spring constants t0 0
        '''
        self.update_harmonic_angle('b-b-soft-angle', spring_constant=0)
        self.update_harmonic_angle('b-b-cross-angle', spring_constant=0)

        self.update_harmonic_bond('b-b-soft', spring_constant=0)
        self.update_harmonic_bond('b-b-cross', spring_constant=0)

    def enable_bb_potentials(self, spring_constant=1000):
        '''
        Enable bb potentials setting the right spring constants
        '''
        self.update_harmonic_angle('b-b-soft-angle', spring_constant=spring_constant)
        self.update_harmonic_angle('b-b-cross-angle', spring_constant=spring_constant)

        self.update_harmonic_bond('b-b-soft', spring_constant=spring_constant)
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
        self.harmonic_bond.bond_coeff.set('p-p-rigid', k=rigid_spring_constant, r0=0.680)
        self.harmonic_bond.bond_coeff.set('p-p-cross', k=soft_spring_constant,  r0=0.680)
        self.harmonic_bond.bond_coeff.set('p-p-soft',  k=soft_spring_constant,  r0=0.680)
        self.harmonic_bond.bond_coeff.set('b-b',       k=rigid_spring_constant, r0=0.340)
        self.harmonic_bond.bond_coeff.set('p-b',       k=rigid_spring_constant, r0=1.000)

        self.harmonic_bond.bond_coeff.set('b-b-cross', k=soft_spring_constant, r0=2.680)
        self.harmonic_bond.bond_coeff.set('b-b-soft',  k=soft_spring_constant, r0=2.680)

    def params_to_harmonic_bonds(self):
        '''
        Update harmonic bond parameters from the sim params dictionary
        '''
        self.harmonic_bond.bond_coeff.set('p-p-rigid', k=self.sim_params['p-p-rigid']['k'],
                                          r0=self.sim_params['p-p-rigid']['r0'])
        self.harmonic_bond.bond_coeff.set('p-p-cross', k=self.sim_params['p-p-cross']['k'],
                                          r0=self.sim_params['p-p-cross']['r0'])
        self.harmonic_bond.bond_coeff.set('p-p-soft', k=self.sim_params['p-p-soft']['k'],
                                          r0=self.sim_params['p-p-soft']['r0'])
        self.harmonic_bond.bond_coeff.set('b-b', k=self.sim_params['b-b']['k'],
                                          r0=self.sim_params['b-b']['r0'])
        self.harmonic_bond.bond_coeff.set('p-b', k=self.sim_params['p-b']['k'],
                                          r0=self.sim_params['p-b']['r0'])

        self.harmonic_bond.bond_coeff.set('b-b-cross', k=self.sim_params['b-b-cross']['k'],
                                          r0=self.sim_params['b-b-cross']['r0'])
        self.harmonic_bond.bond_coeff.set('b-b-soft', k=self.sim_params['b-b-soft']['k'],
                                          r0=self.sim_params['b-b-soft']['r0'])

    def set_harmonic_angles(self, spring_constant=1000.0):
        '''
        Set harmonic bonds
        '''
        self.harmonic_angle = md.angle.harmonic()
        self.harmonic_angle.angle_coeff.set('axis-angle',  k=spring_constant, t0=np.pi)
        self.harmonic_angle.angle_coeff.set('p-b-p-angle', k=spring_constant, t0=120*np.pi/180)
        self.harmonic_angle.angle_coeff.set('b-b-p-angle', k=spring_constant, t0=0.5*np.pi)

        self.harmonic_angle.angle_coeff.set('b-b-cross-angle', k=spring_constant, t0=0.5*np.pi)
        self.harmonic_angle.angle_coeff.set('b-b-soft-angle',  k=spring_constant, t0=0.5*np.pi)

    def update_harmonic_angles(self, spring_constant=1000.0):
        '''
        Set harmonic bonds
        '''
        self.harmonic_angle.angle_coeff.set('axis-angle',  k=spring_constant, t0=np.pi)
        self.harmonic_angle.angle_coeff.set('p-b-p-angle', k=spring_constant, t0=120*np.pi/180)
        self.harmonic_angle.angle_coeff.set('b-b-p-angle', k=spring_constant, t0=0.5*np.pi)

        self.harmonic_angle.angle_coeff.set('b-b-cross-angle', k=spring_constant, t0=0.5*np.pi)
        self.harmonic_angle.angle_coeff.set('b-b-soft-angle',  k=spring_constant, t0=0.5*np.pi)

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
        self.harmonic_angle.angle_coeff.set('axis-angle',  k=self.sim_params['axis-angle']['k'],
                                            t0=self.sim_params['axis-angle']['r0'])
        self.harmonic_angle.angle_coeff.set('p-b-p-angle', k=self.sim_params['p-b-p-angle']['k'],
                                            t0=self.sim_params['p-b-p-angle']['r0'])
        self.harmonic_angle.angle_coeff.set('b-b-p-angle', k=self.sim_params['b-b-p-angle']['k'],
                                            t0=self.sim_params['b-b-p-angle']['r0'])

        self.harmonic_angle.angle_coeff.set('b-b-cross-angle', k=self.sim_params['b-b-cross-angle']['k'],
                                            t0=self.sim_params['b-b-cross-angle']['r0'])
        self.harmonic_angle.angle_coeff.set('b-b-soft-angle', k=self.sim_params['b-b-soft-angle']['k'],
                                            t0=self.sim_params['b-b-soft-angle']['r0'])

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
        self.dtable = md.dihedral.table(width=1000)
        self.dtable.dihedral_coeff.set('backbone-dihedral', func=origamisimtools.cosine_dihedral,
                                       coeff=dict(kappa=spring_constant, theta0=self.origami.angle_per_bp))

    def update_harmonic_dihedrals(self, spring_constant=1000):
        '''
        Update harmonic dihedrals
        '''
        self.dtable.dihedral_coeff.set('backbone-dihedral', func=origamisimtools.cosine_dihedral,
                                       coeff=dict(kappa=spring_constant, theta0=self.origami.angle_per_bp))

    def params_to_harmonic_dihedrals(self):
        '''
        Update harmonic dihedral parameters from sim params
        '''

        self.dtable.dihedral_coeff.set('backbone-dihedral', func=origamisimtools.cosine_dihedral,
                                       coeff=dict(kappa=self.sim_params['backbone-dihedral']['k'],
                                                  theta0=self.sim_params['backbone-dihedral']['r0']))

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
            self.langevin[include_crossover] = md.integrate.langevin(group=self.final_group, dscale=1, kT=kT, seed=rand_seed)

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
            run_upto(self.num_steps)
            self.nve[include_crossover].disable()

        # 2. Use nvt integrator
        if nvt_steps > 0:
            self.num_steps += nvt_steps

            self.nvt[include_crossover].enable()
            run_upto(self.num_steps)
            self.nvt[include_crossover].disable()

        # 3. Use langevin integrator
        if langevin_steps > 0:
            self.num_steps += langevin_steps

            self.langevin[include_crossover].enable()
            run_upto(self.num_steps)
            self.langevin[include_crossover].disable()

    def folding_protocol_run(self, nve_steps=0, nvt_steps=0, langevin_steps=0, include_crossover=True):
        '''
        Folding protocol run upto
        '''
        # 1. Use nve integrator
        if nve_steps > 0:
            self.num_steps += nve_steps

            self.nve[include_crossover].enable()
            run_upto(self.num_steps)
            self.nve[include_crossover].disable()

        # 2. Use nvt integrator
        if nvt_steps > 0:
            self.nvt[include_crossover].enable()
            run(nvt_steps)
            self.nvt[include_crossover].disable()

        # 3. Use langevin integrator
        if langevin_steps > 0:

            self.langevin[include_crossover].enable()
            run(langevin_steps)
            self.langevin[include_crossover].disable()


def parse_sim_parameters(parameter_input):
    '''
    Parse  parameter input
    '''
    # Get the parameter groups
    groups = parameter_input.split('.')

    # Get the functions and its parameters
    parameter_lists = [group.split(':') for group in groups]

    # Create the parameters dictionary
    parameter_dict = {}
    for parameter_list in parameter_lists:
        potential_type = None
        if len(parameter_list) > 0:
            potential_type = parameter_list[0]
            parameter_dict[potential_type] = {}
        else:
            continue
        if len(parameter_list) > 1:
            parameter_dict[potential_type]['k']  = float(parameter_list[1])

        if len(parameter_list) > 2:
            parameter_dict[potential_type]['r0'] = float(parameter_list[2])

    return parameter_dict


def write_input_parameters(fname, args_dict):
    '''
    Write input parameters
    '''
    f = open(fname, 'w')

    for key, value in sorted(args_dict.items(), key=lambda x: x[0]):
        f.write('%-10s: %-10s\n' % (key, value))

    f.close()


def main():

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument("-i",   "--input",    type=str,   help="Cadnano json file")
    parser.add_argument("-o",   "--output",   type=str,   help="Output directory", default=None)

    parser.add_argument("-bs",    "--boxscale",   type=float, help="Box scale",                 default=100)
    parser.add_argument("-rbljs", "--rbljscale",  type=float, help="RB LJ box scale",           default=2.0)
    parser.add_argument("-rbljb", "--rbljbuffer", type=float, help="RB LJ box buffer distance", default=10.0)

    parser.add_argument("-cgljs", "--cgljscale",  type=float, help="CG3B LJ box scale",           default=2.0)
    parser.add_argument("-cgljb", "--cgljbuffer", type=float, help="CG3B LJ box buffer distance", default=10.0)

    parser.add_argument("-gpu", "--gpu",      type=int,   help="Id of gpu to run",       default=0)
    parser.add_argument("-cpu", "--cpu", action='store_true', help="For the simulation on CPU")
    parser.add_argument("-vmd", "--vmd",  action='store_true', help="Make IMD connection with VMD")

    parser.add_argument("-maxhours", "--maxhours", type=float, help="Maximum simulation hours", default=1.0)
    parser.add_argument("-verbose", "--verbose", type=int, help="Verbose level", default=0)

    parser.add_argument("-bodyfactor",    "--bodyfactor", type=float, help="Body expansioon coefficient", default=2.0)
    parser.add_argument("-latticefactor", "--latticefactor", type=float, help="Lattice expansioon coefficient", default=1.34)

    parser.add_argument("-nickfactor", "--nickfactor", type=float,
                        help="Nick stiffness factor", default=0.01)

    parser.add_argument("-rb",  "--rb",       type=str, choices=['multi', 'minimize', 'single', 'skip'], default='minimize',
                        help="Rigidbody simulation protocol")
    parser.add_argument("-rbparams", "--rbparams", type=str,
                        help="Potential parameters for rigid body simulation", default='')
    parser.add_argument("-rbcutoff", "--rbcutoff", type=float,
                        help="RB interbody distance cutoff value to end the multistep iteration", default=10.0)
    parser.add_argument("-rbnitr", "--rbnitr", type=int,
                        help="Number of iterations for the RB multistep protocol", default=10)
    parser.add_argument("-rbnsteps", "--rbnsteps", type=int,
                        help="Number of steps for each iteration of RB multistep protocol", default=1e5)
    parser.add_argument("-rbfsteps", "--rbfsteps", type=int,
                        help="Final number of steps for the RB multistep protocol", default=1e5)
    parser.add_argument("-rbport",  "--rbport", type=int, help="RB TCP port to communicate with VMD-IMD", default=10000)
    parser.add_argument("-skiprbfinal", "--skiprbfinal",  action='store_true', help="Skip the final LJ minimization and langevin run for RB")

    parser.add_argument("-cg",  "--cg",       type=str, choices=['single', 'multi', 'minimize', 'short'], default='minimize',
                        help="Coarse grain simulation protocol")
    parser.add_argument("-cgparams", "--cgparams", type=str,
                        help="Potential parameters for coarse-grained simulation", default='')
    parser.add_argument("-cgnitr", "--cgnitr", type=int,
                        help="Number of iterations for the CG3B multistep protocol", default=2)
    parser.add_argument("-cgnsteps", "--cgnsteps", type=int,
                        help="Number of steps for each iteration of CG3B multistep protocol", default=1e6)
    parser.add_argument("-cgfsteps", "--cgfsteps", type=int,
                        help="Final number of steps for the CG3B multistep protocol", default=1e6)
    parser.add_argument("-cgport", "--cgport", type=int, help="CG3B TCP port to communicate with VMD-IMD",
                        default=11000)
    parser.add_argument("-cgtemp", "--cgtemp", type=float, help="CG3B final langevin dynamics temperature in kT",
                        default=1.0)
    parser.add_argument("-cgdistcutoff", "--cgdistcutoff", type=float, help="CG3B far-near distance cutoff",
                        default=5.0)

    parser.add_argument("-noncircular",   "--noncircular",  action='store_true',
                        help="Treat scaffold as non-circular")
    parser.add_argument("-restartcg",   "--restartcg",  action='store_true',
                        help="Restarts CG3B simulation")
    parser.add_argument("-config",   "--config", type=str,   help="YAML format config file", default='')
    parser.add_argument("-fullatom", "--fullatom",  action='store_true',
                        help="Export full atom pdb")

    parser.add_argument("-nosim", "--nosimulation",  action='store_true',
                        help="Do not perform the simulation")

    parser.add_argument("-nodihedral", "--nodihedral",  action='store_true',
                        help="Do not have backbone dihedral potential")

    args = parser.parse_args()

    # Prepare args dict
    args_dict = {'input':       args.input,
                 'output':      args.output,
                 'boxscale':    args.boxscale,
                 'rbljscale':   args.rbljscale,
                 'rbljbuffer':  args.rbljbuffer,
                 'cgljscale':   args.cgljscale,
                 'cgljbuffer':  args.cgljbuffer,
                 'gpu':         args.gpu,
                 'cpu':         args.cpu,
                 'vmd':         args.vmd,
                 'maxhours':    args.maxhours,
                 'verbose':     args.verbose,
                 'nickfactor':  args.nickfactor,
                 'bodyfactor':  args.bodyfactor,
                 'latticefactor': args.latticefactor,
                 'rb':          args.rb,
                 'rbnitr':      args.rbnitr,
                 'rbnsteps':    args.rbnsteps,
                 'rbfsteps':    args.rbfsteps,
                 'rbcutoff':    args.rbcutoff,
                 'rbparams':    args.rbparams,
                 'skiprbfinal': args.skiprbfinal,
                 'cg':          args.cg,
                 'cgnitr':      args.cgnitr,
                 'cgnsteps':    args.cgnsteps,
                 'cgfsteps':    args.cgfsteps,
                 'cgparams':    args.cgparams,
                 'cgtemp':      args.cgtemp,
                 'cgdistcutoff':args.cgdistcutoff,
                 'restartcg':   args.restartcg,
                 'noncircular': args.noncircular,
                 'rbport':      args.rbport,
                 'cgport':      args.cgport,
                 'fullatom':    args.fullatom,
                 'nosimulation':args.nosimulation,
                 'nodihedral':  args.nodihedral
                 }

    # Read config file
    config_dict = {}
    if os.path.isfile(args.config):
        config_dict = misctools.read_yaml_config(args.config)

    # Assign contents of config dictionary to args_dict
    misctools.assign_dicts(config_dict, args_dict)

    # Check if the input file exists
    if args_dict['input'] is None or not os.path.isfile(args_dict['input']):
        parser.print_help()
        sys.exit('Input file does not exist!')

    # Parse the simulation parameters
    rb_sim_parameters    = misctools.parse_sim_parameters(args_dict['rbparams'])
    cg3b_sim_parameters  = misctools.parse_sim_parameters(args_dict['cgparams'])

    # No dihedral
    if args_dict['nodihedral']:
        cg3b_sim_parameters['backbone-dihedral'] = {'k': 0}
        cg3b_sim_parameters['backbone-dihedral-nick'] = {'k': 0}
        
    # Initialize cadnano
    app = cadnano.app()
    doc = app.document = Document()

    # Read cadnano input file
    doc.readFile(args_dict['input'])

    # Parse the structure for simulation
    new_origami      = Origami()
    new_origami.part = doc.activePart()

    new_origami.set_output_directory(args_dict['input'], args_dict['output'])
    new_origami.get_oligos()
    new_origami.set_circularize(not args_dict['noncircular'])
    new_origami.get_scaffolds()
    new_origami.set_soft_far_distance_cutoff(args_dict['cgdistcutoff'])

    # Circularize scaffolds if the scaffold is circular
    if not args_dict['noncircular']:
        new_origami.circularize_scaffolds()

    new_origami.read_oligos()
    new_origami.create_nucleotide_groups()
    new_origami.count_skips_inserts()
    new_origami.incorporate_skips()
    new_origami.incorporate_inserts()
    new_origami.create_connections()
    new_origami.shrink_helices()
    new_origami.cluster_nucleotide_groups()
    new_origami.assign_ssDNA_cluster_groups()
    new_origami.shift_nucleotides()
    new_origami.center_origami()
    new_origami.expand_bodies(args_dict['bodyfactor'])
    new_origami.determine_box_dimensions()
    new_origami.sort_rigid_soft_bodies()
    new_origami.find_central_ssDNA_nucleotides(include_all=False, max_bodies=1)
    new_origami.expand_lattice(args_dict['latticefactor'])
    new_origami.initialize_rigid_bodies()
    new_origami.set_nucleotide_sequences()
    new_origami.set_nucleotide_types()

    # Determine CG3B simulation settings based on the number of dsDNA skips and inserts
    if new_origami.get_dsDNA_skips_inserts() == 0:
        args_dict['cg']     = 'single'
        args_dict['cgnitr'] = 1

    # Set output files
    head, tail      = os.path.split(args_dict['input'])
    root, ext       = os.path.splitext(tail)

    # Simulation output files
    message_output       = new_origami.output_directory+'/'+root+'_messages.txt'
    RB_init_xml          = new_origami.output_directory+'/'+root+'_RB_init.xml'
    RB_init_vmd          = new_origami.output_directory+'/'+root+'_RB_vmd.init'
    RB_init_pdb          = new_origami.output_directory+'/'+root+'_RB_init.pdb'
    RB_init_full_pdb     = new_origami.output_directory+'/'+root+'_RB_init_FULL.pdb'
    RB_init_gsd          = new_origami.output_directory+'/'+root+'_RB_init.gsd'
    RB_restart_filename  = new_origami.output_directory+'/'+root+'_RB_restart.gsd'
    RB_output_filename   = new_origami.output_directory+'/'+root+'_RB.gsd'
    RB_backup_filename   = new_origami.output_directory+'/'+root+'_RB_backup.gsd'
    RB_final_filename    = new_origami.output_directory+'/'+root+'_RB_final.gsd'
    RB_final_pdb         = new_origami.output_directory+'/'+root+'_RB_final.pdb'
    RB_final_full_pdb    = new_origami.output_directory+'/'+root+'_RB_final_FULL.pdb'
    RB_log_filename      = new_origami.output_directory+'/'+root+'_RB.log'

    CG3B_init_xml          = new_origami.output_directory+'/'+root+'_CG3B_init.xml'
    CG3B_init_vmd          = new_origami.output_directory+'/'+root+'_CG3B_vmd.init'
    CG3B_init_pdb          = new_origami.output_directory+'/'+root+'_CG3B_init.pdb'
    CG3B_init_full_pdb     = new_origami.output_directory+'/'+root+'_CG3B_init_FULL.pdb'
    CG3B_init_gsd          = new_origami.output_directory+'/'+root+'_CG3B_init.gsd'
    CG3B_restart_filename  = new_origami.output_directory+'/'+root+'_CG3B_restart.gsd'
    CG3B_final_pdb         = new_origami.output_directory+'/'+root+'_CG3B_final.pdb'
    CG3B_final_full_pdb    = new_origami.output_directory+'/'+root+'_CG3B_final_FULL.pdb'
    CG3B_output_filename   = new_origami.output_directory+'/'+root+'_CG3B.gsd'
    CG3B_backup_filename   = new_origami.output_directory+'/'+root+'_CG3B_backup.gsd'
    CG3B_log_filename      = new_origami.output_directory+'/'+root+'_CG3B.log'

    args_filename        = new_origami.output_directory+'/args.yaml'
    rb_params_filename   = new_origami.output_directory+'/rb_simparams.txt'
    cg3b_params_filename = new_origami.output_directory+'/cg3b_simparams.txt'

    # Write args to args file
    misctools.write_config_file(args_filename, args_dict)

    # Prepare for Rigid-Body simulation
    new_origami.prepare_RB_rigid_body_centers()
    new_origami.prepare_RB_rigid_body_particles()
    new_origami.prepare_RB_harmonic_bonds()
    new_origami.prepare_RB_dummy_bonds()
    new_origami.prepare_RB_special_bonds()
    new_origami.prepare_CG3B_PDB_particles()

    # If full atom option is ON
    if args_dict['fullatom']:
        new_origami.prepare_FULL_PDB_particles()

    # Check the topology of the interbody bonds
    # new_origami.check_interbody_connections()

    # Initialize RB simulation
    RB_simulation         = new_origami.RB_simulation
    RB_simulation.origami = new_origami
    RB_simulation.set_wall_time(args_dict['maxhours'])
    RB_simulation.determine_box_dimensions(args_dict['boxscale'])
    RB_simulation.set_box_dimensions()
    RB_simulation.initialize_relax_md(args_dict['gpu'], args_dict['cpu'], args_dict['verbose'], message_output)
    RB_simulation.set_restart_gsd(RB_restart_filename)
    RB_simulation.set_movie_gsd(RB_output_filename)
    RB_simulation.set_backup_gsd(RB_backup_filename)
    RB_simulation.assign_soft_bodies()
    RB_simulation.estimate_spherical_proj_params()
    RB_simulation.set_skiprbfinal(args_dict['skiprbfinal'])

    # Read simulation parameters
    RB_simulation.read_sim_parameters(rb_sim_parameters)

    # RB simulation part
    if not os.path.isfile(RB_final_filename):

        # If the final file is not generated, start RB simulation
        RB_simulation.make_snapshot()
        RB_simulation.initialize_particles()

        # Create particles and bonds
        RB_simulation.create_rigid_bodies()
        RB_simulation.create_harmonic_bonds()
        RB_simulation.create_dummy_bonds()
        RB_simulation.create_special_pair_bonds()
        RB_simulation.create_special_harmonic_bonds()

        # Store dump settings
        RB_simulation.dump_settings(overwrite_movie=True)

        # Set particle diameters
        RB_simulation.set_particle_diameter()

        # Write simulation parameters
        RB_simulation.write_simulation_parameters(rb_params_filename)

        # Set logger
        RB_simulation.set_logger(RB_log_filename)

        # Export init PDB
        new_origami.export_CG3B_PDB(RB_init_pdb)

        # Full atom export
        if args_dict['fullatom']:
            new_origami.export_FULL_PDB(RB_init_full_pdb)

        # Quit early if no simulation
        if args_dict['nosimulation']:
            sys.exit('No simulation run will be performed!')

        # Set IMD
        if args_dict['vmd']:
            RB_simulation.set_imd(imd_port=args_dict['rbport'])
            # Write init xml
            RB_simulation.make_init_xml(RB_init_xml)
            # Write VMD init
            RB_simulation.make_init_vmd(RB_init_vmd, imd_port=args_dict['rbport'])
            # Write vmd init file
            RB_simulation.start_vmd()

        RB_simulation.expand_simulation(1.0)

        # Make init gsd file
        RB_simulation.make_init_gsd(RB_init_gsd)

        # Take snapshot of the system
        RB_simulation.take_snapshot()

        # Apply folding protocol
        if len(new_origami.rigid_bodies) == 1 or args_dict['rb'] == 'skip':
            None
        elif args_dict['rb'] == 'single':
            RB_simulation.single_step_protocol(box_scale=args_dict['rbljscale'],
                                               buffer_distance=args_dict['rbljbuffer'],
                                               simulation_steps=args_dict['rbnsteps'],
                                               final_steps=args_dict['rbfsteps'])
        elif args_dict['rb'] == 'multi':
            RB_simulation.multi_body_protocol(box_scale=args_dict['rbljscale'],
                                              buffer_distance=args_dict['rbljbuffer'],
                                              num_steps=args_dict['rbnitr'],
                                              bond_tolerance=args_dict['rbcutoff'],
                                              simulation_steps=args_dict['rbnsteps'],
                                              final_steps=args_dict['rbfsteps'])
        elif args_dict['rb'] == 'minimize':
            RB_simulation.minimize_protocol(box_scale=args_dict['rbljscale'],
                                            buffer_distance=args_dict['rbljbuffer'],
                                            num_steps=args_dict['rbnitr'],
                                            bond_tolerance=args_dict['rbcutoff'],
                                            simulation_steps=args_dict['rbnsteps'],
                                            final_steps=args_dict['rbfsteps'])

        # Store the final snapshot
        RB_simulation.make_init_gsd(RB_final_filename)

        if args_dict['vmd']:
            # Kill vmd
            RB_simulation.kill_vmd()

            # Disable IMD
            RB_simulation.disable_imd()

        # Disable logger
        RB_simulation.disable_logger()

    # Update Origami particle positions, velocities and quaternions
    new_origami.update_from_RB_simulation(RB_final_filename)
    new_origami.center_origami()

    # Shift the rigid bodies to create some space between parts
    new_origami.expand_bodies(scale=1.1)
    new_origami.determine_box_dimensions()

    # Export final PDB
    new_origami.update_CG3B_PDB_particles()
    new_origami.export_CG3B_PDB(RB_final_pdb)

    # Full atom option
    if args_dict['fullatom']:
        new_origami.update_FULL_PDB_particles()
        new_origami.export_FULL_PDB(RB_final_full_pdb)

    # Prepare for CG3B simulation
    new_origami.prepare_CG3B_particles()
    new_origami.prepare_CG3B_lj_map()
    new_origami.set_nucleotide_group_connections()
    new_origami.prepare_CG3B_harmonic_bonds()
    new_origami.prepare_CG3B_harmonic_dihedrals()
    new_origami.prepare_CG3B_harmonic_angles()

    # Start the CG3B simulation
    CG3B_simulation         = new_origami.CG3B_simulation
    CG3B_simulation.origami = new_origami
    CG3B_simulation.reinitialize_relax_md()
    CG3B_simulation.determine_box_dimensions()
    CG3B_simulation.set_restart_gsd(CG3B_restart_filename)
    CG3B_simulation.set_movie_gsd(CG3B_output_filename)
    CG3B_simulation.set_backup_gsd(CG3B_backup_filename)
    CG3B_simulation.set_CG3B_pdb_file(CG3B_final_pdb)
    CG3B_simulation.set_temperature(args_dict['cgtemp'])
    CG3B_simulation.set_nickfactor(args_dict['nickfactor'])

    # Full atom option
    if args_dict['fullatom']:
        CG3B_simulation.set_FULL_pdb_file(CG3B_final_full_pdb)

    # Check if the restart or init file exists
    if not args_dict['restartcg'] and os.path.isfile(CG3B_init_gsd) and os.path.isfile(CG3B_restart_filename):
        CG3B_simulation.init_from_gsd(CG3B_init_gsd, CG3B_restart_filename)
    else:
        CG3B_simulation.make_snapshot()
        CG3B_simulation.initialize_particles()
        CG3B_simulation.expand_simulation(1.0)
        CG3B_simulation.make_init_gsd(CG3B_init_gsd)
        CG3B_simulation.make_init_xml(CG3B_init_xml)

    # Center particles
    CG3B_simulation.center_particles()

    # Export final PDB
    new_origami.update_from_CG3B_simulation(CG3B_init_gsd)
    new_origami.update_CG3B_PDB_particles()
    new_origami.export_CG3B_PDB(CG3B_init_pdb)

    # Full atom option
    if args_dict['fullatom']:
        new_origami.update_FULL_PDB_particles()
        new_origami.export_FULL_PDB(CG3B_init_full_pdb)

    CG3B_simulation.create_harmonic_bonds()
    CG3B_simulation.create_harmonic_angles()
    CG3B_simulation.create_harmonic_dihedrals()

    CG3B_simulation.set_harmonic_bonds()
    CG3B_simulation.set_harmonic_angles()
    CG3B_simulation.set_harmonic_dihedrals()

    # Set particle diameters
    CG3B_simulation.set_particle_diameter()

    # If restartcg is on overwrite the move
    CG3B_simulation.dump_settings(overwrite_movie=args_dict['restartcg'])
    CG3B_simulation.update_sim_parameters(cg3b_sim_parameters)
    CG3B_simulation.write_simulation_parameters(cg3b_params_filename)

    # Set lj potentials
    CG3B_simulation.set_lj_potentials()

    # Set logger
    CG3B_simulation.set_logger(CG3B_log_filename)

    # Take a snapshot
    CG3B_simulation.take_snapshot()

    # Set IMD
    if args_dict['vmd']:
        CG3B_simulation.set_imd(imd_port=args_dict['cgport'])
        # Write init xml
        CG3B_simulation.make_init_xml(CG3B_init_xml)
        # Write VMD init
        CG3B_simulation.make_init_vmd(CG3B_init_vmd, imd_port=args_dict['cgport'])
        # Write vmd init file
        CG3B_simulation.start_vmd()

    # Expand the system to prevent particle collisions if the system is a single body structure
    if len(new_origami.rigid_bodies) == 1:
        CG3B_simulation.expand_simulation(1.0)

    # Apply the coarse-grained protocol
    if args_dict['cg'] == 'multi':
        CG3B_simulation.multi_step_simulate_protocol(box_scale=args_dict['cgljscale'],
                                                     buffer_distance=args_dict['cgljbuffer'],
                                                     num_steps=args_dict['cgnitr'],
                                                     simulation_steps=args_dict['cgnsteps'],
                                                     final_steps=args_dict['cgfsteps'],
                                                     dt=0.0001)
    elif args_dict['cg'] == 'single':
        CG3B_simulation.single_step_protocol(box_scale=args_dict['cgljscale'],
                                             buffer_distance=args_dict['cgljbuffer'],
                                             num_steps=args_dict['cgnitr'],
                                             simulation_steps=args_dict['cgnsteps'],
                                             final_steps=args_dict['cgfsteps'],
                                             dt=0.001)
    elif args_dict['cg'] == 'minimize':
        CG3B_simulation.multi_step_minimize_protocol(box_scale=args_dict['cgljscale'],
                                                     buffer_distance=args_dict['cgljbuffer'],
                                                     num_steps=args_dict['cgnitr'],
                                                     simulation_steps=args_dict['cgnsteps'],
                                                     final_steps=args_dict['cgfsteps'],
                                                     dt=0.001)
    elif args_dict['cg'] == 'short':
        CG3B_simulation.short_protocol(box_scale=args_dict['cgljscale'],
                                       buffer_distance=args_dict['cgljbuffer'],
                                       simulation_steps=args_dict['cgnsteps'],
                                       final_steps=args_dict['cgfsteps'],
                                       dt=0.001)

    if args_dict['vmd']:
        # Kill vmd
        CG3B_simulation.kill_vmd()
        # Disable IMD
        CG3B_simulation.disable_imd()

    # Disable logger
    CG3B_simulation.disable_logger()


if __name__ == "__main__":
    main()
