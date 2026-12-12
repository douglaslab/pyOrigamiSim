#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data model classes for DNA origami structures.
Extracted from origami.py for modularity.
"""

import numpy as np

import origamitools.mathtools as mathtools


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
            if num_elements_in_group == self.num_groups_per_set:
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
        self.nick                     = False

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

    def is_nick(self):
        current_nucleotide_pair = self.current_nucleotide.pair_nucleotide
        if self.is_dsDNA_connection() and current_nucleotide_pair.reverse_connection is None:
            self.nick = True
        return self.nick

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
        self.color_rgb                    = None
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
        self.UC3B_sim_particle_ids        = {'base': None, 'phosphate': None}

        # Coarse Grain Single Bead simulation parameters
        self.CG1B_sim_particle_ids        = {'base': None}

        # UC3B simulation parameters
        self.UC3B_PDB_serialId            = {'base': None, 'phosphate': None}

        # PDB variables
        self.UC3B_PDB_resId               = None
        self.UC3B_PDB_chainId             = None
        self.UC3B_PDB_resName             = None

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
        Set orthogonal vector after Gram-Schmidt projecting ref_base_vec
        perpendicular to ref_axis_vec so ref_frame is an exact SO(3) triad.
        '''
        base_perp = self.ref_base_vec - np.dot(self.ref_base_vec, self.ref_axis_vec) * self.ref_axis_vec
        if np.linalg.norm(base_perp) > 1e-12:
            self.ref_base_vec = mathtools.unit_vector(base_perp)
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
        self.mass                  = 1.0                  # H297-compatible center mass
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

        # Preserve the H297 rigid-center dynamics.  The represented sites set
        # the center position, while HOOMD integrates a unit-mass center with
        # unit diagonal inertia.
        self.center_mass = mathtools.center_mass(self.coordinates)
        self.mass = 1.0
        self.moment_inertia = np.array([1.0, 1.0, 1.0])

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

        # Preserve the H297 rigid-center dynamics.  The force schedule and
        # timestep were calibrated with unit center mass and inertia.
        self.center_mass = mathtools.center_mass(self.coordinates)
        self.mass = 1.0
        self.moment_inertia = np.array([1.0, 1.0, 1.0])

        # Center velocity
        self.center_velocity = np.array([0.0, 0.0, 0.0])

        # Determine dimensions
        self.determine_dimensions()

        # Create virtual helices
        self.create_virtual_helices()
