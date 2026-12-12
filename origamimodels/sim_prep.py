#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simulation preparation helpers extracted from Origami class.

All functions take an origami instance as their first argument.
These handle the setup of RB and UC3B simulation topologies.
"""

import math

import numpy as np

from origamisimulations.simulations import RigidBodySimulation, UC3BodySimulation


def prepare_rb_rigid_body_centers(origami):
    '''
    Prepare RB rigid body centers
    '''
    # Rigid body simulation
    origami.RB_simulation    = RigidBodySimulation()

    # Make rigid body simulation map
    origami.RB_simulation.map2origami = {}

    # Initialize particle id
    particle_id = 0

    # Initialize particle and rigid body types
    origami.RB_simulation.particle_types          = []
    origami.RB_simulation.rigid_body_types        = []

    # Initialize particle positions, moment inertia and type ids
    origami.RB_simulation.particle_positions      = []
    origami.RB_simulation.particle_velocities     = []
    origami.RB_simulation.particle_charges        = []
    origami.RB_simulation.particle_masses         = []
    origami.RB_simulation.particle_moment_inertia = []
    origami.RB_simulation.particle_type_ids       = []
    origami.RB_simulation.particle_diameters      = []

    # 1. Create central rigid body particles
    for rigid_body in origami.rigid_bodies:

        # Assign particle type and ids
        rigid_body_particle_type       = "rigidbody.%d" % (particle_id)
        rigid_body.sim_rigid_body_id   = particle_id
        rigid_body.sim_rigid_body_type = rigid_body_particle_type

        # 1. Add rigid body to particles list
        origami.RB_simulation.rigid_body_types.append(rigid_body.sim_rigid_body_type)

        # 2. Add rigid center mass
        origami.RB_simulation.particle_positions.append(rigid_body.center_mass)

        # 3. Add rigid velocity
        origami.RB_simulation.particle_velocities.append(rigid_body.center_velocity)

        # 4. Add particle charge
        origami.RB_simulation.particle_charges.append(+1)

        # 5. Add rigid moment inertia
        origami.RB_simulation.particle_masses.append(rigid_body.mass)
        origami.RB_simulation.particle_moment_inertia.append(rigid_body.moment_inertia)

        # 6. Add particle type id
        origami.RB_simulation.particle_type_ids.append(particle_id)

        # 7. Add particle diameter
        origami.RB_simulation.particle_diameters.append(2)

        # 8. Add rigid body to rigid body list
        origami.RB_simulation.rigid_bodies.append(rigid_body)

        # 9. Add rigid body to map
        origami.RB_simulation.map2origami[particle_id] = rigid_body

        # Update particle id
        particle_id += 1

    # Add base and phosphate to particle types
    origami.RB_simulation.particle_types   = origami.RB_simulation.rigid_body_types + ['phosphate', 'base', 'dummy']

    # Update number of rigid bodies for simulation
    origami.RB_simulation.num_rigid_bodies = origami.num_rigid_bodies

    # 2. Add soft body atoms to particles list
    for soft_body in origami.soft_bodies:

        # Soft body has a single nucleotide group
        nucleotide_group = soft_body.nucleotide_groups[0]

        # Check if the nucleotide exists
        nucleotide = nucleotide_group.nucleotides[-1] or nucleotide_group.nucleotides[+1]

        # Update particle ids for nucleotide group
        nucleotide.RB_sim_particle_ids["phosphate"] = particle_id

        # Add particle position to list
        origami.RB_simulation.particle_positions.append(nucleotide.coordinates["phosphate"])

        # Add particle velocity to list
        origami.RB_simulation.particle_velocities.append(nucleotide.velocities["phosphate"])

        # Add particle charge
        origami.RB_simulation.particle_charges.append(0)

        # Add particle dimeter
        origami.RB_simulation.particle_diameters.append(0.6)

        # Add particle moment inertia to list
        origami.RB_simulation.particle_masses.append(1.0)
        origami.RB_simulation.particle_moment_inertia.append(np.array([1.0, 1.0, 1.0]))

        # Add particle type id to list
        origami.RB_simulation.particle_type_ids.append(origami.num_rigid_bodies)

        # Update the map
        origami.RB_simulation.map2origami[particle_id] = [nucleotide]

        # Update particle id
        particle_id += 1

        # Update particle ids for nucleotide group
        nucleotide.RB_sim_particle_ids["base"] = particle_id

        # Add particle position to list
        origami.RB_simulation.particle_positions.append(nucleotide.coordinates["base"])

        # Add particle velocity to list
        origami.RB_simulation.particle_velocities.append(nucleotide.velocities["base"])

        # Add particle charge
        origami.RB_simulation.particle_charges.append(0)

        # Add particle dimeter
        origami.RB_simulation.particle_diameters.append(0.3)

        # Add particle moment inertia to list
        origami.RB_simulation.particle_masses.append(1.0)
        origami.RB_simulation.particle_moment_inertia.append(np.array([1.0, 1.0, 1.0]))

        # Add particle type id to list
        origami.RB_simulation.particle_type_ids.append(origami.num_rigid_bodies+1)

        # Update the map
        origami.RB_simulation.map2origami[particle_id] = [nucleotide]

        # Update particle id
        particle_id += 1

    # 3. Make dummy particle at the center=(0,0,0)
    origami.RB_simulation.particle_masses.append(1.0)
    origami.RB_simulation.particle_moment_inertia.append([1, 1, 1])
    origami.RB_simulation.particle_positions.append([0, 0, 0])
    origami.RB_simulation.particle_velocities.append(np.array([0.0, 0.0, 0.0]))
    origami.RB_simulation.particle_type_ids.append(origami.num_rigid_bodies+2)
    origami.RB_simulation.particle_charges.append(0)
    origami.RB_simulation.particle_diameters.append(1.0)

    # Assign dummy particle id
    origami.RB_simulation.dummy_particle_id = particle_id

    # Update particle id
    particle_id += 1

    # Update number of particles
    origami.RB_simulation.num_particles = particle_id


def prepare_rb_rigid_body_particles(origami):
    '''
    Prepare rigid body particles
    '''
    # Initialize particle id
    particle_id = origami.RB_simulation.num_particles

    for rigid_body in origami.rigid_bodies:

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
                    origami.RB_simulation.particle_diameters.append(0.6)

                    # Update the map
                    origami.RB_simulation.map2origami[particle_id] = [nucleotide]

                    # Update base list
                    base_nucleotide_list.append(nucleotide)

                    # Update particle id
                    particle_id += 1

            # Add the base particle type and positions to the list
            rigid_body.sim_particle_types.append("base")
            rigid_body.sim_particle_positions.append(base_nucleotide_list[0].coordinates["base"])
            rigid_body.sim_particle_velocities.append(base_nucleotide_list[0].velocities["base"])
            rigid_body.sim_particle_charges.append(0)
            origami.RB_simulation.particle_diameters.append(0.3)

            # Update nucleotide base particle ids
            for nucleotide in base_nucleotide_list:
                nucleotide.RB_sim_particle_ids["base"] = particle_id

            # Update the map
            origami.RB_simulation.map2origami[particle_id] = base_nucleotide_list

            # Update particle id
            particle_id += 1


def prepare_rb_harmonic_bonds(origami):
    '''
    Prepare RB simulation bonds
    '''
    # Initialize harmonic bonds list
    origami.RB_simulation.harmonic_bonds  = {}
    # Per-bond near/far classification for runtime far-bond-strain checking.
    # Keyed by the same (pa, pb) tuple as harmonic_bonds[...] = "interbody".
    # is_near=True iff same helix AND adjacent nucleotide idx (models.py:145).
    # Used by RigidBodySimulation.check_far_bond_convergence() during the
    # full multi-body compaction loop.
    origami.RB_simulation.interbody_near_map = {}
    # Cadnano-predicted initial P-P distance per interbody bond, keyed by
    # the same (pa, pb) tuple. Feeds `check_far_bond_convergence(per_bond_r0_map=...)`
    # for the upper-bounded strain gate (docs/071_design_specific_r0_gate.md).
    origami.RB_simulation.interbody_r0_map   = {}
    origami.interbody_connections         = []

    # 1. Prepare the phosphate-phosphate backbone bonds
    for previous_nucleotide in origami.null_nucleotides_list:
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
                    origami.RB_simulation.harmonic_bonds[(current_particle_id, next_particle_id)] = "interbody"
                    origami.RB_simulation.interbody_near_map[(current_particle_id, next_particle_id)] = \
                        forward_connection.is_near_contact()
                    origami.RB_simulation.interbody_r0_map[(current_particle_id, next_particle_id)] = \
                        float(forward_connection.determine_p_p_distance())
                    origami.interbody_connections.append(forward_connection)

            # Update previous nucleotide
            previous_nucleotide = current_nucleotide

    # 2. Prepare base-phosphate bonds for the soft bodies
    for soft_body in origami.soft_bodies:

        # Get the nucleotide group
        for nucleotide_group in soft_body.nucleotide_groups:

            # Get the nucleotide
            nucleotide = nucleotide_group.nucleotides[-1] or nucleotide_group.nucleotides[+1]

            # Get the particle ids
            phosphate_id = nucleotide.RB_sim_particle_ids["phosphate"]
            base_id      = nucleotide.RB_sim_particle_ids["base"]

            # Add the bond to dictionary
            origami.RB_simulation.harmonic_bonds[(phosphate_id, base_id)] = "p-b"


def prepare_rb_dummy_bonds(origami):
    '''
    Prepare RB dummy bonds
    '''
    # Initialize special pairs list
    origami.RB_simulation.dummy_bonds  = {}

    for i in range(len(origami.rigid_bodies)):
        # Get first rigid body
        rigid_body_current = origami.rigid_bodies[i]

        # Get rigid body sim id
        rigid_id_current = rigid_body_current.sim_rigid_body_id

        # Add pair to list
        origami.RB_simulation.dummy_bonds[(origami.RB_simulation.dummy_particle_id, rigid_id_current)] = "dummy-rb"

    for i in range(len(origami.central_ssDNA_nucleotides)):
        # Get the nucleotide
        current_nucleotide = origami.central_ssDNA_nucleotides[i]

        # Get phosphate id
        phosphate_id = current_nucleotide.RB_sim_particle_ids["phosphate"]

        # Add pair to list
        origami.RB_simulation.dummy_bonds[(origami.RB_simulation.dummy_particle_id, phosphate_id)] = "dummy-ss"


def prepare_rb_special_bonds(origami):
    '''
    Prepare RB special bonds
    '''
    # Initialize special pairs list
    origami.RB_simulation.special_harmonic_bonds = {}
    origami.RB_simulation.special_pair_bonds = {}

    # Iterate through all rigid body pairs
    for i in range(len(origami.rigid_bodies)):
        # Get first rigid body
        rigid_body_current = origami.rigid_bodies[i]

        # Get rigid body sim id
        rigid_id_current = rigid_body_current.sim_rigid_body_id

        for j in range(i+1, len(origami.rigid_bodies)):
            # Get second rigid body
            rigid_body_other = origami.rigid_bodies[j]

            # Get rigid body sim id
            rigid_id_other   = rigid_body_other.sim_rigid_body_id

            # Add harmonic pair to list
            origami.RB_simulation.special_harmonic_bonds[(rigid_id_current, rigid_id_other)] = "rb-rb-harmonic"

            # Add special pair to list
            origami.RB_simulation.special_pair_bonds[(rigid_id_current, rigid_id_other)] = "rb-rb-pair"

        for j in range(len(origami.central_ssDNA_nucleotides)):
            # Get the nucleotide
            current_nucleotide = origami.central_ssDNA_nucleotides[j]

            # Get phosphate id
            current_phosphate_id = current_nucleotide.RB_sim_particle_ids["phosphate"]

            # Add harmonic pair to list
            origami.RB_simulation.special_harmonic_bonds[(rigid_id_current, current_phosphate_id)] = "rb-ss-harmonic"

            # Add special pair to list
            origami.RB_simulation.special_pair_bonds[(rigid_id_current, current_phosphate_id)] = "rb-ss-pair"

    # Iterate over the central ssDNA nucleotides
    for i in range(len(origami.central_ssDNA_nucleotides)):
        # Get the nucleotide
        current_nucleotide = origami.central_ssDNA_nucleotides[i]

        # Get phosphate id
        current_phosphate_id = current_nucleotide.RB_sim_particle_ids["phosphate"]

        for j in range(i+1, len(origami.central_ssDNA_nucleotides)):

            # Get the nucleotide
            other_nucleotide = origami.central_ssDNA_nucleotides[j]

            # Get phosphate id
            other_phosphate_id = other_nucleotide.RB_sim_particle_ids["phosphate"]

            # Add harmonic pair to list
            origami.RB_simulation.special_harmonic_bonds[(current_phosphate_id, other_phosphate_id)] = "ss-ss-harmonic"

            # Add special pair to list
            origami.RB_simulation.special_pair_bonds[(current_phosphate_id, other_phosphate_id)] = "ss-ss-pair"


def prepare_uc3b_particles(origami):
    '''
    Prepare UC3B rigid body particles
    '''
    # Rigid body simulation
    origami.UC3B_simulation = UC3BodySimulation()

    # Make rigid body simulation map
    origami.UC3B_simulation.map2origami = {}

    # Initialize particle id
    particle_id = 0

    # Initialize particle and rigid body types
    origami.UC3B_simulation.particle_types   = []
    origami.UC3B_simulation.particle_dict    = {}

    # Initialize particle positions, moment inertia and type ids
    origami.UC3B_simulation.particle_positions      = []
    origami.UC3B_simulation.particle_moment_inertia = []
    origami.UC3B_simulation.particle_type_ids       = []
    origami.UC3B_simulation.particle_charges        = []
    origami.UC3B_simulation.particle_diameters      = []

    # Initialize number of particles
    origami.UC3B_simulation.num_particles = 0

    # Iterate over every rigid body
    for body in origami.rigid_bodies+origami.soft_bodies:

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
            if phosphate_type not in origami.UC3B_simulation.particle_dict:
                origami.UC3B_simulation.particle_dict[phosphate_type] = len(origami.UC3B_simulation.particle_types)
                origami.UC3B_simulation.particle_types.append(phosphate_type)

            if base_type not in origami.UC3B_simulation.particle_dict:
                origami.UC3B_simulation.particle_dict[base_type] = len(origami.UC3B_simulation.particle_types)
                origami.UC3B_simulation.particle_types.append(base_type)

            for direction in [-1, +1]:

                # Check if the nucleotide exists
                if nucleotide_group.nucleotides[direction]:

                    # Get nucleotide
                    nucleotide = nucleotide_group.nucleotides[direction]

                    # Update particle ids for nucleotide group
                    nucleotide.UC3B_sim_particle_ids["phosphate"] = particle_id

                    # Add particle type and position to list
                    origami.UC3B_simulation.particle_positions.append(nucleotide.coordinates["phosphate"])
                    origami.UC3B_simulation.particle_moment_inertia.append(np.array([1.0, 1.0, 1.0]))
                    origami.UC3B_simulation.particle_type_ids.append(origami.UC3B_simulation.particle_dict[phosphate_type])
                    origami.UC3B_simulation.particle_charges.append(-1)
                    origami.UC3B_simulation.particle_diameters.append(0.6)

                    # Update the map
                    origami.UC3B_simulation.map2origami[particle_id] = [nucleotide]

                    # Update base list
                    base_nucleotide_list.append(nucleotide)

                    # Update particle id
                    particle_id += 1

            # Add the base particle type and positions to the list
            origami.UC3B_simulation.particle_positions.append(nucleotide.coordinates["base"])
            origami.UC3B_simulation.particle_moment_inertia.append(np.array([1.0, 1.0, 1.0]))
            origami.UC3B_simulation.particle_type_ids.append(origami.UC3B_simulation.particle_dict[base_type])
            origami.UC3B_simulation.particle_charges.append(0)
            origami.UC3B_simulation.particle_diameters.append(0.3)

            # Update nucleotide base particle ids
            for nucleotide in base_nucleotide_list:
                nucleotide.UC3B_sim_particle_ids["base"] = particle_id

            # Update the map
            origami.UC3B_simulation.map2origami[particle_id] = base_nucleotide_list

            # Update particle id
            particle_id += 1

    # Assign num particles
    origami.UC3B_simulation.num_particles = particle_id


def prepare_uc3b_harmonic_bonds(origami):
    '''
    Prepare UC3B harmonic bonds
    '''
    # Initialize harmonic bonds list
    origami.UC3B_simulation.harmonic_bonds  = {}

    # Crossover particles
    origami.UC3B_simulation.crossover_particles = []

    # Soft connection particles
    origami.UC3B_simulation.soft_particles = []

    # Expansion factor
    origami.UC3B_simulation.expansion_factor = 1.0

    for previous_nucleotide in origami.null_nucleotides_list:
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
                current_phosphate_id = forward_connection.current_nucleotide.UC3B_sim_particle_ids["phosphate"]
                next_phosphate_id    = forward_connection.next_nucleotide.UC3B_sim_particle_ids["phosphate"]

                current_base_id = forward_connection.current_nucleotide.UC3B_sim_particle_ids["base"]
                next_base_id    = forward_connection.next_nucleotide.UC3B_sim_particle_ids["base"]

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
                    origami.UC3B_simulation.crossover_particles.append(current_phosphate_id)
                    origami.UC3B_simulation.crossover_particles.append(next_phosphate_id)

                else:
                    # Set soft-bond type
                    p_p_bond_type = "p-p-soft-near"

                    # Check if the distance is above the cutoff value
                    if forward_connection.get_p_p_distance() > origami.soft_far_distance_cutoff:
                        p_p_bond_type = "p-p-soft-far"

                    #  Add soft particles to list
                    origami.UC3B_simulation.soft_particles.append(current_phosphate_id)
                    origami.UC3B_simulation.soft_particles.append(next_phosphate_id)

                if p_p_bond_type is not None:
                    origami.UC3B_simulation.harmonic_bonds[(current_phosphate_id, next_phosphate_id)] = p_p_bond_type

                if b_b_bond_type is not None:
                    origami.UC3B_simulation.harmonic_bonds[(current_base_id, next_base_id)] = b_b_bond_type

            # 2. Create phosphate-base bond
            phosphate_id = current_nucleotide.UC3B_sim_particle_ids["phosphate"]
            base_id      = current_nucleotide.UC3B_sim_particle_ids["base"]

            # Add phosphate-base bond to dictionary
            origami.UC3B_simulation.harmonic_bonds[(phosphate_id, base_id)] = "p-b"

            # Update previous nucleotide
            previous_nucleotide = current_nucleotide

    _prepare_uc3b_pb_diag_bonds(origami)


def _prepare_uc3b_pb_diag_bonds(origami):
    """Add optional axial-diagonal phosphate-to-base bonds (twist-stretch coupling).

    Connects each eligible dsDNA phosphate P_i to base beads B_{i-step} and
    B_{i+step} along the same continuous dsDNA axis run so stretching narrows
    the helix radius (Gore et al., Nature 442, 836, 2006). Default off
    (pb_diag_step == 0) leaves harmonic_bonds completely unchanged.
    """
    sim = origami.UC3B_simulation
    step = int(getattr(sim, 'pb_diag_step', 0) or 0)
    sim.pb_diag_bond_count = 0
    sim.pb_strained_bond_count = 0
    if step <= 0:
        return

    zone = getattr(sim, 'pb_diag_zone', 'all') or 'all'
    if zone not in ('all', 'indel', 'strained'):
        raise ValueError("pb_diag_zone must be 'all', 'indel', or 'strained', got %r" % (zone,))
    strained_k = getattr(sim, 'pb_strained_k', None)
    if strained_k is not None and (not math.isfinite(strained_k) or strained_k < 0):
        raise ValueError("pb_strained_k must be finite and non-negative, got %r" % (strained_k,))

    adjacency, bead_locus, xo_endpoints, _xo_edges = _xo_strain_axis_graph(origami)

    pb_by_base = {}
    for pair, btype in list(sim.harmonic_bonds.items()):
        if btype != 'p-b':
            continue
        a, b = pair
        if a in bead_locus and b not in bead_locus:
            pb_by_base.setdefault(a, []).append((b, pair))
        elif b in bead_locus and a not in bead_locus:
            pb_by_base.setdefault(b, []).append((a, pair))

    max_site_span = getattr(sim, 'xo_strain_max_site_span', 1)
    diag_count = 0
    strained_count = 0
    for chain in _xo_strain_chains(adjacency):
        for run in _xo_strain_axis_runs(chain, bead_locus):
            n_run = len(run)
            if n_run < 2:
                continue
            if zone == 'all':
                eligible = set(range(n_run))
            else:
                eligible = set()
                sites = _xo_strain_sites(run, bead_locus, xo_endpoints, max_site_span)
                stations = []
                for site in sites:
                    pos = site['positions'][0]
                    if not stations or stations[-1]['position'] != pos:
                        stations.append({'position': pos, 'sites': [site]})
                    else:
                        stations[-1]['sites'].append(site)
                for left, right in zip(stations, stations[1:]):
                    a, b = left['position'], right['position']
                    n_eff = b - a
                    n_raw = abs(bead_locus[run[b]][1] - bead_locus[run[a]][1])
                    if n_eff <= 0 or n_raw <= 0:
                        continue
                    is_indel = (n_eff != n_raw)
                    is_strained = is_indel or (abs(n_eff / float(n_raw) - 1.0) > 0.02)
                    if (zone == 'indel' and is_indel) or (zone == 'strained' and is_strained):
                        eligible.update(range(a, b + 1))

            for idx in sorted(eligible):
                base_id = run[idx]
                for phos_id, orig_key in pb_by_base.get(base_id, ()):
                    for delta in (-step, step):
                        j = idx + delta
                        if 0 <= j < n_run:
                            sim.harmonic_bonds[(phos_id, run[j])] = 'p-b-diag'
                            diag_count += 1
                    if strained_k is not None and zone != 'all':
                        sim.harmonic_bonds[orig_key] = 'p-b-strained'
                        strained_count += 1

    sim.pb_diag_bond_count = diag_count
    sim.pb_strained_bond_count = strained_count


def prepare_uc3b_harmonic_angles(origami):
    '''
    Prepare UC3B harmonic angles
    '''
    # 1. Create base-base-base harmonic angle
    for previous_nucleotide in origami.null_nucleotides_list:
        while previous_nucleotide.next_nucleotide:

            # Get the current nucleotide
            current_nucleotide = previous_nucleotide.next_nucleotide

            # Get the forward connection
            forward_connection = current_nucleotide.forward_connection

            # Get the reverse connection
            reverse_connection = current_nucleotide.reverse_connection

            if forward_connection and reverse_connection:

                # Get the simulation particle ids
                previous_base_id     = reverse_connection.next_nucleotide.UC3B_sim_particle_ids["base"]
                current_base_id      = forward_connection.current_nucleotide.UC3B_sim_particle_ids["base"]
                next_base_id         = forward_connection.next_nucleotide.UC3B_sim_particle_ids["base"]

                # Set axis bond type
                axis_bond_type = None

                if(forward_connection.is_near_dsDNA_connection() and reverse_connection.is_near_dsDNA_connection()):
                    # Add the base-base-base bond to dictionary
                    axis_bond_type = "axis-angle-near"
                    if forward_connection.is_nick() or reverse_connection.is_nick():
                        axis_bond_type += "-nick"

                elif forward_connection.is_dsDNA_connection() and reverse_connection.is_dsDNA_connection():
                    axis_bond_type = "axis-angle-far"
                    if forward_connection.is_nick() or reverse_connection.is_nick():
                        axis_bond_type += "-nick"

                elif(forward_connection.is_crossover() and
                     reverse_connection.next_nucleotide.nucleotide_group.is_dsDNA()):
                    axis_bond_type = "b-b-cross-angle"

                # Set axis bond type
                if axis_bond_type is not None:
                    origami.UC3B_simulation.harmonic_angles[(previous_base_id,
                                                             current_base_id,
                                                             next_base_id)] = axis_bond_type

            # Update previous nucleotide
            previous_nucleotide = current_nucleotide

    # 2. Create phosphate-base-phosphate harmonic angle
    for rigid_body in origami.rigid_bodies:
        for nucleotide_group in rigid_body.nucleotide_groups:
            # Get the forward and reverse nucleotides
            forward_nucleotide = nucleotide_group.nucleotides[+1]
            reverse_nucleotide = nucleotide_group.nucleotides[-1]

            # Check if both nucleotides exist
            if forward_nucleotide and reverse_nucleotide:
                # Get the particle ids
                forward_phosphate_id = forward_nucleotide.UC3B_sim_particle_ids["phosphate"]
                reverse_phosphate_id = reverse_nucleotide.UC3B_sim_particle_ids["phosphate"]
                base_id = forward_nucleotide.UC3B_sim_particle_ids["base"]

                # Add the phosphate bond to dictionary
                origami.UC3B_simulation.harmonic_angles[(forward_phosphate_id,
                                                          base_id,
                                                          reverse_phosphate_id)] = "p-b-p-angle"


def remove_collapsed_duplex_topology(origami):
    """Remove undefined force terms at a same-slot duplex strand turn.

    A paired nucleotide group deliberately shares one base particle between
    its two strands. Some valid caDNAno 2.5 designs connect those strands at
    the same virtual-helix slot. Their phosphate connection remains a real
    bond, but the corresponding base-axis bond, angles, and dihedral collapse
    onto a repeated base particle. HOOMD rejects repeated particle tags and
    the collapsed terms have no defined geometry, so omit only that recognized
    shared-base case and reject every other repeated-particle topology.
    """
    simulation = origami.UC3B_simulation
    topology = (
        ('bonds', simulation.harmonic_bonds, ('b-b-',)),
        ('angles', simulation.harmonic_angles,
         ('axis-angle-', 'b-b-p-angle-', 'b-b-cross-angle')),
        ('dihedrals', simulation.harmonic_dihedrals,
         ('backbone-dihedral-', 'b-b-cross-dihedral')),
    )
    omitted = {}
    for label, terms, allowed_prefixes in topology:
        remove = []
        for particle_ids, term_type in terms.items():
            repeated = {
                particle_id for particle_id in particle_ids
                if particle_ids.count(particle_id) > 1
            }
            if not repeated:
                continue
            recognized = str(term_type).startswith(allowed_prefixes)
            for particle_id in repeated:
                nucleotides = simulation.map2origami.get(particle_id, ())
                recognized = recognized and len(nucleotides) == 2
                if recognized:
                    first, second = nucleotides
                    recognized = (
                        first.pair_nucleotide is second and
                        second.pair_nucleotide is first)
            if not recognized:
                raise ValueError(
                    'UC3B %s term %s (%s) repeats a particle outside a '
                    'same-slot paired-base turn' %
                    (label[:-1], particle_ids, term_type))
            remove.append(particle_ids)

        for particle_ids in remove:
            del terms[particle_ids]
        omitted[label] = len(remove)

    simulation.collapsed_duplex_topology_omissions = omitted
    return omitted


def _nucleotide_identity(nucleotide):
    """Return a JSON-safe caDNAno identity for a topology warning."""
    key = getattr(nucleotide, 'key', None)
    if key is not None:
        return list(key)
    return [
        int(getattr(nucleotide, 'vh', -1)),
        int(getattr(nucleotide, 'idx', -1)),
        int(getattr(nucleotide, 'direction', 0)),
    ]


def apply_extreme_backbone_policy(origami, cutoff_nm=100.0,
                                  policy='attempt'):
    """Detect, reject, or omit unresolved extreme backbone closures.

    caDNAno can connect two occupied duplex endpoints without representing the
    intervening single-stranded path.  When the endpoints start hundreds of
    nanometres apart, treating that pointer as an ordinary rigid duplex edge
    creates a very large harmonic force.  ``omit`` cuts force terms that span
    one of those detected edges and any long soft connector bonds in the same
    design.  Short ``p-p-soft-near`` bonds remain intact; in this explicit
    approximation, ``p-p-soft-far`` links whose endpoints start beyond the
    model's near-contact cutoff are treated as unresolved unpaired connectors.

    ``attempt`` preserves the historical model and only reports the hazard.
    ``error`` also preserves topology so the caller can issue a clear support
    error before HOOMD is initialized.
    """
    cutoff_nm = float(cutoff_nm)
    if not math.isfinite(cutoff_nm) or cutoff_nm <= 0:
        raise ValueError('extreme-backbone cutoff must be finite and positive')
    if policy not in ('attempt', 'omit', 'error'):
        raise ValueError('unknown extreme-backbone policy: %s' % policy)

    simulation = origami.UC3B_simulation
    records = []
    seen_edges = set()
    base_edges = set()
    phosphate_edges = set()

    for null_nucleotide in origami.null_nucleotides_list:
        previous_nucleotide = null_nucleotide
        seen_nucleotides = set()
        while previous_nucleotide.next_nucleotide:
            current_nucleotide = previous_nucleotide.next_nucleotide
            marker = id(current_nucleotide)
            if marker in seen_nucleotides:
                break
            seen_nucleotides.add(marker)
            connection = current_nucleotide.forward_connection
            if connection and connection.is_far_dsDNA_connection():
                distance_nm = float(connection.determine_p_p_distance())
                if distance_nm >= cutoff_nm:
                    nxt = connection.next_nucleotide
                    base_edge = frozenset((
                        int(current_nucleotide.UC3B_sim_particle_ids['base']),
                        int(nxt.UC3B_sim_particle_ids['base']),
                    ))
                    phosphate_edge = frozenset((
                        int(current_nucleotide.UC3B_sim_particle_ids['phosphate']),
                        int(nxt.UC3B_sim_particle_ids['phosphate']),
                    ))
                    edge_key = (base_edge, phosphate_edge)
                    if edge_key not in seen_edges:
                        seen_edges.add(edge_key)
                        base_edges.add(base_edge)
                        phosphate_edges.add(phosphate_edge)
                        records.append({
                            'current': _nucleotide_identity(current_nucleotide),
                            'next': _nucleotide_identity(nxt),
                            'initial_p_p_distance_nm': distance_nm,
                        })
            previous_nucleotide = current_nucleotide

    omitted_by_class = {'bonds': 0, 'angles': 0, 'dihedrals': 0}
    omitted_by_type = {}
    if policy == 'omit' and records:
        topology = (
            ('bonds', simulation.harmonic_bonds),
            ('angles', simulation.harmonic_angles),
            ('dihedrals', simulation.harmonic_dihedrals),
        )
        for topology_class, terms in topology:
            remove = []
            for particle_ids, term_type in terms.items():
                if '-far' not in str(term_type):
                    continue
                term_type = str(term_type)
                particle_set = frozenset(int(value) for value in particle_ids)
                if topology_class == 'bonds':
                    matches = (
                        particle_set in base_edges or
                        particle_set in phosphate_edges or
                        term_type == 'p-p-soft-far'
                    )
                else:
                    matches = any(
                        len(edge) == 2 and edge.issubset(particle_set)
                        for edge in base_edges)
                if matches:
                    remove.append((particle_ids, term_type))

            for particle_ids, term_type in remove:
                del terms[particle_ids]
                omitted_by_class[topology_class] += 1
                omitted_by_type[term_type] = omitted_by_type.get(
                    term_type, 0) + 1

    records.sort(key=lambda record: (
        record['current'], record['next'], record['initial_p_p_distance_nm']))
    report = {
        'schema': 'origamisim.extreme_backbone_policy/v1',
        'policy': policy,
        'cutoff_nm': cutoff_nm,
        'detected_connection_count': len(records),
        'minimum_detected_distance_nm': min(
            (record['initial_p_p_distance_nm'] for record in records),
            default=None),
        'maximum_detected_distance_nm': max(
            (record['initial_p_p_distance_nm'] for record in records),
            default=None),
        'omitted_topology_counts': omitted_by_class,
        'omitted_term_type_counts': dict(sorted(omitted_by_type.items())),
        'omitted_unpaired_soft_connector_bonds': omitted_by_type.get(
            'p-p-soft-far', 0),
        'connections': records,
    }
    simulation.extreme_backbone_policy_report = report
    return report


class XOStrainTopologyError(RuntimeError):
    '''Raised when the crossover-strain rule meets topology it cannot classify.

    The rule assigns physics per junction, so a silent fallback would produce a
    quietly mixed model.  Every ambiguity is therefore an error carrying the
    offending bead ids, not a warning.
    '''


def _quantize_half_up(value, width):
    '''Quantize to a multiple of `width`, rounding halves away from zero.

    Python's round() is ties-to-even, which quantizes +5 deg to bin 0 but +15
    deg to bin 20 (and -5 to 0 but -15 to -20).  That makes the type a run gets
    depend on which side of an even bin its strain lands, which is not a
    physical distinction.  Half-away-from-zero is sign-symmetric.
    '''
    scaled = value / width
    if scaled >= 0:
        return math.floor(scaled + 0.5) * width
    return -(math.floor(-scaled + 0.5) * width)


def _xo_strain_enabled(sim):
    '''Whether any topology-aware crossover-strain consumer is active.'''
    return (sim.xo_strain_phi_scale is not None or
            sim.xo_strain_r0_scale is not None)


def _xo_strain_edge_key(current, nxt):
    '''Stable identity for one phosphodiester crossover connection.

    Base beads are shared by the scaffold and staple nucleotides in a duplex,
    so a base-bead pair cannot preserve which strand actually crosses.  The
    nucleotide keys include virtual helix, slot, direction, and insert number
    (when present), which is the identity needed through final force assignment.
    '''
    if current.key is None or nxt.key is None:
        raise XOStrainTopologyError(
            "crossover nucleotide is missing its caDNAno key")
    return tuple(sorted((tuple(current.key), tuple(nxt.key))))


def _xo_strain_axis_graph(origami):
    '''Build the dsDNA axis graph and strand-specific crossover inventories.

    This is the same b-b-near/b-b-far graph used to build the axis bonds, so
    spans are measured along real connectivity rather than by pairing caDNAno
    records across disconnected oligos.  Walking the graph also makes the span
    skip-aware for free: a skip removes a bead, so it shortens the graph step
    count without changing the caDNAno slot distance.

    Crossover records deliberately retain nucleotide-edge, strand-family, and
    helix-pair identity.  Reducing them to a set of shared base beads loses both
    scaffold/staple identity and the information needed for exact assignment.
    '''
    adjacency, bead_locus = {}, {}
    xo_edges, xo_endpoints = {}, {}
    scaffold_oligos = set(id(oligo)
                          for oligo in getattr(origami, "scaffolds", ()))

    def register_locus(bead, nucleotide):
        bead = int(bead)
        locus = (int(nucleotide.vh), int(nucleotide.idx))
        prior = bead_locus.get(bead)
        if prior is not None and prior != locus:
            raise XOStrainTopologyError(
                "base bead %d maps to incompatible caDNAno loci %s and %s" %
                (bead, prior, locus))
        bead_locus[bead] = locus

    for null_nucleotide in origami.null_nucleotides_list:
        previous = null_nucleotide
        seen = set()
        while previous.next_nucleotide:
            current = previous.next_nucleotide
            marker = id(current)
            if marker in seen:
                break
            seen.add(marker)
            connection = current.forward_connection
            if connection:
                nxt = connection.next_nucleotide
                a = current.UC3B_sim_particle_ids["base"]
                b = nxt.UC3B_sim_particle_ids["base"]
                if a is not None and b is not None:
                    a, b = int(a), int(b)
                    register_locus(a, current)
                    register_locus(b, nxt)
                    if connection.is_near_dsDNA_connection() or connection.is_far_dsDNA_connection():
                        adjacency.setdefault(a, set()).add(b)
                        adjacency.setdefault(b, set()).add(a)
                    elif connection.is_crossover():
                        current_family = (
                            "scaffold" if id(current.oligo) in scaffold_oligos
                            else "staple")
                        next_family = (
                            "scaffold" if id(nxt.oligo) in scaffold_oligos
                            else "staple")
                        if current_family != next_family:
                            raise XOStrainTopologyError(
                                "crossover edge %s changes strand family from "
                                "%s to %s" %
                                (_xo_strain_edge_key(current, nxt),
                                 current_family, next_family))
                        edge_key = _xo_strain_edge_key(current, nxt)
                        helix_pair = tuple(sorted(
                            (int(current.vh), int(nxt.vh))))
                        phase_eligible = (
                            current.nucleotide_group.is_dsDNA() and
                            nxt.nucleotide_group.is_dsDNA())
                        record = {
                            "key": edge_key,
                            "family": current_family,
                            "helix_pair": helix_pair,
                            "beads": (a, b),
                            "phase_eligible": phase_eligible,
                        }
                        prior = xo_edges.get(edge_key)
                        if prior is not None and prior != record:
                            raise XOStrainTopologyError(
                                "crossover edge %s has conflicting records" %
                                (edge_key,))
                        if prior is None:
                            xo_edges[edge_key] = record
                            if phase_eligible:
                                for bead, partner in ((a, b), (b, a)):
                                    xo_endpoints.setdefault(bead, []).append({
                                        "edge_key": edge_key,
                                        "family": current_family,
                                        "helix_pair": helix_pair,
                                        "partner_bead": partner,
                                    })
            previous = current
    return adjacency, bead_locus, xo_endpoints, xo_edges


def _xo_strain_nick_edges(origami):
    '''Return undirected base-bead pairs bridged by a nicked dsDNA step.'''
    nick_edges = set()
    for null_nucleotide in getattr(origami, 'null_nucleotides_list', ()):
        previous = null_nucleotide
        seen = set()
        while previous.next_nucleotide:
            current = previous.next_nucleotide
            marker = id(current)
            if marker in seen:
                break
            seen.add(marker)
            connection = current.forward_connection
            if (connection and
                    (connection.is_near_dsDNA_connection() or
                     connection.is_far_dsDNA_connection()) and
                    connection.is_nick()):
                nxt = connection.next_nucleotide
                a = current.UC3B_sim_particle_ids["base"]
                b = nxt.UC3B_sim_particle_ids["base"]
                if a is not None and b is not None:
                    a, b = int(a), int(b)
                    nick_edges.add((a, b) if a < b else (b, a))
            previous = current
    return nick_edges


def _xo_strain_chains(adjacency):
    '''Decompose the axis graph into deterministic linear chains.

    The axis graph must be a disjoint union of paths and cycles: a base bead has
    at most one neighbour in each direction along its helix.  Degree > 2 means
    the caller handed us something that is not a helix axis, so it is an error
    rather than something to tie-break through.  Neighbours are sorted so the
    decomposition does not depend on set iteration order.
    '''
    for node in sorted(adjacency):
        degree = len(adjacency[node])
        if degree > 2:
            raise XOStrainTopologyError(
                "UNSUPPORTED_BRANCHED_AXIS: axis bead %d has %d axis "
                "neighbours (%s); the crossover-strain model supports "
                "path/cycle helix axes (degree <= 2), not branch junctions" %
                (node, degree, sorted(adjacency[node])))

    chains, visited = [], set()

    def walk(start):
        chain, prior, current = [], None, start
        while current not in visited:
            chain.append(current)
            visited.add(current)
            candidates = sorted(x for x in adjacency.get(current, ())
                                if x != prior and x not in visited)
            if not candidates:
                break
            prior, current = current, candidates[0]
        return chain

    # Endpoints first so open paths are walked end-to-end; whatever remains is a
    # cycle, entered at its lowest-numbered bead for determinism.
    for node in sorted(adjacency):
        if node not in visited and len(adjacency[node]) <= 1:
            chains.append(walk(node))
    for node in sorted(adjacency):
        if node not in visited:
            chains.append(walk(node))
    return chains


def _xo_strain_axis_runs(chain, bead_locus):
    '''Split a connected axis walk into contiguous single-virtual-helix runs.

    Polyhedral and multilayer designs can connect dsDNA axis bonds into a path
    that traverses several caDNAno virtual helices.  Raw indices repeat across
    those helices and are not a common axial coordinate, so site recognition
    and raw-span measurements must stop at each virtual-helix transition.
    Circular axis walks can also cross the caDNAno index seam while remaining
    on one virtual helix.  A seam reverses the raw-index step direction and
    must split the run: treating, for example, 141 -> 16 as a 125-base span
    manufactures a multi-turn strain between physically adjacent sites.
    '''
    vh_runs, run, prior_vh = [], [], None
    for bead in chain:
        if bead not in bead_locus:
            continue
        vh = bead_locus[bead][0]
        if run and vh != prior_vh:
            vh_runs.append(run)
            run = []
        run.append(bead)
        prior_vh = vh
    if run:
        vh_runs.append(run)

    runs = []
    for vh_run in vh_runs:
        indices = [bead_locus[bead][1] for bead in vh_run]
        steps = [right - left
                 for left, right in zip(indices, indices[1:])]
        nonzero_steps = [step for step in steps if step]
        if not nonzero_steps:
            runs.append(vh_run)
            continue

        # The smallest nonzero raw-index step is the local walk direction.
        # This is robust when a cycle traversal starts immediately before its
        # large wraparound jump; choosing the first step would mistake the seam
        # for the direction of the run.
        local_step = min(nonzero_steps, key=abs)
        direction = 1 if local_step > 0 else -1
        start = 0
        for position, step in enumerate(steps):
            if step and (1 if step > 0 else -1) != direction:
                runs.append(vh_run[start:position + 1])
                start = position + 1
        if start < len(vh_run):
            runs.append(vh_run[start:])

    # Orient each run toward increasing raw caDNAno index. Repeated indices from
    # inserts do not define a direction, so use the first nonzero difference.
    for run in runs:
        indices = [bead_locus[bead][1] for bead in run]
        direction = next((b - a for a, b in zip(indices, indices[1:])
                          if b != a), 0)
        if direction < 0:
            run.reverse()
    return runs


def _xo_strain_sites(run, bead_locus, xo_endpoints, max_site_span):
    '''Recognize crossover sites without merging strand families or helix pairs.

    A conventional double-crossover site contains at most two adjacent
    crossover edges of one strand family between the same virtual-helix pair.
    Scaffold and staple inventories are therefore collapsed independently.
    The resulting site objects are recombined in axial order by the caller.
    '''
    inventories = {}
    for position, bead in enumerate(run):
        for endpoint in xo_endpoints.get(bead, ()):
            signature = (endpoint["family"], endpoint["helix_pair"])
            inventories.setdefault(signature, []).append({
                "position": position,
                "bead": bead,
                "raw_idx": bead_locus[bead][1],
                "edge_key": endpoint["edge_key"],
            })

    sites = []
    for signature, marks in sorted(inventories.items()):
        marks.sort(key=lambda mark: (mark["position"], mark["edge_key"]))
        groups = []
        for mark in marks:
            if (not groups or
                    abs(mark["raw_idx"] - groups[-1][0]["raw_idx"])
                    > max_site_span or
                    mark["position"] - groups[-1][0]["position"]
                    > max_site_span):
                groups.append([mark])
            else:
                groups[-1].append(mark)
        for group in groups:
            if len(group) > 2:
                raise XOStrainTopologyError(
                    "crossover site groups %d %s marks for helix pair %s at "
                    "beads %s; a double-crossover motif has at most 2" %
                    (len(group), signature[0], signature[1],
                     [mark["bead"] for mark in group]))
            sites.append({
                "signature": signature,
                "positions": tuple(mark["position"] for mark in group),
                "marks": tuple(group),
            })

    sites.sort(key=lambda site: (
        site["positions"][0], site["positions"][-1], site["signature"]))
    return sites


def _xo_strain_by_edge(origami):
    '''Signed adjacent-span strain for each instantiated crossover edge.

    For a span between two junctions, the duplex wants n_eff * 360/reference_bpt
    of twist while the lattice geometry supplies n_raw * 360/lattice_bpt.  The
    difference is the designed helical-phase strain that a single shared
    crossover equilibrium angle ignores. Endpoint strains are averaged within
    each helix first and then across the edge, preserving the prior weighting.

    A recognized crossover with no adjacent site on either endpoint has no
    topology-defined phase interval. It receives an explicit zero-strain
    classification rather than silently falling back to an unclassified shared
    coefficient.
    '''
    sim = origami.UC3B_simulation
    indel_scale = getattr(sim, 'xo_indel_phi_scale', None)
    del_scale = getattr(sim, 'xo_del_phi_scale', None)
    ins_scale = getattr(sim, 'xo_ins_phi_scale', None)
    indel_k = getattr(sim, 'xo_indel_k', None)
    combine_mode = getattr(sim, 'xo_strain_combine', 'mean') or 'mean'
    if combine_mode not in ('mean', 'max-abs', 'sum'):
        raise ValueError("xo_strain_combine must be 'mean', 'max-abs', or 'sum', got %r" % (combine_mode,))
    for label, val in (('indel phi scale', indel_scale),
                       ('del phi scale', del_scale),
                       ('ins phi scale', ins_scale),
                       ('indel k', indel_k)):
        if val is not None:
            if not math.isfinite(val):
                raise ValueError('%s must be finite' % label)
            if sim.xo_strain_phi_scale is None:
                raise ValueError('%s requires crossover strain phi scale' % label)
    if indel_k is not None and indel_k < 0:
        raise ValueError('indel k must be non-negative')
    track_indel = any(v is not None for v in (indel_scale, del_scale, ins_scale, indel_k))
    sim.xo_indel_by_edge = {}
    sim.xo_indel_type_values = {}
    sim.xo_is_single_by_edge = {}
    sim.xo_single_types = set()
    sim.xo_strain_type_values = {}
    sim.xo_strain_type_counts = {}
    sim.xo_strain_bond_type_values = {}
    sim.xo_strain_bond_type_counts = {}
    sim.xo_strain_mapped = 0
    sim.xo_strain_unmapped = 0
    sim.xo_strain_unmapped_beads = []
    sim.xo_strain_spanless = 0
    sim.xo_strain_spanless_edges = []
    if not _xo_strain_enabled(sim):
        return {}
    if sim.xo_strain_reference_bpt <= 0 or sim.xo_strain_lattice_bpt <= 0:
        raise ValueError("xo strain bp/turn values must be positive")
    if sim.xo_strain_bin_deg <= 0:
        raise ValueError("xo strain bin width must be positive")
    norm_bp = getattr(sim, 'xo_strain_norm_bp', None)
    if norm_bp is not None:
        if not math.isfinite(norm_bp) or norm_bp <= 0:
            raise ValueError("xo strain norm bp must be finite and positive")
    nick_span_factor = getattr(sim, 'xo_nick_span_factor', None)
    if nick_span_factor is not None:
        if not math.isfinite(nick_span_factor) or nick_span_factor < 0:
            raise ValueError("xo nick span factor must be finite and non-negative")

    adjacency, bead_locus, xo_endpoints, xo_edges = (
        _xo_strain_axis_graph(origami))
    nick_edges = _xo_strain_nick_edges(origami) if nick_span_factor is not None else set()
    sim.xo_nick_spans = 0
    sim.xo_total_spans = 0

    adjacent_strains = {}
    adjacent_indels = {}
    edge_max_mult = {}
    for chain in _xo_strain_chains(adjacency):
        for run in _xo_strain_axis_runs(chain, bead_locus):
            if len(run) < 2:
                continue
            sites = _xo_strain_sites(
                run, bead_locus, xo_endpoints,
                sim.xo_strain_max_site_span)
            for site in sites:
                mult = len(site["marks"])
                for mark in site["marks"]:
                    ek = mark["edge_key"]
                    if mult > edge_max_mult.get(ek, 0):
                        edge_max_mult[ek] = mult
            if len(sites) < 2:
                continue

            # Distinct scaffold/staple sites may be exactly co-located. Keep
            # their identities separate, but let them share the same adjacent
            # spans instead of manufacturing a zero-length inter-site span.
            stations = []
            for site in sites:
                position = site["positions"][0]
                if not stations or stations[-1]["position"] != position:
                    stations.append({"position": position, "sites": [site]})
                else:
                    stations[-1]["sites"].append(site)

            for left, right in zip(stations, stations[1:]):
                a, b = left["position"], right["position"]
                n_eff = b - a
                n_raw = abs(bead_locus[run[b]][1] -
                            bead_locus[run[a]][1])
                if n_eff <= 0 or n_raw <= 0:
                    continue
                indel = (n_eff - n_raw) * 360.0 / sim.xo_strain_reference_bpt
                if norm_bp is not None:
                    lattice_strain = float(norm_bp) * (
                        360.0 / sim.xo_strain_reference_bpt -
                        360.0 / sim.xo_strain_lattice_bpt)
                    strain = lattice_strain + indel
                else:
                    strain = (
                        n_eff * 360.0 / sim.xo_strain_reference_bpt -
                        n_raw * 360.0 / sim.xo_strain_lattice_bpt)
                sim.xo_total_spans += 1
                if nick_span_factor is not None and nick_edges:
                    span_has_nick = any(
                        ((run[k], run[k + 1]) if run[k] < run[k + 1] else (run[k + 1], run[k]))
                        in nick_edges
                        for k in range(a, b)
                    )
                    if span_has_nick:
                        sim.xo_nick_spans += 1
                        strain *= float(nick_span_factor)
                        indel *= float(nick_span_factor)
                for station in (left, right):
                    for site in station["sites"]:
                        for mark in site["marks"]:
                            by_bead = adjacent_strains.setdefault(
                                mark["edge_key"], {})
                            by_bead.setdefault(mark["bead"], []).append(
                                strain)
                            if track_indel:
                                adjacent_indels.setdefault(mark['edge_key'], {}).setdefault(
                                    mark['bead'], []).append(indel)

    def _combine_endpoint_values(by_bead_map):
        if combine_mode == 'mean':
            means = [sum(vals) / len(vals) for vals in by_bead_map.values() if vals]
            return (sum(means) / len(means)) if means else None
        all_vals = [v for vals in by_bead_map.values() for v in vals]
        if not all_vals:
            return None
        if combine_mode == 'max-abs':
            return max(all_vals, key=lambda x: (abs(x), x))
        return sum(all_vals)

    result = {}
    for edge_key, edge in sorted(xo_edges.items()):
        combined = _combine_endpoint_values(adjacent_strains.get(edge_key, {}))
        if combined is not None:
            result[edge_key] = combined
        else:
            result[edge_key] = 0.0
            sim.xo_strain_spanless += 1
            sim.xo_strain_spanless_edges.append(edge["beads"])
        if track_indel:
            indel_combined = _combine_endpoint_values(adjacent_indels.get(edge_key, {}))
            sim.xo_indel_by_edge[edge_key] = indel_combined if indel_combined is not None else 0.0
        sim.xo_is_single_by_edge[edge_key] = (edge_max_mult.get(edge_key, 1) == 1)
    return result


def _xo_type_for_strain(sim, strain_deg, indel_deg=0.0, is_single=False):
    '''Mint (or reuse) the HOOMD dihedral type for a quantized strain.'''
    quantized = _quantize_half_up(strain_deg, sim.xo_strain_bin_deg)
    tenths = int(_quantize_half_up(10.0 * quantized, 1.0))
    sign = "m" if tenths < 0 else "p"
    name = "b-b-cross-dihedral-strain-%s%04d" % (sign, abs(tenths))
    indel_scale = getattr(sim, 'xo_indel_phi_scale', None)
    del_scale = getattr(sim, 'xo_del_phi_scale', None)
    ins_scale = getattr(sim, 'xo_ins_phi_scale', None)
    indel_k = getattr(sim, 'xo_indel_k', None)
    single_k_factor = getattr(sim, 'xo_single_k_factor', None)
    single_strain_factor = getattr(sim, 'xo_single_strain_factor', None)
    indel_tenths = 0
    cand_tenths = int(_quantize_half_up(indel_deg * 10.0, 1.0))
    if cand_tenths:
        eff_scale = indel_scale
        if cand_tenths < 0 and del_scale is not None:
            eff_scale = del_scale
        elif cand_tenths > 0 and ins_scale is not None:
            eff_scale = ins_scale
        needs_indel_type = (
            indel_k is not None or
            (eff_scale is not None and eff_scale != sim.xo_strain_phi_scale)
        )
        if needs_indel_type:
            indel_tenths = cand_tenths
            name += '-indel-%s%04d' % ('m' if indel_tenths < 0 else 'p', abs(indel_tenths))
    mark_single = bool(
        is_single and (
            (single_k_factor is not None and float(single_k_factor) != 1.0) or
            (single_strain_factor is not None and float(single_strain_factor) != 1.0)
        )
    )
    if mark_single:
        name += '-single'
    if name not in sim.xo_strain_type_values:
        # HOOMD 2.9.7 allocates a fixed-width coefficient table per dihedral
        # type, so an unbounded inventory (e.g. from a tiny bin width) is a
        # memory fault at init rather than a slow run.  Fail while we can name
        # the cause.
        if len(sim.xo_strain_type_values) >= sim.xo_strain_max_types:
            raise XOStrainTopologyError(
                "crossover-strain rule generated more than %d dihedral types "
                "(bin_deg=%g). Widen --cg-xo-strain-bin-deg or raise "
                "--cg-xo-strain-max-types." %
                (sim.xo_strain_max_types, sim.xo_strain_bin_deg))
        sim.xo_strain_type_values[name] = math.radians(tenths / 10.0)
        if indel_tenths:
            sim.xo_indel_type_values[name] = math.radians(indel_tenths / 10.0)
        if mark_single:
            if not hasattr(sim, 'xo_single_types'):
                sim.xo_single_types = set()
            sim.xo_single_types.add(name)
    sim.xo_strain_type_counts[name] = sim.xo_strain_type_counts.get(name, 0) + 1
    return name


def _xo_bond_type_for_strain(sim, strain_deg):
    '''Mint (or reuse) the HOOMD crossover-bond type for a strain bin.'''
    quantized = _quantize_half_up(strain_deg, sim.xo_strain_bin_deg)
    tenths = int(_quantize_half_up(10.0 * quantized, 1.0))
    sign = "m" if tenths < 0 else "p"
    name = "b-b-cross-strain-%s%04d" % (sign, abs(tenths))
    if name not in sim.xo_strain_bond_type_values:
        if len(sim.xo_strain_bond_type_values) >= sim.xo_strain_max_types:
            raise XOStrainTopologyError(
                "crossover-strain rule generated more than %d bond types "
                "(bin_deg=%g). Widen --cg-xo-strain-bin-deg or raise "
                "--cg-xo-strain-max-types." %
                (sim.xo_strain_max_types, sim.xo_strain_bin_deg))
        sim.xo_strain_bond_type_values[name] = tenths / 10.0
    sim.xo_strain_bond_type_counts[name] = (
        sim.xo_strain_bond_type_counts.get(name, 0) + 1)
    return name


def prepare_uc3b_harmonic_dihedrals(origami):
    '''
    Prepare UC3B harmonic dihedrals
    '''
    # Initialize harmonic bonds list
    origami.UC3B_simulation.harmonic_dihedrals = {}
    origami.UC3B_simulation.harmonic_angles    = {}

    xo_strain_by_edge = _xo_strain_by_edge(origami)

    for previous_nucleotide in origami.null_nucleotides_list:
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
                current_phosphate_id = forward_connection.current_nucleotide.UC3B_sim_particle_ids["phosphate"]
                current_base_id      = forward_connection.current_nucleotide.UC3B_sim_particle_ids["base"]

                next_phosphate_id    = forward_connection.next_nucleotide.UC3B_sim_particle_ids["phosphate"]
                next_base_id         = forward_connection.next_nucleotide.UC3B_sim_particle_ids["base"]

                # Set dihedral and angle bond name
                dihedral_bond_type = None
                angle_bond_type    = None

                # Nucleotide group is dsDNA type, get the pair nucleotide phosphate info
                if current_nucleotide.nucleotide_group.is_dsDNA() and next_nucleotide.nucleotide_group.is_dsDNA():

                    # Get the base paired nucleotides
                    current_pair_nucleotide = current_nucleotide.pair_nucleotide
                    next_pair_nucleotide = next_nucleotide.pair_nucleotide

                    # Get the current pair phosphate id
                    current_pair_phosphate_id = current_pair_nucleotide.UC3B_sim_particle_ids["phosphate"]
                    next_pair_phosphate_id = next_pair_nucleotide.UC3B_sim_particle_ids["phosphate"]

                # Add the phosphate bond to dictionary
                if forward_connection.is_near_dsDNA_connection():
                    dihedral_bond_type = "backbone-dihedral-near"
                    angle_bond_type    = "b-b-p-angle-near"
                    if forward_connection.is_nick():
                        dihedral_bond_type += "-nick"
                        angle_bond_type += "-nick"
                elif forward_connection.is_far_dsDNA_connection():
                    dihedral_bond_type = "backbone-dihedral-far"
                    angle_bond_type    = "b-b-p-angle-far"
                    if forward_connection.is_nick():
                        dihedral_bond_type += "-nick"
                        angle_bond_type += "-nick"
                elif forward_connection.is_crossover():
                    dihedral_bond_type = "b-b-cross-dihedral"
                    if _xo_strain_enabled(origami.UC3B_simulation):
                        edge_key = _xo_strain_edge_key(
                            current_nucleotide, next_nucleotide)
                        if edge_key in xo_strain_by_edge:
                            local_strain = xo_strain_by_edge[edge_key]
                            if (origami.UC3B_simulation.xo_strain_phi_scale
                                    is not None):
                                dihedral_bond_type = _xo_type_for_strain(
                                    origami.UC3B_simulation, local_strain,
                                    origami.UC3B_simulation.xo_indel_by_edge.get(edge_key, 0.0),
                                    is_single=origami.UC3B_simulation.xo_is_single_by_edge.get(edge_key, False))
                            if (origami.UC3B_simulation.xo_strain_r0_scale
                                    is not None):
                                bond_type = _xo_bond_type_for_strain(
                                    origami.UC3B_simulation, local_strain)
                                bond_key = (current_base_id, next_base_id)
                                current_type = (
                                    origami.UC3B_simulation.harmonic_bonds.get(
                                        bond_key))
                                if current_type != "b-b-cross":
                                    raise XOStrainTopologyError(
                                        "crossover bond %s is absent or has "
                                        "unexpected type %r" %
                                        (bond_key, current_type))
                                origami.UC3B_simulation.harmonic_bonds[
                                    bond_key] = bond_type
                            origami.UC3B_simulation.xo_strain_mapped += 1
                        else:
                            origami.UC3B_simulation.xo_strain_unmapped += 1
                            origami.UC3B_simulation.xo_strain_unmapped_beads.append(
                                (int(current_base_id), int(next_base_id)))

                # Create the bonds
                if dihedral_bond_type in ("backbone-dihedral-near", "backbone-dihedral-far",
                                          "backbone-dihedral-near-nick", "backbone-dihedral-far-nick"):

                    # Dihedral angles
                    origami.UC3B_simulation.harmonic_dihedrals[(current_phosphate_id,
                                                                current_base_id,
                                                                next_base_id,
                                                                next_phosphate_id)]         = dihedral_bond_type

                    origami.UC3B_simulation.harmonic_dihedrals[(next_pair_phosphate_id,
                                                                next_base_id,
                                                                current_base_id,
                                                                current_pair_phosphate_id)] = dihedral_bond_type

                    # b-b-p angles
                    origami.UC3B_simulation.harmonic_angles[(current_base_id,
                                                             next_base_id,
                                                             next_phosphate_id)]         = angle_bond_type

                    origami.UC3B_simulation.harmonic_angles[(next_base_id,
                                                             current_base_id,
                                                             current_phosphate_id)]      = angle_bond_type

                    origami.UC3B_simulation.harmonic_angles[(current_base_id,
                                                             next_base_id,
                                                             next_pair_phosphate_id)]    = angle_bond_type

                    origami.UC3B_simulation.harmonic_angles[(next_base_id,
                                                             current_base_id,
                                                             current_pair_phosphate_id)] = angle_bond_type
                elif (dihedral_bond_type and
                      dihedral_bond_type.startswith("b-b-cross-dihedral")):
                    # Departure angle: P_current - B_current - P_next
                    origami.UC3B_simulation.harmonic_angles[(current_phosphate_id,
                                                             current_base_id,
                                                             next_phosphate_id)]       = "p-p-cross-angle-departure"

                    # Arrival angle: P_current - B_next - P_next
                    origami.UC3B_simulation.harmonic_angles[(current_phosphate_id,
                                                             next_base_id,
                                                             next_phosphate_id)]       = "p-p-cross-angle-arrival"

                    # Cross-over dihedral: needs a base on each side of the
                    # crossover. A strand that starts or ends at the crossover
                    # has none there, so keep the angles and skip the dihedral.
                    reverse_connection = current_nucleotide.reverse_connection
                    next2_connection   = next_nucleotide.forward_connection
                    if reverse_connection is not None and next2_connection is not None:
                        previous_base_id = reverse_connection.next_nucleotide.UC3B_sim_particle_ids["base"]
                        next2_base_id    = next2_connection.next_nucleotide.UC3B_sim_particle_ids["base"]

                        origami.UC3B_simulation.harmonic_dihedrals[(previous_base_id,
                                                                    current_base_id,
                                                                    next_base_id,
                                                                    next2_base_id)]    = dihedral_bond_type

            # Update previous nucleotide
            previous_nucleotide = current_nucleotide

    _report_xo_strain(origami.UC3B_simulation)


def _report_xo_strain(sim):
    '''Log the resolved crossover-strain inventory, and refuse a mixed model.

    A crossover the rule could not place keeps the shared equilibrium angle, so
    a run with unmapped junctions is a blend of two models whose balance depends
    on the design.  That is not something to discover afterwards in an RMSD
    table, so it is fatal unless explicitly allowed.
    '''
    if not _xo_strain_enabled(sim):
        return

    dihedral_summary = ", ".join(
        "%s=%d" % (name.rsplit("-", 1)[-1], count)
        for name, count in sorted(sim.xo_strain_type_counts.items()))
    bond_summary = ", ".join(
        "%s=%d" % (name.rsplit("-", 1)[-1], count)
        for name, count in sorted(sim.xo_strain_bond_type_counts.items()))
    phi_scale = ("off" if sim.xo_strain_phi_scale is None
                 else "%+.6g" % sim.xo_strain_phi_scale)
    r0_scale = ("off" if sim.xo_strain_r0_scale is None
                else "%+.6g" % sim.xo_strain_r0_scale)
    print("[xo-strain] reference_bpt=%.6g lattice_bpt=%.6g bin_deg=%.6g "
          "phi_scale=%s r0_scale_nm_per_deg=%s mapped=%d unmapped=%d "
          "spanless=%d dihedral_types=%d dihedral_bins={%s} bond_types=%d "
          "bond_bins={%s}" %
          (sim.xo_strain_reference_bpt, sim.xo_strain_lattice_bpt,
           sim.xo_strain_bin_deg, phi_scale, r0_scale,
           sim.xo_strain_mapped, sim.xo_strain_unmapped,
           sim.xo_strain_spanless,
           len(sim.xo_strain_type_values), dihedral_summary,
           len(sim.xo_strain_bond_type_values), bond_summary), flush=True)
    if getattr(sim, 'xo_nick_span_factor', None) is not None:
        print("[xo-nick-spans] factor=%.6g nicked=%d/%d" % (
            float(sim.xo_nick_span_factor),
            int(getattr(sim, 'xo_nick_spans', 0)),
            int(getattr(sim, 'xo_total_spans', 0)),
        ), flush=True)

    if sim.xo_strain_unmapped and not sim.xo_strain_allow_unmapped:
        raise XOStrainTopologyError(
            "%d crossover(s) could not be assigned a strain type and "
            "would silently keep a shared crossover coefficient, producing a "
            "mixed model. First offenders (base-id pairs): %s. Pass "
            "--cg-xo-strain-allow-unmapped to accept the shared-coefficient "
            "fallback."
            % (sim.xo_strain_unmapped, sim.xo_strain_unmapped_beads[:10]))


def prepare_uc3b_lj_map(origami):
    '''
    Prepare UC3B rigid body lj map
    '''
    origami.UC3B_simulation.lj_map = {'b-b': [], 'p-b': [], 'p-p-intrin': [], 'p-p-inter': [], 'h-h': []}

    # Iterate over particle pairs
    for i in range(len(origami.UC3B_simulation.particle_types)):

        # Get first particle
        particle_type_a = origami.UC3B_simulation.particle_types[i]

        # Parse particle type a
        type_a_atom, type_a_rb, type_a_vh = particle_type_a.split('.')

        # Add self phosphate-phosphate interactions
        if type_a_atom == 'phosphate':
            # Add interaction to list
            origami.UC3B_simulation.lj_map['p-p-intrin'].append([particle_type_a, particle_type_a])

        for j in range(i+1, len(origami.UC3B_simulation.particle_types)):

            # Get second particle
            particle_type_b = origami.UC3B_simulation.particle_types[j]

            # Parse particle type b
            type_b_atom, type_b_rb, type_b_vh = particle_type_b.split('.')

            # 1. Add bases within the same rigid body
            if(type_a_atom == 'base' and type_b_atom == 'base' and
               int(type_a_rb) >= 0 and int(type_b_rb) >= 0 and
               type_a_rb == type_b_rb):

                # Add interaction to list
                origami.UC3B_simulation.lj_map['h-h'].append([particle_type_a, particle_type_b])
            # 2. Add all phosphate interactions
            elif(type_a_atom == 'phosphate' and type_b_atom == 'phosphate'):

                # Add interaction to list
                origami.UC3B_simulation.lj_map['p-p-inter'].append([particle_type_a, particle_type_b])
            # 3. Add phosphate-base interactions
            elif((type_a_atom == 'phosphate' and type_b_atom == 'base') or
                 (type_a_atom == 'base' and type_b_atom == 'phosphate')):

                # Add interaction to list
                origami.UC3B_simulation.lj_map['p-b'].append([particle_type_a, particle_type_b])

    # Finally add the self soft body interactions
    origami.UC3B_simulation.lj_map['p-p-inter'].append(['phosphate.-1.-1', 'phosphate.-1.-1'])
    origami.UC3B_simulation.lj_map['p-b'].append(['phosphate.-1.-1', 'base.-1.-1'])
    origami.UC3B_simulation.lj_map['b-b'].append(['base.-1.-1', 'base.-1.-1'])
