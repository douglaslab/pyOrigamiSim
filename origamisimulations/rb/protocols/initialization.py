#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Initialization and Snapshot Mixin for Rigid Body Simulation
HOOMD 7.1 compatible (migrated from 2.9.7)

Key v2→v7 changes:
  - data.make_snapshot() → hoomd.Snapshot()
  - data.boxdim() → hoomd.Box()
  - init.read_snapshot() → simulation.create_state_from_snapshot()
  - init.read_gsd() → simulation.create_state_from_gsd()
  - md.constrain.rigid() → md.constrain.Rigid()
  - rigid.set_param() → rigid.body[type] = {...}
  - rigid.create_bodies() → called automatically on state creation
"""

import json
import os
import math

import gsd.hoomd
import numpy as np
import hoomd
from hoomd import md

import origamitools.mathtools as mathtools


def load_initial_pose_guard(initial_guard_file, expected_pose_sha256):
    """Validate a target-free guard record bound to one pose GSD."""

    with open(initial_guard_file) as handle:
        document = json.load(handle)
    if not isinstance(document, dict):
        raise ValueError('--rb-init-guard must contain a JSON object')
    observed_pose_sha256 = document.get('prediction_gsd_sha256')
    if observed_pose_sha256 != expected_pose_sha256:
        raise ValueError(
            '--rb-init-guard prediction GSD SHA mismatch: guard=%s, pose=%s'
            % (observed_pose_sha256, expected_pose_sha256))
    guard = document.get('deployment_guard')
    if not isinstance(guard, dict) or guard.get('schema_version') != 1:
        raise ValueError(
            '--rb-init-guard requires deployment_guard schema_version 1')
    if guard.get('uses_target_arrays') is not False:
        raise ValueError('--rb-init-guard must be target-free')
    if guard.get('uses_untrained_heads') is not False:
        raise ValueError('--rb-init-guard must not use untrained heads')
    if guard.get('direct_rb_bypass_allowed') is not False:
        raise ValueError('--rb-init-guard cannot authorize direct RB bypass')

    decision = guard.get('decision')
    guard_passed = guard.get('guard_passed')
    if decision == 'accept_for_native_refinement':
        if guard_passed is not True:
            raise ValueError(
                '--rb-init-guard acceptance is inconsistent with guard_passed')
    elif decision == 'route_to_native_sphere':
        if guard_passed is not False:
            raise ValueError(
                '--rb-init-guard fallback is inconsistent with guard_passed')
    else:
        raise ValueError('--rb-init-guard has an unsupported decision: %r'
                         % decision)
    return {
        'schema_version': 1,
        'decision': decision,
        'guard_passed': guard_passed,
        'prediction_gsd_sha256': observed_pose_sha256,
    }


def apply_initial_pose_guard_route(args_dict, guard):
    """Apply a validated guard decision to the resolved RB route metadata."""

    args_dict['rb_init_guard_schema_version'] = guard['schema_version']
    args_dict['rb_init_guard_decision'] = guard['decision']
    args_dict['rb_init_guard_passed'] = guard['guard_passed']
    if guard['decision'] == 'accept_for_native_refinement':
        args_dict['rb_init_pose_applied'] = True
        args_dict['rb_route_reason'] = 'rb-init-guard-native-refinement'
    else:
        args_dict['rb_init_pose_applied'] = False
        args_dict['rb'] = 'minimize'
        args_dict['rb_resolved_protocol'] = 'minimize'
        args_dict['rb_executed_protocol'] = 'minimize'
        args_dict['rb_effective_langevin_kT'] = None
        args_dict['rb_effective_langevin_dt'] = None
        args_dict['rb_route_reason'] = 'rb-init-guard-sphere-fallback'
    return args_dict


class RBInitializationMixin:
    """Initialization and snapshot methods for RB simulation"""

    def load_initial_pose_gsd(self, initial_state_file):
        """Load a validated external pose/soft state into the RB seed arrays.

        The file may contain the rigid constituents written by HOOMD, but the
        normal topology builder recreates those from the design.  Only the
        leading body centers, free-soft particles, and dummy particle are
        copied.  Body-center orientations are retained and all velocities are
        reset so an external pose cannot smuggle trajectory state into a new
        run.
        """

        with gsd.hoomd.open(name=str(initial_state_file), mode='r') as trajectory:
            if len(trajectory) == 0:
                raise ValueError('--rb-init-poses GSD contains no frames')
            frame = trajectory[-1]

        expected_seed_particles = int(self.num_particles)
        rigid_body_count = int(self.num_rigid_bodies)
        positions = np.asarray(frame.particles.position, dtype=np.float64)
        orientations = np.asarray(frame.particles.orientation, dtype=np.float64)
        type_ids = np.asarray(frame.particles.typeid, dtype=np.int64)
        particle_types = list(frame.particles.types)

        expected_seed_names = [
            self.particle_types[index] for index in self.particle_type_ids]
        expected_constituent_names = [
            particle_type
            for rigid_body in self.rigid_bodies
            for particle_type in rigid_body.sim_particle_types
        ]
        expected_names = expected_seed_names + expected_constituent_names
        if len(positions) != len(expected_names):
            raise ValueError(
                '--rb-init-poses particle count %d does not match the design '
                'RB snapshot count %d' % (len(positions), len(expected_names)))
        if len(orientations) < rigid_body_count:
            raise ValueError(
                '--rb-init-poses has %d orientations for %d rigid bodies'
                % (len(orientations), rigid_body_count))

        try:
            observed_names = [particle_types[index]
                              for index in type_ids]
        except IndexError as err:
            raise ValueError(
                '--rb-init-poses contains an out-of-range particle type id') from err
        if observed_names != expected_names:
            mismatch = next(
                index for index, (observed, expected) in enumerate(
                    zip(observed_names, expected_names))
                if observed != expected)
            raise ValueError(
                '--rb-init-poses particle identity mismatch at id %d: '
                'observed %s, expected %s' % (
                    mismatch, observed_names[mismatch], expected_names[mismatch]))

        seed_positions = positions[:expected_seed_particles]
        body_orientations = orientations[:rigid_body_count]
        if not np.isfinite(seed_positions).all():
            raise ValueError('--rb-init-poses contains non-finite positions')
        if not np.isfinite(body_orientations).all():
            raise ValueError('--rb-init-poses contains non-finite orientations')
        quaternion_norms = np.linalg.norm(body_orientations, axis=1)
        if np.any(np.abs(quaternion_norms - 1.0) > 1e-4):
            bad_id = int(np.flatnonzero(
                np.abs(quaternion_norms - 1.0) > 1e-4)[0])
            raise ValueError(
                '--rb-init-poses rigid body %d has quaternion norm %.8g, not 1'
                % (bad_id, quaternion_norms[bad_id]))

        self.particle_positions = seed_positions.copy()
        self.particle_velocities = np.zeros_like(seed_positions)
        self.particle_orientations = body_orientations.copy()
        return {
            'particle_count': len(positions),
            'seed_particle_count': expected_seed_particles,
            'rigid_body_count': rigid_body_count,
        }

    def init_from_gsd(self, init_file, restart_file):
        '''
        Init from gsd file
        '''
        # v4: create state from GSD file
        self.simulation.create_state_from_gsd(
            filename=restart_file, frame=-1)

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

        # v4: Create snapshot with hoomd.Snapshot
        self.snapshot = hoomd.Snapshot(
            self.simulation.device.communicator)
        self.snapshot.configuration.box = [
            math.ceil(self.expansion_factor * self.Lx),
            math.ceil(self.expansion_factor * self.Ly),
            math.ceil(self.expansion_factor * self.Lz),
            0, 0, 0  # tilt factors
        ]

        # Set particle count and types
        self.snapshot.particles.N = self.num_particles
        self.snapshot.particles.types = self.particle_types

        # Bond types
        self.snapshot.bonds.types = ['interbody', 'dummy-rb', 'dummy-ss', 'p-b',
                                     'rb-rb-harmonic', 'rb-ss-harmonic', 'ss-ss-harmonic']

        # Pair types (special pairs)
        self.snapshot.pairs.types = ['rb-rb-pair', 'rb-ss-pair', 'ss-ss-pair']

        # Angle and dihedral types (empty for RB)
        self.snapshot.angles.types = []
        self.snapshot.dihedrals.types = []

    def initialize_particles(self):
        '''
        Initialize rigid body centers and velocities
        '''
        # Assign particle positions and moment inertia
        self.snapshot.particles.position[:] = self.expansion_factor * np.array(self.particle_positions)
        self.snapshot.particles.mass[:] = self.particle_masses
        self.snapshot.particles.moment_inertia[:] = self.particle_moment_inertia

        # Assign particle type ids
        self.snapshot.particles.typeid[:] = self.particle_type_ids

        # Assign velocities
        self.snapshot.particles.velocity[:] = self.particle_velocities

        # External pose states carry scalar-first body-center quaternions. The
        # remaining free particles retain HOOMD's identity orientation.
        particle_orientations = getattr(self, 'particle_orientations', None)
        if particle_orientations is not None:
            self.snapshot.particles.orientation[:self.num_rigid_bodies] = \
                particle_orientations

        # Give each body its real moment of inertia (unit total mass) in its
        # principal frame, never below the unit inertia every body used to
        # carry. A large body then turns slowly enough for the time step to
        # follow, and a small body keeps the inertia it was tuned with: its
        # geometric moments are far below one and would let it spin faster.
        self.rigid_body_frames = {}
        if getattr(self, 'rb_inertia', 'unit') == 'principal':
            floor = float(os.environ.get('RB_INERTIA_FLOOR', '1.0'))
            raised = 0
            largest = 0.0
            for rigid_body in self.rigid_bodies:
                relative = [np.asarray(position) - rigid_body.center_mass
                            for position in rigid_body.sim_particle_positions]
                moments, quaternion, body_positions = \
                    mathtools.rigid_body_principal_frame(relative)
                largest = max(largest, float(np.max(moments)))
                raised += int(np.all(moments <= floor))
                moments = np.maximum(moments, floor)
                center_id = rigid_body.sim_rigid_body_id
                self.snapshot.particles.moment_inertia[center_id] = moments
                self.snapshot.particles.orientation[center_id] = quaternion
                self.rigid_body_frames[rigid_body.sim_rigid_body_type] = \
                    body_positions
            print('[rb-inertia] %d rigid bodies, %d at the unit floor, '
                  'largest moment %.1f' % (len(self.rigid_bodies), raised, largest))

        # Assign charges
        self.snapshot.particles.charge[:] = self.particle_charges

        # v4: Create state from snapshot (centers only — no topology yet,
        # because bonds reference constituent particles that don't exist until
        # create_bodies() adds them)
        self.simulation.create_state_from_snapshot(self.snapshot)

    def assign_soft_bodies(self):
        '''
        Assign the soft bodies from origami design
        '''
        self.soft_bodies = self.origami.central_ssDNA_nucleotides

    def create_rigid_bodies(self):
        # v4: Create rigid body constraint
        self.rigid_constraint = md.constrain.Rigid()

        for rigid_body in self.rigid_bodies:
            # Get rigid body type
            rigid_body_type = rigid_body.sim_rigid_body_type

            # Subtract rigid body center of mass from every particle position
            particle_positions = [particle_position - rigid_body.center_mass
                                  for particle_position in rigid_body.sim_particle_positions]
            body_frame = getattr(self, 'rigid_body_frames', {}).get(rigid_body_type)
            if body_frame is not None:
                particle_positions = [tuple(position) for position in body_frame]

            # v4: set rigid body definition via .body dictionary
            self.rigid_constraint.body[rigid_body_type] = {
                "constituent_types": rigid_body.sim_particle_types,
                "positions": particle_positions,
                "orientations": [(1, 0, 0, 0)] * len(particle_positions),
            }

        # v4: create rigid bodies — adds constituent particles to the state
        self.rigid_constraint.create_bodies(self.simulation.state)

        # v4: Now that constituent particles exist, add topology (bonds, pairs)
        # via snapshot roundtrip. This is the v4 equivalent of v2's
        # system.bonds.add() which worked after create_bodies().
        snap = self.simulation.state.get_snapshot()
        self._add_rb_topology_to_snapshot(snap)
        self.simulation.state.set_snapshot(snap)
