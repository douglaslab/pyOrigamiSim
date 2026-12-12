#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Geometry Utilities Mixin for Rigid Body Simulation
Engine-independent geometry used by the HOOMD 7.1 port
"""

import origamitools.mathtools as mathtools


class RBGeometryMixin:
    """Geometry utilities for RB simulation"""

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
        interbody_distances = self.bond_distances.get('interbody', {})
        if not interbody_distances:
            self.min_interbody_distance = None
            self.max_interbody_distance = None
            return False

        distance_list = list(interbody_distances.values())
        self.min_interbody_distance = min(distance_list)
        self.max_interbody_distance = max(distance_list)
        return True
