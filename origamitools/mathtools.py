import numpy as np
import math
import scipy.optimize


# CONSTANTS
INFINITY = 1E20


def cylinder_func(x, coor3D, axis=None):
    '''
    Cylinder function
    '''

    Cx, Cy, Cz = x[1:4]
    Wx, Wy     = x[4:]

    # Derive Wz from rest of Wx and Wy
    Wz = np.sqrt(1.0 - (Wx**2+Wy**2))

    if axis is not None and len(axis) == 3:
        Wx, Wy, Wz = axis

    # Construct the arrays
    W = np.array([Wx, Wy, Wz])
    C = np.array([Cx, Cy, Cz])

    # Get the plane to project
    P = np.diag(np.ones(3)) - np.outer(W,W)

    # Get difference matrix
    diff3D = coor3D - C

    # Get the radius**2
    r2 = np.sum(diff3D*np.matmul(P, diff3D.T).T, axis=1)

    return r2


def err_cylinder_func(x, coor3D, axis):
    '''
    Cylinder error function
    '''
    return x[0]**2 - cylinder_func(x, coor3D, axis)


def fit_cylinder_func(coor3D, axis=None, init_params=[8.4, 0.5, 0.0, 0.0, 0.0, 0.0]):
    '''
    Fit cylinder function
    '''

    cylinder_func(init_params, coor3D)
    result = scipy.optimize.least_squares(err_cylinder_func, init_params, args=(coor3D, axis),
                                          bounds=[(-np.inf, -np.inf, -np.inf, -np.inf, -1.0, -1.0),
                                                  (np.inf, np.inf, np.inf, np.inf, 1.0, 1.0)])

    # Parse the parameters
    result_radius = result.x[0]
    result_origin = result.x[1:4]

    # Determine the axis vector
    Wx, Wy = result.x[4:]
    Wz     = np.sqrt(1.0 - (Wx**2 + Wy**2))
    result_axis = np.array([Wx, Wy, Wz])

    if axis is not None and len(axis) == 3:
        result_axis = axis.copy()

    return result_radius, result_origin, result_axis


def get_rot_matrix(frame1, frame2):
    '''
    Get rotation matrix for transformation from frame1 to frame2
    '''
    return np.matmul(frame1.T, frame2)


def overestimate_sphere_radius(num_edges, edge_length):
    '''
    Over estimation of a sphere radius from nn-distance
    '''
    # Connectivity per vertice - Minimum connectivity is 2 per vertice
    connectivity = 2.0

    # Over estimation of vertices
    maximum_vertices = math.ceil(num_edges*2/connectivity)

    # Over estimation of radius
    maximum_radius   = math.ceil(0.5*edge_length*np.sqrt(maximum_vertices))

    return (maximum_radius, maximum_vertices)


def cosine_dihedral(theta, kappa, theta0, freq=1.0):
    '''
    Legacy degree-scaled cosine dihedral.

    HOOMD's dihedral.table evaluates the callback on [-pi, pi] in RADIANS, so
    the pi/180 factor here is a unit mismatch inherited from the original code:
    it makes the effective curvature 0.5*kappa*(pi/180)^2 rather than kappa.
    Retained as the frozen production form (see docs/098 and docs/004).
    '''
    V = 0.5*kappa*(1-np.cos(np.pi/180.0*freq*(theta-theta0)))
    F = -0.5*np.pi/180.0*freq*kappa*np.sin(np.pi/180*freq*(theta-theta0))
    return (V, F)


def harmonic_dihedral(theta, kappa, theta0):
    '''
    Radians-native quadratic harmonic dihedral (upstream pyOrigamiSim form,
    commit 751fedc). Curvature at theta0 is exactly kappa.

    Not periodic on [-pi, pi]: V(-pi) != V(pi) whenever theta0 != 0, so the
    tabulated potential has a step at the table boundary. Use
    wrapped_harmonic_dihedral if trajectories sample near +/-pi.
    '''
    V = 0.5*kappa*(theta-theta0)**2
    F = -kappa*(theta-theta0)
    return (V, F)


def wrapped_harmonic_dihedral(theta, kappa, theta0):
    '''
    Minimum-image (periodic) quadratic harmonic dihedral.

    Identical to harmonic_dihedral for |theta-theta0| <= pi but continuous
    across the +/-pi table boundary. The price is a cusp in V (force sign flip)
    at |theta-theta0| = pi, which is the standard trade-off for a periodic
    quadratic restraint.
    '''
    delta = (theta - theta0 + np.pi) % (2.0*np.pi) - np.pi
    V = 0.5*kappa*delta**2
    F = -kappa*delta
    return (V, F)


def softcap_cosine_dihedral(theta, kappa, theta0, delta):
    '''
    Soft-capped (bounded-torque) harmonic dihedral, cosine well.

    Stiff near equilibrium, saturating torque for strained crossovers:
        V = kappa*delta^2*(1 - cos(x/delta)),   x = min-image(theta - theta0)
        F = -kappa*delta*sin(x/delta)
    Curvature at theta0 is exactly kappa (V -> 0.5*kappa*x^2 as delta -> inf, i.e.
    the harmonic limit). Torque magnitude is bounded by kappa*delta. Periodic on
    [-pi, pi] via the minimum-image argument, so no table-boundary discontinuity.
    A re-parameterised generalisation of the legacy cosine dihedral with the
    curvature and the cap width decoupled.
    '''
    x = (theta - theta0 + np.pi) % (2.0*np.pi) - np.pi
    V = kappa*delta*delta*(1.0 - np.cos(x/delta))
    F = -kappa*delta*np.sin(x/delta)
    return (V, F)


def softcap_gaussian_dihedral(theta, kappa, theta0, delta):
    '''
    Soft-capped harmonic dihedral, Gaussian well.

    Like softcap_cosine but the torque *releases* to zero for badly-strained
    crossovers rather than saturating:
        V = kappa*delta^2*(1 - exp(-0.5*(x/delta)^2)),   x = min-image(theta - theta0)
        F = -kappa*x*exp(-0.5*(x/delta)^2)
    Curvature at theta0 is exactly kappa (harmonic limit as delta -> inf). Torque
    vanishes for |x| >> delta, fully relaxing crossovers far from equilibrium.
    '''
    x = (theta - theta0 + np.pi) % (2.0*np.pi) - np.pi
    g = np.exp(-0.5*(x/delta)**2)
    V = kappa*delta*delta*(1.0 - g)
    F = -kappa*x*g
    return (V, F)


# Selectable UC3B dihedral functional forms. The key is the value accepted by
# origamisim.py's --cgdihedralform flag; 'legacy-cosine-deg' is the frozen
# production default and must stay first/unchanged.
DIHEDRAL_FORMS = {
    'legacy-cosine-deg':     cosine_dihedral,
    'harmonic-rad':          harmonic_dihedral,
    'harmonic-rad-wrapped':  wrapped_harmonic_dihedral,
}

# Selectable form for the CROSSOVER dihedral only. Backbone dihedrals
# keep the --cgdihedralform selection; the crossover term may additionally use a
# soft-capped well. 'inherit' (default) reuses the backbone form, so an un-flagged
# run is unchanged. These forms take an extra `delta` coeff.
XO_DIHEDRAL_FORMS = {
    'inherit':      None,
    'softcap-cos':  softcap_cosine_dihedral,
    'softcap-gauss': softcap_gaussian_dihedral,
}


def unit_vector(vec):
    '''
    Calculate unit vector
    '''
    return np.array(vec)/vector_length(np.array(vec))


def dist_to_vec(points, vec_start_point, vec_end_point):
    '''
    Get the distance to a vector along a point
    '''
    vec = vec_end_point - vec_start_point
    vec_length = vector_length(vec)
    vec_unit   = unit_vector(vec)

    # Get the point vectors
    point_vecs   = points - vec_start_point
    point_dists2 = np.sum(point_vecs**2,axis=1)
    proj_dists   = point_vecs.dot(vec_unit)
    normal_dists = np.sqrt(point_dists2 - proj_dists**2)

    # Normalized projected distances
    proj_dists_normalized = proj_dists/vec_length

    return normal_dists, proj_dists_normalized


def nn_dist_on_sphere(radius, num_points):
    '''
    Average nearest neighbor distance over a sphere
    '''
    return 4.0*radius*np.sqrt(num_points-1)/num_points


def center_mass(coordinates):
    '''
    Calculate center of mass
    '''
    center = np.mean(coordinates, axis=0)
    return center


def rigid_body_principal_frame(relative_positions):
    """Principal moments, orientation and body-frame sites of a rigid body.

    The body carries unit total mass spread evenly over its sites, measured
    from the body center. Returns the principal moments, the scalar-first
    quaternion that rotates the principal (body) frame onto the design frame,
    and the site positions expressed in the principal frame, so the placed
    body reproduces the design coordinates exactly.
    """
    positions = np.asarray(relative_positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1:] != (3,) or len(positions) == 0:
        raise ValueError('rigid-body coordinates must have shape (N, 3)')
    if not np.all(np.isfinite(positions)):
        raise ValueError('rigid-body coordinates must be finite')

    inertia = (np.sum(positions**2) * np.eye(3)
               - positions.T @ positions) / len(positions)
    moments, rotation = np.linalg.eigh(inertia)
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1

    # Scalar-first quaternion of the proper rotation matrix (Shepperd).
    trace = np.trace(rotation)
    candidates = np.array([trace, rotation[0, 0], rotation[1, 1], rotation[2, 2]])
    pick = int(np.argmax(candidates))
    if pick == 0:
        quaternion = np.array([1.0 + trace,
                               rotation[2, 1] - rotation[1, 2],
                               rotation[0, 2] - rotation[2, 0],
                               rotation[1, 0] - rotation[0, 1]])
    else:
        i = pick - 1
        j, k = (i + 1) % 3, (i + 2) % 3
        quaternion = np.zeros(4)
        quaternion[0] = rotation[k, j] - rotation[j, k]
        quaternion[1 + i] = 1.0 + 2.0 * rotation[i, i] - trace
        quaternion[1 + j] = rotation[j, i] + rotation[i, j]
        quaternion[1 + k] = rotation[k, i] + rotation[i, k]
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0:
        quaternion = -quaternion

    return np.clip(moments, 0.0, None), quaternion, positions @ rotation


def rigid_body_mass_properties(coordinates):
    """Return unit-site center, total mass, and body-frame diagonal inertia.

    The rigid-body sites in the reduced model each carry unit mass. HOOMD
    integrates only the central particle, so that particle must carry the sum
    of the constituent masses and their moment of inertia. The current body
    frame is the design coordinate frame; return the diagonal tensor entries
    in that frame without changing the initialized geometry.
    """
    coordinates = np.asarray(coordinates, dtype=float)
    if (coordinates.ndim != 2 or coordinates.shape[1:] != (3,)
            or len(coordinates) == 0):
        raise ValueError('rigid-body coordinates must have shape (N, 3)')
    if not np.all(np.isfinite(coordinates)):
        raise ValueError('rigid-body coordinates must be finite')

    center = np.mean(coordinates, axis=0)
    offsets = coordinates - center
    squared = offsets * offsets
    inertia = np.array([
        np.sum(squared[:, 1] + squared[:, 2]),
        np.sum(squared[:, 0] + squared[:, 2]),
        np.sum(squared[:, 0] + squared[:, 1]),
    ])
    return center, float(len(coordinates)), inertia


def vector_length(vector):
    '''
    Vector length
    '''
    return np.sqrt(np.inner(vector, vector))


def eular_distance(particle_coor_1, particle_coor_2):
    '''
    Measure the eular distance between two coordinates
    '''
    diff_vec = np.array(particle_coor_2) - np.array(particle_coor_1)

    return np.sqrt(np.sum(diff_vec**2))
