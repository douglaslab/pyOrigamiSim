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


def step_function(theta, k, A, B):
    '''
    Step function
    '''
    exp = np.exp(-k*theta)

    return A*(1.0 - 1.0/(1.0+exp)) + B


def deriv_step_function(theta, k, A, B):
    '''
    Derivative function
    '''

    exp = np.exp(-k*theta)

    step_value = 1.0/(1.0+exp)

    return -k*step_value*(1-step_value)


def step_harmonic_dihedral(theta, kappa, theta0):
    '''
    Harmonic dihedral
    '''
    # Step function parameters
    # Step function is necessary to prevent dihedral values less than 0

    A = 1E4
    B = 0
    k = 1E2

    step_value       = step_function(theta, k, A, B)
    deriv_step_value = deriv_step_function(theta, k, A, B)

    V = step_value + 0.5 * kappa * (theta-theta0)**2
    F = -deriv_step_value + -kappa*(theta-theta0)
    return (V, F)


def harmonic_dihedral(theta, kappa, theta0):
    '''
    Harmonic dihedral
    '''
    V = 0.5 * kappa * (theta-theta0)**2
    F = -kappa*(theta-theta0)
    return (V, F)


def cosine_dihedral(theta, kappa, theta0, freq=1.0):
    '''
    Harmonic dihedral
    '''
    V = 0.5*kappa*(1-np.cos(np.pi/180.0*freq*(theta-theta0)))
    F = -0.5*np.pi/180.0*freq*kappa*np.sin(np.pi/180*freq*(theta-theta0))
    return (V, F)


def gaussian_dihedral(theta, kappa, theta0, sigma=75.0):
    '''
    Asymmetric dihedral potential
    '''
    V =  kappa*(1 - np.exp(-(theta-theta0)**2/sigma**2))
    F = -2*(theta-theta0)/sigma**2*kappa*np.exp(-(theta-theta0)**2/sigma**2)
    return (V, F)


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


def angle(pointA, pointB, pointC):
    '''
    Determine the angle for three points
    '''
    vecBA = pointA-pointB
    vecBC = pointC-pointB
    dot_product = vecBA.dot(vecBC)/(vector_length(vecBA)*vector_length(vecBC))

    return np.arccos(dot_product)*180.0/np.pi


def vector_length(vector):
    '''
    Vector length
    '''
    return np.sqrt(np.inner(vector, vector))


def moment_inertia(coordinates):
    '''
    Calculate moment of inertia
    '''
    diff_coordinates = coordinates - center_mass(coordinates)
    inertia          = np.sum(diff_coordinates**2, axis=0)
    return inertia


def eular_distance(particle_coor_1, particle_coor_2):
    '''
    Measure the eular distance between two coordinates
    '''
    diff_vec = np.array(particle_coor_2) - np.array(particle_coor_1)

    return np.sqrt(np.sum(diff_vec**2))


def rotate_z(self, coor, angle):
    '''
    Rotate along Z-axis
    '''
    rad = angle/180*np.pi
    rot = np.array([[np.cos(rad),   np.sin(rad), 0],
                    [-np.sin(rad),  np.cos(rad), 0],
                    [0,            0,            1]])

    return coor.dot(rot)


def translate_z(self, coor, dz):
    '''
    Translate along Z-axis
    '''
    return np.array([coor[0], coor[1], coor[2]+dz])
