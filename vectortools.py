import numpy as np
import math

def center_mass(coordinates):
    '''
    Calculate center of mass
    '''
    center = np.mean(coordinates, axis=0)
    return center

def angle(pointA,pointB,pointC):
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
    return np.sqrt(vector.dot(vector))

def moment_inertia(coordinates):
    '''
    Calculate moment of inertia
    '''
    diff_coordinates = coordinates - center_mass(coordinates)
    inertia          = np.sum(diff_coordinates**2,axis=0)
    return inertia

def eular_distance(particle_coor_1,particle_coor_2):
    '''
    Measure the eular distance between two coordinates
    '''
    diff_vec = np.array(particle_coor_2) - np.array(particle_coor_1)
    
    return np.sqrt(np.sum(diff_vec**2))

def rotate_z(self,coor,angle):
    '''
    Rotate along Z-axis
    '''
    rad = angle/180*np.pi
    
    rot = np.array([[ np.cos(rad),  np.sin(rad), 0],
                    [-np.sin(rad),  np.cos(rad), 0],
                    [0,            0,            1]])

    return coor.dot(rot)

def translate_z(self,coor,dz):
    '''
    Translate along Z-axis
    '''
    return np.array([coor[0],coor[1],coor[2]+dz])
