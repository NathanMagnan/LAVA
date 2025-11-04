### Standard imports
import numpy as np
from numba import jit

### Local dependencies
import Core.Box
from Core.Flows import get_A
from Core.Phase_phi import get_phi_dot, get_phi_dot_dot, get_theta



### I/ Forces from the vortex shearing box

@jit(nopython = True, cache = False)
def get_Coriolis_v(phi, Box): # WARNING: This represents - 2 Omega, so beware of the sign
    phi_dot = get_phi_dot(phi, Box)
    prefactor = -2 * phi_dot

    C = np.zeros((3, 3), dtype = np.float64)
    C[0, 1] = -1
    C[1, 0] = +1
    C *= prefactor
    
    return C

def get_Euler_v(phi, Box):
    phi_dot_dot = get_phi_dot_dot(phi, Box)

    E = phi_dot_dot * np.array([[0, 1, 0],
                                [-1, 0, 0],
                                [0, 0, 0]])
    
    return E

def get_centrifugal_v(phi, Box):
    S, alpha, a, b = Box.S, Box.alpha, Box.a, Box.b

    theta_dot = S / (alpha - 1)
    phi_dot = get_phi_dot(phi, Box)

    theta = get_theta(phi, Box)
    X0 = b * np.cos(theta)
    Y0 = -a * np.sin(theta)

    # Uniform term
    c = theta_dot**2 * np.array([X0 * np.cos(phi) - Y0 * np.sin(phi), 
                                -X0 * np.sin(phi) - Y0 * np.cos(phi),
                                0])
    
    # Space-dependent term
    C = phi_dot**2 * np.array([[1, 0, 0],
                               [0, 1, 0],
                               [0, 0, 0]])

    return c, C



### II/ Forces from the standard shearing box

def get_tidal_force(phi, Box):
    S, Omega, alpha, a, b = Box.S, Box.Omega, Box.alpha, Box.a, Box.b

    theta = get_theta(phi, Box)
    X0 = b * np.cos(theta)
    Y0 = -a * np.sin(theta)

    # Uniform term
    prefactor = 2 * Omega * S
    t = prefactor * np.array([X0 * np.cos(phi), 
                              -X0 * np.sin(phi),
                              0])

    # Space-dependent term
    T = prefactor * np.array([[np.cos(phi)**2, - np.sin(2 * phi) / 2, 0],
                              [- np.sin(2 * phi) / 2, np.sin(phi)**2, 0],
                              [0, 0, 0]])
    
    return t, T

@jit(nopython = True, cache = True)
def get_Coriolis_s(phi, Box): # WARNING: This represents - 2 Omega, so beware of the sign
    Omega = Box.Omega
    prefactor = +2 * Omega # plus sign because the vortex shearing box's z axis is opposite to the standard shearing box's z axis

    C = np.zeros((3, 3), dtype = np.float64)
    C[0, 1] = -1
    C[1, 0] = +1
    C *= prefactor
    
    return C

def get_composition(phi, Box):
    S, Omega, alpha, a, b = Box.S, Box.Omega, Box.alpha, Box.a, Box.b

    theta = get_theta(phi, Box)
    X0 = b * np.cos(theta)
    Y0 = -a * np.sin(theta)

    # Uniform term
    prefactor = -2 * Omega * S / (alpha - 1)
    c = prefactor * np.array([np.sqrt((alpha * X0)**2 + (Y0 / alpha)**2), 
                                         0,
                                         0])

    # Space-dependent term
    phi_dot = get_phi_dot(phi, Box)

    prefactor = -2 * Omega * phi_dot
    C = prefactor * np.array([[1, 0, 0],
                              [0, 1, 0],
                              [0, 0, 0]])

    return c, C



### III/ Pressure forces
# Well actually, h is close to a pseudo-enthalpy

@jit(nopython = True, cache = True)
def get_pressure_force(phi, Box):
    S, Omega, alpha, a, b = Box.S, Box.Omega, Box.alpha, Box.a, Box.b

    theta = get_theta(phi, Box)
    X0 = b * np.cos(theta)
    Y0 = -a * np.sin(theta)

    # Uniform term
    q1 = (S / (alpha - 1)) * (S / (alpha - 1) - 2 * Omega)
    q2 = (S / (alpha - 1)) * (S / (alpha - 1) - 2 * Omega / alpha)

    g = np.zeros((3, 1), dtype = np.float64)
    g[0, 0] = q1 * X0 * np.cos(phi) - q2 * Y0 * np.sin(phi)
    g[0, 1] = - (q1 * X0 * np.sin(phi) + q2 * Y0 * np.cos(phi))

    # Space-dependent term
    p1 = q1 * np.cos(phi)**2 + q2 * np.sin(phi)**2
    p2 = (q2 - q1) * np.sin(2 * phi) / 2
    p3 = p2
    p4 = q1 * np.sin(phi)**2 + q2 * np.cos(phi)**2

    G = np.zeros((3, 3), dtype = np.float64)
    G[0, 0] = p1
    G[0, 1] = p2
    G[1, 0] = p3
    G[1, 1] = p4
    
    return -g, -G # Minus sign because the pressure force is - grad h



### IV/ Drag (experienced by the dust)

def get_drag(phi, Box):
    # We break the drag term -C * (u_d - u_f) in two.
    # The first term is -C * u_d, the second term is +C * u_f
    C_drag = Box.C_drag

    # The first term takes the form of a matrix
    # that will need to be multiplied by VELOCITY
    first_term = - C_drag * np.identity(3)

    # The second term takes the form of a matrix
    # that will need the be multiplied by POSITION
    A = get_A(phi, Box)
    second_term = + C_drag * A

    return first_term, second_term
