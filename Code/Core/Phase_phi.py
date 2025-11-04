### Standard imports
import numpy as np
from numba import jit

### Local dependencies
import Core.Box
from Core.Period_T import get_T



### I/ phi

@jit(nopython = True, cache = False)
def get_phi(t, Box):
    alpha = Box.alpha
    T = get_T(Box)

    theta = 2 * np.pi * t / T
    phi = np.arctan(np.tan(theta) / alpha) + np.pi * ((2 * (t / T - 1 / 4) + 1) // 1.0)

    return phi



### II/ d_t phi

@jit(nopython = True)
def get_phi_dot(phi, Box):
    alpha = Box.alpha
    T = get_T(Box)
    
    theta_dot = 2 * np.pi / T
    phi_dot = theta_dot * (alpha**(-1) * np.cos(phi)**2 + alpha * np.sin(phi)**2)

    return phi_dot



### IV/ d_tt phi

@jit(nopython = True)
def get_phi_dot_dot(phi, Box):
    alpha = Box.alpha
    T = get_T(Box)

    theta_dot = 2 * np.pi / T
    phi_dot = get_phi_dot(phi, Box)

    phi_dot_dot = (alpha - alpha**(-1)) * theta_dot * phi_dot * np.sin(2 * phi)

    return phi_dot_dot



### IV/ recover theta from phi

@jit(nopython = True)
def get_theta(phi, Box):
    alpha = Box.alpha

    theta = np.arctan2(alpha * np.sin(phi), np.cos(phi))

    return theta