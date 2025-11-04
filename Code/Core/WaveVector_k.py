### Standard imports
import numpy as np
from numba import jit

### Local dependencies
import Core.Box



### I/ k itself

@jit(nopython = True, cache = False)
def get_k(t, phi, Box, K):
    alpha, b = Box.alpha, Box.b

    Kx, Ky, Kz = K
    kx = (alpha * Kx - ((alpha**2 - 1) / (2 * alpha)) * np.sin(2 * phi) * Ky) / np.sqrt(np.cos(phi)**2 + alpha**2 * np.sin(phi)**2)
    ky = np.sqrt(np.cos(phi)**2 + alpha**2 * np.sin(phi)**2) * Ky / alpha
    kz = Kz

    k = np.zeros((3,), dtype = np.float64)
    k[0] = kx / b
    k[1] = ky / b
    k[2] = kz / b

    return k



### II/ K = k * k / ||k||^2

@jit(nopython = True, cache = False)
def get_K(k):
    k_squared = np.linalg.norm(k)**2

    K = np.outer(k, k) / k_squared

    return K