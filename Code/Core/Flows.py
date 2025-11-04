### Standard imports
import numpy as np
from numba import jit

### Local dependencies
import Core.Box



### I/ Background flow

@jit(nopython = True, cache = False)
def get_A(phi, Box):
    S, alpha = Box.S, Box.alpha
    
    prefactor = (alpha - alpha**(-1)) * S / (alpha - 1)

    A = np.zeros((3, 3), dtype = np.float64)
    A[0, 0] = np.sin(2 * phi) / 2
    A[1, 0] = np.cos(2 * phi)
    A[1, 1] = - np.sin(2 * phi) / 2
    A *= prefactor

    return A
