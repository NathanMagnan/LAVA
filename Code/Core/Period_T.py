### Standard imports
import numpy as np
from numba import jit

### Local dependencies
import Core.Box



### I/ The period

@jit(nopython = True, cache = False)
def get_T(Box):
    S, alpha = Box.S, Box.alpha

    T = 2 * np.pi * (alpha - 1) / np.abs(S)

    return T
