### Standard imports
import numpy as np
from numba import jit

### Local dependencies
# N/A


# @jit(nopython = True, cache = False)
def do_the_linear_algebra(H, u):
    u = np.ascontiguousarray(u)
    
    du_dt = np.dot(H, u)

    return du_dt

def get_du_dt(t, u, p):
    get_H, args_global, get_args_local = p
    args_local = get_args_local(t, *args_global)

    H = get_H(*args_local)

    du_dt = do_the_linear_algebra(H, u)

    return du_dt
