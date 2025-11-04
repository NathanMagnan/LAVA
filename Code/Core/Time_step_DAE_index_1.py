### Standard imports
import numpy as np
from numba import jit

### Local dependencies
# N/A



@jit(nopython = True, cache = False)
def artisanal_DAE_reduction_step(H_d, H_c, C_d, g_dot, u):
    u = np.ascontiguousarray(u)
    
    # first let's find the value of h that will conserve the constraint
    h = np.linalg.solve(np.dot(C_d, H_c), - np.dot(g_dot, u) - np.dot(np.dot(C_d, H_d), u))
    
    # then let's use this value of h to find du_dt
    du_dt = np.dot(H_d, u) + np.dot(H_c, h)

    return du_dt

def get_du_dt(t, u, p):
    get_H, args_global, get_args_local, get_C, delta_t = p
    args_local = get_args_local(t, *args_global)
    
    H_d, H_c = get_H(*args_local) # shapes (n, n) and (n, m)
    C_d = get_C(*args_local) # shape (m, n)

    # let's get the time derivative of g by finite difference
    args_future = get_args_local(t + delta_t, *args_global)
    g_dot = (get_C(*args_future) - C_d) / delta_t

    du_dt = artisanal_DAE_reduction_step(H_d, H_c, C_d, g_dot, u)

    return du_dt
