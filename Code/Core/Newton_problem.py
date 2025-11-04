### Standard imports
import numpy as np
from scipy.integrate import solve_ivp

### Local dependencies
# N/A



### I/ Solve a generic IVP over any time t_end

def get_dU_dt(t, U, get_MN, args_for_MN):
    M, N = get_MN(t, *args_for_MN)

    dU_dt = np.matmul(M, U) + N

    return dU_dt

def get_trajectory(X_0, X_dot_0, t_end, get_MN, args_for_MN):
    U_0 = np.concatenate((X_0, X_dot_0))

    U_t_full = solve_ivp(get_dU_dt, [0, t_end], U_0.astype(complex), 
                        args = [get_MN, args_for_MN],
                        rtol = 10**(-10), atol = 10**(-10))
    
    Time = U_t_full.t
    U_t = U_t_full.y[0:3]

    return Time, U_t