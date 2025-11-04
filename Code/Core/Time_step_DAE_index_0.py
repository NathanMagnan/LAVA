### Standard imports
import numpy as np

### Local dependencies
# N/A



def get_du_dt(t, u, p):
    get_H, args_global, get_args_local, get_C = p
    args_local = get_args_local(t, *args_global)

    H1, H2 = get_H(*args_local)
    H3, H4 = get_C(*args_local)

    # first let's do some linear algebra to eliminate the constrained variables
    T = np.matmul(np.linalg.inv(H4), -H3)
    
    # then let's obtain the new perturbation equations on the dynamical variables
    H = H1 + np.matmul(H2, T)

    # finally use this "Hamiltonian" to get the derivative of the dynamical variables
    du_dt = np.matmul(H, u)

    return du_dt