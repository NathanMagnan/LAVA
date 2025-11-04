### Standard imports
import numpy as np

### Local dependencies
# N/A



### I/ Find an orthomal basis of initial values that respect the constraint
# At the moment, we can only work with n=1 constraints

def get_initial_values(v, n):
    v_copy = v.copy() / np.linalg.norm(v)
    
    List_f = [v_copy]

    for i in range(1, n):
        ei = np.zeros((n,), dtype = np.complex128)
        ei[i] = 1.0

        fi = ei

        for j in range(i):
            fj = List_f[j]
            fi -= np.vdot(fj, ei) * fj

        fi /= np.linalg.norm(fi)

        List_f.append(fi)
    
    for i in range(1, n):
        fi = List_f[i]
        fi = np.reshape(fi, (n, 1))
        List_f[i] = fi
    
    M = np.block([List_f[i] for i in range(1, n)])

    return M



### II/ Write the final values UT in the basis of the initial values U0 

def translate(UT_in_canonical_basis, U0_in_canonical_basis, n):
    # (the initial basis is assumed to be orthogonal)
    UT_in_physical_basis = np.zeros((n - 1, n - 1), dtype = np.complex128)

    for l in range(n - 1):
        y_i_l = U0_in_canonical_basis[:, l]
        for k in range(n - 1):
            y_f_k = UT_in_canonical_basis[:, k]

            UT_in_physical_basis[l, k] = np.vdot(y_i_l, y_f_k)
    
    return UT_in_physical_basis