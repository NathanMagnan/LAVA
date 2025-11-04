### Standard imports
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig



### Local dependencies
from Core.Initialisation import get_initial_values, translate
import Core.Time_step_IVP as IVP
import Core.Time_step_DAE_index_0 as DAE_0
import Core.Time_step_DAE_index_1 as DAE_1



### I/ Solve a linear DAE or IVP over one period

def get_UT(IVP_or_DAE, T, U0, args_global, get_args_local, get_H, index = None, get_C = None):
    n, l = np.shape(U0)

    # Let's define the parameters
    if (IVP_or_DAE == "IVP"):
        p = [get_H, args_global, get_args_local]
    elif (IVP_or_DAE == "DAE") and (index == 0):
        p = [get_H, args_global, get_args_local, get_C]
    elif (IVP_or_DAE == "DAE") and (index == 1):
        delta_t = T / 10**(9)
        p = [get_H, args_global, get_args_local, get_C, delta_t]
        
    # let's choose the time derivation function
    if (IVP_or_DAE == "IVP"):
        get_du_dt = IVP.get_du_dt
    elif (IVP_or_DAE == "DAE") and (index == 0):
        get_du_dt = DAE_0.get_du_dt
    elif (IVP_or_DAE == "DAE") and (index == 1):
        get_du_dt = DAE_1.get_du_dt
        
    UT = np.zeros((n, l), dtype = np.complex64)
    for k in range(l):
        u0 = U0[:, k]

        ## resolution with scipy's solve_ivp
        ut = solve_ivp(get_du_dt, [0, T], u0.astype(complex),
                        args = [p],
                        rtol = 10**(-9), atol = 10**(-9), method = 'BDF',
                        first_step = T / 10)

        uT = ut.y[:, -1]

        UT[:, k] = uT

    return UT



### II/ Deduce the maximum growth rate of the instability from the evolution matrix after one period, U(T)

def get_maximum_growth_rate(U_T, T):
    Eigenvalues, garbage = eig(U_T)
    n = np.shape(U_T)[0]

    Growth_rates = np.zeros(n)
    for i in range(n):
        growth_rate = np.log( np.abs( Eigenvalues[i] ) ) / T
        Growth_rates[i] = growth_rate  

    maximum_growth_rate = np.max(Growth_rates)

    return maximum_growth_rate



### III/ Deduce all the Floquet exponents of the system from the evolution matrix after one period, U(T)

def get_Floquet_exponents(U_T, T):
    Eigenvalues, garbage = eig(U_T)

    Modulii_eigenvalues = np.abs(Eigenvalues)
    Arguments_eigenvalues = np.angle(Eigenvalues)

    Floquet_exponents = (np.log(Modulii_eigenvalues) + 1.0j * Arguments_eigenvalues) / T
    
    return Floquet_exponents

def get_characteristic_multipliers(U_T):
    Characteristic_multipliers, garbage = eig(U_T)

    return Characteristic_multipliers



### III/ Wrap all of that into a single function

def get_growth_rate_of_the_perturbation(prb, T, n, args_global, get_args_local, get_H, constraint_on_initial_condition = None, index = None, get_C = None, output = "growth_rate"):
    if (prb == "IVP_normal"):
        if not(constraint_on_initial_condition is None):
            print("You provided a constraint on the initial condition for a normal (i.e. unconstrained) IVP. The code will proceed without using this constraint.")
        
        # get an orthogonal basis of n initial vectors
        U0 = np.identity(n)

        # evolve these initial vectors for one period
        UT = get_UT("IVP", T, U0, args_global, get_args_local, get_H)


    elif (prb == "IVP_constrained"):
        if (constraint_on_initial_condition is None):
            print("For a constrained IVP, you need to provide a constraint on the initial condition, i.e. a vector v such that v.u0 = 0")
            return
        
        # find an orthogonal basis of n-1 perturbation vectors that respect the constraint
        U0_in_canonical_basis = get_initial_values(constraint_on_initial_condition, n)

        # evolve these initial vectors for one period
        UT_in_canonical_basis = get_UT("IVP", T, U0_in_canonical_basis, args_global, get_args_local, get_H)

        # express the final vectors in the basis of the initial ones
        UT_in_physical_basis = translate(UT_in_canonical_basis, U0_in_canonical_basis, n)
        UT = UT_in_physical_basis.copy()

    elif (prb == "DAE"):
        if ((index is None) or (get_C is None)):
            print("For a DAE you need to provide the index and get_C")
            return

        if (index == 0):
            # get an orthogonal basis of n initial vectors
            U0 = np.identity(n)

            # evolve these initial vectors for one period
            UT = get_UT("DAE", T, U0, args_global, get_args_local, get_H, index = index, get_C = get_C)
        
        elif (index == 1):
            # get the constraint at time t = 0 -- represented as a vector v so that v.u0 = 0
            args_local = get_args_local(0.0, *args_global)
            v = get_C(*args_local)
            v = np.conjugate(v) # conjugate because the get_C uses np.dot, but Initialisation.py uses np.vdot
            v = np.reshape(v, (n,))

            # find an orthogonal basis of n-1 perturbation vectors that respect the constraint
            U0_in_canonical_basis = get_initial_values(v, n)

            # evolve these initial vectors for one period
            UT_in_canonical_basis = get_UT("DAE", T, U0_in_canonical_basis, args_global, get_args_local, get_H, index = index, get_C = get_C)

            # express the final vectors in the basis of the initial ones
            UT_in_physical_basis = translate(UT_in_canonical_basis, U0_in_canonical_basis, n)
            UT = UT_in_physical_basis.copy()
        
        else:
            print("index can only be 0 or 1")
            return
 
    else:
        print("prb can only be IVP_normal, IVP_constrained, or DAE")
    
    ## output either the growth rate, or all the Floquet exponents of the system
    if (output == "Floquet_exponents"):
        Floquet_exponents = get_Floquet_exponents(UT, T)
        return Floquet_exponents
    elif (output == "characteristic_multipliers"):
        Characteristic_multipliers = get_characteristic_multipliers(UT)
        return Characteristic_multipliers
    elif (output == "growth_rate"):
        gamma = get_maximum_growth_rate(UT, T)
        return gamma
    else:
        print("output can only be growth_rate, Floquet_exponents or characteristic_multipliers")
        return 

    return