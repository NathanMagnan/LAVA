# THIS SCRIPT REPRODUCES A REDUCED VERSION OF FIG. 6 IN THE PAPER. IT SHOULD PROVIDE A GOOD
# STARTING POINT TO ANYONE WANTING TO USE AND EXTEND LAVA. IT SHOWS THE PIPELINE, AND A GOOD
# PORTION OF ALL THE HELPER FUNCTIONS PROVIDED BY LAVA. AS FOR THE FUNCTIONS THAT ARE NOT 
# DISPLAYED HERE, HOPEFULLY THE COMMENTS WITHIN THE CORE CODE MAKE THEM EASY TO USE. BUT IF
# NOT, DON'T HESITATE TO SEND US AN E-MAIL

############################################################################################

### Standard imports
import numpy as np
from numba import jit
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

### Local dependencies
    ## To help with local dependencies
import sys
sys.path.append('.')
sys.path.append("..")

import Core.Box as bb
from Core.Period_T import get_T
from Core.Phase_phi import get_phi
from Core.WaveVector_k import get_k
from Core.Flows import get_A
from Core.Forces import get_Coriolis_s, get_Coriolis_v, get_pressure_force
from Core.Floquet_problem import get_growth_rate_of_the_perturbation

############################################################################################

### I/ Choose the physical parameters

Omega = 1.0 # Rotation frequency of the protoplanetary disk (at the radius of interest)
S = 1.5 # Shearing rate of the protoplanetary disk (at the radius of interest)
St = 0.01 # Stokes number of the dust particles
dtg = 0.1 # dust-to-gas ratio
alpha = 4.5 # aspect ratio of the vortex
b = 1.0 # semi-minor axis of the elliptical streamline to which the vortex box is attached

############################################################################################

### II/ Package all the parameters in a way that LAVA can understand

def Parameters(Kx, Kz):
    Box = bb.Box(alpha, S = S, Omega = Omega, St = St, dtg = dtg, b = b)
    # This `Box' object is simply a convenient way to store all the physical parameters
    # describing the disc (S, Omega), the vortex (alpha), the particles (St, dtg), and
    # the reference streamline (b). Note that LAVA works with dimensional variable, hence
    # why Omega and b are necessary.

    T = get_T(Box) 
    # This is the vortex's full turnover period. LAVA needs it because Floquet problems 
    # should be integrated over exactly one period.

    K = np.zeros((3,), dtype=np.float64)
    K[0] = Kx
    K[2] = Kz
    # This is the adimensional wavevector of the mode  we care about, as defined by Eq. (11) 
    # in the paper. LAVA will translate from K to k under the hood.

    return Box, T, K

############################################################################################

### III/ Create the "Hamiltonian" and "constraint" matrices H_d, H_c and C_d

# If those terms and notations are new to you, please read appendix B in the paper
# Essentially, this is where you tell LAVA which equations to solve

@jit(nopython = True, cache = False)
def get_dust_flow(phi, Box):
    # To define the advective terms, I will need the background drift velocity v_{0}. The
    # goal of the present function is to compute it, given the instantaneous position of
    # the vortex shearing box phi

    Omega, t_stop = Box.Omega, Box.t_stop

    minus_grad_h0, garbage = get_pressure_force(phi, Box)
    v0 = - t_stop * minus_grad_h0

    return v0

@jit(nopython = True, cache = False)
def get_args_local(t, Box, K):
    # LAVA provides a lot of functions to help you write the equations that define your
    # linear problem. For instance, it provides the matrices representing the two Coriolis
    # forces, or the instantaneous wavector k. The point of the present function is to
    # fetch all the objects we'll need to define our example linear problem.

    phi = get_phi(t, Box) # instantaneous orientation / position of the vortex box
    k = get_k(t, phi, Box, K) # instantaneous wavevector

    t_stop, f_p, f_g = Box.t_stop, Box.f_p, Box.f_g # stopping time of the particles, particle mass fraction, gas mass fraction

    A = get_A(phi, Box) # Matrix representing advection
    C_s = get_Coriolis_s(phi, Box) # Matrix representing the Coriolis force from the shearing box
    C_v = get_Coriolis_v(phi, Box) # Matrix representing the Coriolis force from the vortex box

    v0 = get_dust_flow(phi, Box) # Background drift of the dust relative to the gas

    return t_stop, f_p, f_g, k, A, C_s, C_v, v0

@jit(nopython = True, cache = False)
def get_H(t_stop, f_p, f_g, k, A, C_s, C_v, v0):
    # This function provides H_d as a square matrix and and H_c as a column matrix. 
    # This is the first function you want to modify to fit the needs of your linear problem.

    I3 = np.identity(3)
    k = np.reshape(k, (3 ,1))

    dtg = f_p / f_g
    k_dot_v0 = np.dot(np.reshape(k, (3,)), np.reshape(v0, (3,)))

    H_ug_ug = np.zeros((3, 3), dtype = np.complex128)
    H_ug_ud = np.zeros((3, 3), dtype = np.complex128)
    H_ug_rhod = np.zeros((3, 1), dtype = np.complex128)
    H_ug_p = np.zeros((3, 1), dtype = np.complex128)
    H_ud_ug = np.zeros((3, 3), dtype = np.complex128)
    H_ud_ud = np.zeros((3, 3), dtype = np.complex128)
    H_ud_rhod = np.zeros((3, 1), dtype = np.complex128)
    H_ud_p = np.zeros((3, 1), dtype = np.complex128)
    H_rhod_ug = np.zeros((1, 3), dtype = np.complex128)
    H_rhod_ud = np.zeros((1, 3), dtype = np.complex128)
    H_rhod_rhod = np.zeros((1, 1), dtype = np.complex128)
    H_rhod_p = np.zeros((1, 1), dtype = np.complex128)

    H_ug_ug += - A + C_s + C_v - (dtg / t_stop) * I3
    H_ug_ud += (dtg / t_stop) * I3
    H_ug_rhod += (dtg / t_stop) * v0
    H_ug_p += -1.0j * k

    H_ud_ug += (t_stop)**(-1) * I3
    H_ud_ud += - A + C_s + C_v - 1.0j * k_dot_v0 * I3 - (t_stop)**(-1) * I3

    H_rhod_ud += -1.0j * np.reshape(k, (1, 3))
    H_rhod_rhod += -1.0j * k_dot_v0

    H_d = np.zeros((7, 7), dtype = np.complex128)
    H_d[:3, :3] = H_ug_ug
    H_d[:3, 3:6] = H_ug_ud
    H_d[:3, 6:] = H_ug_rhod
    H_d[3:6, :3] = H_ud_ug
    H_d[3:6, 3:6] = H_ud_ud
    H_d[3:6, 6:] = H_ud_rhod
    H_d[6:, :3] = H_rhod_ug
    H_d[6:, 3:6] = H_rhod_ud
    H_d[6:, 6:] = H_rhod_rhod

    H_c = np.zeros((7, 1), dtype = np.complex128)
    H_c[:3, :] = H_ug_p
    H_c[3:6, :] = H_ud_p
    H_c[6:, :] = H_rhod_p

    return H_d, H_c

@jit(nopython = True, cache = False)
def get_C(t_stop, f_p, f_g, k, A, C_s, C_v, v0):
    # This function provides C_d as a line matrix. 
    # This is the second function you want to modify to fit the needs of your linear problem.

    k = np.reshape(k, (1 ,3))

    C_d_ug = np.zeros((1, 3), dtype = np.complex128)
    C_d_ud = np.zeros((1, 3), dtype = np.complex128)
    C_d_rhod = np.zeros((1, 1), dtype = np.complex128)

    C_d_ug += 1.0j * k

    C_d = np.zeros((1, 7), dtype = np.complex128)
    C_d[:, :3] = C_d_ug
    C_d[:, 3:6] = C_d_ud
    C_d[:, 6:] = C_d_rhod

    return C_d



### IV/ Wrap into a function that gives the growth_rate

# This is where LAVA becomes really useful

def get_growth_rate(Kx, Kz):
    Box, T, K = Parameters(Kx, Kz)
    args_global = [Box, K]

    n = 7 
    # This is the number of dynamical variables: 3 for the gas velocity, 3 for the dust velocity, 
    # and 1 for dust density. Pressure is a Lagrange multiplier, so it doesn't count (it's a 
    # contrained variable).

    growth_rate = get_growth_rate_of_the_perturbation("DAE", T, n, args_global, get_args_local, get_H, index = 1, get_C = get_C)
    # LAVA can also solve index 0 DAEs and IVP with or without constraint on the initial condition.
    # Hopefully the syntax for those solvers is clear from the Core.Floquet_problem.py file, but if
    # not don't hesitate to send us a message

    return growth_rate



### V/ Compile all the necessary functions

# We use jit to accelerate our code, but this requires using all the functions 
# once before the main run, so that jit can compile them under the right input types

print("Starting to compile all the functions")

get_growth_rate(1.0, 1.0)



### VI/ Get the data

# Here we are going to use a loop on a single core. But since the (Kx, Kz) cells
# are fully independent, you can easily parallelise over several cores or nodes

print("Starting to compute the growth rates")

## 1/ Define the (Kz, Kx) grid that we want to explore
n_points = 10
x = np.logspace(-0.0, +1.0, n_points, endpoint = True)
y = np.logspace(-1.0, +1.0, n_points, endpoint = True)
K_x, K_z = np.meshgrid(x, y)


## 2/ Loop over the cells, compute the growth rates, and store their log_{10}
Growth_rates_log = np.zeros((n_points, n_points), dtype = np.float64)

for i in range(n_points):
    for j in range(n_points):
        print(f'    {i * 10 + j}% done')
        Kx = K_x[i, j]
        Kz = K_z[i, j]
        growth_rate = get_growth_rate(Kx, Kz)
        Growth_rates_log[i, j] = np.log10(max(growth_rate, 10**(-10)))



### VII/ Plot the results
print("Starting to plot the results")

fig = plt.figure()
ax = fig.gca()

## 1/ axes
ax.set_xlim(10**(-0.0), 10**(+1.0))
ax.set_ylim(10**(-1.0), 10**(+1.0))
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'$K_{x}$')
ax.set_ylabel(r'$K_{z}$')
ax.set_aspect(4/8)


## 2/ Normalisation for the color scale
norm = Normalize(vmin = -4.0, vmax = -1.0)


## 3/ Colorbar
cax = fig.add_axes([ax.get_position().x0, ax.get_position().y1 + 0.01, ax.get_position().width, 0.02])

cb = plt.colorbar(ScalarMappable(cmap = "hot", norm = norm),
                  label = r'$log_{10}(\gamma \,\, / \,\, \Omega)$', 
                  cax = cax,
                  orientation = 'horizontal')
cb.ax.xaxis.set_ticks_position('top')
cb.ax.xaxis.set_label_position('top')


## 4/ Heatmap
ax.pcolormesh(K_x, K_z, Growth_rates_log, 
              cmap = 'hot', norm = norm, shading = 'nearest')


## 5/ Show the plot
plt.show()