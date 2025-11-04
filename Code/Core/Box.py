### Standard imports
import numpy as np
from numba.experimental import jitclass
from numba import float64

### Local dependencies
# N/A



### I/ Define the class Box, that holds all the physical parameters

spec = [
    ('S', float64),
    ('Omega', float64),
    ('r0', float64),
    ('alpha', float64),
    ('St', float64),
    ('dtg', float64),
    ('a', float64),
    ('b', float64),
    ('T', float64),
    ('t_stop', float64),
    ('C_drag', float64),
    ('f_p', float64),
    ('f_g', float64),
]

@jitclass(spec)
class Box:
    def __init__(self, alpha, S = 1.5, Omega = 1.0, r0 = 1.0, St = 0.0, dtg = 0.0, b = 1.0):
        self.S = S # Shearing rate in the shearing sheet
        self.Omega = Omega # Rotation frequency of the protoplanetary disk

        self.r0 = r0 # Radius of the vortex's center within the protoplanetary disk
        self.alpha = alpha # aspect ratio of the vortex

        self.St = St # Stokes number of the dust, defined as t_stop / T (see below)
        self.dtg = dtg # dust-to-gas ratio

        self.a = alpha * b # semi-major axis of the elliptical streamline to which the box is attached
        self.b = b # semi-minor axis of the elliptical streamline to which the box is attached

        ## Some derived parameters

        # characteristic time that appears in the definition of St
        self.T = 1 / self.Omega

        # stopping time of the dust
        self.t_stop = self.St * self.T

        # drag coefficient of the dust
        if (self.t_stop != 0.0):
            self.C_drag = 1.0 / self.t_stop
        else:
            self.C_drag = + np.inf
        
        # mass fractions
        self.f_p = self.dtg / (1 + self.dtg) # mass fraction of the dust
        self.f_g = 1.0 / (1 + self.dtg) # mass fraction of the gas