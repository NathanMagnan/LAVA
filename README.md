# LAVA

**Linear Analysis of Vortices in Astrophysics**

Large-scale vortice are often seen as promising sites of planetesimal formation. The idea is that thanks to their ability to trap and concentrate dust particles of a certain size, vortices offer the ideal conditions for the streaming instability (SI). The SI can then concentrate the dust further, into clumps so dense that they collapse gravitationally and form planetesimals. 

Unfortunately, hydrodynamic instabilities are fragile things, and the SI is a particularly finicky instability. Therefore, we must prove that the SI can devellop in vorticial flows. To show this, we have to solve a differential-algebraic Floquet problem of index 1. The point of the present code is to automate that task. 

We provide helper functions for our particular astrophysical problem (i.e. set of equations), but the code is structured so that the solver can easily be applied to other problems. In fact, we also provide solvers for index 0 DAEs, constrained and unconstrained Floquet problems, and initial value problems.

## Installation

You will need to install Python, as well as the following packages:
- numpy
- scipy
- numba
- matplotlib

## Testing the installation with the example script

Once all of this is done, you can test if everything is ready by running the file `Code/Example.py` from your IDE of choice (Atom, VS Code, ...), or in the terminal:

> ` >>>  Python Code.Example.py `

After a few minutes, it should display a perfect replica of `Figures/Example.png`:

<img src="Figures/Example.png" alt="drawing" width="400"/>

## First steps

The `Code/Example.py` has been designed to provide examples of the commands I find the most useful. Please read through it to get started.

## Advanced usage

The more advanced reader might feel the need to play with lower-level functions. Please do so, they are all in the ` Code/Core` folder. 
The functions are documented within the code itself. But should my comments be unsufficient, please send me an e-mail at ` nathan.magnan@oca.eu` for clarifications.

## Usage in research

Should you use LAVA for research, we invite you to cite our paper **To Be Completed once it is published**.