# %%
"""
==================================
Create a GRE Sequence using Pulseq
==================================

Example how to create sequences using PyPulseq.
"""

import numpy as np
from mrinufft.display import display_3D_trajectory
from mrinufft.trajectories import initialize_2D_spiral, stack
from mrinufft.trajectories.utils import normalize_trajectory

from mrinufft.io import pulseq_gre, read_pulseq_traj
import matplotlib.pyplot as plt

# %%
# Defining the sequence parameters like repetition time (TR), echo time (TE), flip angle (FA), field-of-view (FOV) and image matrix size.

TR = 100  # ms
TE = 50  # ms
FA = 10  # degrees
FOV = np.array([0.192, 0.192, 0.128])  # Field of View in meters
img_size = np.array([64, 64, 48])  # Image size in pixels


# %%
# Create a stack of spiral for our trajectory

traj = stack(
    initialize_2D_spiral(Nc=1, Ns=4096, nb_revolutions=10, in_out=True)[:, ::-1, :],
    nb_stacks=img_size[-1],
)

display_3D_trajectory(traj)

# %%

# Create a 3D GRE sequence with the trajectory:

seq = pulseq_gre(traj[:3], acq=None, TR=TR, TE=TE, FA=FA)


# %%

# Let's show the sequence.
plt.rcParams["figure.figsize"] = (20, 10)
seq.plot(show_blocks=True, grad_disp="mT/m")

# %%
# Read the k-space trajectory back from the sequence. It is given in 1/m, so it has to be
# normalized before being displayed.
kspace_shots, _, acq = read_pulseq_traj(seq)
kspace_shots = normalize_trajectory(kspace_shots, acq)

# %%
# and we can display the k-space trajectory, loaded from the sequence file.
display_3D_trajectory(kspace_shots)

# %%
# Changing TE and TR on the scanner
# =================================
#
# TE and TR are Pulseq *soft delays*: they show up in the interface of the scanner, and
# can be changed there without creating the sequence again. The delay at the end of
# each repetition compensates for the changes of TE, such that TR stays the same.
#
# The same changes can be done in Python, in seconds:

print("Adjustable timings:", list(seq.soft_delay_hints))
print(f"Duration with TR = {TR} ms: {seq.duration()[0]:.3f} s")
seq.apply_soft_delay(TE=45e-3)
print(f"Duration with a shorter TE: {seq.duration()[0]:.3f} s")
seq.apply_soft_delay(TR=120e-3)
print(f"Duration with TR = 120 ms: {seq.duration()[0]:.3f} s")
