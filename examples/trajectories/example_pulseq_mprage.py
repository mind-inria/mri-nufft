# %%
"""
======================================
Create an MPRAGE sequence using Pulseq
======================================

Inversion-recovery gradient echo sequences for arbitrary 2D and 3D trajectories.

:func:`~mrinufft.io.pulseq_mprage` inverts the magnetization, then acquires several shots
of the trajectory in a train of gradient echoes, and repeats this until all the shots
are acquired. Its timings can be changed on the scanner without creating the
sequence again.
"""

import matplotlib.pyplot as plt

from mrinufft.display import display_3D_trajectory
from mrinufft.io import pulseq_mprage, read_pulseq_traj
from mrinufft.trajectories import (
    Acquisition,
    initialize_2D_radial,
    initialize_3D_phyllotaxis_radial,
)
from mrinufft.trajectories.utils import normalize_trajectory

plt.rcParams["figure.figsize"] = (20, 10)

# %%
# Sequence parameters
# ===================
#
# All the timings are in ms. The inversion time (TI) is the one of the shot in the
# middle of each train, which can be changed with ``TI_pos``.

acq = Acquisition(fov=(0.192, 0.192, 0.192), img_size=(64, 64, 64))
parameters = {
    "TR": 1000,  # Between two inversions
    "TI": 500,  # From the inversion to the middle of the train
    "TE": 5,
    "ESP": 12,  # Echo spacing, between two excitations
    "shots_per_inversion": 32,
    "FA": 9,  # degrees
    "acq": acq,
}

# %%
# 3D trajectory
# =============
#
# Consecutive shots share the same inversion, so each train should cover k-space.

trajectory = initialize_3D_phyllotaxis_radial(Nc=64, Ns=512, in_out=True)
seq = pulseq_mprage(trajectory, **parameters)
seq.plot(time_range=(0, 1), grad_disp="mT/m")

# %%
# The trajectory can be read back from the sequence.

kspace_shots, _, read_acq = read_pulseq_traj(seq)
display_3D_trajectory(normalize_trajectory(kspace_shots, read_acq))
plt.show()

# %%
# Changing the timings on the scanner
# ===================================
#
# TE, ESP, TI and TR are Pulseq *soft delays*, shown in the interface of the scanner.
# Each one can be changed without modifying the others, as the delays compensating
# for it are changed accordingly. ``apply_soft_delay`` does the same in Python, in
# seconds.

print("Adjustable timings:", list(seq.soft_delay_hints))
seq.apply_soft_delay(TI=0.6, ESP=11e-3)
seq.plot(time_range=(0, 1), grad_disp="mT/m")

# %%
# 2D trajectory
# =============
#
# The excitation is slice-selective for 2D trajectories. The slices are acquired one
# after the other, with a thickness and positions in m.

trajectory = initialize_2D_radial(Nc=32, Ns=512, in_out=True)
seq = pulseq_mprage(
    trajectory,
    slice_thickness=5e-3,
    slice_positions=(-0.02, 0, 0.02),
    **parameters,
)
seq.plot(time_range=(0, 1), grad_disp="mT/m")
