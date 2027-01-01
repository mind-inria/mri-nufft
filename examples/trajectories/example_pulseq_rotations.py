# %%
"""
==================================================
Smaller Pulseq sequences with rotated trajectories
==================================================

Write one base shot and its rotations in a Pulseq sequence file.

Many non-Cartesian trajectories repeat a single shot with different orientations.
Instead of storing the gradients of every shot, a Pulseq file can store the base shot
once, along with one rotation per shot. :func:`~mrinufft.io.pulseq_gre` detects such
trajectories and does it automatically.

This example compares the size of the sequence files with and without rotations, for a
2D and a 3D trajectory.

.. note::

    Rotations require a version of PyPulseq that provides ``make_rotation``, which is
    more recent than 1.5.0.post2. It can be installed from
    https://github.com/imr-framework/pypulseq. With older versions, the gradients
    of every shot are stored and both files have the same size. The interpreter of the
    scanner also has to support the rotation extension of Pulseq.
"""

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mrinufft.display import display_2D_trajectory, display_3D_trajectory
from mrinufft.io import detect_trajectory_rotations, pulseq_gre, read_pulseq_traj
from mrinufft.trajectories import (
    Acquisition,
    initialize_2D_spiral,
    initialize_3D_cones,
    precess,
    rotate,
)
from mrinufft.trajectories.utils import normalize_trajectory, unnormalize_trajectory

# %%
# Sequence parameters
# ===================
#
# The same acquisition and sequence parameters are used for both trajectories.

acq = Acquisition(fov=(0.2, 0.2, 0.2), img_size=(64, 64, 64))
sequence_parameters = {
    "TR": 100,  # ms
    "TE": 50,  # ms
    "FA": 10,  # degrees
    "acq": acq,
    "connect_method": "lp",  # Solver for the prephasers and spoilers
}

Ns = 2048  # Number of samples per shot
Nc = 32  # Number of shots, i.e. of rotations of the base shot

output_dir = Path(tempfile.mkdtemp())


def write_and_compare(trajectory, name):
    """Write a trajectory with and without rotations, and compare the file sizes."""
    files = {}
    for label, use_rotations in [("every shot", False), ("rotations", True)]:
        seq = pulseq_gre(trajectory, use_rotations=use_rotations, **sequence_parameters)
        files[label] = output_dir / f"{name}_{label.replace(' ', '_')}.seq"
        seq.write(str(files[label]))

    sizes = {label: file.stat().st_size / 1024 for label, file in files.items()}
    for label, size in sizes.items():
        print(f"{name}, {label}: {size:.0f} kB")
    print(f"{name}: {sizes['every shot'] / sizes['rotations']:.1f} times smaller")
    return seq, files, sizes


# %%
# 2D trajectory
# =============
#
# The base shot is a single spiral, repeated with :func:`~mrinufft.trajectories.rotate`.

base_2D = initialize_2D_spiral(Nc=1, Ns=Ns, nb_revolutions=2)
trajectory_2D = rotate(base_2D, nb_rotations=Nc, z_tilt="uniform")

fig = plt.figure(figsize=(10, 5))
subfigs = fig.subfigures(1, 2)
display_2D_trajectory(base_2D, subfigure=subfigs[0])
subfigs[0].suptitle("Base shot")
display_2D_trajectory(trajectory_2D[..., :2], subfigure=subfigs[1])
subfigs[1].suptitle(f"{Nc} rotations")
plt.show()

# %%
# :func:`~mrinufft.io.detect_trajectory_rotations` recovers the base shot and the rotation
# matrices from the trajectory. :func:`~mrinufft.io.pulseq_gre` calls it internally, so
# the complete trajectory can be provided directly.

base, rotations = detect_trajectory_rotations(
    unnormalize_trajectory(trajectory_2D, acq)
)
print("Base shot:", base.shape, "- Rotations:", rotations.shape)

seq_2D, files_2D, sizes_2D = write_and_compare(trajectory_2D, "2D spiral")

# %%
# The first two repetitions of the sequence are shown below. The gradients are displayed
# in the frame of the scanner, i.e. after applying the rotations.

plt.rcParams["figure.figsize"] = (10, 5)
TR = sequence_parameters["TR"] / 1000  # s
seq_2D.plot(time_range=(0, 2 * TR), grad_disp="mT/m")

# %%
# Reading the k-space trajectory back from both files gives the same result.


def read_and_compare(files):
    """Read the trajectories of both files, and compare them."""
    shots = {
        label: normalize_trajectory(read_pulseq_traj(str(file))[0], acq)
        for label, file in files.items()
    }
    error = np.max(np.abs(shots["every shot"] - shots["rotations"]))
    print(f"Largest difference: {error / acq.norm_factor:.1e} (relative to KMAX)")
    return shots["rotations"]


read_2D = read_and_compare(files_2D)
display_2D_trajectory(read_2D[..., :2])
plt.show()

# %%
# 3D trajectory
# =============
#
# The base shot is a single in-out cone, oriented over the k-space sphere with
# :func:`~mrinufft.trajectories.precess`. Half a sphere is enough, as in-out shots
# cover both sides.

base_3D = initialize_3D_cones(Nc=1, Ns=Ns, nb_zigzags=2, width=0.5, in_out=True)
trajectory_3D = precess(base_3D, nb_rotations=Nc, half_sphere=True, axis=2)

fig = plt.figure(figsize=(10, 5))
subfigs = fig.subfigures(1, 2)
display_3D_trajectory(base_3D, subfigure=subfigs[0], per_plane=False)
subfigs[0].suptitle("Base shot")
display_3D_trajectory(trajectory_3D, subfigure=subfigs[1], per_plane=False)
subfigs[1].suptitle(f"{Nc} rotations")
plt.show()

# %%

seq_3D, files_3D, sizes_3D = write_and_compare(trajectory_3D, "3D cones")

# %%

seq_3D.plot(time_range=(0, 2 * TR), grad_disp="mT/m")

# %%

read_3D = read_and_compare(files_3D)
display_3D_trajectory(read_3D, per_plane=False)
plt.show()

# %%
# File sizes
# ==========
#
# With rotations, the readout is stored only once. The files still grow slowly with the
# number of shots, because the prephasers and spoilers are different for each shot: they
# connect the ends of the readout to the same k-space locations for all the shots.

fig, ax = plt.subplots(figsize=(6, 4))
for i, label in enumerate(["every shot", "rotations"]):
    bars = ax.bar(
        np.arange(2) + 0.4 * i,
        [sizes_2D[label], sizes_3D[label]],
        width=0.38,
        label=label.capitalize(),
    )
    ax.bar_label(bars, fmt="%.0f kB")
ax.set_xticks(np.arange(2) + 0.2, ["2D spiral", "3D cones"])
ax.set_ylabel("Size of the sequence file (kB)")
ax.legend()
plt.show()
