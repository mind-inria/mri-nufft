# %%
r"""
==================================
Forbidden Frequencies of Gradients
==================================

This example checks if a spiral excites the mechanical resonances of a scanner.

Gradient coils vibrate strongly when the gradients oscillate at their resonance
frequencies, which can damage them. These forbidden frequency bands are a hardware
constraint, as the maximum gradient amplitude and slew rate.

We design a spiral for the "classic" Magnetom 7T with the SC72 gradient system, based
on the protocol of [1]_. The resonances of this system are at 550 Hz and 1100 Hz, with
bands of 100 Hz and 300 Hz to avoid around them.

"""

# %%
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from mrinufft.display import display_gradient_spectrum
from mrinufft.trajectories import (
    Acquisition,
    SiemensGradient,
    check_forbidden_bands,
    convert_trajectory_to_gradients,
    initialize_2D_vds_spiral,
)

print(SiemensGradient.MAGNETOM_7T)

# %%
# Design of the spiral
# ====================
#
# The protocol has a resolution of 0.8 mm, an undersampling factor of 3, and a slew rate
# limited to 155 T/m/s. The maximum gradient amplitude ``gmax`` is left as a parameter.


def design_spiral(gmax):
    """Get a spiral limited to `gmax`, and the acquisition."""
    hardware = replace(SiemensGradient.MAGNETOM_7T, gmax=gmax, smax=155)
    acq = Acquisition(
        fov=(0.192, 0.192, 0.024), img_size=(240, 240, 24), hardware=hardware
    )
    # The design is done on a finer raster, and brought back to the one of the gradients
    oversamp = 8
    trajectory = initialize_2D_vds_spiral(Nc=3, acq=acq, oversamp=oversamp)
    return trajectory[:1, ::oversamp], acq


# %%
# A spiral in the forbidden band
# ==============================
#
# The rotation of a spiral slows down from the center to the edge of k-space. With
# 50 mT/m, it ends at about 520 Hz: a third of the readout is inside the first band, and
# so is the peak of the spectrum.
#
# There is no general rule on the amplitude accepted inside the bands: ask the
# manufacturer of your scanner. The threshold of 10 mT/m is only an illustration.

threshold = 10e-3

trajectory, acq = design_spiral(gmax=50e-3)
gradients, _ = convert_trajectory_to_gradients(trajectory, acq)
valid, peaks, peak_freqs = check_forbidden_bands(gradients, threshold, acq)

print(f"Readout: {1e3 * acq.raster_time * gradients.shape[1]:.1f} ms, valid: {valid}")
for band, peak in zip(acq.hardware.forbidden_bands, peaks, strict=True):
    print(f"Maximum amplitude in {band} Hz: {1e3 * peak.max():.1f} mT/m")

# %%
# The forbidden bands are shaded on the spectrum.

display_gradient_spectrum(trajectory, acq=acq, max_freq=1500)
plt.show()

# %%
# A spiral out of the band
# ========================
#
# At the edge of k-space, the frequency of a spiral is proportional to the gradient
# amplitude. With 35 mT/m, as in [1]_, the spiral crosses the first band faster and ends
# at about 380 Hz. The peak of the spectrum is below the band, for a readout which is
# only a few milliseconds longer.

trajectory, acq = design_spiral(gmax=35e-3)
gradients, _ = convert_trajectory_to_gradients(trajectory, acq)
valid, peaks, peak_freqs = check_forbidden_bands(gradients, threshold, acq)

print(f"Readout: {1e3 * acq.raster_time * gradients.shape[1]:.1f} ms, valid: {valid}")
for band, peak in zip(acq.hardware.forbidden_bands, peaks, strict=True):
    print(f"Maximum amplitude in {band} Hz: {1e3 * peak.max():.1f} mT/m")

display_gradient_spectrum(trajectory, acq=acq, max_freq=1500)
plt.show()

# %%
# The spiral still crosses both bands while it slows down: the amplitude inside the
# first one is halved, but it is not zero.
#
# This is a design tool. It does not replace the safety checks of the scanner.

# %%
# Choice of the gradient amplitude
# ================================
#
# The amplitude in the first band increases with ``gmax``, while the readout gets
# shorter.

amplitudes = np.arange(20, 51, 2.5)
durations, band_peaks = [], []
for gmax in amplitudes:
    trajectory, acq = design_spiral(1e-3 * gmax)
    gradients, _ = convert_trajectory_to_gradients(trajectory, acq)
    _, peaks, _ = check_forbidden_bands(gradients, acq=acq)
    durations.append(1e3 * acq.raster_time * gradients.shape[1])
    band_peaks.append(1e3 * peaks[0].max())

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
ax1.plot(amplitudes, band_peaks, marker="o")
ax1.axhline(1e3 * threshold, color="k", linestyle="--")
ax1.set_ylabel("Peak in 500-600 Hz (mT/m)")
ax2.plot(amplitudes, durations, marker="o")
ax2.set_ylabel("Readout (ms)")
ax2.set_xlabel("Maximum gradient amplitude (mT/m)")
plt.show()

# %%
# References
# ==========
#
# .. [1] Monreal-Madrigal A. et al., "Combining the benefits of 3D acquisitions and
#    spiral readouts for VASO fMRI at UHF", Imaging Neuroscience 2, 2024.
#    https://doi.org/10.1162/imag_a_00308
