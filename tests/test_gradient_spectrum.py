"""Test the spectral analysis of the gradients."""

import matplotlib.pyplot as plt
import numpy as np
import numpy.testing as npt
import pytest

from mrinufft.display import display_gradient_spectrum
from mrinufft.trajectories import (
    Acquisition,
    Hardware,
    check_forbidden_bands,
    compute_gradient_spectrum,
    convert_gradients_to_trajectory,
)

AMPLITUDE = 0.01  # T/m
FREQ = 600.0  # Hz
HIT, MISS = (550.0, 650.0), (1500.0, 1700.0)
ACQ = Acquisition(
    fov=(0.2, 0.2, 0.2),
    img_size=(64, 64, 64),
    hardware=Hardware(forbidden_bands=[HIT, MISS]),
)


@pytest.fixture
def gradients():
    """Sinusoidal gradient on the second axis."""
    time = np.arange(2000) * ACQ.raster_time
    gradients = np.zeros((1, len(time), 3))
    gradients[0, :, 1] = AMPLITUDE * np.sin(2 * np.pi * FREQ * time)
    return gradients


@pytest.mark.parametrize("n_fft", [None, 9999, 10000])
def test_compute_gradient_spectrum(gradients, n_fft):
    """The peak has the right frequency and amplitude, with or without padding."""
    freqs, spectrum = compute_gradient_spectrum(gradients, ACQ, n_fft=n_fft)
    assert spectrum.shape == (1, len(freqs), 3)
    npt.assert_allclose(freqs[spectrum[0, :, 1].argmax()], FREQ, atol=5)
    npt.assert_allclose(spectrum[0, :, 1].max(), AMPLITUDE, rtol=0.01)
    npt.assert_array_equal(spectrum[..., [0, 2]], 0)


def test_check_forbidden_bands(gradients):
    """The peaks are measured in each band, and reported above the threshold."""
    valid, peaks, peak_freqs = check_forbidden_bands(gradients, acq=ACQ)
    assert valid
    npt.assert_allclose(peaks[0, 0, 1], AMPLITUDE, rtol=0.01)
    npt.assert_allclose(peak_freqs[0, 0, 1], FREQ, atol=5)
    assert peaks[1].max() < AMPLITUDE / 10

    with pytest.warns(UserWarning, match="550-650 Hz: .* 10 mT/m at 600 Hz > 5 mT/m"):
        valid, *_ = check_forbidden_bands(gradients, AMPLITUDE / 2, ACQ)
    assert not valid

    # A band between two points of the FFT is not missed.
    with pytest.warns(UserWarning, match="601-602 Hz"):
        valid, *_ = check_forbidden_bands(
            gradients, AMPLITUDE / 2, ACQ, bands=[(601, 602)]
        )
    assert not valid


@pytest.mark.parametrize("band", [(600, 500), (-1, 10), (1, 2, 3)])
def test_invalid_bands(band):
    """Invalid bands are rejected with the hardware."""
    with pytest.raises(ValueError, match="frequency band"):
        Hardware(forbidden_bands=[band])


def test_display_gradient_spectrum(gradients):
    """There is one axis per dimension, with the spectrum and the bands."""
    trajectory = convert_gradients_to_trajectory(gradients, acq=ACQ)
    axes = display_gradient_spectrum(trajectory, acq=ACQ)
    assert [(len(ax.lines), len(ax.patches)) for ax in axes] == [(1, 2)] * 3
    plt.close("all")
