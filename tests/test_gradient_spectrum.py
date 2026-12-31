"""Test the spectral analysis of the gradients.

The frequency bands are arbitrary, and do not describe any real scanner.
"""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest

from mrinufft.display import display_gradient_spectrum
from mrinufft.trajectories import (
    Acquisition,
    Hardware,
    SiemensGradient,
    check_forbidden_bands,
    compute_gradient_spectrum,
    convert_gradients_to_trajectory,
)

AMPLITUDE = 0.01  # T/m
FREQ = 600.0  # Hz
HIT = (550.0, 650.0)
MISS = (1500.0, 1700.0)


def make_acq(raster_time=10e-6, bands=()):
    hardware = Hardware(grad_raster_time=raster_time, forbidden_bands=bands)
    return Acquisition(fov=(0.2,) * 3, img_size=(64,) * 3, hardware=hardware)


def make_sinusoid(raster_time=10e-6, duration=20e-3, freq=FREQ):
    """Sinusoidal gradient on y only for the first shot, and x only for the second."""
    time = np.arange(round(duration / raster_time)) * raster_time
    gradients = np.zeros((2, len(time), 3))
    gradients[0, :, 1] = AMPLITUDE * np.sin(2 * np.pi * freq * time)
    gradients[1, :, 0] = AMPLITUDE / 2 * np.sin(2 * np.pi * freq * time)
    return gradients


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("raster_time", [10e-6, 4e-6])
@pytest.mark.parametrize("window", ["boxcar", "hann"])
@pytest.mark.parametrize("padding", [1, 5])
def test_spectrum_sinusoid(raster_time, window, padding):
    """The peak is at the right frequency in Hz, with the right amplitude."""
    gradients = make_sinusoid(raster_time)
    n_fft = padding * gradients.shape[1]
    freqs, spectrum = compute_gradient_spectrum(
        gradients, make_acq(raster_time), n_fft=n_fft, window=window
    )
    assert spectrum.shape == (2, n_fft // 2 + 1, 3)
    np.testing.assert_allclose(freqs[-1], 0.5 / raster_time)
    # The step of the grid is 50 Hz without padding.
    assert abs(freqs[spectrum[0, :, 1].argmax()] - FREQ) < 5
    np.testing.assert_allclose(spectrum[0, :, 1].max(), AMPLITUDE, rtol=0.01)
    np.testing.assert_allclose(spectrum[1, :, 0].max(), AMPLITUDE / 2, rtol=0.01)
    # Nothing on the other axes
    np.testing.assert_array_equal(spectrum[0][:, [0, 2]], 0)


@pytest.mark.parametrize("n_samples", [100, 101])
def test_spectrum_parseval(n_samples):
    """The mean and Nyquist terms are not doubled."""
    gradients = np.random.default_rng(0).normal(1, 1, (1, n_samples, 2))
    _, spectrum = compute_gradient_spectrum(gradients)
    np.testing.assert_allclose(spectrum[:, 0], np.abs(gradients.mean(axis=1)))
    power = spectrum**2 / 2
    power[:, 0] *= 2
    if n_samples % 2 == 0:
        power[:, -1] *= 2
    np.testing.assert_allclose(power.sum(axis=1), (gradients**2).mean(axis=1))


def test_spectrum_wrong_n_fft():
    with pytest.raises(ValueError, match="n_fft"):
        compute_gradient_spectrum(np.zeros((1, 10, 2)), n_fft=8)


def test_check_band_hit_and_miss():
    gradients = make_sinusoid()
    threshold = AMPLITUDE / 10

    valid, peaks, peak_freqs = check_forbidden_bands(
        gradients, threshold, make_acq(bands=[HIT, MISS])
    )
    assert not valid
    assert peaks.shape == peak_freqs.shape == (2, 2, 3)
    np.testing.assert_allclose(peaks[0, 0, 1], AMPLITUDE, rtol=0.01)
    assert abs(peak_freqs[0, 0, 1] - FREQ) < 5
    assert np.all(peaks[1] < threshold)

    valid, _, _ = check_forbidden_bands(gradients, threshold, make_acq(bands=[MISS]))
    assert valid
    # Explicit bands take over the ones of the hardware.
    valid, _, _ = check_forbidden_bands(
        gradients, threshold, make_acq(bands=[HIT]), bands=[MISS]
    )
    assert valid


def test_check_without_threshold():
    """Without threshold, the peaks are measured but nothing is rejected."""
    gradients, acq = make_sinusoid(), make_acq(bands=[HIT, MISS])
    valid, peaks, peak_freqs = check_forbidden_bands(gradients, acq=acq)
    assert valid is True

    rejected, *expected = check_forbidden_bands(gradients, 0, acq)
    assert rejected is False
    np.testing.assert_array_equal(peaks, expected[0])
    np.testing.assert_array_equal(peak_freqs, expected[1])


@pytest.mark.parametrize("n_samples", [500, 501])
@pytest.mark.parametrize("window", ["boxcar", "hann"])
def test_check_matches_fourier_sum(n_samples, window):
    """Peaks agree with a fine evaluation of the Fourier sum, on any waveform."""
    gradients = np.random.default_rng(0).normal(0, 1, (3, n_samples, 2))
    bands = [(20, 300), HIT, MISS]
    _, peaks, _ = check_forbidden_bands(
        gradients, 1, make_acq(), bands=bands, window=window
    )
    weights = np.ones(n_samples) if window == "boxcar" else np.hanning(n_samples)
    time = np.arange(n_samples) * 10e-6
    for band, peak in zip(bands, peaks, strict=True):
        freqs = np.linspace(*band, 1001)
        kernel = np.exp(-2j * np.pi * freqs[:, None] * time) * weights
        expected = 2 * np.abs(kernel @ gradients).max(axis=1) / weights.sum()
        np.testing.assert_allclose(peak, expected, rtol=0.01)


def test_check_band_between_fft_bins():
    """A band thinner than the step of the FFT grid is not missed."""
    freq, band = 700.0, (690.0, 710.0)
    gradients = make_sinusoid(duration=5e-3, freq=freq)
    freqs, _ = compute_gradient_spectrum(gradients, make_acq())
    assert not np.any((freqs >= band[0]) & (freqs <= band[1]))

    valid, peaks, _ = check_forbidden_bands(
        gradients, AMPLITUDE / 2, make_acq(), bands=[band]
    )
    assert not valid
    np.testing.assert_allclose(peaks[0, 0, 1], AMPLITUDE, rtol=0.1)


def test_check_band_above_nyquist():
    with pytest.raises(ValueError, match="Nyquist"):
        check_forbidden_bands(make_sinusoid(), 1, make_acq(), bands=[(100, 60e3)])


def test_no_band_by_default():
    assert Hardware().forbidden_bands == ()
    assert Hardware() == Hardware(forbidden_bands=[])
    assert Acquisition.default.hardware.forbidden_bands == ()
    assert SiemensGradient.PRISMA.forbidden_bands == ()

    valid, peaks, peak_freqs = check_forbidden_bands(make_sinusoid(), 0)
    assert valid
    assert peaks.shape == peak_freqs.shape == (0, 2, 3)


def test_hardware_bands_are_normalized():
    hardware = replace(SiemensGradient.PRISMA, forbidden_bands=[[500, 600]])
    assert hardware.forbidden_bands == ((500.0, 600.0),)
    assert hardware.gmax == SiemensGradient.PRISMA.gmax
    assert isinstance(hash(hardware), int)
    assert make_acq(bands=[HIT]).forbidden_bands == (HIT,)


@pytest.mark.parametrize(
    "band", [(600, 500), (500, 500), (-1, 10), (0, np.inf), (np.nan, 10), (1, 2, 3), 5]
)
def test_invalid_bands(band):
    with pytest.raises(ValueError, match="frequency band"):
        Hardware(forbidden_bands=[band])


@pytest.mark.parametrize("dim", [2, 3])
def test_display_gradient_spectrum(dim):
    acq = make_acq(bands=[HIT, (3900.0, 4000.0)])
    trajectory = convert_gradients_to_trajectory(make_sinusoid()[..., :dim], acq=acq)
    axes = display_gradient_spectrum(trajectory, shot_ids=(0, 1), acq=acq)
    assert len(axes) == dim
    for ax in axes:
        assert len(ax.lines) == 2
        assert len(ax.patches) == 2
        assert ax.get_xlim()[1] >= 4000
    freqs, amplitudes = axes[1].lines[0].get_data()
    assert abs(freqs[amplitudes.argmax()] - FREQ) < 10
    np.testing.assert_allclose(amplitudes.max(), 1e3 * AMPLITUDE, rtol=0.01)

    # Bands can be hidden, and axes reused.
    fig, axes = plt.subplots(dim, 1)
    display_gradient_spectrum(trajectory, subfigure=axes, acq=acq, bands=[])
    assert all(len(ax.patches) == 0 for ax in axes)
    with pytest.raises(ValueError, match="subfigure"):
        display_gradient_spectrum(trajectory, subfigure=axes[:1], acq=acq)
