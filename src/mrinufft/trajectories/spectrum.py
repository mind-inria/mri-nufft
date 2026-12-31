"""Spectral analysis of the gradient waveforms."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.fft import rfft, rfftfreq
from scipy.signal import get_window, zoom_fft

from .utils import Acquisition, normalize_frequency_bands


def _apply_window(gradients: NDArray, window: str | tuple) -> tuple[NDArray, float]:
    """Weight the gradients over time, and return the sum of the weights."""
    gradients = np.asarray(gradients, dtype=float)
    if gradients.ndim < 2:
        raise ValueError("`gradients` must have a shape (..., n_samples, dim).")
    # Symmetric window: the waveform is a transient, not a period of a signal.
    weights = get_window(window, gradients.shape[-2], fftbins=False)
    return gradients * weights[:, None], weights.sum()


def compute_gradient_spectrum(
    gradients: NDArray,
    acq: Acquisition | None = None,
    n_fft: int | None = None,
    window: str | tuple = "boxcar",
) -> tuple[NDArray, NDArray]:
    r"""Compute the amplitude spectrum of gradient waveforms, for each axis.

    The spectrum is one-sided and scaled as an amplitude: a sinusoidal gradient
    :math:`A \sin(2 \pi f_0 t)` gives a peak of height :math:`A` at :math:`f_0`,
    whatever its duration and ``n_fft``.

    Parameters
    ----------
    gradients : NDArray
        Gradients in T/m, with shape ``(n_shots, n_samples, dim)``, sampled at
        ``acq.raster_time``.
    acq : Acquisition, optional
        Acquisition configuration, providing the gradient raster time.
        If `None`, the default acquisition is used.
    n_fft : int, optional
        Number of points of the FFT, at least ``n_samples``. The gradients are
        padded with zeros to that length, which refines the frequency grid but
        does not improve the ability to separate close frequencies.
        If `None`, ``n_samples`` is used.
    window : str or tuple, optional
        Window applied over time, as in :func:`scipy.signal.get_window`.
        The default is `"boxcar"`, i.e. the waveform is left as it is.

    Returns
    -------
    freqs : NDArray
        Frequencies in Hz, from 0 to the Nyquist frequency
        ``0.5 / acq.raster_time``, with shape ``(n_fft // 2 + 1,)``.
    spectrum : NDArray
        Amplitude in T/m, with shape ``(n_shots, n_fft // 2 + 1, dim)``.

    Raises
    ------
    ValueError
        If ``n_fft`` is smaller than the number of samples.

    See Also
    --------
    check_forbidden_bands
    mrinufft.display.display_gradient_spectrum

    Notes
    -----
    A waveform of duration :math:`T` cannot resolve details finer than about
    :math:`1/T`: 200 Hz for a readout of 5 ms. Below that frequency, amplitudes mix
    the oscillations with the mean of the waveform and are hard to interpret.

    Gradients are considered as zero outside of the input. A waveform which starts or
    ends abruptly therefore leaks over all the frequencies, which is reduced by
    including the pre-phasers and spoilers in the input. A tapered window such as
    ``"hann"`` also reduces it, but it widens the peaks and attenuates the
    beginning and the end of the waveform, e.g. the fast oscillations at the
    center of a center-out spiral.

    Each shot is analyzed on its own. The repetition of the shots is not taken into
    account, unless they are given as one long waveform, with the dead times.
    """
    acq = acq or Acquisition.default
    gradients, gain = _apply_window(gradients, window)
    n_samples = gradients.shape[-2]
    n_fft = n_samples if n_fft is None else n_fft
    if n_fft < n_samples:
        raise ValueError(f"`n_fft` ({n_fft}) must be at least n_samples ({n_samples}).")

    freqs = rfftfreq(n_fft, d=acq.raster_time)
    spectrum = np.abs(rfft(gradients, n=n_fft, axis=-2)) / gain
    # Merge the negative frequencies. The mean and Nyquist terms have none.
    last = None if n_fft % 2 else -1
    spectrum[..., 1:last, :] *= 2
    return freqs, spectrum


def check_forbidden_bands(
    gradients: NDArray,
    threshold: float | None = None,
    acq: Acquisition | None = None,
    bands: Sequence[tuple[float, float]] | None = None,
    window: str | tuple = "boxcar",
) -> tuple[bool, NDArray, NDArray]:
    """Check if gradient waveforms avoid the forbidden frequency bands.

    The peak amplitude of the spectrum, as defined in
    :func:`compute_gradient_spectrum`, is measured inside each band.

    Parameters
    ----------
    gradients : NDArray
        Gradients in T/m, with shape ``(n_shots, n_samples, dim)``, sampled at
        ``acq.raster_time``.
    threshold : float, optional
        Largest amplitude accepted inside the bands, in T/m. The limit depends
        on the scanner. If `None`, the peaks are measured without any constraint.
    acq : Acquisition, optional
        Acquisition configuration, providing the gradient raster time and the
        default bands. If `None`, the default acquisition is used.
    bands : Sequence[tuple[float, float]], optional
        Forbidden bands ``(low, high)`` in Hz.
        If `None`, ``acq.hardware.forbidden_bands`` is used.
    window : str or tuple, optional
        Window applied over time, see :func:`compute_gradient_spectrum`.
        The default is `"boxcar"`.

    Returns
    -------
    bool
        True if no amplitude is above ``threshold`` inside the bands, which is
        always the case without any band or without threshold.
    peaks : NDArray
        Peak amplitudes in T/m, with shape ``(n_bands, n_shots, dim)``.
    peak_freqs : NDArray
        Frequencies of these peaks in Hz, with the same shape.

    Raises
    ------
    ValueError
        If a band is invalid, or exceeds the Nyquist frequency.

    See Also
    --------
    compute_gradient_spectrum
    mrinufft.display.display_gradient_spectrum

    Notes
    -----
    The spectrum is evaluated directly inside each band, limits included, rather than
    on the FFT grid: that grid has a step of ``1/T`` for a waveform of duration ``T``,
    and could miss a narrow band completely.

    The bands are a property of the gradient coils: the gradients must be given on
    the physical axes of the scanner, and not on the ones of an oblique image.
    The same bands are used for all the axes.

    This is a design tool. It does not replace the safety checks of the scanner.
    """
    acq = acq or Acquisition.default
    if bands is None:
        bands = acq.hardware.forbidden_bands
    bands = normalize_frequency_bands(bands)
    fs = 1 / acq.raster_time
    if any(high > fs / 2 for _, high in bands):
        raise ValueError(f"`bands` must be below the Nyquist frequency ({fs / 2} Hz).")

    gradients, gain = _apply_window(gradients, window)
    n_samples, dim = gradients.shape[-2:]
    peaks = np.zeros((len(bands), *gradients.shape[:-2], dim))
    peak_freqs = np.zeros_like(peaks)
    for i, (low, high) in enumerate(bands):
        # At least 16 points per 1/T, for an error on the peaks below 1%
        n_freqs = int(np.ceil(16 * (high - low) * n_samples / fs)) + 2
        freqs = np.linspace(low, high, n_freqs)
        spectrum = np.abs(
            zoom_fft(gradients, [low, high], n_freqs, fs=fs, endpoint=True, axis=-2)
        )
        one_sided = np.where((freqs == 0) | (freqs == fs / 2), 1, 2)
        spectrum *= one_sided[:, None] / gain
        peaks[i] = spectrum.max(axis=-2)
        peak_freqs[i] = freqs[spectrum.argmax(axis=-2)]
    valid = threshold is None or bool(np.all(peaks <= threshold))
    return valid, peaks, peak_freqs
