"""Spectral analysis of the gradient waveforms."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.fft import next_fast_len, rfft, rfftfreq

from .utils import Acquisition, _check_frequency_bands


def compute_gradient_spectrum(
    gradients: NDArray,
    acq: Acquisition | None = None,
    n_fft: int | None = None,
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
    :math:`1/T`: 200 Hz for a readout of 5 ms. Each shot is analyzed on its own, and
    the gradients are considered as zero outside of the input.
    """
    acq = acq or Acquisition.default
    n_samples = gradients.shape[-2]
    n_fft = n_samples if n_fft is None else n_fft
    if n_fft < n_samples:
        raise ValueError(f"`n_fft` ({n_fft}) must be at least n_samples ({n_samples}).")

    freqs = rfftfreq(n_fft, d=acq.raster_time)
    spectrum = np.abs(rfft(gradients, n=n_fft, axis=-2)) / n_samples
    # The other half of the amplitude is at the negative frequencies, except for the
    # mean and Nyquist terms.
    spectrum[..., 1 : (n_fft + 1) // 2, :] *= 2
    return freqs, spectrum


def check_forbidden_bands(
    gradients: NDArray,
    threshold: float | None = None,
    acq: Acquisition | None = None,
    bands: Sequence[tuple[float, float]] | None = None,
) -> tuple[bool, NDArray, NDArray]:
    """Check if gradient waveforms avoid the forbidden frequency bands.

    The peak amplitude of the spectrum, as defined in
    :func:`compute_gradient_spectrum`, is measured inside each band. A warning gives
    the bands where it exceeds the threshold.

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
    The spectrum is sampled every ``1 / (8 T)`` for a waveform of duration ``T``. The
    first points outside of each band are included, so that a narrow band is not
    missed.

    The bands are a property of the gradient coils: the gradients must be given on
    the physical axes of the scanner, and not on the ones of an oblique image.
    The same bands are used for all the axes.

    This is a design tool. It does not replace the safety checks of the scanner.
    """
    acq = acq or Acquisition.default
    bands = _check_frequency_bands(
        acq.hardware.forbidden_bands if bands is None else bands
    )
    nyquist = 0.5 / acq.raster_time
    if any(high > nyquist for _, high in bands):
        raise ValueError(f"`bands` must be below the Nyquist frequency ({nyquist} Hz).")

    n_fft = next_fast_len(8 * gradients.shape[-2], real=True)
    freqs, spectrum = compute_gradient_spectrum(gradients, acq, n_fft=n_fft)
    peaks = np.zeros((len(bands), *gradients.shape[:-2], gradients.shape[-1]))
    peak_freqs = np.zeros_like(peaks)
    for i, (low, high) in enumerate(bands):
        start = np.searchsorted(freqs, low, side="right") - 1
        stop = np.searchsorted(freqs, high, side="left") + 1
        in_band = spectrum[..., start:stop, :]
        peaks[i] = in_band.max(axis=-2)
        peak_freqs[i] = freqs[start + in_band.argmax(axis=-2)]

        if threshold is not None and peaks[i].max() > threshold:
            warnings.warn(
                f"Gradients in the forbidden band {low:g}-{high:g} Hz: "
                f"maximum amplitude {1e3 * peaks[i].max():.3g} mT/m at "
                f"{peak_freqs[i].flat[peaks[i].argmax()]:.0f} Hz "
                f"> {1e3 * threshold:.3g} mT/m",
                stacklevel=2,
            )
    valid = threshold is None or bool(np.all(peaks <= threshold))
    return valid, peaks, peak_freqs
