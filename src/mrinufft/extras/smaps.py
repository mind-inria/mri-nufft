"""Smaps module for sensitivity maps estimation.

.. autoregistry:: smaps

"""

from __future__ import annotations

import gc
import inspect
import logging
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from mrinufft._array_compat import Array, ArrayT, get_array_module, with_numpy_cupy
from mrinufft._utils import MethodRegister, _fill_doc
from mrinufft.density.utils import flat_traj

from .cartesian import fft, ifft

logger = logging.getLogger(__name__)

########################################################
# Estimation of Off-Resonance-Correction Interpolators #
########################################################

_smap_docs = dict(
    base_params="""
Parameters
----------
traj : numpy.ndarray
    The trajectory of the samples.
shape : tuple
    The shape of the image.
kspace_data : numpy.ndarray
    The k-space data.
threshold : float, or tuple of float, optional
    The threshold used for extracting the k-space center.
    By default it is 0.1
backend : str
    The backend used for the operator.
density : numpy.ndarray, optional
    The density compensation weights.
max_iter : int, optional
    The max iterations for internal `pinv` computations
""",
    returns="""
Returns
-------
Smaps : numpy.ndarray
    The sensitivity maps.
""",
    espirit_pisco_params="""calib_width : int or tuple of int, default 24.
    The calibration region width. 
decim : int, default 1.
    The decimation factor for the calculation of sensitivity maps.
    This can be used to speed up the computation and
    significantly reduce memory usage. The final result is upsampled back
    to the original size through periodic sinc interpolation.
kernel_size : int or tuple of int, default 7.
    Side length of the k-space calibration kernel along each dimension
    (for an ellipsoidal kernel, the ellipsoid inscribed in this box is
    used). 
kernel_shape: "ellipsoid" or "rect", default "ellipsoid".
    The shape of the k-space calibration kernel. "ellipsoid" drops the corners of the
    rectangular support for reduced cost at negligible accuracy cost.
thresh : float, default 0.05
    Relative threshold (w.r.t. the largest singular value) on the
    calibration matrix's singular values used to select its subspace:
    for ESPIRiT, singular vectors *above* `thresh` are kept (signal
    subspace); for PISCO, singular vectors *below* `thresh` are kept
    (nullspace). Raising `thresh` therefore widens the retained subspace
    for PISCO but narrows it for ESPIRiT.
crop : float, default 0.08
    Threshold on the gap between the local coil-covariance matrix's
    extreme (normalized) eigenvalue at each voxel x and its ideal value
    within the image support -- the largest eigenvalue and its ideal
    value of 1 for ESPIRiT, the smallest eigenvalue and its ideal value
    of 0 for PISCO: x is considered outside the support (and masked out)
    when this gap exceeds `crop`.
power_iter : int, default 30 (10 for ESPIRiT)
    Number of (batched) power iterations used to extract the min or max
    eigenvector of the local coil-covariance matrices.
""",
    espirit_pisco_ref="""
References
----------
    Uecker M, Lai P, Murphy MJ, Virtue P, Elad M, Pauly JM, Vasanawala SS,
    Lustig M. ESPIRiT--an eigenvalue approach to autocalibrating parallel
    MRI: where SENSE meets GRAPPA. Magn Reson Med.
    2014 Mar;71(3):990-1001. doi: 10.1002/mrm.24751.
    PMID: 23649942; PMCID: PMC4142121.
    
    R. A. Lobos, C.-C. Chan, J. P. Haldar. New Theory and Faster
    Computations for Subspace-Based Sensitivity Map Estimation in
    Multichannel MRI. IEEE Transactions on Medical Imaging
    43:286-296, 2024. doi: 10.1109/TMI.2023.3299599.

    MATLAB implementation https://github.com/ralobos/PISCO
""",
)


def _cosine_window(distance_ratio, kind, xp):
    r"""Hann/Hamming raised-cosine window.

    .. math::
        w = a_0 + (1-a_0) \cos(\pi \cdot \text{distance\_ratio})

    with :math:`a_0=0.5` for "hann"/"hanning", and the equiripple-optimal
    :math:`a_0=0.53836` for "hamming".

    Parameters
    ----------
    distance_ratio : NDArray
        Distance to the window center, normalized so that it is 0 at the
        center and 1 at the edge (e.g. a k-space sample's radius divided by
        the window radius, or a grid index's distance from the center bin
        divided by the half-width).
    kind : {"hann", "hanning", "hamming"}
        Which window to compute.
    xp : module
        Array module (``numpy`` or ``cupy``) to compute with.

    Returns
    -------
    NDArray
        The window weights, same shape as `distance_ratio`.
    """
    a_0 = 0.5 if kind in ("hann", "hanning") else 0.53836
    return a_0 + (1 - a_0) * xp.cos(xp.pi * distance_ratio)


def _extract_kspace_center(
    kspace_data: NDArray,
    kspace_loc: NDArray,
    threshold: float | tuple[float, ...] | NDArray | None = None,
    density: NDArray | None = None,
    window_fun: str | Callable[[NDArray], NDArray] = "ellipse",
) -> tuple[NDArray, NDArray, NDArray | None]:
    r"""Extract k-space center and corresponding sampling locations.

    The extracted center of the k-space, i.e. both the kspace locations and
    kspace values. If the density compensators are passed, the corresponding
    compensators for the center of k-space data will also be returned. The
    return dtypes for density compensation and kspace data is same as input

    Parameters
    ----------
    kspace_data: numpy.ndarray
        The value of the samples
    kspace_loc: numpy.ndarray
        The samples location in the k-space domain (between [-0.5, 0.5[)
    threshold: tuple or float
        The threshold used to extract the k_space center (between (0, 1])
    window_fun: "Hann", "Hanning", "Hamming", or a callable, default None.
        The window function to apply to the selected data. It is computed with
        the center locations selected. Only works with circular mask.
        If window_fun is a callable, it takes as input the array (n_samples x n_dims)
        of sample positions and returns an array of n_samples weights to be
        applied to the selected k-space values, before the smaps estimation.

    Returns
    -------
    data_thresholded: ndarray
        The k-space values in the center region.
    center_loc: ndarray
        The locations in the center region.
    density_comp: ndarray, optional
        The density compensation weights (if requested)

    Notes
    -----
    The Hann (or Hanning) and Hamming windows  of width :math:`2\theta` are defined as:
    .. math::

        w(x,y) = a_0 + (1-a_0) * \cos(\pi * \sqrt{x^2+y^2}/\theta),
        \sqrt{x^2+y^2} \le \theta

    In the case of Hann window :math:`a_0=0.5`.
    For Hamming window we consider the optimal value in the equiripple sense:
    :math:`a_0=0.53836`.
    """
    xp = get_array_module(kspace_data)
    if isinstance(threshold, float):
        threshold = (threshold,) * kspace_loc.shape[1]

    threshold = xp.asarray(threshold, dtype=kspace_loc.dtype)

    if window_fun == "rect":
        condition = (
            xp.sum((xp.abs(kspace_loc) - threshold) <= 0, axis=1) == kspace_loc.shape[1]
        )
        center_locations = kspace_loc[condition, :]
        data_thresholded = kspace_data[..., condition]
        if density is not None:
            dc = density[condition]
        else:
            dc = None
        return xp.ascontiguousarray(data_thresholded), center_locations, dc
    else:
        if callable(window_fun):
            window = window_fun(kspace_loc)
        else:
            if window_fun in ["hann", "hanning", "hamming"]:
                radius = xp.linalg.norm(kspace_loc, axis=1)
                window = xp.where(
                    radius <= threshold[0],
                    _cosine_window(radius / threshold[0], window_fun, xp),
                    0,
                )
            elif window_fun == "ellipse":
                window = xp.sum(kspace_loc**2 / xp.asarray(threshold) ** 2, axis=1) <= 1
            else:
                raise ValueError("Unsupported window function.")
            if xp != np:
                window = xp.asarray(window)
        data_thresholded = window * kspace_data
        # Return k-space locations & density just for consistency
        return data_thresholded, kspace_loc, density


class SmapsMethod(Protocol):
    """Signature shared by the sensitivity maps estimation methods."""

    def __call__(
        self,
        traj: Array,
        shape: tuple[int, ...],
        kspace_data: ArrayT,
        backend: str,
        *args: Any,
        **kwargs: Any,
    ) -> ArrayT:
        """Estimate the sensitivity maps from ``kspace_data``."""
        ...


register_smaps = MethodRegister[SmapsMethod]("smaps", docstring_subs=_smap_docs)
get_smaps = register_smaps.make_getter()


def _crop_or_pad(arr, target_shape, mode="constant", constant_values=0):
    """
    Crop or pad a NumPy/CuPy array to the target shape (centered).

    Parameters
    ----------
    arr : np.ndarray or cupy.ndarray
        Input array.
    target_shape : tuple of int
        Desired output shape.
    mode : str, optional
        Padding mode (same as np.pad / cupy.pad). Default is 'constant'.
    constant_values : scalar, optional
        Used if mode='constant'.

    Returns
    -------
    out : np.ndarray or cupy.ndarray
        Cropped/padded array.
    """
    xp = get_array_module(arr)
    in_shape = arr.shape
    pad_width = []
    slices = []

    for _, (s, t) in enumerate(zip(in_shape, target_shape)):
        diff = t - s
        pad_before = max(diff, 0) // 2
        pad_after = max(diff, 0) - pad_before
        crop_before = max(-diff, 0) // 2
        crop_after = crop_before + min(s, t)

        pad_width.append((pad_before, pad_after))
        slices.append(slice(crop_before, crop_after))

    arr = arr[tuple(slices)]
    if any(pw != (0, 0) for pw in pad_width):
        arr = xp.pad(arr, pad_width, mode=mode, constant_values=constant_values)
    return arr


@register_smaps
@with_numpy_cupy
@flat_traj
def low_frequency(
    traj: NDArray,
    shape: tuple[int, ...],
    kspace_data: NDArray,
    backend: str,
    threshold: float | tuple[float, ...] = 0.1,
    density: NDArray | None = None,
    max_iter: int = 10,
    window_fun: str | Callable[[NDArray], NDArray] = "ellipse",
    blurr_factor: int | float | tuple[float, ...] = 0.0,
    mask: bool | NDArray = False,
) -> NDArray:
    """
    Calculate low-frequency sensitivity maps.

    ${base_params}
    window_fun: "Hann", "Hanning", "Hamming", or a callable, default None.
        The window function to apply to the selected data. It is computed with
        the center locations selected. Only works with circular mask.
        If window_fun is a callable, it takes as input the array ``(n_samples, n_dims)``
        of sample positions and returns an array of n_samples weights to be
        applied to the selected k-space values, before the smaps estimation.
    blurr_factor : float or list, optional
        The blurring factor for smoothing the sensitivity maps.
        Applies a gaussian filter on the Smap images to get smoother Sensitivty maps.
        By default it is 0.0, i.e. no smoothing is done
    mask: bool, optional default `False`
        Whether the Sensitivity maps must be masked

    ${returns}

    References
    ----------
    Loubna El Gueddari, C. Lazarus, H Carrié, A. Vignaud, Philippe Ciuciu.
    Self-calibrating nonlinear reconstruction algorithms for variable density
    sampling and parallel reception MRI. 10th IEEE Sensor Array and Multichannel
    Signal Processing workshop, Jul 2018, Sheffield, United Kingdom. ⟨hal-01782428v1⟩
    """
    try:
        from skimage.filters import gaussian, threshold_otsu
        from skimage.morphology import convex_hull_image
    except ImportError as err:
        raise ImportError(
            "The scikit-image module is not available. Please install "
            "it along with the [extra] dependencies "
            "or using `pip install scikit-image`."
        ) from err

    if isinstance(threshold, float | int):
        threshold = (threshold,) * len(shape)
    k_space, samples, dc = _extract_kspace_center(
        kspace_data=kspace_data,
        kspace_loc=traj,
        threshold=threshold,
        density=density,
        window_fun=window_fun,
    )
    logger.debug(
        "low_frequency: extracted %d/%d k-space center samples (threshold=%s)",
        samples.shape[0],
        traj.shape[0],
        threshold,
    )
    xp = get_array_module(k_space)
    width = np.asarray(shape)
    if not callable(window_fun):
        # The k-space vanishes outside of the threshold. The zeros up to twice this
        # distance are kept, as they regularize the reconstruction.
        # The cosine windows only use the first threshold.
        ellipse = window_fun in ("ellipse", "rect")
        band = np.minimum(2 * np.asarray(threshold if ellipse else threshold[0]), 0.5)
        inside = xp.all(xp.abs(samples) <= xp.asarray(band, samples.dtype), axis=1)
        samples, k_space = samples[inside], k_space[..., inside]
        width = 2 * np.ceil(band * width).astype(int)
    Smaps = _center_pinv(samples, shape, k_space, backend, width, max_iter)
    if Smaps.shape[1:] != tuple(shape):
        kspace_center = fft(Smaps, dims=len(shape))
        Smaps = ifft(_crop_or_pad(kspace_center, (len(Smaps), *shape)), dims=len(shape))
    logger.debug(
        "low_frequency: pinv_solver reconstruction done, shape=%s", Smaps.shape
    )
    SOS = np.linalg.norm(Smaps, axis=0)
    if isinstance(mask, np.ndarray):
        Smaps = Smaps * mask
        logger.debug("low_frequency: applied user-provided mask")
    elif isinstance(mask, bool) and mask:
        thresh = threshold_otsu(SOS)
        # Create convex hull from mask
        convex_hull = convex_hull_image(SOS > thresh)
        Smaps = Smaps * convex_hull
        logger.debug(
            "low_frequency: applied convex-hull mask (otsu threshold=%.4g)", thresh
        )
    # Smooth out the sensitivity maps
    if np.sum(blurr_factor) > 0:
        if isinstance(blurr_factor, float | int):
            blurr_factor = (blurr_factor,) * SOS.ndim
        Smaps = gaussian(np.abs(Smaps), sigma=(0,) + blurr_factor) * np.exp(
            1j * np.angle(Smaps)
        )
        logger.debug(
            "low_frequency: applied gaussian smoothing, sigma=%s", blurr_factor
        )
    # Re-normalize the sensitivity maps
    if np.any(mask) or np.sum(blurr_factor) > 0:
        # ReCalculate SOS with a minor eps to ensure divide by 0 is ok
        SOS = np.linalg.norm(Smaps, axis=0) + 1e-10
    Smaps = Smaps / SOS
    logger.debug("low_frequency: normalized by sum-of-squares")
    return Smaps


def _center_pinv(
    samples: NDArray,
    shape: tuple[int, ...],
    kspace_data: NDArray,
    backend: str,
    width: NDArray,
    max_iter: int,
) -> NDArray:
    """Reconstruct the center of the k-space on the smallest grid holding it.

    Parameters
    ----------
    samples : NDArray
        The samples in [-0.5, 0.5[, at most ``width / shape / 2`` away from the center.
    shape : tuple of int
        The shape of the full image.
    kspace_data : NDArray
        The k-space data of the samples, shape ``(n_coils, n_samples)``.
    backend : str
        The backend used for the NUFFT operator.
    width : NDArray
        Width of the center of the k-space along each dimension, in grid points.
    max_iter : int
        The max iterations for the internal `pinv` computation.

    Returns
    -------
    NDArray
        The images on the same field of view as `shape`, with ``min(shape, width)``
        voxels.
    """
    # defer import to later to prevent circular import
    from mrinufft import get_operator

    grid = np.minimum(shape, width)
    xp = get_array_module(samples)
    samples = samples * xp.asarray(shape / grid, dtype=samples.dtype)

    n_coils = kspace_data.shape[-2]
    operator_class = get_operator(backend)
    kwargs = {}
    # A single transform is too small for the threads of the CPU backends.
    if "n_trans" in inspect.signature(operator_class).parameters:
        kwargs["n_trans"] = n_coils
    return operator_class(
        samples,
        tuple(int(g) for g in grid),
        n_coils=n_coils,
        squeeze_dims=True,
        **kwargs,
    ).pinv_solver(kspace_data, max_iter=max_iter)


def _nufft_calibration_kspace(
    traj: NDArray,
    shape: tuple[int, ...],
    kspace_data: NDArray,
    backend: str,
    density: NDArray | None,
    max_iter: int,
    calib_width: int | tuple[int, ...],
) -> NDArray:
    """Reconstruct the calibration region and bring it back to Cartesian k-space.

    Shared by all calibration-based (ESPIRiT-like) non-Cartesian smaps methods:
    extract the central k-space samples, reconstruct a low-resolution image
    with them, and re-grid it to Cartesian k-space via FFT.

    Parameters
    ----------
    traj : NDArray
        The trajectory of the samples.
    shape : tuple of int
        The shape of the image.
    kspace_data : NDArray
        The k-space data.
    backend : str
        The backend used for the NUFFT operator.
    density : NDArray, optional
        The density compensation weights.
    max_iter : int
        The max iterations for the internal `pinv` computation.
    calib_width : int or tuple of int
        The calibration region width.

    Returns
    -------
    NDArray
        The center of the Cartesian k-space, containing the calibration region:
        twice its width, or `shape` if it is smaller.
    """
    k_space, samples, dc = _extract_kspace_center(
        kspace_data=kspace_data,
        kspace_loc=traj,
        threshold=tuple(float(sh) for sh in calib_width / np.asarray(shape)),
        density=density,
        window_fun="rect",
    )
    logger.debug(
        "calibration: extracted %d/%d samples for calib_width=%s",
        samples.shape[0],
        traj.shape[0],
        calib_width,
    )
    # The threshold keeps the samples up to `calib_width` away from the center.
    central_kspace_img = _center_pinv(
        samples, shape, k_space, backend, 2 * np.asarray(calib_width), max_iter
    )
    logger.debug(
        "calibration: reconstructed low-res image, shape=%s", central_kspace_img.shape
    )

    return fft(central_kspace_img, dims=len(shape))


def _kernel_mask(kernel_width, kernel_shape, xp):
    """Boolean mask selecting the FIR filter support Lambda within a kernel block.

    Parameters
    ----------
    kernel_width : tuple of int
        Side length of the kernel block along each spatial dimension.
    kernel_shape : {"rect", "ellipsoid"}
        The shape of the kernel support.
    xp : module
        Array module (``numpy`` or ``cupy``) to compute with.

    Notes
    -----
    ``kernel_shape="ellipsoid"`` implements the ellipsoidal support of Lobos
    et al. (Sec. IV-B), cutting corners compares to `"rect"`.

    Returns
    -------
    NDArray or None
        Boolean mask of shape `kernel_width` for ``"ellipsoid"``, or
        ``None`` for ``"rect"`` (the full block, no masking needed).
    """
    if kernel_shape == "rect":
        return None
    if kernel_shape != "ellipsoid":
        raise ValueError(f"Unknown kernel_shape: {kernel_shape!r}")
    grid = xp.meshgrid(
        *[xp.arange(k) - (k - 1) / 2 for k in kernel_width], indexing="ij"
    )
    # Scale each axis by its own half-width so the ellipsoid is inscribed in
    # the (possibly anisotropic) box, rather than a sphere of radius
    # min(kernel_width)/2 clipped to it.
    return sum((g / (k / 2)) ** 2 for g, k in zip(grid, kernel_width)) <= 1


def _calibration_windows(calib_width, kernel_width, mask):
    """Calibration-block windows seen by each kernel tap over the valid rows.

    Parameters
    ----------
    calib_width : tuple of int
        Spatial shape of the calibration block.
    kernel_width : tuple of int
        Side length of the kernel support Lambda along each dimension.
    mask : NDArray of bool, or None
        Kernel support mask, as returned by `_kernel_mask`. ``None`` keeps
        the full rectangular support.

    Returns
    -------
    windows : list of tuple of slice
        One window per tap of the support, in C order (as the `idx` of
        `_gram_via_projector`): ``calib[coil][windows[m]]`` holds
        ``calib[coil][row + tap_m]`` for every valid row of C.
    n_rows : int
        Number of valid rows P of C (kernel positions fully inside the
        calibration block).
    """
    valid = tuple(cw - kw + 1 for cw, kw in zip(calib_width, kernel_width))
    if min(valid) < 1:
        raise ValueError(
            f"Calibration region {tuple(calib_width)} is smaller than the "
            f"kernel {tuple(kernel_width)}."
        )
    support = np.ones(kernel_width, dtype=bool)
    if mask is not None:
        support = np.asarray(mask.get() if hasattr(mask, "get") else mask)
    windows = [
        tuple(slice(t, t + v) for t, v in zip(tap, valid))
        for tap in np.argwhere(support)
    ]
    return windows, int(np.prod(valid))


def _chc_exact(calib, kernel_width, mask):
    """Compute C^H C (Eq. 6) exactly, from the valid rows of C only.

    Builds the calibration matrix C explicitly: one row per kernel position
    fully inside the calibration block (the "P valid rows" of Lobos et al.,
    Eq. 13), as required for both ESPIRiT and PISCO. No row overlaps the
    zero-padded border, whose truncated patches raise the noise floor of the
    singular values and add spurious vectors to the selected subspace.

    Parameters
    ----------
    calib : NDArray
        Calibration k-space block, shape ``(n_coils, *calib_width)``.
    kernel_width : tuple of int
        Side length of the kernel support Lambda along each dimension.
    mask : NDArray of bool, or None
        Boolean mask of shape `kernel_width` selecting a non-rectangular
        support, as returned by `_kernel_mask`. ``None`` keeps the full
        rectangular support.

    Returns
    -------
    ChC : NDArray
        The Hermitian matrix C^H C, shape
        ``(n_coils * patch_size, n_coils * patch_size)``, with the same
        coil-major layout and tap order.
    patch_size : int
        Number of kernel entries kept per coil.
    """
    xp = get_array_module(calib)
    windows, n_rows = _calibration_windows(calib.shape[1:], kernel_width, mask)
    # A = C^T: A[(coil, tap), row] = calib[coil][row + tap]
    A = xp.stack([calib[(slice(None),) + w] for w in windows], axis=1)
    A = A.reshape(-1, n_rows)
    return xp.conj(A) @ A.T, len(windows)


def _chc_exact_gpu(calib, kernel_width, mask, max_bytes=2**26):
    """Compute the same C^H C as `_chc_exact`, by blocks of coils.

    `_chc_exact` holds C and its conjugate (2 N P entries, for N =
    ``n_coils * patch_size`` and P valid rows) on top of the N^2 result.
    Here C^H C is filled one (coil group i, coil group j >= i) block at a
    time, and the blocks below the diagonal are mirrored from the ones above
    (C^H C is Hermitian): only a few coil groups of C are held at once, and
    the flops are halved. The smaller matrix products pay off on GPU but are
    slower than a single product on CPU, hence its use for CuPy arrays only.

    Parameters
    ----------
    calib : NDArray
        Calibration k-space block, shape ``(n_coils, *calib_width)``.
    kernel_width : tuple of int
        Side length of the kernel support Lambda along each dimension.
    mask : NDArray of bool, or None
        Boolean mask of shape `kernel_width` selecting a non-rectangular
        support, as returned by `_kernel_mask`. ``None`` keeps the full
        rectangular support.
    max_bytes : int, optional
        Memory budget of the rows of C for one coil group, which sets the
        number of coils per group (at least one). By default 64 MiB.

    Returns
    -------
    ChC : NDArray
        The Hermitian matrix C^H C, shape
        ``(n_coils * patch_size, n_coils * patch_size)``, with the same
        layout as `_chc_exact`.
    patch_size : int
        Number of kernel entries kept per coil.
    """
    xp = get_array_module(calib)
    n_coils = calib.shape[0]
    windows, n_rows = _calibration_windows(calib.shape[1:], kernel_width, mask)
    patch_size = len(windows)

    def coil_rows(c0, c1):
        """Rows of C^T for coils ``[c0, c1)``, shape ``((c1 - c0) * patch_size, P)``."""
        A = xp.stack([calib[(slice(c0, c1),) + w] for w in windows], axis=1)
        return A.reshape(-1, n_rows)

    group = max_bytes // (patch_size * n_rows * calib.itemsize)
    group = int(min(max(group, 1), n_coils))
    n = n_coils * patch_size
    ChC = xp.empty((n, n), dtype=calib.dtype)
    for i0 in range(0, n_coils, group):
        i1 = min(i0 + group, n_coils)
        A_i = coil_rows(i0, i1)
        A_i_conj = xp.conj(A_i)
        rows = slice(i0 * patch_size, i1 * patch_size)
        for j0 in range(i0, n_coils, group):
            j1 = min(j0 + group, n_coils)
            cols = slice(j0 * patch_size, j1 * patch_size)
            block = A_i_conj @ (A_i if j0 == i0 else coil_rows(j0, j1)).T
            ChC[rows, cols] = block
            if j0 != i0:
                ChC[cols, rows] = xp.conj(block.T)
    return ChC, patch_size


def _scatter_add(xp, W, pos, spatial):
    """Fold `W` into a full-resolution ``(n_coils, n_coils, *spatial)`` array.

    Different `(m, n)` kernel-tap pairs can share the same `pos[m, n]`
    (whenever `idx[m] - idx[n]` collides for two pairs), so a plain indexed
    write would silently keep only one of them; this instead sums the
    duplicates, via a single vectorized `bincount` over a combined
    (coil-pair, spatial) index -- real and imaginary parts separately,
    since neither numpy's nor cupy's `bincount` accepts complex weights.
    This is also markedly faster than `numpy.add.at`/`cupyx.scatter_add` at
    the array sizes `_gram_via_projector` uses it at.

    Parameters
    ----------
    xp : module
        Array module (``numpy`` or ``cupy``) `W` and `pos` belong to.
    W : NDArray
        Values to accumulate, shape ``(n_coils, n_coils, *pos.shape[:-1])``.
    pos : NDArray
        Target spatial position for each entry of `W`'s trailing axes,
        shape ``(*idx_shape, len(spatial))``, with values in
        ``[0, spatial[d])``.
    spatial : tuple of int
        Spatial shape to scatter into.

    Returns
    -------
    NDArray
        The accumulated array, shape ``(n_coils, n_coils, *spatial)``.
    """
    n_coils = W.shape[0]
    batch_size = n_coils * n_coils
    n_spatial = int(np.prod(spatial))

    flat_spatial = xp.ravel_multi_index(
        tuple(pos[..., d].reshape(-1) for d in range(len(spatial))), spatial
    )
    batch_offset = xp.arange(batch_size) * n_spatial
    combined = (batch_offset[:, None] + flat_spatial[None, :]).reshape(-1)
    flat_W = W.reshape(batch_size, -1)
    total_bins = batch_size * n_spatial

    real = xp.bincount(
        combined, weights=xp.real(flat_W).reshape(-1), minlength=total_bins
    )
    if not xp.iscomplexobj(W):
        return real.reshape(n_coils, n_coils, *spatial).astype(W.dtype)
    # `bincount` always accumulates in float64: fill a `W.dtype` result one
    # part at a time instead of forming `real + 1j * imag` in complex128.
    result = xp.empty(total_bins, dtype=W.dtype)
    result.real = real
    del real
    result.imag = xp.bincount(
        combined, weights=xp.imag(flat_W).reshape(-1), minlength=total_bins
    )
    return result.reshape(n_coils, n_coils, *spatial)


def _gram_via_projector(U, kernel_width, mask, target_shape, dtype):
    """Compute the local Gram matrices G(x) via PISCO's W-matrix FFT trick.

    Implements Lobos et al. Eq. (14)-(16): given an orthonormal basis of a
    Q|Lambda|-dimensional subspace (the approximate nullspace for PISCO, or
    the signal subspace for ESPIRiT), evaluates G(x) = H(x)^H H(x) (or
    A(x)^H A(x) for ESPIRiT) at every voxel x with a single set of Q^2
    FFTs, independent of the subspace dimension R.

    Parameters
    ----------
    U : NDArray
        Orthonormal basis (as columns) of the subspace, shape
        ``(n_coils * patch_size, R)``, laid out coil-major (row index =
        ``coil * patch_size + tap``).
    kernel_width : tuple of int
        Side length of the kernel support Lambda along each dimension.
    mask : NDArray of bool, or None
        Boolean mask of shape `kernel_width` selecting the kernel support,
        as returned by `_kernel_mask` (must match the mask `U` was derived
        with). ``None`` for the full rectangular support.
    target_shape : tuple of int
        Shape ``(n_coils, *spatial_shape)`` of the voxel grid to evaluate
        G(x) on.
    dtype : numpy.dtype
        Output dtype.

    Returns
    -------
    NDArray
        The local Gram matrices, shape ``(n_coils, n_coils, *spatial_shape)``.
    """
    xp = get_array_module(U)
    n_coils = target_shape[0]
    patch_size = U.shape[0] // n_coils
    ndim = len(kernel_width)
    spatial = target_shape[1:]

    grid = xp.meshgrid(*[xp.arange(k) for k in kernel_width], indexing="ij")
    idx = xp.stack(grid, axis=-1)
    idx = idx[mask] if mask is not None else idx.reshape(-1, ndim)

    # Position, in a full spatial-shaped array, whose ifft (following this
    # module's ifftshift/ifftn/fftshift convention) carries exactly
    # frequency `idx[m] - idx[n]` -- independent of any kernel/patch-size
    # dependent centering, since that cancels between the conjugated (m)
    # and non-conjugated (n) factors of W.
    diff = idx[:, None, :] - idx[None, :, :]
    spatial_arr = xp.asarray(spatial)
    pos = (diff + spatial_arr // 2) % spatial_arr

    W = xp.conj(U @ xp.conj(U).T).reshape(n_coils, patch_size, n_coils, patch_size)
    W = W.transpose(0, 2, 1, 3)  # (q, p, m, n)

    full = _scatter_add(xp, W, pos, spatial)

    # A Python float keeps `full`'s precision; a NumPy/CuPy float64 scalar
    # would promote it to complex128.
    img = ifft(full, dims=ndim) / float(np.sqrt(np.prod(spatial)))
    # Cast to `dtype` with an explicit C order: `img` (from ifft) already
    # isn't contiguous in a way that matches its declared (n_coils, n_coils,
    # *spatial) shape, and this astype copies regardless, so forcing the
    # order here is free and keeps `G` -- and everything downstream that is
    # built from it via elementwise/matmul ops -- genuinely C-contiguous.
    return img.astype(dtype, order="C")


def _hamming_window(n, xp):
    """1D Hamming (raised-cosine) apodization window of length `n`.

    Uses the same `_cosine_window` formula as the k-space windowing in
    `_extract_kspace_center`, here evaluated over the (normalized) distance
    of each grid index to the array's center bin rather than a k-space radius.

    Parameters
    ----------
    n : int
        Length of the window.
    xp : module
        Array module (``numpy`` or ``cupy``) to compute with.

    Returns
    -------
    NDArray
        The window weights, shape ``(n,)``.
    """
    if n == 1:
        return xp.ones(1)
    distance_ratio = xp.abs(2 * xp.arange(n) / (n - 1) - 1)
    return _cosine_window(distance_ratio, "hamming", xp)


def _gaussian_window(n, xp, std_frac=0.4):
    """1D Gaussian apodization window of length `n`.

    Parameters
    ----------
    n : int
        Length of the window.
    xp : module
        Array module (``numpy`` or ``cupy``) to compute with.
    std_frac : float, optional
        Standard deviation of the Gaussian, as a fraction of the window's
        half-width. By default 0.4.

    Returns
    -------
    NDArray
        The window weights, shape ``(n,)``.
    """
    if n == 1:
        return xp.ones(1)
    x = xp.arange(n) - (n - 1) / 2
    std = std_frac * (n - 1) / 2
    return xp.exp(-0.5 * (x / std) ** 2)


def _outer_window(window_1d, shape, xp, dtype):
    """N-D separable apodization window of the given `shape` from `window_1d`.

    Parameters
    ----------
    window_1d : Callable[[int, module], NDArray]
        1D window function, e.g. `_hamming_window` or `_gaussian_window`.
    shape : tuple of int
        Shape of the N-D window to build, one length per axis.
    xp : module
        Array module (``numpy`` or ``cupy``) to compute with.
    dtype : numpy.dtype
        Real dtype of the returned window, matching the precision of the
        array it weights (the 1D windows are computed in float64, which
        would otherwise promote complex64 data to complex128).

    Returns
    -------
    NDArray
        The N-D window weights, of shape `shape`, built as the outer
        product of the per-axis 1D windows.
    """
    win = window_1d(shape[0], xp)
    for n in shape[1:]:
        win = xp.multiply.outer(win, window_1d(n, xp))
    return win.astype(dtype, copy=False)


def _fft_interpolate(arr, out_shape, xp, window=False, complex_output=False):
    """Interpolate the last axes of an array via periodic sinc interpolation.

    Implements Lobos et al. Sec. IV-D with zero-padded FFTs: crop/zero-pad
    the (centered) spectrum along the last ``len(out_shape)`` axes, then
    invert.

    Parameters
    ----------
    arr : NDArray
        Array to interpolate, its last ``len(out_shape)`` axes matching
        the low-resolution grid.
    out_shape : tuple of int
        Target (higher-resolution) shape for the last ``len(out_shape)``
        axes.
    xp : module
        Array module (``numpy`` or ``cupy``) to compute with.
    window : bool, optional
        If True, apply a Hamming apodization (`_hamming_window`) to the
        low-res spectrum before zero-padding trading a little
        resolution for less Gibbs ringing. By default False.
    complex_output : bool, optional
        If True, keep the interpolated array complex (e.g. for a
        phase-referenced Smaps array); otherwise only the real part is
        returned (appropriate for real-valued inputs such as magnitude or
        eigenvalue maps). By default False.

    Returns
    -------
    NDArray
        The interpolated array, with its last ``len(out_shape)`` axes
        replaced by `out_shape`.
    """
    ndim = len(out_shape)
    axes = tuple(range(-ndim, 0))
    in_shape = arr.shape[-ndim:]
    # Promote to the matching complex dtype (e.g. complex64 for float32 or
    # complex64 input) rather than `complex`, which numpy/cupy always
    # resolve to complex128 and would silently double memory/compute.
    complex_dtype = xp.result_type(arr.dtype, xp.complex64)
    k = xp.fft.fftshift(
        xp.fft.fftn(arr.astype(complex_dtype), axes=axes, norm="ortho"), axes=axes
    )
    if window:
        k = k * _outer_window(_hamming_window, in_shape, xp, k.real.dtype)
    k = _crop_or_pad(k, arr.shape[:-ndim] + out_shape)
    out = xp.fft.ifftn(xp.fft.ifftshift(k, axes=axes), axes=axes, norm="ortho")
    scale = float(np.sqrt(np.prod(out_shape) / np.prod(in_shape)))
    out = out * scale
    return out if complex_output else xp.real(out)


def _low_res_calib_image(calib, target_shape, xp):
    """Gaussian-apodized IFFT reconstruction of the calibration region.

    Used only to obtain a smooth, physically-meaningful phase reference for
    FFT interpolation (see `_decim_and_interpolate`); the apodization
    reduces truncation (Gibbs) artifacts from the small calibration block,
    matching the reference PISCO MATLAB implementation.

    Parameters
    ----------
    calib : NDArray
        Calibration k-space block, shape ``(n_coils, *calib_width)``.
    target_shape : tuple of int
        Spatial shape to zero-pad the (apodized) calibration block to
        before the IFFT.
    xp : module
        Array module (``numpy`` or ``cupy``) to compute with.

    Returns
    -------
    NDArray
        The low-resolution per-coil image, shape
        ``(n_coils, *target_shape)``.
    """
    ndim = len(target_shape)
    windowed = calib * _outer_window(
        _gaussian_window, calib.shape[-ndim:], xp, calib.real.dtype
    )
    padded = _crop_or_pad(windowed, calib.shape[:-ndim] + target_shape)
    return ifft(padded, dims=ndim)


def _cleanup_gpu(xp):
    """Force garbage collection and free the GPU memory pool, if applicable.

    Parameters
    ----------
    xp : module
        Array module in use (``numpy`` or ``cupy``); the memory pool is
        only freed when this is ``cupy``.
    """
    gc.collect()
    if xp is not np:
        xp.get_default_memory_pool().free_all_blocks()


def _batched_power_iteration(
    G: NDArray,
    n_iter: int = 30,
    mode: str = "max",
    seed: int = 0,
    v0: NDArray | None = None,
) -> tuple[NDArray, NDArray]:
    """Batched power iteration for an extreme eigenpair of Hermitian PSD matrices.

    At every batch location, extracts the eigenvector associated with the
    largest (``mode="max"``) or smallest (``mode="min"``, via a shifted
    deflation ``shift * I - G``) eigenvalue of a Hermitian positive
    semi-definite matrix, without ever forming a full eigendecomposition.

    Parameters
    ----------
    G : NDArray
        Stack of Hermitian PSD matrices, e.g. local coil-covariance
        matrices, shape ``(n_coils, n_coils, ...)``.
    n_iter : int, optional
        Number of power iterations. By default 30.
    mode : {"max", "min"}, optional
        Which eigenpair to extract. By default "max".
    seed : int, optional
        Seed for the (shared, across batch locations) random initial vector.
    v0 : NDArray, optional
        Initial vectors, shape ``(n_coils, ...)``. Each vector is normalized;
        zero vectors fall back to the shared random initial vector.

    Returns
    -------
    eigval : NDArray
        The extracted eigenvalue at each batch location, shape ``(...,)``.
    eigvec : NDArray
        The associated unit-norm eigenvector, shape ``(n_coils, ...)``.
    """
    xp = get_array_module(G)
    n_coils = G.shape[0]
    batch_shape = G.shape[2:]
    batch_ones = (1,) * len(batch_shape)

    if mode == "min":
        # Shift by a power-iteration estimate of the largest eigenvalue, so
        # that power iteration on `shift * I - G` converges to G's smallest
        # eigenpair.
        max_eigval, _ = _batched_power_iteration(
            G, n_iter=n_iter, mode="max", seed=seed
        )
        # `max_eigval` is itself a power-iteration estimate and can
        # undershoot the true largest eigenvalue: Add a small safety margin to ensure
        # the shifted operator is PSD.
        shift = max_eigval[None, None, ...] * 1.01 + 1e-6
        op = (
            shift
            * xp.eye(n_coils, dtype=G.dtype).reshape(n_coils, n_coils, *batch_ones)
            - G
        )
    elif mode == "max":
        op = G
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    rng = np.random.default_rng(seed)
    random_v = rng.standard_normal(n_coils) + 1j * rng.standard_normal(n_coils)
    random_v = (random_v / np.linalg.norm(random_v)).astype(G.dtype)
    random_v = xp.broadcast_to(
        xp.asarray(random_v).reshape(n_coils, *batch_ones), (n_coils, *batch_shape)
    )
    if v0 is None:
        v = random_v.copy()
    else:
        v0 = xp.asarray(v0, dtype=G.dtype)
        norm = xp.linalg.norm(v0, axis=0, keepdims=True)
        v = xp.where(norm == 0, random_v, v0 / xp.where(norm == 0, 1, norm))

    for _ in range(n_iter):
        v = xp.einsum("ij...,j...->i...", op, v)
        norm = xp.linalg.norm(v, axis=0, keepdims=True)
        v = v / xp.where(norm == 0, 1, norm)

    eigval = xp.real(xp.sum(xp.conj(v) * xp.einsum("ij...,j...->i...", op, v), axis=0))
    if mode == "min":  # remove the shift introduced.
        eigval = shift[0, 0] - eigval
    return eigval, v


def _subspace_gram_eig(
    kspace,
    target_shape,
    n_coils,
    calib_width,
    kernel_size,
    mask,
    thresh,
    power_iter,
    mode,
    v0=None,
):
    """Exact calibration Gram matrix -> extreme eigenpair pipeline.

    Shared by ESPIRiT (``mode="max"``, signal subspace) and PISCO
    (``mode="min"``, nullspace). Builds the calibration matrix's exact Gram
    matrix C^H C from valid rows, selects its `mode`-appropriate subspace at
    the (normalized) singular-value threshold `thresh` (kept above `thresh`
    for "max"/signal, below for "min"/nullspace), evaluates the local
    coil-covariance matrix
    G(x)/A(x)^H A(x) at every voxel via PISCO's W-matrix FFT trick
    (Eq. 14-16), and extracts its extreme eigenpair via power iteration
    (Sec. IV-E).

    Parameters
    ----------
    kspace : NDArray
        K-space data containing the calibration region, shape
        ``(n_coils, *anything)``.
    target_shape : tuple of int
        Spatial shape to evaluate the Gram matrix on.
    n_coils : int
        Number of coils.
    calib_width : tuple of int
        Calibration region width along each dimension.
    kernel_size : tuple of int
        FIR filter kernel support size along each dimension.
    mask : NDArray of bool, or None
        Kernel support mask, as returned by `_kernel_mask`.
    thresh : float
        Relative singular-value threshold selecting the subspace.
    power_iter : int
        Number of power iterations.
    mode : {"max", "min"}
        Which eigenpair/subspace to extract: "max" for ESPIRiT's signal
        subspace, "min" for PISCO's nullspace.
    v0 : NDArray, optional
        Initial vectors of the power iteration, shape
        ``(n_coils, *target_shape)``. The low-resolution calibration image
        by default: both ESPIRiT's largest and PISCO's smallest eigenvector
        are proportional to the coil sensitivities, which this image
        approximates.

    Returns
    -------
    Smaps : NDArray
        Sensitivity maps, phase-referenced to coil 0, shape
        ``(n_coils, *target_shape)``.
    eig : NDArray
        The extracted extreme eigenvalue map, shape `target_shape`.
    calib : NDArray
        The calibration k-space block used, shape
        ``(n_coils, *calib_width)``.
    """
    xp = get_array_module(kspace)
    calib = _crop_or_pad(kspace, (n_coils, *calib_width))
    logger.debug("subspace_gram_eig: calibration block shape=%s", calib.shape)

    chc_fn = _chc_exact if xp is np else _chc_exact_gpu
    ChC, patch_size = chc_fn(calib, kernel_size, mask)
    logger.debug(
        "subspace_gram_eig: C^H C shape=%s (patch_size=%d)", ChC.shape, patch_size
    )
    eigval, eigvec = xp.linalg.eigh(ChC)
    eigval = xp.sqrt(xp.clip(eigval, 0, None))
    max_eigval = eigval[-1]
    if max_eigval == 0:
        raise ValueError(
            "Calibration region has a zero-norm C^H C matrix (empty or "
            "all-zero calibration k-space): cannot estimate coil "
            "sensitivities. Check the trajectory/k-space data and "
            "`calib_width`."
        )
    eigval /= max_eigval
    U = eigvec[:, eigval > thresh] if mode == "max" else eigvec[:, eigval < thresh]
    logger.debug(
        "subspace_gram_eig: mode=%s thresh=%.4g -> subspace dim R=%d/%d",
        mode,
        thresh,
        U.shape[-1],
        eigvec.shape[-1],
    )

    G = _gram_via_projector(
        U, kernel_size, mask, (n_coils, *target_shape), kspace.dtype
    )
    G *= np.prod(target_shape) / patch_size
    logger.debug("subspace_gram_eig: local Gram matrices computed, shape=%s", G.shape)

    if v0 is None:
        v0 = _low_res_calib_image(calib, target_shape, xp)
    eig, Smaps = _batched_power_iteration(G, n_iter=power_iter, mode=mode, v0=v0)
    Smaps = Smaps * xp.conj(Smaps[0] / xp.abs(Smaps[0]))
    logger.debug(
        "subspace_gram_eig: power iteration done (n_iter=%d), eig range=[%.4g, %.4g]",
        power_iter,
        float(xp.min(eig)),
        float(xp.max(eig)),
    )
    return Smaps, eig, calib


def _decim_and_interpolate(xp, shape, decim, calib_width, compute_fn, kspace, n_coils):
    """Shared low-resolution + interpolation driver for PISCO/ESPIRiT (Sec. IV-D).

    Since sensitivity maps are spatially smooth, G(x)/A(x)^H A(x) and its
    extreme eigenvector are estimated on a grid decimated by `decim` (at
    least as large as the calibration region) and interpolated back to
    `shape` using periodic sinc interpolation (zero-padded FFTs).
    `compute_fn` receives the (possibly decimated) kspace and its spatial
    shape, and must return `(Smaps, eig, calib)` with `Smaps`
    phase-referenced to coil 0 and `calib` the calibration k-space block
    (shape ``(n_coils, *calib_width)``) it used.

    Parameters
    ----------
    xp : module
        Array module (``numpy`` or ``cupy``) to compute with.
    shape : tuple of int
        Target (full-resolution) spatial shape.
    decim : int
        Decimation factor. ``1`` disables decimation/interpolation
        entirely (`compute_fn` is then called directly on `shape`).
    calib_width : tuple of int
        Calibration region width along each dimension; the decimated grid
        is never made smaller than this.
    compute_fn : Callable
        Function estimating `(Smaps, eig, calib)` on a given kspace and its
        spatial shape, optionally using the low-resolution calibration image
        as a warm start.
    kspace : NDArray
        Full-resolution k-space data, shape ``(n_coils, *shape)``.
    n_coils : int
        Number of coils.

    Returns
    -------
    Smaps : NDArray
        The (possibly interpolated) sensitivity maps, shape
        ``(n_coils, *shape)``.
    eig : NDArray
        The (possibly interpolated) extreme eigenvalue map, shape `shape`.
    """
    decim_shape = shape
    if decim > 1:
        decim_shape = tuple(max(sh // decim, cw) for sh, cw in zip(shape, calib_width))
        # Keep `sh - ds` even (same parity) so the centered crop/pad in
        # `_crop_or_pad`/`_fft_interpolate` is exactly symmetric: an odd/even
        # mismatch shifts the crop window by half a sample, breaking the
        # Hermitian symmetry of the zero-padded spectrum on interpolation
        # back to `shape` and causing a hole around the axis center.
        decim_shape = tuple(
            ds + 1 if (sh - ds) % 2 else ds for sh, ds in zip(shape, decim_shape)
        )
        kspace = _crop_or_pad(kspace, (n_coils,) + decim_shape)
        logger.debug(
            "decim_and_interpolate: decim=%d, decimated grid %s -> %s",
            decim,
            shape,
            decim_shape,
        )

    low_res_img = None
    if decim > 1:
        calib = _crop_or_pad(kspace, (n_coils, *calib_width))
        low_res_img = _low_res_calib_image(calib, decim_shape, xp)
    Smaps, eig, calib = compute_fn(kspace, decim_shape, low_res_img)

    if decim > 1:
        num = xp.sum(xp.conj(Smaps) * low_res_img, axis=0)
        den = xp.sum(xp.abs(Smaps) ** 2, axis=0)
        cim = num / xp.where(den == 0, 1, den)
        Smaps = Smaps * xp.exp(1j * xp.angle(cim))

        Smaps = _fft_interpolate(Smaps, shape, xp, window=True, complex_output=True)
        eig = _fft_interpolate(eig, shape, xp, window=True)
        logger.debug(
            "decim_and_interpolate: phase-referenced and interpolated back to %s", shape
        )
    return Smaps, eig


@register_smaps
@with_numpy_cupy
@flat_traj
def espirit(
    traj: NDArray,
    shape: tuple[int, ...],
    kspace_data: NDArray,
    backend: str,
    density: NDArray | None = None,
    max_iter: int = 10,
    calib_width: int | tuple[int, ...] = 24,
    kernel_size: int | tuple[int, ...] = 7,
    kernel_shape: str = "ellipsoid",
    thresh: float = 0.05,
    crop: float = 0.08,
    decim: int = 1,
    power_iter: int = 10,
) -> NDArray:
    """ESPIRIT algorithm on non-Cartesian data.

    ${base_params}
    ${espirit_pisco_params}

    ${returns}

    ${espirit_pisco_ref}
    """
    central_kspace = _nufft_calibration_kspace(
        traj, shape, kspace_data, backend, density, max_iter, calib_width
    )
    return cartesian_espirit(
        central_kspace,
        shape,
        calib_width,
        kernel_size,
        kernel_shape,
        thresh,
        crop,
        decim,
        power_iter,
    )


@_fill_doc(_smap_docs)
@with_numpy_cupy
def cartesian_espirit(
    kspace: ArrayT,
    shape: tuple[int, ...],
    calib_width: int | tuple[int, ...] = 24,
    kernel_size: int | tuple[int, ...] = 7,
    kernel_shape: str = "ellipsoid",
    thresh: float = 0.05,
    crop: float = 0.08,
    decim: int = 1,
    power_iter: int = 10,
) -> ArrayT:
    """ESPIRIT algorithm on Cartesian data.

    Parameters
    ----------
    kspace: NDArray
        The k-space data in Cartesian grid. Shape ``(n_coils, *kspace_shape)``
    shape : tuple
        The shape of the image.
    ${espirit_pisco_params}

    ${returns}

    ${espirit_pisco_ref}
    """
    if isinstance(calib_width, int):
        calib_width = (calib_width,) * (kspace.ndim - 1)
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size,) * (kspace.ndim - 1)

    xp = get_array_module(kspace)
    n_coils = kspace.shape[0]
    mask = _kernel_mask(kernel_size, kernel_shape, xp)

    # Signal subspace of C (Eq. 6): eigenvectors of C^H C kept *above*
    # `thresh`. This is the complement of PISCO's nullspace filters (Sec.
    # III): ESPIRiT's eigenvalue formulation builds A(x)^H A(x) directly
    # from these signal-space kernels and takes its *largest* eigenvector,
    # shown in Eq. (12) to be algebraically equivalent to the
    # nullspace-based approach.
    def compute(kspace, target_shape, low_res_img=None):
        return _subspace_gram_eig(
            kspace,
            target_shape,
            n_coils,
            calib_width,
            kernel_size,
            mask,
            thresh,
            power_iter,
            mode="max",
            v0=low_res_img,
        )

    Smaps, max_eig = _decim_and_interpolate(
        xp, shape, decim, calib_width, compute, kspace, n_coils
    )
    if decim > 1:
        # ESPIRiT maps are unit-norm eigenvectors at every voxel: the
        # (windowed, periodic) interpolation preserves the relative coil
        # pattern but not this norm, which would shade the reconstructions.
        rss = xp.linalg.norm(Smaps, axis=0, keepdims=True)
        Smaps = Smaps / xp.where(rss == 0, 1, rss)
    # `crop` measures the gap to the *ideal* extreme eigenvalue
    # so that the two functions share the same default:
    # x is outside the image support when that gap exceeds `crop`.
    support = 1 - max_eig < crop
    Smaps = Smaps * support
    logger.debug(
        "cartesian_espirit: crop=%.4g -> support covers %d/%d voxels",
        crop,
        int(xp.sum(support)),
        support.size,
    )
    _cleanup_gpu(xp)
    return Smaps


@register_smaps
@with_numpy_cupy
@flat_traj
def pisco(
    traj: NDArray,
    shape: tuple[int, ...],
    kspace_data: NDArray,
    backend: str,
    density: NDArray | None = None,
    max_iter: int = 10,
    calib_width: int | tuple[int, ...] = 24,
    kernel_size: int | tuple[int, ...] = 7,
    kernel_shape: str = "ellipsoid",
    thresh: float = 0.05,
    crop: float = 0.08,
    decim: int = 1,
    power_iter: int = 30,
) -> NDArray:
    """PISCO algorithm on non-Cartesian data.

    ${base_params}
    ${espirit_pisco_params}

    ${returns}

    ${espirit_pisco_ref}
    """
    central_kspace = _nufft_calibration_kspace(
        traj, shape, kspace_data, backend, density, max_iter, calib_width
    )
    return cartesian_pisco(
        central_kspace,
        shape,
        calib_width,
        kernel_size,
        kernel_shape,
        thresh,
        crop,
        decim,
        power_iter,
    )


@_fill_doc(_smap_docs)
@with_numpy_cupy
def cartesian_pisco(
    kspace: ArrayT,
    shape: tuple[int, ...],
    calib_width: int | tuple[int, ...] = 24,
    kernel_size: int | tuple[int, ...] = 7,
    kernel_shape: str = "ellipsoid",
    thresh: float = 0.05,
    crop: float = 0.08,
    decim: int = 1,
    power_iter: int = 30,
) -> ArrayT:
    """PISCO algorithm on Cartesian data.

    Nullspace-based estimation of sensitivity maps: nullspace vectors of a
    k-space calibration matrix are used to build, for every spatial
    location x, a small Gram matrix G(x) whose eigenvector of smallest
    eigenvalue is the coil sensitivity profile at x.

    Parameters
    ----------
    kspace: NDArray
        The k-space data in Cartesian grid. Shape ``(n_coils, *kspace_shape)``
    shape : tuple
        The shape of the image.
    ${espirit_pisco_params}

    ${returns}

    ${espirit_pisco_ref}
    """
    xp = get_array_module(kspace)
    n_coils = kspace.shape[0]
    ndim = kspace.ndim - 1

    if isinstance(calib_width, int):
        calib_width = (calib_width,) * ndim
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size,) * ndim
    # Ellipsoidal FIR filter support Lambda = {n : ||n||_2 <= radius}
    # (Sec. IV-B, Ref. [30]): drops the corners of the rectangular support,
    # negligible effect on the estimated maps but reduces |Lambda| (and
    # hence the cost of Eq. 6/13/15-16).
    mask = _kernel_mask(kernel_size, kernel_shape, xp)

    # Approximate nullspace {h_r}_{r=1..R} of C (Eq. 5): eigenvectors of
    # C^H C kept *below* `thresh`, evaluated into the local Gram matrix
    # G(x) = H(x)^H H(x) (Eq. 14) via PISCO's W-matrix FFT trick
    # (Eq. 15-16). Sensitivity map c(x) at each voxel x = approximate
    # nullspace vector of H(x), i.e. eigenvector of the smallest eigenvalue
    # of G(x) (Eq. 9-11).
    def compute(kspace, target_shape, low_res_img=None):
        Smaps, min_eig, calib = _subspace_gram_eig(
            kspace,
            target_shape,
            n_coils,
            calib_width,
            kernel_size,
            mask,
            thresh,
            power_iter,
            mode="min",
            v0=low_res_img,
        )
        den = xp.sqrt(xp.sum(xp.abs(Smaps) ** 2, axis=0))
        den = xp.where(den == 0, 1, den)
        Smaps = Smaps / den
        return Smaps, min_eig, calib

    Smaps, min_eig = _decim_and_interpolate(
        xp, shape, decim, calib_width, compute, kspace, n_coils
    )
    support = min_eig < crop
    Smaps = Smaps * support
    logger.debug(
        "cartesian_pisco: crop=%.4g -> support covers %d/%d voxels",
        crop,
        int(xp.sum(support)),
        support.size,
    )
    _cleanup_gpu(xp)
    return Smaps


@with_numpy_cupy
def coil_compression(
    kspace_data: ArrayT,
    K: int | float,
    traj: ArrayT | None = None,
    krad_thresh: float | None = None,
) -> tuple[ArrayT, ArrayT]:
    """
    Coil compression using principal component analysis on k-space data.

    Parameters
    ----------
    kspace_data : NDArray
        Multi-coil k-space data. Shape: (n_coils, n_samples).
    K : int or float
        Number of virtual coils to retain (if int), or energy threshold (if
        float between 0 and 1).
    traj : NDArray, optional
        Sampling trajectory. Shape: (n_samples, n_dims).
    krad_thresh : float, optional
        Relative k-space radius (as a fraction of maximum) to use for selecting
        the calibration region for principal component analysis. If None, use
        all k-space samples.

    Returns
    -------
    NDArray
        Coil-compressed data. Shape: (K, n_samples) if K is int, number of
        retained components otherwise.
    NDArray
        The compression matrix. Shape: (K, n_coils).
    """
    xp = get_array_module(kspace_data)

    if krad_thresh is not None and traj is not None:
        traj_rad = xp.sqrt(xp.sum(traj**2, axis=-1))
        center_data = kspace_data[:, traj_rad < krad_thresh * xp.max(traj)]
        logger.debug(
            "coil_compression: using %d/%d samples within krad_thresh=%.4g",
            center_data.shape[-1],
            kspace_data.shape[-1],
            krad_thresh,
        )
    elif krad_thresh is None:
        center_data = kspace_data
    else:
        raise ValueError("traj and krad_thresh must be specified.")

    # Compute the covar matrix of selected data
    cov = center_data @ center_data.T.conj()
    w, v = xp.linalg.eigh(cov)
    # `eigh` returns eigenvectors as columns of `v` (`v[:, i]` <-> `w[i]`)
    si = xp.argsort(w)[::-1]
    w_sorted = w[si]
    v_sorted = v[:, si]
    if isinstance(K, float):
        # retain enough components to reach energy K
        w_cumsum = xp.cumsum(w_sorted)  # from largest to smallest
        total_energy = xp.sum(w_sorted)
        K = int(xp.searchsorted(w_cumsum / total_energy, K, side="left") + 1)
        K = min(K, w_sorted.size)
        logger.debug("coil_compression: energy threshold -> K=%d virtual coils", K)
    # Rows of V are the top-K eigenvectors (Hermitian transpose of the
    # column-eigenvector matrix), so `V @ kspace_data` projects onto them.
    V = v_sorted[:, :K].conj().T  # use top K components
    compress_data = V @ kspace_data
    logger.debug("coil_compression: compressed %d -> %d coils", kspace_data.shape[0], K)
    return compress_data, V
