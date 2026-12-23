"""Field map Module.

This module provides methods to generate dummy B0map as well as estimation of the
bilinearization of the off-resonance model (See :ref:`nufft-orc` for a detailed
explanation).



.. autoregistry:: orc_factorization

"""

from __future__ import annotations

import logging
from collections.abc import Callable
from itertools import combinations_with_replacement
from math import factorial
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from numpy.typing import ArrayLike, NDArray

from mrinufft._array_compat import (
    Array,
    ArrayT,
    get_array_module,
    with_numpy,
    with_numpy_cupy,
)
from mrinufft._utils import MethodRegister

# `mrinufft.operators` imports this module, and `mrinufft.trajectories` imports
# pyproximal, pylops and torch: import it only where it is needed.
if TYPE_CHECKING:
    from mrinufft.trajectories.utils import Acquisition

logger = logging.getLogger(__name__)

#: Extra interpolators kept past the time-bandwidth product when ``L=-1``. The
#: singular values fall exponentially from there: 8 are enough for a B0 map, and the
#: others for the voxels that a strong R2* attenuates during the readout.
_SVD_MARGIN = 12
#: Largest change of ``exp(Delta t)`` caused by binning the field map with
#: ``n_bins=-1``.
_BIN_TOL = 0.05
#: Elements of the ``(n_times, n_bins)`` matrix ``E`` past which ``n_bins=-1``
#: uses coarser bins than ``_BIN_TOL`` requires, to bound memory.
_MAX_E_SIZE = 2**26
#: Relative error of the ``E ~ B @ C`` factorization above which we warn.
_ACCURACY_WARN = 0.05

#######################
# Generate Dummy Data #
#######################


def make_b0map(shape, b0range=(-300, 300), mask=None):
    """
    Make radial B0 map.

    Parameters
    ----------
    shape: tuple[int]
        Matrix size.
    b0range: tuple[float], optional
        Frequency shift range in [Hz]. The default is (-300, 300).
    mask: np.ndarray
        Spatial support of the object. If not provided,
        build a radial mask with radius ``radius=0.3*shape``

    Returns
    -------
    np.ndarray
        B0 map in Hz, values included in ``b0range``, and shape ``shape``
    np.ndarray
        Spatial support binary mask

    """
    ndim = len(shape)
    if ndim == 2:
        radial_mask, fieldmap = _make_disk(shape)
    elif ndim == 3:
        radial_mask, fieldmap = _make_sphere(shape)
    else:
        raise ValueError("shape should be 2D or 3D.")
    if mask is None:
        mask = radial_mask

    # build map
    fieldmap *= mask
    fieldmap = (b0range[1] - b0range[0]) * fieldmap / fieldmap.max() + b0range[0]  # Hz
    fieldmap *= mask

    # remove nan
    fieldmap = np.nan_to_num(fieldmap, neginf=0.0, posinf=0.0)

    return fieldmap.astype(np.float32), mask


def make_t2smap(shape, t2svalue=15.0, mask=None):
    """
    Make homogeneous T2* map.

    Parameters
    ----------
    shape: tuple[int]
        Matrix size.
    t2svalue: float, optional
        Object T2* in ms. The default is 15.0.
    mask: np.ndarray
        Spatial support of the object. If not provided,
        build a radial mask with ``radius = 0.3 * shape``

    Returns
    -------
    np.ndarray
        T2* map of shape ``(*shape)`` in [ms].
    np.ndarray, optional
        Spatial support binary mask.

    """
    ndim = len(shape)
    if ndim == 2:
        radial_mask, fieldmap = _make_disk(shape)
    elif ndim == 3:
        radial_mask, fieldmap = _make_sphere(shape)
    else:
        raise ValueError("shape should be 2D or 3D.")
    if mask is None:
        mask = radial_mask

    # build map
    fieldmap = t2svalue * mask  # ms

    # remove nan
    fieldmap = np.nan_to_num(fieldmap, neginf=0.0, posinf=0.0)

    return fieldmap.astype(np.float32), mask


def _make_disk(shape, frac_radius=0.3):
    """Make circular binary mask."""
    ny, nx = shape
    yy, xx = np.mgrid[:ny, :nx]
    yy, xx = yy - ny // 2, xx - nx // 2
    yy, xx = yy / ny, xx / nx
    rr = (xx**2 + yy**2) ** 0.5
    return rr < frac_radius, rr


def _make_sphere(shape, frac_radius=0.3):
    """Make spherical binary mask."""
    nz, ny, nx = shape
    zz, yy, xx = np.mgrid[:nz, :ny, :nx]
    zz, yy, xx = zz - nz // 2, yy - ny // 2, xx - nx // 2
    zz, yy, xx = zz / nz, yy / ny, xx / nx
    rr = (xx**2 + yy**2 + zz**2) ** 0.5
    return rr < frac_radius, rr


########################################################
# Estimation of Off-Resonance-Correction Interpolators #
########################################################


_field_map_docs = dict(
    base_params=r"""
field_map : NDArray
    The field map (off-resonance map) in rad/s, If complex-valued, the real part
    is interpreted as R2* mapping. If real-valued this is the field
    inhomogeneities in Hz. and will be multiplied by :math:`2j\pi`
readout_time : NDArray
    The vector of time points (in seconds) at which to compute phase evolution.
mask : NDArray
    Binary mask indicating object region for field map/statistics. Only those
    voxels are used to build the histogram, so field-map values outside it are
    clamped to the range spanned by the object.
L : int, optional
    Number of virtual centers or basis functions retained (default is -1,
    automatically estimated from the time-bandwidth product of the readout).
    Too small an ``L`` leaves a large residual phase error, which appears as
    artefacts in the corrected image; a warning is logged when that happens.
n_bins : int or tuple[int, int], optional
    Number of bins used to quantize the field map before the factorization.
    Binning error does not decrease with ``L``: each voxel is represented by its
    bin centre. The default, -1, sets the bin width from the readout so that
    binning changes :math:`e^{\Delta t}` by at most 5% (0.05 rad of phase); a
    warning is logged if memory forces coarser bins.
    An integer is the number of bins along B0, and the R2* bins have the same
    width; a tuple ``(n_r2star, n_b0)`` sets both. Only bins holding a voxel are
    kept, so the cost is bounded by the number of voxels.
lazy: bool, default False
    If True, use a lazy evaluation scheme for the space interpolator C, saving memory.
""",
    returns="""
Returns
-------
B: NDArray
    [nt, L] phase basis matrix in the time domain; nt = len(readout_time).
C: NDArray
    [L, *field_map.shape] spatial interpolators.
E: NDArray
    [nt, n_bins] exponential off-resonance phase matrix at the occupied bins.

See Also
--------
    :ref:`nufft-orc`
""",
)


class OrcMethod(Protocol):
    """Signature shared by the off-resonance factorization methods.

    Returns the temporal and spatial interpolators ``B`` and ``C``, and the
    exponential ``E`` they approximate.
    """

    def __call__(
        self,
        field_map: Array,
        readout_time: Array,
        mask: Array | None,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[Array, Array | _C_lazy, Array]:
        """Factorize the off-resonance exponential."""
        ...


register_orc = MethodRegister[OrcMethod]("orc_factorization", _field_map_docs)
get_orc_factorization = register_orc.make_getter()


@with_numpy_cupy
def get_complex_fieldmap_rad(
    b0_map: ArrayT, r2star_map: ArrayT | None = None
) -> ArrayT:
    r"""Create a complex-valued field-map in rad/s.

    Parameters
    ----------
    b0_map: NDArray
        If complex-valued, returned as is.
        If real valued, it is the off-resonance field map in Hz.
    r2star_map: NDArray, optional
        :math:`R_2^*` mapping, in Hz

    Returns
    -------
    NDArray
        The complex valued field-map in radian, :math:`\Delta=-R_2^* + 2j\pi\Delta f`,
        in [rad/s]. This is used in the inhomogeneity term
        :math:`\exp(\Delta(\boldsymbol{r})t)\exp(2j\pi\boldsymbol{r}\boldsymbol{k}(t))`

    See Also
    --------
    :ref:`nufft-orc`

    """
    xp = get_array_module(b0_map)
    if xp.iscomplexobj(b0_map):
        return b0_map

    field_map = xp.complex64(2j * xp.pi) * b0_map.astype(xp.float32, copy=False)

    if r2star_map is not None:
        # Subtracted, not added: the result is used as ``Delta`` in ``exp(Delta t)``,
        # so a positive (physical) R2* has to give decay. Adding it amplifies the
        # signal along the readout instead, which is worst exactly where T2* is
        # shortest.
        r2star_map = xp.asarray(r2star_map, dtype=xp.float32)
        field_map -= r2star_map

    return field_map


def _resolve_n_bins(
    n_bins: int | tuple[int, int], span: tuple[float, float], t_max: float
) -> tuple[int, int]:
    """Get the number of (R2*, B0) bins covering ``span``, see ``n_bins``."""
    if n_bins == -1:
        n_dims = sum(s > 0 for s in span)
        if n_dims == 0 or t_max == 0:
            return (1, 1)
        # |z - z_k| <= sqrt(n_dims) * width / 2, and exp(z t) is then off by
        # ~|z - z_k| |t| <= _BIN_TOL.
        width = 2 * _BIN_TOL / (np.sqrt(n_dims) * t_max)
        n_r, n_b = (max(1, int(np.ceil(s / width))) for s in span)
        return (n_r, n_b)
    if isinstance(n_bins, int):
        if span[1] == 0:
            return (n_bins, 1)
        return (max(1, int(np.ceil(n_bins * span[0] / span[1]))), n_bins)
    n_r, n_b = (int(n) if s > 0 else 1 for n, s in zip(n_bins, span, strict=True))
    return (n_r, n_b)


def _bin_index(
    z: NDArray,
    lo: tuple[float, float],
    span: tuple[float, float],
    n_bins: tuple[int, int],
) -> NDArray:
    """Flat index of the bin of each value, on a regular grid over ``lo + span``.

    Values outside the grid (e.g. background voxels when the range comes from a
    mask) are clamped onto the edge bins.
    """
    xp = get_array_module(z)
    idx = []
    for v, low, s, n in zip((z.real, z.imag), lo, span, n_bins, strict=True):
        i = xp.floor((v - low) * (n / s)) if s > 0 else xp.zeros(v.shape)
        idx.append(xp.clip(i, 0, n - 1).astype(xp.int64))
    return idx[0] * n_bins[1] + idx[1]


def _create_histogram(
    field_map: NDArray[np.complex64],
    mask: NDArray | None,
    readout_time: NDArray,
    n_bins: int | tuple[int, int] = -1,
) -> tuple[NDArray, NDArray, NDArray, float]:
    r"""
    Quantize the field map on a regular (R2*, B0) grid, keeping occupied bins.

    A voxel at :math:`z` is represented by the centre :math:`z_k` of its bin,
    so :math:`e^{zt}` is off by :math:`|e^{(z-z_k)t} - 1| \approx |z-z_k||t|`
    whatever the factorization: the bin width bounds the pointwise error.

    Parameters
    ----------
    field_map : NDArray
        Complex-valued field map, in rad/s.
    mask : NDArray or None
        Voxels setting the grid range and the bin counts. ``None`` uses the
        whole map.
    readout_time : NDArray
        Time points, in s. Its extent and size set the bins when ``n_bins=-1``.
    n_bins : int or tuple[int, int]
        See the ``n_bins`` parameter of the factorizations.

    Returns
    -------
    counts: NDArray
        Number of masked voxels in each occupied bin, of shape ``(K,)``.
    centers: NDArray
        Complex value at the centre of each occupied bin, of shape ``(K,)``.
    inverse: NDArray
        Index in ``centers`` of the bin of each voxel of the raveled field map.
        Bins holding only unmasked voxels are kept, with a count of 0.
    max_err: float
        Bound on :math:`|e^{(z-z_k)t} - 1|` over the readout for masked voxels.
    """
    xp = get_array_module(field_map)
    z = field_map.ravel()
    zm = z if mask is None else field_map[mask].ravel()
    lo = (float(xp.min(zm.real)), float(xp.min(zm.imag)))
    span = (float(xp.max(zm.real)) - lo[0], float(xp.max(zm.imag)) - lo[1])
    t_max = float(xp.abs(readout_time).max())

    auto = n_bins == -1
    bins = _resolve_n_bins(n_bins, span, t_max)
    uniq, inverse = xp.unique(_bin_index(z, lo, span, bins), return_inverse=True)
    max_bins = max(1, _MAX_E_SIZE // readout_time.size)
    while auto and uniq.size > max_bins:
        # Exact if all bins of the grid are occupied, too little otherwise: loop.
        scale = (max_bins / uniq.size) ** (1 / sum(n > 1 for n in bins))
        bins = (max(1, int(bins[0] * scale)), max(1, int(bins[1] * scale)))
        uniq, inverse = xp.unique(_bin_index(z, lo, span, bins), return_inverse=True)
    inverse = inverse.ravel()

    width = (span[0] / bins[0], span[1] / bins[1])
    ir, ii = xp.divmod(uniq, bins[1])
    centers = (lo[0] + (ir + 0.5) * width[0]) + 1j * (lo[1] + (ii + 0.5) * width[1])
    counts = xp.bincount(
        inverse if mask is None else inverse[mask.ravel().astype(bool)],
        minlength=uniq.size,
    )
    max_err = 0.5 * float(np.hypot(*width)) * t_max

    # The auto bins sit at _BIN_TOL, up to rounding.
    if max_err > _BIN_TOL + 1e-6:
        logger.warning(
            "off-resonance: binning the field map on %d x %d (R2* x B0) bins "
            "changes exp(Delta t) by up to %.1f%%; pass a larger n_bins to reduce "
            "it, at the cost of memory.",
            *bins,
            100 * max_err,
        )
    logger.debug(
        "off-resonance: %d x %d bins, %d occupied, binning error <= %.2f%%",
        *bins,
        uniq.size,
        100 * max_err,
    )
    return counts, centers.astype(xp.complex64), inverse, max_err


class _C_lazy:
    """A lazy version of the C interpolator.

    Instead of storing C as a ``(L, Nx, Ny, Nz)`` array, we store its value on
    the K occupied bins, of shape ``(L, K)``, and the bin of each voxel.

    When accessing the L-th interpolator, the full ``(Nx, Ny, Nz)`` associated array is
    generated.


    Parameters
    ----------
    C_small: NDArray of shape (L, K)
    inverse: NDArray mapping each (raveled) voxel to its bin
    img_shape: shape of the field map

    Methods
    -------
    __getitem__
        Return the l-th interpolator, with the same shape as field-map.
    """

    def __init__(
        self,
        C_small: NDArray[np.complex64],
        inverse: NDArray,
        img_shape: tuple[int, ...],
    ):
        self.C_small = C_small
        self.inverse = inverse
        self.img_shape = img_shape

    def __len__(self) -> int:
        """Get number of interpolators."""
        return len(self.C_small)

    @property
    def shape(self):
        """Overall shape of the lazy array."""
        return (len(self), *self.img_shape)

    def __getitem__(self, i: int) -> NDArray:
        """Return the original array, with proper space indexing."""
        return self.C_small[i][self.inverse].reshape(self.img_shape)


def _full_C(
    C_small: NDArray,
    inverse: NDArray,
    img_shape: tuple[int, ...],
    lazy: bool = False,
):
    """
    Generate a full spatial interpolator C from its value on the bins.

    If `lazy=True` uses an array like structure (C_lazy) to generate the
    interpolators on the fly.

    Parameters
    ----------
    C_small: NDArray
        C at the occupied bins, of shape ``(L, K)``.
    inverse: NDArray
        Bin of each voxel, as returned by `_create_histogram`.
    img_shape: tuple[int, ...]
        Shape of the field map.
    lazy: bool, default False
        If True, returns a lazy version of the C matrix.

    Returns
    -------
    NDArray if lazy = False

    C_Lazy if lazy = True
    """
    if lazy:
        return _C_lazy(C_small, inverse, img_shape)
    xp = get_array_module(C_small)
    return xp.ascontiguousarray(C_small[:, inverse].reshape(-1, *img_shape))


def _time_bandwidth(w_k: NDArray, readout_time: NDArray) -> float:
    r"""Time-bandwidth product of the off-resonance phase term over the readout.

    :math:`\Delta\omega \Delta t / 2\pi` is the number of full phase cycles that
    the most and least off-resonant voxels drift apart during the readout, and
    hence sets how many interpolators are needed to represent
    :math:`e^{\omega t}`.

    ``readout_time`` is usually referenced to the echo, so it spans negative
    *and* positive values: only its extent matters here, never its maximum.
    """
    xp = get_array_module(readout_time)
    dw = float(np.hypot(float(xp.ptp(w_k.real)), float(xp.ptp(w_k.imag))))
    dt = float(xp.max(readout_time) - xp.min(readout_time))
    return dw * dt / (2 * np.pi)


def _check_accuracy(
    name: str, B: NDArray, C_small: NDArray, E: NDArray, h_k: NDArray, suggested_L: int
) -> float:
    """Log the achieved accuracy of the ``E ~ B @ C`` factorization."""
    xp = get_array_module(E)
    weights = xp.sqrt(h_k)
    ref = float(xp.linalg.norm(weights * E))
    if ref == 0:
        return 0.0
    err = float(xp.linalg.norm(weights * (E - B @ C_small))) / ref
    L = B.shape[1]
    if err > _ACCURACY_WARN:
        logger.warning(
            "off-resonance '%s': L=%d -> %.1f%% approx error, "
            "Recommended value: L>=%d readout time.",
            name,
            L,
            100 * err,
            max(suggested_L, L + 1),
        )
    else:
        logger.debug(
            "off-resonance '%s': L=%d, phase approximated to %.2f%%",
            name,
            L,
            100 * err,
        )
    return err


def _get_svds(
    xp, partial_svd
) -> Callable[[NDArray, int], tuple[NDArray, NDArray, NDArray]]:
    # The partial SVD of cupy breaks down if L exceeds the numerical rank, which the
    # default L does: it returns arbitrary vectors instead of the leading ones.
    if partial_svd and xp.__name__ != "cupy":
        from scipy.sparse.linalg import svds
    else:

        def svds(x, n):
            u, s, v = xp.linalg.svd(x, compute_uv=True, full_matrices=False)
            return u[:, :n], s[:n], v[:n, :]

    return svds


@register_orc("svd")
@with_numpy_cupy
def compute_svd_coefficients(
    field_map: NDArray,
    readout_time: NDArray,
    mask: NDArray,
    L: int = -1,
    n_bins: int | tuple[int, int] = -1,
    lazy: bool = False,
    partial_svd: bool = True,
):
    r"""
    Compute off-resonance correction coefficients using an SVD.

    Solves :math:`\arg\min_{B,C} = \|E - BC \|_{F}^2`

    In practise it utilizes truncated SVD to extract L leading singular vectors from
    the weighted exponentiated phase matrix sampled at field map histogram centers.


    Parameters
    ----------
    ${base_params}
    partial_svd: bool, default True
        If True, only compute the L components required for the estimation, not
        the full SVD. On GPU the full SVD is always computed.

    ${returns}

    References
    ----------
    Sutton BP, Noll DC, Fessler JA. Fast, iterative image reconstruction for MRI
    in the presence of field inhomogeneities. IEEE Trans Med Imaging. 2003
    Feb;22(2):178-88. doi: 10.1109/tmi.2002.808360. PMID: 12715994.
    """
    field_map = get_complex_fieldmap_rad(field_map)
    xp = get_array_module(field_map)
    # Format the input and apply the weight option
    h_k, w_k, idx, _ = _create_histogram(field_map, mask, readout_time, n_bins)
    # Compute B with a Singular Value Decomposition
    E = xp.exp(xp.outer(readout_time, w_k))
    Ew = xp.sqrt(h_k) * E
    # The rank of E is about its time-bandwidth product P. For a small P, it is
    # reached before the margin.
    P = _time_bandwidth(w_k, readout_time)
    auto_L = int(np.ceil(min(P * np.pi**2 + 2, P + _SVD_MARGIN)))
    if L == -1:
        L = auto_L
    L = min(L, min(Ew.shape))
    # A partial SVD needs L < min(Ew.shape), which few occupied bins can break.
    svds = _get_svds(xp, partial_svd and L < min(Ew.shape))
    B, S, D = svds(Ew, L)
    # Compute C with a Least Square interpolation
    # (Redundant with C=DV from E=BSD using L singular values
    # but more robust to histogram with 0 weights.
    C, _, _, _ = xp.linalg.lstsq(B, E, rcond=None)
    _check_accuracy("svd", B, C, E, h_k, auto_L)
    C = _full_C(C, idx, field_map.shape, lazy)
    return B, C, E


@register_orc("mti")
@with_numpy_cupy
def compute_mti_coefficients(
    field_map: NDArray,
    readout_time: NDArray,
    mask: NDArray,
    L: int = -1,
    n_bins: int | tuple[int, int] = -1,
    lazy: bool = False,
):
    """
    Compute off-resonance correction coefficients using Mixed Time interpolator (MTI).

    Parameters
    ----------
    ${base_params}

    ${returns}

    References
    ----------
    D. C. Noll, C. H. Meyer, J. M. Pauly, D. G. Nishimura and A. Macovski, "A
    homogeneity correction method for magnetic resonance imaging with
    time-varying gradients," in IEEE Transactions on Medical Imaging, vol. 10,
    no. 4, pp. 629-637, Dec. 1991, doi: 10.1109/42.108599
    """
    field_map = get_complex_fieldmap_rad(field_map)
    xp = get_array_module(field_map)
    # Format the input and apply the weight option
    h_k, w_k, idx, _ = _create_histogram(field_map, mask, readout_time, n_bins)

    # from Douglas Noll PhD Thesis: the time segments must be spaced finely
    # enough compared to the fastest phase evolution over the readout.
    auto_L = max(1, int(np.ceil(4 * _time_bandwidth(w_k, readout_time))))
    if L == -1:
        L = auto_L

    t_l = xp.linspace(xp.min(readout_time), xp.max(readout_time), L, dtype=xp.float32)

    # Compute C as a phase shift
    C = xp.exp(xp.outer(t_l, w_k))
    E = xp.exp(xp.outer(readout_time, w_k))
    Ch = xp.sqrt(h_k) * C
    Eh = xp.sqrt(h_k) * E

    # Compute B with a Least Square interpolation
    B, _, _, _ = xp.linalg.lstsq(Ch.T, Eh.T, rcond=None)

    _check_accuracy("mti", B.T, C, E, h_k, auto_L)
    C = _full_C(C, idx, field_map.shape, lazy)
    return B.T, C, E


@with_numpy
def _compute_gram_segments(
    field_map: NDArray,
    readout_time: NDArray,
    mask: NDArray | None = None,
    tol: float = 1e-4,
) -> tuple[NDArray, NDArray]:
    r"""Time segmentation of the off-resonance term of the Gram operator.

    Approximate the term of every pair of voxels with real interpolators :math:`b`:

    .. math::

        e^{(\bar z_j + z_k) t} \approx \sum_{l=1}^L b_l(t) e^{(\bar z_j + z_k) t_l}

    so that the Gram operator is a sum of :math:`L` Toeplitz operators [1]_, whereas
    the interpolators of the forward operator require :math:`L^2` of them.

    The least squares fit over the pairs does not need their (autocorrelated)
    histogram: with :math:`h` the histogram of the field map, the inner product of
    the terms at the times :math:`s` and :math:`t` is
    :math:`|\sum_k h_k e^{z_k s + \bar z_k t}|^2`. The times :math:`t_l` are the
    Chebyshev nodes of the readout: with uniform ones the fit is ill-conditioned.

    Parameters
    ----------
    field_map : NDArray
        Complex-valued field map, in rad/s.
    readout_time : NDArray
        Time points of shape ``(Nt,)``, in s.
    mask : NDArray, optional
        Voxels taken into account in the fit.
    tol : float, default 1e-4
        Largest relative RMS error over the pairs of voxels, at any time. It sets the
        number of segments :math:`L`.

    Returns
    -------
    times: NDArray
        The times :math:`t_l`, of shape ``(L,)``.
    interpolators: NDArray
        The interpolators :math:`b_l(t)`, of shape ``(L, Nt)``.

    References
    ----------
    .. [1] Fessler JA, Lee S, Olafsson VT, Shi HR, Noll DC. Toeplitz-based iterative
       image reconstruction for MRI with correction for magnetic field inhomogeneity.
       IEEE Trans Signal Process. 2005;53(9):3393-3402. doi: 10.1109/TSP.2005.853152
    """
    counts, z, _, _ = _create_histogram(field_map, mask, readout_time)
    z = z[counts > 0].astype(np.complex128)
    h = counts[counts > 0] / counts.sum()
    t = readout_time.astype(np.float64)
    center, radius = (t.max() + t.min()) / 2, (t.max() - t.min()) / 2

    def exponentials(times):
        return np.exp(np.outer(times, z))

    def get_segments(L):
        return center + radius * np.cos(np.pi * (np.arange(L) + 0.5) / L)

    def fit(E, segments):
        Es = exponentials(segments)
        gram = np.abs((Es * h) @ Es.conj().T) ** 2
        rhs = np.abs((Es * h) @ E.conj().T) ** 2
        b = np.linalg.pinv(gram, rcond=1e-12, hermitian=True) @ rhs
        energy = (np.abs(E) ** 2 @ h) ** 2
        residual = energy - 2 * np.sum(b * rhs, 0) + np.sum(b * (gram @ b), 0)
        return b, np.sqrt(np.max(np.clip(residual, 0, None) / energy))

    # Twice the time-bandwidth product of the field map, for the difference of 2 voxels.
    bandwidth = 2 * _time_bandwidth(z, t)
    max_L = 2 * int(np.ceil(bandwidth)) + 30
    # The number of segments is selected on fewer times than the readout has.
    E = exponentials(center + radius * np.linspace(-1, 1, 8 * max_L))
    too_low, L = 0, max_L
    _, err = fit(E, get_segments(L))
    while err < tol and L - too_low > 1:
        middle = (too_low + L) // 2
        _, middle_err = fit(E, get_segments(middle))
        if middle_err < tol:
            L, err = middle, middle_err
        else:
            too_low = middle
    if err >= tol:
        logger.warning(
            "off-resonance: the Gram operator is approximated up to %.1e with %d "
            "segments, instead of %.1e.",
            err,
            L,
            tol,
        )
    logger.debug("off-resonance: Gram operator with %d segments, error %.1e", L, err)
    # By chunks, to bound the memory of the exponentials.
    n_chunks = 1 + t.size * z.size // _MAX_E_SIZE
    segments = get_segments(L)
    chunks = np.array_split(t, n_chunks)
    b = [fit(exponentials(chunk), segments)[0] for chunk in chunks]
    return segments, np.concatenate(b, axis=1)


@with_numpy
def _get_cluster_centers(hist_locs: NDArray, counts: NDArray, L: int) -> NDArray:
    """Quantized the fine histogram to L interpolators."""
    try:
        from sklearn.cluster import KMeans
    except ImportError as err:
        raise ImportError(
            "The scikit-learn module is not available. Please install "
            "it along with the [extra] dependencies "
            "or using `pip install scikit-learn`."
        ) from err
    return (
        KMeans(n_clusters=L)
        .fit(hist_locs.view(np.float32).reshape(-1, 2), sample_weight=counts)
        .cluster_centers_.view(np.complex64)
    )


@register_orc("mfi")
@with_numpy_cupy
def compute_mfi_coefficients(
    field_map: NDArray,
    readout_time: NDArray,
    mask: NDArray,
    L: int = 9,
    n_bins: int | tuple[int, int] = -1,
    lazy: bool = True,
):
    """
    Compute off-resonance correction coefficients using Mixed-Frequency-Interpolator.

    Parameters
    ----------
    ${base_params}

    ${returns}

    References
    ----------
    Man, L.-C., Pauly, J.M. and Macovski, A. (1997), Multifrequency
    interpolation for fast off-resonance correction. Magn. Reson. Med., 37:
    785-792. https://doi.org/10.1002/mrm.1910370523

    """
    # Format the input and apply the weight option

    field_map = get_complex_fieldmap_rad(field_map)
    xp = get_array_module(field_map)
    # Format the input and apply the weight option
    h_k, w_k, idx, _ = _create_histogram(field_map, mask, readout_time, n_bins)

    # From Doug Noll PhD Thesis
    auto_L = max(1, int(np.ceil(8 * _time_bandwidth(w_k, readout_time))))
    if L == -1:
        L = auto_L
    w_l = _get_cluster_centers(w_k, h_k, min(L, w_k.size))
    # Compute B as a phase shift

    B = xp.exp(xp.outer(readout_time, w_l))
    E = xp.exp(xp.outer(readout_time, w_k))

    # Compute C with a Least Square interpolation
    C, _, _, _ = xp.linalg.lstsq(B, E, rcond=None)
    _check_accuracy("mfi", B, C, E, h_k, auto_L)
    C = _full_C(C, idx, field_map.shape, lazy)
    return B, C, E


############################
# Higher-order GIRF fields #
############################


def _taylor_terms(n_vars: int, order: int) -> list[tuple[int, ...]]:
    """Multi-indices of the monomials of a Taylor expansion up to ``order``."""
    return [
        term
        for n in range(order + 1)
        for term in combinations_with_replacement(range(n_vars), n)
    ]


def _taylor_time(coefs: NDArray, terms: list[tuple[int, ...]]) -> NDArray:
    """Time factors ``(-i)^n c^a / a!`` of the Taylor series of ``exp(-i c.P)``."""
    columns = []
    for term in terms:
        counts = np.bincount(term, minlength=coefs.shape[1])
        weight = (-1j) ** len(term) / np.prod([factorial(n) for n in counts])
        columns.append(weight * np.prod(coefs[:, list(term)], axis=1))
    return np.stack(columns, axis=1)


def _taylor_space(basis: NDArray, terms: list[tuple[int, ...]]) -> NDArray:
    """Space factors ``P^a`` of the Taylor series of ``exp(-i c.P)``."""
    return np.stack([np.prod(basis[:, list(term)], axis=1) for term in terms])


def _compression(
    time: NDArray, space: NDArray, L: int, tol: float
) -> tuple[NDArray, NDArray]:
    """Weights ``(W_t, W_s)`` making ``time @ W_t, W_s @ space`` the best rank L."""
    # The factors span orders of magnitude: balance them before the SVDs.
    norm_t, norm_s = np.linalg.norm(time, axis=0), np.linalg.norm(space, axis=1)
    valid = (norm_t > 0) & (norm_s > 0)
    scale = np.ones(len(valid))
    scale[valid] = np.sqrt(norm_s[valid] / norm_t[valid])
    time = np.where(valid, time * scale, 0)
    space = np.where(valid[:, None], space / scale[:, None], 0)

    u_t, s_t, vh_t = np.linalg.svd(time, full_matrices=False)
    u_s, s_s, vh_s = np.linalg.svd(space, full_matrices=False)
    keep_t, keep_s = s_t > 1e-12 * s_t[0], s_s > 1e-12 * s_s[0]
    u_s, s_s, vh_t, s_t = u_s[:, keep_s], s_s[keep_s], vh_t[keep_t], s_t[keep_t]
    u, s, vh = np.linalg.svd((s_t[:, None] * vh_t) @ (u_s * s_s))
    if L == -1:
        tail = np.sqrt(np.cumsum((s**2)[::-1])[::-1] / np.sum(s**2))
        L = max(1, int(np.argmax(np.append(tail, 0.0) <= tol)))
    L = min(L, len(s))
    weight_t = scale[:, None] * (vh_t.conj().T / s_t) @ (u[:, :L] * s[:L])
    weight_s = (vh[:L] @ (u_s.conj().T / s_s[:, None])) / scale
    return weight_t, weight_s


def compute_girf_interpolators(
    fields: NDArray,
    acq: Acquisition,
    L: int = -1,
    order: int = -1,
    tol: float = 1e-3,
    mask: NDArray | None = None,
    interpolators: tuple[NDArray, NDArray] | None = None,
    n_fit: int = 20000,
    skip: int = 0,
) -> tuple[NDArray, NDArray]:
    r"""Factorize the higher-order terms of a GIRF prediction.

    Computes ``B`` and ``C`` such that, for the samples :math:`m` and the
    voxels :math:`n` of the image,

    .. math::

        \sum_\ell B_{m\ell} C_{\ell n} \approx
        e^{-\imath \sum_{j \geq 4} \phi_j(t_m) P_j(\boldsymbol{u}_n)},
        \quad \text{with} \quad
        \phi_j(t) = 2\pi\gamma \int_0^t b_j(\tau)\, d\tau

    the phases accrued by the fields :math:`b_j` since the start of the
    waveforms, to be used as interpolators of
    :class:`~mrinufft.operators.off_resonance.MRIFourierCorrected`. The
    exponential is expanded in Taylor series, whose terms are products of
    spherical harmonics in closed form, then compressed to rank ``L``. See
    :ref:`girf-factorization`.

    Parameters
    ----------
    fields : NDArray
        Deviations of the field terms from
        :func:`mrinufft.trajectories.apply_girf`, in T/m^l, at the gradient
        raster: shape ``(n_shots, n_samples - 1, n_terms)``, between the
        ``n_samples`` samples of the trajectory.
    acq : Acquisition
        Acquisition configuration, providing the image grid, the gyromagnetic
        ratio and the raster time.
    L : int, optional
        Rank of the factorization. If -1 (default), the smallest reaching
        ``tol``.
    order : int, optional
        Order of the Taylor series, whose error is at most
        ``max|phi|^(order + 1) / (order + 1)!`` for a phase ``phi``. If -1
        (default), the smallest for which this bound reaches ``tol``.
    tol : float, optional
        Relative error, in Frobenius norm, targeted when ``L = -1``. The default
        is 1e-3.
    mask : NDArray, optional
        Voxels on which the factorization is fitted, with the shape of the
        image. By default, all of them.
    interpolators : tuple[NDArray, NDArray], optional
        Factorization ``(B, C)`` to multiply with, e.g. that of the static
        off-resonance from :func:`get_orc_factorization`. ``B`` has a shape
        ``(n_samples - skip, L0)`` or ``(n_shots * (n_samples - skip), L0)``,
        and ``C`` a shape ``(L0, *acq.img_size)``.
    n_fit : int, optional
        Number of samples and of voxels drawn to fit the compression. The
        default is 20000.
    skip : int, optional
        Number of samples of the trajectory before the ADC, e.g. during the
        pre-phasers (``start_skip_samples`` of :func:`mrinufft.io.read_gradients`).
        The phases are accrued from the start of ``fields``, and ``B`` covers
        the samples from ``skip`` on. The default is 0.

    Returns
    -------
    B : NDArray
        Temporal interpolators, with shape ``(n_shots * (n_samples - skip), L)``.
    C : NDArray
        Spatial interpolators, with shape ``(L, *acq.img_size)``.

    Raises
    ------
    ValueError
        If ``skip`` is out of range, or if ``interpolators`` does not match the
        samples.
    """
    from mrinufft.trajectories.girf import spherical_harmonics

    fields = np.asarray(fields, dtype=float)
    n_shots, n_terms = fields.shape[0], fields.shape[2]
    if not 0 <= skip <= fields.shape[1]:
        raise ValueError("`skip` must be in [0, n_samples).")
    n_samples = fields.shape[1] + 1 - skip
    n_total = n_shots * n_samples
    phase = 2 * np.pi * acq.gamma * acq.raster_time * np.cumsum(fields[..., 4:], axis=1)
    phase = np.pad(phase, ((0, 0), (1, 0), (0, 0)))[:, skip:]
    coefs = phase.reshape(n_total, -1)
    shape = tuple(int(n) for n in acq.img_size)
    grid = np.indices(shape).reshape(len(shape), -1).T
    positions = (grid - np.asarray(shape) // 2) * np.asarray(acq.res)

    rng = np.random.default_rng(0)
    voxels = np.arange(len(positions)) if mask is None else np.flatnonzero(mask)
    fit_t = np.sort(rng.choice(n_total, min(n_total, n_fit), replace=False))
    fit_s = np.sort(rng.choice(voxels, min(len(voxels), n_fit), replace=False))
    if order == -1:
        basis = spherical_harmonics(positions[fit_s[:2000]], n_terms)[:, 4:]
        phase_max = 1.2 * np.abs(coefs[fit_t[:2000]] @ basis.T).max(initial=0)
        order = 1
        while phase_max ** (order + 1) / factorial(order + 1) > tol and order < 8:
            order += 1
    terms = _taylor_terms(coefs.shape[1], order)

    prior = None
    if interpolators is not None:
        prior = [np.asarray(x) for x in interpolators]
        prior[1] = prior[1].reshape(len(prior[1]), -1)
        if len(prior[0]) not in (n_samples, n_total):
            raise ValueError(
                "`interpolators` B must have a row per sample from `skip` on, "
                "for one shot or for all of them."
            )

    def series_time(index):
        return _taylor_time(coefs[index], terms)

    def series_space(index):
        basis = spherical_harmonics(positions[index], n_terms)[:, 4:]
        return _taylor_space(basis, terms)

    # The series is compressed alone first, so that its product with a prior
    # factorization stays small.
    stage_tol = tol if prior is None else tol / 2
    series_t, series_s = _compression(
        series_time(fit_t), series_space(fit_s), -1 if prior else L, stage_tol
    )

    def time_factors(index):
        factors = series_time(index) @ series_t
        if prior is not None:
            factors = prior[0][index % len(prior[0]), :, None] * factors[:, None]
        return factors.reshape(len(index), -1)

    def space_factors(index):
        factors = series_s @ series_space(index)
        if prior is not None:
            factors = prior[1][:, None, index] * factors[None]
        return factors.reshape(-1, len(index))

    if prior is None:
        weight_t = weight_s = np.eye(series_t.shape[1])
    else:
        weight_t, weight_s = _compression(
            time_factors(fit_t), space_factors(fit_s), L, stage_tol
        )

    chunk = max(1, 2**22 // max(len(terms), len(weight_t)))
    B = np.concatenate(
        [
            time_factors(index) @ weight_t
            for index in np.array_split(np.arange(n_total), -(-n_total // chunk))
        ]
    )
    C = np.concatenate(
        [
            weight_s @ space_factors(index)
            for index in np.array_split(
                np.arange(len(positions)), -(-len(positions) // chunk)
            )
        ],
        axis=1,
    )
    return B.astype(np.complex64), C.reshape(-1, *shape).astype(np.complex64)
