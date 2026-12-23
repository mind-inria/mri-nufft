"""Toeplitz approximation of the Auto-adjoint operator for NUFFT."""

import os
from functools import cached_property, partial, reduce
from itertools import combinations_with_replacement, product
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from mrinufft._array_compat import (
    Array,
    auto_cast,
    with_numpy_cupy,
    get_array_module,
    is_cuda_array,
    is_host_array,
    CUPY_AVAILABLE,
    _to_numpy_cupy,
)
from mrinufft._utils import proper_trajectory

from mrinufft.operators.base import FourierOperatorBase

if CUPY_AVAILABLE:
    import cupy as cp
    from mrinufft.operators.gpu_utils import (
        _coil_combine_kernel,
        _hermitian_product_kernel,
        _toeplitz_accumulate_kernel,
        _toeplitz_modulate_kernel,
    )

# Number of voxels above which the 3D Gram operator splits the zero-padded FFT.
# Below, the padded image fits in the cache of the GPU and a single FFT is faster.
_MIN_SIZE_SPLIT_FFT = 2**19


def _n_threads() -> int:
    """Return the number of threads of the NUFFT libraries, for the FFTs on the CPU."""
    n_threads = os.environ.get("OMP_NUM_THREADS", "").split(",")[0]
    if n_threads.isdigit():
        return max(int(n_threads), 1)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _get_fftns(xp):
    if xp.__name__ == "numpy":
        import scipy.fft

        # SciPy uses a single thread by default.
        workers = _n_threads()
        fftn = partial(scipy.fft.fftn, workers=workers)
        ifftn = partial(scipy.fft.ifftn, workers=workers)
        irfftn = partial(scipy.fft.irfftn, workers=workers)
    elif xp.__name__ == "cupy":
        from cupyx.scipy.fft import fftn, ifftn, irfftn
    else:  # fallback for torch and others
        fftn = xp.fft.fftn
        ifftn = xp.fft.ifftn
        irfftn = xp.fft.irfftn
    return fftn, ifftn, irfftn


def compute_toeplitz_kernel(
    nufft: FourierOperatorBase, weights: NDArray | None = None
) -> NDArray:
    """
    Compute the Toeplitz kernel for the NUFFT operator.

    Parameters
    ----------
    nufft : FourierOperatorBase
        The NUFFT operator instance.
    weights : NDArray | None, optional
        Weights to apply during the adjoint operation. If None, uses the
        density compensation from the NUFFT operator if available, otherwise
        uses uniform weights. Default is None.

    Returns
    -------
    NDArray
        The computed Toeplitz kernel in the frequency domain.

    See Also
    --------
    apply_toeplitz_kernel: Apply the Toeplitz kernel to an image.
    """
    xp = get_array_module(nufft.samples)
    _, _, irfftn = _get_fftns(xp)
    if weights is None:
        weights = nufft.density
    if weights is None:
        weights = xp.ones(nufft.n_samples, dtype=nufft.cpx_dtype)

    weights = weights.astype(dtype=nufft.cpx_dtype, copy=False)

    # The density is already in the weights, and some ``_adj_op`` would apply it again.
    # Not through the setter, as it is the same density that is set back.
    density, nufft._density = nufft._density, None
    try:
        with nufft._single_transform():
            if nufft.ndim == 2:
                kernel = _compute_toep_2d(nufft, weights)
            elif nufft.ndim == 3:
                kernel = _compute_toep_3d(nufft, weights)
            else:
                raise ValueError(
                    f"Toeplitz kernel calculation not implemented for ndim={nufft.ndim}"
                )
    finally:
        nufft._density = density

    # A numpy scalar would promote the kernel to double precision.
    scale = 1 / float(nufft.norm_factor)

    # T = A^H W A is Hermitian for real weights, so its circulant spectrum (the
    # frequency-domain kernel) is real. `kernel` only holds the non-redundant
    # half of the last axis (see `_compute_toep_2d`/`_compute_toep_3d`);
    # irfftn reconstructs the full real spectrum from it directly, giving a
    # contiguous real array.
    full_shape = tuple(2 * s for s in nufft.shape)
    return irfftn(xp.conj(kernel) * scale, s=full_shape, norm="ortho")


@with_numpy_cupy
def _modulated_weights(
    weights: NDArray, omega: NDArray, shifts: tuple[int, ...], cpx_dtype
) -> NDArray:
    """Fourier-shift the adjoint's lag window by ``shifts`` pixels.

    Modulating the weights by ``exp(i * omega . shifts)`` slides the ``N``-wide
    window of lags produced by a single ``_adj_op`` onto the ``[N/2, N)`` outer
    lags, so the full ``2N-1`` support of the Toeplitz kernel is recovered at
    ``N``-resolution (no extra memory versus a plain adjoint).
    """
    xp = get_array_module(weights)
    shift_vec = xp.asarray(shifts, dtype=omega.dtype)
    phase = xp.exp(1j * (omega @ shift_vec))
    return (weights * phase).astype(cpx_dtype, copy=False)


def _check_even_shape(shape: tuple[int, ...]) -> None:
    if any(s % 2 for s in shape):
        raise ValueError(
            f"Toeplitz kernel computation only supports even grid sizes, got {shape}."
        )


def _compute_toep_2d(nufft: FourierOperatorBase, weights: NDArray) -> NDArray:
    """Compute the (2N0, N1+1) half-kernel (last axis truncated for irfftn).

    Only the y in [0, N1] half of the kernel's last axis is kept:
    `compute_toeplitz_kernel` feeds it to `irfftn`, which reconstructs the
    redundant other half itself.
    The outer-lag adjoint (-h1 shift) is still required in full -- it feeds the
    Hermitian-symmetry reconstruction of the negative-x half below -- but its
    result is never stored past this function, so the full (2N0, 2N1) array is
    never materialized.
    """
    (samples, weights), _ = _to_numpy_cupy((nufft.samples, weights))
    samples: NDArray
    xp = get_array_module(samples)
    _check_even_shape(nufft.shape)
    N0, N1 = nufft.shape
    h0, h1 = N0 // 2, N1 // 2
    omega = proper_trajectory(samples, normalize="pi")

    kernel = xp.zeros((2 * N0, N1 + 1), dtype=nufft.cpx_dtype)
    tmp = xp.empty(nufft.shape, dtype=nufft.cpx_dtype)

    # inner y-lags: stored directly, row/col index N is the circulant
    # "don't-care" slot (never touched by the zero-padded apply), so we skip it.
    nufft._adj_op(_modulated_weights(weights, omega, (h0, h1), nufft.cpx_dtype), tmp)
    kernel[:N0, :N1] = tmp
    A = kernel[:N0, :N1]

    # outer y-lags: only used below (via Hermitian symmetry) to fill the
    # negative-x half of the kept columns, so it never gets written to `kernel`.
    nufft._adj_op(_modulated_weights(weights, omega, (h0, -h1), nufft.cpx_dtype), tmp)
    B = tmp

    # negative-x half by Hermitian symmetry (c[-i,-j] = conj(c[i,j]) for real
    # weights), restricted to the y in [0, N1] columns kept here.
    r = slice(N0 - 1, 0, -1)
    kernel[N0 + 1 :, 0] = xp.conj(A[r, 0])
    kernel[N0 + 1 :, 1:N1] = xp.conj(B[r, N1 - 1 : 0 : -1])
    return kernel


def _compute_toep_3d(nufft: FourierOperatorBase, weights: NDArray) -> NDArray:
    """Compute the (2N0, 2N1, N2+1) half-kernel (last axis truncated for irfftn).

    Only the z in [0, N2] half of the kernel's last axis is kept: see
    `_compute_toep_2d` for why, and for the general shape of the argument.
    The two "-h2" adjoints are still required in full -- they feed the
    Hermitian-symmetry reconstruction of the negative-x half below -- but their
    results are never stored past this function, so the full (2N0, 2N1, 2N2)
    array is never materialized.
    """
    (samples, weights), _ = _to_numpy_cupy((nufft.samples, weights))
    samples: NDArray
    xp = get_array_module(samples)
    _check_even_shape(nufft.shape)
    N0, N1, N2 = nufft.shape
    h0, h1, h2 = N0 // 2, N1 // 2, N2 // 2
    omega = proper_trajectory(samples, normalize="pi")

    kernel = xp.zeros((2 * N0, 2 * N1, N2 + 1), dtype=nufft.cpx_dtype)
    tmp = xp.empty(nufft.shape, dtype=nufft.cpx_dtype)

    def adj(shifts):
        nufft._adj_op(_modulated_weights(weights, omega, shifts, nufft.cpx_dtype), tmp)
        return tmp.copy()

    A = adj((h0, h1, h2))
    kernel[:N0, :N1, :N2] = A
    C = adj((h0, -h1, h2))
    kernel[:N0, N1 + 1 :, :N2] = C[:, 1:, :]
    # outer z-lags: only used below (via Hermitian symmetry), never stored in `kernel`.
    B = adj((h0, h1, -h2))
    D = adj((h0, -h1, -h2))

    # negative-x half by Hermitian symmetry (c[-i,-j,-k] = conj(c[i,j,k]) for
    # real weights), restricted to the z in [0, N2] columns kept here.
    r = slice(N0 - 1, 0, -1)
    kernel[N0 + 1 :, 0, 0] = xp.conj(A[r, 0, 0])
    kernel[N0 + 1 :, 0, 1:N2] = xp.conj(B[r, 0, N2 - 1 : 0 : -1])
    kernel[N0 + 1 :, 1:N1, 0] = xp.conj(C[r, N1 - 1 : 0 : -1, 0])
    kernel[N0 + 1 :, 1:N1, 1:N2] = xp.conj(D[r, N1 - 1 : 0 : -1, N2 - 1 : 0 : -1])
    kernel[N0 + 1 :, N1 + 1 :, 0] = xp.conj(A[r, N1 - 1 : 0 : -1, 0])
    kernel[N0 + 1 :, N1 + 1 :, 1:N2] = xp.conj(B[r, N1 - 1 : 0 : -1, N2 - 1 : 0 : -1])
    return kernel


@with_numpy_cupy
def apply_toeplitz_kernel(
    image: Array,
    toeplitz_kernel: Array,
    padded_array: NDArray | None = None,
    paired_batch: bool = False,
) -> NDArray:
    """Apply the 2D or 3D Toeplitz kernel to an image using FFT.

    Parameters
    ----------
    image : NDArray
        The input 2D or 3D image to which the Toeplitz kernel will be applied.
    toeplitz_kernel : NDArray
        The 2D or 3D Toeplitz kernel in the frequency domain.
    padded_array : NDArray | None, optional
        An optional pre-allocated array for padding the image. If None,
        a new array will be created. Default is None.
    paired_batch : bool, optional
        If True, pairs the batch dimension of the image with the toeplitz_kernel.
        Default is False, ie the same kernel is applied to all images in the batch.

    Returns
    -------
    NDArray
        The result of applying the Toeplitz kernel to the image.

    See Also
    --------
    compute_toeplitz_kernel : Compute Toeplitz kernel to be used with this function.
    """
    xp = get_array_module(image)
    fftn, ifftn, _ = _get_fftns(xp)
    img_shape = image.shape
    if image.ndim == toeplitz_kernel.ndim:
        # add extra batch dimension
        image = image[None, ...]
    elif image.ndim - 1 != toeplitz_kernel.ndim:
        raise ValueError("Image and toeplitz_kernel must have compatible dimensions.")

    padded_shape = (image.shape[0], *toeplitz_kernel.shape)
    if padded_array is None:
        padded_array = xp.zeros(padded_shape, dtype=image.dtype)
    else:
        if padded_array.ndim == toeplitz_kernel.ndim:
            # expand padded_array to have batch dimension
            padded_array = padded_array[None, :]
        if padded_array.shape != padded_shape:
            raise ValueError(
                f"padded_array should have shape {padded_shape}, "
                f"got {padded_array.shape}."
            )
        # padded_array is caller-provided scratch memory (e.g. cp.empty, reused
        # across calls): the padding region is not guaranteed to be zero, so it
        # must be cleared here or the "zero-padding" invariant the FFT
        # convolution relies on is silently broken.
        padded_array[...] = 0

    tl_corner = tuple(slice(0, s) for s in image.shape)

    # FIXME cannot unpack slice directly in python 3.10
    padded_array[tl_corner] = image
    axis = tuple(range(1, padded_array.ndim))
    tmp = fftn(padded_array, axes=axis, overwrite_x=True)
    tmp *= toeplitz_kernel
    result = ifftn(tmp, overwrite_x=True, axes=axis)

    return result[tl_corner].reshape(img_shape)


def _get_split_phases(shape, dtype, xp):
    """Modulation of the even and odd bins for the 3 last axes of an image.

    See `_apply_toeplitz_kernel_split`. In 2D the first axis is a dummy one.
    """
    phases = []
    for axis, n in enumerate((1,) * (3 - len(shape)) + tuple(shape)):
        odd = np.exp(-1j * np.pi * np.arange(n) / n).astype(dtype)
        odd = xp.asarray(odd.reshape([n if a == axis else 1 for a in range(3)]))
        phases.append((xp.ones_like(odd), odd))
    return phases


def _apply_toeplitz_kernel_split(image, toeplitz_kernel, phases, tmp, out):
    """Apply the 3D Toeplitz kernel on GPU, without the zero-padded array.

    The bins ``2k + p`` of the FFT of size ``2N`` of the zero-padded image are the
    FFT of size ``N`` of the image modulated by ``exp(-i * pi * p * n / N)``. The 8
    parities ``p`` are convolved one after the other, and only need an array of the
    size of the image.

    Parameters
    ----------
    image: cp.ndarray
        The 3D image.
    toeplitz_kernel: cp.ndarray
        The Toeplitz kernel, of twice the size of the image.
    phases: list[tuple[cp.ndarray, cp.ndarray]]
        For each axis, the modulation of the even and odd bins.
    tmp, out: cp.ndarray
        Work array and result, of the size of the image. They can not overlap with it.
    """
    fftn, ifftn, _ = _get_fftns(cp)
    axes = (0, 1, 2)
    out.fill(0)
    for parity in product((0, 1), repeat=3):
        modulation = [phase[p] for phase, p in zip(phases, parity)]
        _toeplitz_modulate_kernel(image, *modulation, tmp)
        ksp = fftn(tmp, axes=axes, overwrite_x=True)
        ksp *= toeplitz_kernel[tuple(slice(p, None, 2) for p in parity)]
        # norm="forward" does not scale the inverse transform.
        conv = ifftn(ksp, axes=axes, norm="forward", overwrite_x=True)
        _toeplitz_accumulate_kernel(conv, *modulation, 1 / toeplitz_kernel.size, out)


def _get_gram_module(nufft):
    """Array module computing the Gram operator of the wrappers of ``nufft``."""
    if not nufft._has_weighted_toeplitz:
        raise ValueError(
            f"The Toeplitz kernels are not available for {type(nufft).__name__}."
        )
    return cp if isinstance(nufft, _GramOpGpuMixin) else np


def _split_toeplitz_kernels(kernels, n_kernels, shape, dtype):
    """Gather Toeplitz kernels, with the bins of each parity made contiguous.

    Parameters
    ----------
    kernels: Iterable[NDArray]
        ``n_kernels`` arrays of shape ``2 * shape``.

    Returns
    -------
    NDArray
        Of shape ``(2**d, n_kernels, *shape)``.
    """
    split = None
    for i, kernel in enumerate(kernels):
        if split is None:
            xp = get_array_module(kernel)
            split = xp.empty((2 ** len(shape), n_kernels, *shape), dtype=dtype)
        for p, parity in enumerate(product((0, 1), repeat=len(shape))):
            split[p, i] = kernel[tuple(slice(q, None, 2) for q in parity)]
    return split


def _hermitian_product(upper, vectors):
    """Multiply by a Hermitian matrix at every point, given its upper triangle."""
    rank = len(vectors)
    if is_cuda_array(vectors):
        size = vectors[0].size
        _hermitian_product_kernel(rank)(upper, size, vectors, size=size)
        return vectors
    out = np.zeros_like(vectors)
    for value, (row, col) in zip(upper, combinations_with_replacement(range(rank), 2)):
        out[row] += value * vectors[col]
        if row != col:
            out[col] += value.conj() * vectors[row]
    return out


def _apply_split_toeplitz_kernels(images, kernels, phases, coupled=False):
    """Apply the Toeplitz kernels of several images.

    This is the split FFT of `_apply_toeplitz_kernel_split`, for a batch of images of
    any dimension on CPU or GPU.

    Parameters
    ----------
    images: NDArray
        Images of shape ``(L, *XYZ)``.
    kernels: NDArray
        See `_split_toeplitz_kernels`. One kernel per image, or if ``coupled`` the
        ``L * (L + 1) / 2`` ones of the upper triangle of the Hermitian matrix that
        couples them, row by row.
    phases: list[tuple[NDArray, NDArray]]
        See `_get_split_phases`.
    coupled: bool, default False
        If the images are coupled.

    Returns
    -------
    NDArray
        Array of the shape of ``images``.
    """
    xp = get_array_module(images)
    fftn, ifftn, _ = _get_fftns(xp)
    ndim = images.ndim - 1
    axes = tuple(range(1, images.ndim))
    # norm="forward" does not scale the inverse transform.
    scale = 1 / (len(kernels) * int(np.prod(images.shape[1:])))
    out = xp.zeros_like(images)
    for kernel, parity in zip(kernels, product((0, 1), repeat=ndim)):
        parity = (0,) * (3 - ndim) + parity
        modulation = [phase[p] for phase, p in zip(phases, parity)]
        if ndim == 2:  # Without the dummy axis.
            modulation = [phase[0] for phase in modulation]
        if xp is np:
            phase = reduce(np.multiply, modulation)
            ksp = images * phase
        else:
            ksp = _toeplitz_modulate_kernel(images, *modulation)
        ksp = fftn(ksp, axes=axes, overwrite_x=True)
        if coupled:
            ksp = _hermitian_product(kernel, ksp)
        else:
            ksp *= kernel
        ksp = ifftn(ksp, axes=axes, norm="forward", overwrite_x=True)
        if xp is np:
            ksp *= phase.conj() * images.dtype.type(scale)
            out += ksp
        else:
            _toeplitz_accumulate_kernel(ksp, *modulation, scale, out)
    return out


def _apply_per_coil(nufft, images, apply, xp):
    """Apply a function to the images of every coil, combined if there are smaps.

    Parameters
    ----------
    nufft: FourierOperatorBase
        Operator with the batchs, the coils and the smaps.
    images: NDArray
        Images of shape ``(S, B, C, *XYZ)``, with ``C = 1`` if the operator uses smaps.
    apply: Callable
        Function of the images of a coil, of shape ``(S, *XYZ)``.
    xp: ModuleType
        Array module that ``apply`` works with.
    """
    out_xp = get_array_module(images)
    out = out_xp.empty_like(images)

    def convert(array, module):
        if module is get_array_module(array):
            return array
        return cp.asnumpy(array) if module is np else cp.asarray(array)

    for idx in np.ndindex(images.shape[1:3]):
        image = convert(images[(slice(None), *idx)], xp)
        if nufft.uses_sense:
            result = xp.zeros_like(image)
            for smap in nufft.smaps:
                smap = convert(smap, xp).reshape(nufft.shape)
                result += smap.conj() * apply(image * smap)
        else:
            result = apply(image)
        out[(slice(None), *idx)] = convert(result, out_xp)
    return out


class _GramOpGpuMixin(FourierOperatorBase):
    """Batched (``n_trans``-chunked) Toeplitz Gram operator for GPU backends.

    Chunks the ``(batch, coil)`` loop by ``n_trans`` (``T``) instead of
    processing one image/coil at a time, so the smaps transfer and the Toeplitz
    FFT apply both run as fewer, larger batched calls instead of many small
    ones. ``n_trans`` must divide ``n_coils`` (validated in the host class'
    ``__init__``), so a chunk's ``T`` coils never straddle a batch boundary.

    Host classes must provide: ``n_trans``, ``n_batchs``, ``n_coils``,
    ``shape``, ``cpx_dtype``, ``uses_sense``, ``smaps``, ``smaps_cached``,
    ``_toeplitz_kernel``/``compute_toeplitz_kernel``, ``check_shape``,
    ``_safe_squeeze``.
    """

    smaps_cached: bool

    def _coil_slice(self, i):
        """Return the coil ``slice`` for chunk ``i`` of the ``(B*C)//T`` loop.

        ``n_trans`` (``T``) is required to divide ``n_coils`` (``C``), so a
        chunk's ``T`` coils are always a contiguous, non-wrapping range
        within a single batch: a plain slice into ``self.smaps`` is a
        zero-copy view (unlike fancy/advanced indexing with an int array,
        which always allocates and copies).
        """
        start = (i * self.n_trans) % self.n_coils
        return slice(start, start + self.n_trans)

    def _accumulate_coil_combine(
        self,
        img_d: NDArray,
        i: int,
        data_batched: NDArray,
        smaps_batched: NDArray,
        scale: float = 1.0,
    ):
        """``img_d[b] += scale * sum_t data_batched[t] * conj(smaps_batched[t])``.

        A single custom kernel: conj, multiply and the reduction over the
        ``T`` coils all happen in one pass over memory, with no
        intermediate arrays and no extra kernel launches.

        Since ``n_trans`` is required to divide ``n_coils``, a chunk never
        straddles a batch boundary: the batch index for every one of the
        ``T`` coils in chunk ``i`` is the same single value
        ``(i*T)//n_coils``, computed on the host as a plain Python int (no
        device array/upload needed at all).
        """
        T = data_batched.shape[0]
        vol = data_batched[0].size
        b = (i * T) // self.n_coils
        _coil_combine_kernel(
            data_batched, smaps_batched, b, T, vol, scale, img_d, size=vol
        )

    @cached_property
    def _split_phases(self):
        return _get_split_phases(self.shape, self.cpx_dtype, cp)

    @property
    def _gram_splits_fft(self):
        return self.ndim == 3 and np.prod(self.shape) > _MIN_SIZE_SPLIT_FFT

    def _gram_scratch(self):
        """Allocate the scratch memory of `_gram_op_raw_device`."""
        if self._gram_splits_fft:
            shape = (2, *self.shape)
        else:
            shape = (self.n_trans, *(2 * s for s in self.shape))
        return cp.empty(shape, dtype=self.cpx_dtype)

    def _gram_op_raw_device(self, in_d, out_d, scratch):
        """Apply the Toeplitz Gram operator on device to a (batched) image."""
        kernel = self._toeplitz_kernel
        if kernel is None:
            raise ValueError(
                "Toeplitz Kernel not available. Use ``.compute_toeplitz_kernel``"
            )
        if self._gram_splits_fft:
            # One by one: batching the FFTs is slower on such volumes.
            tmp, result = scratch
            for image, out in zip(in_d, out_d):
                _apply_toeplitz_kernel_split(
                    image, kernel, self._split_phases, tmp, result
                )
                cp.copyto(out, result)
        else:
            cp.copyto(out_d, apply_toeplitz_kernel(in_d, kernel, scratch))
        return out_d

    @with_numpy_cupy
    def gram_op(self, data, toeplitz=True, img_d=None):
        """Compute the Gram operator of the NUFFT.

        Parameters
        ----------
        data: array
            Input data array.
        toeplitz: bool, default True
            If True, use the Toeplitz method to compute the Gram operator.
            If False, use the direct method.
        img_d: array, optional
            Preallocated output array.

        Returns
        -------
        NDArray
            Array with the Gram operator applied.
        """
        self.check_shape(image=data)
        if not toeplitz:
            return self.adj_op(self.op(data))
        data = auto_cast(data, self.cpx_dtype)
        self._update_toeplitz_kernel()
        if is_host_array(self._toeplitz_kernel):
            self._toeplitz_kernel = cp.asarray(self._toeplitz_kernel)
        if self.uses_sense and is_cuda_array(data):
            gram_func = self._gram_op_sense_device
        elif self.uses_sense:
            gram_func = self._gram_op_sense_host
        elif is_cuda_array(data):
            gram_func = self._gram_op_calibless_device
        else:
            gram_func = self._gram_op_calibless_host
        ret = gram_func(data, img_d)
        return self._safe_squeeze(ret)

    def _gram_op_sense_host(self, data, img_d):
        if self.smaps is None:
            raise RuntimeError("SENSE path called without smaps.")
        T, B, C = self.n_trans, self.n_batchs, self.n_coils
        XYZ = self.shape
        image_dataf = np.reshape(data, (B, *XYZ))

        data_batched = cp.empty((T, *XYZ), dtype=self.cpx_dtype)
        # A chunk's T coils share a single batch (see `_coil_slice`), so
        # only one copy of that image needs to cross PCIe; broadcasting it
        # against the T smaps directly with `cp.multiply(..., out=...)` (a
        # single fused kernel) is much cheaper than gathering T redundant
        # host-side copies of the same image and multiplying separately.
        data_single_d = cp.empty((1, *XYZ), dtype=self.cpx_dtype)
        smaps_batched = cp.empty((T, *XYZ), dtype=self.cpx_dtype)
        scratch = self._gram_scratch()

        img_d = cp.zeros((B, *XYZ), dtype=self.cpx_dtype)
        for i in range(B * C // T):
            idx_coils = self._coil_slice(i)
            data_single_d[0].set(image_dataf[(i * T) // C])

            if not self.smaps_cached:
                smaps_batched.set(self.smaps[idx_coils].reshape((T, *XYZ)))
            else:
                smaps_batched = self.smaps[idx_coils].reshape((T, *XYZ))
            cp.multiply(data_single_d, smaps_batched, out=data_batched)

            self._gram_op_raw_device(data_batched, data_batched, scratch)
            self._accumulate_coil_combine(img_d, i, data_batched, smaps_batched)
        img = img_d.get().reshape((B, 1, *XYZ))
        return img

    def _gram_op_sense_device(self, data, img_d):
        if self.smaps is None:
            raise RuntimeError("SENSE path called without smaps.")
        T, B, C = self.n_trans, self.n_batchs, self.n_coils
        XYZ = self.shape

        image_data = cp.asarray(data)
        image_dataf = cp.reshape(image_data, (B, *XYZ))
        img_d = cp.zeros((B, *XYZ), dtype=self.cpx_dtype)
        smaps_batched = cp.empty((T, *XYZ), dtype=self.cpx_dtype)
        data_batched = cp.empty((T, *XYZ), dtype=self.cpx_dtype)
        scratch = self._gram_scratch()
        for i in range(B * C // T):
            idx_coils = self._coil_slice(i)
            if not self.smaps_cached:
                smaps_batched.set(self.smaps[idx_coils].reshape((T, *XYZ)))
            else:
                smaps_batched = self.smaps[idx_coils].reshape((T, *XYZ))
            # A chunk's T coils share a single batch (see `_coil_slice`):
            # a single fused broadcast-multiply kernel straight from the
            # caller's image view, instead of gathering (and copying) a
            # redundant T-way repeat of it via fancy indexing.
            cp.multiply(image_dataf[(i * T) // C], smaps_batched, out=data_batched)
            self._gram_op_raw_device(data_batched, data_batched, scratch)

            self._accumulate_coil_combine(img_d, i, data_batched, smaps_batched)
        img_d = img_d.reshape((B, 1, *XYZ))
        return img_d

    def _gram_op_calibless_host(self, data, img_d):
        T, B, C = self.n_trans, self.n_batchs, self.n_coils
        XYZ = self.shape
        image_dataf = np.reshape(data, (B * C, *XYZ))
        if img_d is None:
            img_d = np.empty((B * C, *XYZ), dtype=self.cpx_dtype)
        else:
            img_d = img_d.reshape((B * C, *XYZ))
        data_batched = cp.empty((T, *XYZ), dtype=self.cpx_dtype)
        scratch = self._gram_scratch()
        for i in range(B * C // T):
            data_batched.set(image_dataf[i * T : (i + 1) * T])
            self._gram_op_raw_device(data_batched, data_batched, scratch)
            img_d[i * T : (i + 1) * T] = data_batched.get()
        img_d = img_d.reshape((B, C, *XYZ))
        return img_d

    def _gram_op_calibless_device(self, data, img_d):
        T, B, C = self.n_trans, self.n_batchs, self.n_coils
        XYZ = self.shape

        image_data = cp.asarray(data).reshape(B * C, *XYZ)
        scratch = self._gram_scratch()

        if img_d is None:
            img_d = cp.empty((B * C, *XYZ), dtype=self.cpx_dtype)
        else:
            img_d = img_d.reshape((B * C, *XYZ))

        for i in range(B * C // T):
            self._gram_op_raw_device(
                image_data[i * T : (i + 1) * T],
                img_d[i * T : (i + 1) * T],
                scratch,
            )
        img_d = img_d.reshape((B, C, *XYZ))
        return img_d
