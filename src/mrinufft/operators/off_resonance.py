"""Off Resonance correction Operator wrapper."""

from __future__ import annotations
from collections.abc import Callable
from scipy.ndimage import zoom
from typing import TYPE_CHECKING, Any

from mrinufft._array_compat import (
    CUPY_AVAILABLE,
    _array_to_numpy,
    _get_device,
    _to_numpy_cupy,
    auto_cast,
    with_numpy_cupy,
)
import numpy as np
from numpy.typing import NDArray

from mrinufft._array_compat import Array, get_array_module, is_host_array, is_cuda_array
from mrinufft.extras import get_orc_factorization, get_complex_fieldmap_rad
from mrinufft.extras.field_map import _compute_gram_segments
from .base import FourierOperatorBase, power_method, get_operator, AUTOGRAD_AVAILABLE

if TYPE_CHECKING:
    from mrinufft.extras.field_map import OrcMethod
    from mrinufft.operators.autodiff import MRINufftAutoGrad

if CUPY_AVAILABLE:
    import cupy as cp
    from cupyx.scipy.ndimage import zoom as cp_zoom


class MRIFourierCorrected(FourierOperatorBase):
    """Fourier Operator with B0 Inhomogeneities compensation.

    This is a wrapper around the Fourier Operator to compensate for the
    B0 inhomogeneities in  the k-space.

    Parameters
    ----------
    fourier_op: FourierOperatorBase
        Existing NUFFT operator.
    b0_map : NDArray
        Static field inhomogeneities map.
        ``b0_map`` and ``readout_time`` should have reciprocal units. (e.g. [Hz]
        and [s]) Also supports Cupy arrays and Torch tensors.
    readout_time : NDArray
        Readout time in ``[s]`` of shape ``(n_shots, n_pts)`` or ``(n_shots *
        n_pts,)``. Also supports Cupy arrays and Torch tensors.
    mask : NDArray, optional
        Boolean mask of the region of interest
        (e.g., corresponding to the imaged object).
        This is used to exclude the background field-map values
        from histogram computation.
        The default is ``None`` (use the whole map).
        Also supports Cupy arrays and Torch tensors.
    r2star_map : NDArray, optional
        Effective transverse relaxation map (R2*). ``r2star_map`` and
        ``readout_time`` should have reciprocal units (e.g. [Hz] and [s]). Must
        have same shape as ``b0_map``. The default is ``None`` (purely imaginary
        field). Also supports Cupy arrays and Torch tensors.
    interpolators: str, dict, tuple[NDArray, NDArray]
        Determine how to decompose the field-map.

        - If ``str``, use an existing method from
          py:func:`~mrinufft.extras.get_orc_factorization` with default
          parameters
        - If ``{"name":name, **kwargs}`` use an existing method
          py:func:`~mrinufft.extras.get_orc_factorization` parameterize by
          kwargs.
        - If``tuple[NDArray, NDArray]`` use this directly as the
          decomposition (B and C)

    Notes
    -----
    The total field map used to calculate the field coefficients is
    ``field_map = R2*_map + 1j * B0_map``. If R2* is not provided,
    the field is purely imaginary: ``field_map = 1j * B0_map``.

    You can also  use the method :py:func:`.with_off_resonance_correction
    <mrinufft.operators.base.FourierOperatorBase.with_off_resonance_correction>`
    to augment an existing operator with off-resonance correction capability.


    See Also
    --------
    :ref:`nufft-orc`

    """

    _has_weighted_toeplitz = False

    def __init__(
        self,
        fourier_op: FourierOperatorBase,
        b0_map: NDArray | None = None,
        readout_time: NDArray | None = None,
        r2star_map: NDArray | None = None,
        mask: NDArray | None = None,
        interpolator: str | dict | tuple[NDArray, NDArray] = "svd",
    ):
        self._fourier_op = fourier_op
        self.autograd_available = fourier_op.autograd_available
        # Not the ones of the wrapped operator.
        self._toeplitz_kernel = None
        self._toeplitz_sources = None
        self._toeplitz_tol = 1e-4
        self.squeeze_dims = self._fourier_op.squeeze_dims
        self._fourier_op.squeeze_dims = False  # we will manage shapes here.

        if isinstance(interpolator, tuple | list):
            complex_field_map = None
        elif b0_map is None or readout_time is None:
            raise ValueError(
                "b0_map  and readout_time required for off-resonance correction."
            )
        else:
            complex_field_map = get_complex_fieldmap_rad(b0_map, r2star_map)

        self.compute_interpolator(interpolator, complex_field_map, readout_time, mask)

    def compute_interpolator(
        self,
        interpolators: str | dict | tuple[NDArray, NDArray] | OrcMethod,
        field_map: Array | None,
        readout_time: NDArray | None,
        mask: NDArray | None,
    ):
        """Decompose the field-map in space and time-wise interpolators.

        Sets the B and C attributes, on the device of the interpolators if they
        are given explicitly, and on the one of the field map otherwise.
        """
        # The leading array sets the device. The explicit interpolators are nested
        # in a tuple, where it is not looked for.
        leading = field_map
        if isinstance(interpolators, tuple | list):
            leading = interpolators[0]
        (interpolators, field_map, readout_time, mask), _ = _to_numpy_cupy(
            (interpolators, field_map, readout_time, mask), device=_get_device(leading)
        )
        self.readout_time = readout_time
        self.n_shots = 1
        self._field_map = None
        self._toeplitz_kernel = None

        # _to_numpy_cupy passes tuples of arrays on as lists.
        if isinstance(interpolators, tuple | list):
            B, C = interpolators
            try:
                _ = get_array_module(B)
            except ValueError as e:
                raise ValueError(
                    "Provide a tuple of 2 array_like data"
                    " for space and time interpolators"
                ) from e

            if B.shape[0] != self.n_samples:
                n_shot, r = divmod(self.n_samples, B.shape[0])
                if r != 0:
                    raise ValueError(
                        "Time interpolator should divide or equal size of the samples."
                    )
                self.n_shots = n_shot
            # Cast once here rather than relying on implicit dtype promotion
            # on every op/adj_op call.
            self.B = B.astype(self.cpx_dtype, copy=False)
            self.C = C.astype(self.cpx_dtype, copy=False)
            return
        if field_map is None or readout_time is None:
            raise ValueError("field_map and readout_time are required.")
        field_map: Any = get_complex_fieldmap_rad(field_map)

        xp = get_array_module(field_map)
        # Resize to match fourier shape
        if field_map.shape != self._fourier_op.shape:
            self.log.warning(
                "field_map and mask will be interpolated to match image shape."
            )
            zoom_func = cp_zoom if xp.__name__ == "cupy" else zoom
            field_map = zoom_func(
                field_map,
                zoom=tuple(
                    np.array(self._fourier_op.shape) / np.array(field_map.shape)
                ),
                order=1,
            )
            if mask is not None:
                mask = zoom_func(
                    mask,
                    zoom=tuple(np.array(self._fourier_op.shape) / np.array(mask.shape)),
                    order=0,
                )

        self._field_map = field_map
        self.mask = mask

        readout_time = readout_time.ravel()
        if readout_time.size != self.n_samples:
            n_shot, r = divmod(self.n_samples, readout_time.size)
            if r != 0:
                raise ValueError(
                    "readout_time should divide or equal the size of the samples."
                )
            self.n_shots = n_shot

        if xp.all(field_map == 0) or xp.all(readout_time == 0):
            # No off-resonance effect
            self.B = xp.ones((self.n_samples, 1), dtype=self.cpx_dtype)
            self.C = xp.ones((1, *self.shape), dtype=self.cpx_dtype)
            return

        kwargs = {}
        if isinstance(interpolators, dict):
            kwargs = interpolators.copy()
            interpolators = kwargs.pop("name")
        if isinstance(interpolators, str):
            interpolators = get_orc_factorization(interpolators)
        if not isinstance(interpolators, Callable):
            raise ValueError(f"Unknown off-resonance interpolator ``{interpolators}``")

        self.interpolator_method = interpolators
        self.B, self.C, _ = interpolators(
            field_map=field_map, readout_time=readout_time, mask=mask, **kwargs
        )

    def update_field_map(self, new_field_map: Array):
        """Update the field map and recompute the interpolators."""
        self.compute_interpolator(
            interpolators=self.interpolator_method,
            field_map=new_field_map,
            readout_time=self.readout_time,
            mask=self.mask,
        )

    @property
    def field_map(self) -> Array | None:
        """Get the field map used for off-resonance correction."""
        return self._field_map

    @field_map.setter
    def field_map(self, new_field_map: Array):
        """Update the field map and recompute the interpolators."""
        self.update_field_map(new_field_map)

    @property
    def full_readout_time(self) -> NDArray:
        """Get the full readout time for all samples."""
        xp = get_array_module(self.readout_time)
        return xp.tile(self.readout_time, self.n_shots)

    @property
    def n_samples(self) -> int:
        """Number of samples in the k-space."""
        # Force offload to the underlying operator
        # Otherwise, the stacked-interface cannot be used with orc.
        return self._fourier_op.n_samples

    @property
    def samples(self) -> Array:
        """Sample locations of the underlying operator."""
        return self._fourier_op.samples

    @samples.setter
    def samples(self, new_samples: Array) -> None:
        self.update_samples(new_samples)

    def update_samples(self, new_samples: Array, *, unsafe: bool = False) -> None:
        """Update the sample locations of the underlying operator.

        The interpolators depend on the readout time and the field map only, so
        they are kept: the readout and the number of samples must be the same,
        e.g. for the frames of a dynamic acquisition sampled on different
        trajectories.
        """
        if (n_samples := len(new_samples)) != self.n_samples:
            raise ValueError(
                f"The number of samples cannot change ({self.n_samples} to "
                f"{n_samples}): the interpolators are fit to the readout."
            )
        self._fourier_op.update_samples(new_samples, unsafe=unsafe)

    @property
    def _grad_wrt_traj(self) -> bool:
        # The trajectory-gradient plan belongs to the wrapped operator, which
        # refreshes it in update_samples only if its own flag is set.
        return self._fourier_op._grad_wrt_traj

    @_grad_wrt_traj.setter
    def _grad_wrt_traj(self, value: bool) -> None:
        self._fourier_op._grad_wrt_traj = value

    @property
    def density(self) -> NDArray | None:
        """Density compensation of the underlying operator."""
        return self._fourier_op.density

    @density.setter
    def density(self, value: NDArray | None):
        self._fourier_op.density = value

    def __getattr__(self, name):
        """Delegate attribute to internal operator."""
        return getattr(self._fourier_op, name)

    @with_numpy_cupy
    def op(self, data, *args):
        """Compute Forward Operation with off-resonance effect.

        Parameters
        ----------
        data: NDArray
            N-D input image.

        Returns
        -------
        NDArray
            Masked distorted N-D k-space.
            Array module is the same as input data.
        """
        B, C, K = self.n_batchs, self.n_coils, self.n_samples
        NS, NK = self.n_shots, self.n_samples_per_shot

        on_gpu = is_cuda_array(data)
        if is_host_array(self.B) and on_gpu:
            self.log.warning("Interpolators are on CPU, moving GPU image data to CPU.")
            data = data.get()
        elif is_cuda_array(self.B) and not on_gpu:
            self.log.warning("Interpolators are on GPU, moving CPU image data to GPU")
            data = cp.array(data, copy=None)

        xp = get_array_module(self.B)
        y = xp.zeros(
            (self.n_batchs, self.n_coils, self.n_samples), dtype=self.cpx_dtype
        )

        data_d = xp.asarray(data)
        # Reused across interpolators instead of allocating a fresh
        # (C[ll] * data_d) temporary on every iteration.
        cdata = xp.empty(data_d.shape, dtype=self.cpx_dtype)
        for ll in range(self.n_interpolators):
            xp.multiply(self.C[ll], data_d, out=cdata)
            # op() returns a fresh array; weight it in place instead of
            # allocating a second (B * ytmp) temp before accumulating.
            ytmp = self._fourier_op.op(cdata, *args).reshape(B, C, NS, NK)
            ytmp *= self.B[:, ll]
            y += ytmp.reshape(B, C, K)

        # Return on the same device as the input; only transfer on a genuine
        # device mismatch (no-op wrapper when y is already on the right device).
        if on_gpu and is_host_array(y):
            y = cp.asarray(y)
        elif not on_gpu and is_cuda_array(y):
            y = y.get()
        return self._safe_squeeze(y)

    @with_numpy_cupy
    def adj_op(self, coeffs, *args):
        """
        Compute Adjoint Operation with off-resonance effect.

        Parameters
        ----------
        coeffs: NDArray
            k-space data

        Returns
        -------
        NDArray
            Inverse Fourier transform of the distorted input k-space.
            Array module is the same as input coeffs.

        """
        xp = get_array_module(self.B)
        B, C = self.n_batchs, self.n_coils
        K, XYZ = self.n_samples, self.shape
        NS, NK = self.n_shots, self.n_samples_per_shot
        on_gpu = is_cuda_array(coeffs)
        if is_host_array(self.B) and on_gpu:
            coeffs = coeffs.get()
        elif is_cuda_array(self.B) and not on_gpu:
            coeffs = cp.array(coeffs, copy=None)

        if not self.uses_sense:
            img = xp.zeros((B, C, *XYZ), dtype=self.cpx_dtype)
        else:
            img = xp.zeros((B, 1, *XYZ), dtype=self.cpx_dtype)
        coeffs = coeffs.reshape(B, C, NS, NK)
        # Reused across interpolators instead of allocating a fresh
        # (Bconj * coeffs) temporary on every iteration.
        ytmp = xp.empty_like(coeffs)
        for ll in range(self.n_interpolators):
            Bconj = self.B[:, ll].conj()
            Cconj = self.C[ll].conj()
            xp.multiply(Bconj, coeffs, out=ytmp)
            tmp = self._fourier_op.adj_op(ytmp.reshape(B, C, K))
            tmp *= Cconj
            img += tmp

        # Return on the same device as the input; only transfer on a genuine
        # device mismatch (no-op wrapper when img is already on the right device).
        if on_gpu and is_host_array(img):
            img = cp.asarray(img)
        elif not on_gpu and is_cuda_array(img):
            img = img.get()
        return self._safe_squeeze(img)

    def compute_toeplitz_kernel(self, tol: float | None = None) -> Array:
        r"""Compute the Toeplitz kernels of the Gram operator.

        The Gram operator is not Toeplitz with off-resonance, but it is approximated
        by a sum of Toeplitz operators, each one for a time segment :math:`t_l` of the
        readout, and applied to :math:`e^{z(\boldsymbol{r}) t_l} x(\boldsymbol{r})`
        [1]_. These segments are not related to the interpolators of ``op`` and
        ``adj_op``: they approximate the exact Gram operator directly.

        Parameters
        ----------
        tol: float, optional
            Relative error of the approximation, which sets the number of segments. It
            is kept for the next computations. The default is ``1e-4``.

        References
        ----------
        .. [1] Fessler JA, Lee S, Olafsson VT, Shi HR, Noll DC. Toeplitz-based
           iterative image reconstruction for MRI with correction for magnetic field
           inhomogeneity. IEEE Trans Signal Process. 2005;53(9):3393-3402.
        """
        from .toeplitz import (
            _get_gram_module,
            _split_toeplitz_kernels,
            compute_toeplitz_kernel,
        )

        if self._field_map is None or self.readout_time is None:
            raise ValueError(
                "The Toeplitz kernels require a field map and a readout time, and not"
                " explicit interpolators."
            )
        if tol is not None:
            self._toeplitz_tol = tol
        nufft = self._fourier_op
        xp = _get_gram_module(nufft)
        samples_xp = get_array_module(nufft.samples)
        times, interpolators = _compute_gram_segments(
            self._field_map, self.readout_time.ravel(), self.mask, self._toeplitz_tol
        )
        density = 1 if self.density is None else self.density.ravel()
        kernels = (
            xp.asarray(
                compute_toeplitz_kernel(
                    nufft,
                    samples_xp.asarray(np.tile(b, self.n_shots), dtype=nufft.dtype)
                    * density,
                )
            )
            for b in _array_to_numpy(interpolators)
        )
        self._toeplitz_kernel = _split_toeplitz_kernels(
            kernels, len(times), nufft.shape, nufft.dtype
        )
        self._toeplitz_times = _array_to_numpy(times).tolist()
        # Outside of the mask, the field map is clamped to its range in the mask, as for
        # the interpolators: the segments are not fitted for other values.
        (z, mask), _ = _to_numpy_cupy(
            (self._field_map, self.mask), device=_get_device(self._toeplitz_kernel)
        )
        zm = z if mask is None else z[mask.astype(bool)]
        real = z.real.clip(zm.real.min(), zm.real.max())
        imag = z.imag.clip(zm.imag.min(), zm.imag.max())
        self._toeplitz_field_map = (real + 1j * imag).astype(nufft.cpx_dtype)
        self._toeplitz_sources = (self.samples, self.density)
        return self._toeplitz_kernel

    @with_numpy_cupy
    def gram_op(self, data, toeplitz: bool = True):
        """Compute the Gram operator, ``adj_op(op(data))``.

        Parameters
        ----------
        data: NDArray
            N-D input image.
        toeplitz: bool, default True
            If True, use the Toeplitz kernels, see :meth:`compute_toeplitz_kernel`.
            If False, or if they are not available (explicit interpolators, stacked or
            torchkbnufft operators), use the direct method.

        Returns
        -------
        NDArray
            Array of the shape given by ``adj_op``.
        """
        from .toeplitz import _apply_per_coil, _get_split_phases

        self.check_shape(image=data)
        nufft = self._fourier_op
        has_kernels = self._field_map is not None and nufft._has_weighted_toeplitz
        if not toeplitz or not has_kernels:
            return self.adj_op(self.op(data))
        self._update_toeplitz_kernel()
        xp = get_array_module(self._toeplitz_kernel)
        phases = _get_split_phases(nufft.shape, nufft.cpx_dtype, xp)
        images = auto_cast(data, nufft.cpx_dtype).reshape(1, *nufft.img_full_shape)
        kernels = self._toeplitz_kernel
        gram = _apply_per_coil(
            nufft, images, lambda x: self._gram_op_segments(x, kernels, phases), xp
        )
        return self._safe_squeeze(gram[0])

    def _gram_op_segments(self, image, kernels, phases):
        """Compute the Gram operator of the image of a coil."""
        from .toeplitz import _MIN_SIZE_SPLIT_FFT, _apply_split_toeplitz_kernels

        xp = get_array_module(image)
        n_segments = len(self._toeplitz_times)
        # Large volumes are faster one by one.
        step = 1 if image.size > _MIN_SIZE_SPLIT_FFT else n_segments
        gram = xp.zeros_like(image)
        for start in range(0, n_segments, step):
            chunk = slice(start, start + step)
            maps = xp.stack(
                [
                    xp.exp(self._toeplitz_field_map * t)
                    for t in self._toeplitz_times[chunk]
                ]
            )
            terms = _apply_split_toeplitz_kernels(
                maps * image, kernels[:, chunk], phases
            )
            gram += xp.sum(maps.conj() * terms, axis=0, keepdims=True)
        return gram

    def _op(self, image, coeffs):
        return self._fourier_op._op(image, coeffs)

    def _adj_op(self, coeffs, image):
        return self._fourier_op._adj_op(coeffs, image)

    def get_lipschitz_cst(self, max_iter=10, **kwargs):
        """Return the Lipschitz constant of the operator.

        Parameters
        ----------
        max_iter: int
            Number of iteration to perform to estimate the Lipschitz constant.
        kwargs:
            Extra kwargs for the cufinufft operator.

        Returns
        -------
        float
            Lipschitz constant of the operator.
        """
        # Disable coil dimension for faster computation
        # For gpuNUFFT we have to create a new operator,
        # because coils are managed at C++ levels.
        if self._fourier_op.backend == "gpunufft":
            old_fourier_op = self._fourier_op
            self._fourier_op = get_operator("gpunufft")(
                samples=self.samples,
                shape=self.shape,
                density=self._fourier_op.density,
                n_coils=1,
            )
        else:
            n_coils = self._fourier_op.n_coils
            smaps = self._fourier_op.smaps

            self._fourier_op.smaps = None
            self._fourier_op.n_coils = 1
        x = 1j * np.random.random(self.shape).astype(self.cpx_dtype, copy=False)
        x += np.random.random(self.shape).astype(self.cpx_dtype, copy=False)

        x = np.asarray(x)
        lipschitz_cst, _ = power_method(
            max_iter, self, norm_func=lambda x: np.linalg.norm(x.flatten()), x=x
        )

        if self._fourier_op.backend == "gpunufft":
            self._fourier_op = old_fourier_op
        else:
            # restore coil setup
            self._fourier_op.n_coils = n_coils
            self._fourier_op.smaps = smaps

        return lipschitz_cst

    @property
    def n_interpolators(self):
        """Number of interpolators used to approximate the off-resonance effects."""
        return self.B.shape[1]

    @property
    def n_samples_per_shot(self):
        """Number of time points in a shot."""
        return self.B.shape[0]

    def make_autograd(
        self,
        *,
        wrt_data: bool = True,
        wrt_traj: bool = False,
        wrt_field_map: bool = False,
        paired_batch: bool = False,
    ) -> MRINufftAutoGrad:
        """Make a new Operator with autodiff support.

        Parameters
        ----------
        wrt_data : bool, optional
            If the gradient with respect to the data is computed, default is true
        wrt_traj : bool, optional
            If the gradient with respect to the trajectory is computed, default is false
        wrt_field_map : bool, optional
            If the gradient with respect to the field map is computed, default is false
        paired_batch : int, optional
            If provided, specifies batch size for varying data/smaps pairs.
            Default is None, which means no batching

        Returns
        -------
        torch.nn.module
            A NUFFT operator with autodiff capabilities.

        Raises
        ------
        ValueError
            If autograd is not available.
        """
        if not AUTOGRAD_AVAILABLE:
            raise ValueError("Autograd not available, ensure torch is installed.")
        if not self.autograd_available:
            raise ValueError("Backend does not support auto-differentiation.")

        from mrinufft.operators.autodiff import MRINufftAutoGrad

        return MRINufftAutoGrad(
            self,
            wrt_data=wrt_data,
            wrt_traj=wrt_traj,
            wrt_field_map=wrt_field_map,
            paired_batch=paired_batch,
        )
