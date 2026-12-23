"""Subspace NUFFT Operator wrapper."""

from itertools import combinations_with_replacement

import numpy as np
from numpy.typing import NDArray
from mrinufft._array_compat import (
    Array,
    _get_device,
    _to_interface,
    auto_cast,
    get_array_module,
    with_numpy_cupy,
)


from .base import FourierOperatorBase


class MRISubspace(FourierOperatorBase):
    """Fourier Operator with subspace projection.

    This is a wrapper around the Fourier Operator to project
    data onto a low-rank subspace (e.g., dynamic and multi-contrast MRI).

    Parameters
    ----------
    fourier_op: object of class FourierBase
        the fourier operator to wrap
    subspace_basis : np.ndarray
        Low rank subspace basis of shape ``(K, T)``,
        where K is the rank of the subspace and T is the number
        of time frames or contrasts in the original image series.
        Also supports Cupy arrays and Torch tensors.
    use_gpu : bool, optional
        Whether to use the GPU. Default is False.
        Ignored if the Fourier operator internally use only GPU (e.g., Cupy)
        or CPU (e.g., Numpy)

    Notes
    -----
    This extension adds a new axis for both image and k-space data:

    * Image: ``(B, C, XYZ)`` -> ``(B, S, C, XYZ)``
    * K-Space: ``(B, C, K)`` -> ``(B, T, C, K)``

    with ``S`` representing the subspace index and ``T`` representing time
    domain or contrast space (for dynamic and multi-contrast MR, respectively).

    Similarly, k-space trajectory is expected to have the following shape:
    ``(<N_frames or N_contrasts>, N_shots, N_samples, dim)``. The flatten
    version is also accepted: ``(<N_frames or N_contrasts>, N_shots * N_samples, dim)``

    """

    available = True

    _has_weighted_toeplitz = False

    def __init__(
        self,
        fourier_op: FourierOperatorBase,
        subspace_basis: NDArray,
        use_gpu: bool = False,
    ):
        self._fourier_op = fourier_op

        self.subspace_basis = subspace_basis
        self.n_coeffs, self.n_frames = self.subspace_basis.shape
        self._basis_cache = {}
        # Not the ones of the wrapped operator.
        self._toeplitz_kernel = None
        self._toeplitz_sources = None

    def _get_basis(self, xp, device):
        """Return ``subspace_basis`` converted to ``(xp, device)``, cached.

        The basis is static for the operator's lifetime, so repeated
        ``_to_interface`` conversions on every ``op``/``adj_op`` call are
        avoided.
        """
        # cupy's Device objects aren't hashable, so key on its integer id
        # (or the device itself, e.g. torch.device / the "cpu" string).
        key = (xp.__name__, getattr(device, "id", device))
        cached = self._basis_cache.get(key)
        if cached is None:
            cached = _to_interface(self.subspace_basis, xp, device)
            self._basis_cache[key] = cached
        return cached

    def op(self, data, *args):
        """
        Compute Forward Operation time/contrast-domain backprojection.

        Parameters
        ----------
        data: numpy.ndarray
            N-D subspace-projected image.
            Also supports Cupy arrays and Torch tensors.

        Returns
        -------
        numpy.ndarray
            Time/contrast-domain k-space data.
        """
        xp = get_array_module(data)
        device = _get_device(data)
        subspace_basis = self._get_basis(xp, device)

        # if required, move subspace index axis to leftmost position
        if self.n_batchs != 1 or data.shape[0] == 1:  # non-squeezed data
            data_d = data.swapaxes(0, 1)
        else:
            data_d = data

        # enforce data contiguity
        if xp.__name__ == "torch":
            data_d = data_d.contiguous()
        else:
            data_d = xp.ascontiguousarray(data_d)

        # perform computation: accumulate (B, C, n_samples_per_frame, n_frames),
        # squeezed like the wrapped operator output.
        *ksp_batch, n_samples = self._fourier_op.ksp_full_shape
        y = self._fourier_op._safe_squeeze(
            xp.zeros(
                (*ksp_batch, n_samples // self.n_frames, self.n_frames),
                dtype=data_d.dtype,
            )
        )
        for idx in range(self.n_coeffs):
            # select basis element
            basis_element = subspace_basis[idx]

            # actual transform
            _y = self._fourier_op.op(data_d[idx], *args)
            _y = _y.reshape(*_y.shape[:-1], self.n_frames, -1)
            # back-project on time domain: op() returns a fresh array, so weight
            # its (transposed) view in place instead of allocating a separate
            # product per basis element before accumulating.
            contrib = _y.swapaxes(-2, -1)
            contrib *= basis_element.conj()
            y += contrib

        y = y[None, ...].swapaxes(0, -1)[..., 0]

        # bring back time/contrast axis to original position (B, T, ...)
        if self.n_batchs != 1 or data.shape[0] == 1:  # non-squeezed data
            y = y.swapaxes(0, 1)

        return y

    def adj_op(self, coeffs, *args):
        """
        Compute Adjoint Operation with subspace projection.

        Parameters
        ----------
        coeffs: numpy.ndarray
            Time/contrast-domain k-space data.
            Also supports Cupy arrays and Torch tensors.

        Returns
        -------
        numpy.ndarray
            Inverse Fourier transform of the subspace-projected k-space.
        """
        xp = get_array_module(coeffs)
        device = _get_device(coeffs)
        subspace_basis = self._get_basis(xp, device)

        # if required, move time/contrast axis to leftmost position
        if self.n_batchs != 1 or coeffs.shape[0] == 1:  # non-squeezed data
            coeffs_d = coeffs.swapaxes(0, 1)
        else:
            coeffs_d = coeffs

        coeffs_d = coeffs_d[..., None].swapaxes(0, -1)[0, ...]

        # one image per coefficient, squeezed like the wrapped operator output.
        y = xp.empty(
            (self.n_coeffs, *self._fourier_op.img_full_shape), dtype=coeffs.dtype
        )
        y = y.reshape(self.n_coeffs, *self._fourier_op._safe_squeeze(y[0]).shape)
        for idx in range(self.n_coeffs):
            # select basis element
            basis_element = subspace_basis[idx]

            # project on current subspace basis element
            _coeffs_d = basis_element * coeffs_d
            _coeffs_d = _coeffs_d.swapaxes(-2, -1).reshape(*coeffs_d.shape[:-2], -1)

            # enforce data contiguity
            if xp.__name__ == "torch":
                _coeffs_d = _coeffs_d.contiguous()
            else:
                _coeffs_d = xp.ascontiguousarray(_coeffs_d)

            # actual transform
            y[idx] = self._fourier_op.adj_op(_coeffs_d, *args)

        # bring back subspace index to original position (B, S, ...)
        if self.n_batchs != 1 or coeffs.shape[0] == 1:  # non-squeezed data
            y = y.swapaxes(0, 1)

        return y

    def compute_toeplitz_kernel(self) -> Array:
        """Compute the Toeplitz kernels of the Gram operator.

        The Gram operator couples the ``K`` coefficients with a ``K x K`` matrix at
        every frequency. It is Hermitian: only the ``K * (K + 1) / 2`` kernels of its
        upper triangle are stored, as real numbers if the basis is real.
        """
        from .toeplitz import (
            _get_gram_module,
            _split_toeplitz_kernels,
            compute_toeplitz_kernel,
        )

        nufft = self._fourier_op
        xp = _get_gram_module(nufft)
        basis = _to_interface(self.subspace_basis, np, "cpu")
        is_real = not np.any(basis.imag)
        samples_xp = get_array_module(nufft.samples)
        density = 1 if self.density is None else self.density.ravel()

        def compute_kernel(row, col):
            weights = basis[row] * basis[col].conj()
            weights = np.repeat(weights, nufft.n_samples // self.n_frames)
            weights = samples_xp.asarray(weights) * density
            kernel = compute_toeplitz_kernel(nufft, weights.real)
            if not is_real and row != col:
                kernel = kernel + 1j * compute_toeplitz_kernel(nufft, weights.imag)
            return xp.asarray(kernel)

        pairs = list(combinations_with_replacement(range(self.n_coeffs), 2))
        self._toeplitz_kernel = _split_toeplitz_kernels(
            (compute_kernel(*pair) for pair in pairs),
            len(pairs),
            nufft.shape,
            nufft.dtype if is_real else nufft.cpx_dtype,
        )
        self._toeplitz_sources = (self.samples, self.density)
        return self._toeplitz_kernel

    @with_numpy_cupy
    def gram_op(self, data, toeplitz: bool = True):
        """Compute the Gram operator, ``adj_op(op(data))``.

        Parameters
        ----------
        data: NDArray
            Subspace-projected image, as for ``op``.
        toeplitz: bool, default True
            If True, use the Toeplitz kernels, see :meth:`compute_toeplitz_kernel`.
            If False, or if they are not available for the wrapped operator (stacked,
            torchkbnufft or with off-resonance), use the direct method.

        Returns
        -------
        NDArray
            Array of the shape given by ``adj_op``.
        """
        from .toeplitz import (
            _apply_per_coil,
            _apply_split_toeplitz_kernels,
            _get_split_phases,
        )

        self.check_shape(image=data)
        nufft = self._fourier_op
        if not toeplitz or not nufft._has_weighted_toeplitz:
            return self.adj_op(self.op(data))
        self._update_toeplitz_kernel()
        kernels = self._toeplitz_kernel
        xp = get_array_module(kernels)
        phases = _get_split_phases(nufft.shape, nufft.cpx_dtype, xp)

        unsqueezed = self.n_batchs != 1 or data.shape[0] == 1
        images = data.swapaxes(0, 1) if unsqueezed else data
        images = auto_cast(images, nufft.cpx_dtype)
        images = images.reshape(self.n_coeffs, *nufft.img_full_shape)
        gram = _apply_per_coil(
            nufft,
            images,
            lambda x: _apply_split_toeplitz_kernels(x, kernels, phases, coupled=True),
            xp,
        )
        gram = gram.reshape(self.n_coeffs, *nufft._safe_squeeze(gram[0]).shape)
        return gram.swapaxes(0, 1) if unsqueezed else gram

    def _op(self, image, coeffs):
        return self._fourier_op._op(image, coeffs)

    def _adj_op(self, coeffs, image):
        return self._fourier_op._adj_op(coeffs, image)

    def __getattr__(self, name):
        """Delegate attribute access to the underlying fourier operator."""
        return getattr(self._fourier_op, name)
