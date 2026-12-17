"""Pooled NUFFT: the samples of several frames through the plan of one frame."""

from __future__ import annotations

from mrinufft._array_compat import Array, get_array_module, with_numpy_cupy

from .base import FourierOperatorBase


class MRIPooledNUFFT(FourierOperatorBase):
    r"""NUFFT on the samples of several frames, computed one frame at a time.

    The samples are split into ``n_frames`` frames of equal length, and the
    wrapped operator, planned for one frame, is moved from frame to frame with
    :meth:`~FourierOperatorBase.update_samples`. The forward operator
    concatenates the k-space of the frames, the adjoint sums their images:

    .. math::

        A = \begin{bmatrix} A_1 \\ \vdots \\ A_T \end{bmatrix},
        \qquad A^H y = \sum_{t=1}^T A_t^H y_t

    It is the operator of all the samples, with the memory of one frame. It
    works with any operator that supports ``update_samples``, including an
    operator with off-resonance correction (the readout of the frames must then
    be the same).

    Parameters
    ----------
    fourier_op: FourierOperatorBase
        The operator of one frame. Its samples are replaced at each call.
    samples: Array
        The samples of all the frames, of shape ``(n_frames, n_samples, ndim)``
        or ``(n_frames * n_samples, ndim)``, where ``n_samples`` is the number of
        samples of ``fourier_op``.

    Notes
    -----
    Density compensation is not supported: the density of a frame is not the
    density of all the samples.

    See Also
    --------
    :ref:`nufft-pooled`
    """

    def __init__(self, fourier_op: FourierOperatorBase, samples: Array):
        if fourier_op.uses_density:
            raise ValueError("Density compensation is not supported when pooling.")
        self._fourier_op = fourier_op
        self.autograd_available = fourier_op.autograd_available
        self.squeeze_dims = fourier_op.squeeze_dims
        fourier_op.squeeze_dims = False  # shapes are managed here
        self.update_samples(samples)

    def __getattr__(self, name):
        """Delegate attribute to the operator of one frame."""
        return getattr(self._fourier_op, name)

    @property
    def samples(self) -> Array:
        """Samples of all the frames, of shape ``(n_frames * n_samples, ndim)``."""
        return get_array_module(self._frames[0]).concatenate(self._frames)

    @samples.setter
    def samples(self, new_samples: Array):
        self.update_samples(new_samples)

    @with_numpy_cupy
    def update_samples(self, new_samples: Array, *, unsafe: bool = False):
        """Set the samples of all the frames (same number of samples per frame)."""
        K, ndim = self._fourier_op.n_samples, new_samples.shape[-1]
        if new_samples.size % (K * ndim):
            raise ValueError(f"{new_samples.shape} samples are not frames of {K}.")
        # keep each frame as the operator stores it (normalized, on its device), so
        # that moving between frames is a cheap unsafe update
        self._frames = []
        for frame in new_samples.reshape(-1, K, ndim):
            self._fourier_op.update_samples(frame, unsafe=unsafe)
            self._frames.append(self._fourier_op.samples)

    @property
    def n_frames(self) -> int:
        """Number of frames."""
        return len(self._frames)

    @property
    def n_samples(self) -> int:
        """Number of samples of all the frames."""
        return self.n_frames * self._fourier_op.n_samples

    @property
    def density(self) -> None:
        """No density compensation."""
        return None

    @property
    def _grad_wrt_traj(self) -> bool:
        # the plan refreshed by update_samples belongs to the operator of one frame
        return self._fourier_op._grad_wrt_traj

    @_grad_wrt_traj.setter
    def _grad_wrt_traj(self, value: bool):
        self._fourier_op._grad_wrt_traj = value

    def _frame_ops(self):
        """Move the operator of one frame to each frame in turn."""
        for t in range(self.n_frames):
            self._fourier_op.update_samples(self._frames[t], unsafe=True)
            yield t, self._fourier_op

    @with_numpy_cupy
    def op(self, data, *args):
        """Forward operator: the k-space of all the frames, frame after frame."""
        B, C, K = self.n_batchs, self.n_coils, self._fourier_op.n_samples
        ksp = [op.op(data).reshape(B, C, K) for _, op in self._frame_ops()]
        return self._safe_squeeze(get_array_module(ksp[0]).concatenate(ksp, axis=-1))

    @with_numpy_cupy
    def adj_op(self, coeffs, *args):
        """Adjoint operator: the sum of the images of the frames."""
        xp = get_array_module(coeffs)
        K = self._fourier_op.n_samples
        coeffs = coeffs.reshape(self.n_batchs, self.n_coils, self.n_frames, K)
        img = sum(
            op.adj_op(xp.ascontiguousarray(coeffs[:, :, t])).reshape(
                self.img_full_shape
            )
            for t, op in self._frame_ops()
        )
        return self._safe_squeeze(img)

    @with_numpy_cupy
    def data_consistency(self, image_data, obs_data):
        """Gradient of the data consistency, frame by frame."""
        xp = get_array_module(obs_data)
        K = self._fourier_op.n_samples
        obs = obs_data.reshape(self.n_batchs, self.n_coils, self.n_frames, K)
        grad = sum(
            op.data_consistency(image_data, xp.ascontiguousarray(obs[:, :, t])).reshape(
                self.img_full_shape
            )
            for t, op in self._frame_ops()
        )
        return self._safe_squeeze(grad)

    def _op(self, image, coeffs):
        raise NotImplementedError("A pooled operator is applied with op only.")

    def _adj_op(self, coeffs, image):
        raise NotImplementedError("A pooled operator is applied with adj_op only.")
