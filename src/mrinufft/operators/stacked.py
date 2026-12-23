"""Stacked Operator for NUFFT."""

from functools import cached_property

from mrinufft.operators.interfaces.cufinufft import MRICufiNUFFT

import numpy as np

from mrinufft._utils import proper_trajectory, sizeof_fmt
from mrinufft._array_compat import (
    Array,
    get_array_module,
    auto_cast,
    is_cuda_array,
    is_host_array,
    pin_memory,
)
from mrinufft.operators.base import (
    FourierOperatorBase,
    check_backend,
    get_operator,
    with_numpy_cupy,
    power_method,
)
from mrinufft.operators.toeplitz import _get_fftns

from typing import Literal
from numpy.typing import NDArray

CUPY_AVAILABLE = True
try:
    import cupy as cp
    from cupyx.scipy import fft as cpfft
except ImportError:
    CUPY_AVAILABLE = False


class MRIStackedNUFFT(FourierOperatorBase):
    """Stacked NUFFT Operator for MRI.

    The dimension of stacking is always the last one.

    Parameters
    ----------
    samples : array-like
        Sample locations in a 2D kspace
    shape: tuple
        Shape of the image.
    z_index: array-like
        Cartesian z index of masked plan. if "auto" the z_index is computed from the
        samples, if they are 3D, using the last coordinate.
    backend: str or FourierOperatorBase
        Backend to use.
        If str, a NUFFT operator is initialized with str being a registered backend.
        If FourierOperatorBase, operator is checked for compatibility and used as is
        notably one should have:
        ``n_coils = self.n_coils*len(z_index), squeeze_dims=True, smaps=None``

    smaps: array-like
        Sensitivity maps.
    n_coils: int
        Number of coils.
    n_batchs: int
        Number of batchs.
    **kwargs: dict
        Additional arguments to pass to the backend.
    """

    # Developer Notes:
    # Internally the stacked NUFFT operator (self) uses a backend MRI aware NUFFT
    # operator(op), configured as such:
    # - op.smaps=None
    # - op.n_coils self.n_coils * len(self.z_index) ; op.n_batch= 1.
    # The kspace is organized as a 2D array of shape
    # (self.n_batchs, self.n_coils, self.n_samples) Note that the stack dimension is
    # fused with the samples

    backend = "stacked"
    available = True  # the true availabily will be check at runtime.
    autograd_available = False

    def __init__(
        self,
        samples: NDArray,
        shape: tuple[int, int, int],
        backend: str | FourierOperatorBase,
        smaps: NDArray | None,
        z_index: Literal["auto"] | NDArray | None = "auto",
        n_coils: int = 1,
        n_batchs: int = 1,
        squeeze_dims: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.shape = shape
        self.n_coils = n_coils
        self.n_batchs = n_batchs
        self.squeeze_dims = squeeze_dims
        self.smaps = smaps
        if isinstance(backend, str):
            samples2d, z_index_ = self._init_samples(samples, z_index, shape)
            self._samples2d = samples2d.reshape(-1, 2)
            self.z_index = z_index_
            self.operator = get_operator(backend)(
                self._samples2d,
                shape[:-1],
                n_coils=self.n_coils * len(self.z_index),
                smaps=None,
                squeeze_dims=True,
                **kwargs,
            )
        elif isinstance(backend, FourierOperatorBase):
            # get all the interesting values from the operator
            if backend.shape != shape[:-1]:
                raise ValueError("Backend operator should have compatible shape")

            samples2d, z_index_ = self._init_samples(backend.samples, z_index, shape)
            self._samples2d = samples2d.reshape(-1, 2)
            self.z_index = z_index_
            if backend.n_coils != self.n_coils * (len(z_index_)):
                raise ValueError(
                    "The backend operator should have ``n_coils * len(z_index)``"
                    " specified for its coil dimension."
                )
            if backend.uses_sense:
                raise ValueError("Backend operator should not uses smaps.")
            if not backend.squeeze_dims:
                raise ValueError("Backend operator should have ``squeeze_dims=True``")
            self.operator = backend

        else:
            raise ValueError(
                "backend should either be a 2D nufft operator,"
                " or a str specifying which nufft library to use."
            )

    @staticmethod
    def _init_samples(
        samples: Array,
        z_index: Literal["auto"] | NDArray | None,
        shape: tuple[int, ...],
    ) -> tuple[Array, NDArray]:
        samples_dim = samples.shape[-1]
        auto_z = isinstance(z_index, str) and z_index == "auto"
        if samples_dim == 3 and auto_z:
            # samples describes a 3D trajectory,
            # we  convert it to a 2D + index.
            samples2d, z_index_ = traj3d2stacked(samples, shape[-1])

        elif samples_dim == 2 and not auto_z:
            # samples describes a 2D trajectory
            samples2d = samples
            if z_index is None:
                z_index = np.ones(shape[-1], dtype=bool)
            try:
                z_index_ = np.arange(shape[-1])[z_index]
            except IndexError as e:
                raise ValueError(
                    "z-index should be a boolean array of length shape[-1], "
                    "or an array of integer."
                ) from e
        else:
            raise ValueError("Invalid samples or z-index")
        return samples2d, z_index_

    @property
    def dtype(self):
        """Return dtype."""
        return self.operator.dtype

    @dtype.setter
    def dtype(self, dtype):
        self.operator.dtype = dtype

    @staticmethod
    def _fftz(data):
        """Apply FFT on z-axis."""
        xp = get_array_module(data)
        fftn, _, _ = _get_fftns(xp)
        ksp = xp.fft.ifftshift(data, axes=-1)
        ksp = fftn(ksp, axes=(-1,), norm="ortho", overwrite_x=True)
        ksp /= np.sqrt(2)  # required for normalization
        return xp.fft.fftshift(ksp, axes=-1)

    @staticmethod
    def _ifftz(data):
        """Apply IFFT on z-axis."""
        xp = get_array_module(data)
        _, ifftn, _ = _get_fftns(xp)
        img = xp.fft.ifftshift(data, axes=-1)
        img = ifftn(img, axes=(-1,), norm="ortho", overwrite_x=True)
        img /= np.sqrt(2)  # required for normalization
        return xp.fft.fftshift(img, axes=-1)

    def _image_to_planes(self, image):
        """Return the sampled planes ``(len(z_index), *shape[:2])`` of an image."""
        xp = get_array_module(image)
        return xp.moveaxis(self._fftz(image)[..., self.z_index], -1, 0)

    def _planes_to_image(self, planes):
        """Return the image of the sampled planes ``(len(z_index), *shape[:2])``."""
        xp = get_array_module(planes)
        imgz = xp.zeros(self.shape, dtype=self.cpx_dtype)
        imgz[..., self.z_index] = xp.moveaxis(planes, 0, -1)
        return self._ifftz(imgz)

    @with_numpy_cupy
    def op(self, data, ksp=None):
        """Forward operator."""
        if self.uses_sense:
            return self._safe_squeeze(self._op_sense(data, ksp))
        return self._safe_squeeze(self._op_calibless(data, ksp))

    def _op_sense(self, data, ksp=None):
        """Apply SENSE operator."""
        if self.smaps is None:
            raise RuntimeError("SENSE path called without smaps.")
        B, C, XYZ = self.n_batchs, self.n_coils, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)

        xp = get_array_module(data)
        if ksp is None:
            ksp = xp.empty((B, C, NZ, NS), dtype=self.cpx_dtype)
        ksp = ksp.reshape((B, C * NZ, NS))
        data_ = data.reshape(B, *XYZ)
        planes = xp.empty((C, NZ, *XYZ[:2]), dtype=self.cpx_dtype)
        for b in range(B):
            for c in range(C):
                planes[c] = self._image_to_planes(data_[b] * self.smaps[c])
            ksp[b, ...] = self.operator.op(planes.reshape(C * NZ, *XYZ[:2]))
        ksp = ksp.reshape((B, C, NZ * NS))
        return ksp

    def _op_calibless(self, data, ksp=None):
        B, C, XYZ = self.n_batchs, self.n_coils, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)
        xp = get_array_module(data)
        if ksp is None:
            ksp = xp.empty((B, C, NZ, NS), dtype=self.cpx_dtype)
        ksp = ksp.reshape((B, C * NZ, NS))
        data_ = data.reshape(B, C, *XYZ)
        planes = xp.empty((C, NZ, *XYZ[:2]), dtype=self.cpx_dtype)
        for b in range(B):
            for c in range(C):
                planes[c] = self._image_to_planes(data_[b, c])
            ksp[b, ...] = self.operator.op(planes.reshape(C * NZ, *XYZ[:2]))
        ksp = ksp.reshape((B, C, NZ * NS))
        return ksp

    @with_numpy_cupy
    def _op(self, data, ksp=None):
        """Forward operator."""
        NS, NZ = len(self._samples2d), len(self.z_index)
        tmp = self._fftz(data)
        xp = get_array_module(data)
        ksp = xp.zeros(NZ, NS, dtype=self.cpx_dtype)
        for i in range(NZ):
            self.operator._op(tmp[..., self.z_index[i], :], ksp[i])
        return ksp

    @with_numpy_cupy
    def adj_op(self, coeffs, img=None):
        """Adjoint operator."""
        if self.uses_sense:
            return self._safe_squeeze(self._adj_op_sense(coeffs, img))
        return self._safe_squeeze(self._adj_op_calibless(coeffs, img))

    def _adj_op_sense(self, coeffs, img):
        if self.smaps is None:
            raise RuntimeError("SENSE path called without smaps.")
        B, C, XYZ = self.n_batchs, self.n_coils, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)

        xp = get_array_module(coeffs)
        coeffs_ = coeffs.reshape((B, C * NZ, NS))
        if img is None:
            img = xp.empty((B, *XYZ), dtype=self.cpx_dtype)
        for b in range(B):
            planes = self.operator.adj_op(xp.ascontiguousarray(coeffs_[b]))
            planes = planes.reshape(C, NZ, *XYZ[:2])
            img[b] = 0
            for c in range(C):
                img[b] += self._planes_to_image(planes[c]) * self.smaps[c].conj()
        return img

    def _adj_op_calibless(self, coeffs, img):
        B, C, XYZ = self.n_batchs, self.n_coils, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)

        xp = get_array_module(coeffs)
        coeffs_ = coeffs.reshape((B, C * NZ, NS))
        images = xp.empty((B, C, *XYZ), dtype=self.cpx_dtype)
        for b in range(B):
            planes = self.operator.adj_op(xp.ascontiguousarray(coeffs_[b]))
            planes = planes.reshape(C, NZ, *XYZ[:2])
            for c in range(C):
                images[b, c] = self._planes_to_image(planes[c])
        return images

    @with_numpy_cupy
    def _adj_op(self, coeffs, img):
        """Adjoint operator."""
        tmp = np.zeros(self.shape, dtype=self.cpx_dtype)
        for i in range(len(self.z_index)):
            self.operator._adj_op(coeffs[i], tmp[..., self.z_index[i]])
        img = self._ifftz(tmp)
        return img

    def get_lipschitz_cst(self, max_iter=10):
        """Return the Lipschitz constant of the operator.

        Parameters
        ----------
        max_iter: int
            number of iteration to compute the lipschitz constant.
        **kwargs:
            Extra arguments givent

        Returns
        -------
        float
            Spectral Radius

        Notes
        -----
        This uses the Iterative Power Method to compute the largest singular value of a
        minified version of the nufft operator. No coil or B0 compensation is used,
        but includes any computed density.
        """
        return self.operator.get_lipschitz_cst(max_iter)

    @property
    def samples(self):
        """Return samples as a N_slice x N_samples x 3 array.

        Built from the 2D samples and the z_index normalized to [-0.5, 0.5).
        """
        samples2d = np.asarray(self._samples2d)
        samples = np.zeros(
            (len(self.z_index), len(samples2d), 3), dtype=samples2d.dtype
        )

        for i, idx in enumerate(self.z_index):
            z_coord = idx / self.shape[-1] - 0.5
            samples[i] = np.concatenate(
                [
                    samples2d,
                    z_coord * np.ones((len(samples2d), 1), dtype=samples2d.dtype),
                ],
                axis=1,
            )
        return samples

    @property
    def n_samples(self):
        """Return total number of samples."""
        return len(self._samples2d) * len(self.z_index)

    @samples.setter
    def samples(self, samples):
        """Set samples."""
        self.update_samples(samples)

    def update_samples(self, new_samples: Array, *, unsafe: bool = False):
        """Update the samples of the stacked operator.

        Parameters
        ----------
        new_samples: Array
            3D sample locations, from which the 2D samples and the z index are
            recomputed.
        unsafe: bool, default False
            Ignored: the 2D samples extracted from the 3D ones are always
            checked by the 2D operator.
        """
        self._samples2d, self.z_index = self._init_samples(
            new_samples, "auto", self.shape
        )
        self.operator.update_samples(self._samples2d)

    def __getattr__(self, name: str):
        """Delegate to backend operator."""
        return getattr(self.operator, name)


class MRIStackedNUFFTGPU(MRIStackedNUFFT):
    """
    Stacked NUFFT Operator for MRI using GPU only backend.

    This requires cufinufft to be installed.

    Parameters
    ----------
    samples : array-like
        Sample locations in a 2D kspace
    shape: tuple
        Shape of the image.
    z_index: array-like
        Cartesian z index of masked plan. if "auto" the z_index is computed from the
        samples, if they are 3D, using the last coordinate.
    smaps: array-like
        Sensitivity maps.
    n_coils: int
        Number of coils.
    n_batchs: int
        Number of batchs.
    async_transfer: bool, default False
        If True, pipeline host<->device transfers with compute (double
        buffering) in the host-input code paths, using the underlying
        2D cufinufft operator's dedicated non-blocking CUDA streams.
        See :class:`~mrinufft.operators.interfaces.cufinufft.MRICufiNUFFT`.
    **kwargs: dict
        Additional arguments to pass to the backend.
    """

    backend = "stacked-cufinufft"
    available = True  # the true availabily will be check at runtime.

    def __init__(
        self,
        samples,
        shape,
        smaps=None,
        n_coils=1,
        n_batchs=1,
        n_trans=1,
        z_index: NDArray | None | Literal["auto"] = "auto",
        squeeze_dims=False,
        smaps_cached=False,
        density=False,
        backend: MRICufiNUFFT | None | Literal["cufinufft"] = None,
        async_transfer=False,
        **kwargs,
    ):
        if not (CUPY_AVAILABLE and check_backend("cufinufft")):
            raise RuntimeError("Cupy and cufinufft are required for this backend.")

        if (n_batchs * n_coils) % n_trans != 0:
            raise ValueError("n_batchs * n_coils should be a multiple of n_transf")

        self.shape = shape
        self.n_coils = n_coils
        self.n_batchs = n_batchs
        self.n_trans = n_trans
        self.squeeze_dims = squeeze_dims
        self.async_transfer = async_transfer
        self.operator: MRICufiNUFFT

        if backend is None or backend == "cufinufft":
            samples2d, z_index_ = self._init_samples(samples, z_index, shape)
            self._samples2d = samples2d.reshape(-1, 2)
            self.z_index = z_index_
            self.operator = MRICufiNUFFT(
                self._samples2d,
                shape[:-1],
                n_coils=self.n_trans * len(self.z_index),
                n_trans=len(self.z_index),
                smaps=None,
                squeeze_dims=True,
                density=density,
                **kwargs,
            )
        elif isinstance(backend, MRICufiNUFFT):
            # get all the interesting values from the operator
            if backend.shape != shape[:-1]:
                raise ValueError("Backend operator should have compatible shape")

            samples2d, z_index_ = self._init_samples(backend.samples, z_index, shape)
            self._samples2d = samples2d.reshape(-1, 2)
            self.z_index = z_index_

            if backend.n_coils != self.n_trans * len(z_index_):
                raise ValueError(
                    "The backend operator should have ``n_coils * len(z_index)``"
                    " specified for its coil dimension."
                )
            if backend.uses_sense:
                raise ValueError("Backend operator should not uses smaps.")
            if not backend.squeeze_dims:
                raise ValueError("Backend operator should have ``squeeze_dims=True``")
            self.operator = backend
        else:
            raise ValueError(
                "backend should either be a 2D cufinufft operator or None."
            )
        # Smaps support
        self.smaps_cached = smaps_cached
        self.smaps = smaps

    @FourierOperatorBase.smaps.setter
    def smaps(self, new_smaps):
        """Update the smaps.

        They are stored on the GPU if ``smaps_cached`` is set or if they already
        are on it, and in pinned memory otherwise.
        """
        if new_smaps is None:
            self._smaps = None
            return
        if not (is_host_array(new_smaps) or is_cuda_array(new_smaps)):
            raise ValueError(
                "Smaps should be either a C-ordered ndarray, or a GPUArray."
            )
        if new_smaps.shape[1:] != self.shape:
            raise ValueError("Smaps should match image shape.")
        if len(new_smaps) != self.n_coils:
            self.n_coils = len(new_smaps)
            self.log.warning("updating number of coils via Smaps.")
        if self.smaps_cached or is_cuda_array(new_smaps):
            self.log.warning(
                "%s used on gpu for smaps.",
                sizeof_fmt(new_smaps.size * np.dtype(self.cpx_dtype).itemsize),
            )
            self._smaps = cp.array(
                new_smaps, order="C", copy=None, dtype=self.cpx_dtype
            )
            self.smaps_cached = True
        else:
            self._smaps = pin_memory(new_smaps.astype(self.cpx_dtype, copy=False))

    @cached_property
    def norm_factor(self) -> float:
        """Norm factor of the operator."""
        return float(self.operator.norm_factor * np.sqrt(2))

    @cached_property
    def _bc_chunks(self):
        """Precomputed ``(batch, coil)`` index chunks, one row per ``n_trans`` slice.

        ``n_batchs``/``n_coils``/``n_trans`` are fixed for the operator's
        lifetime, so this is computed once instead of on every loop iteration.
        """
        B, C, T = self.n_batchs, self.n_coils, self.n_trans
        return np.arange(B * C).reshape(-1, T)

    @staticmethod
    def _fftz(data):
        """Apply FFT on z-axis."""
        # sqrt(2) required for normalization
        return cpfft.fftshift(
            cpfft.fft(
                cpfft.ifftshift(data, axes=-1),
                axis=-1,
                norm="ortho",
                overwrite_x=True,
            ),
            axes=-1,
        )

    @staticmethod
    def _ifftz(data):
        """Apply IFFT on z-axis."""
        # sqrt(2) required for normalization
        return cpfft.fftshift(
            cpfft.ifft(
                cpfft.ifftshift(data, axes=-1),
                axis=-1,
                norm="ortho",
                overwrite_x=False,
            ),
            axes=-1,
        )

    @with_numpy_cupy
    def op(self, data, ksp=None):
        """Forward operator."""
        self.check_shape(image=data, ksp=ksp)
        # Dispatch to special case.
        data = auto_cast(data, self.cpx_dtype)

        if self.uses_sense and is_cuda_array(data):
            op_func = self._op_sense_device
        elif self.uses_sense:
            op_func = self._op_sense_host
        elif is_cuda_array(data):
            op_func = self._op_calibless_device
        else:
            op_func = self._op_calibless_host
        ret = op_func(data, ksp)

        return self._safe_squeeze(ret)

    def _op_sense_host(self, data, ksp=None):
        if self.smaps is None:
            raise RuntimeError("SENSE path called without smaps.")
        B, C, T, XYZ = self.n_batchs, self.n_coils, self.n_trans, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)

        if ksp is None:
            ksp = np.empty((B, C, NZ, NS), dtype=self.cpx_dtype)
        ksp = ksp.reshape((B * C, NZ * NS))
        n_call = (B * C) // T

        if self.async_transfer and n_call > 1:
            ret = self._op_sense_host_async(data, ksp)
            if ret is not None:
                return ret

        dataf = data.reshape((B, *XYZ))
        coil_img_d = cp.empty((T, *XYZ), dtype=self.cpx_dtype)
        data_batched = cp.empty((T, *XYZ), dtype=self.cpx_dtype)
        for i in range(n_call):
            idx_coils = self._bc_chunks[i] % C
            idx_batch = self._bc_chunks[i] // C
            # Send the n_trans coils to gpu
            data_batched.set(dataf[idx_batch].reshape((T, *XYZ)))
            # Apply Smaps
            if not self.smaps_cached:
                coil_img_d.set(self.smaps[idx_coils].reshape((T, *XYZ)))
            else:
                cp.copyto(coil_img_d, self.smaps[idx_coils])
            coil_img_d *= data_batched
            # FFT along Z axis (last)
            coil_img_d = self._fftz(coil_img_d)
            coil_img_d = coil_img_d.reshape((T, *XYZ))
            tmp = coil_img_d[..., self.z_index]
            tmp = cp.moveaxis(tmp, -1, 1)
            tmp = tmp.reshape(T * NZ, *XYZ[:2])
            # After reordering, apply 2D NUFFT
            ksp_batched = self.operator._op_calibless_device(cp.ascontiguousarray(tmp))
            ksp_batched *= self.inv_norm_factor
            ksp_batched = ksp_batched.reshape(T, NZ, NS)
            ksp_batched = ksp_batched.reshape(T, NZ * NS)
            ksp[i * T : (i + 1) * T] = ksp_batched.get()
        ksp = ksp.reshape((B, C, NZ * NS))
        return ksp

    def _fft_gather_op(self, coil_img, tmp_buf, ksp_buf):
        """FFT along Z, gather the sampled z-planes, and apply the 2D NUFFT.

        Shared compute-stream step of the SENSE and calibrationless async
        forward pipelines: ``coil_img`` already holds the (optionally
        SENSE-weighted) per-chunk image; ``tmp_buf``/``ksp_buf`` are the
        pipeline's preallocated scratch/output buffers for this
        double-buffer slot, reused every chunk instead of being
        reallocated.
        """
        T, XYZ = self.n_trans, self.shape
        NZ, NS = len(self.z_index), len(self._samples2d)
        fft_out = self._fftz(coil_img).reshape((T, *XYZ))
        tmp = cp.moveaxis(fft_out[..., self.z_index], -1, 1).reshape(T * NZ, *XYZ[:2])
        cp.copyto(tmp_buf, tmp)
        ksp_out = self.operator._op_calibless_device(tmp_buf, ksp_buf)
        ksp_out *= self.inv_norm_factor
        return ksp_out.reshape(T, NZ * NS)

    def _op_sense_host_async(self, data, ksp):
        """Pipelined (double-buffered) forward SENSE op for host data.

        Mirrors ``MRICufiNUFFT._op_sense_host_async``: registers ``data``/
        ``ksp`` in place and overlaps H2D/compute/D2H via the underlying
        2D operator's dedicated streams. Compute per chunk additionally
        includes the Z-FFT and z-plane gather, which stay on the default
        (compute) stream. Returns None (caller falls back to the
        synchronous loop) if the arrays cannot be page-locked.
        """
        B, C, T, XYZ = self.n_batchs, self.n_coils, self.n_trans, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)
        n_call = (B * C) // T

        dataf = self.operator._register_contiguous(data, shape=(B, *XYZ))
        if dataf is None:
            return None
        if not self.operator._host_register(ksp):
            return None

        h2d_stream, d2h_stream = self.operator._get_async_streams()
        data_batched_d = [cp.empty((T, *XYZ), dtype=self.cpx_dtype) for _ in range(2)]
        coil_img_d = [cp.empty((T, *XYZ), dtype=self.cpx_dtype) for _ in range(2)]
        tmp_d = [cp.empty((T * NZ, *XYZ[:2]), dtype=self.cpx_dtype) for _ in range(2)]
        ksp_buf_d = [cp.empty((T * NZ, NS), dtype=self.cpx_dtype) for _ in range(2)]
        h2d_done = [cp.cuda.Event() for _ in range(2)]
        compute_done = [cp.cuda.Event() for _ in range(2)]

        def prefetch(i):
            if self.smaps is None:
                raise RuntimeError("SENSE path called without smaps.")
            b = i % 2
            if i >= 2:
                h2d_stream.wait_event(compute_done[b])
            idx_coils = self._bc_chunks[i] % C
            idx_batch = self._bc_chunks[i] // C
            with h2d_stream:
                data_batched_d[b].set(dataf[idx_batch].reshape((T, *XYZ)))
                if not self.smaps_cached:
                    coil_img_d[b].set(self.smaps[idx_coils].reshape((T, *XYZ)))
                else:
                    cp.copyto(coil_img_d[b], self.smaps[idx_coils])
                # Multiply here (on h2d_stream) rather than at the top of
                # the compute loop below: it then overlaps with the
                # *previous* iteration's compute on the default stream
                # instead of adding to this iteration's critical path.
                coil_img_d[b] *= data_batched_d[b]
            h2d_done[b].record(h2d_stream)

        prefetch(0)
        for i in range(n_call):
            b = i % 2
            cp.cuda.get_current_stream().wait_event(h2d_done[b])
            if i + 1 < n_call:
                prefetch(i + 1)
            ksp_out = self._fft_gather_op(coil_img_d[b], tmp_d[b], ksp_buf_d[b])
            compute_done[b].record()
            d2h_stream.wait_event(compute_done[b])
            ksp_out.get(out=ksp[i * T : (i + 1) * T], stream=d2h_stream, blocking=False)
        d2h_stream.synchronize()
        return ksp.reshape((B, C, NZ * NS))

    def _op_sense_device(self, data, ksp):
        if self.smaps is None:
            raise RuntimeError("SENSE path called without smaps.")
        B, C, T, XYZ = self.n_batchs, self.n_coils, self.n_trans, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)
        data = cp.asarray(data)
        dataf = data.reshape((B, *XYZ))
        coil_img_d = cp.empty((T, *XYZ), dtype=self.cpx_dtype)

        if ksp is None:
            ksp = cp.empty((B, C, NZ, NS), dtype=self.cpx_dtype)

        ksp = ksp.reshape((B * C, NZ * NS))
        for i in range((B * C) // T):
            idx_coils = self._bc_chunks[i] % C
            idx_batch = self._bc_chunks[i] // C

            data_batched = dataf[idx_batch].reshape((T, *XYZ))
            # Apply Smaps
            if not self.smaps_cached:
                coil_img_d.set(self.smaps[idx_coils].reshape((T, *XYZ)))
            else:
                cp.copyto(coil_img_d, self.smaps[idx_coils])
            coil_img_d *= data_batched
            # FFT along Z axis (last)
            coil_img_d = self._fftz(coil_img_d)
            coil_img_d = coil_img_d.reshape((T, *XYZ))
            tmp = coil_img_d[..., self.z_index]
            tmp = cp.moveaxis(tmp, -1, 1)
            tmp = tmp.reshape(T * NZ, *XYZ[:2])
            # After reordering, apply 2D NUFFT
            ksp_batched = self.operator._op_calibless_device(cp.ascontiguousarray(tmp))
            ksp_batched *= self.inv_norm_factor
            ksp_batched = ksp_batched.reshape(T, NZ, NS)
            ksp_batched = ksp_batched.reshape(T, NZ * NS)
            ksp[i * T : (i + 1) * T] = ksp_batched
        ksp = ksp.reshape((B, C, NZ * NS))
        return ksp

    def _op_calibless_host(self, data, ksp=None):
        B, C, T, XYZ = self.n_batchs, self.n_coils, self.n_trans, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)

        if ksp is None:
            ksp = np.zeros((B, C, NZ, NS), dtype=self.cpx_dtype)
        ksp = ksp.reshape((B * C, NZ * NS))
        n_call = (B * C) // T

        if self.async_transfer and n_call > 1:
            ret = self._op_calibless_host_async(data, ksp)
            if ret is not None:
                return ret

        coil_img_d = cp.empty((T, *XYZ), dtype=self.cpx_dtype)
        dataf = data.reshape(B * C, *XYZ)

        for i in range(n_call):
            coil_img_d.set(dataf[i * T : (i + 1) * T])
            coil_img_d = self._fftz(coil_img_d)
            coil_img_d = coil_img_d.reshape((T, *XYZ))
            tmp = coil_img_d[..., self.z_index]
            tmp = cp.moveaxis(tmp, -1, 1)
            tmp = tmp.reshape(T * NZ, *XYZ[:2])
            # After reordering, apply 2D NUFFT
            ksp_batched = self.operator._op_calibless_device(cp.ascontiguousarray(tmp))
            ksp_batched *= self.inv_norm_factor
            ksp_batched = ksp_batched.reshape(T, NZ, NS)
            ksp_batched = ksp_batched.reshape(T, NZ * NS)
            ksp[i * T : (i + 1) * T] = ksp_batched.get()

        ksp = ksp.reshape((B, C, NZ * NS))
        return ksp

    def _op_calibless_host_async(self, data, ksp):
        """Pipelined (double-buffered) forward calibrationless op for host data.

        See :meth:`_op_sense_host_async`.
        """
        B, C, T, XYZ = self.n_batchs, self.n_coils, self.n_trans, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)
        n_call = (B * C) // T

        dataf = self.operator._register_contiguous(data, shape=(B * C, *XYZ))
        if dataf is None:
            return None
        if not self.operator._host_register(ksp):
            return None

        h2d_stream, d2h_stream = self.operator._get_async_streams()
        coil_img_d = [cp.empty((T, *XYZ), dtype=self.cpx_dtype) for _ in range(2)]
        tmp_d = [cp.empty((T * NZ, *XYZ[:2]), dtype=self.cpx_dtype) for _ in range(2)]
        ksp_buf_d = [cp.empty((T * NZ, NS), dtype=self.cpx_dtype) for _ in range(2)]
        h2d_done = [cp.cuda.Event() for _ in range(2)]
        compute_done = [cp.cuda.Event() for _ in range(2)]

        def prefetch(i):
            b = i % 2
            if i >= 2:
                h2d_stream.wait_event(compute_done[b])
            coil_img_d[b].set(dataf[i * T : (i + 1) * T], stream=h2d_stream)
            h2d_done[b].record(h2d_stream)

        prefetch(0)
        for i in range(n_call):
            b = i % 2
            cp.cuda.get_current_stream().wait_event(h2d_done[b])
            if i + 1 < n_call:
                prefetch(i + 1)
            ksp_out = self._fft_gather_op(coil_img_d[b], tmp_d[b], ksp_buf_d[b])
            compute_done[b].record()
            d2h_stream.wait_event(compute_done[b])
            ksp_out.get(out=ksp[i * T : (i + 1) * T], stream=d2h_stream, blocking=False)
        d2h_stream.synchronize()
        return ksp.reshape((B, C, NZ * NS))

    def _op_calibless_device(self, data, ksp=None):
        B, C, T, XYZ = self.n_batchs, self.n_coils, self.n_trans, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)
        data = cp.asarray(data)

        if ksp is None:
            ksp = cp.zeros((B, C, NZ, NS), dtype=self.cpx_dtype)
        ksp = ksp.reshape((B * C, NZ * NS))

        dataf = data.reshape(B * C, *XYZ)

        for i in range((B * C) // T):
            coil_img_d = dataf[i * T : (i + 1) * T]
            coil_img_d = self._fftz(coil_img_d)
            coil_img_d = coil_img_d.reshape((T, *XYZ))
            tmp = coil_img_d[..., self.z_index]
            tmp = cp.moveaxis(tmp, -1, 1)
            tmp = tmp.reshape(T * NZ, *XYZ[:2])
            # After reordering, apply 2D NUFFT
            ksp_batched = self.operator._op_calibless_device(cp.ascontiguousarray(tmp))
            ksp_batched *= self.inv_norm_factor
            ksp_batched = ksp_batched.reshape(T, NZ, NS)
            ksp_batched = ksp_batched.reshape(T, NZ * NS)
            ksp[i * T : (i + 1) * T] = ksp_batched

        ksp = ksp.reshape((B, C, NZ * NS))
        return ksp

    @with_numpy_cupy
    def adj_op(self, coeffs, img=None):
        """Adjoint operator."""
        if img is not None:
            self.check_shape(image=img, ksp=coeffs)
        # Dispatch to special case.
        coeffs = auto_cast(coeffs, self.cpx_dtype)

        if self.uses_sense and is_cuda_array(coeffs):
            adj_op_func = self._adj_op_sense_device
        elif self.uses_sense:
            adj_op_func = self._adj_op_sense_host
        elif is_cuda_array(coeffs):
            adj_op_func = self._adj_op_calibless_device
        else:
            adj_op_func = self._adj_op_calibless_host

        ret = adj_op_func(coeffs, img)

        return self._safe_squeeze(ret)

    def _adj_op_sense_host(self, coeffs, img_d=None):
        if self.smaps is None:
            raise RuntimeError("SENSE path called without smaps.")
        B, C, T, XYZ = self.n_batchs, self.n_coils, self.n_trans, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)

        if img_d is None:
            img_d = cp.zeros((B, *XYZ), dtype=self.cpx_dtype)
        n_call = (B * C) // T

        if self.async_transfer and n_call > 1:
            ret = self._adj_op_sense_host_async(coeffs, img_d)
            if ret is not None:
                return ret

        coeffs_f = coeffs.reshape(B * C, NZ * NS)
        # Allocate Memory
        coil_img_d = cp.empty((T, *XYZ), dtype=self.cpx_dtype)
        smaps_batched = cp.empty((T, *XYZ), dtype=self.cpx_dtype)
        ksp_batched = cp.empty((T, NS * NZ), dtype=self.cpx_dtype)

        for i in range(n_call):
            idx_coils = self._bc_chunks[i] % C
            idx_batch = self._bc_chunks[i] // C
            if not self.smaps_cached:
                smaps_batched.set(self.smaps[idx_coils])
            else:
                smaps_batched = self.smaps[idx_coils]
            ksp_batched.set(coeffs_f[i * T : (i + 1) * T])

            tmp_adj = self.operator._adj_op_calibless_device(ksp_batched)
            tmp_adj *= self.inv_norm_factor
            tmp_adj = tmp_adj.reshape((T, NZ, *XYZ[:2]))
            tmp_adj = cp.moveaxis(tmp_adj, 1, -1)
            coil_img_d[:] = 0j
            coil_img_d[..., self.z_index] = tmp_adj
            coil_img_d = self._ifftz(coil_img_d)

            for t, b in enumerate(idx_batch):
                img_d[b, :] += coil_img_d[t] * smaps_batched[t].conj()
        img = img_d.get()
        img = img.reshape((B, 1, *XYZ))
        return img

    def _adj_gather_ifftz(self, ksp_in, tmp_buf, coil_img):
        """Apply the 2D adjoint NUFFT, scatter z-planes, and IFFT along Z.

        Shared compute-stream step of the SENSE and calibrationless async
        adjoint pipelines. ``tmp_buf`` is the pipeline's preallocated
        scratch buffer for the raw adjoint-NUFFT output (reused every
        chunk instead of being reallocated); ``coil_img`` is
        zero-filled, scattered into and IFFT'd in place, then returned.
        """
        T, XYZ = self.n_trans, self.shape
        NZ = len(self.z_index)
        tmp_adj = self.operator._adj_op_calibless_device(ksp_in, tmp_buf)
        tmp_adj *= self.inv_norm_factor
        tmp_adj = cp.moveaxis(tmp_adj.reshape((T, NZ, *XYZ[:2])), 1, -1)
        coil_img[:] = 0j
        coil_img[..., self.z_index] = tmp_adj
        return self._ifftz(coil_img)

    def _adj_op_sense_host_async(self, coeffs, img_d):
        """Pipelined (double-buffered) adjoint SENSE op for host data.

        Only the input (ksp + smaps) side is pipelined: the output
        accumulates in-place into the shared ``img_d`` across every coil,
        so a single readback after the loop is used instead of a
        per-batch D2H copy (mirrors
        ``MRICufiNUFFT._adj_op_sense_host_async``). Returns None (caller
        falls back to the synchronous loop) if it cannot be page-locked.
        """
        B, C, T, XYZ = self.n_batchs, self.n_coils, self.n_trans, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)
        n_call = (B * C) // T

        coeffs_reg = self.operator._register_contiguous(coeffs, shape=(B * C, NZ * NS))
        if coeffs_reg is None:
            return None

        h2d_stream, _ = self.operator._get_async_streams()
        ksp_batched_d = [cp.empty((T, NZ * NS), dtype=self.cpx_dtype) for _ in range(2)]
        smaps_batched_d = [cp.empty((T, *XYZ), dtype=self.cpx_dtype) for _ in range(2)]
        coil_img_d = [cp.empty((T, *XYZ), dtype=self.cpx_dtype) for _ in range(2)]
        tmp_d = [cp.empty((T * NZ, *XYZ[:2]), dtype=self.cpx_dtype) for _ in range(2)]
        h2d_done = [cp.cuda.Event() for _ in range(2)]
        compute_done = [cp.cuda.Event() for _ in range(2)]

        def prefetch(i):
            if self.smaps is None:
                raise RuntimeError("SENSE path called without smaps.")
            b = i % 2
            if i >= 2:
                h2d_stream.wait_event(compute_done[b])
            idx_coils = self._bc_chunks[i] % C
            with h2d_stream:
                ksp_batched_d[b].set(coeffs_reg[i * T : (i + 1) * T])
                if not self.smaps_cached:
                    smaps_batched_d[b].set(self.smaps[idx_coils])
                else:
                    cp.copyto(smaps_batched_d[b], self.smaps[idx_coils])
            h2d_done[b].record(h2d_stream)

        prefetch(0)
        for i in range(n_call):
            b = i % 2
            cp.cuda.get_current_stream().wait_event(h2d_done[b])
            if i + 1 < n_call:
                prefetch(i + 1)
            idx_batch = self._bc_chunks[i] // C
            coil_img_d[b] = self._adj_gather_ifftz(
                ksp_batched_d[b], tmp_d[b], coil_img_d[b]
            )
            for t, bb in enumerate(idx_batch):
                img_d[bb, :] += coil_img_d[b][t] * smaps_batched_d[b][t].conj()
            compute_done[b].record()
        img = img_d.get()
        img = img.reshape((B, 1, *XYZ))
        return img

    def _adj_op_sense_device(self, coeffs, img):
        if self.smaps is None:
            raise RuntimeError("SENSE path called without smaps.")
        B, C, T, XYZ = self.n_batchs, self.n_coils, self.n_trans, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)
        coeffs = cp.asarray(coeffs)
        coeffs_f = coeffs.reshape(B * C, NZ * NS)
        # Allocate Memory
        coil_img_d = cp.empty((T, *XYZ), dtype=self.cpx_dtype)
        if img is None:
            img = cp.zeros((B, *XYZ), dtype=self.cpx_dtype)
        smaps_batched = cp.empty((T, *XYZ), dtype=self.cpx_dtype)

        for i in range((B * C) // T):
            idx_coils = self._bc_chunks[i] % C
            idx_batch = self._bc_chunks[i] // C
            if not self.smaps_cached:
                smaps_batched.set(self.smaps[idx_coils])
            else:
                smaps_batched = self.smaps[idx_coils]
            ksp_batched = coeffs_f[i * T : (i + 1) * T]

            tmp_adj = self.operator._adj_op_calibless_device(ksp_batched)
            tmp_adj *= self.inv_norm_factor
            tmp_adj = tmp_adj.reshape((T, NZ, *XYZ[:2]))
            tmp_adj = cp.moveaxis(tmp_adj, 1, -1)
            coil_img_d[:] = 0j
            coil_img_d[..., self.z_index] = tmp_adj
            coil_img_d = self._ifftz(coil_img_d)

            for t, b in enumerate(idx_batch):
                img[b, :] += coil_img_d[t] * smaps_batched[t].conj()
        img = img.reshape((B, 1, *XYZ))
        return img

    def _adj_op_calibless_host(self, coeffs, img=None):
        B, C, T, XYZ = self.n_batchs, self.n_coils, self.n_trans, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)
        if img is None:
            img = np.zeros((B * C, *XYZ), dtype=self.cpx_dtype)
        n_call = (B * C) // T

        if self.async_transfer and n_call > 1:
            ret = self._adj_op_calibless_host_async(coeffs, img)
            if ret is not None:
                return ret

        coeffs_f = coeffs.reshape(B * C * NZ, NS)
        # Allocate Memory
        ksp_batched = cp.empty((T, NZ * NS), dtype=self.cpx_dtype)
        coil_img_d = cp.empty((T, *XYZ), dtype=self.cpx_dtype)
        TZ = T * NZ
        for i in range(n_call):
            ksp_batched = ksp_batched.reshape(TZ, NS)
            ksp_batched.set(coeffs_f[i * TZ : (i + 1) * TZ])
            tmp_adj = self.operator._adj_op_calibless_device(ksp_batched)
            tmp_adj *= self.inv_norm_factor
            tmp_adj = tmp_adj.reshape((T, NZ, *XYZ[:2]))
            tmp_adj = cp.moveaxis(tmp_adj, 1, -1)
            coil_img_d[:] = 0j
            coil_img_d[..., self.z_index] = tmp_adj
            coil_img_d = self._ifftz(coil_img_d)
            img[i * T : (i + 1) * T, ...] = coil_img_d.get()
        img = img.reshape(B, C, *XYZ)
        return img

    def _adj_op_calibless_host_async(self, coeffs, img):
        """Pipelined (double-buffered) adjoint calibrationless op for host data.

        See :meth:`_op_sense_host_async`.
        """
        B, C, T, XYZ = self.n_batchs, self.n_coils, self.n_trans, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)
        n_call = (B * C) // T
        TZ = T * NZ

        coeffs_ = self.operator._register_contiguous(coeffs, shape=(B * C * NZ, NS))
        if coeffs_ is None:
            return None
        if not self.operator._host_register(img):
            return None

        h2d_stream, d2h_stream = self.operator._get_async_streams()
        ksp_batched_d = [cp.empty((TZ, NS), dtype=self.cpx_dtype) for _ in range(2)]
        coil_img_d = [cp.empty((T, *XYZ), dtype=self.cpx_dtype) for _ in range(2)]
        tmp_d = [cp.empty((TZ, *XYZ[:2]), dtype=self.cpx_dtype) for _ in range(2)]
        h2d_done = [cp.cuda.Event() for _ in range(2)]
        compute_done = [cp.cuda.Event() for _ in range(2)]

        def prefetch(i):
            b = i % 2
            if i >= 2:
                h2d_stream.wait_event(compute_done[b])
            ksp_batched_d[b].set(coeffs_[i * TZ : (i + 1) * TZ], stream=h2d_stream)
            h2d_done[b].record(h2d_stream)

        prefetch(0)
        for i in range(n_call):
            b = i % 2
            cp.cuda.get_current_stream().wait_event(h2d_done[b])
            if i + 1 < n_call:
                prefetch(i + 1)
            coil_img_d[b] = self._adj_gather_ifftz(
                ksp_batched_d[b], tmp_d[b], coil_img_d[b]
            )
            compute_done[b].record()
            d2h_stream.wait_event(compute_done[b])
            coil_img_d[b].get(
                out=img[i * T : (i + 1) * T], stream=d2h_stream, blocking=False
            )
        d2h_stream.synchronize()
        return img.reshape(B, C, *XYZ)

    def _adj_op_calibless_device(self, coeffs, img):
        B, C, T, XYZ = self.n_batchs, self.n_coils, self.n_trans, self.shape
        NS, NZ = len(self._samples2d), len(self.z_index)
        coeffs = cp.asarray(coeffs)
        coeffs_f = coeffs.reshape(B * C * NZ, NS)
        # Allocate Memory
        if img is None:
            img = cp.zeros((B * C, *XYZ), dtype=self.cpx_dtype)
        coil_img_d = cp.empty((T, *XYZ), dtype=self.cpx_dtype)
        TZ = T * NZ
        for i in range((B * C * NZ) // TZ):
            ksp_batched = coeffs_f[i * TZ : (i + 1) * TZ]
            ksp_batched = ksp_batched.reshape(TZ, NS)
            tmp_adj = self.operator._adj_op_calibless_device(ksp_batched)
            tmp_adj *= self.inv_norm_factor
            tmp_adj = tmp_adj.reshape((T, NZ, *XYZ[:2]))
            tmp_adj = cp.moveaxis(tmp_adj, 1, -1)
            coil_img_d[:] = 0j
            coil_img_d[..., self.z_index] = tmp_adj
            coil_img_d = self._ifftz(coil_img_d)
            img[i * T : (i + 1) * T, ...] = coil_img_d
        img = img.reshape(B, C, *XYZ)
        return img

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
        # The fourier transform is orthonormal, so it's lipschizt constant is 1.
        # We only compute the lipschitz constant of the 2d underlying nufft.
        #
        tmp_op = self.operator.__class__(
            self.operator.samples,
            self.operator.shape,
            density=self.operator.density,
            smaps=None,
            n_coils=1,
            squeeze_dims=True,
        )

        x = 1j * np.random.random(self.operator.shape).astype(self.cpx_dtype)
        x += np.random.random(self.operator.shape).astype(self.cpx_dtype)

        x = cp.asarray(x)
        return power_method(
            max_iter, tmp_op, norm_func=lambda x: cp.linalg.norm(x.flatten()), x=x
        )[0]


def traj3d2stacked(samples, dim_z, n_samples=0):
    """Convert a 3D trajectory into a trajectory and the z-stack index.

    Parameters
    ----------
    samples: array-like
        3D trajectory
    dim_z: int
        Size of the z dimension
    n_samples: int, default=0
        Number of samples per shot. If 0, the shot length is determined by counting the
        unique z values.

    Returns
    -------
    tuple
        2D trajectory, z_index

    """
    samples = np.asarray(samples).reshape(-1, 3)
    z_kspace, idx = np.unique(samples[:, 2], return_index=True)
    z_kspace = z_kspace[np.argsort(idx)]
    if n_samples == 0:
        n_samples = np.prod(samples.shape[:-1]) // len(z_kspace)
    traj2D = samples[:n_samples, :2]

    z_kspace = proper_trajectory(z_kspace, "unit").flatten()
    z_index = np.round(z_kspace * dim_z + dim_z // 2).astype(np.int32)

    return traj2D, z_index


def stacked2traj3d(samples2d, z_indexes, dim_z):
    """Convert a 2D trajectory and list of z_index into a 3D trajectory.

    Note that the trajectory is flatten in the process.

    Parameters
    ----------
    samples2d: array-like
        2D trajectory
    z_indexes: array-like
        List of z_index
    dim_z: int
        Size of the z dimension

    Returns
    -------
    samples3d: array-like
        3D trajectory
    """
    z_kspace = (z_indexes - dim_z // 2) / dim_z
    # create the equivalent 3d trajectory
    kspace_locs_proper = proper_trajectory(samples2d, normalize="unit")
    nsamples = len(kspace_locs_proper)
    nz = len(z_kspace)
    kspace_locs3d = np.zeros((nz, nsamples, 3), dtype=samples2d.dtype)
    # TODO use numpy api for this ?
    for i in range(nz):
        kspace_locs3d[i, :, :2] = kspace_locs_proper
        kspace_locs3d[i, :, 2] = z_kspace[i]

    return kspace_locs3d
