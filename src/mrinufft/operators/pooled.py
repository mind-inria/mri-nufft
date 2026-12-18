"""Pooled NUFFT: the samples of several frames through the plan of one frame."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

from mrinufft._array_compat import (
    CUPY_AVAILABLE,
    Array,
    get_array_module,
    with_numpy_cupy,
)

from .base import FourierOperatorBase

if CUPY_AVAILABLE:
    import cupy as cp
    import cupyx


def _to_device(x):
    """Copy the cupy arrays of ``x`` to the current device."""
    if CUPY_AVAILABLE and isinstance(x, cp.ndarray):
        if x.device == cp.cuda.Device():
            return x
        # through pinned host memory: direct copies between devices are slow
        # without NVLink, and cupy copies only contiguous arrays between devices
        host = cupyx.empty_pinned(x.shape, x.dtype)
        with x.device, cp.cuda.Stream(non_blocking=True) as stream:
            cp.ascontiguousarray(x).get(out=host, stream=stream)
        y = cp.asarray(host)
        cp.cuda.get_current_stream().synchronize()  # before host is reused
        return y
    if isinstance(x, list | tuple):
        return type(x)(_to_device(v) for v in x)
    if isinstance(x, dict):
        return {k: _to_device(v) for k, v in x.items()}
    return x


def _clone(op: FourierOperatorBase, plan_kwargs: dict) -> FourierOperatorBase:
    """Build ``op`` again from its arguments, on the current device."""

    def copy(x):
        return _clone(x, plan_kwargs) if isinstance(x, FourierOperatorBase) else x

    args, kwargs = _to_device(op._init_args)
    args = [copy(a) for a in args]
    kwargs = {k: copy(v) for k, v in kwargs.items()}
    if getattr(type(op), "backend", None) == "cufinufft":
        kwargs |= plan_kwargs
    return type(op)(*args, **kwargs)


class _Worker:
    """An operator of one frame, on one device, with its frames."""

    def __init__(self, op, device=None, stream=None, plan_kwargs=None):
        self.op, self.device, self.stream = op, device, stream
        self.plan_kwargs = plan_kwargs or {}  # put the cufinufft plans on the device
        self.frames: list[Array] = []  # as the operator stores them
        self.ids: list[int] = []  # indices of the frames

    @contextmanager
    def on(self):
        """Make the device and the stream of the worker current."""
        with cp.cuda.Device(self.device), self.stream:
            yield
            self.stream.synchronize()  # the results are read by other threads

    def frame_ops(self):
        """Move the operator to each frame of the worker in turn."""
        for t, frame in zip(self.ids, self.frames):
            self.op.update_samples(frame, unsafe=True)
            yield t, self.op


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

    The frames can be computed in parallel, by ``n_jobs_per_gpu`` workers on
    each of ``n_gpus`` GPUs. Each worker holds a copy of the operator, built
    from the arguments ``fourier_op`` was constructed with, and the frames are
    dealt to the workers in turn. The result is gathered on the device of the
    input. The workers are threads: a backend gains from them only if it
    releases the GIL during its transforms, as cufinufft and finufft do (gpuNUFFT
    does not).

    Parameters
    ----------
    fourier_op: FourierOperatorBase
        The operator of one frame. Its samples are replaced at each call.
    samples: Array
        The samples of all the frames, of shape ``(n_frames, n_samples, ndim)``
        or ``(n_frames * n_samples, ndim)``, where ``n_samples`` is the number of
        samples of ``fourier_op``.
    n_gpus: int, default 1
        Number of GPUs, the GPUs ``0`` to ``n_gpus - 1`` as numbered by
        ``CUDA_VISIBLE_DEVICES``.
    n_jobs_per_gpu: int, default 1
        Number of frames computed at the same time on each GPU.

    Notes
    -----
    Density compensation is not supported: the density of a frame is not the
    density of all the samples.

    See Also
    --------
    :ref:`nufft-pooled`
    """

    def __init__(
        self,
        fourier_op: FourierOperatorBase,
        samples: Array,
        n_gpus: int = 1,
        n_jobs_per_gpu: int = 1,
    ):
        if fourier_op.uses_density:
            raise ValueError("Density compensation is not supported when pooling.")
        self._fourier_op = fourier_op
        self.autograd_available = fourier_op.autograd_available
        self.squeeze_dims = fourier_op.squeeze_dims
        fourier_op.squeeze_dims = False  # shapes are managed here
        self._pool = None
        self._workers = [_Worker(fourier_op)]
        if n_gpus * n_jobs_per_gpu > 1:
            if not CUPY_AVAILABLE:
                raise RuntimeError("cupy is required to compute frames in parallel.")
            self._workers = []
            for device in [g for g in range(n_gpus) for _ in range(n_jobs_per_gpu)]:
                with cp.cuda.Device(device):
                    stream = cp.cuda.Stream()
                    kw = {"gpu_device_id": device, "gpu_stream": stream.ptr}
                    with stream:
                        op = _clone(fourier_op, kw)
                    op.squeeze_dims = False
                    self._workers.append(_Worker(op, device, stream, kw))
            self._pool = ThreadPoolExecutor(len(self._workers))
        self.update_samples(samples)

    def __getattr__(self, name):
        """Delegate attribute to the operator of one frame."""
        return getattr(self._fourier_op, name)

    def _run(self, fn, *inputs):
        """Return ``fn(worker)`` of each worker, run on its device, in parallel."""

        def run(w):
            with w.on():
                return fn(w)

        if self._pool is None:
            return [fn(self._workers[0])]
        for x in inputs:  # read by the workers from other devices and streams
            _sync(x)
        return list(self._pool.map(run, self._workers))

    @property
    def samples(self) -> Array:
        """Samples of all the frames, of shape ``(n_frames * n_samples, ndim)``."""
        frames = [None] * self.n_frames
        for w in self._workers:
            for t, frame in zip(w.ids, w.frames):
                frames[t] = frame
        return _gather(frames, frames[0], get_array_module(frames[0]).concatenate)

    @samples.setter
    def samples(self, new_samples: Array):
        self.update_samples(new_samples)

    @with_numpy_cupy
    def update_samples(self, new_samples: Array, *, unsafe: bool = False):
        """Set the samples of all the frames (same number of samples per frame)."""
        K, ndim = self._fourier_op.n_samples, new_samples.shape[-1]
        if new_samples.size % (K * ndim):
            raise ValueError(f"{new_samples.shape} samples are not frames of {K}.")
        frames = new_samples.reshape(-1, K, ndim)
        for i, w in enumerate(self._workers):  # frames dealt to the workers in turn
            w.ids = list(range(i, len(frames), len(self._workers)))

        # keep each frame as the operator stores it (normalized, on its device), so
        # that moving between frames is a cheap unsafe update
        def set_frames(w):
            w.frames = []
            for t in w.ids:
                w.op.update_samples(_to_device(frames[t]), unsafe=unsafe)
                w.frames.append(w.op.samples)

        self._run(set_frames, new_samples)
        self._n_frames = len(frames)

    @property
    def n_frames(self) -> int:
        """Number of frames."""
        return self._n_frames

    @property
    def n_samples(self) -> int:
        """Number of samples of all the frames."""
        return self.n_frames * self._fourier_op.n_samples

    @property
    def density(self) -> None:
        """No density compensation."""
        return None

    @property
    def smaps(self):
        """Sensitivity maps of the operator of one frame."""
        return self._fourier_op.smaps

    @smaps.setter
    def smaps(self, new_smaps):
        if self._pool is not None:
            self._fourier_op.smaps = new_smaps
        self._run(lambda w: setattr(w.op, "smaps", _to_device(new_smaps)), new_smaps)

    @property
    def _grad_wrt_traj(self) -> bool:
        # the plans refreshed by update_samples belong to the operators of the workers
        return self._fourier_op._grad_wrt_traj

    @_grad_wrt_traj.setter
    def _grad_wrt_traj(self, value: bool):
        self._fourier_op._grad_wrt_traj = value
        for w in self._workers:
            w.op._grad_wrt_traj = value

    def _make_plan_grad(self):
        def make(w):
            kw = w.plan_kwargs if w.op.backend == "cufinufft" else {}
            w.op._make_plan_grad(**kw)

        self._run(make)

    def toggle_grad_traj(self):
        """Toggle the trajectory-gradient plans of the workers."""
        self._run(lambda w: w.op.toggle_grad_traj())

    @contextmanager
    def grad_traj_plan(self):
        """Use the trajectory-gradient plans of the workers."""
        self.toggle_grad_traj()
        yield
        self.toggle_grad_traj()

    @with_numpy_cupy
    def op(self, data, *args):
        """Forward operator: the k-space of all the frames, frame after frame."""
        B, C, K = self.n_batchs, self.n_coils, self._fourier_op.n_samples

        def run(w):
            x = _to_device(data)
            return [(t, op.op(x).reshape(B, C, K)) for t, op in w.frame_ops()]

        ksp = dict(kv for res in self._run(run, data) for kv in res)
        ksp = [ksp[t] for t in range(self.n_frames)]
        xp = get_array_module(data)
        return self._safe_squeeze(_gather(ksp, data, lambda k: xp.concatenate(k, -1)))

    @with_numpy_cupy
    def adj_op(self, coeffs, *args):
        """Adjoint operator: the sum of the images of the frames."""
        K = self._fourier_op.n_samples
        coeffs = coeffs.reshape(self.n_batchs, self.n_coils, self.n_frames, K)
        return self._sum(lambda op, y: op.adj_op(y), coeffs)

    @with_numpy_cupy
    def data_consistency(self, image_data, obs_data):
        """Gradient of the data consistency, frame by frame."""
        K = self._fourier_op.n_samples
        obs = obs_data.reshape(self.n_batchs, self.n_coils, self.n_frames, K)
        return self._sum(lambda op, y, x: op.data_consistency(x, y), obs, image_data)

    def _sum(self, fn, ksp, *arrays):
        """Sum ``fn(op, ksp_t, *arrays)`` over the frames, on the device of ``ksp``."""

        def run(w):
            arrs = _to_device(arrays)
            img = 0
            for t, op in w.frame_ops():
                img = img + fn(op, _frame(ksp, t), *arrs).reshape(self.img_full_shape)
            return img

        return self._safe_squeeze(_gather(self._run(run, ksp, *arrays), ksp, sum))

    def _op(self, image, coeffs):
        raise NotImplementedError("A pooled operator is applied with op only.")

    def _adj_op(self, coeffs, image):
        raise NotImplementedError("A pooled operator is applied with adj_op only.")


def _frame(y, t):
    """K-space of the frame ``t`` of ``y`` (``(B, C, T, K)``), on the current device."""
    return get_array_module(y).ascontiguousarray(_to_device(y[:, :, t]))


def _sync(x):
    """Wait for the work on the device of ``x`` (a cupy array)."""
    if CUPY_AVAILABLE and isinstance(x, cp.ndarray):
        x.device.synchronize()


def _gather(parts, like, reduce):
    """``reduce`` the ``parts`` of the workers, on the device of ``like``."""
    with _device_of(like):
        return reduce(_to_device(parts))


def _device_of(x):
    """Context of the device of ``x`` (none for a host array)."""
    return x.device if CUPY_AVAILABLE and isinstance(x, cp.ndarray) else nullcontext()
