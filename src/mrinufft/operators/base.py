"""
Base Fourier Operator interface.

from https://github.com/CEA-COSMIC/pysap-mri

:author: Pierre-Antoine Comby
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import partial, cached_property
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import ClassVar, Literal, overload, Any, TYPE_CHECKING
from collections.abc import Callable
import logging
import numpy as np
from numpy.typing import NDArray
import warnings

from mrinufft._array_compat import (
    Array,
    ArrayT,
    with_numpy,
    with_numpy_cupy,
    get_array_module,
    AUTOGRAD_AVAILABLE,
    DEEPINV_AVAILABLE,
    MRPRO_AVAILABLE,
    CUPY_AVAILABLE,
    is_cuda_array,
    is_host_array,
    auto_cast,
    _to_numpy_cupy,
)
from mrinufft.density import get_density
from mrinufft.extras import get_smaps

if TYPE_CHECKING:
    from mrinufft.operators.autodiff import MRINufftAutoGrad
    from mrinufft.operators.outerfaces import DeepInvPhyNufft, MRProNUFFT
    from mrinufft.operators.stacked import MRIStackedNUFFT, MRIStackedNUFFTGPU
    from mrinufft.operators.off_resonance import MRIFourierCorrected

# Mapping between numpy float and complex types.
DTYPE_R2C = {"float32": "complex64", "float64": "complex128"}


def check_backend(backend_name: str):
    """Check if a specific backend is available."""
    backend_name = backend_name.lower()
    try:
        return FourierOperatorBase.interfaces[backend_name][0]
    except KeyError as e:
        raise ValueError(f"unknown backend: '{backend_name}'") from e


def list_backends(available_only=False):
    """Return a list of backend.

    Parameters
    ----------
    available_only: bool, optional
        If True, only return backends that are available. If False, return all
        backends, regardless of whether they are available or not.
    """
    return [
        name
        for name, (available, _) in FourierOperatorBase.interfaces.items()
        if available or not available_only
    ]


# fmt: off
@overload
def get_operator(backend_name: Literal["stacked"],  wrt_data: bool= False, wrt_traj: bool = False, paired_batch: bool=False) -> partial[MRIStackedNUFFT]: ... # noqa: E501
@overload
def get_operator(backend_name: str, wrt_data: Literal[False] = False, wrt_traj: Literal[False] = False, paired_batch: bool=...) -> type[FourierOperatorBase]: ... # noqa: E501
@overload
def get_operator(backend_name: str, wrt_data: Literal[False] = False, wrt_traj: Literal[False] = False, paired_batch: bool=..., *args: Any, **kwargs: Any) -> FourierOperatorBase: ... # noqa: E501
@overload
def get_operator(backend_name: str, wrt_data: Literal[True] = True, wrt_traj: bool = ..., paired_batch: bool=...) -> partial[MRINufftAutoGrad]: ... # noqa: E501
@overload
def get_operator(backend_name: str, wrt_data: bool = ..., wrt_traj: Literal[True] = True, paired_batch: bool=...) -> partial[MRINufftAutoGrad]: ... # noqa: E501
@overload
def get_operator(backend_name: str, wrt_data: Literal[True] = True, wrt_traj: bool = ..., paired_batch: bool=..., *args: Any, **kwargs: Any) -> MRINufftAutoGrad: ... # noqa: E501
# fmt: on


def get_operator(
    backend_name: str,
    wrt_data: bool = False,
    wrt_traj: bool = False,
    paired_batch: bool = False,
    *args,
    **kwargs,
) -> (
    FourierOperatorBase
    | type[FourierOperatorBase]
    | MRIStackedNUFFT
    | partial[MRIStackedNUFFT]
    | MRINufftAutoGrad
    | partial[MRINufftAutoGrad]
):
    """Return an MRI Fourier operator interface using the correct backend.

    .. tip::

       Don't be scared of by the huge type signature, it is here to help IDEs
       and linters to understand the return type of this function.

    Parameters
    ----------
    backend_name: str
        Backend name
    wrt_data: bool, default False
        if set gradients wrt to data and images will be available.
    wrt_traj: bool, default False
        if set gradients wrt to trajectory will be available.
    paired_batch: bool, default False
        if set, the autograd will be done with paired batchs of data and smaps.

    *args, **kwargs:
        Arguments to pass to the operator constructor.

    Returns
    -------
    FourierOperator
        class or instance of class if args or kwargs are given.

    Raises
    ------
    ValueError if the backend is not available.

    Examples
    --------
    >>> from mrinufft import get_operator
    # Return a constructor for the finufft backend with autograd support for data.
    >>> nufftKlass = get_operator("finufft", wrt_data=True, wrt_traj=False)
    # create an instance of this operator with the given samples and shape
    >>> nufft = nufftKlass(samples, shape, density=True)


    Alternatively, you can create an instance directly by passing the arguments to
    ``get_operator``:

    >>> nufft = get_operator("finufft", wrt_data=True, wrt_traj=False, samples=samples,\
    shape=shape, density=True. ...)
    """
    available = True
    backend_name = backend_name.lower()
    try:
        available, operator = FourierOperatorBase.interfaces[backend_name]
    except KeyError as exc:
        if not backend_name.startswith("stacked-"):
            raise ValueError(f"backend {backend_name} does not exist") from exc
        # try to get the backend with stacked
        # Dedicated registered stacked backend (like stacked-cufinufft)
        # have be found earlier.
        backend = backend_name.split("-")[1]
        operator = get_operator("stacked")
        operator = partial(operator, backend=backend)

    if not available:
        raise ValueError(
            f"backend {backend_name} found, but dependencies are not met."
            f" ``pip install mri-nufft[{backend_name}]`` may solve the issue."
        )

    if args or kwargs:
        operator = operator(*args, **kwargs)

    if wrt_data or wrt_traj:
        if isinstance(operator, partial):
            raise ValueError("Cannot create autograd of a partial operator.")
        if isinstance(operator, FourierOperatorBase):
            operator = operator.make_autograd(
                wrt_data=wrt_data, wrt_traj=wrt_traj, paired_batch=paired_batch
            )
        else:  # instance will be created later
            operator = partial(operator.with_autograd, wrt_data, wrt_traj, paired_batch)

    return operator


class FourierOperatorBase(ABC):
    """Base Fourier Operator class.

    Every (Linear) Fourier operator inherits from this class,
    to ensure that we have all the functions rightly implemented.
    """

    interfaces: dict[str, tuple[bool, type[FourierOperatorBase]]] = {}
    autograd_available: bool = False

    backend: ClassVar[str]
    available: ClassVar[bool]
    # If a Toeplitz kernel can be computed for any weights, with ``_adj_op``.
    _has_weighted_toeplitz: ClassVar[bool] = True

    #: Backend-specific low-level NUFFT object, when the backend has one.
    raw_op: Any

    def __init__(self, *args, **kwargs):
        if not self.available:
            raise RuntimeError(f"'{self.backend}' backend is not available.")
        self._smaps: NDArray | None = None
        self._density: NDArray[np.floating] | None = None
        self._toeplitz_kernel: Array | None = None
        self._toeplitz_sources: tuple | None = None
        self._n_coils = 1
        self._n_batchs = 1
        self.n_trans = 1
        self.squeeze_dims = False

        self._density_method: Callable[..., NDArray] | None = None
        self._grad_wrt_data = False
        self._grad_wrt_traj = False
        self._grad_wrt_field_map = False

    def __init_subclass__(cls: type[FourierOperatorBase]):
        """Register the class in the list of available operators."""
        super().__init_subclass__()
        available: Callable[..., bool] | bool = getattr(cls, "available", True)
        if callable(available):
            available = available()
        if backend := getattr(cls, "backend", None):
            cls.interfaces[backend] = (available, cls)

    @property
    def log(self) -> logging.Logger:
        """Logger for this operator instance, named after its defining module."""
        return logging.getLogger(type(self).__module__)

    def check_shape(self, *, image=None, ksp=None):
        """
        Validate the shapes of the image or k-space data against operator shapes.

        Parameters
        ----------
        image : NDArray, optional
            If passed, the shape of image data will be checked.

        ksp : NDArray or object, optional
            If passed, the shape of the k-space data will be checked.

        Raises
        ------
        ValueError
            If the shape of the provided image does not match the expected operator
            shape, or if the number of k-space samples does not match the expected
            number of samples.
        """
        if image is not None:
            image_shape = image.shape[-len(self.shape) :]
            if image_shape != self.shape:
                raise ValueError(
                    f"Image shape {image_shape} is not compatible "
                    f"with the operator shape {self.shape}"
                )

        if ksp is not None:
            kspace_shape = ksp.shape[-1]
            if kspace_shape != self.n_samples:
                raise ValueError(
                    f"Kspace samples {kspace_shape} is not compatible "
                    f"with the operator samples {self.n_samples}"
                )
        if image is None and ksp is None:
            raise ValueError("Nothing to check, provides image or ksp arguments")

    def _safe_squeeze(self, arr):
        """Squeeze the first two dimensions of shape of the operator."""
        if self.squeeze_dims:
            try:
                arr = arr.squeeze(axis=1)
            except ValueError:
                pass
            try:
                arr = arr.squeeze(axis=0)
            except ValueError:
                pass
        return arr

    @abstractmethod
    def op(self, data: ArrayT) -> ArrayT:
        """Compute operator transform.

        Parameters
        ----------
        data: NDArray
            input as array.

        Returns
        -------
        result: NDArray
            operator transform of the input.
        """
        pass

    @abstractmethod
    def adj_op(self, coeffs: ArrayT) -> ArrayT:
        """Compute adjoint operator transform.

        Parameters
        ----------
        x: NDArray
            input data array.

        Returns
        -------
        results: NDArray
            adjoint operator transform.
        """
        pass

    @abstractmethod
    def _op(self, image: NDArray, coeffs: NDArray) -> None:
        """Low level operator implementation."""

    @abstractmethod
    def _adj_op(self, coeffs: NDArray, image: NDArray) -> None:
        """Low level adjoint operator implementation."""

    def _single_transform(self) -> AbstractContextManager:
        """Context in which ``_op`` and ``_adj_op`` run a single transform.

        To be overridden by backends whose plans always run ``n_trans`` of them.
        """
        return nullcontext()

    @with_numpy_cupy
    def gram_op(self, data: ArrayT, toeplitz: bool = True) -> ArrayT:
        """Compute the Gram operator of the NUFFT.

        Parameters
        ----------
        data: NDArray
            Input data array.

        toeplitz: bool, default True
            If True, use the Toeplitz method to compute the Gram operator.
            If False, compute it using the direct method.

        Returns
        -------
        NDArray
            Result of the Gram operator.
        """
        self.check_shape(image=data)
        data = auto_cast(data, self.cpx_dtype)
        if not toeplitz:
            return self.adj_op(self.op(data))

        if self.uses_sense:
            ret = self._gram_op_sense(data)
        else:
            ret = self._gram_op_calibless(data)
        return self._safe_squeeze(ret)

    def _gram_op_sense(self, data):
        """Compute the Gram operator with sensitivity maps."""
        if self.smaps is None:
            raise RuntimeError("SENSE path called without smaps.")
        xp = get_array_module(data)
        B, C, XYZ = self.n_batchs, self.n_coils, self.shape
        data = data.reshape(B, *XYZ)
        gram_img = xp.zeros((B, 1, *XYZ), dtype=self.cpx_dtype)
        for b in range(B):
            for c in range(C):
                coil_smap = self.smaps[c].reshape(*XYZ)
                img_coil = data[b] * coil_smap
                gram_img_coil = self._gram_op_toeplitz_raw(img_coil)
                gram_img[b] += coil_smap.conj() * gram_img_coil.reshape(*XYZ)
        return gram_img

    def _gram_op_calibless(self, data):
        """Compute the Gram operator without sensitivity maps."""
        ...
        xp = get_array_module(data)
        B, C, XYZ = self.n_batchs, self.n_coils, self.shape

        dataf = data.reshape(B * C, *XYZ)
        ret = xp.empty_like(dataf)  # every element is overwritten in the loop
        for i in range(B * C):
            ret[i] = self._gram_op_toeplitz_raw(dataf[i].reshape(*XYZ))
        return ret.reshape(B, C, *XYZ)

    def _gram_op_toeplitz_raw(self, data) -> NDArray:
        from .toeplitz import apply_toeplitz_kernel

        self._update_toeplitz_kernel()
        return apply_toeplitz_kernel(data, self._toeplitz_kernel)  # type: ignore

    def data_consistency(self, image_data: ArrayT, obs_data: ArrayT) -> ArrayT:
        """Compute the gradient data consistency.

        This is the naive implementation using adj_op(op(x)-y).
        Specific backend can (and should!) implement a more efficient version.
        """
        # ty does not yet check the body once per ArrayT constraint.
        residual = self.op(image_data) - obs_data
        return self.adj_op(residual)  # ty: ignore[invalid-explicit-return]

    def with_off_resonance_correction(
        self,
        readout_time: NDArray,
        b0_map: NDArray | None = None,
        r2star_map: NDArray | None = None,
        mask: NDArray | None = None,
        interpolator: str | dict | tuple[NDArray, NDArray] = "svd",
    ) -> MRIFourierCorrected:
        """Return a new operator with Off Resonnance Correction."""
        from .off_resonance import MRIFourierCorrected

        return MRIFourierCorrected(
            self, b0_map, readout_time, r2star_map, mask, interpolator
        )

    def compute_toeplitz_kernel(self) -> Array:
        """Compute the Toeplitz kernel and set it."""
        from .toeplitz import compute_toeplitz_kernel

        self._toeplitz_kernel = compute_toeplitz_kernel(self, self.density)
        self._toeplitz_sources = (self.samples, self.density)
        return self._toeplitz_kernel

    def _update_toeplitz_kernel(self) -> None:
        """Compute the Toeplitz kernel if needed.

        That is if there is none, or if the samples or the density have been set since
        it was computed. Changing the content of these arrays without setting them is
        not detected.
        """
        if self._toeplitz_kernel is not None:
            if self._toeplitz_sources is None:
                return
            samples, density = self._toeplitz_sources
            if samples is self.samples and density is self.density:
                return
        self.compute_toeplitz_kernel()

    def compute_smaps(
        self,
        method: NDArray | Callable[..., NDArray] | str | dict[str, Any] | None = None,
    ):
        """Compute the sensitivity maps and set it.

        Parameters
        ----------
        method: callable or dict or array
            The method to use to compute the sensitivity maps.
            If an array, it should be of shape (NCoils,XYZ) and will be used as is.
            If a dict, it should have a key 'name', to determine which method to use.
            other items will be used as kwargs.
            If a callable, it should take the samples and the shape as input.
            Note that this callable function should also hold the k-space data
            (use funtools.partial)
        """
        # ty does not narrow the captures below precisely enough.
        kwargs: dict[str, Any] = {}
        method_: Callable[..., NDArray]
        match method:
            case None:
                self.smaps = None
                return
            case arr if is_host_array(arr) or (CUPY_AVAILABLE and is_cuda_array(arr)):
                arr = _to_numpy_cupy([arr])[0][0]
                self.smaps = arr.reshape(self.n_coils, *self.shape)
                return
            case {"name": str(name), **kwargs}:  # ty: ignore[invalid-assignment]
                method_ = get_smaps(name)
            case str():
                method_ = get_smaps(method)
            case method_ if callable(method_):  # ty: ignore[invalid-assignment]
                pass
            case _:
                raise ValueError(f"Unknown smaps method: {method}")
        smaps = method_(
            self.samples,
            self.shape,
            density=self.density,
            backend=self.backend,
            **kwargs,
        )
        self.smaps = smaps.reshape(self.n_coils, *self.shape)

    def make_linops(self, *, cupy: bool = False):
        """Create a Scipy Linear Operator from the NUFFT operator.

        We add a _nufft private attribute with the current operator.

        Parameters
        ----------
        cupy: bool, default False
            If True, create a Cupy Linear Operator

        See Also
        --------
        - https://docs.cupy.dev/en/stable/reference/generated/cupyx.scipy.sparse.linalg.LinearOperator.html
        - https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.LinearOperator.html
        """
        from mrinufft.operators.outerfaces import make_scipy_linop

        return make_scipy_linop(self, cupy=cupy)

    def make_deepinv_phy(self, *args, **kwargs) -> DeepInvPhyNufft:
        """Make a new DeepInv Physics with NUFFT operator.

        Parameters
        ----------
        wrt_data : bool, optional
            If the gradient with respect to the data is computed, default is true

        wrt_traj : bool, optional
            If the gradient with respect to the trajectory is computed, default is false

        paired_batch : int, optional
            If provided, specifies batch size for varying data/smaps pairs.
            Default is None, which means no batching

        viewed_as_real : bool, optional
            If True, the DeepInverse physics wrapper accepts and returns
            real-view tensors with a final dimension of size 2 representing
            the real and imaginary parts. Default is False.

        Returns
        -------
        torch.nn.module
            A NUFFT operator with autodiff capabilities.

        Raises
        ------
        ValueError
            If autograd is not available.


        """
        if not (DEEPINV_AVAILABLE & AUTOGRAD_AVAILABLE):
            raise ValueError("DeepInv not available, ensure deepinv is installed.")
        if not self.autograd_available:
            raise ValueError("Backend does not support auto-differentiation.")

        from mrinufft.operators.outerfaces import DeepInvPhyNufft

        viewed_as_real = kwargs.pop("viewed_as_real", False)

        autograd_nufft = self.make_autograd(*args, **kwargs)
        return DeepInvPhyNufft(autograd_nufft, viewed_as_real=viewed_as_real)

    def make_mrpro(self) -> MRProNUFFT:
        """Wrap this operator as an MRPro linear operator.

        The operator accepts complex Torch tensors with image shape
        ``(n_batchs, 1 if uses_sense else n_coils, *shape)`` and k-space
        shape ``(n_batchs, n_coils, n_samples)``, even when ``squeeze_dims``
        is enabled. MRPro supplies gradients with respect to the input data
        using the adjoint; trajectory and sensitivity-map gradients are not
        supported.

        Density compensation must be disabled because a weighted adjoint is
        not the mathematical adjoint of the forward operator. Moving the MRPro
        wrapper to another device does not move the underlying NUFFT plan.

        Returns
        -------
        mrpro.operators.LinearOperator
            An MRPro operator exposing forward, adjoint, and composition.

        Raises
        ------
        ImportError
            If MRPro is not installed.
        ValueError
            If density compensation is enabled.
        """
        if not MRPRO_AVAILABLE:
            raise ImportError("MRPro is required; install it with 'pip install mrpro'.")
        from mrinufft.operators.outerfaces import MRProNUFFT

        return MRProNUFFT(self)

    def make_autograd(
        self,
        *,
        wrt_data: bool = True,
        wrt_traj: bool = False,
        paired_batch: bool = False,
    ) -> MRINufftAutoGrad:
        """Make a new Operator with autodiff support.

        Parameters
        ----------
        wrt_data : bool, optional
            If the gradient with respect to the data is computed, default is true
        wrt_traj : bool, optional
            If the gradient with respect to the trajectory is computed, default is false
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
            self, wrt_data=wrt_data, wrt_traj=wrt_traj, paired_batch=paired_batch
        )

    def compute_density(
        self, method: Callable[..., NDArray] | bool | None | str | dict[str, Any] = None
    ):
        """Compute the density compensation weights and set it.

        Parameters
        ----------
        method: str or callable or array or dict or bool
            The method to use to compute the density compensation.

            - If a string, the method should be registered in the density registry.
            - If a callable, it should take the samples and the shape as input.
            - If a dict, it should have a key 'name', to determine which method to use.
              other items will be used as kwargs.
            - If an array, it should be of shape (Nsamples,).
            - If `True`, the method `pipe` is chosen as default estimation method.

        Notes
        -----
        The density is cast to the precision of the operator.

        The "pipe" method is only available for the following backends:
        `tensorflow`, `finufft`, `cufinufft`, `gpunufft`, `torchkbnufft-cpu`
        and `torchkbnufft-gpu`.
        """
        # ty does not narrow the captures below precisely enough.
        kwargs: dict[str, Any] = {}
        method_: Callable[..., NDArray]
        match method:
            case arr if is_host_array(arr) or (CUPY_AVAILABLE and is_cuda_array(arr)):
                self._density = auto_cast(arr, self.dtype)
                return
            case None | False:
                self._density = None
                return
            case True | "pipe":
                method_ = get_density("pipe")
                kwargs["backend"] = self.backend
            case {"name": str(name), **kwargs}:  # ty: ignore[invalid-assignment]
                if name == "pipe" and "backend" not in kwargs:
                    kwargs["backend"] = self.backend
                method_ = get_density(name)
            case str():
                method_ = get_density(method)
            case method_ if callable(method_):  # ty: ignore[invalid-assignment]
                pass
            case _:
                raise ValueError(f"Unknown density method: {method}")

        self.density = method_(self.samples, self.shape, **kwargs)
        if self._density_method is None:
            self._density_method = partial(method_, **kwargs)

    def get_lipschitz_cst(self, max_iter=10) -> np.floating | NDArray[np.floating]:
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
        n_coils = self.n_coils
        n_batchs = self.n_batchs
        smaps = self.smaps
        squeeze_dims = self.squeeze_dims

        # Iterate on n_trans independent images: the plans transform n_trans
        # images per call, and with fewer the batched loops never run.
        self.smaps = None
        self.n_coils = self.n_trans
        self.n_batchs = 1
        self.squeeze_dims = True

        x = np.random.random((self.n_trans, *self.shape)).astype(self.cpx_dtype)
        lipschitz_cst, _ = power_method(max_iter, self, x=x)

        # restore coil setup
        self.n_coils = n_coils
        self.n_batchs = n_batchs
        self.smaps = smaps
        self.squeeze_dims = squeeze_dims

        return lipschitz_cst

    @overload
    def pinv_solver(
        self,
        kspace_data: ArrayT,
        optim: str = "lsqr",
        *,
        callback: None = None,
        **kwargs: Any,
    ) -> ArrayT: ...
    @overload
    def pinv_solver(
        self,
        kspace_data: ArrayT,
        optim: str = "lsqr",
        *,
        callback: Callable[..., Any],
        **kwargs: Any,
    ) -> tuple[ArrayT, list[Any]]: ...
    def pinv_solver(self, kspace_data, optim="lsqr", **kwargs):
        """
        Solves the linear system Ax = y.

        It uses a least-square optimization solver,

        Parameters
        ----------
        kspace_data: NDArray
            The k-space data to reconstruct.
        optim: str, default "lsqr"
            name of the least-square optimizer to use.

        **kwargs:
            Extra arguments to pass to the least-square optimizer.

        Returns
        -------
        NDArray
            Reconstructed image
        """
        from mrinufft.extras import get_optimizer

        return get_optimizer(optim)(operator=self, kspace_data=kspace_data, **kwargs)

    @property
    def uses_sense(self):
        """Return True if the operator uses sensitivity maps."""
        return self._smaps is not None

    @property
    def uses_density(self):
        """Return True if the operator uses density compensation."""
        return self.density is not None

    @property
    def ndim(self):
        """Number of dimensions in image space of the operator."""
        return len(self._shape)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the image space of the operator."""
        return self._shape

    @shape.setter
    def shape(self, shape: tuple[int, ...]):
        self._shape = tuple(int(i) for i in shape)

    @property
    def n_coils(self) -> int:
        """Number of coils for the operator."""
        return self._n_coils

    @n_coils.setter
    def n_coils(self, n_coils):
        if n_coils < 1 or not int(n_coils) == n_coils:
            raise ValueError(f"n_coils should be a positive integer, {type(n_coils)}")
        self._n_coils = int(n_coils)

    @property
    def n_batchs(self):
        """Number of coils for the operator."""
        return self._n_batchs

    @n_batchs.setter
    def n_batchs(self, n_batchs):
        if n_batchs < 1 or not int(n_batchs) == n_batchs:
            raise ValueError(f"n_batchs should be a positive integer, {type(n_batchs)}")
        self._n_batchs = int(n_batchs)

    @property
    def img_full_shape(self) -> tuple[int, ...]:
        """Full image shape with batch and coil dimensions."""
        return (self.n_batchs, (1 if self.uses_sense else self.n_coils)) + self.shape

    @property
    def ksp_full_shape(self) -> tuple[int, int, int]:
        """Full kspace shape with batch and coil dimensions."""
        return (self.n_batchs, self.n_coils, self.n_samples)

    @property
    def smaps(self):
        """Sensitivity maps of the operator."""
        return self._smaps

    @smaps.setter
    def smaps(self, new_smaps):
        if new_smaps is None:
            self._smaps = None
            return

        if not isinstance(new_smaps, np.ndarray):
            raise ValueError("Smaps should be an array")
        C = new_smaps.shape[0]
        XYZ = new_smaps.shape[1:]

        # working with internal value for efficiency
        if XYZ != self._shape:
            raise ValueError("Smaps should match image shape.")
        if C != self._n_coils:
            self._n_coils = C
            self.log.warning("updating number of coils via Smaps.")
        self._smaps = new_smaps

    @property
    def density(self) -> NDArray[np.floating] | None:
        """Density compensation of the operator."""
        return self._density

    @density.setter
    def density(self, new_density: NDArray[np.floating] | None):
        if new_density is None:
            self._density = None
        elif len(new_density) != self.n_samples:
            raise ValueError("Density and samples should have the same length")
        else:
            # A new view, for `_update_toeplitz_kernel` to detect ``op.density *= w``,
            # which sets the same array.
            self._density = auto_cast(new_density, self.dtype)[...]

    @property
    def dtype(self):
        """Return floating precision of the operator."""
        return self._dtype

    @dtype.setter
    def dtype(self, new_dtype):
        self._dtype = np.dtype(new_dtype)

    @property
    def cpx_dtype(self):
        """Return complex floating precision of the operator."""
        return np.dtype(DTYPE_R2C[str(self.dtype)])

    @property
    def samples(self) -> Array:
        """Return the samples used by the operator."""
        return self._samples

    @samples.setter
    def samples(self, new_samples: Array):
        self.update_samples(new_samples)

    def update_samples(self, new_samples: Array, *, unsafe: bool = False):
        """Update the samples of the NUFFT operator.

        Parameters
        ----------
        new_samples: np.ndarray or GPUArray
            The new samples location of shape ``Nsamples x N_dimensions``.
        unsafe: bool, default False
            If True, the original array is used directly without any checks.
            This should be used with caution as it might lead to unexpected behavior.

        Notes
        -----
        If unsafe is True, the new_samples should be of shape (Nsamples, N_dimensions),
        F-ordered (column-major) and in the range [-pi, pi]. If not, this will lead to
        unexpected behavior. You have been warned.

        If unsafe is False, this is automatically handled.
        """
        self._samples = new_samples[...]

    @property
    def n_samples(self) -> int:
        """Return the number of samples used by the operator."""
        return np.prod(self.samples.shape[:-1])

    @cached_property
    def norm_factor(self) -> float:
        """Normalization factor of the operator."""
        # A Python float, so that scaling float32 data does not promote it.
        return float(np.sqrt(np.prod(self.shape) * (2 ** len(self.shape))))

    @cached_property
    def inv_norm_factor(self) -> float:
        """Reciprocal of :attr:`norm_factor`, cached for the operator lifetime.

        ``shape`` is fixed at construction, so the normalization is constant;
        caching turns the per-call ``1 / norm_factor`` (a property recompute
        plus a division) into a single stored reciprocal-multiply.
        """
        return 1.0 / self.norm_factor

    def __repr__(self):
        """Return info about the Fourier operator."""
        return (
            f"{self.__class__.__name__}(\n"
            f"  shape: {self.shape}\n"
            f"  n_coils: {self.n_coils}\n"
            f"  n_samples: {self.n_samples}\n"
            f"  uses_sense: {self.uses_sense}\n"
            ")"
        )

    @classmethod
    def with_autograd(
        cls,
        wrt_data=True,
        wrt_traj=False,
        paired_batch=False,
        *args,
        **kwargs,
    ):
        """Return a Fourier operator with autograd capabilities."""
        return cls(*args, **kwargs).make_autograd(
            wrt_data=wrt_data,
            wrt_traj=wrt_traj,
            paired_batch=paired_batch,
        )


class FourierOperatorSimple(FourierOperatorBase):
    """Base class With simple implementation for  NUFFT operator.

    The NUFFT operation will be done sequentially and looped over coils and batches.

    Parameters
    ----------
    samples: NDArray
        The samples used by the operator.
    shape: tuple
        The shape of the image space (in 2D or 3D)
    density: bool or NDArray
        If True, the density compensation is estimated from the samples.
        If False, no density compensation is applied.
        If NDArray, the density compensation is applied from the array.
    n_coils: int
        The number of coils.
    smaps: NDArray
        The sensitivity maps.
    raw_op: object
        An object implementing the NUFFT API. Ut should be responsible to compute a
        single type 1 /type 2 NUFFT.
    """

    @cached_property
    def _bc_chunks(self) -> np.ndarray:
        """Precomputed ``(batch, coil)`` index chunks, one row per ``n_trans`` slice.

        ``n_batchs``/``n_coils``/``n_trans`` are fixed for the operator's
        lifetime, so the ``arange(B*C).reshape(-1, T)`` used to derive the
        per-chunk coil/batch indices in the sense loops is computed once
        instead of on every call.
        """
        B, C, T = self.n_batchs, self.n_coils, self.n_trans
        return np.arange(B * C).reshape(-1, T)

    def __init__(
        self,
        samples,
        shape,
        density=False,
        n_coils=1,
        n_batchs=1,
        n_trans=1,
        smaps=None,
        raw_op=None,
        squeeze_dims=True,
    ):
        super().__init__()

        self.shape = shape

        # we will access the samples by their coordinate first.
        self._samples = samples.reshape(-1, len(shape))
        self.dtype = self.samples.dtype
        if n_coils < 1:
            raise ValueError("n_coils should be ≥ 1")
        self.n_coils = n_coils
        self.n_batchs = n_batchs
        self.n_trans = n_trans
        self.squeeze_dims = squeeze_dims

        # Density Compensation Setup
        self.compute_density(density)
        # Multi Coil Setup
        self.compute_smaps(smaps)

        self.raw_op = raw_op

    def op(self, data, ksp=None):
        r"""Non Cartesian MRI forward operator.

        Parameters
        ----------
        data: NDArray
        The uniform (2D or 3D) data in image space.

        Returns
        -------
        Results array on the same device as data.

        Notes
        -----
        this performs for every coil \ell:
        ..math:: \mathcal{F}\mathcal{S}_\ell x
        """
        self.check_shape(image=data, ksp=ksp)
        # sense
        data = auto_cast(data, self.cpx_dtype)

        if self.uses_sense:
            ret = self._op_sense(data, ksp)
        # calibrationless or monocoil.
        else:
            ret = self._op_calibless(data, ksp)
        ret *= self.inv_norm_factor

        ret = self._safe_squeeze(ret)
        return ret

    def _op_sense(self, data, ksp=None):
        if self.smaps is None:
            raise RuntimeError("SENSE path called without smaps.")
        T, B, C = self.n_trans, self.n_batchs, self.n_coils
        K, XYZ = self.n_samples, self.shape
        dataf = data.reshape((B, *XYZ))
        xp = get_array_module(data)
        if ksp is None:
            ksp = xp.empty((B * C, K), dtype=self.cpx_dtype)
        chunks = self._bc_chunks
        for i in range(B * C // T):
            idx_coils = chunks[i] % C
            idx_batch = chunks[i] // C
            coil_img = xp.asarray(self.smaps[idx_coils]).reshape((T, *XYZ))
            coil_img *= dataf[idx_batch]
            self._op(coil_img, ksp[i * T : (i + 1) * T])
        ksp = ksp.reshape((B, C, K))
        return ksp

    def _op_calibless(self, data, ksp=None):
        T, B, C = self.n_trans, self.n_batchs, self.n_coils
        K, XYZ = self.n_samples, self.shape
        if ksp is None:
            xp = get_array_module(data)
            ksp = xp.empty((B * C, K), dtype=self.cpx_dtype)
        dataf = np.reshape(data, (B * C, *XYZ))
        for i in range((B * C) // T):
            self._op(
                dataf[i * T : (i + 1) * T],
                ksp[i * T : (i + 1) * T],
            )
        ksp = ksp.reshape((B, C, K))
        return ksp

    def _op(self, image, coeffs):
        self.raw_op.op(coeffs, image)

    def adj_op(self, coeffs, img=None):
        """Non Cartesian MRI adjoint operator.

        Parameters
        ----------
        coeffs: np.array or GPUArray

        Returns
        -------
        Array in the same memory space of coeffs. (ie on cpu or gpu Memory).
        """
        self.check_shape(image=img, ksp=coeffs)
        coeffs = auto_cast(coeffs, self.cpx_dtype)
        if self.uses_sense:
            ret = self._adj_op_sense(coeffs, img)
        # calibrationless or monocoil.
        else:
            ret = self._adj_op_calibless(coeffs, img)
        ret *= self.inv_norm_factor
        return self._safe_squeeze(ret)

    def _adj_op_sense(self, coeffs, img=None):
        if self.smaps is None:
            raise RuntimeError("SENSE path called without smaps.")
        T, B, C = self.n_trans, self.n_batchs, self.n_coils
        K, XYZ = self.n_samples, self.shape
        xp = get_array_module(coeffs)
        if img is None:
            img = xp.zeros((B, *XYZ), dtype=self.cpx_dtype)
        coeffs_flat = coeffs.reshape((B * C, K))
        img_batched = xp.zeros((T, *XYZ), dtype=self.cpx_dtype)
        chunks = self._bc_chunks
        for i in range(B * C // T):
            idx_coils = chunks[i] % C
            idx_batch = chunks[i] // C
            self._adj_op(coeffs_flat[i * T : (i + 1) * T], img_batched)
            img_batched *= xp.asarray(self.smaps[idx_coils].conj())
            for t, b in enumerate(idx_batch):
                img[b] += img_batched[t]
        img = img.reshape((B, 1, *XYZ))
        return img

    def _adj_op_calibless(self, coeffs, img=None):
        T, B, C = self.n_trans, self.n_batchs, self.n_coils
        K, XYZ = self.n_samples, self.shape
        xp = get_array_module(coeffs)
        if img is None:
            img = xp.empty((B * C, *XYZ), dtype=self.cpx_dtype)
        coeffs_f = coeffs.reshape((B * C, K))
        for i in range((B * C) // T):
            self._adj_op(coeffs_f[i * T : (i + 1) * T], img[i * T : (i + 1) * T])

        img = img.reshape((B, C, *XYZ))
        return img

    def _adj_op(self, coeffs, image):
        if self.density is not None:
            coeffs_ = coeffs * self.density
        else:
            coeffs_ = coeffs
        self.raw_op.adj_op(coeffs_, image)

    def data_consistency(self, image_data, obs_data):
        """Compute the gradient data consistency.

        This mixes the op and adj_op method to perform F_adj(F(x-y))
        on a per coil basis. By doing the computation coil wise,
        it uses less memory than the naive call to adj_op(op(x)-y)

        Parameters
        ----------
        image: array
            Image on which the gradient operation will be evaluated.
            N_coil x Image shape is not using sense.
        obs_data: array
            Observed data.
        """
        if self.uses_sense:
            return self._safe_squeeze(self._grad_sense(image_data, obs_data))
        return self._safe_squeeze(self._grad_calibless(image_data, obs_data))

    def _grad_sense(self, image_data, obs_data):
        if self.smaps is None:
            raise RuntimeError("SENSE path called without smaps.")
        T, B, C = self.n_trans, self.n_batchs, self.n_coils
        K, XYZ = self.n_samples, self.shape

        xp = get_array_module(image_data)
        dataf = image_data.reshape((B, *XYZ))
        obs_dataf = obs_data.reshape((B * C, K))
        grad = xp.zeros_like(dataf)

        coil_ksp = xp.empty((T, K), dtype=self.cpx_dtype)
        inv_norm = self.inv_norm_factor
        chunks = self._bc_chunks
        for i in range(B * C // T):
            idx_coils = chunks[i] % C
            idx_batch = chunks[i] // C
            coil_img = xp.asarray(self.smaps[idx_coils]).reshape((T, *XYZ))
            coil_img *= dataf[idx_batch]
            self._op(coil_img, coil_ksp)
            coil_ksp *= inv_norm
            coil_ksp -= obs_dataf[i * T : (i + 1) * T]
            self._adj_op(coil_ksp, coil_img)
            coil_img *= xp.asarray(self.smaps[idx_coils].conj())
            for t, b in enumerate(idx_batch):
                grad[b] += coil_img[t]
        grad *= inv_norm
        return grad.reshape(B, 1, *XYZ)

    def _grad_calibless(self, image_data, obs_data):
        T, B, C = self.n_trans, self.n_batchs, self.n_coils
        K, XYZ = self.n_samples, self.shape

        xp = get_array_module(image_data)
        dataf = image_data.reshape((B * C, *XYZ))
        obs_dataf = obs_data.reshape((B * C, K))
        grad = xp.empty_like(dataf)
        ksp = xp.empty((T, K), dtype=self.cpx_dtype)
        inv_norm = self.inv_norm_factor
        for i in range(B * C // T):
            self._op(dataf[i * T : (i + 1) * T], ksp)
            ksp *= inv_norm
            ksp -= obs_dataf[i * T : (i + 1) * T]
            # density compensation is already applied inside _adj_op; applying
            # it again here would square it (see FourierOperatorSimple._adj_op).
            self._adj_op(ksp, grad[i * T : (i + 1) * T])
        grad *= inv_norm
        return grad.reshape(B, C, *XYZ)


class FourierOperatorCPU(FourierOperatorSimple):
    """CPU implementation of the Fourier Operator.

    This ensures that the backend only gets numpy arrays, whatever array module the
    data comes from.
    """

    # Wrapped on the class: a wrapped bound method stored on the instance would be a
    # reference cycle, and keep the operator in memory until the next collection.
    op = with_numpy(FourierOperatorSimple.op)
    adj_op = with_numpy(FourierOperatorSimple.adj_op)
    data_consistency = with_numpy(FourierOperatorSimple.data_consistency)


def power_method(
    max_iter: int,
    operator: FourierOperatorBase | Callable,
    norm_func: Callable | None = None,
    x: NDArray | None = None,
) -> tuple[np.floating | NDArray, NDArray]:
    """Power method to find the Lipschitz constant of an operator.

    Parameters
    ----------
    max_iter: int
        Maximum number of iterations
    operator: FourierOperatorBase or child class or Callable
        NUFFT Operator of which to estimate the lipchitz constant.
        If it is Callable, it should implement the AHA operation.
    norm_func: callable, optional
        Function to compute the norm , by default np.linalg.norm.
        Change this if you want custom norm, or for computing on GPU.
    x: array_like, optional
        Initial value to use, by default a random numpy array is used.

    Returns
    -------
    x_new_norm: float or NDArray
        The maximum eigen value
    x_new: NDArray
        The eigen vector associated with maximum eigen value
    """

    def AHA(x):
        if isinstance(operator, Callable):
            return operator(x)
        return operator.gram_op(x, toeplitz=False)

    if norm_func is None:
        norm_func = np.linalg.norm
    return_as_is = True
    if x is None and isinstance(operator, FourierOperatorBase):
        return_as_is = False
        x = np.random.random(operator.shape).astype(operator.cpx_dtype)
    elif x is None:
        raise ValueError(
            "If operator is not a FourierOperatorBase, an initial x should be provided."
        )
    xp = get_array_module(x)
    x_norm = norm_func(x)
    x /= x_norm
    for i in range(max_iter):  # noqa: B007
        x_new = AHA(x)
        x_new_norm = norm_func(x_new)
        x_new /= x_new_norm
        if xp.linalg.norm(x_norm - x_new_norm) < 1e-6:
            break
        x_norm = x_new_norm
        x = x_new

    if i == max_iter - 1:
        warnings.warn("Lipschitz constant did not converge")

    if return_as_is:
        return x_new_norm, x_new

    if hasattr(x_new_norm, "__cuda_array_interface__"):
        import cupy as cp

        x_new_norm = cp.asarray(x_new_norm).get().item()
    return x_new_norm, x_new


class _ToggleGradPlanMixin:
    """Mixin class to toggle gradient computation on and off."""

    @contextmanager
    def grad_traj_plan(self):
        """Context manager to enable gradient computation with respect to trajectory."""
        self.toggle_grad_traj()
        yield
        self.toggle_grad_traj()

    def toggle_grad_traj(self):
        """Toggle gradient computation with respect to trajectory."""
        if self.uses_sense:  # type: ignore
            self.smaps = self.smaps.conj()
        self.raw_op.toggle_grad_traj()  # type: ignore
