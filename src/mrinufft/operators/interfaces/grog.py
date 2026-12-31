"""MRI-NUFFT interface for the GROG gridding backend."""

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mrinufft._array_compat import (
    Array,
    ArrayT,
    _array_to_numpy,
    _module_available,
    with_torch,
)
from mrinufft._utils import _fill_doc, proper_trajectory
from mrinufft.operators.base import FourierOperatorBase

GROG_AVAILABLE = _module_available("pygrog")

_GROG_DOCS: dict[str, str] = {
    "density": "Additional density compensation weights.",
    "n_coils": "Number of coils. Default is 1.",
    "n_batchs": "Number of batches. Default is 1.",
    "smaps": "Sensitivity maps with shape ``(n_coils, *shape)``.",
}


@_fill_doc(_GROG_DOCS)
class MRIGrog(FourierOperatorBase):
    """MRI operator using PyGROG's geometric sparse Fourier transform.

    Parameters
    ----------
    samples : array
        Non-Cartesian trajectory in MRI-NUFFT coordinates.
    shape : tuple[int, ...]
        Image-space shape. GROG supports 2D and 3D images.
    density : array, optional
        ${density}
    n_coils : int, optional
        ${n_coils}
    n_batchs : int, optional
        ${n_batchs}
    smaps : array, optional
        ${smaps}
    oversamp : float, optional
        Cartesian grid oversampling factor. Default is 2.
    kernel_width : int, optional
        GROG interpolation kernel width. Default is 2.
    kernel_shape : str, optional
        GROG interpolation kernel shape. Default is ``"circle"``.
    device : str, optional
        Device used by the GROG operator.
    time_map : array, optional
        Sampling time for each trajectory point.
    squeeze_dims : bool, optional
        If True, squeeze singleton batch and coil dimensions from outputs.
    """

    backend = "grog"
    available = GROG_AVAILABLE

    def __init__(
        self,
        samples: Array,
        shape: tuple[int, ...],
        density: Array | bool | None = False,
        n_coils: int = 1,
        n_batchs: int = 1,
        smaps: Array | str | dict[str, Any] | Callable[..., NDArray] | None = None,
        oversamp: float = 2,
        kernel_width: int = 2,
        kernel_shape: str = "circle",
        device: str | None = None,
        time_map: Array | None = None,
        squeeze_dims: bool = True,
    ) -> None:
        super().__init__()

        self.shape = tuple(shape)
        if len(self.shape) not in (2, 3):
            raise ValueError("GROG supports only 2D and 3D image shapes.")
        if any(size < 1 for size in self.shape):
            raise ValueError("Image dimensions must be positive.")

        samples = np.asarray(_array_to_numpy(samples), dtype=np.float32)
        if samples.size == 0:
            raise ValueError("The trajectory must contain at least one sample.")
        samples = proper_trajectory(samples, normalize="pi")
        if samples.shape[-1] != len(self.shape):
            raise ValueError(
                f"Trajectory dimension {samples.shape[-1]} does not match "
                f"image dimension {len(self.shape)}."
            )
        self._samples = samples
        self.dtype = samples.dtype
        self.n_coils = n_coils
        self.n_batchs = n_batchs
        self.squeeze_dims = squeeze_dims
        self.compute_density(density)
        if (
            smaps is not None
            and not isinstance(smaps, (str, dict))
            and not callable(smaps)
        ):
            smaps = np.asarray(_array_to_numpy(smaps), dtype=np.complex64)
        self.compute_smaps(smaps)

        time_map = None if time_map is None else np.asarray(_array_to_numpy(time_map))
        if time_map is not None:
            time_map = time_map.reshape(-1)
            if len(time_map) != len(samples):
                raise ValueError("`time_map` must have one value per trajectory point.")
        self._grog_options = {
            "oversamp": oversamp,
            "kernel_width": kernel_width,
            "kernel_shape": kernel_shape,
            "time_map": time_map,
        }
        self.device = device
        self._build_operator()

    def _build_operator(self) -> None:
        """Create the GROG plan and its sparse FFT operator."""
        from pygrog.calib import GrogInterpolator
        from pygrog.operator import SparseFFT

        coords = (
            self.samples
            * np.asarray(self.shape, dtype=self.samples.dtype)
            / (2 * np.pi)
        )
        self.grog = GrogInterpolator(self.shape, coords, **self._grog_options)
        self.raw_op = SparseFFT(
            plan=self.grog.fft_plan(), smaps=self.smaps, device=self.device
        )

    @property
    def norm_factor(self) -> float:
        """Return the normalization used by PyGROG's Cartesian grid FFT."""
        return float(np.sqrt(np.prod(self.raw_op.grid_shape)))

    def update_samples(self, new_samples: Array, *, unsafe: bool = False) -> None:
        """Update the trajectory and rebuild its GROG plan."""
        samples = np.asarray(_array_to_numpy(new_samples), dtype=np.float32)
        if samples.size == 0:
            raise ValueError("The trajectory must contain at least one sample.")
        if unsafe:
            samples = samples.reshape(-1, len(self.shape))
        else:
            samples = proper_trajectory(samples, normalize="pi")
        if samples.shape[-1] != len(self.shape):
            raise ValueError(
                f"Trajectory dimension {samples.shape[-1]} does not match "
                f"image dimension {len(self.shape)}."
            )
        time_map = self._grog_options["time_map"]
        if time_map is not None and len(time_map) != len(samples):
            raise ValueError("Updating the trajectory requires a matching `time_map`.")
        self._samples = samples
        self.compute_density(self._density_method)
        self._build_operator()

    @property
    def n_samples(self) -> int:
        """Number of sparse grid samples, including GROG's neighbor expansion."""
        return self.raw_op.n_samples

    @property
    def smaps(self) -> NDArray | None:
        """Sensitivity maps of the operator."""
        return self._smaps

    @smaps.setter
    def smaps(
        self,
        new_smaps: NDArray | str | dict[str, Any] | Callable[..., NDArray] | None,
    ) -> None:
        if (
            new_smaps is not None
            and not isinstance(new_smaps, (str, dict))
            and not callable(new_smaps)
        ):
            new_smaps = np.asarray(_array_to_numpy(new_smaps), dtype=np.complex64)
        super(MRIGrog, type(self)).smaps.__set__(self, new_smaps)
        if hasattr(self, "raw_op"):
            import torch

            self.raw_op.smaps = (
                None if self.smaps is None else torch.as_tensor(self.smaps)
            )
            # PyGROG 0.1.2 stores this cache separately and does not update it
            # when ``smaps`` is reassigned.
            self.raw_op._conj_smaps = (
                None if self.smaps is None else self.raw_op.smaps.conj()
            )

    @with_torch
    def op(self, image: ArrayT) -> ArrayT:
        """Apply the forward transform from image space to non-Cartesian k-space."""
        import torch

        self.check_shape(image=image)
        image = image.to(torch.complex64)
        if self.uses_sense:
            image = image.reshape(self.n_batchs, *self.shape)
        else:
            image = image.reshape(self.n_batchs, self.n_coils, *self.shape)
        kspace = self.raw_op.forward(image)
        kspace = kspace.reshape(*kspace.shape[: -len(self.raw_op.natural_shape)], -1)
        return self._safe_squeeze(kspace)

    @with_torch
    def adj_op(self, coeffs: ArrayT) -> ArrayT:
        """Apply the adjoint transform from non-Cartesian k-space to image space."""
        import torch

        self.check_shape(ksp=coeffs)
        coeffs = coeffs.to(torch.complex64).reshape(
            self.n_batchs, self.n_coils, self.n_samples
        )
        if self.density is not None:
            density = torch.as_tensor(
                np.asarray(_array_to_numpy(self.density)).reshape(-1),
                device=coeffs.device,
                dtype=coeffs.real.dtype,
            )
            if density.numel() == len(self.samples):
                density = density.repeat_interleave(self.raw_op.natural_shape[-1])
            coeffs = coeffs * density.reshape((1,) * (coeffs.ndim - 1) + (-1,))
        image = self.raw_op.adjoint(coeffs)
        return self._safe_squeeze(image)

    def _op(self, image: NDArray, coeffs: NDArray) -> None:
        raise NotImplementedError("The GROG backend only implements the full op().")

    def _adj_op(self, coeffs: NDArray, image: NDArray) -> None:
        raise NotImplementedError("The GROG backend only implements the full adj_op().")

    def gram_op(self, data: ArrayT, toeplitz: bool = False) -> ArrayT:
        """Compute the Gram operator using the generic forward/adjoint path."""
        if toeplitz:
            raise NotImplementedError("PyGROG does not expose a Toeplitz GROG plan.")
        return super().gram_op(data, toeplitz=False)
