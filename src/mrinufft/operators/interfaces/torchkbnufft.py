"""Pytorch MRI Nufft Operators."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast, override

import numpy as np
from mrinufft.operators.base import FourierOperatorBase
from mrinufft._utils import proper_trajectory
from mrinufft._array_compat import (
    is_array,
    is_cuda_tensor,
    with_torch,
    _array_to_torch,
    TORCH_AVAILABLE,
    _module_available,
)

if TYPE_CHECKING:
    import torch

TORCHKBNUFFT_AVAILABLE = _module_available("torchkbnufft") and TORCH_AVAILABLE


class MRITorchKbNufft(FourierOperatorBase):
    """
    MRI Transform Operator using Torch NUFFT.

    This class provides a Non-Uniform Fast Fourier Transform (NUFFT) operator
    for MRI data, utilizing the torchkbnufft library for performing the
    computations. It supports both CPU and GPU computations.

    Parameters
    ----------
    samples : Tensor
        The sample locations of shape ``Nsamples x N_dimensions``.
        It should be C-contiguous.
    shape : tuple
        Shape of the image space.
    density : bool or Tensor, optional
        Density compensation support. Default is False.
        - If a Tensor, it will be used for density.
        - If True, the density compensation will be automatically estimated
        using the fixed point method ("pipe").
        - If False, density compensation will not be used.
    n_coils : int, optional
        Number of coils. Default is 1.
    n_batchs : int, optional
        Number of batches. Default is 1.
    smaps : Tensor, optional
        Sensitivity maps. Default is None.
    eps : float, optional
        A small epsilon value for numerical stability. Default is 1e-6.
    squeeze_dims : bool, optional
        If True, tries to remove singleton dimensions for batch and coils.
        Default is True.
    use_gpu : bool, optional
        Whether to use the GPU. Default is False.
    osf : int, optional
        Oversampling factor. Default is 2.
    **kwargs : dict
        Additional keyword arguments.

    """

    available = TORCHKBNUFFT_AVAILABLE
    autograd_available = False
    _samples: torch.Tensor
    # Unlike the numpy base operator, smaps are kept as a tensor.
    _smaps: torch.Tensor | None  # ty: ignore[incompatible-attribute-override]

    _has_weighted_toeplitz = False

    def __init__(
        self,
        samples,
        shape,
        density=False,
        n_coils=1,
        n_batchs=1,
        smaps=None,
        eps=1e-6,
        squeeze_dims=True,
        use_gpu=False,
        osf=2,
        **kwargs,
    ):
        super().__init__()
        import torch
        import torchkbnufft as tkbn

        if use_gpu:
            self.device = "cuda"
        else:
            self.device = "cpu"
        if isinstance(samples, torch.Tensor):
            if is_cuda_tensor(samples):
                samples = samples.cpu()
            samples = samples.numpy()
        samples = proper_trajectory(
            samples.astype(np.float32, copy=False), normalize="pi"
        )
        self.samples = torch.tensor(samples).to(self.device)

        self.dtype = None
        # self.dtype = self.samples.dtype
        self.shape = shape
        self.n_coils = n_coils
        self.n_batchs = n_batchs
        self.squeeze_dims = squeeze_dims
        # self.eps = eps
        self.compute_density(density)
        if isinstance(smaps, torch.Tensor):
            self.smaps = smaps
        else:
            self.compute_smaps(smaps)
            if self.smaps is not None:
                self.smaps = torch.tensor(self.smaps).to(self.device)

        self._tkb_op = tkbn.KbNufft(im_size=self.shape).to(self.device)
        self._tkb_adj_op = tkbn.KbNufftAdjoint(im_size=self.shape).to(self.device)

    @property
    def smaps(self) -> torch.Tensor | None:
        """Sensitivity maps of the operator."""
        return self._smaps

    @smaps.setter
    def smaps(self, new_smaps):
        """Update smaps.

        If the number of coils is different, it is updated.

        Parameters
        ----------
        new_smaps: Array or Tensor
            The new sensitivity maps.
        """
        if new_smaps is None:
            self._smaps = None
            return

        if not is_array(new_smaps):
            raise TypeError("Smaps should be an array-like object.")
        new_smaps = _array_to_torch(new_smaps)

        C = new_smaps.shape[0]
        XYZ = new_smaps.shape[1:]

        # working with internal value for efficiency
        if XYZ != self._shape:
            raise ValueError("Smaps should match image shape.")
        if C != self._n_coils:
            self._n_coils = C
            self.log.warning("updating number of coils via Smaps.")
        self._smaps = new_smaps

    @with_torch
    def op(self, data, out=None):
        """Forward operation.

        Parameters
        ----------
        data: Tensor

        Returns
        -------
        Tensor: Non-uniform Fourier transform of the input image.
        """
        self.check_shape(image=data, ksp=out)
        B, C, XYZ = self.n_batchs, self.n_coils, self.shape
        data = data.reshape((B, 1 if self.uses_sense else C, *XYZ))
        data = data.to(self.device, copy=False)

        if self.smaps is not None and self.smaps.dtype != data.dtype:
            self.smaps = self.smaps.to(data.dtype, copy=False)

        kdata = self._tkb_op.forward(
            image=data, omega=self._samples.t(), smaps=self.smaps
        )
        kdata *= self.inv_norm_factor
        return self._safe_squeeze(kdata)

    @with_torch
    def _op(self, data, out):
        self._tkb_op.forward(data, omega=self._samples.t())
        return out

    @with_torch
    def _adj_op(self, coeffs, out):
        self._tkb_adj_op.forward(data=coeffs, omega=self._samples.t())
        return out

    @with_torch
    def adj_op(self, coeffs, out=None):
        """Backward Operation.

        Parameters
        ----------
        coeffs: Tensor

        Returns
        -------
        Tensor
        """
        self.check_shape(image=out, ksp=coeffs)
        B, C, K, XYZ = self.n_batchs, self.n_coils, self.n_samples, self.shape
        coeffs = coeffs.reshape((B, C, K))
        coeffs = coeffs.to(self.device, copy=False)

        if self.smaps is not None and self.smaps.dtype != coeffs.dtype:
            self.smaps = self.smaps.to(coeffs.dtype, copy=False)
        if self.density:
            coeffs = coeffs * self.density

        img = self._tkb_adj_op.forward(
            data=coeffs, omega=self._samples.t(), smaps=self.smaps
        )
        img = img.reshape((B, 1 if self.uses_sense else C, *XYZ))
        img *= self.inv_norm_factor
        return self._safe_squeeze(img)

    @with_torch
    def data_consistency(self, data, obs_data):
        """Compute the data consistency.

        Parameters
        ----------
        data: Tensor
            Image data
        obs_data: Tensor
            Observed data

        Returns
        -------
        Tensor
            The data consistency error in image space.
        """
        obs_data = obs_data.to(self.device, copy=False)
        ret = self.adj_op(self.op(data) - obs_data)
        return ret

    def compute_toeplitz_kernel(self) -> torch.Tensor:
        """Compute the Toeplitz kernel for the Gram operator."""
        import torchkbnufft as tkbn

        self._toeplitz_kernel = tkbn.calc_toeplitz_kernel(self._samples.t(), self.shape)
        self._toeplitz_sources = (self.samples, self.density)
        return self._toeplitz_kernel

    @with_torch
    def gram_op(self, data, toeplitz=True):
        """Compute the Gram operator."""
        import torchkbnufft as tkbn

        if not toeplitz:
            return self.adj_op(self.op(data))
        if not hasattr(self, "_gram_op"):
            # initialize the toeplitz approximation for the gram operator.
            self._gram_op = tkbn.ToepNufft()
        self._update_toeplitz_kernel()
        kernel = cast("torch.Tensor", self._toeplitz_kernel)
        data = data.to(dtype=kernel.dtype, copy=False)
        smaps = self.smaps
        if smaps is not None:
            smaps = smaps.to(data.dtype, copy=False)
            # ToepNufft expects one smaps set per batch element.
            smaps = smaps.unsqueeze(0).expand(data.shape[0], *smaps.shape)

        img = self._gram_op(
            data,
            kernel,
            smaps=smaps,
            norm="ortho",
        ).reshape(data.shape)
        return self._safe_squeeze(img)

    @classmethod
    @with_torch
    def pipe(
        cls,
        kspace_loc,
        volume_shape,
        max_iter: int = 10,
        osf: float = 2,
        normalize: bool = True,
        use_gpu: bool = False,
        **kwargs,
    ):
        """Compute the density compensation weights for a given set of kspace locations.

        Parameters
        ----------
        kspace_loc: Tensor
            the kspace locations
        volume_shape: tuple
            the volume shape
        max_iter: int default 10
            the number of iterations for density estimation
        osf: float or int
            The oversampling factor the volume shape
        normalize: bool
            Whether to normalize the density compensation.
            We normalize such that the energy of PSF = 1
        use_gpu: bool, default False
            Whether to use the GPU
        """
        import torchkbnufft as tkbn
        import torch

        volume_shape = tuple((np.array(volume_shape) * osf).astype(int))
        grid_op = MRITorchKbNufft(
            samples=kspace_loc,
            shape=volume_shape,
            osf=1,
            use_gpu=use_gpu,
            **kwargs,
        )
        density_comp = tkbn.calc_density_compensation_function(
            ktraj=kspace_loc, im_size=volume_shape, num_iterations=max_iter
        )
        if normalize:
            spike = torch.zeros(volume_shape, dtype=torch.float32).to(grid_op.device)
            mid_loc = tuple(v // 2 for v in volume_shape)
            spike[mid_loc] = 1
            psf = grid_op.adj_op(grid_op.op(spike))
            density_comp /= torch.norm(psf)

        return density_comp.squeeze()


class TorchKbNUFFTcpu(MRITorchKbNufft):
    """
    MRI Transform Operator using Torch NUFFT for CPU.

    This class provides a Non-Uniform Fast Fourier Transform (NUFFT) operator
    specifically optimized for CPU using the torchkbnufft library. It inherits
    from the MRITorchKbNufft class and sets the use_gpu parameter to False.

    """

    backend = "torchkbnufft-cpu"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, use_gpu=False)


class TorchKbNUFFTgpu(MRITorchKbNufft):
    """
    MRI Transform Operator using Torch NUFFT for GPU.

    This class provides a Non-Uniform Fast Fourier Transform (NUFFT) operator
    specifically optimized for GPU using the torchkbnufft library. It inherits
    from the MRITorchKbNufft class and sets the use_gpu parameter to True.

    """

    backend = "torchkbnufft-gpu"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, use_gpu=True)
