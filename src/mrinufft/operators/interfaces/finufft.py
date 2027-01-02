"""Finufft interface."""

import warnings

import numpy as np
from numpy.typing import NDArray

from mrinufft._utils import proper_trajectory
from mrinufft.operators.base import (
    FourierOperatorCPU,
    FourierOperatorBase,
    _ToggleGradPlanMixin,
)
from mrinufft._array_compat import _array_to_numpy

FINUFFT_AVAILABLE = True
try:
    import finufft
    from packaging.version import Version
    from finufft._interfaces import Plan
except ImportError:
    FINUFFT_AVAILABLE = False

DTYPE_R2C = {"float32": "complex64", "float64": "complex128"}


def _compat_opts(kwargs):
    """Add the options needed by the installed finufft version."""
    if Version(finufft.__version__).release >= (2, 6):
        # The default eps is flagged as unachievable in single precision.
        return {"allow_tol_too_small": 1, "showwarn": 0, **kwargs}
    return kwargs


class RawFinufftPlan:
    """Light wrapper around the guru interface of finufft."""

    def __init__(
        self,
        samples,
        shape,
        n_trans=1,
        eps=1e-6,
        **kwargs,
    ):
        self.shape = shape
        self.ndim = len(shape)
        self.eps = float(eps)
        self.n_trans = n_trans
        self.n_samples = len(samples)

        self.plan = Plan(
            2,
            self.shape,
            self.n_trans,
            self.eps,
            dtype=DTYPE_R2C[str(samples.dtype)],
            **_compat_opts(kwargs),
        )
        self.grad_plan: Plan

        self._set_pts(samples)

    def _set_pts(self, samples, typ=2):
        fpts_axes: list[NDArray | None] = [None, None, None]
        for i in range(self.ndim):
            fpts_axes[i] = np.array(samples[:, i], dtype=samples.dtype)
        if typ == 2:
            self.plan.setpts(*fpts_axes)
        elif typ == "grad":
            self.grad_plan.setpts(*fpts_axes)

    def adj_op(self, coeffs_data, grid_data):
        """Type 1 transform. Non Uniform to Uniform."""
        if self.n_trans == 1:
            grid_data = grid_data.reshape(self.shape)
            coeffs_data = coeffs_data.reshape(self.n_samples)
        return self.plan.execute_adjoint(coeffs_data, grid_data)

    def op(self, coeffs_data, grid_data):
        """Type 2 transform. Uniform to non-uniform."""
        if self.n_trans == 1:
            grid_data = grid_data.reshape(self.shape)
            coeffs_data = coeffs_data.reshape(self.n_samples)
        return self.plan.execute(grid_data, coeffs_data)

    def toggle_grad_traj(self):
        """Toggle between the gradient trajectory and the plan for type 1 transform."""
        self.plan, self.grad_plan = self.grad_plan, self.plan


class MRIfinufft(FourierOperatorCPU, _ToggleGradPlanMixin):
    """MRI Transform Operator using finufft.

    Parameters
    ----------
    samples: array
        The samples location of shape ``Nsamples x N_dimensions``.
        It should be C-contiguous.
    shape: tuple
        Shape of the image space.
    n_coils: int
        Number of coils.
    n_batchs: int
        Number of batchs .
    n_trans: int
        Number of parallel transform
    density: bool or array
       Density compensation support.
        - If a Tensor, it will be used for the density.
        - If True, the density compensation will be automatically estimated,
          using the fixed point method.
        - If False, density compensation will not be used.
    smaps: array
        Sensitivity maps of shape ``N_coils x *shape``.
    squeeze_dims: bool
        If True, the dimensions of size 1 for the coil
        and batch dimension will be squeezed.
    """

    backend = "finufft"
    available = FINUFFT_AVAILABLE
    autograd_available = True
    raw_plan_class = RawFinufftPlan

    def __init__(
        self,
        samples,
        shape,
        density=False,
        n_coils=1,
        n_batchs=1,
        n_trans=1,
        smaps=None,
        squeeze_dims=True,
        **kwargs,
    ):
        samples = _array_to_numpy(proper_trajectory(samples, normalize="pi"))
        samples = np.asarray(samples, order="F")
        raw_op = self.raw_plan_class(
            samples,
            shape,
            n_trans=n_trans,
            **kwargs,
        )
        super().__init__(
            samples,
            shape,
            density,
            n_coils=n_coils,
            n_batchs=n_batchs,
            n_trans=n_trans,
            smaps=smaps,
            raw_op=raw_op,
            squeeze_dims=squeeze_dims,
        )

        self.raw_op: RawFinufftPlan

    def update_samples(self, new_samples, unsafe=False):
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
        if not unsafe:
            self._samples = np.asarray(
                proper_trajectory(new_samples, normalize="pi"), order="F"
            )

        else:
            self._samples = new_samples

        for typ in [2, "grad"]:
            if typ == "grad" and not self._grad_wrt_traj:
                continue
            self.raw_op._set_pts(self._samples, typ=typ)
        self.compute_density(self._density_method)

    def _make_plan_grad(self, **kwargs):
        self.raw_op.grad_plan = Plan(
            2,
            self.raw_op.shape,
            self.raw_op.n_trans,
            self.raw_op.eps,
            dtype=DTYPE_R2C[str(self.samples.dtype)],
            isign=1,
            **_compat_opts(kwargs),
        )
        self.raw_op._set_pts(typ="grad", samples=self.samples)

    @classmethod
    def pipe(
        cls,
        kspace_loc,
        volume_shape,
        max_iter=10,
        osf=2,
        normalize=True,
        **kwargs,
    ):
        """Compute the density compensation weights for a given set of kspace locations.

        Parameters
        ----------
        kspace_loc: np.ndarray
            the kspace locations
        volume_shape: np.ndarray
            the volume shape
        max_iter: int default 10
            the number of iterations for density estimation
        osf: float or int
            The oversampling factor of the grid, relative to the volume shape.
            It is at least 1.25: lower values are replaced, with a warning.
        normalize: bool
            Whether to normalize the density compensation.
            We normalize such that the energy of PSF = 1
        """
        if not cls.available:
            raise ValueError(
                f"{cls.backend} is not available, cannot estimate the "
                "density compensation"
            )
        if osf < 1.25:
            warnings.warn(
                f"osf={osf} is not supported by finufft, using osf=1.25 instead.",
                stacklevel=2,
            )
            osf = 1.25
        # Without FFT, `shape` is the grid, and `upsampfac` and `eps` only set the
        # kernel: here about 2 / FOV wide, i.e. 2 * osf cells.
        grid_kwargs = kwargs | {
            "upsampfac": osf,
            "eps": 10.0 ** (1 - round(2 * osf)),
            "spreadinterponly": 1,
        }
        grid_op = cls(
            samples=kspace_loc,
            shape=tuple(int(osf * s) for s in volume_shape),
            **grid_kwargs,
        )
        density_comp = np.ones(kspace_loc.shape[0], dtype=grid_op.cpx_dtype)
        for _ in range(max_iter):
            density_comp /= abs(
                grid_op.op(
                    grid_op.adj_op(density_comp.astype(grid_op.cpx_dtype))
                ).squeeze()
            )
        if normalize:
            test_op = cls(samples=kspace_loc, shape=volume_shape, **kwargs)
            test_im = np.ones(volume_shape, dtype=test_op.cpx_dtype)
            test_im_recon = test_op.adj_op(density_comp * test_op.op(test_im))
            density_comp /= np.mean(np.abs(test_im_recon))
        return abs(density_comp.squeeze())
