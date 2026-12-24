"""Interface for the MLX NUFFT operator."""

import numpy as np

from mrinufft.operators.interfaces.finufft import MRIfinufft

MLX_NUFFT_AVAILABLE = True
try:
    import mlx_nufft
except ImportError:
    MLX_NUFFT_AVAILABLE = False


class RawMlxNufftPlan:
    """Wrapper around the FINUFFT-compatible MLX plan interface."""

    def __init__(self, samples, shape, n_trans=1, eps=1e-6, **kwargs):
        if not MLX_NUFFT_AVAILABLE:
            raise RuntimeError("mlx-nufft is not installed.")
        self.shape = shape
        self.ndim = len(shape)
        self.n_trans = n_trans
        self.eps = float(eps)
        self.plan_kwargs = kwargs
        self.dtype = f"complex{samples.dtype.itemsize * 16}"
        self.plan = self._make_plan(**kwargs)
        self.grad_plan: mlx_nufft.Plan
        self._set_pts(samples)

    def _make_plan(self, isign=None, **kwargs):
        return mlx_nufft.Plan(
            2,
            self.shape,
            n_trans=self.n_trans,
            eps=self.eps,
            isign=isign,
            dtype=self.dtype,
            **kwargs,
        )

    def _set_pts(self, samples, typ=2):
        pts = (np.asarray(samples[:, i]) for i in range(self.ndim))
        if typ == 2:
            self.plan.setpts(*pts)
        elif typ == "grad":
            self.grad_plan.setpts(*pts)

    def adj_op(self, coeffs_data, grid_data):
        """Type 1 transform. Non Uniform to Uniform."""
        grid_data[...] = self.plan.execute_adjoint(coeffs_data)

    def op(self, coeffs_data, grid_data):
        """Type 2 transform. Uniform to non-uniform."""
        coeffs_data[...] = self.plan.execute(grid_data)

    def toggle_grad_traj(self):
        """Toggle between the gradient trajectory and the plan for type 1 transform."""
        self.plan, self.grad_plan = self.grad_plan, self.plan


class MRIMlxNUFFT(MRIfinufft):
    """MRI transform operator using mlx-nufft on Apple GPUs.

    Autodiff with respect to the data and the trajectory is supported, as with
    finufft: the trajectory gradient uses a second plan with the opposite sign.
    """

    backend = "mlx-nufft"
    available = MLX_NUFFT_AVAILABLE
    autograd_available = True
    raw_plan_class = RawMlxNufftPlan

    def _make_plan_grad(self, **kwargs):
        self.raw_op.grad_plan = self.raw_op._make_plan(isign=1, **kwargs)
        self.raw_op._set_pts(typ="grad", samples=self.samples)
