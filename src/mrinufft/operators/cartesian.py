"""Cartesian Operator for MRI reconstruction.

This module defines the MRICartesianOperator class, which implements the forward
and adjoint operations for Cartesian MRI reconstruction.
"""

from __future__ import annotations
from functools import cached_property
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from mrinufft._array_compat import _to_interface, get_array_module, with_numpy_cupy
from mrinufft.extras import fft, ifft

from .base import FourierOperatorSimple


class RawMRICartesianOperator:
    """Raw Cartesian Operator for MRI reconstruction.

    This class implements the forward and adjoint operations for Cartesian MRI
    reconstruction without any additional functionality. It serves as a
    low-level interface for the MRICartesianOperator class.
    """

    def __init__(self, mask: NDArray, shape: tuple[int, ...]):
        self.mask = mask
        self.shape = shape
        self._mask_cache = {}
        self._y_scratch = None

    def _get_mask(self, xp):
        """Return the mask converted to ``xp``, cached per array module.

        The mask is static for the operator's lifetime, so repeated
        ``_to_interface`` conversions (and their host/device transfers) are
        avoided on every ``op``/``adj_op`` call.
        """
        cached = self._mask_cache.get(xp.__name__)
        if cached is None:
            cached = _to_interface(self.mask, xp)
            self._mask_cache[xp.__name__] = cached
        return cached

    def op(self, ret, x):
        """Forward operation for Cartesian MRI reconstruction."""
        xp = get_array_module(ret)
        mask = self._get_mask(xp)
        xp.copyto(ret, fft(x, dims=len(self.shape))[:, mask])
        return ret

    def adj_op(self, y, ret):
        """Adjoint operation for Cartesian MRI reconstruction."""
        xp = get_array_module(ret)
        mask = self._get_mask(xp)
        if (
            self._y_scratch is None
            or self._y_scratch.shape != (y.shape[0], *mask.shape)
            or self._y_scratch.dtype != y.dtype
            or get_array_module(self._y_scratch) is not xp
        ):
            self._y_scratch = xp.zeros((y.shape[0], *mask.shape), dtype=y.dtype)
        else:
            self._y_scratch[...] = 0
        y_ = self._y_scratch
        y_[:, mask] = y
        xp.copyto(ret, ifft(y_, dims=len(self.shape)))

        return ret


class MRICartesianOperator(FourierOperatorSimple):
    """Cartesian Operator for MRI reconstruction.

    This class implements the forward and adjoint operations for Cartesian MRI
    reconstruction. It inherits from the FourierOperatorBase class, which
    provides common functionality for Fourier-based operators.
    """

    backend = "cartesian"
    available = True

    op = with_numpy_cupy(FourierOperatorSimple.op)
    adj_op = with_numpy_cupy(FourierOperatorSimple.adj_op)
    data_consistency = with_numpy_cupy(FourierOperatorSimple.data_consistency)

    def __init__(
        self,
        mask: NDArray,
        shape: tuple[int, ...],
        density: Literal[False] = False,
        n_coils: int = 1,
        n_batchs: int = 1,
        n_trans: int = 1,
        smaps: NDArray | None = None,
        squeeze_dims: bool = True,
    ):
        """Initialize the MRICartesianOperator.

        Args:
            shape (tuple): The shape of the input image.
            field_map (torch.Tensor, optional): The field map for the operator.
                If None, a default field map will be used. Defaults to None.
        """
        xp = get_array_module(mask)

        super().__init__(
            samples=xp.zeros(
                (1, len(shape)), dtype=xp.float32
            ),  # dummy samples, not used in Cartesian
            shape=shape,
            density=False,
            n_coils=n_coils,
            n_batchs=n_batchs,
            n_trans=n_trans,
            smaps=smaps,
            raw_op=RawMRICartesianOperator(mask, shape),
            squeeze_dims=squeeze_dims,
        )

    @property
    def mask(self):
        """Mask of the Cartesian sampling pattern."""
        return self.raw_op.mask

    @cached_property
    def n_samples(self) -> int:
        """Number of samples in the Cartesian sampling pattern."""
        return int(get_array_module(self.mask).count_nonzero(self.mask))

    @cached_property
    def norm_factor(self) -> float:
        """Normalization factor of the operator.

        The orthonormal FFT of the raw operator already divides by
        ``sqrt(prod(shape))``: only the ``sqrt(2**ndim)`` of the NUFFT convention
        remains to apply.
        """
        return float(np.sqrt(2 ** len(self.shape)))

    def compute_density(self, method=None):
        """Density is not supported for Cartesian Operator."""
        return None
