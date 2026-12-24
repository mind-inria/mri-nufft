"""Tests for the least-squares solvers (mrinufft.extras.optim)."""

import numpy as np
import numpy.testing as npt
from pytest import fixture, mark

from mrinufft import get_operator
from mrinufft.extras import cg

from helpers import kspace_from_op

SHAPE = (12, 12)
N_COILS = 3


@fixture(scope="module")
def operator():
    """Operator with independent coils, in double precision."""
    samples = np.random.default_rng(0).uniform(-0.5, 0.5, (600, 2))
    return get_operator("finufft")(samples, SHAPE, n_coils=N_COILS, eps=1e-12)


@fixture(scope="module")
def matrix(operator):
    """Matrix of the operator."""
    n_voxels = int(np.prod(SHAPE))
    single = get_operator("finufft")(
        operator.samples, SHAPE, n_coils=n_voxels, eps=1e-12
    )
    basis = np.eye(n_voxels, dtype=np.complex128).reshape(n_voxels, *SHAPE)
    return single.op(basis).T


@fixture(scope="module")
def kspace(operator):
    """Kspace data with a different scale for each coil, the last one being empty."""
    return kspace_from_op(operator)[0] * np.array([1.0, 1e3, 0.0])[:, None]


@mark.backend("finufft")
@mark.parametrize("damp", [0.0, 0.3])
@mark.parametrize("with_x0", [False, True])
def test_cg_solves_normal_equations(operator, matrix, kspace, damp, with_x0):
    """CG converges to the solution of the damped normal equations."""
    x0 = np.full((N_COILS, *SHAPE), 1 + 2j) if with_x0 else None
    x = cg(operator, kspace, damp=damp, x0=x0, max_iter=200, tol=1e-10)

    gram = matrix.conj().T @ matrix + damp**2 * np.eye(matrix.shape[1])
    rhs = kspace @ matrix.conj()
    if with_x0:
        rhs += damp**2 * x0.reshape(N_COILS, -1)
    expected = np.linalg.solve(gram, rhs.T).T.reshape(N_COILS, *SHAPE)
    for coil in range(N_COILS):
        npt.assert_allclose(
            x[coil], expected[coil], atol=1e-6 * max(1, abs(expected[coil]).max())
        )


@mark.backend("finufft")
def test_cg_scale(operator, kspace):
    """The number of iterations does not depend on the scale of the data."""
    x = cg(operator, kspace, max_iter=5)
    small = cg(operator, 1e-8 * kspace, max_iter=5)
    npt.assert_allclose(1e8 * small, x, rtol=1e-6, atol=1e-6)


@mark.backend("finufft")
def test_cg_keeps_inputs(operator, kspace):
    """The initial guess is not modified."""
    x_init = np.ones((N_COILS, *SHAPE), dtype=np.complex128)
    cg(operator, kspace, x_init=x_init, max_iter=2)
    npt.assert_array_equal(x_init, 1)
