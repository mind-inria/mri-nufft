"""Tests for the least-squares solvers (mrinufft.extras.optim)."""

import numpy as np
import numpy.testing as npt
from pytest import fixture, mark

from mrinufft import get_operator
from mrinufft.extras import cg, get_optimizer
from mrinufft.extras.optim import loss_l2_reg

from helpers import (
    from_interface,
    kspace_from_op,
    param_backends,
    parametrize_array_interface,
    random_smaps,
    to_interface,
)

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
@mark.parametrize("optim", ["cg", "lsqr", "lsmr"])
def test_solvers_keep_inputs(operator, kspace, optim):
    """The initial guess is not modified."""
    x_init = np.ones((N_COILS, *SHAPE), dtype=np.complex128)
    operator.pinv_solver(kspace, optim, x_init=x_init, max_iter=2)
    npt.assert_array_equal(x_init, 1)


@mark.parametrize("backend", param_backends("finufft", "cufinufft"))
@parametrize_array_interface("numpy", "cupy")
@mark.parametrize("damp", [0.0, 0.5])
@mark.parametrize("scales", [(1, 10), (1, 0, 10), (0, 1), (0, 0)])
@mark.parametrize("optim", ["lsqr", "lsmr"])
def test_batched_solvers(backend, array_interface, damp, scales, optim):
    """LSQR and LSMR solve each batch as CG does, even if some of them are empty."""
    samples = np.random.default_rng(0).uniform(-0.5, 0.5, (600, 2)).astype(np.float32)
    batched = get_operator(backend)(
        samples,
        SHAPE,
        n_coils=N_COILS,
        n_batchs=len(scales),
        smaps=random_smaps(N_COILS, SHAPE),
    )
    kspace = kspace_from_op(batched) * np.float32(scales)[:, None, None]
    kspace = to_interface(kspace, array_interface)
    x = get_optimizer(optim)(batched, kspace, damp=damp, max_iter=50)
    expected = cg(batched, kspace, damp=damp, max_iter=50, tol=1e-6)
    x, expected = (from_interface(a, array_interface) for a in (x, expected))
    for x_, expected_ in zip(x, expected, strict=True):
        npt.assert_allclose(x_, expected_, atol=1e-3 * abs(expected_).max())


@mark.backend("finufft")
def test_loss_integer_damp(operator, kspace):
    """An integer damping regularizes as a float does."""
    image = np.ones((N_COILS, *SHAPE), dtype=np.complex128)
    expected = loss_l2_reg(image, operator, kspace, damp=2.0)
    assert expected > loss_l2_reg(image, operator, kspace)
    npt.assert_array_equal(loss_l2_reg(image, operator, kspace, damp=2), expected)


@mark.parametrize("backend", param_backends("finufft", "cufinufft"))
@parametrize_array_interface("numpy", "cupy")
def test_loss_strided_image(backend, array_interface):
    """The loss does not depend on the memory layout of the image."""
    samples = np.random.default_rng(0).uniform(-0.5, 0.5, (50, 2)).astype(np.float32)
    operator = get_operator(backend)(
        samples, SHAPE, n_coils=N_COILS, smaps=random_smaps(N_COILS, SHAPE)
    )
    image = np.arange(2 * np.prod(SHAPE), dtype=np.complex64).reshape(*SHAPE, 2)
    kspace = to_interface(np.zeros((N_COILS, 50), np.complex64), array_interface)
    strided = to_interface(image, array_interface)[..., 0]
    expected = loss_l2_reg(strided.copy(), operator, kspace, damp=100.0)
    npt.assert_allclose(
        float(loss_l2_reg(strided, operator, kspace, damp=100.0)),
        float(expected),
        rtol=1e-5,
    )
