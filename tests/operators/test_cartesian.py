"""Dedicated tests for Cartesian operator."""

import numpy as np
from pytest import fixture
from mrinufft import get_operator

from helpers import (
    assert_adjoint,
    assert_almost_allclose,
    case_id,
    cases_of,
    image_from_op,
    kspace_from_op,
    parametrize_array_interface,
)


class CasesCartesian:
    def case_full2D(self, N=64):
        return np.ones((N, N), dtype=bool), (N, N)

    def case_full3D(self, N=64):
        return np.ones((N, N, N), dtype=bool), (N, N, N)

    def case_random_lines2D(self, N=64, n_lines=10, seed=0):
        np.random.seed(seed)
        mask = np.zeros((N, N), dtype=bool)
        line_indices = np.random.choice(N, size=n_lines, replace=False)
        mask[line_indices] = True
        return mask, (N, N)

    def case_random_nonsquare2D(self, shape=(33, 48), seed=0):
        # The odd size checks the centering of the grid.
        return np.random.default_rng(seed).random(shape) < 0.5, shape


@fixture(scope="module", params=cases_of(CasesCartesian), ids=case_id)
def operator(request):
    """Generate a Cartesian operator."""
    mask, shape = request.param()
    return get_operator("cartesian")(mask, shape)


@parametrize_array_interface()
def test_cartesian_autoadjoint(operator, array_interface):
    """Test the auto-adjoint property of the Cartesian operator."""
    assert_adjoint(operator, array_interface)


@fixture(scope="module")
def ref_operator(operator, ref_backend):
    """NUFFT operator sampling the frequencies kept by the Cartesian mask."""
    shape = np.array(operator.shape)
    samples = (np.argwhere(operator.mask) - shape // 2) / shape
    return get_operator(ref_backend)(
        samples.astype(np.float32), operator.shape, density=False
    )


def test_cartesian_op_matches_nufft(operator, ref_operator):
    """The forward operator has the values, and the scale, of the NUFFT."""
    image = image_from_op(operator)
    assert_almost_allclose(
        operator.op(image), ref_operator.op(image), atol=1e-4, rtol=1e-4, mismatch=5
    )


def test_cartesian_adj_op_matches_nufft(operator, ref_operator):
    """The adjoint operator has the values, and the scale, of the NUFFT."""
    kspace = kspace_from_op(operator)
    assert_almost_allclose(
        operator.adj_op(kspace),
        ref_operator.adj_op(kspace),
        atol=1e-4,
        rtol=1e-4,
        mismatch=5,
    )


def test_cartesian_data_consistency(operator, ref_operator):
    """The data consistency is adj_op(op(x) - y), and matches the NUFFT."""
    image = image_from_op(operator)
    kspace = kspace_from_op(operator)
    grad = operator.data_consistency(image, kspace)
    for expected in (
        operator.adj_op(operator.op(image) - kspace),
        ref_operator.data_consistency(image, kspace),
    ):
        assert_almost_allclose(grad, expected, atol=1e-4, rtol=1e-4, mismatch=5)
