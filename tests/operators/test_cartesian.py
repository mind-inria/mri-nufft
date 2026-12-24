"""Dedicated tests for Cartesian operator."""

import numpy as np
from pytest import fixture, mark
from mrinufft import get_operator

from helpers import (
    assert_adjoint,
    assert_allclose,
    case_id,
    cases_of,
    image_from_op,
    parametrize_array_interface,
    random_smaps,
    to_interface,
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


@fixture(scope="module", params=cases_of(CasesCartesian), ids=case_id)
def operator(request):
    """Generate a Cartesian operator."""
    mask, shape = request.param()
    return get_operator("cartesian")(mask, shape)


@parametrize_array_interface()
def test_cartesian_autoadjoint(operator, array_interface):
    """Test the auto-adjoint property of the Cartesian operator."""
    assert_adjoint(operator, array_interface)


@parametrize_array_interface()
@mark.parametrize("n_trans", [1, 4])
def test_cartesian_smaps(array_interface, n_trans):
    """Test that the sensitivity maps are applied."""
    mask, shape = CasesCartesian().case_random_lines2D()
    smaps = random_smaps(4, shape)
    sense = get_operator("cartesian")(
        mask, shape, n_coils=4, n_trans=n_trans, smaps=smaps
    )
    per_coil = get_operator("cartesian")(mask, shape, n_coils=4)

    assert_adjoint(sense, array_interface)
    image = image_from_op(sense).reshape(shape)
    ksp = sense.op(to_interface(image, array_interface))
    expected = per_coil.op(image * smaps)
    assert_allclose(ksp, expected, atol=1e-5, rtol=1e-5, interface=array_interface)
    grad = sense.data_consistency(to_interface(image, array_interface), 0 * ksp)
    expected = np.sum(smaps.conj() * per_coil.adj_op(expected), axis=0)
    assert_allclose(grad, expected, atol=1e-5, rtol=1e-4, interface=array_interface)


def test_cartesian_n_samples():
    """Test the number of samples."""
    mask, shape = CasesCartesian().case_random_lines2D(N=64, n_lines=10)
    n_samples = get_operator("cartesian")(mask, shape).n_samples
    assert isinstance(n_samples, int)
    assert n_samples == 640


def test_cartesian_norm_factor_scaling():
    """Test that MRICartesianOperator uses orthonormal FFT scaling."""
    N = 64
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))).astype(
        np.complex64
    )
    op = get_operator("cartesian")(np.ones((N, N), dtype=bool), (N, N))
    assert np.isclose(op.norm_factor, 2.0)
    assert np.isclose(np.linalg.norm(op.op(x)) / np.linalg.norm(x), 0.5, rtol=1e-5)
    assert_allclose(
        op.adj_op(op.op(x)), x / (op.norm_factor**2), atol=1e-5, rtol=1e-5, interface="numpy"
    )
