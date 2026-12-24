"""Test NUFFT with simultaneous subspace projection."""

import numpy as np
import numpy.testing as npt
import pytest
from pytest import fixture, mark

from helpers import (
    from_interface,
    param_backends,
    parametrize_array_interface,
    random_smaps,
    to_interface,
)
from mrinufft import get_operator
from mrinufft.extras import make_b0map
from mrinufft.operators import MRISubspace
from mrinufft.trajectories import initialize_2D_radial


def case_multicontrast2D(Nt=48, Nc=8, Ns=256, N=64):
    """Create a 2D radial trajectory, split in Nt contrasts."""
    trajectory = initialize_2D_radial(Nc * Nt, Ns, tilt="mri-golden")
    return trajectory.reshape(Nt, Nc, Ns, 2), (N, N)


@fixture(scope="module", params=param_backends("finufft", "cufinufft", "gpunufft"))
def backend(request):
    """Backend under test."""
    return request.param


@fixture(
    scope="module",
    params=[(1, 1, False), (4, 3, False), (2, 1, True), (2, 3, True)],
    ids=["single", "batch_coils", "sense", "batch_sense"],
)
def config(request):
    """Number of coils, number of batches and SENSE."""
    return request.param


@fixture(scope="module")
def operator(backend, config):
    """Generate a subspace operator."""
    kspace_locs, shape = case_multicontrast2D()
    n_coils, n_batchs, sense = config
    smaps = random_smaps(n_coils, shape) if sense else None
    kspace_locs = kspace_locs.astype(np.float32)

    _op = get_operator(backend)(
        kspace_locs,
        shape,
        n_coils=n_coils,
        n_batchs=n_batchs,
        smaps=smaps,
        squeeze_dims=False,
    )

    # generate random orthonormal basis
    train_data = np.exp(-4 * np.arange(48)[:, None] / np.arange(1, 1000, 1))
    _, _, _basis = np.linalg.svd(train_data.T, full_matrices=False)
    _basis = _basis[:5]
    _basis = _basis.astype(_op.cpx_dtype)

    # get reference operator
    ref_operator = [
        get_operator(backend)(
            samples=kspace_locs[n],
            shape=shape,
            n_coils=n_coils,
            n_batchs=n_batchs,
            smaps=smaps,
            squeeze_dims=False,
        )
        for n in range(_basis.shape[-1])
    ]

    return MRISubspace(_op, _basis), ref_operator, _basis


@fixture(scope="module")
def image_data(operator):
    """Generate a random image."""
    _operator = operator[0]
    _shape = _operator.shape
    if _operator._fourier_op.uses_sense:
        shape = (_operator.n_batchs, *_shape)
    else:
        shape = (_operator.n_batchs, _operator.n_coils, *_shape)

    img = (1j * np.zeros(shape)).astype(_operator._fourier_op.cpx_dtype)
    img += np.zeros(shape).astype(_operator._fourier_op.cpx_dtype)
    img[..., 32, 32] = 1.0

    sig = np.exp(-4 * np.arange(48) / 200.0)
    weights = _operator.subspace_basis @ sig
    image = np.stack([weights[n] * img for n in range(_operator.n_coeffs)], axis=0)
    return np.ascontiguousarray(image.swapaxes(0, 1))


@fixture(scope="module")
def kspace_data(operator):
    """Generate a random image."""
    _operator = operator[0]
    n_samples = int(_operator.n_samples / _operator.n_frames)
    shape = (_operator.n_batchs, _operator.n_coils, n_samples)
    kspace = (1j * np.zeros(shape)).astype(_operator._fourier_op.cpx_dtype)
    kspace += np.ones(shape).astype(_operator._fourier_op.cpx_dtype)

    sig = np.exp(-4 * np.arange(48) / 200.0)
    kspace = sig[:, None, None, None] * kspace[None, ...]
    return np.ascontiguousarray(kspace.swapaxes(0, 1))


@parametrize_array_interface("numpy", "cupy")
def test_subspace_op(operator, array_interface, image_data):
    subspace_op, ref_op, subspace_basis = operator

    # get reference
    # 1. back-project to time/contrast-domain image space
    tmp = image_data.swapaxes(0, 1)
    tmp = tmp[..., None].swapaxes(0, -1)[0, ...]
    tmp = tmp @ subspace_basis.conj()
    tmp = tmp[None, ...].swapaxes(0, -1)[..., 0]

    # 2. apply NUFFT
    tmp = [ref_op[n].op(tmp[n]) for n in range(tmp.shape[0])]
    tmp = np.stack(tmp, axis=0)
    kspace_ref = tmp.swapaxes(0, 1)

    # actual computation
    image_data = to_interface(image_data, array_interface)
    kspace = from_interface(subspace_op.op(image_data), array_interface)

    npt.assert_allclose(kspace, kspace_ref, rtol=1e-3, atol=1e-3)


@parametrize_array_interface("numpy", "cupy")
def test_subspace_op_adj(operator, array_interface, kspace_data):
    subspace_op, ref_op, subspace_basis = operator

    # get reference
    # 1. apply adjoint NUFFT
    tmp = kspace_data.swapaxes(0, 1)
    tmp = [ref_op[n].adj_op(tmp[n]) for n in range(tmp.shape[0])]

    # 2. project to subspace image space
    tmp = np.stack(tmp, axis=-1)
    tmp = tmp @ subspace_basis.T
    tmp = tmp[None, ...].swapaxes(0, -1)[..., 0]
    image_ref = tmp.swapaxes(0, 1)

    # actual computation
    kspace_data = to_interface(kspace_data, array_interface)
    image = from_interface(subspace_op.adj_op(kspace_data), array_interface)
    if subspace_op.backend == "finufft":
        npt.assert_allclose(image, image_ref, rtol=0.5, atol=1e-3)
    else:
        npt.assert_allclose(image, image_ref, rtol=1e-3, atol=1e-3)


@parametrize_array_interface("numpy", "cupy")
def test_data_consistency(
    operator,
    array_interface,
    image_data,
    kspace_data,
):
    """Test the data consistency operation."""
    subspace_op, _, _ = operator
    image_data = to_interface(image_data, array_interface)
    kspace_data = to_interface(kspace_data, array_interface)

    res = subspace_op.data_consistency(image_data, kspace_data)
    tmp = subspace_op.op(image_data)
    res2 = subspace_op.adj_op(tmp - kspace_data)

    res = res.reshape(-1, *subspace_op.shape)
    res2 = res2.reshape(-1, *subspace_op.shape)

    res = from_interface(res, array_interface)
    res2 = from_interface(res2, array_interface)
    atol = 1e-3
    rtol = 1e-3
    # FIXME 2D Sense is not very accurate...
    if len(subspace_op.shape) == 2 and subspace_op._fourier_op.uses_sense:
        print("Reduced accuracy for 2D Sense")
        atol = 1e-1
        rtol = 1e-1
    if subspace_op.backend == "finufft":
        print("Reduced accuracy for finufft")
        atol = 1e-3
        rtol = 1e-2
    npt.assert_allclose(res, res2, atol=atol, rtol=rtol)


@mark.parametrize("complex_basis", [False, True], ids=["real", "complex"])
@parametrize_array_interface("numpy", "cupy")
def test_subspace_gram(operator, array_interface, complex_basis):
    """The Toeplitz Gram operator matches the direct one."""
    nufft, basis = operator[0]._fourier_op, operator[2]
    if complex_basis:
        basis = basis * np.exp(1j * np.linspace(0, 3, basis.size)).reshape(basis.shape)
    subspace_op = MRISubspace(nufft, basis.astype(nufft.cpx_dtype))

    shape = nufft.img_full_shape
    shape = (shape[0], subspace_op.n_coeffs, *shape[1:])
    rng = np.random.default_rng(0)
    image = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    image = to_interface(image.astype(nufft.cpx_dtype), array_interface)

    direct = from_interface(subspace_op.gram_op(image, toeplitz=False), array_interface)
    gram = from_interface(subspace_op.gram_op(image), array_interface)
    assert np.isrealobj(subspace_op._toeplitz_kernel) != complex_basis
    assert gram.shape == direct.shape
    # gpuNUFFT is less accurate.
    rtol = 5e-2 if nufft.backend == "gpunufft" else 1e-3
    assert np.linalg.norm(gram - direct) < rtol * np.linalg.norm(direct)

    with pytest.raises(ValueError, match="Image shape"):
        subspace_op.gram_op(image[..., :-2])


def test_subspace_gram_off_resonance(backend):
    """The Gram operator uses the direct method for off-resonance."""
    samples, shape = case_multicontrast2D(Nt=4, N=32)
    samples = samples.astype(np.float32)
    b0_map, mask = make_b0map(shape)
    orc_nufft = get_operator(backend)(samples, shape).with_off_resonance_correction(
        b0_map=b0_map,
        mask=mask,
        readout_time=np.linspace(0, 1e-2, samples.size // 2, dtype=np.float32),
    )
    subspace_op = MRISubspace(orc_nufft, np.eye(4, dtype=np.float32)[:2])
    image = np.ones((2, *shape), dtype=np.complex64)
    direct = subspace_op.adj_op(subspace_op.op(image))
    npt.assert_allclose(subspace_op.gram_op(image), direct, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError, match="not available for MRIFourierCorrected"):
        subspace_op.compute_toeplitz_kernel()


def test_data_consistency_readonly(operator, image_data, kspace_data):
    """Test that the data consistency does not modify the input parameters data."""
    subspace_op, _, _ = operator
    kspace_tmp = kspace_data.copy()
    image_tmp = image_data.copy()
    kspace_tmp.setflags(write=False)
    image_tmp.setflags(write=False)
    subspace_op.data_consistency(image_data, kspace_tmp)
    npt.assert_equal(kspace_tmp, kspace_data)
    npt.assert_equal(image_tmp, image_data)


# def test_gradient_lipschitz(operator, image_data, kspace_data):
#     """Test the gradient lipschitz constant."""
#     subspace_op, _, _ = operator

#     img = image_data.copy()
#     kspace = kspace_data.copy()

#     for _ in range(10):
#         grad = subspace_op.data_consistency(img, kspace)
#         norm = np.linalg.norm(grad)
#         grad /= norm
#         np.copyto(img, grad.reshape(*img.shape))
#         norm_prev = norm

#     # TODO: check that the value is "not too far" from 1
#     # TODO: to do the same with density compensation
#     assert (norm - norm_prev) / norm_prev < 1e-3
