"""Test for the stacked NUFFT operators.

The tests compares the stacked NUFFT (which uses FFT in the z-direction)
and the fully 3D ones.
"""

import numpy as np
import numpy.testing as npt
import pytest
from pytest import fixture, mark

from helpers import (
    CasesTrajectories,
    assert_adjoint,
    case_id,
    cases_of,
    from_interface,
    image_from_op,
    kspace_from_op,
    parametrize_array_interface,
    random_smaps,
    to_interface,
)
from mrinufft import get_operator
from mrinufft.operators.stacked import (
    MRIStackedNUFFT,
    MRIStackedNUFFTGPU,
    stacked2traj3d,
    traj3d2stacked,
)


@fixture(
    scope="module",
    params=[
        pytest.param(
            (MRIStackedNUFFT, "finufft"), marks=mark.backend("finufft"), id="finufft"
        ),
        pytest.param(
            (MRIStackedNUFFTGPU, "cufinufft"),
            marks=mark.backend("cufinufft"),
            id="cufinufft-gpu",
        ),
    ],
)
def stacked_class(request):
    """Stacked operator class and the backend of its 2D NUFFT."""
    return request.param


@fixture(
    scope="module",
    params=cases_of(CasesTrajectories, "random2D", "radial2D"),
    ids=case_id,
)
def trajectory(request):
    """Sampling pattern and image shape."""
    return request.param()


@fixture(
    scope="module",
    params=[(1, 1, False), (3, 4, False), (3, 4, True)],
    ids=["single", "batch_coils", "batch_sense"],
)
def config(request):
    """Number of batches, number of coils and SENSE."""
    return request.param


@fixture(scope="module", params=["full", "random_mask"])
def z_index(request):
    """Kind of z_index: all partitions or a random subset."""
    return request.param


@fixture(scope="module")
def operator(stacked_class, trajectory, config, z_index):
    """Initialize the stacked and non-stacked operators."""
    cls, backend = stacked_class
    kspace_locs, shape = trajectory
    n_batchs, n_coils, sense = config
    shape3d = (*shape, 14)  # a few partitions keep the 3D reference cheap

    if z_index == "full":
        z_index = np.arange(shape3d[-1])
        z_index_ = z_index
    elif z_index == "random_mask":
        z_index = np.random.rand(shape3d[-1]) > 0.5
        z_index_ = np.arange(shape3d[-1])[z_index]

    kspace_locs3d = stacked2traj3d(kspace_locs, z_index_, shape3d[-1])
    # smaps support
    if sense:
        smaps = 1j * np.random.rand(n_coils, *shape3d)
        smaps += np.random.rand(n_coils, *shape3d)
    else:
        smaps = None

    # Setup the operators
    ref = get_operator(backend)(
        kspace_locs3d,
        shape=shape3d,
        n_coils=n_coils,
        n_batchs=n_batchs,
        smaps=smaps,
    )

    extra = {}
    if cls is MRIStackedNUFFTGPU:
        extra["n_trans"] = 2 if n_coils > 1 else 1
    stacked = cls(
        samples=kspace_locs,
        shape=shape3d,
        z_index=z_index,
        backend=backend,
        n_coils=n_coils,
        n_batchs=n_batchs,
        smaps=smaps,
        **extra,
    )
    return stacked, ref


@fixture(scope="module")
def stacked_op(operator):
    """Return operator."""
    return operator[0]


@fixture(scope="module")
def ref_op(operator):
    """Return ref operator."""
    return operator[1]


@fixture(scope="module")
def image_data(stacked_op):
    """Generate a random image."""
    return image_from_op(stacked_op)


@fixture(scope="module")
def kspace_data(stacked_op):
    """Generate a random kspace data."""
    return kspace_from_op(stacked_op)


@parametrize_array_interface("numpy", "cupy")
def test_stack_forward(operator, array_interface, ref_op, stacked_op, image_data):
    """Compare the stack interface to the 3D NUFFT implementation."""
    image_data_ = to_interface(image_data, array_interface)
    kspace_nufft_ = stacked_op.op(image_data_).squeeze()
    kspace_ref_ = ref_op.op(image_data_).squeeze()
    kspace_nufft = from_interface(kspace_nufft_, array_interface)
    kspace_ref = from_interface(kspace_ref_, array_interface)
    npt.assert_allclose(kspace_nufft, kspace_ref, atol=1e-4, rtol=1e-1)


@parametrize_array_interface("numpy", "cupy")
def test_stack_backward(operator, array_interface, stacked_op, ref_op, kspace_data):
    """Compare the stack interface to the 3D NUFFT implementation."""
    kspace_data_ = to_interface(kspace_data, array_interface)
    image_nufft_ = stacked_op.adj_op(kspace_data_).squeeze()
    image_ref_ = ref_op.adj_op(kspace_data_).squeeze()
    image_nufft = from_interface(image_nufft_, array_interface)
    image_ref = from_interface(image_ref_, array_interface)
    npt.assert_allclose(image_nufft, image_ref, atol=1e-4, rtol=1e-1)


def test_stack_auto_adjoint(stacked_op):
    """Test the adjoint property of the stacked NUFFT operator."""
    assert_adjoint(stacked_op, n_draws=1, rtol=1e-4)


def test_stack_reuse(stacked_op):
    """The stacked operator can be built around an existing 2D operator."""
    nufft_2d = stacked_op.operator
    extra = {}
    if isinstance(stacked_op, MRIStackedNUFFTGPU):
        extra["n_trans"] = stacked_op.n_trans
    reuse_op = type(stacked_op)(
        backend=nufft_2d,
        shape=stacked_op.shape,
        samples=stacked_op.samples,
        z_index=stacked_op.z_index,
        n_coils=stacked_op.n_coils,
        n_batchs=stacked_op.n_batchs,
        smaps=stacked_op.smaps,
        **extra,
    )
    assert reuse_op.operator is nufft_2d


@mark.backend("finufft")
@mark.parametrize("sense", [True, False])
def test_stack_single_precision(sense):
    """Single precision samples give single precision outputs."""
    samples, shape = CasesTrajectories().case_random2D(M=100, N=16)
    shape = (*shape, 14)
    stacked = MRIStackedNUFFT(
        samples=samples.astype(np.float32),
        shape=shape,
        backend="finufft",
        z_index=np.arange(0, 14, 2),
        n_coils=2,
        smaps=random_smaps(2, shape) if sense else None,
    )
    ksp = stacked.op(image_from_op(stacked))
    assert ksp.dtype == np.complex64
    assert stacked.adj_op(ksp).dtype == np.complex64


def test_stacked2traj3d():
    """Test the conversion from stacked to 3d trajectory."""
    dimz = 64
    traj2d = np.random.rand(100, 2) - 0.5
    z_index = np.random.choice(dimz, 20, replace=False)

    traj3d = stacked2traj3d(traj2d, z_index, dimz)

    traj2d_back, z_index_back = traj3d2stacked(traj3d, dimz)

    npt.assert_allclose(traj2d_back, traj2d)
    npt.assert_allclose(z_index_back, z_index)


def test_stack_update_samples(stacked_class):
    """Updating the samples matches an operator built on the new samples."""
    cls, backend = stacked_class
    samples, shape2d = CasesTrajectories().case_random2D()
    new_samples, _ = CasesTrajectories().case_random2D(seed=1)
    shape = (*shape2d, 8)

    def stacked_operator(samples2d, z_index):
        return cls(
            samples=stacked2traj3d(samples2d, z_index, shape[-1]),
            shape=shape,
            backend=backend,
            n_coils=2,
            smaps=None,
        )

    updated = stacked_operator(samples, np.arange(0, 8, 2))
    updated.update_samples(stacked2traj3d(new_samples, np.arange(1, 8, 2), shape[-1]))
    expected = stacked_operator(new_samples, np.arange(1, 8, 2))
    npt.assert_array_equal(updated.z_index, expected.z_index)
    npt.assert_allclose(updated.samples, expected.samples)
    image = image_from_op(expected)
    ksp = expected.op(image)
    npt.assert_allclose(updated.op(image), ksp, atol=1e-4 * np.abs(ksp).max())


@mark.backend("cufinufft")
@mark.parametrize("smaps_interface", ["numpy", "cupy"])
def test_stacked_smaps_cached(smaps_interface):
    """Smaps kept on the GPU give the same results as smaps in host memory."""
    samples, shape = CasesTrajectories().case_radial2D()
    shape3d = (*shape, 14)
    smaps = random_smaps(4, shape3d)
    kwargs = dict(shape=shape3d, z_index=np.arange(14), n_coils=4, n_trans=2)
    host = MRIStackedNUFFTGPU(samples, smaps=smaps, **kwargs)
    cached = MRIStackedNUFFTGPU(
        samples,
        smaps=to_interface(smaps, smaps_interface),
        smaps_cached=smaps_interface == "numpy",
        **kwargs,
    )
    assert cached.smaps_cached and not host.smaps_cached
    image, kspace = image_from_op(host), kspace_from_op(host)
    npt.assert_allclose(cached.op(image), host.op(image), rtol=1e-5, atol=1e-6)
    npt.assert_allclose(
        cached.adj_op(kspace), host.adj_op(kspace), rtol=1e-5, atol=1e-6
    )


@mark.backend("cufinufft")
@mark.parametrize("n_trans", [1, 2, 3])
@mark.parametrize("sense", [False, True], ids=["calibless", "sense"])
@mark.parametrize(
    "dim_z, z_index",
    [(14, None), (13, None), (13, [9, 0, 4])],
    ids=["even", "odd", "odd-masked"],
)
@parametrize_array_interface("numpy", "cupy")
def test_stacked_gpu_matches_cpu(array_interface, dim_z, z_index, sense, n_trans):
    """The GPU operator matches the generic one, also if chunks span two batches."""
    samples, shape = CasesTrajectories().case_random2D()
    shape3d = (*shape, dim_z)
    kwargs = dict(
        shape=shape3d,
        z_index=z_index,
        n_batchs=3,
        n_coils=2,
        smaps=random_smaps(2, shape3d) if sense else None,
    )
    ref = MRIStackedNUFFT(samples, backend="cufinufft", **kwargs)
    stacked = MRIStackedNUFFTGPU(samples, n_trans=n_trans, **kwargs)
    for func, data in (("op", image_from_op(ref)), ("adj_op", kspace_from_op(ref))):
        result = getattr(stacked, func)(to_interface(data, array_interface))
        # The generic operator has no coil axis in its SENSE adjoint.
        npt.assert_allclose(
            from_interface(result, array_interface),
            getattr(ref, func)(data).reshape(result.shape),
            rtol=1e-3,
            atol=1e-4,
        )


@mark.backend("cufinufft")
def test_stacked_gpu_z_index_in_place():
    """The operator follows the changes of ``z_index``, also in place."""
    samples, shape = CasesTrajectories().case_random2D()
    kwargs = dict(shape=(*shape, 14), n_coils=1)
    operator = MRIStackedNUFFTGPU(samples, z_index=np.array([0, 4, 9]), **kwargs)
    image, kspace = image_from_op(operator), kspace_from_op(operator)
    operator.op(image)
    operator.z_index[:] = [2, 13, 5]
    ref = MRIStackedNUFFTGPU(samples, z_index=np.array([2, 13, 5]), **kwargs)
    npt.assert_allclose(operator.op(image), ref.op(image), rtol=1e-5, atol=1e-6)
    npt.assert_allclose(
        operator.adj_op(kspace), ref.adj_op(kspace), rtol=1e-5, atol=1e-6
    )
