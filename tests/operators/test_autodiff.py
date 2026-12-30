"""Test the autodiff functionnality."""

import numpy as np
from numpy.testing import assert_allclose
from mrinufft.operators.interfaces.nudft_numpy import get_fourier_matrix
from mrinufft._array_compat import _array_to_torch
from pytest import fixture, mark
from mrinufft.operators import get_operator, MRIFourierCorrected

from helpers import (
    CasesTrajectories,
    case_id,
    cases_of,
    kspace_from_op,
    image_from_op,
    to_interface,
    assert_almost_allclose,
    batched_smaps_from_op,
    param_backends,
    parametrize_array_interface,
    random_smaps,
)

try:
    import torch
except ImportError:
    pass

# n_batchs, n_coils, sense, field_map
_CONFIGS = [
    (1, 1, False, False),
    (1, 4, True, False),
    (1, 4, False, False),
    (2, 4, True, False),
    (2, 4, False, False),
    (1, 4, True, True),
    (2, 4, True, True),
]
# The paired batch is only relevant with SENSE, and without field map.
CONFIGS = [(*c, 0) for c in _CONFIGS] + [
    (*c, paired) for paired in (1, 3) for c in _CONFIGS if c[2] and not c[3]
]


@fixture(
    scope="module",
    params=param_backends("cufinufft", "finufft", "gpunufft", "mlx-nufft"),
)
def backend(request):
    """Backend under test."""
    return request.param


@fixture(
    scope="module",
    params=cases_of(
        CasesTrajectories, "grid2D", "nyquist_radial2D", "nyquist_lowmem_radial3D"
    ),
    ids=case_id,
)
def trajectory(request):
    """Sampling pattern and image shape."""
    return request.param()


@fixture(
    scope="module",
    params=CONFIGS,
    ids=lambda c: "b{}-c{}-sense{}-fmap{}-paired{}".format(*map(int, c)),
)
def config(request):
    """Batch, coils, SENSE, field map and paired batch configuration."""
    return request.param


@fixture(scope="module")
def operator(backend, trajectory, config):
    """Create NUFFT operator with autodiff capabilities."""
    kspace_loc, shape = trajectory
    n_batchs, n_coils, sense, field_map, paired_batch_size = config
    smaps = random_smaps(n_coils, shape) if sense else None
    kspace_loc = kspace_loc.astype(np.float32)
    nufft = get_operator(
        backend_name=backend,
    )(
        samples=kspace_loc,
        shape=shape,
        n_batchs=n_batchs,
        n_coils=n_coils,
        smaps=smaps,
        squeeze_dims=False,
    )
    if field_map:
        return nufft.with_off_resonance_correction(
            b0_map=torch.randn(
                shape,
                dtype=torch.float32,
                device=kspace_loc.device,
            ),
            readout_time=torch.linspace(
                0, 0.030, kspace_loc.shape[-2], dtype=torch.float32
            ),
        ).make_autograd(
            wrt_data=True,
            wrt_traj=True,
            wrt_field_map=True,
            paired_batch=paired_batch_size,  # a slight abuse of attribute.
        )
    else:
        return nufft.make_autograd(
            wrt_data=True,
            wrt_traj=True,
            paired_batch=paired_batch_size,  # a slight abuse of attribute.
        )


def ndft_matrix(operator):
    """Get the NDFT matrix from the operator."""
    ndft = get_fourier_matrix(operator.samples, operator.shape, normalize=True)
    if isinstance(operator.nufft_op, MRIFourierCorrected):
        readout_time = _array_to_torch(
            operator.full_readout_time, device=operator.field_map.device
        )
        return ndft * torch.exp(
            operator.field_map.reshape(1, -1) * readout_time.reshape(-1, 1)
        ).to(device=ndft.device, dtype=ndft.dtype)
    else:
        return ndft


def get_data(operator, interface):
    """Generate k-space and image data based on the interface."""
    if operator.paired_batch:
        ksp_data = to_interface(
            np.stack([kspace_from_op(operator) for _ in range(operator.paired_batch)]),
            interface=interface,
        )
        img_data = to_interface(
            np.stack([image_from_op(operator) for _ in range(operator.paired_batch)]),
            interface=interface,
        )
    else:
        ksp_data = to_interface(kspace_from_op(operator), interface=interface)
        img_data = to_interface(image_from_op(operator), interface=interface)
    return ksp_data, img_data


def compute_adjoint(operator, ksp_data, img_data_ref):
    """Compute adjoint imgs for non-batched mode."""
    adj_data = operator.adj_op(ksp_data).reshape(img_data_ref.shape)

    adj_matrix = ndft_matrix(operator).conj().T

    if operator.smaps is not None:
        smaps = torch.from_numpy(operator.smaps).to(img_data_ref.device)
        adj_data_ndft_smaps = torch.einsum(
            "nm,...m -> ...n", adj_matrix, ksp_data
        ).reshape((operator.n_batchs, operator.n_coils, *operator.shape))
        adj_data_ndft = torch.einsum(
            "c...,bc...->b...", smaps.conj(), adj_data_ndft_smaps
        )[:, None]
    else:
        adj_data_ndft = torch.einsum("nm,...m->...n", adj_matrix, ksp_data).reshape(
            operator.img_full_shape
        )
    return adj_data, adj_data_ndft


def compute_adjoint_batched(operator, ksp_data, img_data_ref):
    """Compute adjoint imgs for batched mode."""
    # paired batched mode will be tested only if sense is True
    smaps = batched_smaps_from_op(operator)

    adj_matrix = ndft_matrix(operator).conj().T
    adj_data = operator.adj_op(ksp_data, smaps=smaps).reshape(img_data_ref.shape)
    smaps = torch.from_numpy(smaps).to(img_data_ref.device)

    adj_data_ndft_smaps = torch.einsum("nm,...m -> ...n", adj_matrix, ksp_data).reshape(
        (operator.paired_batch, operator.n_batchs, operator.n_coils, *operator.shape)
    )
    adj_data_ndft = torch.einsum(
        "vc...,vbc...->vb...", smaps.conj(), adj_data_ndft_smaps
    )[:, :, None]
    return adj_data, adj_data_ndft


def _compare_grad(loss1, loss2, input, **kwargs):
    grad1 = torch.autograd.grad(loss1, input, retain_graph=True, **kwargs)[0]
    grad2 = torch.autograd.grad(loss2, input, retain_graph=True, **kwargs)[0]
    return grad1, grad2


@parametrize_array_interface("torch-gpu", "torch-cpu", argname="interface")
def test_adjoint_and_grad(operator, interface):
    """Test the adjoint and gradient of the operator."""
    if "gpu" in interface:
        operator.samples = operator.samples.to("cuda")
        if operator._grad_wrt_field_map:
            operator.field_map = operator.field_map.to("cuda")
    else:
        operator.samples = operator.samples.cpu()
        if operator._grad_wrt_field_map:
            operator.field_map = operator.field_map.cpu()

    ksp_data, img_data_ref = get_data(operator, interface)
    ksp_data.requires_grad = True

    is_batched = getattr(operator, "paired_batch", 0)

    with torch.autograd.set_detect_anomaly(True):
        if is_batched:
            adj_data, adj_data_ndft = compute_adjoint_batched(
                operator, ksp_data, img_data_ref
            )
        else:
            adj_data, adj_data_ndft = compute_adjoint(operator, ksp_data, img_data_ref)
        loss_nufft = torch.mean(torch.abs(adj_data - img_data_ref) ** 2)
        loss_ndft = torch.mean(torch.abs(adj_data_ndft - img_data_ref) ** 2)

    assert_almost_allclose(
        adj_data.cpu().detach(),
        adj_data_ndft.cpu().detach(),
        atol=(
            1
            if "gpu" in interface and isinstance(operator.nufft_op, MRIFourierCorrected)
            else 1e-1
        ),
        rtol=1e-1,
        mismatch=0.10,
    )
    grad_ndft_ktraj, grad_nufft_ktraj = _compare_grad(
        loss_ndft, loss_nufft, operator.samples
    )
    # FIXME: atol=5e-1 is too loose?
    assert_almost_allclose(
        grad_ndft_ktraj.cpu().numpy(),
        grad_nufft_ktraj.cpu().numpy(),
        atol=5e-1,
        rtol=5e-1,
        mismatch=0.02,
    )

    # Check if nufft and ndft are close in the backprop
    grad_ndft_kdata, grad_nufft_kdata = _compare_grad(loss_ndft, loss_nufft, ksp_data)
    assert_almost_allclose(
        grad_ndft_kdata.cpu().numpy(),
        grad_nufft_kdata.cpu().numpy(),
        atol=7e-3,
        rtol=6e-3,
        mismatch=0.05,
    )

    if isinstance(operator.nufft_op, MRIFourierCorrected):
        grad_ndft_field, grad_nufft_field = _compare_grad(
            loss_ndft,
            loss_nufft,
            operator.field_map,
        )
        assert_almost_allclose(
            grad_ndft_field.cpu().numpy(),
            grad_nufft_field.cpu().numpy(),
            atol=1e-1,
            rtol=1e-1,
            mismatch=0.10,
        )


def compute_forward(operator, ksp_data_ref, img_data):
    """Compute ksps for non-batched mode."""
    ksp_data = operator.op(img_data).reshape(ksp_data_ref.shape)
    if operator.uses_sense:
        smaps = torch.from_numpy(operator.smaps).to(ksp_data_ref.device)
        img_data_smaps = smaps * img_data
        ksp_data_ndft = torch.einsum(
            "mn,...n->...m",
            ndft_matrix(operator),
            img_data_smaps.reshape(operator.n_batchs, operator.n_coils, -1),
        )
    else:
        ksp_data_ndft = torch.einsum(
            "mn,...n->...m",
            ndft_matrix(operator),
            img_data.reshape(operator.n_batchs, operator.n_coils, -1),
        )
    return ksp_data, ksp_data_ndft


def compute_forward_batched(operator, ksp_data_ref, img_data):
    """Compute ksps for batched mode."""
    smaps = batched_smaps_from_op(operator)
    ksp_data = operator.op(img_data, smaps=smaps).reshape(ksp_data_ref.shape)
    smaps = torch.from_numpy(smaps).to(ksp_data_ref.device)
    img_data_smaps = smaps[:, None] * img_data
    ksp_data_ndft = torch.einsum(
        "mn,...n->...m",
        ndft_matrix(operator),
        img_data_smaps.reshape(
            operator.paired_batch, operator.n_batchs, operator.n_coils, -1
        ),
    )
    return ksp_data, ksp_data_ndft


@parametrize_array_interface("torch-gpu", "torch-cpu", argname="interface")
def test_forward_and_grad(operator, interface):
    """Test the adjoint and gradient of the operator."""
    if "gpu" in interface:
        operator.samples = operator.samples.to("cuda")
        if operator._grad_wrt_field_map:
            operator.field_map = operator.field_map.to("cuda")
    else:
        operator.samples = operator.samples.cpu()
        if operator._grad_wrt_field_map:
            operator.field_map = operator.field_map.cpu()

    ksp_data_ref, img_data = get_data(operator, interface)
    img_data.requires_grad = True

    is_batched = getattr(operator, "paired_batch", 0)
    with torch.autograd.set_detect_anomaly(True):
        if is_batched:
            ksp_data, ksp_data_ndft = compute_forward_batched(
                operator, ksp_data_ref, img_data
            )
        else:
            ksp_data, ksp_data_ndft = compute_forward(operator, ksp_data_ref, img_data)
        loss_nufft = torch.mean(torch.abs(ksp_data - ksp_data_ref) ** 2)
        loss_ndft = torch.mean(torch.abs(ksp_data_ndft - ksp_data_ref) ** 2)

    # FIXME: This check can be tighter for Nyquist cases
    assert_almost_allclose(
        ksp_data.cpu().detach(),
        ksp_data_ndft.cpu().detach(),
        atol=(
            1
            if "gpu" in interface and isinstance(operator.nufft_op, MRIFourierCorrected)
            else 1e-1
        ),
        rtol=1e-1,
        mismatch=0.10,
    )

    # Check if nufft and ndft w.r.t image  are close in the backprop
    grad_ndft_kdata, grad_nufft_kdata = _compare_grad(loss_ndft, loss_nufft, img_data)
    assert_allclose(
        grad_ndft_kdata.cpu().numpy(),
        grad_nufft_kdata.cpu().numpy(),
        atol=6e-3,
    )

    # Check if nufft and ndft w.r.t trajectory are close in the backprop

    grad_ndft_ktraj, grad_nufft_ktraj = _compare_grad(
        loss_ndft, loss_nufft, operator.samples
    )
    assert_allclose(
        grad_ndft_ktraj.cpu().numpy(),
        grad_nufft_ktraj.cpu().numpy(),
        atol=5e-1,
    )

    # check if nufft and ndft w.r.t field_amap are close in the backprop

    if hasattr(operator, "readout_time"):
        grad_ndft_field, grad_nufft_field = _compare_grad(
            loss_ndft,
            loss_nufft,
            operator.field_map,
            allow_unused=True,
        )
        assert_allclose(
            grad_ndft_field.cpu().numpy(),
            grad_nufft_field.cpu().numpy(),
            atol=5e-1,
        )


@mark.parametrize("backend", param_backends("finufft", "cufinufft"))
@parametrize_array_interface("torch-cpu")
@mark.parametrize("shape", [(15, 16), (9, 8, 7)])
@mark.parametrize("adjoint", [False, True])
def test_trajectory_gradient_odd_size(backend, array_interface, shape, adjoint):
    """The trajectory gradient is exact for odd image sizes."""
    rng = np.random.default_rng(0)
    samples = rng.uniform(-np.pi, np.pi, (100, len(shape))).astype(np.float32)
    operator = get_operator(backend, wrt_data=False, wrt_traj=True)(
        samples, shape, squeeze_dims=False
    )
    operator.samples = torch.tensor(samples, requires_grad=True)
    image = torch.randn(1, 1, *shape, dtype=torch.complex64)
    kspace = torch.randn(1, 1, len(samples), dtype=torch.complex64)

    # `get_fourier_matrix` is half a voxel off for the odd sizes.
    axes = [torch.arange(size) - size // 2 for size in shape]
    positions = torch.stack(torch.meshgrid(*axes, indexing="ij")).reshape(
        len(shape), -1
    )
    phase = operator.samples @ positions.to(torch.float32)
    ndft = torch.exp(-1j * phase) * operator.inv_norm_factor
    if adjoint:
        result = torch.vdot(image.ravel(), operator.adj_op(kspace).ravel())
        expected = torch.vdot(image.ravel(), ndft.mH @ kspace.ravel())
    else:
        result = torch.vdot(kspace.ravel(), operator.op(image).ravel())
        expected = torch.vdot(kspace.ravel(), ndft @ image.ravel())
    grad, expected_grad = (
        torch.autograd.grad(loss.real, operator.samples)[0]
        for loss in (result, expected)
    )
    assert_allclose(grad, expected_grad, atol=1e-3 * abs(expected_grad).max())
