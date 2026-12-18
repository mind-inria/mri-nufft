"""Pooled NUFFT: equal to the operator of all the samples."""

import numpy as np
import numpy.testing as npt
import pytest

from mrinufft.operators import check_backend, get_operator
from mrinufft._array_compat import AUTOGRAD_AVAILABLE, CUPY_AVAILABLE

SHAPE, N_FRAMES, K = (16, 16), 5, 200


def _backends():
    for backend in ("finufft", "cufinufft", "gpunufft"):
        yield pytest.param(
            backend,
            marks=pytest.mark.skipif(not check_backend(backend), reason="unavailable"),
        )


@pytest.fixture(params=list(_backends()))
def backend(request):
    return request.param


def _n_gpus():
    if not CUPY_AVAILABLE:
        return 0
    import cupy as cp

    return cp.cuda.runtime.getDeviceCount()


@pytest.fixture(
    params=[
        (1, 1),
        pytest.param((1, 2), marks=pytest.mark.skipif(_n_gpus() < 1, reason="no GPU")),
        pytest.param((2, 1), marks=pytest.mark.skipif(_n_gpus() < 2, reason="1 GPU")),
    ],
    ids=["serial", "2jobs", "2gpus"],
)
def workers(request):
    """``(n_gpus, n_jobs_per_gpu)`` of the pooled operator."""
    return request.param


@pytest.fixture(params=[1, 2], ids=["nocoil", "sense"])
def n_coils(request):
    return request.param


@pytest.fixture
def data(n_coils):
    rng = np.random.default_rng(0)
    samples = rng.uniform(-0.5, 0.5, (N_FRAMES, K, 2)).astype(np.float32)
    smaps = None
    if n_coils > 1:
        smaps = rng.standard_normal((n_coils, *SHAPE)) + 1j * rng.standard_normal(
            (n_coils, *SHAPE)
        )
        smaps = smaps.astype(np.complex64)
    img = (rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)).astype(
        np.complex64
    )
    ksp = rng.standard_normal((n_coils, N_FRAMES * K)) + 1j * rng.standard_normal(
        (n_coils, N_FRAMES * K)
    )
    return samples, smaps, img, ksp.astype(np.complex64)


def _ops(backend, samples, smaps, n_coils, workers=(1, 1)):
    kw = dict(shape=SHAPE, n_coils=n_coils, smaps=smaps, squeeze_dims=False)
    full = get_operator(backend)(samples.reshape(-1, 2), **kw)
    pooled = get_operator(backend)(samples[0], **kw).with_pooled(samples, *workers)
    return full, pooled


def _np(a):
    """Host numpy array of a numpy, cupy or torch array."""
    if hasattr(a, "detach"):
        a = a.detach().cpu()
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _close(a, b):
    a, b = _np(a), _np(b)
    npt.assert_allclose(a, b, atol=1e-3 * np.abs(b).max(), rtol=0)


def test_pooled_equals_full(backend, n_coils, data, workers):
    samples, smaps, img, ksp = data
    full, pooled = _ops(backend, samples, smaps, n_coils, workers)
    x = img if smaps is not None else np.broadcast_to(img, (n_coils, *SHAPE)).copy()
    assert pooled.n_samples == full.n_samples
    npt.assert_allclose(_np(pooled.samples), _np(full.samples), atol=1e-6)
    _close(pooled.op(x), full.op(x))
    _close(pooled.adj_op(ksp), full.adj_op(ksp))
    _close(pooled.data_consistency(x, ksp), full.data_consistency(x, ksp))


def test_pooled_off_resonance(backend, data, workers):
    samples, smaps, img, ksp = data
    b0 = np.random.default_rng(1).uniform(-50, 50, SHAPE).astype(np.float32)
    t = np.linspace(0, 5e-3, 50, dtype=np.float32)  # one readout: 4 shots a frame
    orc = dict(b0_map=b0, readout_time=t, interpolator={"name": "svd", "n_bins": 64})
    full, pooled = _ops(backend, samples, None, 1)
    full = full.with_off_resonance_correction(**orc)
    one = get_operator(backend)(samples[0], shape=SHAPE, squeeze_dims=False)
    pooled = one.with_off_resonance_correction(**orc).with_pooled(samples, *workers)
    _close(pooled.op(img), full.op(img))
    _close(pooled.adj_op(ksp[:1]), full.adj_op(ksp[:1]))


def test_frames_must_divide(data):
    samples = data[0]
    if not check_backend("finufft"):
        pytest.skip("finufft unavailable")
    op = get_operator("finufft")(samples[0], shape=SHAPE)
    with pytest.raises(ValueError, match="frames"):
        op.with_pooled(samples.reshape(-1, 2)[:-1])


def test_density_rejected(data):
    samples = data[0]
    if not check_backend("finufft"):
        pytest.skip("finufft unavailable")
    op = get_operator("finufft")(samples[0], shape=SHAPE, density=True)
    with pytest.raises(ValueError, match="Density"):
        op.with_pooled(samples)


@pytest.mark.skipif(not AUTOGRAD_AVAILABLE, reason="torch unavailable")
@pytest.mark.parametrize("wrt_traj", [False, True], ids=["data", "traj"])
def test_pooled_autodiff(backend, n_coils, data, wrt_traj, workers):
    import torch

    samples, smaps, img, ksp = data
    full, pooled = _ops(backend, samples, smaps, n_coils, workers)
    # cufinufft computes the trajectory gradient on the GPU
    device = "cuda" if backend == "cufinufft" else "cpu"
    grads = []
    for op in (full, pooled):
        nufft = op.make_autograd(wrt_data=True, wrt_traj=wrt_traj)
        c = 1 if smaps is not None else n_coils
        x = torch.tensor(np.broadcast_to(img, (1, c, *SHAPE)).copy(), device=device)
        x.requires_grad = True
        y = torch.tensor(ksp[None], device=device)
        # ||A x - y||^2 and ||A^H y||^2 exercise both autograd functions
        loss = (nufft.op(x) - y).abs().pow(2).sum() + nufft.adj_op(y).abs().pow(2).sum()
        loss.backward()
        grads.append([x.grad] + ([nufft._samples_torch.grad] if wrt_traj else []))
    for g_pooled, g_full in zip(grads[1], grads[0]):
        _close(g_pooled, g_full)
