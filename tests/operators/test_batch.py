"""Test for batch computations.

Only finufft, cufinufft and gpunufft support batch computations.
"""

import time

import numpy as np
import numpy.testing as npt
import pytest
from pytest import fixture, mark
from helpers import (
    CasesBatch,
    CasesTrajectories,
    case_id,
    cases_of,
    from_interface,
    image_from_op,
    kspace_from_op,
    param_backends,
    parametrize_array_interface,
    random_smaps,
    to_interface,
)
from mrinufft import get_operator
from mrinufft._array_compat import _array_to_numpy
from mrinufft.extras import loss_l2_reg


@fixture(
    scope="module",
    params=param_backends(
        "finufft", "cufinufft", "gpunufft", "torchkbnufft-cpu", "torchkbnufft-gpu"
    ),
)
def backend(request):
    """Backend under test."""
    return request.param


@fixture(
    scope="module",
    params=cases_of(CasesTrajectories, "nyquist_radial2D", "nyquist_radial3D"),
    ids=case_id,
)
def trajectory(request):
    """Sampling pattern and image shape."""
    return request.param()


@fixture(scope="module", params=cases_of(CasesBatch), ids=case_id)
def config(request):
    """Batch, coils and SENSE configuration."""
    return request.param()


@fixture(scope="module")
def operator(backend, trajectory, config):
    """Generate a batch operator."""
    kspace_locs, shape = trajectory
    n_batchs, n_coils, n_trans, sense = config
    if n_trans != 1 and backend == "gpunufft":
        pytest.skip("Duplicate case.")
    return get_operator(backend)(
        kspace_locs.astype(np.float32),
        shape,
        n_coils=n_coils,
        smaps=random_smaps(n_coils, shape) if sense else None,
        n_batchs=n_batchs,
        n_trans=n_trans,
        squeeze_dims=False,
    )


@fixture(scope="module")
def flat_operator(operator):
    """Generate a batch operator with n_batch=1."""
    return get_operator(operator.backend)(
        operator.samples,
        operator.shape,
        n_coils=operator.n_coils,
        smaps=operator.smaps,
        squeeze_dims=False,
        n_trans=1,
    )


@fixture(scope="module")
def image_data(operator):
    """Generate a random image, with positive real and imaginary parts."""
    img = (1j * np.random.rand(*operator.img_full_shape)).astype(operator.cpx_dtype)
    img += np.random.rand(*operator.img_full_shape).astype(operator.cpx_dtype)
    return img


@fixture(scope="module")
def kspace_data(operator):
    """Generate a random kspace, with positive real and imaginary parts."""
    kspace = (1j * np.random.rand(*operator.ksp_full_shape)).astype(operator.cpx_dtype)
    kspace += np.random.rand(*operator.ksp_full_shape).astype(operator.cpx_dtype)
    return kspace


@parametrize_array_interface("numpy", "cupy")
def test_batch_op(operator, array_interface, flat_operator, image_data):
    """Test the batch type 2 (forward)."""
    image_data = to_interface(image_data, array_interface)

    kspace_batched = from_interface(operator.op(image_data), array_interface)

    if operator.uses_sense:
        image_flat = image_data.reshape(-1, *operator.shape)
    else:
        image_flat = image_data.reshape(-1, operator.n_coils, *operator.shape)
    kspace_flat = [None] * operator.n_batchs
    for i in range(len(kspace_flat)):
        kspace_flat[i] = from_interface(
            flat_operator.op(image_flat[i]), array_interface
        )

    kspace_flat = np.reshape(
        np.concatenate(kspace_flat, axis=0),
        (operator.n_batchs, operator.n_coils, operator.n_samples),
    )
    npt.assert_array_almost_equal(
        kspace_batched, kspace_flat, decimal=3 if operator.backend == "finufft" else 6
    )


@parametrize_array_interface("numpy", "cupy")
def test_batch_adj_op(
    operator,
    array_interface,
    flat_operator,
    kspace_data,
):
    """Test the batch type 1 (adjoint)."""
    kspace_data = to_interface(kspace_data, array_interface)

    kspace_flat = kspace_data.reshape(-1, operator.n_coils, operator.n_samples)

    image_flat = [None] * operator.n_batchs
    for i in range(len(image_flat)):
        image_flat[i] = from_interface(
            flat_operator.adj_op(kspace_flat[i]), array_interface
        )

    if operator.uses_sense:
        shape = (operator.n_batchs, 1, *operator.shape)
    else:
        shape = (operator.n_batchs, operator.n_coils, *operator.shape)

    image_flat = np.reshape(
        np.concatenate(image_flat, axis=0),
        shape,
    )

    image_batched = from_interface(operator.adj_op(kspace_data), array_interface)
    npt.assert_allclose(
        image_batched, image_flat, rtol=1e-1 if operator.backend == "finufft" else 1e-3
    )


@parametrize_array_interface("numpy", "cupy")
def test_data_consistency(
    operator,
    array_interface,
    image_data,
    kspace_data,
):
    """Test the data consistency operation."""
    # image_data = np.zeros_like(image_data)
    image_data = to_interface(image_data, array_interface)
    kspace_data = to_interface(kspace_data, array_interface)

    res = operator.data_consistency(image_data, kspace_data)
    tmp = operator.op(image_data)
    res2 = operator.adj_op(tmp - kspace_data)

    #    npt.assert_allclose(res.squeeze(), res2.squeeze(), atol=1e-4, rtol=1e-1)
    res = res.reshape(-1, *operator.shape)
    res2 = res2.reshape(-1, *operator.shape)

    res = from_interface(res, array_interface)
    res2 = from_interface(res2, array_interface)
    atol = 1e-3
    rtol = 1e-3
    # FIXME 2D Sense is not very accurate...
    if len(operator.shape) == 2 and operator.uses_sense:
        print("Reduced accuracy for 2D Sense")
        atol = 1e-1
        rtol = 1e-1
    if operator.backend == "finufft":
        print("Reduced accuracy for finufft")
        atol = 1e-3
        rtol = 1e-1
    npt.assert_allclose(res, res2, atol=atol, rtol=rtol)


def test_data_consistency_readonly(operator, image_data, kspace_data):
    """Test that the data consistency does not modify the input parameters data."""
    kspace_tmp = kspace_data.copy()
    image_tmp = image_data.copy()
    kspace_tmp.setflags(write=False)
    image_tmp.setflags(write=False)
    operator.data_consistency(image_data, kspace_tmp)
    npt.assert_equal(kspace_tmp, kspace_data)
    npt.assert_equal(image_tmp, image_data)


@mark.backend("finufft")
def test_data_consistency_density_single_application():
    """Regression test: density compensation applied exactly once.

    ``_grad_calibless`` used to pre-apply density before calling
    ``_adj_op`` (which folds density in itself), squaring the
    compensation. ``data_consistency`` and the equivalent manual
    ``adj_op(op(x) - y)`` call must therefore match, since both only go
    through the density-aware ``adj_op``.
    """
    shape = (64, 64)
    n_samples = 1024
    rng = np.random.default_rng(0)
    samples = (rng.random((n_samples, 2)) - 0.5).astype(np.float32)
    operator = get_operator("finufft")(samples, shape, n_coils=2, density=True)
    img = (rng.random((2, *shape)) + 1j * rng.random((2, *shape))).astype(
        operator.cpx_dtype
    )
    ksp = (rng.random((2, n_samples)) + 1j * rng.random((2, n_samples))).astype(
        operator.cpx_dtype
    )

    res = operator.data_consistency(img, ksp)
    res_manual = operator.adj_op(operator.op(img) - ksp)
    npt.assert_allclose(res, res_manual, atol=1e-4, rtol=1e-3)


def test_lipschitz_cst(operator, flat_operator):
    """The Lipschitz constant does not depend on the batch configuration."""
    npt.assert_allclose(
        float(operator.get_lipschitz_cst(20)),
        float(flat_operator.get_lipschitz_cst(20)),
        rtol=1e-3,
    )


@mark.parametrize("optim", ["cg", "lsqr", "lsmr"])
def test_pinv_solver(operator, kspace_data, optim):
    """Test the shapes of the pseudo inverse solver outputs, and its convergence."""
    img, res = operator.pinv_solver(
        kspace_data, optim=optim, callback=loss_l2_reg, max_iter=5
    )

    assert img.shape == operator.img_full_shape
    if operator.n_batchs > 1:
        assert len(res[0]) == operator.n_batchs
    else:
        assert res[0].ndim == 0
    assert np.all(res[-1] <= res[0])


@parametrize_array_interface("numpy", "cupy")
def test_interface_gram(operator, array_interface, image_data):
    """Test the Gram (toeplitz) interface of the operator."""
    image_data_ = to_interface(image_data.copy(), array_interface)

    AHA_img = operator.adj_op(operator.op(image_data_))
    G_img = operator.gram_op(image_data_)
    assert G_img.shape == AHA_img.shape
    if not operator.backend.startswith("torchkbnufft"):
        assert operator._toeplitz_kernel.dtype == operator.dtype

    AHA_img = from_interface(AHA_img, array_interface)
    G_img = from_interface(G_img, array_interface)

    # Float32 accumulation in 3D finufft also needs a slightly wider tolerance.
    if operator.backend == "gpunufft":
        rtol = 2e-3
    elif operator.backend == "finufft" and operator.ndim == 3:
        rtol = 5e-4
    else:
        rtol = 2e-4
    npt.assert_allclose(AHA_img, G_img, rtol=rtol, atol=1e-4)


@mark.backend("sigpy")
def test_sigpy_gram_n_trans():
    """The Toeplitz kernel does not depend on the number of transforms."""
    samples, shape = CasesTrajectories().case_nyquist_radial2D()
    single, batched = (
        get_operator("sigpy")(samples, shape, n_coils=4, n_trans=n_trans)
        for n_trans in (1, 2)
    )
    image = image_from_op(single)
    npt.assert_allclose(batched.gram_op(image), single.gram_op(image), rtol=1e-4)


@mark.parametrize("backend", param_backends("finufft", "cufinufft", "gpunufft"))
def test_gram_updated_operator(backend):
    """The Toeplitz kernel follows the samples and the density of the operator."""
    samples, shape = CasesTrajectories().case_nyquist_radial2D()
    samples = samples.reshape(-1, 2).astype(np.float32)
    density = np.linspace(0.5, 1, len(samples), dtype=np.float32)
    operator = get_operator(backend)(samples, shape)
    image = image_from_op(operator)
    first = operator.gram_op(image)
    operator.update_samples(samples / 2)
    updated = operator.gram_op(image)
    operator.density = density
    weighted = operator.gram_op(image)
    for result, kwargs in ((updated, {}), (weighted, {"density": density})):
        fresh = get_operator(backend)(samples / 2, shape, **kwargs)
        npt.assert_allclose(result, fresh.gram_op(image), rtol=1e-3, atol=1e-4)
    assert not np.allclose(first, updated, rtol=1e-2)


@mark.parametrize("backend", param_backends("finufft", "cufinufft", "gpunufft"))
@mark.parametrize("attribute", ["samples", "density"])
def test_gram_inplace_update(backend, attribute):
    """The Toeplitz kernel follows arrays changed in place and set again."""
    samples, shape = CasesTrajectories().case_random2D()
    operator = get_operator(backend)(samples.astype(np.float32), shape)
    if attribute == "density":
        operator.density = np.linspace(0.5, 1, len(samples), dtype=np.float32)
    image = image_from_op(operator)
    operator.gram_op(image)
    if attribute == "samples":
        operator._samples *= 0.5
        operator.update_samples(operator.samples, unsafe=True)
    else:
        operator.density *= operator.density
    direct = operator.adj_op(operator.op(image))
    rtol = 5e-2 if backend == "gpunufft" else 1e-3
    error = np.linalg.norm(operator.gram_op(image) - direct)
    assert error < rtol * np.linalg.norm(direct)


@mark.parametrize("backend", param_backends("finufft", "cufinufft", "gpunufft"))
def test_gram_estimated_density(backend):
    """The estimated density is applied once by the Gram operator after an update."""
    samples, shape = CasesTrajectories().case_random2D()
    samples = samples.astype(np.float32)
    operator = get_operator(backend)(samples, shape, density="pipe")
    image = image_from_op(operator)
    operator.gram_op(image)
    operator.update_samples(samples / 2)
    direct = operator.adj_op(operator.op(image))
    rtol = 5e-2 if backend == "gpunufft" else 1e-3
    error = np.linalg.norm(operator.gram_op(image) - direct)
    assert error < rtol * np.linalg.norm(direct)


@mark.parametrize("backend", param_backends("finufft", "cufinufft", "gpunufft"))
def test_gram_failure_keeps_density(backend):
    """The density is kept if the Toeplitz kernel cannot be computed."""
    samples, _ = CasesTrajectories().case_random2D()
    density = np.linspace(0.5, 1, len(samples), dtype=np.float32)
    operator = get_operator(backend)(samples, (33, 32), density=density)
    with pytest.raises(ValueError):
        operator.compute_toeplitz_kernel()
    npt.assert_array_equal(_array_to_numpy(operator.density), density)


@mark.parametrize("backend", param_backends("torchkbnufft-cpu", "torchkbnufft-gpu"))
def test_gram_updated_torchkbnufft(backend):
    """The Toeplitz kernel of torchkbnufft follows the samples of the operator."""
    torch = pytest.importorskip("torch")
    samples, shape = CasesTrajectories().case_random2D()
    operator = get_operator(backend)(
        samples.astype(np.float32), shape, squeeze_dims=False
    )
    image = torch.as_tensor(image_from_op(operator), device=operator.device)
    image = image.reshape(1, 1, *shape)
    operator.gram_op(image)
    operator.update_samples(operator.samples / 2)
    direct = operator.adj_op(operator.op(image))
    error = torch.linalg.norm(operator.gram_op(image) - direct)
    assert error < 1e-3 * torch.linalg.norm(direct)


@mark.parametrize("backend", param_backends("cufinufft", "gpunufft"))
@mark.parametrize("sense", [False, True], ids=["calibless", "sense"])
@parametrize_array_interface("numpy", "cupy")
def test_gram_split_fft(monkeypatch, backend, sense, array_interface):
    """Splitting the FFT of the Toeplitz Gram operator does not change its result."""
    # The axes of this case have different sizes.
    samples, shape = CasesTrajectories().case_random3D()
    operator = get_operator(backend)(
        samples,
        shape,
        n_coils=4,
        n_batchs=2,
        n_trans=2 if backend == "cufinufft" else 1,
        smaps=random_smaps(4, shape) if sense else None,
    )
    operator.compute_toeplitz_kernel()
    image = to_interface(image_from_op(operator), array_interface)
    padded = from_interface(operator.gram_op(image), array_interface)
    monkeypatch.setattr("mrinufft.operators.toeplitz._MIN_SIZE_SPLIT_FFT", 0)
    split = from_interface(operator.gram_op(image), array_interface)
    npt.assert_allclose(split, padded, rtol=1e-4, atol=1e-6 * abs(padded).max())


@mark.backend("cufinufft")
@mark.parametrize(
    "config",
    cases_of(
        CasesBatch, "single", "batch_coils_ntrans", "batch_sense_ntrans", "batch_sense"
    ),
    ids=case_id,
)
def test_async_transfer_matches_sync(config):
    """Host inputs give the same results with ``async_transfer`` on and off.

    ``single`` has one transform and takes the fallback path, the others pipeline.
    """
    samples, shape = CasesTrajectories().case_nyquist_radial2D()
    n_batchs, n_coils, n_trans, sense = config()
    smaps = random_smaps(n_coils, shape) if sense else None
    op_sync, op_async = (
        get_operator("cufinufft")(
            samples.astype(np.float32),
            shape,
            n_coils=n_coils,
            smaps=smaps,
            n_batchs=n_batchs,
            n_trans=n_trans,
            squeeze_dims=False,
            async_transfer=async_transfer,
        )
        for async_transfer in (False, True)
    )
    image = image_from_op(op_sync)
    kspace = kspace_from_op(op_sync)
    image.setflags(write=False)
    kspace.setflags(write=False)
    image_ref, kspace_ref = image.copy(), kspace.copy()

    npt.assert_allclose(op_sync.op(image), op_async.op(image), rtol=1e-6, atol=1e-6)
    npt.assert_allclose(
        op_sync.adj_op(kspace), op_async.adj_op(kspace), rtol=1e-6, atol=1e-6
    )
    npt.assert_equal(image, image_ref)
    npt.assert_equal(kspace, kspace_ref)


@mark.backend("cufinufft")
@mark.parametrize("sense", [False, True], ids=["calibless", "sense"])
@mark.parametrize("stacked", [False, True], ids=["cufinufft", "stacked-cufinufft"])
@mark.parametrize("func", ["op", "adj_op"])
def test_async_transfer_slow_output(monkeypatch, func, stacked, sense):
    """The buffers of the outputs are not reused before they are copied to the host."""
    import cupy as cp
    from mrinufft.operators.interfaces.cufinufft import MRICufiNUFFT

    class SlowStream(cp.cuda.Stream):
        """Delay the copies, that wait for the end of the computation."""

        def wait_event(self, event):
            super().wait_event(event)
            self.launch_host_func(lambda _: time.sleep(0.05), None)

    monkeypatch.setattr(
        MRICufiNUFFT,
        "_get_async_streams",
        lambda self: [cls(non_blocking=True) for cls in (cp.cuda.Stream, SlowStream)],
    )
    samples, shape = CasesTrajectories().case_nyquist_radial2D()
    if stacked:
        shape = (*shape, 4)
    operator = get_operator("stacked-cufinufft" if stacked else "cufinufft")(
        samples.astype(np.float32),
        shape,
        n_coils=5,
        smaps=random_smaps(5, shape) if sense else None,
        async_transfer=True,
        **({"z_index": None} if stacked else {}),
    )
    data = image_from_op(operator) if func == "op" else kspace_from_op(operator)
    result = getattr(operator, func)(data)
    operator.async_transfer = False
    npt.assert_allclose(result, getattr(operator, func)(data), rtol=1e-6, atol=1e-6)


@mark.backend("cufinufft")
@mark.parametrize("stacked", [False, True], ids=["cufinufft", "stacked-cufinufft"])
def test_smaps_update_pending_op(stacked):
    """The memory of the smaps is not reused before their copies to the GPU."""
    import cupy as cp

    samples, shape = CasesTrajectories().case_nyquist_radial2D()
    if stacked:
        shape = (*shape, 4)
    smaps, other = random_smaps(4, shape), random_smaps(4, shape)
    operator = get_operator("stacked-cufinufft" if stacked else "cufinufft")(
        samples.astype(np.float32),
        shape,
        n_coils=4,
        smaps=smaps,
        **({"z_index": None} if stacked else {}),
    )
    image = cp.asarray(image_from_op(operator))
    expected = operator.op(image).get()
    # The operator returns before the end of the transform.
    cp.cuda.get_current_stream().launch_host_func(lambda _: time.sleep(0.1), None)
    kspace = operator.op(image)
    for new_smaps in (None, other, None, other):
        operator.smaps = new_smaps
    npt.assert_allclose(kspace.get(), expected, rtol=1e-6, atol=1e-6)


@mark.backend("cufinufft")
@mark.parametrize("sense", [False, True], ids=["calibless", "sense"])
def test_op_output_on_device(sense):
    """The output on the GPU can be given with the shape of the k-space."""
    import cupy as cp

    samples, shape = CasesTrajectories().case_nyquist_radial2D()
    operator = get_operator("cufinufft")(
        samples.astype(np.float32),
        shape,
        n_coils=4,
        smaps=random_smaps(4, shape) if sense else None,
    )
    image = cp.asarray(image_from_op(operator))
    output = cp.empty(operator.ksp_full_shape, dtype=operator.cpx_dtype)
    expected = operator.op(image)
    operator.op(image, output)
    npt.assert_allclose(output.reshape(expected.shape).get(), expected.get())


@mark.backend("cufinufft")
@mark.parametrize("pinned", [False, True], ids=["pageable", "pinned"])
def test_async_transfer_shared_arrays(monkeypatch, pinned):
    """Arrays page-locked by another operator, or by the user, are not a fallback."""
    from mrinufft._array_compat import pin_memory
    from mrinufft.operators.interfaces.cufinufft import MRICufiNUFFT

    samples, shape = CasesTrajectories().case_nyquist_radial2D()
    ops = [
        get_operator("cufinufft")(
            samples.astype(np.float32), shape, n_coils=4, async_transfer=True
        )
        for _ in range(2)
    ]
    image, kspace = image_from_op(ops[0]), kspace_from_op(ops[0])
    if pinned:
        image, kspace = pin_memory(image), pin_memory(kspace)

    locked = []
    host_register = MRICufiNUFFT._host_register

    def spy(self, *args, **kwargs):
        locked.append(host_register(self, *args, **kwargs))
        return locked[-1]

    monkeypatch.setattr(MRICufiNUFFT, "_host_register", spy)
    results = [(op.op(image), op.adj_op(kspace)) for op in ops]
    assert len(locked) == 8 and all(locked)
    npt.assert_allclose(results[0][0], results[1][0], rtol=1e-6, atol=1e-6)
    npt.assert_allclose(results[0][1], results[1][1], rtol=1e-6, atol=1e-6)
