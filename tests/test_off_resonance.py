"""Test the off-resonance interpolators, and the corrected operator."""

import logging

import numpy as np
import numpy.testing as npt
import pytest
from pytest import fixture, importorskip, mark, raises
from helpers import (
    CasesTrajectories,
    assert_correlate,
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
from mrinufft.extras import (
    get_complex_fieldmap_rad,
    get_orc_factorization,
    make_b0map,
    make_t2smap,
)
from mrinufft.operators.interfaces.nudft_numpy import get_fourier_matrix
from mrinufft.operators.off_resonance import MRIFourierCorrected


class CasesB0maps:
    """B0 field maps cases we want to test.

    Each case return a field map and the binary spatial support of the object.
    """

    def case_real2D(self, N=64, b0_range=(-300, 300)):
        """Create a real (B0 only) 2D field map."""
        b0_map, mask = make_b0map(2 * [N])
        return b0_map, None, mask

    def case_real3D(self, N=32, b0range=(-300, 300)):
        """Create a real (B0 only) 3D field map."""
        b0_map, mask = make_b0map(3 * [N], b0range)
        return b0_map, None, mask

    def case_complex2D(self, N=64, b0range=(-300, 300), t2svalue=15.0):
        """Create a complex (R2* + 1j * B0) 2D field map."""
        # Generate real and imaginary parts
        t2s_map, _ = make_t2smap(2 * [N], t2svalue)
        b0_map, mask = make_b0map(2 * [N], b0range)

        # Convert T2* map to R2* map
        t2s_map = t2s_map * 1e-3  # ms -> s
        r2s_map = 1.0 / (t2s_map + 1e-9)  # Hz
        r2s_map = mask * r2s_map

        return b0_map, r2s_map, mask

    def case_complex3D(self, N=32, b0range=(-300, 300), t2svalue=15.0):
        """Create a complex (R2* + 1j * B0) 3D field map."""
        # Generate real and imaginary parts
        t2s_map, _ = make_t2smap(3 * [N], t2svalue)
        b0_map, mask = make_b0map(3 * [N], b0range)

        # Convert T2* map to R2* map
        t2s_map = t2s_map * 1e-3  # ms -> s
        r2s_map = 1.0 / (t2s_map + 1e-9)  # Hz
        r2s_map = mask * r2s_map
        return b0_map, r2s_map, mask


@parametrize_array_interface("numpy", "cupy")
@mark.parametrize("case", cases_of(CasesB0maps, "real2D", "complex2D"), ids=case_id)
@mark.parametrize("method", ["svd", "svd-full", "mti", "mfi"])
@mark.parametrize("L, lazy", [(40, True), (-1, True), (40, False)])
def test_b0map_coeff(case, method, L, lazy, array_interface):
    """Test exponential approximation for B0 field only."""
    b0_map, r2s_map, mask = case()
    # Generate readout times
    Nt = 400
    tread = np.linspace(0.0, 5e-3, Nt, dtype=np.float32)

    cpx_fieldmap = get_complex_fieldmap_rad(b0_map, r2s_map).astype(np.complex64)

    E_full = np.exp(np.outer(tread, cpx_fieldmap[mask]))

    kwargs = {}
    if method == "svd-full":
        kwargs["partial_svd"] = False
        method = "svd"
    B, C, _ = get_orc_factorization(method)(
        to_interface(cpx_fieldmap, array_interface),
        to_interface(tread, array_interface),
        to_interface(mask, array_interface),
        L=L,
        lazy=lazy,
        n_bins=4096,
        **kwargs,
    )

    if L == -1:
        L = B.shape[1]
        print(L)
    # Assert properties
    assert B.shape == (Nt, L)
    assert C.shape == (L, *b0_map.shape)

    if lazy:
        C = np.stack([C[i] for i in range(len(C))])
    # Check that the approximation match the full matrix.
    B = from_interface(B, array_interface)
    C = from_interface(C, array_interface)
    E2 = B @ C[:, mask]
    # TODO get closer bound somehow ?
    npt.assert_allclose(E2, E_full, atol=5e-3, rtol=5e-3)


def test_b0_map_upsampling_warns_and_matches_shape(caplog):
    """Test that MRIFourierCorrected upscales a mismatched b0_map, and warns."""
    shape_target = (16, 16, 16)
    b0_shape = (8, 8, 8)

    b0_map = np.ones(b0_shape, dtype=np.float32)
    kspace = np.zeros((10, 3), dtype=np.float32)
    smaps = np.ones((1, *shape_target), dtype=np.complex64)
    readout_time = np.ones(10, dtype=np.float32)

    nufft = get_operator("finufft")(
        samples=kspace,
        shape=shape_target,
        n_coils=1,
        smaps=smaps,
        density=False,
    )

    with caplog.at_level(logging.WARNING):
        op = MRIFourierCorrected(
            nufft,
            b0_map=b0_map,
            readout_time=readout_time,
        )

    assert (
        "field_map and mask will be interpolated to match image shape." in caplog.text
    )
    # check that no exception is raised and internal shape matches
    assert op.B.shape[0] == len(readout_time)
    assert op.shape == shape_target


@mark.parametrize("container", [tuple, list])
def test_explicit_interpolators(container):
    """Interpolators (B, C) are used as given, without any field map."""
    from mrinufft.trajectories import initialize_2D_spiral

    samples = initialize_2D_spiral(4, 256).astype(np.float32)
    shape = (32, 32)
    nufft = get_operator("finufft")(samples, shape)
    rng = np.random.default_rng(0)
    B = rng.normal(size=(samples.shape[0] * samples.shape[1], 3)) + 0j
    C = rng.normal(size=(3, *shape)) + 0j
    image = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    operator = MRIFourierCorrected(nufft, interpolator=container((B, C)))
    expected = sum(B[:, ell] * nufft.op(C[ell] * image) for ell in range(3))
    npt.assert_allclose(
        np.ravel(operator.op(image)), np.ravel(expected), rtol=1e-4, atol=1e-4
    )


@mark.backend("cufinufft")
def test_explicit_interpolators_device():
    """Explicit interpolators stay on their device, whichever the readout time."""
    cp = pytest.importorskip("cupy")
    samples, shape = CasesTrajectories().case_random2D()
    nufft = get_operator("cufinufft")(samples, shape)
    B = cp.ones((len(samples), 3), dtype=np.complex64)
    C = cp.ones((3, *shape), dtype=np.complex64)
    for readout_time in (None, np.linspace(0, 1e-2, len(samples))):
        operator = nufft.with_off_resonance_correction(
            interpolator=(B, C), readout_time=readout_time
        )
        assert isinstance(operator.B, cp.ndarray)
        assert isinstance(operator.C, cp.ndarray)


def _brain_like_complex_field(shape=(24, 24, 24)):
    """B0 over ~1400 Hz and R2* in 10-200 /s, in rad/s (Delta = -R2* + 2j pi df)."""
    g = np.indices(shape).astype(np.float32)
    b0 = 700 * np.sin(g[0] / 4) * np.cos(g[1] / 6)
    r2s = 10 + 190 * (g[2] / (shape[2] - 1))
    return get_complex_fieldmap_rad(b0.astype(np.float32), r2s.astype(np.float32))


def test_resolve_n_bins():
    """-1 sets the bin width from the readout; an integer is the B0 bin count."""
    from mrinufft.extras.field_map import _BIN_TOL, _resolve_n_bins

    t_max = 14e-3
    # B0 only: |z - z_k| <= width / 2
    assert _resolve_n_bins(-1, (0.0, 8796.0), t_max) == (
        1,
        int(np.ceil(8796.0 * t_max / (2 * _BIN_TOL))),
    )
    assert _resolve_n_bins(-1, (0.0, 0.0), t_max) == (1, 1)
    assert _resolve_n_bins(1024, (190.0, 8796.0), t_max) == (23, 1024)
    assert _resolve_n_bins(1024, (190.0, 0.0), t_max) == (1024, 1)
    assert _resolve_n_bins((4, 8), (0.0, 1.0), t_max) == (1, 8)


def test_histogram_keeps_occupied_bins():
    """Only occupied bins are kept, and each voxel is within the error bound."""
    from mrinufft.extras.field_map import _BIN_TOL, _create_histogram

    field = _brain_like_complex_field()
    mask = np.zeros(field.shape, dtype=bool)
    mask[4:-4, 4:-4, 4:-4] = True
    t = np.linspace(-14e-3, 14e-3, 300, dtype=np.float32)
    counts, centers, inverse, max_err = _create_histogram(field, mask, t)

    assert centers.size <= field.size
    assert counts.sum() == mask.sum()
    assert max_err <= _BIN_TOL + 1e-6
    dz = np.abs(field[mask] - centers[inverse.reshape(field.shape)[mask]])
    assert np.all(dz * np.abs(t).max() <= max_err * (1 + 1e-3))


def test_auto_bins_memory_cap(monkeypatch, caplog):
    """Past _MAX_E_SIZE, n_bins=-1 uses coarser bins and warns."""
    import mrinufft.extras.field_map as fm

    max_bins = 500
    t = np.linspace(-14e-3, 14e-3, 300, dtype=np.float32)
    monkeypatch.setattr(fm, "_MAX_E_SIZE", t.size * max_bins)
    with caplog.at_level(logging.WARNING):
        _, centers, _, max_err = fm._create_histogram(
            _brain_like_complex_field(), None, t
        )
    assert centers.size <= max_bins
    assert max_err > fm._BIN_TOL
    assert "binning the field map" in caplog.text


@mark.parametrize("t0", [-14e-3, 0.0])
@mark.parametrize("with_r2s", [True, False])
def test_auto_bins_pointwise_accuracy(t0, with_r2s):
    """With n_bins=-1, B C matches exp(Delta t) at every voxel to about _BIN_TOL.

    The binning error grows with max|t|, not with the readout extent: starting the
    readout at 0 doubles it for a fixed number of bins.
    """
    from mrinufft.extras.field_map import _BIN_TOL

    field = _brain_like_complex_field()
    if not with_r2s:
        field = 1j * field.imag
    t = np.linspace(t0, t0 + 28e-3, 300, dtype=np.float32)
    B, C, _ = get_orc_factorization("svd")(field, t, mask=None)
    approx = np.asarray(B) @ np.asarray(C).reshape(C.shape[0], -1)
    exact = np.exp(np.outer(t, field.ravel()))
    err = (np.abs(approx - exact) / np.abs(exact)).max(axis=0)
    assert err.max() < 1.1 * _BIN_TOL


@mark.parametrize("readout", [1e-3, 10e-3, 40e-3])
def test_svd_default_L(readout):
    """The default L follows the time-bandwidth product, and is accurate."""
    from mrinufft.extras.field_map import _BIN_TOL

    b0 = np.linspace(-200, 200, 32 * 32, dtype=np.float32).reshape(32, 32)
    t = np.linspace(-readout / 2, readout / 2, 500, dtype=np.float32)
    B, C, _ = get_orc_factorization("svd")(b0, t, mask=None)
    assert C.shape[0] <= np.ceil(400 * readout) + 12
    approx = B @ C.reshape(C.shape[0], -1)
    exact = np.exp(np.outer(t, 2j * np.pi * b0.ravel()))
    npt.assert_allclose(approx, exact, atol=1.1 * _BIN_TOL)


@mark.parametrize("method", ["svd", "mti", "mfi"])
def test_constant_field_map(method):
    """A single occupied bin (fewer than L) does not break the factorizations."""
    b0 = np.full((8, 8), 50.0, dtype=np.float32)
    t = np.linspace(0, 5e-3, 64, dtype=np.float32)
    B, C, _ = get_orc_factorization(method)(b0, t, mask=None)
    C = np.stack([np.asarray(C[ll]) for ll in range(len(C))]).reshape(len(C), -1)
    exact = np.exp(np.outer(t, 2j * np.pi * b0.ravel()))
    npt.assert_allclose(np.asarray(B) @ C, exact, atol=1e-4)


@fixture(scope="module", params=param_backends("finufft", "cufinufft", "gpunufft"))
def orc_operator(request):
    """Off-resonance corrected operator, and its conjugate phase matrix."""
    samples, shape = CasesTrajectories().case_random2D()
    nufft = get_operator(request.param)(
        samples, shape, n_coils=1, n_batchs=1, density=False, squeeze_dims=True
    )
    b0_map, mask = make_b0map(shape, b0range=(-300, 300))
    readout_time = np.linspace(0, 5e-2, len(samples), dtype=np.float32)
    cp_matrix = get_fourier_matrix(
        _array_to_numpy(nufft.samples), shape, normalize=True
    )
    cp_matrix *= np.exp(
        np.outer(readout_time, get_complex_fieldmap_rad(b0_map).ravel())
    ).astype(nufft.cpx_dtype)
    orc_nufft = nufft.with_off_resonance_correction(
        b0_map=b0_map, mask=mask, readout_time=readout_time
    )
    return orc_nufft, cp_matrix


def test_orc_forward(orc_operator):
    """The corrected forward operator matches the conjugate phase expression."""
    orc_nufft, cp_matrix = orc_operator
    image = image_from_op(orc_nufft)
    ksp = orc_nufft.op(image)
    assert_correlate(
        ksp.squeeze(), cp_matrix @ image.ravel(), slope_err=0.005, r_value_err=0.002
    )


def test_orc_gram(orc_operator):
    """The Toeplitz Gram operator matches the conjugate phase expression."""
    orc_nufft, cp_matrix = orc_operator
    # The segments only fit the field map in the mask.
    image = np.where(_array_to_numpy(orc_nufft.mask), image_from_op(orc_nufft), 0)
    gram = np.where(_array_to_numpy(orc_nufft.mask), orc_nufft.gram_op(image), 0)
    ideal = cp_matrix.conj().T @ (cp_matrix @ image.ravel())
    ideal = np.where(_array_to_numpy(orc_nufft.mask), ideal.reshape(image.shape), 0)
    # gpuNUFFT is less accurate.
    rtol = 2e-2 if orc_nufft.backend == "gpunufft" else 1e-3
    assert np.linalg.norm(gram - ideal) < rtol * np.linalg.norm(ideal)


@mark.parametrize("backend", param_backends("finufft", "cufinufft", "gpunufft"))
@mark.parametrize(
    "n_batchs, n_coils, sense",
    [(1, 1, False), (2, 3, False), (2, 3, True)],
    ids=["single", "batch_coils", "batch_sense"],
)
@parametrize_array_interface("numpy", "cupy")
def test_orc_gram_shapes(backend, n_batchs, n_coils, sense, array_interface):
    """The Toeplitz Gram operator matches the direct one, with R2* and density."""
    samples, shape = CasesTrajectories().case_random2D()
    b0_map, r2s_map, mask = CasesB0maps().case_complex2D(N=shape[0], t2svalue=50.0)
    orc_nufft = MRIFourierCorrected(
        get_operator(backend)(
            samples.astype(np.float32),
            shape,
            n_coils=n_coils,
            n_batchs=n_batchs,
            smaps=random_smaps(n_coils, shape) if sense else None,
            density=np.linspace(0.5, 1, len(samples), dtype=np.float32),
        ),
        b0_map=b0_map,
        r2star_map=r2s_map,
        readout_time=np.linspace(0, 5e-3, len(samples), dtype=np.float32),
        interpolator={"name": "mti", "n_bins": 1024},
    )
    image = image_from_op(orc_nufft)
    direct = orc_nufft.gram_op(image, toeplitz=False)
    gram = from_interface(
        orc_nufft.gram_op(to_interface(image, array_interface)), array_interface
    )
    assert gram.shape == direct.shape
    rtol = 5e-2 if backend == "gpunufft" else 1e-2
    assert np.linalg.norm(gram - direct) < rtol * np.linalg.norm(direct)


@mark.parametrize("backend", param_backends("finufft", "cufinufft", "gpunufft"))
@mark.parametrize("case", ["background", "set_hz", "double"])
def test_orc_gram_field_map(backend, case):
    """The Toeplitz Gram operator matches the direct one for any valid field map."""
    samples, shape = CasesTrajectories().case_random2D()
    b0_map, mask = make_b0map(shape)
    new_map = b0_map
    if case == "background":
        # As for the interpolators, only the values in the mask matter.
        rng = np.random.default_rng(0)
        noise = rng.uniform(-3000, 3000, shape).astype(np.float32)
        b0_map = np.where(mask, b0_map, noise)
    elif case == "double":
        b0_map = 2j * np.pi * b0_map.astype(np.float64)
    orc_nufft = MRIFourierCorrected(
        get_operator(backend)(samples.astype(np.float32), shape),
        b0_map=b0_map,
        mask=mask,
        readout_time=np.linspace(0, 5e-3, len(samples), dtype=np.float32),
    )
    if case == "set_hz":
        orc_nufft.field_map = new_map / 2
        assert np.iscomplexobj(orc_nufft.field_map)
    image = image_from_op(orc_nufft)
    direct = orc_nufft.adj_op(orc_nufft.op(image))
    error = np.linalg.norm(orc_nufft.gram_op(image) - direct)
    assert error < 5e-2 * np.linalg.norm(direct)

    with pytest.raises(ValueError, match="Image shape"):
        orc_nufft.gram_op(image[..., :-2])


@mark.parametrize("backend", param_backends("stacked", "stacked-cufinufft"))
def test_orc_gram_stacked(backend):
    """The Gram operator uses the direct method over a stacked operator."""
    samples, shape = CasesTrajectories().case_random2D()
    shape = (*shape, 8)
    kwargs = {"backend": "finufft"} if backend == "stacked" else {}
    nufft = get_operator(backend)(
        samples.astype(np.float32), shape, z_index=None, n_coils=1, smaps=None, **kwargs
    )
    b0_map, mask = make_b0map(shape)
    readout_time = np.linspace(0, 5e-3, nufft.n_samples, dtype=np.float32)
    orc_nufft = MRIFourierCorrected(
        nufft, b0_map=b0_map, mask=mask, readout_time=readout_time
    )
    image = image_from_op(orc_nufft)
    direct = orc_nufft.adj_op(orc_nufft.op(image))
    npt.assert_allclose(orc_nufft.gram_op(image), direct, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError, match="Toeplitz kernels are not available"):
        orc_nufft.compute_toeplitz_kernel()


@mark.parametrize("tol", [1e-2, 1e-4])
def test_gram_segments(tol):
    """The interpolators of the Gram operator fit every pair of voxels."""
    from mrinufft.extras.field_map import _compute_gram_segments

    z = _brain_like_complex_field().ravel()
    z = z[:: z.size // 100]
    t = np.linspace(-14e-3, 14e-3, 300, dtype=np.float32)
    times, b = _compute_gram_segments(z, t, tol=tol)
    pairs = (z.conj()[:, None] + z).ravel()
    exact = np.exp(np.outer(t, pairs))
    residual = b.T @ np.exp(np.outer(times, pairs)) - exact
    error = np.linalg.norm(residual, axis=1) / np.linalg.norm(exact, axis=1)
    # The field map is binned for the fit.
    assert error.max() < 2 * tol


def test_gram_explicit_interpolators():
    """Without a field map, the Gram operator uses the interpolators."""
    samples, shape = CasesTrajectories().case_random2D()
    b0_map, _ = make_b0map(shape)
    readout_time = np.linspace(0, 5e-3, len(samples), dtype=np.float32)
    B, C, _ = get_orc_factorization("svd")(b0_map, readout_time, mask=None)
    orc_nufft = MRIFourierCorrected(
        get_operator("finufft")(samples, shape), interpolator=(B, C)
    )
    image = image_from_op(orc_nufft)
    direct = orc_nufft.adj_op(orc_nufft.op(image))
    npt.assert_allclose(orc_nufft.gram_op(image), direct, rtol=1e-6)
    with pytest.raises(ValueError, match="require a field map"):
        orc_nufft.compute_toeplitz_kernel()


def test_orc_adjoint(orc_operator):
    """The corrected adjoint operator matches the conjugate phase expression."""
    orc_nufft, cp_matrix = orc_operator
    kspace = kspace_from_op(orc_nufft)
    img = orc_nufft.adj_op(kspace)
    img_ideal = (cp_matrix.conj().T @ kspace.ravel()).reshape(orc_nufft.shape)
    assert_correlate(img.squeeze(), img_ideal, slope_err=0.005, r_value_err=0.002)


@mark.parametrize("backend", param_backends("finufft", "cufinufft", "gpunufft"))
def test_orc_update_samples(backend):
    """Updating the samples of the corrected operator updates the wrapped one."""
    samples, shape = CasesTrajectories().case_random2D()
    b0_map, mask = make_b0map(shape, b0range=(-300, 300))
    readout_time = np.linspace(0, 5e-2, len(samples), dtype=np.float32)

    def orc_operator(samples):
        nufft = get_operator(backend)(
            samples, shape, n_coils=1, n_batchs=1, density=False, squeeze_dims=True
        )
        return nufft.with_off_resonance_correction(
            b0_map=b0_map, mask=mask, readout_time=readout_time
        )

    new_samples = samples[::-1].copy()
    updated = orc_operator(samples)
    updated.samples = new_samples
    expected = orc_operator(new_samples)
    image = image_from_op(expected)
    npt.assert_allclose(
        _array_to_numpy(updated.samples), _array_to_numpy(expected.samples)
    )
    ksp = _array_to_numpy(updated.op(image))
    npt.assert_allclose(
        ksp, _array_to_numpy(expected.op(image)), atol=1e-4 * np.abs(ksp).max()
    )
    with raises(ValueError, match="number of samples cannot change"):
        updated.samples = samples[:-1]


@mark.parametrize("backend", param_backends("finufft"))
def test_orc_update_samples_grad_traj(backend):
    """Trajectory gradients follow the samples updated through the wrapper."""
    torch = importorskip("torch")

    samples, shape = CasesTrajectories().case_random2D()
    new_samples, _ = CasesTrajectories().case_random2D(seed=1)
    b0_map, mask = make_b0map(shape, b0range=(-300, 300))
    readout_time = np.linspace(0, 5e-2, len(samples), dtype=np.float32)

    def autograd_operator(samples):
        nufft = get_operator(backend)(
            samples.astype(np.float32), shape, density=False, squeeze_dims=False
        )
        return nufft.with_off_resonance_correction(
            b0_map=b0_map, mask=mask, readout_time=readout_time
        ).make_autograd(wrt_data=False, wrt_traj=True)

    def traj_grad(autograd_op, kspace):
        autograd_op.adj_op(kspace).abs().square().sum().backward()
        return autograd_op.samples.grad.numpy()

    updated = autograd_operator(samples)
    updated.samples = torch.tensor(new_samples, dtype=torch.float32, requires_grad=True)
    expected = autograd_operator(new_samples)
    kspace = torch.from_numpy(kspace_from_op(expected.nufft_op))
    grad = traj_grad(expected, kspace)
    npt.assert_allclose(
        traj_grad(updated, kspace), grad, atol=1e-4 * np.abs(grad).max()
    )
