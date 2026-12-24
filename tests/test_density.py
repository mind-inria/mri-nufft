"""Test the density compensation methods."""

import numpy as np
import numpy.testing as npt
import pytest
from pytest import mark

from helpers import (
    CasesTrajectories,
    assert_correlate,
    case_id,
    cases_of,
    param_backends,
)
from mrinufft import get_operator
from mrinufft.density import cell_count, gdcf, pipe, radial, voronoi
from mrinufft.density.utils import _normalize_weights
from mrinufft._utils import proper_trajectory
from mrinufft.trajectories import (
    initialize_2D_radial,
    initialize_3D_phyllotaxis_radial,
)


def slow_cell_count2D(traj, shape, osf):
    """Perform the cell count but it is slow."""
    traj = proper_trajectory(traj, normalize="unit")
    bins = [np.linspace(-0.5, 0.5, int(osf * s) + 1) for s in shape]

    h, edges = np.histogramdd(
        traj,
        bins,
    )

    weights = np.ones(len(traj))

    bx = bins[0]
    by = bins[1]
    for i, (bxmin, bxmax) in enumerate(zip(bx[:-1], bx[1:])):
        for j, (bymin, bymax) in enumerate(zip(by[:-1], by[1:])):
            weights[
                (bxmin <= traj[:, 0])
                & (traj[:, 0] <= bxmax)
                & (bymin <= traj[:, 1])
                & (traj[:, 1] <= bymax)
            ] = h[i, j]

    return _normalize_weights(weights)


def radial_distance(traj, shape):
    """Compute the radial distance of a trajectory."""
    proper_traj = proper_trajectory(traj, normalize="unit")
    weights = np.linalg.norm(proper_traj, axis=-1)
    return weights


@mark.parametrize("osf", [1, 1.25, 2])
def test_cell_count2D(osf):
    """Test the cell count method."""
    traj, shape = CasesTrajectories().case_radial2D()
    count_ref = slow_cell_count2D(traj, shape, osf)
    count_real = cell_count(traj, shape, osf)
    npt.assert_allclose(count_real, count_ref, atol=1e-5)


def test_cell_count3D():
    """The weight of a sample is the inverse of the population of its cell."""
    rng = np.random.default_rng(0)
    shape = (8, 9, 10)
    cells = rng.choice(np.prod(shape), 100, replace=False)
    counts = rng.integers(1, 6, len(cells))
    index = np.repeat(np.stack(np.unravel_index(cells, shape), axis=-1), counts, axis=0)
    traj = (index + rng.uniform(0.1, 0.9, index.shape)) / shape - 0.5

    expected = 1 / np.repeat(counts, counts)
    npt.assert_allclose(cell_count(traj, shape), expected / expected.sum())


def test_voronoi():
    """Test the voronoi method."""
    traj, shape = CasesTrajectories().case_radial2D()
    result = voronoi(traj)
    distance = radial_distance(traj, shape)
    result = result / np.mean(result)
    distance = distance / np.mean(distance)
    assert_correlate(result, distance, slope=1)


@mark.parametrize("in_out", [False, True])
@mark.parametrize("Ns", [256, 257])
@mark.parametrize(
    "init, dim",
    [(initialize_2D_radial, 2), (initialize_3D_phyllotaxis_radial, 3)],
)
def test_radial(init, dim, in_out, Ns):
    """Test that radial weights follow the |k|^(d-1) isotropic profile."""
    traj = init(64, Ns, in_out=in_out)
    weights = radial(traj)
    r = np.linalg.norm(proper_trajectory(traj, normalize="unit"), axis=-1)

    assert weights.shape == (traj.shape[0] * traj.shape[1],)
    assert np.all(weights > 0)
    npt.assert_allclose(np.sum(weights), 1)
    # Away from the center, the shell volume is proportional to r^(d-1).
    far = r > 0.05
    ratio = weights[far] / r[far] ** (dim - 1)
    npt.assert_allclose(ratio, np.mean(ratio), rtol=1e-3)


def test_radial_in_out_center_out():
    """Test that in-out and center-out sampling of the same points agree."""
    Nc, Ns = 32, 128
    w_co = radial(initialize_2D_radial(2 * Nc, Ns, in_out=False))
    w_io = radial(initialize_2D_radial(Nc, 2 * Ns - 1, in_out=True))
    # Same non-center samples, the center weight is split among Nc or 2Nc samples.
    w_co, w_io = np.sort(w_co)[2 * Nc :], np.sort(w_io)[Nc:]
    npt.assert_allclose(w_co, w_io, rtol=1e-6)


def test_voronoi_radial3D_dense():
    """Test that voronoi matches the radial weights on a dense 3D radial."""
    traj = initialize_3D_phyllotaxis_radial(256, 256)
    w_vor = voronoi(traj)
    w_rad = radial(traj)
    rel = (w_vor / np.sum(w_vor)) / w_rad - 1
    assert np.all(w_vor > 0)
    assert abs(np.median(rel)) < 5e-3
    assert np.percentile(np.abs(rel), 95) < 3e-2


def slow_gdcf(traj, shape):
    """Compute the overlap of every pair of samples."""
    points = proper_trajectory(traj, normalize="unit") * np.asarray(shape)
    distance = np.linalg.norm(points[:, None] - points[None], axis=-1)
    weights = 1 / np.sum(np.maximum(0, 1 - distance), axis=1)
    return weights / np.sum(weights)


@mark.parametrize("max_pairs", [1, 1000, 5_000_000])
@mark.parametrize("shape", [(16, 16), (12, 20), (8, 6, 10)])
def test_gdcf(shape, max_pairs):
    """Test the overlap weights against all the pairs, with repeated samples."""
    rng = np.random.default_rng(0)
    traj = rng.uniform(-0.5, 0.5, (500, len(shape)))
    traj = np.concatenate([traj, traj[:50], traj[:20]])
    weights = gdcf(traj, shape, max_pairs=max_pairs)
    npt.assert_allclose(weights, slow_gdcf(traj, shape), rtol=1e-6)


def test_gdcf_cartesian():
    """The samples of a Cartesian grid do not overlap, unless they are repeated."""
    shape = (8, 10)
    grid = np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), axis=-1)
    traj = grid.reshape(-1, 2) / shape - 0.5
    npt.assert_allclose(gdcf(traj, shape), 1 / len(traj), rtol=1e-6)

    weights = gdcf(np.concatenate([traj, traj[:1]]), shape)
    npt.assert_allclose(weights[[0, -1]], weights[1] / 2, rtol=1e-6)


def test_gdcf_radial():
    """The overlap weights follow the ramp, but around the center."""
    traj, shape = CasesTrajectories().case_nyquist_radial2D()
    distance = radial_distance(traj, shape)
    result = gdcf(traj, shape)
    assert_correlate(
        result / np.mean(result),
        distance / np.mean(distance),
        slope=1,
        slope_err=0.05,
        r_value_err=0.01,
    )


def test_gdcf_operator():
    """The method is available by name in the operators."""
    traj, shape = CasesTrajectories().case_radial2D()
    operator = get_operator("finufft")(traj, shape, density="gdcf")
    npt.assert_allclose(operator.density, gdcf(traj, shape), rtol=1e-5)


@mark.parametrize("osf", [1, 1.5, 2])
@mark.parametrize(
    "case",
    cases_of(CasesTrajectories, "nyquist_radial2D", "nyquist_radial3D"),
    ids=case_id,
)
@mark.parametrize(
    "backend", param_backends("gpunufft", "tensorflow", "cufinufft", "finufft")
)
def test_pipe(backend, case, osf):
    """Test the pipe method."""
    traj, shape = case()
    distance = radial_distance(traj, shape)
    if osf != 2 and backend == "tensorflow":
        pytest.skip("OSF < 2 not supported for tensorflow.")
    if osf == 1 and "finufft" in backend:
        pytest.skip("cufinufft and finufft dont support OSF=1")
    result = pipe(traj, shape, backend=backend, osf=osf, max_iter=10)
    if backend == "cufinufft":
        result = result.get()
    result = result / np.mean(result)
    distance = distance / np.mean(distance)
    r_err = 0.2
    slope_err = None
    if osf == 2:
        r_err = 0.1
        slope_err = 0.1
        if backend == "gpunufft" and case_id(case) == "nyquist_radial3D":
            slope_err = 0.15
    if "finufft" in backend:
        r_err *= 3
        slope_err = slope_err * 4 if slope_err is not None else None
    elif backend == "tensorflow":
        r_err = 0.5
    assert_correlate(
        result,
        distance.astype(result.dtype),
        slope=1,
        slope_err=slope_err,
        r_value_err=r_err,
    )
