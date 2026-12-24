"""Compute density compensation weights using geometry-based methods."""

import itertools
import logging

import numpy as np
from scipy.spatial import Voronoi, cKDTree

from .utils import flat_traj, _normalize_weights, register_density

logger = logging.getLogger(__name__)


def _ridge_measures(vertices, ridge_vertices, radius):
    """Compute the length (2D) or area (3D) of Voronoi ridges.

    Parameters
    ----------
    vertices: array_like
        array of shape (V, d) containing the Voronoi vertices.
    ridge_vertices: list of list of int
        Vertices of each ridge, cyclically ordered in 3D. -1 denotes a vertex at
        infinity.
    radius: float
        Ridges with a vertex further than this from the origin are flagged.

    Returns
    -------
    measure: array_like
        array of shape (R,) with the ridge measures, inf for unbounded ridges or
        ridges reaching beyond ``radius``.
    """
    lengths = np.fromiter(map(len, ridge_vertices), int, len(ridge_vertices))
    flat = np.fromiter(itertools.chain.from_iterable(ridge_vertices), int, sum(lengths))
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    pts = vertices[flat]  # -1 entries are garbage, flagged below.
    bad = (flat == -1) | (np.sum(pts**2, axis=1) > radius**2)
    bad = np.logical_or.reduceat(bad, starts)

    if vertices.shape[1] == 2:
        measure = np.linalg.norm(pts[starts + 1] - pts[starts], axis=1)
    else:
        # Fan triangulation from the first vertex of each (convex, planar) ridge.
        ridge_id = np.repeat(np.arange(len(lengths)), lengths)
        pos = np.arange(len(flat)) - starts[ridge_id]
        tri = np.flatnonzero((pos >= 1) & (pos <= lengths[ridge_id] - 2))
        origin = pts[starts[ridge_id[tri]]]
        cross = np.cross(pts[tri] - origin, pts[tri + 1] - origin)
        cross = np.stack(
            [np.bincount(ridge_id[tri], c, len(lengths)) for c in cross.T], axis=1
        )
        measure = 0.5 * np.linalg.norm(cross, axis=1)
    measure[bad] = np.inf
    return measure


def _voronoi_unique(traj, *args, **kwargs):
    """Estimate  density compensation weight using voronoi parcellation.

    This assume unicity of the point in the kspace.

    Parameters
    ----------
    kspace: array_like
        array of shape (M, 2) or (M, 3) containing the coordinates of the points.
    *args, **kwargs:
        Dummy arguments to be compatible with other methods.

    Returns
    -------
    wi: array_like
        array of shape (M,) containing the density compensation weights.
    """
    M, d = traj.shape
    rho = np.sum(traj**2, axis=1)
    v = Voronoi(traj)
    rp = v.ridge_points
    # Cells that are open, or closing beyond the sampled k-space, are meaningless.
    measure = _ridge_measures(v.vertices, v.ridge_vertices, np.sqrt(np.max(rho)))
    is_open = np.zeros(M, dtype=bool)
    is_open[rp[np.isinf(measure)].ravel()] = True

    # A cell is the union of pyramids with a ridge as base and its generator as
    # apex, the height being half the distance to the neighbouring generator.
    height = 0.5 * np.linalg.norm(traj[rp[:, 0]] - traj[rp[:, 1]], axis=1)
    pyramid = np.where(np.isinf(measure), 0, measure * height / d)
    wi = np.bincount(rp[:, 0], pyramid, M) + np.bincount(rp[:, 1], pyramid, M)

    # For edge point (open voronoi cells) we extrapolate from neighbours
    # Initial implementation in Jeff Fessler's MIRT
    igood = (rho > 0.6 * np.max(rho)) & ~is_open
    if np.sum(igood) < 10:
        logger.info("dubious extrapolation with %d points", np.sum(igood))
    poly = np.polynomial.Polynomial.fit(rho[igood], wi[igood], 3)
    wi[is_open] = poly(rho[is_open])
    return wi


@register_density
@flat_traj
def voronoi(traj, *args, **kwargs):
    """Estimate  density compensation weight using voronoi parcellation.

    In case of duplicated points (e.g. the k-space center), the weight is split
    evenly.

    Parameters
    ----------
    traj: array_like
        array of shape (M, 2) or (M, 3) containing the coordinates of the points.

    *args, **kwargs:
        Dummy arguments to be compatible with other methods.

    References
    ----------
    Based on the MATLAB implementation in MIRT: https://github.com/JeffFessler/mirt/blob/main/mri/ir_mri_density_comp.m
    """
    # Rounding catches near-duplicates that qhull would silently drop.
    _, first, inverse, counts = np.unique(
        np.round(traj, 12),
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    wi = _voronoi_unique(traj[first])
    wi = (wi / counts)[inverse.ravel()]
    return 1 / _normalize_weights(wi)


@register_density
@flat_traj
def radial(traj, *args, tol=1e-6, **kwargs):
    """Compute density compensation weights for isotropic radial trajectories.

    Samples are grouped by their distance to the k-space center. Each group of
    samples shares the volume of the spherical shell (annulus in 2D) bounded by the
    midpoints to the neighboring radii. This yields weights proportional to
    :math:`|k|^{d-1}`, and works for both center-out and in-out trajectories.

    Parameters
    ----------
    traj: array_like
        array of shape (M, 2) or (M, 3) containing the coordinates of the points.
    tol: float
        Relative tolerance (w.r.t. the largest radius) under which two radii are
        considered equal. default 1e-6
    *args, **kwargs:
        Dummy arguments to be compatible with other methods.

    Returns
    -------
    weights: array_like
        array of shape (M,) containing the density compensation weights.
    """
    dim = traj.shape[-1]
    r = np.linalg.norm(traj, axis=-1)
    order = np.argsort(r)
    r_sorted = r[order]

    new_group = np.diff(r_sorted) > tol * r_sorted[-1]
    group_id = np.concatenate([[0], np.cumsum(new_group)])
    counts = np.bincount(group_id)
    radii = r_sorted[np.concatenate([[0], np.flatnonzero(new_group) + 1])]

    if len(radii) == 1:
        return np.full(len(traj), 1 / len(traj))

    mid = (radii[1:] + radii[:-1]) / 2
    inner = np.concatenate([[0], mid])
    outer = np.concatenate([mid, [radii[-1] + (radii[-1] - radii[-2]) / 2]])
    shell = (outer**dim - inner**dim) / counts

    weights = np.empty(len(traj))
    weights[order] = shell[group_id]
    return weights / np.sum(weights)


@register_density
@flat_traj
def cell_count(traj, shape, osf=1.0):
    """
    Compute the number of points in each cell of the grid.

    Parameters
    ----------
    traj: array_like
        array of shape (M, 2) or (M, 3) containing the coordinates of the points.
    shape: tuple
        shape of the grid.
    osf: float
        oversampling factor for the grid. default 1

    Returns
    -------
    weights: array_like
        array of shape (M,) containing the density compensation weights.

    """
    grid = [int(osf * s) for s in shape]
    # Index of the cell of each sample along each dimension.
    cells = [
        np.clip(
            np.searchsorted(np.linspace(-0.5, 0.5, n + 1), traj[:, i], "right") - 1,
            0,
            n - 1,
        )
        for i, n in enumerate(grid)
    ]
    _, inverse, counts = np.unique(
        np.ravel_multi_index(cells, grid), return_inverse=True, return_counts=True
    )
    return _normalize_weights(counts[inverse].astype(float))


@register_density
@flat_traj
def gdcf(traj, shape, max_pairs=5_000_000):
    r"""
    Compute the weights from the overlap of each sample with its neighbors.

    The weight of a sample is the inverse of the sum of its overlaps with all the
    samples, itself included. The overlap decreases linearly with the distance, and is
    zero from the Nyquist distance :math:`\Delta k = 1 / FOV`:

    .. math::

        w_i = \left( \sum_j \max\left(0, 1 - \frac{\| k_i - k_j \|}{\Delta k}
        \right) \right)^{-1}

    Parameters
    ----------
    traj: array_like
        array of shape (M, 2) or (M, 3) containing the coordinates of the points.
    shape: tuple
        shape of the image. It gives the Nyquist distance of each axis.
    max_pairs: int
        Number of pairs of neighbors processed at once, to bound the memory use.

    Returns
    -------
    weights: array_like
        array of shape (M,) containing the density compensation weights.

    Notes
    -----
    The overlap was introduced for 2D radial trajectories [1]_, with the arc distance
    between samples of the same radius. It is applied here to any trajectory with the
    Euclidean distance. The method of [2]_ also corrects for the gridding kernel: this
    is not implemented.

    References
    ----------
    .. [1] Hong K. et al., "Accelerating compressed sensing reconstruction of
       subsampled radial k-space data using geometrically-derived density
       compensation", Phys. Med. Biol. 66, 2021.
       https://doi.org/10.1088/1361-6560/ac2c9d
    .. [2] Aboyewa O., Kim D., Hong K., "Geometrically-derived density compensation
       function for gridding reconstruction of 2D and 3D non-Cartesian MRI data",
       Magn. Reson. Imaging 130, 2026. https://doi.org/10.1016/j.mri.2026.110674
    """
    # In units of the Nyquist distance. Repeated samples, such as the center of k-space,
    # are processed once.
    points, inverse, counts = np.unique(
        traj * np.asarray(shape), axis=0, return_inverse=True, return_counts=True
    )
    tree = cKDTree(points)
    n_pairs = np.cumsum(tree.query_ball_point(points, 1.0, return_length=True))

    overlap = np.empty(len(points))
    start = 0
    while start < len(points):
        done = n_pairs[start - 1] if start > 0 else 0
        stop = np.searchsorted(n_pairs, done + max_pairs, side="right")
        stop = max(start + 1, stop)
        pairs = cKDTree(points[start:stop]).sparse_distance_matrix(
            tree, 1.0, output_type="ndarray"
        )
        overlap[start:stop] = np.bincount(
            pairs["i"], (1 - pairs["v"]) * counts[pairs["j"]], minlength=stop - start
        )
        start = stop
    return _normalize_weights(overlap[inverse.ravel()])
