"""Test the trajectory initializations and tools."""

import numpy as np
import pytest
from pytest import fixture
from scipy.spatial import cKDTree
from mrinufft.trajectories.inits.wave_caipi import initialize_3D_wave_caipi
from mrinufft.trajectories.maths.rotations import Rv
from mrinufft.trajectories.projection import project_trajectory
from mrinufft.trajectories.tools.transforms import precess
from mrinufft.trajectories.utils import (
    Acquisition,
    compute_gradients_and_slew_rates,
    convert_trajectory_to_gradients,
)


def test_wave_caipi_gradients(wavegrad=8.8e-3, caipi_delta=2, nb_revolutions=11):
    """
    Simple test for 3D wave-CAIPI trajectory gradients:
      - One gradient axis (readout) should be essentially constant.
      - One of the other axes should show a sinusoidal modulation whose amplitude
        matches the requested `wavegrad`.
    """
    acq = Acquisition.default
    wavegrad = 8.8e-3
    traj = initialize_3D_wave_caipi(
        (3, 3),
        417,
        packing="square",
        shape="square",
        nb_revolutions=nb_revolutions,
        readout_axis=0,
        wavegrad=wavegrad,
        acq=acq,
        caipi_delta=caipi_delta,
    )
    G, K0 = convert_trajectory_to_gradients(traj, acq)
    G = np.asarray(G)

    # Normalize layout: get axes as a list [Gx, Gy, Gz]
    if G.ndim == 2 and G.shape[1] == 3:
        axes = G.T
    elif G.ndim == 2 and G.shape[0] == 3:
        axes = G
    else:
        axes = G.reshape(-1, 3).T

    # 1) Identify readout axis as the one with the smallest relative std dev
    rel_stds = [np.std(ax) / (np.mean(np.abs(ax)) + 1e-12) for ax in axes]
    readout_idx = int(np.argmin(rel_stds))
    assert rel_stds[readout_idx] < 1e-12, (
        f"Expected a constant readout gradient (rel std < 1e-3). "
        f"Got rel std {rel_stds[readout_idx]:.3e} on axis {readout_idx}"
    )

    # 2) Among the other two axes, find one whose max amplitude matches wavegrad
    other_idxs = [i for i in range(3) if i != readout_idx]
    max_abs_vals = [np.max(np.abs(axes[i])) for i in other_idxs]
    sin_axis_idx = other_idxs[int(np.argmax(max_abs_vals))]
    found_amp = np.max(np.abs(axes[sin_axis_idx]))

    np.testing.assert_almost_equal(found_amp, wavegrad, 5)


@fixture
def violating_trajectory():
    """Small 2D trajectory, which violates the gradient constraints."""
    trajectory = np.zeros((1, 12, 2))
    trajectory[0, :, 0] = np.linspace(-0.1, 0.1, 12)
    trajectory[0, :, 1] = 0.02 * np.sin(np.linspace(0, 2 * np.pi, 12))
    return trajectory


def test_project_trajectory_is_idempotent(violating_trajectory):
    pytest.importorskip("pyproximal")
    acq = Acquisition.default

    projected = project_trajectory(
        violating_trajectory, acq, max_iter=3000, TE_pos=0, verbose=0
    )
    projected_twice = project_trajectory(
        projected, acq, max_iter=3000, TE_pos=0, verbose=0
    )

    np.testing.assert_allclose(projected_twice, projected, atol=1e-4, rtol=1e-3)


def test_project_trajectory_satisfies_constraints(violating_trajectory):
    pytest.importorskip("pyproximal")
    acq = Acquisition.default
    projected = project_trajectory(
        violating_trajectory, acq, max_iter=3000, TE_pos=0, verbose=0
    )

    gradients, slew_rates = compute_gradients_and_slew_rates(projected, acq)
    np.testing.assert_array_equal(projected[:, 0], 0)
    assert np.max(np.linalg.norm(gradients, axis=-1)) <= acq.gmax
    assert np.max(np.linalg.norm(slew_rates, axis=-1)) <= acq.smax


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("v1", [[1, 0, 0], [0, 0, 1], [1, -2, 3]])
@pytest.mark.parametrize("gap", [0, 1e-10, 1e-8, 1e-7, 1e-4, 1, 3, np.pi])
def test_Rv_is_a_rotation(v1, gap, dtype):
    """Rv gives a rotation from v1 to v2, even for (nearly) opposite vectors."""
    v1 = np.array(v1) / np.linalg.norm(v1)
    orthogonal = np.cross(v1, [0.6, 0.8, 0])
    orthogonal /= np.linalg.norm(orthogonal)
    v2 = -np.cos(gap) * v1 + np.sin(gap) * orthogonal  # `gap` rad from -v1
    v1, v2 = v1.astype(dtype), v2.astype(dtype)

    rotation = Rv(v1, v2)
    np.testing.assert_allclose(rotation @ rotation.T, np.identity(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(rotation), 1)
    np.testing.assert_allclose(rotation @ v1, v2, atol=2e-7)
    np.testing.assert_allclose(np.trace(rotation), 1 - 2 * np.cos(gap), atol=1e-6)


def test_precess_preserves_handedness():
    """No shot is mirrored by precess, including toward the opposite of the axis."""
    t = np.linspace(0, 1, 16)
    helix = np.stack([np.cos(9 * t) * t, np.sin(9 * t) * t, t], axis=-1)[None] / 4
    shots = precess(helix, 20, axis=2)
    handedness = np.linalg.det(shots[:, [4, 9, 15]])
    np.testing.assert_allclose(handedness, np.linalg.det(helix[0, [4, 9, 15]]))


def test_precess_normalizes_single_precision_axis():
    """Rotations preserve lengths when the inferred axis has single precision."""
    trajectory = np.array([[[0.1, 0.2, 0.3], [0.3, 0.4, 0.5]]], dtype=np.float32)
    shots = precess(trajectory, 5)
    np.testing.assert_allclose(
        np.linalg.norm(shots, axis=-1),
        np.broadcast_to(np.linalg.norm(trajectory.astype(float), axis=-1), (5, 2)),
        rtol=1e-12,
    )


# Samples from the reference output of https://github.com/BioMaps-MRI/AZTEK
# (AZTEK_trajectory_Spokes40000_Twist1_Shuffle1_Speed4.txt), as int16 gradients.
AZTEK_REFERENCE_SAMPLES = {
    0: (746, 9963, 31206),
    1: (2251, 14140, 29472),
    2: (4163, 16937, 27739),
    3: (6348, 18896, 26005),
    4: (8718, 20212, 24271),
    1234: (-11687, -28484, -11213),
    9999: (14318, -7862, -28404),
    20000: (9076, 8765, 30240),
    31415: (24075, 22188, 1313),
    39998: (-10595, -7452, 30097),
    39999: (-5965, -4984, 31831),
}


def test_aztek_matches_reference_implementation():
    """AZTEK reproduces the reference C implementation up to int16 rounding."""
    from mrinufft.trajectories import initialize_3D_aztek_radial
    from mrinufft.trajectories.utils import KMAX

    traj = initialize_3D_aztek_radial(40000, 2, twist=1, shuffle=1, speed=4)
    directions = traj[:, -1] / KMAX
    indices = list(AZTEK_REFERENCE_SAMPLES)
    expected = np.array([AZTEK_REFERENCE_SAMPLES[i] for i in indices])
    computed = np.trunc(32767 * directions[indices])
    np.testing.assert_allclose(computed, expected, atol=1)


@pytest.mark.parametrize("Nc", [1, 2, 7, 100, 1001])
@pytest.mark.parametrize("twist", [0, 0.5, 2])
@pytest.mark.parametrize("shuffle", [0, 0.3, 1])
@pytest.mark.parametrize("speed", [0, 3, 8])
def test_aztek_directions_are_unit_vectors(Nc, twist, shuffle, speed):
    """AZTEK spokes lie on the unit sphere, and are distinct for realistic Nc."""
    from mrinufft.trajectories.inits.radial import _initialize_aztek_directions

    directions = _initialize_aztek_directions(Nc, twist, shuffle, speed)
    assert directions.shape == (Nc, 3)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), 1)
    if Nc >= 100:  # a few arcs may share the poles for tiny Nc
        assert len(np.unique(np.round(directions, 10), axis=0)) == Nc


@pytest.mark.parametrize("in_out", [False, True])
def test_aztek_radial_shape_and_bounds(in_out):
    from mrinufft.trajectories import initialize_3D_aztek_radial
    from mrinufft.trajectories.utils import KMAX

    traj = initialize_3D_aztek_radial(50, 32, in_out=in_out)
    assert traj.shape == (50, 32, 3)
    np.testing.assert_allclose(np.linalg.norm(traj[:, -1], axis=-1), KMAX)
    np.testing.assert_allclose(traj[:, 0], -traj[:, -1] if in_out else 0)


@pytest.mark.parametrize("Nc", [50, 233, 1000, 5001])
@pytest.mark.parametrize("twist", [0, 0.5, 1, 3])
def test_aztek_in_out_ends_do_not_overlap(Nc, twist):
    """Both ends of the in-out spokes are spread over the sphere."""
    from mrinufft.trajectories import initialize_3D_aztek_radial
    from mrinufft.trajectories.utils import KMAX

    traj = initialize_3D_aztek_radial(Nc, 2, twist=twist, in_out=True) / KMAX
    ends = np.concatenate([traj[:, 0], traj[:, -1]])
    distances, _ = cKDTree(ends).query(ends, k=2)
    spacing = np.sqrt(4 * np.pi / len(ends))  # average distance between ends
    assert np.min(distances[:, 1]) > 0.05 * spacing


@pytest.mark.parametrize(
    "kwargs",
    [
        {"speed": -1},
        {"speed": 1.5},
        {"twist": -1},
        {"shuffle": -0.1},
        {"shuffle": 1.1},
        {"shuffle": np.nan},
    ],
)
def test_aztek_invalid_parameters(kwargs):
    from mrinufft.trajectories import initialize_3D_aztek_radial

    with pytest.raises(ValueError):
        initialize_3D_aztek_radial(10, 4, **kwargs)


def test_orient_radial_reproduces_radial():
    """Orienting a single spoke toward radial end points gives back the radial."""
    from mrinufft.trajectories import initialize_3D_aztek_radial, orient

    radial = initialize_3D_aztek_radial(64, 16)
    spoke = radial[:1]
    oriented = orient(spoke, radial[:, -1])
    np.testing.assert_allclose(oriented, radial, atol=1e-12)


def test_orient_aligns_axis_and_preserves_shape():
    from mrinufft.trajectories import initialize_3D_cones, orient

    cone = initialize_3D_cones(1, 64)
    directions = np.random.default_rng(0).normal(size=(10, 3))
    oriented = orient(cone, directions, axis=2)
    assert oriented.shape == (10, 64, 3)

    # Rotations preserve the norms of every sample
    np.testing.assert_allclose(
        np.linalg.norm(oriented, axis=-1),
        np.broadcast_to(np.linalg.norm(cone, axis=-1), (10, 64)),
    )
    # The cone z-coordinate becomes the projection onto each direction
    unit = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
    np.testing.assert_allclose(
        np.einsum("dsk,dk->ds", oriented.reshape(10, 64, 3), unit),
        np.broadcast_to(cone[0, :, 2], (10, 64)),
        atol=1e-12,
    )


def test_orient_2D_input_and_errors():
    from mrinufft.trajectories import initialize_2D_spiral, orient

    spiral = initialize_2D_spiral(2, 32)
    oriented = orient(spiral, np.eye(3), axis=2)
    assert oriented.shape == (6, 32, 3)
    with pytest.raises(ValueError):
        orient(spiral, np.ones((4, 2)))
    with pytest.raises(ValueError):
        orient(spiral, np.zeros((1, 3)))
    for value in [np.nan, np.inf]:
        with pytest.raises(ValueError):
            orient(spiral, [[0, 0, 1], [value, 0, 1]])
    for axis in [np.zeros(3), np.array([np.nan, 0, 1])]:
        with pytest.raises(ValueError):
            orient(spiral, np.eye(3), axis=axis)


def test_precess_unchanged_by_orient_refactor():
    """precess still matches a manual Rodrigues rotation toward its vectors."""
    from mrinufft.trajectories import initialize_2D_radial, precess
    from mrinufft.trajectories.maths.rotations import Rv
    from mrinufft.trajectories.utils import initialize_tilt

    spoke = np.concatenate([initialize_2D_radial(1, 16), np.zeros((1, 16, 1))], -1)
    traj = precess(spoke, 5, tilt="golden")
    vectors = np.zeros((5, 3))
    phi = initialize_tilt("golden", 5) * np.arange(5)
    vectors[:, 2] = np.linspace(-1, 1, 5)
    r = np.sqrt(1 - vectors[:, 2] ** 2)
    vectors[:, 0], vectors[:, 1] = np.cos(phi) * r, np.sin(phi) * r
    axis = spoke[0, -1] / np.linalg.norm(spoke[0, -1])
    expected = np.stack([spoke[0] @ Rv(axis, v, normalize=False).T for v in vectors])
    np.testing.assert_allclose(traj, expected, atol=1e-12)
