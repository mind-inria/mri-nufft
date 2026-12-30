"""Tests for Pulseq trajectory rotations."""

import logging

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mrinufft.io import detect_trajectory_rotations, pulseq_gre, read_pulseq_traj
from mrinufft.trajectories import Acquisition
from mrinufft.trajectories.utils import normalize_trajectory


@pytest.mark.parametrize("ndim", [2, 3])
def test_detect_trajectory_rotations(ndim):
    rng = np.random.default_rng(42)
    base = rng.normal(size=(25, ndim))
    if ndim == 2:
        rotations = Rotation.from_rotvec(
            [[0, 0, 0], [0, 0, 0.6], [0, 0, -2]]
        ).as_matrix()
        padded = np.pad(base, ((0, 0), (0, 1)))
        shots = np.array([padded @ r.T for r in rotations])[:, :, :2]
    else:
        rotations = Rotation.from_rotvec([[0, 0, 0], [0.2, -0.5, 0.7]]).as_matrix()
        shots = np.array([base @ r.T for r in rotations])

    reference, detected = detect_trajectory_rotations(shots)
    assert detected is not None
    expected = np.pad(shots, ((0, 0), (0, 0), (0, 3 - ndim)))
    np.testing.assert_allclose(reference, expected[0])
    np.testing.assert_allclose(
        np.array([reference @ r.T for r in detected]), expected, atol=1e-12
    )
    np.testing.assert_allclose(np.linalg.det(detected), 1, atol=1e-12)


def test_detect_rotations_degenerate_and_nonrotational():
    base = np.column_stack((np.linspace(-1, 1, 20), np.zeros((20, 2))))
    shots = np.array([base, -base, np.zeros_like(base)])
    _, rotations = detect_trajectory_rotations(shots[:2])
    np.testing.assert_allclose(base @ rotations[1].T, shots[1], atol=1e-12)
    assert detect_trajectory_rotations(shots)[1] is None
    shots[1] = -base
    shots[1, 4, 1] = 0.01
    assert detect_trajectory_rotations(shots[:2])[1] is None
    assert detect_trajectory_rotations(np.zeros((2, 10, 3)))[1] is not None
    with pytest.raises(ValueError):
        detect_trajectory_rotations(np.full((1, 3, 3), np.nan))


@pytest.fixture
def acq():
    return Acquisition(fov=(0.2, 0.24, 0.3), img_size=(64, 64, 64))


@pytest.fixture
def physical_shots():
    """Rotations of a smooth 3D shot, in 1/m."""
    t = np.linspace(0, 1, 512)[:, None]
    base = np.hstack([100 * t**2, 30 * np.sin(4 * t) * t, 20 * t**3])
    rotvecs = np.random.default_rng(0).normal(size=(8, 3))
    rotvecs[0] = 0
    return np.array([base @ r.T for r in Rotation.from_rotvec(rotvecs).as_matrix()])


def _read_kspace(seq, tmp_path, name):
    path = tmp_path / f"{name}.seq"
    seq.write(str(path))
    return read_pulseq_traj(str(path))[0], path.stat().st_size


@pytest.mark.parametrize("solver", ["lp", "osqp"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_pulseq_rotations(tmp_path, acq, physical_shots, ndim, solver):
    """Rotations give a smaller file with the same k-space trajectory."""
    pp = pytest.importorskip("pypulseq")
    if solver == "osqp":
        pytest.importorskip("osqp")
    if not hasattr(pp, "make_rotation"):
        pytest.skip("This version of PyPulseq has no rotation extension.")
    if ndim == 2:
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        rotations = Rotation.from_euler("z", angles[:, None]).as_matrix()[:, :2, :2]
        physical_shots = np.array([physical_shots[0, :, :2] @ r.T for r in rotations])
    trajectory = normalize_trajectory(physical_shots, acq)
    kwargs = dict(TR=100, TE=50, FA=10, acq=acq, connect_method=solver)
    rotated = pulseq_gre(trajectory, **kwargs)
    full = pulseq_gre(trajectory, use_rotations=False, **kwargs)
    assert rotated.check_timing()[0]
    assert len(rotated.rotation_library.data) == len(trajectory)
    np.testing.assert_allclose(rotated.duration()[0], full.duration()[0])

    k_rotated, size_rotated = _read_kspace(rotated, tmp_path, "rotated")
    k_full, size_full = _read_kspace(full, tmp_path, "full")
    assert size_rotated < size_full / 2
    np.testing.assert_allclose(k_rotated, k_full, atol=0.1)  # 1/m, voxels are > 3


@pytest.mark.parametrize("use_rotations", [False, True])
def test_pulseq_kspace_units(tmp_path, acq, physical_shots, use_rotations):
    """The sequence reaches the k-space locations of the trajectory, in 1/m."""
    pytest.importorskip("pypulseq")
    trajectory = normalize_trajectory(physical_shots, acq)
    seq = pulseq_gre(
        trajectory, TR=100, TE=50, FA=10, acq=acq, use_rotations=use_rotations
    )
    kspace, _ = _read_kspace(seq, tmp_path, "units")
    ratio = round(acq.raster_time / acq.adc_dwell_time)
    # ADC samples are at the center of the dwell times: average those around each point
    around = (kspace[:, ratio - 1 : -1 : ratio] + kspace[:, ratio::ratio]) / 2
    expected = physical_shots[:, 1 : 1 + around.shape[1]]
    np.testing.assert_allclose(around[:, : expected.shape[1]], expected, atol=0.1)


def test_pulseq_without_rotation_support(monkeypatch, caplog, acq, physical_shots):
    """The gradients of every shot are stored with older versions of PyPulseq."""
    pp = pytest.importorskip("pypulseq")
    monkeypatch.delattr(pp, "make_rotation", raising=False)
    trajectory = normalize_trajectory(physical_shots, acq)
    with caplog.at_level(logging.INFO, logger="mrinufft.io.pulseq"):
        seq = pulseq_gre(trajectory, TR=100, TE=50, FA=10, acq=acq)
    assert "does not support the rotation extension" in caplog.text
    assert len(seq.block_events) == 4 * len(trajectory)


def test_nonrotational_pulseq_uses_individual_gradients(acq, physical_shots):
    pytest.importorskip("pypulseq")
    physical_shots[1] *= 0.9
    trajectory = normalize_trajectory(physical_shots, acq)
    seq = pulseq_gre(trajectory, TR=100, TE=50, FA=10, acq=acq)
    assert len(seq.block_events) == 4 * len(trajectory)


def test_pulseq_hardware_limits(acq, physical_shots):
    """Shots exceeding the gradient limits are rejected."""
    pytest.importorskip("pypulseq")
    trajectory = normalize_trajectory(100 * physical_shots, acq)
    with pytest.raises((ValueError, RuntimeError)):
        pulseq_gre(trajectory, TR=100, TE=50, FA=10, acq=acq)


def test_pulseq_flip_angle_in_degrees(acq, physical_shots):
    pytest.importorskip("pypulseq")
    trajectory = normalize_trajectory(physical_shots, acq)
    seq = pulseq_gre(trajectory, TR=100, TE=50, FA=10, acq=acq)
    rf = seq.get_block(1).rf
    turns = np.sum(np.abs(rf.signal[:-1]) * np.diff(rf.t))
    np.testing.assert_allclose(360 * turns, 10, rtol=1e-2)
