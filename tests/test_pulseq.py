"""Tests for Pulseq sequences."""

import logging

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mrinufft.io import (
    detect_trajectory_rotations,
    pulseq_gre,
    pulseq_mprage,
    read_pulseq_traj,
)
from mrinufft.trajectories import Acquisition
from mrinufft.trajectories.gradients import get_prephasors_and_spoilers
from mrinufft.trajectories.utils import (
    convert_trajectory_to_gradients,
    normalize_trajectory,
)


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
    # The waveform of the slice-selective pulse is stored in both files in 2D
    assert size_rotated < 0.6 * size_full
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
        seq = pulseq_gre(trajectory, TR=100, TE=50, FA=10, acq=acq, soft_delays=False)
    assert "does not support the rotation extension" in caplog.text
    assert len(seq.block_events) == 4 * len(trajectory)


def test_nonrotational_pulseq_uses_individual_gradients(acq, physical_shots):
    pytest.importorskip("pypulseq")
    physical_shots[1] *= 0.9
    trajectory = normalize_trajectory(physical_shots, acq)
    seq = pulseq_gre(trajectory, TR=100, TE=50, FA=10, acq=acq, soft_delays=False)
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


GRE = dict(TR=30, TE=9, FA=10)
MPRAGE = dict(TR=800, TI=300, TE=8, ESP=20, FA=9, shots_per_inversion=4)


def _reload(seq, tmp_path):
    """Write and read a sequence, as only its file is given to the scanner."""
    pp = pytest.importorskip("pypulseq")
    path = str(tmp_path / "sequence.seq")
    seq.write(path)
    seq = pp.Sequence()
    seq.read(path)
    return seq


def _get_times(seq):
    """Get the centers in ms of the RF pulses and of the ADC events."""
    pp = pytest.importorskip("pypulseq")
    times = {"inversion": [], "excitation": [], "adc": []}
    start = 0
    for index, duration in seq.block_durations.items():
        block = seq.get_block(index)
        if (rf := block.rf) is not None:
            center = rf.delay + pp.calc_rf_center(rf)[0]
            times[rf.use].append(start + center)
        if (adc := block.adc) is not None:
            center = adc.delay + adc.num_samples * adc.dwell / 2
            times["adc"].append(start + center)
        start += duration
    times["end"] = [start]
    return {name: 1e3 * np.array(values) for name, values in times.items()}


def _check_gre_times(seq, TR, TE):
    times = _get_times(seq)
    np.testing.assert_allclose(times["adc"] - times["excitation"], TE, atol=0.006)
    np.testing.assert_allclose(np.diff(times["excitation"]), TR, atol=1e-3)
    np.testing.assert_allclose(times["end"], TR * len(times["adc"]), atol=1e-3)


def _check_mprage_times(seq, TR, TI, TE, ESP, shot_at_ti, length):
    times = _get_times(seq)
    np.testing.assert_allclose(times["adc"] - times["excitation"], TE, atol=0.006)
    np.testing.assert_allclose(np.diff(times["inversion"]), TR, atol=1e-3)
    np.testing.assert_allclose(times["end"], TR * len(times["inversion"]), atol=1e-3)
    for i, inversion in enumerate(times["inversion"]):
        train = times["excitation"][i * length : (i + 1) * length]
        first = inversion + TI - shot_at_ti * ESP
        expected = first + ESP * np.arange(len(train))
        np.testing.assert_allclose(train, expected, atol=0.006)


@pytest.fixture(params=[2, 3], ids=["2D", "3D"])
def trajectory(request, acq, physical_shots):
    """Shots in 2D or 3D, their number is not a multiple of those per inversion."""
    return normalize_trajectory(physical_shots[:7], acq)[..., : request.param]


@pytest.mark.parametrize("use_rotations", [False, True])
def test_pulseq_gre_soft_delays(tmp_path, acq, trajectory, use_rotations):
    """TE and TR can be changed independently in the sequence file."""
    pytest.importorskip("pypulseq")
    seq = pulseq_gre(trajectory, acq=acq, use_rotations=use_rotations, **GRE)
    assert seq.check_timing()[0]
    _check_gre_times(seq, TR=30, TE=9)
    seq = _reload(seq, tmp_path)
    _check_gre_times(seq, TR=30, TE=9)
    seq.apply_soft_delay(TE=10e-3)
    _check_gre_times(seq, TR=30, TE=10)
    seq.apply_soft_delay(TR=40e-3)
    _check_gre_times(seq, TR=40, TE=10)


@pytest.mark.parametrize("TI_pos, shot_at_ti", [(0, 0), (0.5, 2), (1, 3)])
def test_pulseq_mprage_soft_delays(tmp_path, acq, trajectory, TI_pos, shot_at_ti):
    """TE, ESP, TI and TR can be changed independently in the sequence file."""
    pytest.importorskip("pypulseq")
    seq = pulseq_mprage(trajectory, acq=acq, TI_pos=TI_pos, **MPRAGE)
    assert seq.check_timing()[0]
    times = dict(TE=8, ESP=20, TI=300, TR=800)
    kwargs = dict(shot_at_ti=shot_at_ti, length=4)
    _check_mprage_times(seq, **times, **kwargs)
    seq = _reload(seq, tmp_path)
    _check_mprage_times(seq, **times, **kwargs)
    for hint, value in dict(TE=9, ESP=22, TI=350, TR=700).items():
        times[hint] = value
        seq.apply_soft_delay(**{hint: value * 1e-3})
        _check_mprage_times(seq, **times, **kwargs)


@pytest.mark.parametrize("sequence", ["gre", "mprage"])
def test_pulseq_fixed_delays(acq, trajectory, sequence):
    """The timings are the same without soft delays."""
    pytest.importorskip("pypulseq")
    function, kwargs = {"gre": (pulseq_gre, GRE), "mprage": (pulseq_mprage, MPRAGE)}[
        sequence
    ]
    fixed = function(trajectory, acq=acq, soft_delays=False, **kwargs)
    soft = function(trajectory, acq=acq, **kwargs)
    assert not fixed.soft_delay_hints
    assert fixed.check_timing()[0]
    fixed, soft = _get_times(fixed), _get_times(soft)
    for name in fixed:
        np.testing.assert_allclose(fixed[name], soft[name], atol=1e-6)


def test_pulseq_minimal_timings(caplog, acq, trajectory):
    """Impossible timings are rejected, and the tight ones are not adjustable."""
    pytest.importorskip("pypulseq")
    kwargs = dict(TR=30, FA=10, acq=acq)
    with pytest.raises(ValueError, match="Increase TE by at least") as error:
        pulseq_gre(trajectory, TE=1, **kwargs)
    missing = float(str(error.value).split("at least ")[1].split(" ms")[0])
    seq = pulseq_gre(trajectory, TE=1 + missing, **kwargs)
    assert list(seq.soft_delay_hints) == ["TR"]
    assert "No room for the soft delays of TE" in caplog.text
    _check_gre_times(seq, TR=30, TE=1 + missing)
    with pytest.raises(ValueError, match="Increase TR by at least"):
        pulseq_mprage(trajectory, acq=acq, **{**MPRAGE, "TR": 320})


def test_pulseq_mprage_kspace(tmp_path, acq, physical_shots):
    """The inversions and their spoilers do not change the k-space trajectory."""
    pytest.importorskip("pypulseq")
    trajectory = normalize_trajectory(physical_shots, acq)
    mprage, _ = _read_kspace(
        pulseq_mprage(trajectory, acq=acq, **MPRAGE), tmp_path, "mprage"
    )
    gre, _ = _read_kspace(pulseq_gre(trajectory, acq=acq, **GRE), tmp_path, "gre")
    np.testing.assert_allclose(mprage, gre, atol=0.01)


def test_pulseq_gradients(acq, trajectory):
    """Providing the gradients gives the same sequence as the trajectory."""
    pytest.importorskip("pypulseq")
    kwargs = dict(acq=acq, use_rotations=False, connect_method="lp", **GRE)
    readout, _ = convert_trajectory_to_gradients(trajectory, acq)
    prephaser, spoiler = get_prephasors_and_spoilers(trajectory, acq=acq, method="lp")
    expected = pulseq_gre(trajectory, **kwargs)
    seq = pulseq_gre((prephaser, readout, spoiler), **kwargs)
    _check_gre_times(seq, TR=30, TE=9)
    np.testing.assert_allclose(
        read_pulseq_traj(seq)[0], read_pulseq_traj(expected)[0], atol=0.1
    )


def test_pulseq_slices(acq, physical_shots):
    """Slice-selective pulses excite each slice for every 2D shot."""
    pytest.importorskip("pypulseq")
    trajectory = normalize_trajectory(physical_shots[:4], acq)[..., :2]
    positions = [-0.01, 0, 0.02]
    seq = pulseq_mprage(
        trajectory,
        acq=acq,
        slice_thickness=5e-3,
        slice_positions=positions,
        **MPRAGE,
    )
    blocks = [seq.get_block(index) for index in seq.block_events]
    pulses = [b for b in blocks if b.rf is not None and b.rf.use == "excitation"]
    excited = [b.rf.freq_offset / b.gz.amplitude for b in pulses]
    np.testing.assert_allclose(excited, np.repeat(positions, 4), atol=1e-6)
    # In 3D, slices require a slice-selective pulse
    with pytest.raises(ValueError, match="slice-selective"):
        pulseq_gre(
            normalize_trajectory(physical_shots, acq),
            acq=acq,
            slice_positions=positions,
            **GRE,
        )


def test_pulseq_2D_acquisition(physical_shots):
    """A 2D acquisition requires the thickness of the slices."""
    pytest.importorskip("pypulseq")
    acq = Acquisition(fov=(0.2, 0.24), img_size=(64, 64))
    trajectory = normalize_trajectory(physical_shots[..., :2], acq)
    with pytest.raises(ValueError, match="slice_thickness"):
        pulseq_gre(trajectory, acq=acq, **GRE)
    seq = pulseq_gre(trajectory, acq=acq, slice_thickness=5e-3, **GRE)
    np.testing.assert_allclose(seq.get_definition("FOV"), (0.2, 0.24, 5e-3))


def test_pulseq_rf_spoiling(acq, trajectory):
    """The phase of the RF spoiling is quadratic, for the pulses and the ADC."""
    pytest.importorskip("pypulseq")
    seq = pulseq_gre(trajectory, acq=acq, rf_spoiling_inc=117, **GRE)
    blocks = [seq.get_block(index) for index in seq.block_events]
    pulses = [b.rf for b in blocks if b.rf is not None]
    n = np.arange(len(pulses))
    expected = np.exp(1j * np.deg2rad(117 * n * (n + 1) / 2))
    phases = np.array([rf.phase_offset for rf in pulses])
    np.testing.assert_allclose(np.exp(1j * phases), expected, atol=1e-5)
    receiver = np.array([b.adc.phase_offset for b in blocks if b.adc is not None])
    np.testing.assert_allclose(np.exp(1j * receiver), expected, atol=1e-5)
