"""Pulseq Trajectory Reader and writers.

Reads Pulseq `.seq` files to extract k-space trajectory and other parameters. It
also provides functionality to create pulseq block and shape objects to
facilitate the integration of arbitrary k-space trajectories into Pulseq
sequences. Requires the `pypulseq` package to be installed.
"""

import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from mrinufft.trajectories.utils import (
    Acquisition,
    Hardware,
    convert_trajectory_to_gradients,
    unnormalize_trajectory,
)

from mrinufft.trajectories.gradients import (
    GradientSolver,
    get_prephasors_and_spoilers,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import pypulseq as pp


def _import_pypulseq():
    # pypulseq imports matplotlib, which is slow: import it only where it is used.
    try:
        import pypulseq
    except ImportError as exc:
        raise ImportError(
            "The `pypulseq` package is required for this function. "
            "Please install it via `pip install pypulseq` or "
            "`pip install mri-nufft[io]`."
        ) from exc
    return pypulseq


def read_pulseq_traj(
    seq, trajectory_delay=0.0, gradient_offset=0.0
) -> tuple[NDArray, dict, Acquisition]:
    """Extract k-space trajectory from a Pulseq sequence file.

    The sequence should be a valid Pulseq `.seq` file, with arbitrary gradient
    waveforms, which all have the same length.


    Parameters
    ----------
    sequence : pulseq Sequence, or Path to the Pulseq `.seq` file.
        The Pulseq sequence object or the path to the `.seq` file.
    trajectory_delay : float, optional
        Compensation factor in seconds (s) to align ADC and gradients.
    gradient_offset : float, optional
        Simulates background gradients (specified in Hz/m)

    Returns
    -------
    NDArray
        The k-space trajectory as a numpy array of shape (n_shots, n_samples, 3),
        where the last dimension corresponds to the x, y, and z coordinates in k-space.
    dict
        the [DESCRIPTION] block from the sequence file.
    Acquisition
        The acquisition parameters extracted from the sequence.

    """
    pp = _import_pypulseq()
    if not isinstance(seq, pp.Sequence):
        filename = seq
        seq = pp.Sequence()
        seq.read(filename)

    kspace_adc, _, t_exc, t_refocus, t_adc = seq.calculate_kspace(
        trajectory_delay=trajectory_delay, gradient_offset=gradient_offset
    )

    if not len(t_adc):
        raise ValueError(
            "The sequence does not contain any ADC events. "
            "Please ensure that the sequence has ADC events defined."
        )
    # split t_adc with t_exc and t_refocus, the index are then used to split kspace_adc
    t_splits = np.sort(np.concatenate([t_exc, t_refocus]))
    idx_prev = 0
    kspace_shots = []
    for t in t_splits:
        idx_next = np.searchsorted(t_adc, t, side="left")
        if idx_next == idx_prev:
            continue
        kspace_shots.append(kspace_adc[:, idx_prev:idx_next].T)
        if idx_next == kspace_adc.shape[1] and t > t_adc[-1]:  # last useful point
            break
        idx_prev = idx_next
    if idx_next < kspace_adc.shape[1]:
        kspace_shots.append(kspace_adc[:, idx_next:].T)  # add remaining gradients.
    # convert to KMAX standard.
    #
    # pypulseq annotates definitions as ``str`` and system limits as
    # ``float | None``; here they hold the parsed lists / floats.
    fov: Any = seq.get_definition("FOV")
    img_size: Any = seq.get_definition("ImgSize")
    system: Any = seq.system
    acq = Acquisition(
        fov=fov,
        img_size=img_size,
        adc_dwell_time=system.adc_raster_time,
        hardware=Hardware(
            grad_raster_time=system.grad_raster_time,
            gmax=system.max_grad / 1e3,  # FIXME: assumes mT/m in pulseq
            smax=system.max_slew,
        ),
        gamma=system.gamma / (2 * np.pi),
    )
    kspace_shots = np.ascontiguousarray(kspace_shots)
    return kspace_shots, seq.definitions, acq


def _check_timings(seq):
    # Check whether the timing of the sequence is correct
    ok, error_report = seq.check_timing()
    if ok:
        return None
    else:
        logger.warning("Timing check failed. Error listing follows: %s", error_report)


def _acq2opts(acq: Acquisition) -> "pp.Opts":
    """Convert an Acquisition object to pypulseq Opts.

    Parameters
    ----------
    acq : Acquisition
        The acquisition parameters.

    Returns
    -------
    pp.Opts
        The corresponding pypulseq Opts object.
    """
    pp = _import_pypulseq()
    system = pp.Opts(
        max_grad=acq.gmax * 1e3,  # convert to mT/m
        grad_unit="mT/m",
        max_slew=acq.smax,
        slew_unit="T/m/s",
        gamma=acq.gamma,
        grad_raster_time=acq.grad_raster_time,
        adc_raster_time=acq.adc_dwell_time,
    )
    return system


def detect_trajectory_rotations(
    trajectory: NDArray, rtol: float = 1e-6, atol: float = 1e-8
) -> tuple[NDArray, NDArray | None]:
    """Find proper rotations mapping the first shot onto every shot.

    Parameters
    ----------
    trajectory : NDArray
        Shots of shape ``(n_shots, n_samples, 2 or 3)`` in a common coordinate
        system. Rotations are about the origin, not about the shot centroid.
    rtol, atol : float, optional
        Relative and absolute tolerances for the per-sample reconstruction.

    Returns
    -------
    base : NDArray
        The first shot, padded with a zero z coordinate for 2D inputs.
    rotations : NDArray or None
        Proper 3-by-3 matrices, with ``shot = base @ rotation.T``. If any shot
        cannot be reconstructed within the tolerances, returns None instead.
    """
    trajectory = np.asarray(trajectory)
    if (
        trajectory.ndim != 3
        or trajectory.shape[0] == 0
        or trajectory.shape[1] == 0
        or trajectory.shape[2] not in (2, 3)
        or not np.isfinite(trajectory).all()
    ):
        raise ValueError("trajectory must contain finite, non-empty 2D or 3D shots")
    if rtol < 0 or atol < 0:
        raise ValueError("rotation tolerances must be non-negative")
    if trajectory.shape[-1] == 2:
        trajectory = np.pad(trajectory, ((0, 0), (0, 0), (0, 1)))
    base = trajectory[0]
    rotations = [np.eye(3)]
    for shot in trajectory[1:]:
        u, _, vh = np.linalg.svd(base.T @ shot)
        correction = np.eye(3)
        correction[-1, -1] = np.linalg.det(u @ vh)
        rotation = (u @ correction @ vh).T
        if not np.allclose(base @ rotation.T, shot, rtol=rtol, atol=atol):
            return base, None
        rotations.append(rotation)
    return base, np.asarray(rotations)


def _get_rotation_events(
    trajectory: NDArray, acq: Acquisition
) -> list[SimpleNamespace] | None:
    """Get the rotation event of each shot, or None if they cannot be used."""
    pp = _import_pypulseq()
    if not hasattr(pp, "make_rotation"):
        logger.info(
            "This version of PyPulseq does not support the rotation extension: "
            "the gradients of every shot are stored."
        )
        return None
    _, rotations = detect_trajectory_rotations(unnormalize_trajectory(trajectory, acq))
    if rotations is None:
        logger.info("The shots are not rotations of the first one: store all of them.")
        return None
    logger.info("Using the Pulseq rotation extension for the trajectory readouts.")
    return [pp.make_rotation(rot_matrix=rotation) for rotation in rotations]


def pulseq_gre(
    trajectory: NDArray | tuple[NDArray, NDArray, NDArray],
    TR: float,
    TE: float,
    TE_pos: float = 0.5,
    FA: float | None = None,
    rf_pulse: SimpleNamespace | None = None,
    rf_spoiling_inc: float = 0.0,
    grad_spoil_factor: float = 2.0,
    acq: Acquisition | None = None,
    connect_method: GradientSolver = "auto",
    use_rotations: bool = True,
):
    """Create a Pulseq 3D-GRE sequence for arbitrary trajectories.

    Parameters
    ----------
    trajectory : np.ndarray
        The k-space trajectory as a numpy array of shape (n_shots, n_samples, 2 or 3),
        where the last dimension corresponds to the x, y, and z coordinates in k-space.
        The z coordinate is set to 0 for 2D trajectories.
    TR: float
        The repetition time in milliseconds (ms).
    TE: float
        The echo time in milliseconds (ms).
    FA: float, optional, incompatible with `rf_pulse`
        The flip angle in degrees (°).
    TE_pos: float, optional
        The relative (0-1) position of the echo time within each kspace_shot.
    rf_pulse: SimpleNamespace, optional, incompatible with `FA`
        A custom radio-frequency pulse object. If not provided, a block pulse
        with the specified flip angle and a duration of 4 ms will be created.
        see `pypulseq.make_block_pulse` or `pypulseq.make_arbitrary_rf` for more
        details.
    rf_spoiling_inc: float, optional
        The increment in the RF phase (in degree) for spoiling. Default is 0.0,
        which means no spoiling.
    gre_2D: bool, optional
        If True, the sequence will be a 2D GRE sequence. Default is False,
        which means a 3D GRE sequence.
    slice_overlap: float, optional
        The slice overlap proportion for 2D GRE sequences. Default is 0.0
        Positive values indicates an overlap, negative values indicates a gap.
    grad_spoil_factor: float, optional
        How much the spoiler gradient moves to the edge of k-space. Default is 2.0.
    osf: int, optional
        The oversampling factor for the ADC. Default is 1, which means no oversampling.

    system : pypulseq.Opts, optional
        The system options for the Pulseq sequence. Default is `pp.Opts.default`.

    use_rotations: bool, optional
        Write the readout only once, along with one rotation per shot, when all the
        shots are rotations of the first one. It makes the sequence file smaller, but
        requires a PyPulseq version providing ``make_rotation``, and a scanner
        interpreter supporting the Pulseq rotation extension. Default is True.

    Notes
    -----
    The  Sequence cycle can be summarized as follows:

    1. RF pulse
    2. Delay to sync TE
    3. Gradients plays: The gradients consist in a prewind to the first point
       of the trajectory, the trajectory itself, and a rewind to the edge of
       k-space. The ADC is opened on the trajectory points (ignoring the
       prewind and rewind parts).
    4. Gradient spoilers
    5. Delay to sync the next TR

    When all shots are rotations of the first one in physical k-space, see
    `detect_trajectory_rotations`, the readout is stored once and each shot refers to
    it with the Pulseq rotation extension. The prephasers and spoilers are different
    for each shot, and are stored in separate blocks. Otherwise, or if PyPulseq does
    not provide ``make_rotation``, the gradients of every shot are stored.

    If `gre_2D` is True, the sequence will be a 2D GRE sequence, and the slice
    thickness will be determined as :math:`(FOV[2] / img_size[2]) *
    (1+slice_overlap)`

    Returns
    -------
    pp.Sequence
        A Pulseq sequence object with the specified arbitrary gradient waveform.
    """
    pp = _import_pypulseq()

    acq = acq or Acquisition.default

    TR = TR / 1000.0  # convert to seconds
    TE = TE / 1000.0  # convert to seconds
    system = _acq2opts(acq)
    seq = pp.Sequence(system=system)

    if rf_pulse is None and FA is not None:
        rf_pulse = pp.make_block_pulse(flip_angle=FA, system=system, use="excitation")
    elif rf_pulse is not None and FA is not None:
        raise ValueError(
            "Cannot specify both `rf_pulse` and `FA`. Please provide only one."
        )
    elif rf_pulse is None and FA is None:
        raise ValueError("Either `rf_pulse` or `FA` must be provided.")

    if not isinstance(rf_pulse, SimpleNamespace):
        raise TypeError(
            "The `rf_pulse` parameter must be a SimpleNamespace object, "
            "as returned by `pypulseq.make_block_pulse` or `pypulseq.make_arbitrary_rf`"
        )
    if FA is None:
        # Compute the flip angle from the RF pulse
        FA = float(
            abs(np.sum(rf_pulse.signal[:-1] * (rf_pulse.t[1:] - rf_pulse.t[:-1]))) * 360
        )

    seq.set_definition("FOV", acq.fov)
    seq.set_definition("ImgSize", acq.img_size)
    seq.set_definition("TR", TR)
    seq.set_definition("TE", TE)
    seq.set_definition("FA", FA)

    rotations = None
    if isinstance(trajectory, tuple | list):
        prephase_grad, traj_grad, spoiler_grad = trajectory
    else:
        if trajectory.shape[-1] == 2:
            trajectory = np.pad(trajectory, ((0, 0), (0, 0), (0, 1)))
        if use_rotations and len(trajectory) > 1:
            rotations = _get_rotation_events(trajectory, acq)
        if rotations is not None:
            # The ADC lasts one raster longer than the readout gradients: hold the last
            # gradient during that time, to keep the ADC within the rotated block.
            last_step = trajectory[:, -1:] - trajectory[:, -2:-1]
            trajectory = np.concatenate(
                [trajectory, trajectory[:, -1:] + last_step], axis=1
            )
        traj_grad, _ = convert_trajectory_to_gradients(trajectory, acq)
        prephase_grad, spoiler_grad = get_prephasors_and_spoilers(
            trajectory,
            acq=acq,
            spoil_loc=(grad_spoil_factor, 0, 0),
            method=connect_method,
        )

    full_grads = np.concatenate([prephase_grad, traj_grad, spoiler_grad], axis=1)
    skip_start = prephase_grad.shape[1]
    skip_end = spoiler_grad.shape[1]

    traj_length = full_grads.shape[1] - skip_start - skip_end
    if rotations is None:
        traj_length += 1
    shot_duration = system.grad_raster_time * traj_length  # in seconds
    adc = pp.make_adc(
        num_samples=round(shot_duration / system.adc_raster_time),
        system=system,
        # duration=shot_duration,
        dwell=system.adc_raster_time,
        delay=0 if rotations is not None else skip_start * system.grad_raster_time,
    )

    # Add a spoiler gradient that move to twice the edge of k-space in the x direction.

    delay_before_grad = pp.make_delay(
        TE
        - pp.calc_rf_center(rf_pulse)[0]
        - rf_pulse.delay
        - TE_pos * shot_duration
        - skip_start * system.grad_raster_time
    )
    delay_end_TR = pp.make_delay(
        TR
        - pp.calc_duration(rf_pulse)
        - delay_before_grad.delay
        - full_grads.shape[1] * system.grad_raster_time
    )

    rf_phase = 0.0

    # The gradient solvers reach the hardware limits up to their own accuracy, which
    # is around 1e-4 for osqp.
    tolerance = 1 + 1e-3
    gamma = float(acq.gamma)
    max_grad = acq.gmax * gamma * tolerance  # Hz/m
    max_slew = acq.smax * gamma * tolerance  # Hz/m/s

    def make_grads(waveform, first, last):
        # Gradients are in T/m, while pypulseq expects Hz/m.
        return [
            pp.make_arbitrary_grad(
                channel=c,
                waveform=waveform[:, i] * gamma,
                first=first[i] * gamma,
                last=last[i] * gamma,
                max_grad=max_grad,
                max_slew=max_slew,
                system=system,
            )
            for i, c in enumerate("xyz")
        ]

    zeros = np.zeros(3)
    if rotations is not None:
        base_readout = make_grads(traj_grad[0], traj_grad[0, 0], traj_grad[0, -1])

    for i, grad_xyz in enumerate(full_grads):
        rf_phase = divmod(rf_phase + rf_spoiling_inc, 360.0)[1]
        rf_pulse.phase_offset = rf_phase / 180 * np.pi
        adc.phase_offset = rf_phase / 180 * np.pi
        seq.add_block(rf_pulse)  # RF pulse
        seq.add_block(delay_before_grad)  # delay to sync TE
        # The first/last points are set to 0 to avoid accumulating offsets between shots
        # https://github.com/imr-framework/pypulseq/discussions/175
        if rotations is None:
            seq.add_block(*make_grads(grad_xyz, zeros, zeros), adc)
        else:
            start, end = traj_grad[i, 0], traj_grad[i, -1]
            # Not written: raises if the rotated readout exceeds the hardware limits.
            make_grads(traj_grad[i], start, end)
            if skip_start:
                seq.add_block(*make_grads(prephase_grad[i], zeros, start))
            seq.add_block(*base_readout, adc, rotations[i])
            if skip_end:
                seq.add_block(*make_grads(spoiler_grad[i], end, zeros))
        seq.add_block(delay_end_TR)

    _check_timings(seq)
    return seq
