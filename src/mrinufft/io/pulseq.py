"""Pulseq Trajectory Reader and writers.

Reads Pulseq `.seq` files to extract k-space trajectory and other parameters. It
also provides functionality to create pulseq block and shape objects to
facilitate the integration of arbitrary k-space trajectories into Pulseq
sequences. Requires the `pypulseq` package to be installed.
"""

import logging
from collections.abc import Sequence
from copy import copy
from dataclasses import replace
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
            # pypulseq uses Hz/m and Hz/m/s, with gamma in Hz/T
            gmax=system.max_grad / system.gamma,
            smax=system.max_slew / system.gamma,
        ),
        gamma=system.gamma,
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


def _to_raster(duration: float, system: "pp.Opts") -> float:
    """Round a duration up to the block raster, ignoring floating point errors."""
    raster = system.block_duration_raster
    return float(np.ceil(np.round(duration / raster, 4)) * raster)


def _prepare_trajectory(
    trajectory: NDArray | tuple[NDArray, NDArray, NDArray],
    acq: Acquisition,
    slice_thickness: float | None,
) -> tuple[NDArray | tuple[NDArray, NDArray, NDArray], Acquisition, float | None]:
    """Get a 3D trajectory (or gradients), and the slice thickness for 2D ones.

    3D trajectories are excited without slice selection by default, and 2D ones with
    slices as thick as the voxels.
    """
    if isinstance(trajectory, tuple | list):
        ndim = trajectory[1].shape[-1]
    else:
        ndim = trajectory.shape[-1]
    if ndim not in (2, 3):
        raise ValueError(f"The trajectory should be in 2D or 3D, got {ndim}D.")
    if ndim == 2:
        if slice_thickness is None:
            if len(acq.fov) == 2:
                raise ValueError(
                    "`slice_thickness` is required for 2D trajectories when the "
                    "field of view of `acq` is in 2D."
                )
            slice_thickness = acq.res[2]
        padding = ((0, 0), (0, 0), (0, 1))
        if isinstance(trajectory, tuple | list):
            prephaser, readout, spoiler = trajectory
            trajectory = (
                np.pad(prephaser, padding),
                np.pad(readout, padding),
                np.pad(spoiler, padding),
            )
        else:
            trajectory = np.pad(trajectory, padding)
    if len(acq.fov) == 2:
        if slice_thickness is None:
            raise ValueError("3D trajectories require a 3D field of view in `acq`.")
        acq = replace(
            acq,
            fov=(*acq.fov, slice_thickness),
            img_size=(*acq.img_size, 1),
        )
    return trajectory, acq, slice_thickness


class _Excitation:
    """Excitation pulse, optionally slice-selective, with RF spoiling."""

    def __init__(
        self,
        FA: float | None,
        rf_pulse: SimpleNamespace | tuple[SimpleNamespace, ...] | None,
        rf_duration: float,
        rf_spoiling_inc: float,
        slice_thickness: float | None,
        system: "pp.Opts",
    ):
        pp = _import_pypulseq()
        if rf_pulse is not None and FA is not None:
            raise ValueError(
                "Cannot specify both `rf_pulse` and `FA`. Please provide only one."
            )
        self.gz = self.gz_rephaser = None
        if rf_pulse is None:
            if FA is None:
                raise ValueError("Either `rf_pulse` or `FA` must be provided.")
            kwargs: dict[str, Any] = dict(
                flip_angle=np.deg2rad(FA),
                duration=rf_duration,
                system=system,
                use="excitation",
            )
            if slice_thickness is None:
                rf_pulse = pp.make_block_pulse(**kwargs)
            else:
                rf_pulse = pp.make_sinc_pulse(
                    **kwargs,
                    slice_thickness=slice_thickness,
                    apodization=0.5,
                    return_gz=True,
                )
        if isinstance(rf_pulse, tuple | list):
            rf_pulse, self.gz, self.gz_rephaser = rf_pulse
        if not isinstance(rf_pulse, SimpleNamespace):
            raise TypeError(
                "The `rf_pulse` parameter must be a SimpleNamespace object, or a tuple "
                "with the slice selection and rephasing gradients, as returned "
                "by `pypulseq.make_block_pulse` or `pypulseq.make_sinc_pulse`."
            )
        if FA is None:
            # Compute the flip angle from the RF pulse
            FA = float(abs(np.sum(rf_pulse.signal[:-1] * np.diff(rf_pulse.t))) * 360)
        self.FA = FA
        self.rf = copy(rf_pulse)  # the phase and frequency are modified
        self.rf_spoiling_inc = rf_spoiling_inc
        self.phase = self._phase_inc = 0.0

        events = [self.rf] if self.gz is None else [self.rf, self.gz]
        self.duration = _to_raster(pp.calc_duration(*events), system)
        self.center = self.rf.delay + pp.calc_rf_center(self.rf)[0]
        self._block = [*events, pp.make_delay(self.duration)]
        self.rephaser_duration = 0.0
        if self.gz_rephaser is not None:
            self.rephaser_duration = _to_raster(
                pp.calc_duration(self.gz_rephaser), system
            )
        self._phase_offset = rf_pulse.phase_offset
        self._freq_offset = rf_pulse.freq_offset

    def add_to(self, seq: "pp.Sequence", slice_position: float) -> None:
        """Add the pulse and its rephaser."""
        pp = _import_pypulseq()
        shift = 0.0 if self.gz is None else self.gz.amplitude * slice_position
        self.rf.freq_offset = self._freq_offset + shift
        # The phase accumulated by the frequency shift is null at the pulse center
        phase = (
            self._phase_offset
            + np.deg2rad(self.phase)
            - 2 * np.pi * shift * pp.calc_rf_center(self.rf)[0]
        )
        self.rf.phase_offset = phase % (2 * np.pi)
        seq.add_block(*self._block)
        if self.gz_rephaser is not None:
            seq.add_block(self.gz_rephaser, pp.make_delay(self.rephaser_duration))

    def update_phase(self) -> None:
        """Increase the phase quadratically, as required by RF spoiling."""
        self._phase_inc = (self._phase_inc + self.rf_spoiling_inc) % 360
        self.phase = (self.phase + self._phase_inc) % 360


class _Readout:
    """Prephaser, readout and spoiler gradients of each shot, with the ADC."""

    def __init__(
        self,
        trajectory: NDArray | tuple[NDArray, NDArray, NDArray],
        acq: Acquisition,
        system: "pp.Opts",
        grad_spoil_factor: float,
        connect_method: GradientSolver,
        use_rotations: bool,
    ):
        pp = _import_pypulseq()
        self.acq, self.system = acq, system
        self.rotations = None
        if isinstance(trajectory, tuple | list):
            prephase_grad, traj_grad, spoiler_grad = trajectory
        else:
            if use_rotations and len(trajectory) > 1:
                self.rotations = _get_rotation_events(trajectory, acq)
            if self.rotations is not None:
                # The ADC lasts one raster longer than the readout gradients: hold the
                # last gradient during that time, to keep the ADC within the
                # rotated block.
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
        self.grads = (prephase_grad, traj_grad, spoiler_grad)
        self.n_shots = len(traj_grad)

        raster = system.grad_raster_time
        adc_length = traj_grad.shape[1] + (self.rotations is None)
        self.adc_duration = raster * adc_length
        self.adc_start = raster * prephase_grad.shape[1]
        self.duration = raster * sum(grad.shape[1] for grad in self.grads)
        self.adc = pp.make_adc(
            num_samples=round(self.adc_duration / system.adc_raster_time),
            system=system,
            dwell=system.adc_raster_time,
            delay=0 if self.rotations is not None else self.adc_start,
        )
        if self.rotations is not None:
            self.base_readout = self._make_grads(
                traj_grad[0], traj_grad[0, 0], traj_grad[0, -1]
            )

    def _make_grads(self, waveform, first, last) -> list[SimpleNamespace]:
        pp = _import_pypulseq()
        acq, gamma = self.acq, float(self.acq.gamma)
        # The gradient solvers reach the hardware limits up to their own accuracy, which
        # is around 1e-4 for osqp.
        tolerance = 1 + 1e-3
        # Gradients are in T/m, while pypulseq expects Hz/m.
        return [
            pp.make_arbitrary_grad(
                channel=c,
                waveform=waveform[:, i] * gamma,
                first=first[i] * gamma,
                last=last[i] * gamma,
                max_grad=acq.gmax * gamma * tolerance,  # Hz/m
                max_slew=acq.smax * gamma * tolerance,  # Hz/m/s
                system=self.system,
            )
            for i, c in enumerate("xyz")
        ]

    def add_to(self, seq: "pp.Sequence", shot: int, phase: float) -> None:
        """Add the gradients and ADC of a shot, with the receiver phase in degrees."""
        self.adc.phase_offset = np.deg2rad(phase)
        prephaser, readout, spoiler = (grad[shot] for grad in self.grads)
        zeros = np.zeros(3)
        # The first/last points are set to 0 to avoid accumulating offsets between shots
        # https://github.com/imr-framework/pypulseq/discussions/175
        if self.rotations is None:
            waveform = np.concatenate([prephaser, readout, spoiler])
            seq.add_block(*self._make_grads(waveform, zeros, zeros), self.adc)
            return
        start, end = readout[0], readout[-1]
        # Not written: raises if the rotated readout exceeds the hardware limits.
        self._make_grads(readout, start, end)
        if len(prephaser):
            seq.add_block(*self._make_grads(prephaser, zeros, start))
        seq.add_block(*self.base_readout, self.adc, self.rotations[shot])
        if len(spoiler):
            seq.add_block(*self._make_grads(spoiler, end, zeros))


def _make_delays(
    delays: dict[str, tuple[float, dict[str, int]]],
    timings: dict[str, float],
    system: "pp.Opts",
    soft_delays: bool,
) -> dict[str, list[SimpleNamespace]]:
    """Create the delays of a sequence, adjustable on the scanner if possible.

    A Pulseq soft delay depends on a single timing, through
    ``duration = timing / factor + offset`` where the factor is written as an integer
    and the offset in us. But a delay often depends on several timings: e.g. the delay
    at the end of a TR gets shorter when TE increases. Such a delay is split into
    consecutive blocks, one per unit of each timing with a factor of 1 or -1,
    such that changing one timing preserves all the others.

    Parameters
    ----------
    delays : dict[str, tuple[float, dict[str, int]]]
        Duration in s of each delay for the default ``timings``, and how many times
        it increases with each timing, by decreasing priority.
    timings : dict[str, float]
        Default value in s of each timing.
    system : pp.Opts
        System limits.
    soft_delays : bool
        Whether to create soft delays or fixed ones.

    Returns
    -------
    dict[str, list[SimpleNamespace]]
        Events of each delay, to add in consecutive blocks.
    """
    pp = _import_pypulseq()
    raster = system.block_duration_raster
    lengths = {}
    for name, (duration, _) in delays.items():
        lengths[name] = round(duration / raster)
        if lengths[name] < 0:
            raise ValueError(
                f"The sequence does not fit in its timings: the {name} delay would "
                f"last {duration * 1e3:.3f} ms. Increase "
                f"{name.split()[0]} by at least {-duration * 1e3:.3f} ms, "
                "or reduce the timings it contains."
            )

    # A timing is adjustable only if every delay depending on it has enough room.
    adjustable = set(timings) if soft_delays else set()
    enough_room = False
    while not enough_room:
        enough_room = True
        for name, (_, terms) in delays.items():
            active = [hint for hint in terms if terms[hint] and hint in adjustable]
            if lengths[name] < sum(abs(terms[hint]) for hint in active):
                adjustable.discard(active[-1])
                enough_room = False
    if soft_delays and (fixed := [hint for hint in timings if hint not in adjustable]):
        logger.warning(
            "No room for the soft delays of %s: it cannot be adjusted on the scanner.",
            ", ".join(fixed),
        )

    events = {}
    for name, (_, terms) in delays.items():
        active = [hint for hint in terms if terms[hint] and hint in adjustable]
        if not active:
            events[name] = []
            if lengths[name]:
                events[name].append(pp.make_delay(lengths[name] * raster))
            continue
        # Share the duration between the timings, the first one getting the remainder
        share = lengths[name] // len(active)
        blocks = {hint: max(1, share // abs(terms[hint])) for hint in active}
        others = sum(blocks[hint] * abs(terms[hint]) for hint in active[1:])
        first = active[0]
        remainder = lengths[name] - others - blocks[first] * abs(terms[first])
        events[name] = [pp.make_delay(remainder * raster)] if remainder else []
        if abs(terms[first]) == 1:
            blocks[first] += remainder
            events[name] = []
        for hint in active:
            factor = int(np.sign(terms[hint]))
            duration = blocks[hint] * raster
            soft_delay = pp.make_soft_delay(
                hint,
                factor=factor,
                offset=round((duration - timings[hint] / factor) * 1e6) * 1e-6,
                default_duration=duration,
            )
            events[name] += [soft_delay] * abs(terms[hint])
    return events


def _add_delay(seq: "pp.Sequence", events: list[SimpleNamespace]) -> None:
    for event in events:
        seq.add_block(event)


def _ms_to_s(**timings: float) -> dict[str, float]:
    """Convert timings from ms to s, rounded to 1 us as in Pulseq files."""
    return {name: round(value * 1e3) * 1e-6 for name, value in timings.items()}


def _create_sequence(
    acq: Acquisition, system: "pp.Opts", name: str, **definitions: Any
) -> "pp.Sequence":
    pp = _import_pypulseq()
    seq = pp.Sequence(system=system)
    seq.set_definition("Name", name)
    seq.set_definition("FOV", acq.fov)
    seq.set_definition("ImgSize", acq.img_size)
    for key, value in definitions.items():
        seq.set_definition(key, value)
    return seq


def pulseq_gre(
    trajectory: NDArray | tuple[NDArray, NDArray, NDArray],
    TR: float,
    TE: float,
    TE_pos: float = 0.5,
    FA: float | None = None,
    rf_pulse: SimpleNamespace | tuple[SimpleNamespace, ...] | None = None,
    rf_spoiling_inc: float = 0.0,
    grad_spoil_factor: float = 2.0,
    acq: Acquisition | None = None,
    connect_method: GradientSolver = "auto",
    use_rotations: bool = True,
    rf_duration: float = 4.0,
    slice_thickness: float | None = None,
    slice_positions: Sequence[float] = (0.0,),
    soft_delays: bool = True,
):
    """Create a Pulseq 2D or 3D GRE sequence for arbitrary trajectories.

    Parameters
    ----------
    trajectory : np.ndarray
        The k-space trajectory as a numpy array of shape (n_shots, n_samples, 2 or 3),
        where the last dimension corresponds to the x, y, and z coordinates in k-space.
        The prephaser, readout and spoiler gradients in T/m can also be provided
        as a tuple of three arrays.
    TR: float
        The repetition time in milliseconds (ms).
    TE: float
        The echo time in milliseconds (ms).
    TE_pos: float, optional
        The relative (0-1) position of the echo time within each kspace_shot.
    FA: float, optional, incompatible with `rf_pulse`
        The flip angle in degrees (°).
    rf_pulse: SimpleNamespace or tuple, optional, incompatible with `FA`
        A custom radio-frequency pulse object. If not provided, a pulse with the
        specified flip angle and duration will be created: a sinc pulse if it is
        slice-selective, or a block pulse otherwise. Custom slice-selective pulses are
        given as a tuple ``(rf, gz, gz_rephaser)``. See `pypulseq.make_block_pulse`,
        `pypulseq.make_sinc_pulse` or `pypulseq.make_arbitrary_rf` for more details.
    rf_spoiling_inc: float, optional
        The increment in degrees of the RF phase increment, for RF spoiling, e.g. 117.
        Default is 0.0, which means no spoiling.
    grad_spoil_factor: float, optional
        How much the spoiler gradient moves to the edge of k-space. Default is 2.0.
    acq : Acquisition, optional
        The acquisition parameters. Default is `Acquisition.default`.
    connect_method : str, optional
        The method used to create the prephasers and spoilers, see
        `mrinufft.trajectories.gradients.get_prephasors_and_spoilers`.
    use_rotations: bool, optional
        Write the readout only once, along with one rotation per shot, when all the
        shots are rotations of the first one. It makes the sequence file smaller, but
        requires a PyPulseq version providing ``make_rotation``, and a scanner
        interpreter supporting the Pulseq rotation extension. Default is True.
    rf_duration: float, optional
        The duration of the RF pulse in milliseconds (ms), unused with `rf_pulse`.
        Default is 4 ms.
    slice_thickness: float, optional
        The thickness of the slice, or slab in 3D, in meters (m). By default, 2D
        trajectories excite slices as thick as the voxels, and 3D ones do not use any
        slice selection. Unused with `rf_pulse`.
    slice_positions: sequence of float, optional
        The positions of the slices along z in meters (m), acquired one after the
        other. Requires a slice-selective pulse. Default is a single centered slice.
    soft_delays: bool, optional
        Whether TE and TR can be changed directly on the scanner, without creating the
        sequence again, through the Pulseq soft delays named "TE" and "TR". It requires
        a scanner interpreter supporting Pulseq 1.5. Default is True.

    Notes
    -----
    The  Sequence cycle can be summarized as follows:

    1. RF pulse, and slice rephasing if it is slice-selective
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

    TE and TR are adjustable independently: the last delay compensates for the changes
    of TE. Half of it is reserved to increase TE, and the other half to decrease TR.
    They can also be changed in Python, in seconds, with
    ``seq.apply_soft_delay(TE=5e-3)``. A timing leaving no room for its delay,
    such as the minimal TE, is not adjustable and triggers a warning.

    Returns
    -------
    pp.Sequence
        A Pulseq sequence object with the specified arbitrary gradient waveform.

    See Also
    --------
    pulseq_mprage : Magnetization-prepared version of this sequence.
    """
    trajectory, acq, slice_thickness = _prepare_trajectory(
        trajectory, acq or Acquisition.default, slice_thickness
    )
    system = _acq2opts(acq)
    excitation = _Excitation(
        FA, rf_pulse, rf_duration * 1e-3, rf_spoiling_inc, slice_thickness, system
    )
    _check_slices(slice_positions, excitation)
    readout = _Readout(
        trajectory, acq, system, grad_spoil_factor, connect_method, use_rotations
    )
    timings = _ms_to_s(TE=TE, TR=TR)
    delays = _make_delays(
        _get_gre_delays(excitation, readout, timings, TE_pos, "TR"),
        timings,
        system,
        soft_delays,
    )

    seq = _create_sequence(acq, system, "gre", **timings, FA=excitation.FA)
    for position in slice_positions:
        for shot in range(readout.n_shots):
            _add_gre_shot(seq, excitation, readout, delays, shot, position, "TR")
    _check_timings(seq)
    return seq


def _check_slices(slice_positions: Sequence[float], excitation: _Excitation) -> None:
    if len(slice_positions) == 0:
        raise ValueError("`slice_positions` should contain at least one position.")
    if excitation.gz is None and np.any(np.asarray(slice_positions) != 0):
        raise ValueError(
            "`slice_positions` requires a slice-selective pulse: provide "
            "`slice_thickness`, or the gradients of `rf_pulse`."
        )


def _get_gre_delays(
    excitation: _Excitation,
    readout: _Readout,
    timings: dict[str, float],
    TE_pos: float,
    repetition: str,
) -> dict[str, tuple[float, dict[str, int]]]:
    """Get the delays to reach TE, then the end of the ``repetition`` timing."""
    te_delay = (
        timings["TE"]
        - (excitation.duration - excitation.center)
        - excitation.rephaser_duration
        - readout.adc_start
        - TE_pos * readout.adc_duration
    )
    raster = readout.system.block_duration_raster
    end_delay = (
        timings[repetition]
        - excitation.duration
        - excitation.rephaser_duration
        - round(te_delay / raster) * raster
        - readout.duration
    )
    return {
        "TE": (te_delay, {"TE": 1}),
        repetition: (end_delay, {repetition: 1, "TE": -1}),
    }


def _add_gre_shot(
    seq: "pp.Sequence",
    excitation: _Excitation,
    readout: _Readout,
    delays: dict[str, list[SimpleNamespace]],
    shot: int,
    slice_position: float,
    repetition: str,
) -> None:
    excitation.add_to(seq, slice_position)
    _add_delay(seq, delays["TE"])
    readout.add_to(seq, shot, excitation.phase)
    _add_delay(seq, delays[repetition])
    excitation.update_phase()


def pulseq_mprage(
    trajectory: NDArray | tuple[NDArray, NDArray, NDArray],
    TR: float,
    TI: float,
    TE: float,
    ESP: float,
    shots_per_inversion: int,
    TE_pos: float = 0.5,
    TI_pos: float = 0.5,
    FA: float | None = None,
    rf_pulse: SimpleNamespace | tuple[SimpleNamespace, ...] | None = None,
    inversion_pulse: SimpleNamespace | None = None,
    rf_spoiling_inc: float = 117.0,
    grad_spoil_factor: float = 2.0,
    inversion_spoil_cycles: float = 4.0,
    acq: Acquisition | None = None,
    connect_method: GradientSolver = "auto",
    use_rotations: bool = True,
    rf_duration: float = 2.0,
    slice_thickness: float | None = None,
    slice_positions: Sequence[float] = (0.0,),
    soft_delays: bool = True,
):
    """Create a Pulseq 2D or 3D MPRAGE sequence for arbitrary trajectories.

    The magnetization is inverted, then sampled by a train of spoiled gradient echoes
    acquiring ``shots_per_inversion`` shots of the trajectory. This is repeated
    until all the shots are acquired.

    Parameters
    ----------
    trajectory : np.ndarray
        The k-space trajectory as a numpy array of shape (n_shots, n_samples, 2 or 3),
        where the last dimension corresponds to the x, y, and z coordinates in k-space.
        The shots are acquired in this order: consecutive ones share the same inversion.
        The prephaser, readout and spoiler gradients in T/m can also be provided
        as a tuple of three arrays.
    TR: float
        The time between two inversions in milliseconds (ms).
    TI: float
        The inversion time in milliseconds (ms), from the center of the inversion pulse
        to the center of the excitation pulse selected by `TI_pos`.
    TE: float
        The echo time in milliseconds (ms).
    ESP: float
        The echo spacing in milliseconds (ms), between two excitations of a train.
        It is rounded to the block raster of 10 us.
    shots_per_inversion: int
        The number of shots acquired after each inversion. The last train is shorter if
        it does not divide the number of shots.
    TE_pos: float, optional
        The relative (0-1) position of the echo time within each kspace_shot.
    TI_pos: float, optional
        The relative (0-1) position within the train of the shot acquired at TI, e.g.
        0 when the center of k-space is acquired first. Default is 0.5.
    FA: float, optional, incompatible with `rf_pulse`
        The flip angle of the excitations in degrees (°).
    rf_pulse: SimpleNamespace or tuple, optional, incompatible with `FA`
        A custom excitation pulse, see `pulseq_gre`.
    inversion_pulse: SimpleNamespace, optional
        A custom inversion pulse, see `pypulseq.make_adiabatic_pulse`. Default is a
        non-selective hyperbolic secant adiabatic pulse of 10 ms.
    rf_spoiling_inc: float, optional
        The increment in degrees of the RF phase increment, for RF spoiling.
        Default is 117.
    grad_spoil_factor: float, optional
        How much the spoiler gradient moves to the edge of k-space. Default is 2.0.
    inversion_spoil_cycles: float, optional
        The number of phase cycles per voxel created along z by the spoiler following
        the inversion. Default is 4.
    acq : Acquisition, optional
        The acquisition parameters. Default is `Acquisition.default`.
    connect_method : str, optional
        The method used to create the prephasers and spoilers, see
        `mrinufft.trajectories.gradients.get_prephasors_and_spoilers`.
    use_rotations: bool, optional
        Write the readout only once if possible, see `pulseq_gre`. Default is True.
    rf_duration: float, optional
        The duration of the excitation in milliseconds (ms), unused with `rf_pulse`.
        Default is 2 ms.
    slice_thickness: float, optional
        The thickness of the slice, or slab in 3D, in meters (m). By default, 2D
        trajectories excite slices as thick as the voxels, and 3D ones do not use any
        slice selection. Unused with `rf_pulse`.
    slice_positions: sequence of float, optional
        The positions of the slices along z in meters (m), acquired one after the
        other. Requires a slice-selective pulse. Default is a single centered slice.
    soft_delays: bool, optional
        Whether TR, TI, TE and ESP can be changed directly on the scanner, without
        creating the sequence again, through the Pulseq soft delays of the same names.
        It requires a scanner interpreter supporting Pulseq 1.5. Default is True.

    Returns
    -------
    pp.Sequence
        The Pulseq sequence object.

    Notes
    -----
    The sequence cycle can be summarized as follows:

    1. Inversion pulse and spoiler
    2. Delay to sync TI
    3. Train of ``shots_per_inversion`` gradient echoes, each lasting ESP, with the same
       cycle as in `pulseq_gre`
    4. Delay to sync the next TR

    The four timings are adjustable independently: changing one of them on the scanner
    preserves the others. The room for these changes is taken from the delays, which are
    shared equally between the timings they compensate. A timing leaving no room for its
    delay, such as the minimal ESP, is not adjustable and triggers a warning.
    They can also be changed in Python, in seconds, with
    ``seq.apply_soft_delay(TI=0.9)``.

    See Also
    --------
    pulseq_gre : Version of this sequence without inversion.
    """
    pp = _import_pypulseq()
    if int(shots_per_inversion) != shots_per_inversion or shots_per_inversion < 1:
        raise ValueError(
            "`shots_per_inversion` should be a positive integer, got "
            f"{shots_per_inversion}."
        )
    shots_per_inversion = int(shots_per_inversion)
    if not 0 <= TI_pos <= 1:
        raise ValueError(f"`TI_pos` should be between 0 and 1, got {TI_pos}.")
    trajectory, acq, slice_thickness = _prepare_trajectory(
        trajectory, acq or Acquisition.default, slice_thickness
    )
    system = _acq2opts(acq)
    raster = system.block_duration_raster
    excitation = _Excitation(
        FA, rf_pulse, rf_duration * 1e-3, rf_spoiling_inc, slice_thickness, system
    )
    _check_slices(slice_positions, excitation)
    readout = _Readout(
        trajectory, acq, system, grad_spoil_factor, connect_method, use_rotations
    )

    if inversion_pulse is None:
        inversion_pulse = pp.make_adiabatic_pulse("hypsec", system=system)
    inversion_duration = _to_raster(pp.calc_duration(inversion_pulse), system)
    inversion_center = inversion_pulse.delay + pp.calc_rf_center(inversion_pulse)[0]
    preparation = [[inversion_pulse, pp.make_delay(inversion_duration)]]
    preparation_duration = inversion_duration
    if inversion_spoil_cycles:
        spoiler = pp.make_trapezoid(
            "z",
            area=inversion_spoil_cycles / (slice_thickness or acq.res[2]),
            system=system,
        )
        spoiler_duration = _to_raster(pp.calc_duration(spoiler), system)
        preparation.append([spoiler, pp.make_delay(spoiler_duration)])
        preparation_duration += spoiler_duration

    timings = _ms_to_s(TE=TE, ESP=ESP, TI=TI, TR=TR)
    # Errors on ESP would be accumulated along the train
    timings["ESP"] = round(timings["ESP"] / raster) * raster
    delays = _get_gre_delays(excitation, readout, timings, TE_pos, "ESP")

    shot_at_ti = round(TI_pos * (shots_per_inversion - 1))
    ti_delay = (
        timings["TI"]
        - (preparation_duration - inversion_center)
        - shot_at_ti * timings["ESP"]
        - excitation.center
    )
    delays["TI"] = (ti_delay, {"TI": 1, "ESP": -shot_at_ti})
    trains = [
        range(start, min(start + shots_per_inversion, readout.n_shots))
        for start in range(0, readout.n_shots, shots_per_inversion)
    ]
    for length in {len(train) for train in trains}:
        tr_delay = (
            timings["TR"]
            - preparation_duration
            - round(ti_delay / raster) * raster
            - length * timings["ESP"]
        )
        terms = {"TR": 1, "TI": -1, "ESP": shot_at_ti - length}
        delays[f"TR ({length} shots)"] = (tr_delay, terms)
    events = _make_delays(delays, timings, system, soft_delays)

    seq = _create_sequence(
        acq,
        system,
        "mprage",
        **timings,
        FA=excitation.FA,
        ShotsPerInversion=shots_per_inversion,
    )
    for position in slice_positions:
        for train in trains:
            for blocks in preparation:
                seq.add_block(*blocks)
            _add_delay(seq, events["TI"])
            for shot in train:
                _add_gre_shot(seq, excitation, readout, events, shot, position, "ESP")
            _add_delay(seq, events[f"TR ({len(train)} shots)"])
    _check_timings(seq)
    return seq
