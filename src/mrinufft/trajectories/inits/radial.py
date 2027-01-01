"""2D and 3D radial trajectory initializations."""

import numpy as np
import numpy.linalg as nl
from numpy.typing import NDArray

from mrinufft.trajectories.maths.fibonacci import EIGENVECTOR_2D_FIBONACCI
from mrinufft.trajectories.maths.rotations import R2D
from mrinufft.trajectories.utils import KMAX, initialize_tilt


def initialize_2D_radial(
    Nc: int, Ns: int, tilt: str | float = "uniform", in_out: bool = False
) -> NDArray:
    """Initialize a 2D radial trajectory.

    Parameters
    ----------
    Nc : int
        Number of shots
    Ns : int
        Number of samples per shot
    tilt : str | float, optional
        Tilt of the shots, by default "uniform"
    in_out : bool, optional
        Whether to start from the center or not, by default False

    Returns
    -------
    NDArray
        2D radial trajectory
    """
    # Initialize a first shot
    segment = np.linspace(-1 if (in_out) else 0, 1, Ns)
    radius = KMAX * segment
    trajectory = np.zeros((Nc, Ns, 2))
    trajectory[0, :, 0] = radius

    # Rotate the first shot Nc times
    rotation = R2D(initialize_tilt(tilt, Nc) / (1 + in_out)).T
    for i in range(1, Nc):
        trajectory[i] = trajectory[i - 1] @ rotation
    return trajectory


def initialize_3D_phyllotaxis_radial(
    Nc: int, Ns: int, nb_interleaves: int = 1, in_out: bool = False
) -> NDArray:
    """Initialize 3D radial trajectories with phyllotactic structure.

    The radial shots are oriented according to a Fibonacci sphere
    lattice, supposed to reproduce the phyllotaxis found in nature
    through flowers, etc. It ensures an almost uniform distribution.

    This function reproduces the proposition from [Pic+11]_, but the name
    "spiral phyllotaxis" was changed to avoid confusion with
    actual spirals.

    Parameters
    ----------
    Nc : int
        Number of shots
    Ns : int
        Number of samples per shot
    nb_interleaves : int, optional
        Number of implicit interleaves defining the shots order
        for a more uniform k-space distribution over time. When the
        number of interleaves belong to the Fibonacci sequence, the
        shots from one interleave are structured into a continuous
        spiral over the surface the k-space sphere, by default 1
    in_out : bool, optional
        Whether the curves are going in-and-out or start from the center,
        by default False

    Returns
    -------
    NDArray
        3D phyllotaxis radial trajectory

    References
    ----------
    .. [Pic+11] Piccini, Davide, Arne Littmann,
       Sonia Nielles-Vallespin, and Michael O. Zenge.
       "Spiral phyllotaxis: the natural way to construct
       a 3D radial trajectory in MRI."
       Magnetic resonance in medicine 66, no. 4 (2011): 1049-1056.
    """
    from mrinufft.trajectories.inits.cones import initialize_3D_cones

    trajectory = initialize_3D_cones(Nc, Ns, tilt="golden", width=0, in_out=in_out)
    trajectory = trajectory.reshape((-1, nb_interleaves, Ns, 3))
    trajectory = np.swapaxes(trajectory, 0, 1)
    trajectory = trajectory.reshape((Nc, Ns, 3))
    return trajectory


def initialize_3D_golden_means_radial(
    Nc: int, Ns: int, in_out: bool = False
) -> NDArray:
    """Initialize 3D radial trajectories with golden means-based structure.

    The radial shots are oriented using multidimensional golden means,
    which are derived from modified Fibonacci sequences by an eigenvalue
    approach, to provide a temporally stable acquisition with widely
    spread shots at all time.

    This function reproduces the proposition from [Cha+09]_, with
    in addition the option to switch between center-out
    and in-out radial shots.

    Parameters
    ----------
    Nc : int
        Number of shots
    Ns : int
        Number of samples per shot
    in_out : bool, optional
        Whether the curves are going in-and-out or start from the center,
        by default False

    Returns
    -------
    NDArray
        3D golden means radial trajectory

    References
    ----------
    .. [Cha+09] Chan, Rachel W., Elizabeth A. Ramsay,
       Charles H. Cunningham, and Donald B. Plewes.
       "Temporal stability of adaptive 3D radial MRI
       using multidimensional golden means."
       Magnetic Resonance in Medicine 61, no. 2 (2009): 354-363.
    """
    m1 = (EIGENVECTOR_2D_FIBONACCI[0] * np.arange(Nc)) % 1
    m2 = (EIGENVECTOR_2D_FIBONACCI[1] * np.arange(Nc)) % 1

    polar_angle = np.arccos(m1).reshape((-1, 1))
    azimuthal_angle = (2 * np.pi * m2).reshape((-1, 1))

    radius = np.linspace(-1 * in_out, 1, Ns).reshape((1, -1))
    sign = 1 if in_out else (-1) ** np.arange(Nc).reshape((-1, 1))

    trajectory = np.zeros((Nc, Ns, 3))
    trajectory[..., 0] = radius * np.sin(polar_angle) * np.cos(azimuthal_angle)
    trajectory[..., 1] = radius * np.sin(polar_angle) * np.sin(azimuthal_angle)
    trajectory[..., 2] = radius * np.cos(polar_angle) * sign

    return KMAX * trajectory


def initialize_3D_wong_radial(
    Nc: int, Ns: int, nb_interleaves: int = 1, in_out: bool = False
) -> NDArray:
    """Initialize 3D radial trajectories with a spiral structure.

    The radial shots are oriented according to an archimedean spiral
    over a sphere surface, for each interleave.

    This function reproduces the proposition from [WR94]_, with
    in addition the option to switch between center-out
    and in-out radial shots.

    Parameters
    ----------
    Nc : int
        Number of shots
    Ns : int
        Number of samples per shot
    nb_interleaves : int, optional
        Number of implicit interleaves defining the shots order
        for a more structured k-space distribution over time,
        by default 1
    in_out : bool, optional
        Whether the curves are going in-and-out or start from the center,
        by default False

    Returns
    -------
    NDArray
        3D Wong radial trajectory

    References
    ----------
    .. [WR94] Wong, Sam TS, and Mark S. Roos.
       "A strategy for sampling on a sphere applied
       to 3D selective RF pulse design."
       Magnetic Resonance in Medicine 32, no. 6 (1994): 778-784.
    """
    N = Nc // nb_interleaves
    M = nb_interleaves

    points = np.zeros((M, N, 3))
    points[..., 2] = (
        (2 - in_out) * np.arange(1, N + 1) - (1 - in_out) * N - 1
    ).reshape((1, -1)) / N

    planar_radius = np.sqrt(1 - points[..., 2] ** 2)
    azimuthal_angle = np.sqrt(N * np.pi / M) * np.arcsin(points[..., 2])
    azimuthal_angle += 2 * np.pi * np.arange(1, M + 1).reshape((-1, 1)) / M

    points[..., 0] = planar_radius * np.cos(azimuthal_angle)
    points[..., 1] = planar_radius * np.sin(azimuthal_angle)
    points = points.reshape((Nc, 3))

    trajectory = np.linspace(-points * in_out, points, Ns)
    trajectory = np.swapaxes(trajectory, 0, 1)
    trajectory = KMAX * trajectory / np.max(nl.norm(trajectory, axis=-1))
    return trajectory


def initialize_3D_park_radial(
    Nc: int, Ns: int, nb_interleaves: int = 1, in_out: bool = False
) -> NDArray:
    """Initialize 3D radial trajectories with a spiral structure.

    The radial shots are oriented according to an archimedean spiral
    over a sphere surface, shared uniformly between all interleaves.

    This function reproduces the proposition from [Par+16]_,
    itself based on the work from [WR94]_, with
    in addition the option to switch between center-out
    and in-out radial shots.

    Parameters
    ----------
    Nc : int
        Number of shots
    Ns : int
        Number of samples per shot
    nb_interleaves : int, optional
        Number of implicit interleaves defining the shots order
        for a more structured k-space distribution over time,
        by default 1
    in_out : bool, optional
        Whether the curves are going in-and-out or start from the center,
        by default False

    Returns
    -------
    NDArray
        3D Park radial trajectory

    References
    ----------
    .. [Par+16] Park, Jinil, Taehoon Shin, Soon Ho Yoon,
       Jin Mo Goo, and Jang-Yeon Park.
       "A radial sampling strategy for uniform k-space coverage
       with retrospective respiratory gating
       in 3D ultrashort-echo-time lung imaging."
       NMR in Biomedicine 29, no. 5 (2016): 576-587.
    """
    trajectory = initialize_3D_wong_radial(Nc, Ns, nb_interleaves=1, in_out=in_out)
    trajectory = trajectory.reshape((-1, nb_interleaves, Ns, 3))
    trajectory = np.swapaxes(trajectory, 0, 1)
    trajectory = trajectory.reshape((Nc, Ns, 3))
    return trajectory


def _golden_permutation(n: int, step: float, start: float = 0) -> NDArray:
    """Order ``n`` indices by golden steps while avoiding repetitions.

    At each iteration, the floating position is moved by ``step`` and
    rounded down to an index modulo ``n``. When the index was already
    selected, the closest free index is searched by alternating
    around it (+1, -1, +2, -2, etc.). The floating position is then
    shifted by the last hop of that search only (e.g. +3 when going from
    -1 to +2), and not by the distance to the chosen index, as in
    the AZTEK reference implementation.

    Parameters
    ----------
    n : int
        Number of indices to order.
    step : float
        Step between consecutive floating positions.
    start : float, optional
        Initial floating position, by default 0.

    Returns
    -------
    NDArray
        Permutation of ``range(n)``.
    """
    order = np.zeros(n, dtype=int)
    selected = np.zeros(n, dtype=bool)
    position = start
    for i in range(n):
        position += step
        index = int(np.floor(position)) % n
        counter, increment = 0, 0
        while selected[index]:
            counter += 1
            increment = counter if (counter % 2) else -counter
            index = (index + increment) % n
        position += increment
        if position < 0:
            position += n
        order[i] = index
        selected[index] = True
    return order


def _initialize_aztek_directions(
    Nc: int, twist: float, shuffle: float, speed: int, in_out: bool = False
) -> NDArray:
    """Initialize the AZTEK spoke directions over the unit sphere.

    See `initialize_3D_aztek_radial` for the description of the arguments.

    Returns
    -------
    NDArray
        Unit vectors with shape (Nc, 3), in acquisition order.
    """
    golden_ratio_inv = 2 / (1 + np.sqrt(5))

    # Number of arcs along the azimuthal angle, adjusted such that
    # accumulating golden steps over all arcs is close to an integer.
    # The number of arcs is even for center-out shots, and odd for in-out
    # shots such that the arcs of the -k ends are midway between the +k ones
    N_phi = np.sqrt(2 * Nc) if in_out else 2 * np.sqrt(Nc)
    N_phi = int(np.ceil(N_phi / (1 + twist)))
    N_shift = 1 if N_phi < 26 else 13
    N_shift += (N_phi + in_out) % 2
    candidates = N_phi + 2 * np.arange(N_shift) - N_shift + 1
    accumulations = golden_ratio_inv * candidates
    decimals = np.concatenate(
        [np.floor(accumulations), np.ceil(accumulations)]
    ) - np.tile(accumulations, 2)
    decimals[np.tile(candidates, 2) < 1] = np.inf  # avoid empty sets of arcs
    best = np.argmin(np.abs(decimals))  # first minimum, as in the reference
    N_phi = int(candidates[best % N_shift])
    golden_ratio_corr = decimals[best] / N_phi

    # Number of polar angles within each arc, and their golden shifts
    N_thetas = np.diff(np.ceil(np.arange(N_phi + 1) * Nc / N_phi)).astype(int)
    N_thetas_cumul = np.concatenate([[0], np.cumsum(N_thetas)])
    shifts = np.zeros(N_phi)
    shifts[0] = 0.5
    for i in range(1, N_phi):
        shifts[i] = shifts[i - 1] + golden_ratio_inv + golden_ratio_corr
        shifts[i] -= np.floor(shifts[i])

    # Polar & azimuthal angles, twisted along each arc. The twist is mirrored
    # between hemispheres for in-out shots, so that both ends follow the same arcs
    arc_index = np.repeat(np.arange(N_phi), N_thetas)
    theta_index = np.arange(Nc) - N_thetas_cumul[arc_index]
    theta = np.arccos(1 - 2 * (theta_index + shifts[arc_index]) / N_thetas[arc_index])
    twist_position = np.abs(np.cos(theta)) if in_out else np.cos(theta)
    phi = (arc_index + twist * N_phi / 4 * twist_position) * 2 * np.pi / N_phi

    # Shuffle the arcs, and alternate their direction for continuity
    arc_order = _golden_permutation(
        N_phi,
        step=N_phi * (0.5 + shuffle * (golden_ratio_inv - 0.5)),
        start=-N_phi * (0.5 + shuffle * (golden_ratio_inv - 0.5)),
    )
    order = np.concatenate(
        [
            np.arange(N_thetas_cumul[a], N_thetas_cumul[a + 1])[:: 1 - 2 * (i % 2)]
            for i, a in enumerate(arc_order)
        ]
    )
    theta, phi = theta[order], phi[order]

    # Interleave the spokes into (speed + 1) golden-ordered passes
    nb_passes = speed + 1
    pass_order = _golden_permutation(nb_passes, step=nb_passes * golden_ratio_inv)
    remainder = Nc % nb_passes
    pass_corr = np.sum(pass_order[None, :remainder] < pass_order[:, None], axis=-1)
    passes = np.arange(Nc) % nb_passes
    destination = (
        np.arange(Nc) // nb_passes
        + pass_order[passes] * (Nc // nb_passes)
        + pass_corr[passes]
    )

    directions = np.zeros((Nc, 3))
    directions[destination, 0] = np.sin(theta) * np.cos(phi)
    directions[destination, 1] = np.sin(theta) * np.sin(phi)
    directions[destination, 2] = np.cos(theta)
    return directions


def initialize_3D_aztek_radial(
    Nc: int,
    Ns: int,
    twist: float = 1,
    shuffle: float = 1,
    speed: int = 4,
    in_out: bool = False,
) -> NDArray:
    """Initialize 3D radial trajectories with AZTEK structure.

    The radial shots are oriented along arcs over the k-space sphere,
    with polar positions spread by golden ratio increments between
    arcs. The arcs are then shuffled and the shots interleaved to provide
    a quasi-uniform coverage of the k-space at any time of the acquisition,
    which makes it adapted to dynamic and retrospectively gated imaging.

    This function reproduces the proposition from [Bou+20]_ and its
    reference implementation (https://github.com/BioMaps-MRI/AZTEK),
    with in addition the option to switch between center-out
    and in-out radial shots.

    The in-out version is not part of the original proposition. The twist
    is mirrored between both hemispheres and the number of arcs is odd, such
    that the arcs drawn by the starting points of the shots fall midway between
    those drawn by their end points, instead of overlapping with them.

    Parameters
    ----------
    Nc : int
        Number of shots
    Ns : int
        Number of samples per shot
    twist : float, optional
        Twist factor bending the arcs along the azimuthal angle as they
        progress along the polar angle. Increasing it reduces the number
        of arcs and smooths the transitions between consecutive
        shots, by default 1.
    shuffle : float, optional
        Shuffle factor between 0 and 1 controlling the transition between
        consecutive arcs, from the opposite arc (0) to a golden
        angle shift (1) favoring a uniform coverage over time,
        by default 1.
    speed : int, optional
        Speed factor defining the number of extra interleaved passes
        over the sphere, such that ``speed + 1`` partial yet uniform
        coverages are acquired consecutively. 0 means the arcs are
        acquired continuously, by default 4.
    in_out : bool, optional
        Whether the curves are going in-and-out or start from the center,
        by default False. The arcs are adapted when `True`, see above.

    Returns
    -------
    NDArray
        3D AZTEK radial trajectory

    Raises
    ------
    ValueError
        If ``speed`` is not a non-negative integer, ``twist`` is not larger
        than -1, or ``shuffle`` is not between 0 and 1.

    References
    ----------
    .. [Bou+20] Boucneau, Tanguy, Brice Fernandez, Florent Besson,
       Anne Menini, Florian Wiesinger, Emmanuel Durand,
       Caroline Caramella, Luc Darrasse, and Xavier Maître.
       "AZTEK: Adaptive zero TE k-space trajectories."
       Magnetic Resonance in Medicine 85, no. 2 (2021): 926-935.
    """
    if int(speed) != speed or speed < 0:
        raise ValueError(f"`speed` should be a non-negative integer, got {speed}.")
    if twist <= -1:
        raise ValueError(f"`twist` should be larger than -1, got {twist}.")
    if not 0 <= shuffle <= 1:
        raise ValueError(f"`shuffle` should be between 0 and 1, got {shuffle}.")

    points = _initialize_aztek_directions(Nc, twist, shuffle, int(speed), in_out)
    trajectory = np.linspace(-points * in_out, points, Ns)
    trajectory = np.swapaxes(trajectory, 0, 1)
    return KMAX * trajectory
