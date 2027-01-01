"""Rotation functions in 2D & 3D spaces."""

import numpy as np
import numpy.linalg as nl
from numpy.typing import NDArray


def R2D(theta: float) -> NDArray:
    """Initialize 2D rotation matrix.

    Parameters
    ----------
    theta : float
        Rotation angle in rad.

    Returns
    -------
    NDArray
        2D rotation matrix.
    """
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def Rx(theta: float) -> NDArray:
    """Initialize 3D rotation matrix around x axis.

    Parameters
    ----------
    theta : float
        Rotation angle in rad.

    Returns
    -------
    NDArray
        3D rotation matrix.
    """
    return np.array(
        [
            [1, 0, 0],
            [0, np.cos(theta), -np.sin(theta)],
            [0, np.sin(theta), np.cos(theta)],
        ]
    )


def Ry(theta: float) -> NDArray:
    """Initialize 3D rotation matrix around y axis.

    Parameters
    ----------
    theta : float
        Rotation angle in rad.

    Returns
    -------
    NDArray
        3D rotation matrix.
    """
    return np.array(
        [
            [np.cos(theta), 0, np.sin(theta)],
            [0, 1, 0],
            [-np.sin(theta), 0, np.cos(theta)],
        ]
    )


def Rz(theta: float) -> NDArray:
    """Initialize 3D rotation matrix around z axis.

    Parameters
    ----------
    theta : float
        Rotation angle in rad.

    Returns
    -------
    NDArray
        3D rotation matrix.
    """
    return np.array(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ]
    )


def Rv(
    v1: NDArray,
    v2: NDArray,
    eps: float = 1e-8,
    *,
    normalize: bool = True,
) -> NDArray:
    """Initialize 3D rotation matrix from two vectors.

    The rotation is the smallest one bringing `v1` to `v2`, carried around the axis
    orthogonal to both vectors. That axis is undetermined when the vectors are
    opposite, in which case one of the axes orthogonal to `v1` is selected.

    Parameters
    ----------
    v1 : NDArray
        Source vector.
    v2 : NDArray
        Target vector.
    eps : float, optional
        Tolerance to consider two vectors as opposite. The default is 1e-8.
    normalize : bool, optional
        Normalize the vectors. The default is True.

    Returns
    -------
    NDArray
        3D rotation matrix.
    """
    v1, v2 = np.asarray(v1, dtype=float), np.asarray(v2, dtype=float)
    if normalize:
        v1, v2 = v1 / nl.norm(v1), v2 / nl.norm(v2)

    # Select the direction halfway between both vectors
    halfway = v1 + v2
    if nl.norm(halfway) < eps:
        # Opposite vectors: use any direction orthogonal to v1
        halfway = np.cross(v1, np.identity(3)[np.argmin(np.abs(v1))])
    halfway = halfway / nl.norm(halfway)

    # Compose half-turns around v1 (unchanged) then halfway (bringing v1 to v2)
    half_turn_v1 = 2 * np.outer(v1, v1) - np.identity(3)
    half_turn_halfway = 2 * np.outer(halfway, halfway) - np.identity(3)
    return half_turn_halfway @ half_turn_v1


def Ra(vector: NDArray, theta: float) -> NDArray:
    """Initialize 3D rotation matrix around an arbitrary vector.

    Initialize a 3D rotation matrix to rotate around `vector` by an angle `theta`.
    It corresponds to a generalized formula with `Rx`, `Ry` and `Rz` as subcases.

    Parameters
    ----------
    vector : NDArray
        Vector defining the rotation axis, automatically normalized.
    theta : float
        Angle in radians defining the rotation around `vector`.

    Returns
    -------
    NDArray
        3D rotation matrix.
    """
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    v_x, v_y, v_z = vector / np.linalg.norm(vector)
    return np.array(
        [
            [
                cos_t + v_x**2 * (1 - cos_t),
                v_x * v_y * (1 - cos_t) + v_z * sin_t,
                v_x * v_z * (1 - cos_t) - v_y * sin_t,
            ],
            [
                v_y * v_x * (1 - cos_t) - v_z * sin_t,
                cos_t + v_y**2 * (1 - cos_t),
                v_y * v_z * (1 - cos_t) + v_x * sin_t,
            ],
            [
                v_z * v_x * (1 - cos_t) + v_y * sin_t,
                v_z * v_y * (1 - cos_t) - v_x * sin_t,
                cos_t + v_z**2 * (1 - cos_t),
            ],
        ]
    )
