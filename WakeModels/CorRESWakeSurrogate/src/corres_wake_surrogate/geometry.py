"""World <-> wind coordinate transforms.

This is the *only* place in the project where wind-direction trigonometry is
written down. Everything else calls these functions.

Conventions
-----------
World frame: ``x`` points east, ``y`` points north, metres.

Meteorological wind direction ``wd`` is the direction the wind comes **FROM**,
in degrees clockwise from north. So ``wd = 270`` means wind from the west,
blowing towards the east.

Wind frame basis vectors, expressed in world coordinates::

    e_down  = (-sin wd, -cos wd)      # +x_wind is DOWNSTREAM
    e_cross = ( cos wd, -sin wd)      # +y_wind is crosswind, right-handed

The matrix with these as rows has determinant ``+1``, i.e. the transform is a
proper rotation: it preserves polygon winding and areas.

At ``wd = 270`` the wind frame coincides with the world frame
(``e_down = (1, 0)``, ``e_cross = (0, 1)``), which is the anchor used in the
tests and matches the PyWake verification recorded in PLAN.md.

Sign convention, enforced everywhere
------------------------------------
For a source farm at wind-frame offset ``(dx, dy)`` from the target centroid:

* ``dx < 0``  -> the source is **upstream** of the target and can wake it;
* ``dx > 0``  -> the source is downstream of the target;
* ``dy``      -> crosswind offset (positive towards ``e_cross``).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "wind_basis",
    "wind_rotation_matrix",
    "rotate_to_wind",
    "world_to_wind",
    "wind_to_world",
]


def wind_basis(wd: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(e_down, e_cross)`` unit vectors in world coordinates.

    Parameters
    ----------
    wd
        Meteorological wind direction in degrees (direction the wind comes from).
    """
    rad = np.deg2rad(float(wd))
    sin, cos = np.sin(rad), np.cos(rad)
    e_down = np.array([-sin, -cos])
    e_cross = np.array([cos, -sin])
    return e_down, e_cross


def wind_rotation_matrix(wd: float) -> np.ndarray:
    """Return the ``(2, 2)`` matrix ``R`` with ``v_wind = R @ v_world``.

    Rows are ``e_down`` and ``e_cross``; ``det(R) == +1``.
    """
    e_down, e_cross = wind_basis(wd)
    return np.vstack([e_down, e_cross])


def rotate_to_wind(vectors: np.ndarray, wd: float) -> np.ndarray:
    """Rotate world-frame *vectors* (no translation) into the wind frame.

    Use this for quantities that are already relative, such as a
    centroid-relative polygon or a displacement between two farms.

    Parameters
    ----------
    vectors
        Array of shape ``(..., 2)``.
    wd
        Meteorological wind direction in degrees.
    """
    v = np.asarray(vectors, dtype=float)
    if v.shape[-1] != 2:
        raise ValueError(f"expected trailing dimension 2, got shape {v.shape}")
    return v @ wind_rotation_matrix(wd).T


def world_to_wind(points: np.ndarray, origin: np.ndarray, wd: float) -> np.ndarray:
    """Express world-frame *points* in the wind frame centred on *origin*.

    Parameters
    ----------
    points
        Array of shape ``(..., 2)`` in world metres.
    origin
        The scene origin in world metres, shape ``(2,)``. For this project it is
        always the target-farm centroid.
    wd
        Meteorological wind direction in degrees.
    """
    p = np.asarray(points, dtype=float)
    o = np.asarray(origin, dtype=float).reshape(2)
    return rotate_to_wind(p - o, wd)


def wind_to_world(points: np.ndarray, origin: np.ndarray, wd: float) -> np.ndarray:
    """Inverse of :func:`world_to_wind`."""
    p = np.asarray(points, dtype=float)
    o = np.asarray(origin, dtype=float).reshape(2)
    if p.shape[-1] != 2:
        raise ValueError(f"expected trailing dimension 2, got shape {p.shape}")
    return p @ wind_rotation_matrix(wd) + o
