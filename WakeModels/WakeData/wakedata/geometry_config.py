"""Constants and the wind-frame rotation used by `polygon_canonical`.

Copied from CorRESWakeSurrogate (`config.py` and `geometry.py`, 9 Oct) with the same
values, so canonical outlines match the CorRES surrogate's.
"""

from __future__ import annotations

import numpy as np

K_POLYGON_POINTS = 16
SIMPLIFY_TOL_MIN = 1e-6
SIMPLIFY_TOL_MAX = 1.0
SIMPLIFY_TOL_STEPS = 40  # bisection steps
CORNER_ANGLE_DEG = 20.0


def wind_basis(wd: float) -> tuple[np.ndarray, np.ndarray]:
    """``(e_down, e_cross)`` unit vectors in world coordinates for the meteorological
    wind direction *wd* (degrees, where the wind comes from). 270 gives the identity."""
    rad = np.deg2rad(float(wd))
    sin, cos = np.sin(rad), np.cos(rad)
    return np.array([-sin, -cos]), np.array([cos, -sin])


def rotate_to_wind(vectors: np.ndarray, wd: float) -> np.ndarray:
    """Rotate world-frame *vectors* ``(..., 2)`` (no translation) into the wind frame."""
    v = np.asarray(vectors, dtype=float)
    if v.shape[-1] != 2:
        raise ValueError(f"expected trailing dimension 2, got shape {v.shape}")
    e_down, e_cross = wind_basis(wd)
    return v @ np.stack([e_down, e_cross]).T
