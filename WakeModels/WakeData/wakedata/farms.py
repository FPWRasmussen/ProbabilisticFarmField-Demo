"""From one farm's turbines to what the field model is told about it.

The model sees a farm as an outline and a few numbers, never its turbine positions:

* outline: convex hull of the turbines widened by half their median spacing (mitred
  corners), as a farm boundary drawn around a layout; 16 canonical points in the wind
  frame (wind along +x), size-normalised (`polygon_canonical`, the CorRES encoding);
* area (m^2) and centroid (m) of that outline;
* turbine count and the farm's turbine (one type per farm in the source data);
* the mean and rms yaw over the farm's turbines (yaw is set per turbine in the source
  data, so the outline model sees only these two numbers of it).

`describe` builds this from turbines (GPSencoder data); `describe_outline` from a farm's
drawn outline (CorRES/OOWL boundaries, `scripts/generate_fields.py`), where spacing is
sqrt(area / n) and yaw zero, so the description does not depend on the layout.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint

from .polygon_canonical import canonicalise_polygon

WD = 270.0  # source data: wind along +x
K = 16  # canonical outline points
SINGLE_TURBINE_SPACING_D = 5.0  # spacing assumed for a one-turbine farm, rotor diameters
# Farm columns, in order (per-turbine source arrays averaged over the farm; one turbine
# type per farm, so these are its values).
TURBINE_KEYS = ("source_diameters", "source_heights", "source_ct_nominals", "source_ct_idles", "source_ws_cutins",
                "source_ws_cutouts", "source_ws_rateds", "source_c_prs")
COLUMNS = ("n_turbines", "log_area", "spacing", "diameter", "hub_height", "ct_nominal", "ct_idle", "ws_cutin",
           "ws_cutout", "ws_rated", "c_pr", "yaw_mean", "yaw_rms")


def farm_groups(turbine_type: np.ndarray) -> np.ndarray:
    """Farm index per turbine from the turbine parameters ``(n, k)``: farms are told
    apart by their (unique, continuously sampled) turbine type; order of first appearance."""
    _, first, inverse = np.unique(turbine_type, axis=0, return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(first))
    return rank[inverse.ravel()]


def describe(positions: np.ndarray, turbine: np.ndarray, yaw: np.ndarray) -> tuple[np.ndarray, np.ndarray,
                                                                                    np.ndarray, np.ndarray]:
    """One farm: ``(columns, centroid (2,), canonical points (K, 2), outline (M, 2))``.

    *turbine* holds the `TURBINE_KEYS` values of its turbines (identical rows)."""
    positions = np.asarray(positions, dtype=float)
    diameter = float(turbine[0, 0])
    if len(positions) > 1:
        distance, _ = cKDTree(positions).query(positions, k=2)
        spacing = float(np.median(distance[:, 1]))
    else:
        spacing = SINGLE_TURBINE_SPACING_D * diameter
    outline = MultiPoint([tuple(p) for p in positions]).convex_hull.buffer(0.5 * spacing, join_style=2)
    canonical = canonicalise_polygon(outline, WD, k=K)
    columns = np.concatenate([[len(positions), np.log(canonical.area), spacing], turbine[0],
                              [np.mean(yaw), np.sqrt(np.mean(np.square(yaw)))]])
    return columns, np.asarray(canonical.centroid, dtype=float), canonical.points, np.asarray(outline.exterior.coords)


def describe_outline(outline, n_turbines: int, turbine: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A farm given by its drawn outline (a shapely polygon in the wind frame) rather than
    its turbines: ``(columns, centroid (2,), canonical points (K, 2))``.

    Layout-independent: spacing is sqrt(area / n_turbines) and yaw is zero, so every
    layout of the same outline has the same description. *turbine* holds the
    `TURBINE_KEYS` values of the farm's turbine ``(8,)``."""
    canonical = canonicalise_polygon(outline, WD, k=K)
    spacing = float(np.sqrt(canonical.area / n_turbines))
    columns = np.concatenate([[n_turbines, np.log(canonical.area), spacing], turbine, [0.0, 0.0]])
    return columns, np.asarray(canonical.centroid, dtype=float), canonical.points
