"""Farm-level inter-farm wake surrogate for CorRES.

The surrogate sees only *macro* farms -- boundary shape, area, turbine count,
wind-frame position. Individual turbine coordinates are a hidden nuisance
variable, visible to the PyWake teacher and never to the neural model.
"""

from __future__ import annotations

from . import config, geometry, polygon_canonical
from .geometry import rotate_to_wind, wind_basis, wind_to_world, world_to_wind
from .polygon_canonical import (
    CanonicalPolygon,
    GeometryError,
    SimplifiedBoundary,
    canonical_points,
    canonicalise_polygon,
    shape_descriptors,
    simplify_boundary,
)

__all__ = [
    "config",
    "geometry",
    "polygon_canonical",
    "wind_basis",
    "world_to_wind",
    "wind_to_world",
    "rotate_to_wind",
    "CanonicalPolygon",
    "SimplifiedBoundary",
    "GeometryError",
    "simplify_boundary",
    "canonical_points",
    "canonicalise_polygon",
    "shape_descriptors",
]
