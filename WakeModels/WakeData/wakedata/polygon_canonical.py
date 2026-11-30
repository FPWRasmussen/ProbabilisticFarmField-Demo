"""Canonical fixed-length polygon representation.

Vendored from CorRESWakeSurrogate (`src/corres_wake_surrogate/polygon_canonical.py`,
9 Oct), unchanged except for the two imports below, so outlines are encoded exactly as
the CorRES surrogate encodes them (and its trained outline encoder can be reused).

A real wind-farm boundary may arrive with 3 vertices or 3000. The surrogate
needs a representation that depends on the *geometry* and not on how the
polygon happened to be discretised, ordered or wound, and that has a fixed
length so it can be fed to PCA, Fourier descriptors or a tiny point encoder.

The algorithm
-------------
**Corners anchor the representation; arc length fills the rest.**

1. *Clean* the input: exterior ring of the dominant part, duplicates removed,
   trivial invalidity repaired, hard failure for genuinely unusable input.
2. *Normalise to unit area* about the centroid, so every tolerance below is
   dimensionless and the whole procedure is scale invariant.
3. *Find corner candidates* by adaptive Ramer-Douglas-Peucker simplification
   (shapely's ``simplify``), bisecting the tolerance down to the smallest value
   that leaves at most ``K`` vertices. This is deviation-based simplification,
   so it ignores discretisation density and is robust to vertex noise.
4. *Classify* each candidate as a true corner using its **turning angle
   measured on the original ring**. A turning angle is density invariant: a
   square's corner turns 90 degrees whether the square has 4 vertices or 1000,
   while every vertex of a finely sampled circle turns by a tiny amount. This
   step is what removes RDP's arbitrariness -- in particular the vertex RDP
   pins at the start of the ring, which sits in the middle of a straight edge
   after a cyclic permutation of the input.
5. *Resample* to exactly ``K`` points: keep every corner, then distribute the
   remaining budget over the arcs between consecutive corners, greedily giving
   the next point to the arc with the largest current sub-arc. Extra points are
   placed at equal arc-length positions **along the original boundary**, which
   for a straight edge is exactly the interpolated edge point the brief asks
   for, and for a curved arc follows the curve instead of cutting across it.
   A boundary with no corners at all (a circle, a smooth blob) is therefore
   simply resampled uniformly by arc length, which is the faithful answer.
6. *Order* deterministically: index 0 is the most upstream point in the wind
   frame, tie-broken by the smallest crosswind coordinate.

Why the wind frame matters for correctness
------------------------------------------
Step 5's greedy allocation has genuine ties for symmetric polygons (all four
edges of a square, the two long edges of a rectangle). Any tie-break breaks the
symmetry, so the tie-break key must at least be *stable*. Keying it on
wind-frame position makes it stable under translation and scale, and makes the
representation exactly **rotation equivariant**: rotating the farm by theta and
rotating the wind by theta produce identical wind-frame geometry, hence
identical allocations. An absolute-orientation key does not have this property.

Steps 1-4 are wind independent -- "canonical geometry is defined once for the
physical polygon" -- and live in :func:`simplify_boundary`. Steps 5-6 are the
cheap wind-dependent part and live in :func:`canonical_points`.

Shape / size separation
-----------------------
:attr:`CanonicalPolygon.points` is divided by ``sqrt(area)``, so it carries
shape and orientation-relative-to-wind only. The physical ``area`` is a
separate explicit scalar model input. ``area`` is the area of the *cleaned
input* polygon -- the true farm footprint, and the same number OOWL reports --
not of the 16-point inscription, so it never depends on the wind direction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from . import geometry_config as _cfg
from .geometry_config import rotate_to_wind

__all__ = [
    "GeometryError",
    "SimplifiedBoundary",
    "CanonicalPolygon",
    "simplify_boundary",
    "canonical_points",
    "canonicalise_polygon",
    "shape_features",
    "shape_descriptors",
]


class GeometryError(ValueError):
    """Raised for a polygon that cannot be canonicalised meaningfully."""


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def _as_polygon(geometry: BaseGeometry | np.ndarray) -> Polygon:
    """Coerce *geometry* to a clean, valid, counter-clockwise shapely Polygon."""
    if isinstance(geometry, (np.ndarray, list, tuple)):
        coords = np.asarray(geometry, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise GeometryError(f"coordinate array must be (M, 2), got {coords.shape}")
        # Check finiteness before shapely can silently absorb inf/nan.
        if not np.all(np.isfinite(coords)):
            raise GeometryError("polygon contains non-finite coordinates")
        if len(coords) < 3:
            raise GeometryError(f"polygon needs at least 3 points, got {len(coords)}")
        geometry = Polygon(coords)

    if not isinstance(geometry, (Polygon, MultiPolygon)):
        raise GeometryError(f"expected Polygon/MultiPolygon, got {type(geometry).__name__}")

    if not np.all(np.isfinite(np.asarray(geometry.bounds, dtype=float))):
        raise GeometryError("polygon contains non-finite coordinates")

    if not geometry.is_valid:
        repaired = geometry.buffer(0)
        if repaired.is_empty or repaired.area <= 0:
            raise GeometryError("polygon is invalid and could not be repaired by buffer(0)")
        geometry = repaired

    if isinstance(geometry, MultiPolygon):
        # A farm boundary is one footprint; keep the dominant part.
        parts = [p for p in geometry.geoms if p.area > 0]
        if not parts:
            raise GeometryError("multipolygon has no part with positive area")
        geometry = max(parts, key=lambda p: p.area)

    if geometry.is_empty or geometry.area <= 0:
        raise GeometryError("polygon has non-positive area")

    # Interior rings are dropped: a farm's wake footprint is set by its
    # exterior and holes are not representable at K points (see PLAN.md).
    return orient(Polygon(geometry.exterior.coords), sign=1.0)


def _clean_ring(geometry: BaseGeometry | np.ndarray) -> np.ndarray:
    """Open ``(M, 2)`` counter-clockwise ring with consecutive duplicates removed."""
    polygon = _as_polygon(geometry)
    coords = np.asarray(polygon.exterior.coords, dtype=float)[:-1]
    if not np.all(np.isfinite(coords)):
        raise GeometryError("polygon contains non-finite coordinates")
    scale = np.sqrt(abs(polygon.area))
    coords = _drop_consecutive_duplicates(coords, tol=1e-12 * scale)
    if len(coords) < 3:
        raise GeometryError(f"polygon has only {len(coords)} distinct vertices")
    return coords


def _drop_consecutive_duplicates(coords: np.ndarray, tol: float = 0.0) -> np.ndarray:
    """Remove points coincident with their cyclic predecessor."""
    if len(coords) == 0:
        return coords
    keep = [0]
    for i in range(1, len(coords)):
        if np.hypot(*(coords[i] - coords[keep[-1]])) > tol:
            keep.append(i)
    out = coords[keep]
    if len(out) > 1 and np.hypot(*(out[0] - out[-1])) <= tol:
        out = out[:-1]
    return out


# ---------------------------------------------------------------------------
# Elementary polygon quantities (shoelace; open rings)
# ---------------------------------------------------------------------------


def polygon_area(coords: np.ndarray) -> float:
    """Signed shoelace area of an open ring; positive for counter-clockwise."""
    x, y = coords[:, 0], coords[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def polygon_centroid(coords: np.ndarray) -> np.ndarray:
    """Area centroid of an open ring."""
    x, y = coords[:, 0], coords[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = 0.5 * float(np.sum(cross))
    if abs(area) < 1e-300:
        raise GeometryError("degenerate polygon: zero area")
    cx = float(np.sum((x + x1) * cross)) / (6.0 * area)
    cy = float(np.sum((y + y1) * cross)) / (6.0 * area)
    return np.array([cx, cy])


def turning_angles(coords: np.ndarray) -> np.ndarray:
    """Absolute turning angle at each vertex of an open ring, in degrees.

    The angle between the incoming and outgoing edge, i.e. 0 for a vertex in
    the middle of a straight edge and 90 for the corner of a square. Density
    invariant: it does not change when an edge is subdivided, which is exactly
    the property that makes it a usable corner detector.
    """
    incoming = coords - np.roll(coords, 1, axis=0)
    outgoing = np.roll(coords, -1, axis=0) - coords
    cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    dot = incoming[:, 0] * outgoing[:, 0] + incoming[:, 1] * outgoing[:, 1]
    return np.abs(np.degrees(np.arctan2(cross, dot)))


# ---------------------------------------------------------------------------
# Stage A: wind-independent simplification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimplifiedBoundary:
    """Wind-independent canonical geometry of one physical polygon.

    Attributes
    ----------
    ring
        ``(M, 2)`` cleaned boundary at full resolution, counter-clockwise, in
        unit-area space: centroid at the origin, enclosed area exactly 1. Kept
        at full resolution because the arc-length resampling follows the real
        boundary.
    corner_idx
        Indices into :attr:`ring` of the retained corners, ascending. May be
        empty for a boundary with no corners, such as a circle.
    centroid
        ``(2,)`` world-frame centroid of the cleaned polygon, metres.
    area
        Physical enclosed area of the cleaned polygon, square metres.
    simplify_tol
        Dimensionless RDP tolerance selected for corner candidacy.
    max_turning
        Largest turning angle on the ring, degrees. Diagnostic: tells you
        whether the boundary was treated as cornered or smooth.
    """

    ring: np.ndarray
    corner_idx: np.ndarray
    centroid: np.ndarray
    area: float
    simplify_tol: float
    max_turning: float

    @property
    def n_corners(self) -> int:
        """Number of retained corners; 0 for a smooth boundary."""
        return int(len(self.corner_idx))


def _rdp_candidates(ring: np.ndarray, tol: float) -> np.ndarray:
    """Indices of the vertices surviving RDP simplification at *tol*.

    ``shapely.simplify`` returns a subset of the input vertices, so the mapping
    back to ring indices is exact; a nearest-vertex fallback covers the case
    where a repair step perturbed a coordinate.
    """
    simplified = Polygon(ring).simplify(tol, preserve_topology=True)
    if simplified.is_empty or simplified.area <= 0:
        return np.arange(len(ring))
    if isinstance(simplified, MultiPolygon):
        simplified = max(simplified.geoms, key=lambda p: p.area)
    kept = np.asarray(simplified.exterior.coords, dtype=float)[:-1]
    if len(kept) < 3:
        return np.arange(len(ring))

    lookup = {(float(x), float(y)): i for i, (x, y) in enumerate(ring)}
    idx = []
    for point in kept:
        key = (float(point[0]), float(point[1]))
        hit = lookup.get(key)
        if hit is None:
            hit = int(np.argmin(np.hypot(*(ring - point).T)))
        idx.append(hit)
    return np.unique(np.asarray(idx, dtype=int))


def _drop_least_area(ring: np.ndarray, idx: np.ndarray, k: int) -> np.ndarray:
    """Reduce vertex subset *idx* of *ring* to *k*, Visvalingam-Whyatt style.

    Repeatedly removes the vertex whose triangle with its two neighbours has
    the smallest area -- the one whose loss changes the outline least --
    skipping any removal that would make the ring self-intersect. Returns ring
    indices in ring order, like `_rdp_candidates`.
    """
    idx = list(np.sort(idx))
    while len(idx) > k:
        pts = ring[idx]
        prev, nxt = np.roll(pts, 1, axis=0), np.roll(pts, -1, axis=0)
        area = 0.5 * np.abs((pts[:, 0] - prev[:, 0]) * (nxt[:, 1] - prev[:, 1])
                            - (nxt[:, 0] - prev[:, 0]) * (pts[:, 1] - prev[:, 1]))
        for j in np.argsort(area, kind="stable"):
            trial = idx[:j] + idx[j + 1:]
            if Polygon(ring[trial]).is_valid:
                idx = trial
                break
        else:
            raise GeometryError(f"no valid {k}-vertex subset of a {len(ring)}-vertex polygon")
    return np.asarray(idx, dtype=int)


def _select_candidates(ring: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """Corner candidates from the smallest RDP tolerance leaving at most *k*.

    Smallest, not merely sufficient: a larger tolerance than necessary would
    discard shape information the representation has room for.
    """
    if len(ring) <= k:
        return np.arange(len(ring)), 0.0

    lo, hi = _cfg.SIMPLIFY_TOL_MIN, _cfg.SIMPLIFY_TOL_MAX
    best = _rdp_candidates(ring, hi)
    if len(best) > k:
        # Topology-preserving RDP can stall above k for good: an elongated,
        # notched outline in `v6` kept 9 vertices at every tolerance >= 0.5,
        # and without topology preservation it collapsed. Only this case,
        # which used to raise, falls back to dropping least-area vertices,
        # starting from every vertex: from RDP's 9 survivors the 8-point
        # outline kept 70 % of the area, from all 30 vertices 94 % (ordinary
        # farms: median 98 %, 1st percentile 84 %).
        return _drop_least_area(ring, np.arange(len(ring)), k), hi
    best_tol = hi
    for _ in range(_cfg.SIMPLIFY_TOL_STEPS):
        mid = 0.5 * (lo + hi)
        trial = _rdp_candidates(ring, mid)
        if len(trial) <= k:
            best, best_tol = trial, mid
            hi = mid
        else:
            lo = mid
    return best, best_tol


def simplify_boundary(
    geometry: BaseGeometry | np.ndarray,
    k: int | None = None,
    corner_angle_deg: float | None = None,
) -> SimplifiedBoundary:
    """Clean, normalise and find the corners of *geometry*. Wind independent.

    Parameters
    ----------
    geometry
        A shapely ``Polygon``/``MultiPolygon`` or an ``(M, 2)`` coordinate array.
    k
        Canonical point budget; defaults to ``config.K_POLYGON_POINTS``.
    corner_angle_deg
        Turning-angle threshold above which a candidate counts as a real
        corner; defaults to ``config.CORNER_ANGLE_DEG``.
    """
    k = _cfg.K_POLYGON_POINTS if k is None else int(k)
    if k < 3:
        raise ValueError(f"k must be at least 3, got {k}")
    threshold = _cfg.CORNER_ANGLE_DEG if corner_angle_deg is None else float(corner_angle_deg)

    coords = _clean_ring(geometry)
    area = abs(polygon_area(coords))
    centroid = polygon_centroid(coords)
    ring = (coords - centroid) / np.sqrt(area)  # unit area, centred

    candidates, tol = _select_candidates(ring, k)
    turning = turning_angles(ring)
    corner_idx = candidates[turning[candidates] >= threshold]

    return SimplifiedBoundary(
        ring=ring,
        corner_idx=np.sort(corner_idx),
        centroid=centroid,
        area=float(area),
        simplify_tol=float(tol),
        max_turning=float(turning.max()),
    )


# ---------------------------------------------------------------------------
# Stage B: wind-dependent resampling and ordering
# ---------------------------------------------------------------------------


def _arc_points(ring: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Vertices of the arc walking forward from index *start* to index *stop*.

    ``stop == start`` means the whole ring, which is the no-corner case.
    """
    n = len(ring)
    count = (stop - start) % n
    if count == 0:
        count = n
    idx = (start + np.arange(count + 1)) % n
    return ring[idx]


def _interpolate_arc(points: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    """Points at the given *fractions* of the arc length along a polyline."""
    seg = np.hypot(*np.diff(points, axis=0).T)
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    total = cumulative[-1]
    if total <= 0:
        raise GeometryError("degenerate arc of zero length")
    targets = fractions * total
    j = np.clip(np.searchsorted(cumulative, targets, side="right") - 1, 0, len(seg) - 1)
    local = np.where(seg[j] > 0, (targets - cumulative[j]) / np.maximum(seg[j], 1e-300), 0.0)
    return points[j] + local[:, None] * (points[j + 1] - points[j])


def _most_upstream(points: np.ndarray) -> int:
    """Index of the most upstream point: minimum x, tie-broken by minimum y."""
    x, y = points[:, 0], points[:, 1]
    tied = np.flatnonzero(x <= x.min() + 1e-12)
    return int(tied[np.argmin(y[tied])])


def _allocate(arc_lengths: np.ndarray, midpoints: np.ndarray, budget: int) -> np.ndarray:
    """Distribute *budget* extra points over arcs, greedily by longest sub-arc.

    Each step gives the next point to the arc whose current sub-arc length
    ``length / (cuts + 1)`` is largest, which minimises the largest gap between
    consecutive canonical points.

    Exact ties are real for symmetric polygons, and are detected with a
    relative tolerance so that last-bit noise from a translated or rescaled
    scene cannot flip the outcome. They are broken on the arc midpoint's
    wind-frame coordinates, lexicographically: a property of the arc itself,
    never of its position in the array, so the result is invariant to a cyclic
    permutation of the input and equivariant under rotation.
    """
    cuts = np.zeros(len(arc_lengths), dtype=int)
    order = np.lexsort((midpoints[:, 1], midpoints[:, 0]))
    rank = np.empty(len(arc_lengths), dtype=int)
    rank[order] = np.arange(len(arc_lengths))
    for _ in range(budget):
        sub = arc_lengths / (cuts + 1)
        tied = np.flatnonzero(sub >= sub.max() * (1.0 - 1e-9))
        cuts[tied[np.argmin(rank[tied])]] += 1
    return cuts


def canonical_points(simplified: SimplifiedBoundary, wd: float, k: int | None = None) -> np.ndarray:
    """Return the ``(k, 2)`` wind-frame, size-normalised canonical points.

    Index 0 is the most upstream point. The result is already divided by
    ``sqrt(area)``, i.e. it is the ``normalised_polygon`` of the brief's
    section 9, carrying shape and orientation relative to the wind but not size.
    """
    k = _cfg.K_POLYGON_POINTS if k is None else int(k)
    ring = rotate_to_wind(simplified.ring, wd)
    corners = simplified.corner_idx

    if len(corners) == 0:
        # Smooth boundary: uniform arc-length resampling from the most upstream
        # point, which is the phase-free and therefore invariant choice.
        corners = np.array([_most_upstream(ring)])

    if len(corners) > k:
        raise GeometryError(f"{len(corners)} corners exceed the budget of {k} points")

    starts = corners
    stops = np.roll(corners, -1)
    arcs = [_arc_points(ring, int(a), int(b)) for a, b in zip(starts, stops)]
    lengths = np.array([np.hypot(*np.diff(a, axis=0).T).sum() for a in arcs])
    if np.any(lengths <= 0):
        raise GeometryError("boundary contains a zero-length arc between corners")
    midpoints = np.vstack([_interpolate_arc(a, np.array([0.5])) for a in arcs])

    cuts = _allocate(lengths, midpoints, k - len(corners))

    pieces = []
    for arc, n_cuts in zip(arcs, cuts):
        fractions = np.arange(n_cuts + 1) / (n_cuts + 1)
        pieces.append(_interpolate_arc(arc, fractions))
    points = np.vstack(pieces)
    if len(points) != k:
        raise GeometryError(f"internal error: produced {len(points)} points, expected {k}")

    return np.roll(points, -_most_upstream(points), axis=0)


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CanonicalPolygon:
    """A polygon's canonical macro description, ready for a feature encoder.

    This is the *only* polygon information the neural model ever sees, together
    with the farm's turbine count.

    Attributes
    ----------
    points
        ``(K, 2)`` wind-frame, size-normalised boundary points, most upstream
        first.
    centroid
        ``(2,)`` world-frame centroid, metres. Used to form wind-frame
        ``(dx, dy)`` relative to the target; never fed to the model directly.
    area
        Physical farm area, square metres. An explicit scalar model input.
    wd
        The wind direction the points were expressed in.
    n_corners
        Number of retained corners; 0 for a smooth boundary. A polygon
        complexity measure used in the evaluation breakdown.
    max_turning
        Largest turning angle of the boundary, degrees.
    """

    points: np.ndarray
    centroid: np.ndarray
    area: float
    wd: float
    n_corners: int
    max_turning: float

    def physical(self) -> np.ndarray:
        """The canonical points in wind-frame metres, relative to the centroid."""
        return self.points * np.sqrt(self.area)

    def enclosed_area_fraction(self) -> float:
        """Enclosed area of :attr:`points`; 1 for a polygon with <= K corners.

        Below 1 for a curved boundary, because K points inscribe a curve. A
        useful sanity diagnostic: a 16-point regular inscription of a circle
        retains 0.974 of its area.
        """
        return abs(polygon_area(self.points))


def canonicalise_polygon(
    geometry: BaseGeometry | np.ndarray,
    wd: float,
    k: int | None = None,
    corner_angle_deg: float | None = None,
) -> CanonicalPolygon:
    """Canonicalise *geometry* for wind direction *wd* in one call.

    Equivalent to :func:`simplify_boundary` followed by :func:`canonical_points`.
    Dataset generation should keep the intermediate
    :class:`SimplifiedBoundary` when several wind directions are needed.
    """
    simplified = simplify_boundary(geometry, k=k, corner_angle_deg=corner_angle_deg)
    return CanonicalPolygon(
        points=canonical_points(simplified, wd, k=k),
        centroid=simplified.centroid,
        area=simplified.area,
        wd=float(wd),
        n_corners=simplified.n_corners,
        max_turning=simplified.max_turning,
    )


# ---------------------------------------------------------------------------
# Baseline A: hand-crafted descriptors
# ---------------------------------------------------------------------------


def shape_features(points: np.ndarray) -> np.ndarray:
    """Depth, width, elongation and complexity of normalised ``(..., K, 2)`` outlines."""
    points = np.asarray(points, dtype=float)
    if points.shape[-1] != 2:
        raise ValueError(f"expected (..., K, 2) points, got {points.shape}")
    span = points.max(axis=-2) - points.min(axis=-2)
    depth, width = span[..., 0], span[..., 1]
    edges = np.roll(points, -1, axis=-2) - points
    perimeter = np.hypot(edges[..., 0], edges[..., 1]).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        elongation = np.where(depth > 0, width / depth, 0.0)
    complexity = perimeter / (2.0 * np.sqrt(np.pi))
    return np.stack([depth, width, elongation, complexity], axis=-1)


def shape_descriptors(canonical: CanonicalPolygon) -> dict[str, float]:
    """Hand-crafted wind-frame geometry descriptors (Baseline A of the brief).

    Returns the physical along-wind depth and crosswind width, the
    dimensionless elongation, and an isoperimetric complexity measure that is 1
    for a circle and larger for elongated or irregular boundaries.
    """
    depth, width, elongation, complexity = shape_features(canonical.points)
    scale = np.sqrt(canonical.area)
    return {
        "l_parallel": float(depth * scale),
        "w_perp": float(width * scale),
        "elongation": float(elongation) if depth > 0 else float("nan"),
        "complexity": float(complexity),
    }
