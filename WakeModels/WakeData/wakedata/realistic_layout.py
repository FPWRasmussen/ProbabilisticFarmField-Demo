"""The realistic layout law (``WD_LAYOUT_LAW=realistic``, generate_fields; report/layout_law.md "Realistic law").

A farm's turbines placed as real offshore farms place them (the OOWL reference catalogue's statistics), instead of
`layout_plan`'s generator mix: mostly rectangular grids with their rows along the outline's dominant edge, in a part of
the outline (a used fraction cut off by a line parallel to the rows, so the farm sits off-centre), set back either a
boundary row's distance or a margin of several rotor diameters, some with a row along the whole set-back line. Its
parameters (`load_params`, ``data/layout_law_realistic.json``) are fitted to the fit half of the catalogue farms by
scripts/layout_law.py (``WD_LL_STAGE=fit``).

Per farm, from its layout seed (`realise`):

* structure: an irregular layout (an OOWL family of ``families``) with probability ``irregular_share``, else a
  lattice, of which ``perimeter_share`` with a turbine row along the whole set-back line around an inner lattice;
* set-back: with probability ``setback_edge_share`` uniform on ``setback_edge_d`` rotor diameters (a boundary row
  just inside the lease), else log-uniform on ``setback_margin_d``;
* used fraction of the set-back outline: 1 with probability ``full_share``, else uniform on [``fraction_min``, 1],
  the rest cut off by a line parallel to one lattice axis on a random side;
* orientation: along the outline's dominant edge with probability ``orientation.edge``, on the cardinal axes with
  ``orientation.cardinal``, else uniform; the main rows (the shorter spacing) on either axis at random, or across the
  prevailing wind axis when one is given;
* lattice: spacing ratio across over along drawn from ``across_over_along`` (quantiles), staggered rows when below 1;
  the along spacing the largest at which the lattice holds the farm's count (bisection), the surplus taken off one end;
  with probability ``snap_share`` (rows not staggered) each row then spread evenly over its chord, so it ends on the
  set-back line at both ends.

A layout that does not fit (closer than the minimum spacing, or no room) falls back in a fixed order: the full
fraction, the edge set-back, no perimeter row and no spreading, then the farm's planned layout by `realise_farm` (its
own fallbacks).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

PARAMS = Path(__file__).resolve().parents[1] / "data" / "layout_law_realistic.json"
SEED_TAG = 7701  # the law's own random stream: default_rng([layout seed, SEED_TAG])
EDGE_BIN_DEG = 1.0  # dominant edge: length-weighted histogram of edge orientations (mod 180) in these bins
EDGE_SMOOTH_DEG = 3  # bins either side summed
BISECTION_STEPS = 40
HEX_RATIO = float(np.sqrt(3.0) / 2.0)  # the smallest across over along: staggered rows at equal neighbour distances
CUT_STEPS = 40
PERIMETER_CLEARANCE = 0.9  # inner lattice points closer than this many along spacings to the row are dropped


def load_params(path: Path | str | None = None) -> dict:
    return json.loads(Path(path or PARAMS).read_text())


def _draw_quantile(rng: np.random.Generator, table) -> float:
    table = np.asarray(table, dtype=float)
    return float(np.interp(rng.random(), np.linspace(0.0, 1.0, len(table)), table))


def dominant_edge(polygon) -> float:
    """Orientation (deg, 0-180 from east anticlockwise) of the outline's dominant edge direction: the peak of its
    edges' length-weighted orientation histogram, smoothed over ±`EDGE_SMOOTH_DEG` bins."""
    edges = np.diff(np.asarray(polygon.exterior.coords, dtype=float), axis=0)
    angle = np.degrees(np.arctan2(edges[:, 1], edges[:, 0])) % 180.0
    bins = int(round(180.0 / EDGE_BIN_DEG))
    hist = np.bincount((angle / EDGE_BIN_DEG).astype(int) % bins, weights=np.hypot(*edges.T), minlength=bins)
    smooth = sum(np.roll(hist, k) for k in range(-EDGE_SMOOTH_DEG, EDGE_SMOOTH_DEG + 1))
    return float((np.argmax(smooth) + 0.5) * EDGE_BIN_DEG)


def _largest(geometry):
    if geometry.is_empty:
        return None
    parts = [p for p in getattr(geometry, "geoms", [geometry]) if p.geom_type == "Polygon" and p.area > 0.0]
    return max(parts, key=lambda p: p.area) if parts else None


def _cut(region, fraction: float, axis_deg: float, side: float):
    """*region* less a strip cut off by a line at *axis_deg*, keeping *fraction* of its area on the *side* (±1)
    of the normal, and the cut-away part (None when *fraction* is 1)."""
    from shapely.geometry import Polygon

    if fraction >= 1.0:
        return region, None
    theta = np.radians(axis_deg)
    normal = side * np.array([-np.sin(theta), np.cos(theta)])
    along = np.array([np.cos(theta), np.sin(theta)])
    coords = np.asarray(region.exterior.coords)
    t = coords @ normal
    reach = float(np.ptp(coords @ along)) + 1.0
    centre = coords.mean(axis=0)
    c_along = float(centre @ along)

    def half(level):  # the half-plane {p . normal >= level}, as a box
        top = t.max() + 1.0
        return Polygon([level * normal + (c_along - reach) * along, level * normal + (c_along + reach) * along,
                        top * normal + (c_along + reach) * along, top * normal + (c_along - reach) * along])

    lo, hi = float(t.min()), float(t.max())  # keep {>= lo}: everything, {>= hi}: nothing
    target = fraction * region.area
    for _ in range(CUT_STEPS):
        mid = 0.5 * (lo + hi)
        if region.intersection(half(mid)).area > target:
            lo = mid
        else:
            hi = mid
    kept = _largest(region.intersection(half(lo)))
    return kept, region.difference(half(lo))


def _lattice(region, spacing: float, ratio: float, axis_deg: float):
    """Points of a lattice in *region*: rows along *axis_deg* with *spacing* along them, rows *ratio* x *spacing*
    apart (staggered by half a spacing when *ratio* < 1), anchored at the region's extreme row and column."""
    import shapely

    theta = np.radians(axis_deg)
    ea, eb = np.array([np.cos(theta), np.sin(theta)]), np.array([-np.sin(theta), np.cos(theta)])
    coords = np.asarray(region.exterior.coords)
    pa, pb = coords @ ea, coords @ eb
    across = ratio * spacing
    rows = np.arange(int(np.ptp(pb) // across) + 1)
    cols = np.arange(-1, int(np.ptp(pa) // spacing) + 2)
    j, i = np.meshgrid(rows, cols, indexing="ij")
    shift = 0.5 * spacing * (j % 2) if ratio < 1.0 else 0.0
    a = pa.min() + i * spacing + shift
    b = pb.min() + 1e-6 * spacing + j * across
    xy = a.ravel()[:, None] * ea + b.ravel()[:, None] * eb
    inside = shapely.contains_xy(region, xy[:, 0], xy[:, 1])
    return xy[inside], ea, eb


def _ring(region, spacing: float) -> np.ndarray:
    import shapely

    ring = region.exterior
    m = int(ring.length // spacing)
    if m < 3:
        return np.empty((0, 2))
    return shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(m) * ring.length / m))


def _snap(xy: np.ndarray, region, ea: np.ndarray, eb: np.ndarray, across: float) -> np.ndarray:
    """*xy* with every lattice row's points spread evenly over the row's chord through *region* (each chord part
    separately), so the rows end on the boundary as real rows end on the set-back line."""
    from shapely.geometry import LineString

    t, b = xy @ ea, xy @ eb
    keys = np.round((b - b.min()) / across).astype(int)
    x0, y0, x1, y1 = region.bounds
    reach = float(np.hypot(x1 - x0, y1 - y0))
    centre = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)])
    out = xy.copy()
    for key in np.unique(keys):
        idx = np.flatnonzero(keys == key)
        if len(idx) < 2:
            continue
        level = float(b[idx].mean())
        base = level * eb + (centre @ ea) * ea
        cut = region.intersection(LineString([base - reach * ea, base + reach * ea]))
        for part in getattr(cut, "geoms", [cut]):
            if part.geom_type != "LineString" or part.is_empty:
                continue
            ends = np.asarray(part.coords) @ ea
            t0, t1 = float(ends.min()), float(ends.max())
            mine = idx[(t[idx] >= t0 - 1e-6) & (t[idx] <= t1 + 1e-6)]
            if len(mine) < 2:
                continue
            inset = 1e-6 * (t1 - t0)
            order = mine[np.argsort(t[mine])]
            out[order] = np.linspace(t0 + inset, t1 - inset, len(order))[:, None] * ea + level * eb
    return out


def _place(region, n: int, ratio: float, axis_deg: float, perimeter: bool, snap: bool, min_spacing: float, rng):
    """*n* lattice points in *region* at the largest along spacing that holds them, or None. With *snap* (rows
    not staggered) each row is spread over its chord afterwards (`_snap`)."""
    from scipy.spatial import cKDTree

    def points(spacing):
        if not perimeter:
            xy, ea, eb = _lattice(region, spacing, ratio, axis_deg)
            return xy, np.zeros(len(xy), bool), ea, eb, region
        ring = _ring(region, spacing)
        inner = _largest(region.buffer(-max(ratio, 1.0) * spacing))
        xy, ea, eb = _lattice(inner, spacing, ratio, axis_deg) if inner is not None else (np.empty((0, 2)), None, None)
        if ea is None:
            theta = np.radians(axis_deg)
            ea, eb = np.array([np.cos(theta), np.sin(theta)]), np.array([-np.sin(theta), np.cos(theta)])
        if len(xy) and len(ring):
            xy = xy[cKDTree(ring).query(xy, 1)[0] >= PERIMETER_CLEARANCE * spacing]
        return np.vstack([ring, xy]), np.r_[np.ones(len(ring), bool), np.zeros(len(xy), bool)], ea, eb, inner

    lo, hi = min_spacing, float(np.sqrt(region.area)) * 2.0
    if len(points(lo)[0]) < n:
        return None
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if len(points(mid)[0]) >= n:
            lo = mid
        else:
            hi = mid
    xy, fixed, ea, eb, lattice_region = points(lo)
    surplus = len(xy) - n
    if surplus > 0:  # off one end: the largest projections on a random lattice axis, the perimeter row kept if it can
        direction = (ea, -ea, eb, -eb)[int(rng.integers(4))]
        order = np.argsort(-(xy @ direction) - 1e12 * fixed) if (~fixed).sum() >= surplus else np.argsort(-(xy @ direction))
        keep = np.ones(len(xy), bool)
        keep[order[:surplus]] = False
        xy, fixed = xy[keep], fixed[keep]
    if snap and ratio >= 1.0 and (~fixed).sum() > 1 and lattice_region is not None:
        xy[~fixed] = _snap(xy[~fixed], lattice_region, ea, eb, ratio * lo)
    if len(xy) != n or (n > 1 and cKDTree(xy).query(xy, 2)[0][:, 1].min() < min_spacing * (1.0 - 1e-9)):
        return None
    return xy


def draw(spec_outline, diameter: float, seed: int, params: dict, wind_axis: float | None = None) -> dict:
    """The law's choices for one farm (outline *spec_outline*, shapely), from its layout seed."""
    rng = np.random.default_rng([int(seed), SEED_TAG])
    irregular = bool(rng.random() < params["irregular_share"])
    perimeter = bool(rng.random() < params["perimeter_share"])
    if rng.random() < params["setback_edge_share"]:
        setback_d = float(rng.uniform(*params["setback_edge_d"]))
    else:
        lo, hi = params["setback_margin_d"]
        setback_d = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    fraction = 1.0 if rng.random() < params["full_share"] else float(rng.uniform(params["fraction_min"], 1.0))
    u = rng.random()
    if u < params["orientation"]["edge"]:
        axis = dominant_edge(spec_outline)
    elif u < params["orientation"]["edge"] + params["orientation"]["cardinal"]:
        axis = 0.0
    else:
        axis = float(rng.uniform(0.0, 180.0))
    swap = bool(rng.random() < 0.5)
    if wind_axis is not None:  # main rows across the wind: of the two lattice axes the one further from the wind's
        gap = abs(axis - wind_axis) % 180.0
        swap = min(gap, 180.0 - gap) < 45.0
    main = (axis + 90.0) % 180.0 if swap else axis
    ratio = max(_draw_quantile(rng, params["across_over_along"]), HEX_RATIO)
    families, weights = zip(*params["families"].items())
    family = str(rng.choice(families, p=np.asarray(weights) / np.sum(weights)))
    snap = bool(rng.random() < params["snap_share"])
    return {"irregular": irregular, "perimeter": perimeter, "setback_d": setback_d, "fraction": fraction,
            "main_axis": main, "ratio": ratio, "family": family, "snap": snap, "cut_side": float(rng.choice([-1.0, 1.0])),
            "cut_axis": main if rng.random() < 0.5 else (main + 90.0) % 180.0, "trim": rng}


def realise(spec, params: dict, min_spacing: float | None = None, wind_axis: float | None = None):
    """`oowl_adapter.RealisedFarm` of *spec* (outline, count, turbine, layout seed and any ``keep_out`` of the sampler)
    under the realistic law: ``spec.layout_family`` the law's ``realistic:<structure>`` or ``realistic:<OOWL family>``
    and ``spec.setback`` the set-back applied (m). The farm's polygon stays its whole outline."""
    from corres_wake_surrogate import config as cws_config
    from corres_wake_surrogate.oowl_adapter import FarmGenerationError, RealisedFarm, realise_farm
    from corres_wake_surrogate.polygon_canonical import simplify_boundary

    if min_spacing is None:
        min_spacing = cws_config.MIN_TURBINE_SPACING_D * spec.diameter
    outline = spec.boundary().geometry
    choice = draw(_largest(outline), spec.diameter, spec.layout_seed, params, wind_axis)
    attempts = [(choice["fraction"], choice["setback_d"], choice["perimeter"], choice["snap"])]
    attempts += [(1.0, choice["setback_d"], choice["perimeter"], choice["snap"]),
                 (1.0, params["setback_edge_d"][0], choice["perimeter"], choice["snap"]),
                 (1.0, params["setback_edge_d"][0], False, False)]
    for fraction, setback_d, perimeter, snap in dict.fromkeys(attempts):
        setback = setback_d * spec.diameter
        try:
            base = _largest(replace(spec, setback=setback).layout_boundary().geometry)
        except FarmGenerationError:
            continue
        if base is None:
            continue
        region, cut_away = _cut(base, fraction, choice["cut_axis"], choice["cut_side"])
        if region is None:
            continue
        if choice["irregular"]:
            keep_out = tuple(spec.keep_out or ()) + (
                ((0.0, tuple(map(tuple, np.asarray(_largest(cut_away).exterior.coords)[:-1]))),)
                if cut_away is not None and _largest(cut_away) is not None else ())
            planned = replace(spec, layout_family=choice["family"], setback=setback, keep_out=keep_out or None)
            try:
                farm = realise_farm(planned, min_spacing)
            except FarmGenerationError:
                continue
            used = replace(farm.spec, layout_family=f"realistic:{farm.spec.layout_family}", keep_out=spec.keep_out)
            return RealisedFarm(spec=used, polygon=outline, positions=farm.positions, simplified=farm.simplified)
        xy = _place(region, spec.n_turbines, choice["ratio"], choice["main_axis"], perimeter, snap, min_spacing,
                    choice["trim"])
        if xy is None:
            continue
        structure = ("perimeter_grid" if perimeter else "grid") + ("_snapped" if snap and choice["ratio"] >= 1.0 else "")
        return RealisedFarm(spec=replace(spec, layout_family=f"realistic:{structure}", setback=setback), polygon=outline,
                            positions=xy, simplified=simplify_boundary(outline))
    farm = realise_farm(spec, min_spacing)  # the planned layout in the whole outline
    return RealisedFarm(spec=replace(farm.spec, layout_family=f"realistic:fallback:{farm.spec.layout_family}"),
                        polygon=farm.polygon, positions=farm.positions, simplified=farm.simplified)
