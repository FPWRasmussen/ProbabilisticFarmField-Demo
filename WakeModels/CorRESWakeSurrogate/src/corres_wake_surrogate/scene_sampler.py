"""Random scene generation with controlled resampling.

Design priorities, in order:

1. **No physically nonsensical scenes.** Farm polygons never overlap and are
   kept ``config.MIN_FARM_GAP_D`` rotor diameters of the larger turbine apart;
   OOWL sizes every farm for its turbine count and spacing and must actually
   place the turbines; every failure is retried from a fresh sub-seed rather
   than caught and ignored.
   With ``config.ADJACENT_PROBABILITY`` farms may share an edge or keep a
   narrow corridor, and their turbines are then kept that far apart instead
   (`_adjacent`, `_keep_out`).
2. **No dataset of trivial labels.** Crosswind offsets are sampled relative to
   farm *width*, because that is what sets the crosswind reach of a farm wake
   under TurbOPark (measured in Phase 2, see ``config.py``). Upstream distance
   is log-uniform. A configurable fraction of sources are deliberate negative
   controls: downstream, or several farm widths off-axis.
3. **Reproducibility.** Everything derives from one scene seed via
   ``np.random.default_rng``, and every resolved value is stored in the
   :class:`~.scene.SceneSpec`, so any scene can be rebuilt exactly.

All sampling ranges live in ``config.py``; there are no magic numbers here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from shapely.affinity import scale, translate
from shapely.geometry import Polygon as ShapelyPolygon

from . import config as _cfg
from .geometry import wind_basis
from oowl.modifiers import Partition

from .oowl_adapter import (
    BOUNDARY_FAMILIES,
    FarmGenerationError,
    MacroFarmSpec,
    area_for_spacing,
    build_boundary,
    outline_extent,
)
from .polygon_canonical import canonical_points, simplify_boundary
from .scene import FlowConditions, RealisedScene, SceneSpec, realise_scene

__all__ = [
    "SceneSamplingError",
    "Domain",
    "sample_farm_size",
    "minimum_gap",
    "crosswind_extent",
    "sample_scene",
    "sample_realised_scene",
    "sample_scenes",
]


class SceneSamplingError(RuntimeError):
    """Raised when a valid scene could not be built within the retry budget."""


# Farms redrawn by the farm-size rule in this process, per reason ("length",
# "aspect"): `config.MAX_FARM_LENGTH`, `config.MAX_FARM_ASPECT`. Callers that
# report them (scripts/rans_dataset.py) read and clear it around a draw.
REDRAWN: dict[str, int] = {"length": 0, "aspect": 0}
# Outlines redrawn by the shape guards (`config.SHAPE_GUARDS`) in this process, per reason: "elongation"
# (`MAX_FARM_ELONGATION`, `_too_large`), "sliver" (`ADJACENT_MIN_AREA_SHARE` or the realised spacing, `_adjacent`),
# "disc" (a single farm with less area than its turbines' rotor discs, `_farm_spec`).
GUARDED: dict[str, int] = {"elongation": 0, "sliver": 0, "disc": 0}


def _size_rule_on() -> bool:
    """Whether the farm-size rule (`config.MAX_FARM_LENGTH` or `MAX_FARM_ASPECT`) or the shape guards
    (`config.SHAPE_GUARDS`) are set."""
    return _cfg.MAX_FARM_LENGTH is not None or _cfg.MAX_FARM_ASPECT is not None or _cfg.SHAPE_GUARDS


def _too_large(polygon: ShapelyPolygon) -> bool:
    """Whether *polygon* breaks the farm-size rule or, with `SHAPE_GUARDS`, is longer than
    `MAX_FARM_ELONGATION` x sqrt(area) (a needle). Counts the reason in `REDRAWN` or `GUARDED`."""
    if not _size_rule_on():
        return False
    length, aspect = outline_extent(polygon)
    if _cfg.MAX_FARM_LENGTH is not None and length > _cfg.MAX_FARM_LENGTH:
        REDRAWN["length"] += 1
        return True
    if _cfg.MAX_FARM_ASPECT is not None and aspect > _cfg.MAX_FARM_ASPECT:
        REDRAWN["aspect"] += 1
        return True
    if _cfg.SHAPE_GUARDS:
        largest = polygon if polygon.geom_type == "Polygon" else max(polygon.geoms, key=lambda p: p.area)
        if length > _cfg.MAX_FARM_ELONGATION * np.sqrt(largest.area):
            GUARDED["elongation"] += 1
            return True
    return False


# ---------------------------------------------------------------------------
# Farm-level sampling
# ---------------------------------------------------------------------------


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def sample_farm_size(rng: np.random.Generator) -> tuple[int, float]:
    """Sample ``(n_turbines, closest-pair spacing in rotor diameters)``.

    N within `config.N_TURBINES_RANGE`, log-uniform or log-normal
    (`config.N_TURBINES_DISTRIBUTION`); spacing log-uniform over
    `config.SPACING_D_RANGE`. The area is not sampled: OOWL sizes the outline
    from these two (`oowl_adapter.area_for_spacing`).
    """
    lo, hi = _cfg.N_TURBINES_RANGE
    if _cfg.N_TURBINES_DISTRIBUTION == "loguniform":
        n = int(np.floor(_log_uniform(rng, lo, hi + 1)))
    elif _cfg.N_TURBINES_DISTRIBUTION == "lognormal":
        # Redrawn outside the range (a few per cent with the EMODnet fit);
        # bounded so a law set far outside the range fails instead of spinning.
        for _ in range(_cfg.MAX_SCENE_ATTEMPTS):
            n = int(round(np.exp(rng.normal(np.log(_cfg.N_TURBINES_LOG_MEDIAN), _cfg.N_TURBINES_LOG_SD))))
            if lo <= n <= hi:
                break
        else:
            raise SceneSamplingError(f"no turbine count in {lo}-{hi} after {_cfg.MAX_SCENE_ATTEMPTS} draws")
    else:
        raise ValueError(f"N_TURBINES_DISTRIBUTION must be 'loguniform' or 'lognormal', "
                         f"got {_cfg.N_TURBINES_DISTRIBUTION!r}")
    return n, _log_uniform(rng, *_cfg.SPACING_D_RANGE)


def _sample_shape(rng: np.random.Generator) -> tuple[str, str, float, float, int, int]:
    """Sample the shape family, layout family, aspect, rotation and seeds.

    The layout family comes from `config.GENERATION_LAYOUT_FAMILIES`, the same
    set the generator cycles, not from the historical `LAYOUT_FAMILIES`. Those
    two diverged in Part XIII: `grid` at OOWL's default rotation=0 carried a
    +0.275 pp bias and `perimeter` fails its minimum-spacing check on 20.4 % of
    draws. A sampled spec that the generator would never produce is not a
    useful default, and it made feasibility failures look like sampler bugs.
    """
    return (
        str(rng.choice(BOUNDARY_FAMILIES)),
        str(rng.choice(_cfg.GENERATION_LAYOUT_FAMILIES)),
        float(rng.uniform(*_cfg.ASPECT_RATIO_RANGE)),
        float(rng.uniform(*_cfg.ORIENTATION_RANGE)),
        int(rng.integers(0, 2**31 - 1)),
        int(rng.integers(0, 2**31 - 1)),
    )


def _draw_turbine(rng: np.random.Generator, turbine_choices: tuple[str, ...] | str | None):
    """This farm's turbine.

    ``None``          the single configured type, as the Part I datasets used.
    ``"unique"``      a fresh turbine sampled for this farm alone, so no two
                      farms in the dataset share a machine.
    a tuple of names  drawn from the registry, used by the held-out transfer
                      set where the turbines must be the real ones.
    """
    from .turbines import sample_turbine

    if turbine_choices is None:
        return _cfg.TURBINE
    if turbine_choices == "unique":
        return sample_turbine(rng, name="U", diameter=float(rng.uniform(*_cfg.TURBINE_DIAMETER_RANGE)))
    return str(rng.choice(turbine_choices))


def _diameter(turbine) -> float:
    from .turbines import TurbineType
    from .turbines import turbine_type as _lookup

    return float((turbine if isinstance(turbine, TurbineType) else _lookup(turbine)).diameter)


def _farm_spec(
    rng: np.random.Generator,
    centre: tuple[float, float],
    turbine_choices: tuple[str, ...] | str | None = None,
) -> MacroFarmSpec:
    """Sample one single farm: turbine, turbine count, spacing, shape.

    OOWL sizes the outline for the drawn count and closest-pair spacing
    (`area_for_spacing`). A farm larger than `MAX_FARM_AREA`, or breaking the
    farm-size rule (`MAX_FARM_LENGTH`, `MAX_FARM_ASPECT`, off by default), is
    redrawn, count, spacing and shape together, so the cap does not pile farms
    onto the boundary. With `SHAPE_GUARDS` so is a needle (`_too_large`) and a
    farm with less area than its turbines' rotor discs (a few-turbine farm in
    a thin strip: `area_for_spacing` sizes two turbines by their distance only).
    """
    turbine = _draw_turbine(rng, turbine_choices)
    diameter = _diameter(turbine)
    for _ in range(_cfg.MAX_SCENE_ATTEMPTS):
        n_turbines, spacing_d = sample_farm_size(rng)
        family, layout_family, aspect, rotation, boundary_seed, layout_seed = _sample_shape(rng)
        spacing = spacing_d * diameter
        trial = build_boundary(family, 1.0e6, (0.0, 0.0), aspect, rotation, boundary_seed)
        area = area_for_spacing(trial, n_turbines, spacing, boundary_seed)
        if _cfg.SHAPE_GUARDS and area < n_turbines * np.pi * diameter ** 2 / 4.0:
            GUARDED["disc"] += 1
            continue
        if area <= _cfg.MAX_FARM_AREA:
            spec = MacroFarmSpec(
                boundary_family=family, layout_family=layout_family, area=area,
                n_turbines=n_turbines, centre=centre, aspect=aspect, rotation=rotation,
                boundary_seed=boundary_seed, layout_seed=layout_seed, turbine_type=turbine,
                spacing=spacing,
            )
            if not (_size_rule_on() and _too_large(spec.boundary().geometry)):
                return spec
    raise SceneSamplingError(f"no farm below {_cfg.MAX_FARM_AREA / 1e6:.0f} km^2"
                             f"{' within the farm-size rule' if _size_rule_on() else ''}"
                             f" in {_cfg.MAX_SCENE_ATTEMPTS} draws")


@dataclass(frozen=True)
class _FarmShape:
    """A farm's drawn shape, held at the origin so it can be placed cheaply.

    Built once per farm. Repositioning is then a polygon translation instead of
    a rebuild plus re-canonicalisation, which is what makes the rejection
    sampling below affordable.
    """

    spec: MacroFarmSpec  # centred at the origin
    polygon: ShapelyPolygon  # centroid at the origin

    @property
    def diameter(self) -> float:
        return self.spec.diameter

    def at(self, centre: tuple[float, float]) -> tuple[MacroFarmSpec, ShapelyPolygon]:
        """This shape placed with its centroid at world *centre*."""
        return (replace(self.spec, centre=(float(centre[0]), float(centre[1]))),
                translate(self.polygon, centre[0], centre[1]))


@dataclass(frozen=True)
class _Group:
    """One farm, or the cells of one zone, placed together as a unit.

    ``offsets`` are the members' centroids relative to the group origin, so a
    zone moves rigidly. Width and along-wind extents are of the union, in the
    wind frame, which is what the offset sampler places.
    """

    members: tuple[_FarmShape, ...]
    offsets: tuple[tuple[float, float], ...]
    crosswind_width: float
    upwind: float
    downwind: float
    # Crosswind extent either side of the group origin, metres (low < 0 < high
    # for a farm around its centroid).
    cross_low: float = 0.0
    cross_high: float = 0.0

    @property
    def diameter(self) -> float:
        return max(m.diameter for m in self.members)

    def at(self, origin: tuple[float, float]) -> list[tuple[MacroFarmSpec, ShapelyPolygon, float]]:
        return [(*m.at((origin[0] + ox, origin[1] + oy)), m.diameter)
                for m, (ox, oy) in zip(self.members, self.offsets)]


def _group(members: list[_FarmShape], offsets: list[tuple[float, float]], wd: float) -> _Group:
    """Measure a group's wind-frame extents from every member's true outline."""
    e_down, e_cross = wind_basis(wd)
    coords = np.vstack([np.asarray(m.polygon.exterior.coords) + np.asarray(o)
                        for m, o in zip(members, offsets)])
    along, cross = coords @ e_down, coords @ e_cross
    return _Group(tuple(members), tuple(offsets), crosswind_width=float(np.ptp(cross)),
                  upwind=float(-along.min()), downwind=float(along.max()),
                  cross_low=float(cross.min()), cross_high=float(cross.max()))


@dataclass(frozen=True)
class Domain:
    """The wind-aligned rectangle around a target that defines its scene.

    Wind-frame metres relative to the target centroid (x along the wind, so
    upstream is negative). Built from the target's own outline: from
    `DOMAIN_UPSTREAM` beyond its upwind edge to `DOMAIN_DOWNSTREAM` beyond its
    downwind edge, and `DOMAIN_CROSSWIND_MARGIN` beyond each side. A farm is
    in the scene when any part of its outline is inside -- the rule CorRES
    applies too. (By centroid, a long crosswind farm would drop out of the
    scene the moment its centre crossed the edge, however much of it was
    still in.)
    """

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @classmethod
    def around(cls, target: "_Group") -> "Domain":
        return cls(
            x_min=-(target.upwind + _cfg.DOMAIN_UPSTREAM),
            x_max=target.downwind + _cfg.DOMAIN_DOWNSTREAM,
            y_min=target.cross_low - _cfg.DOMAIN_CROSSWIND_MARGIN,
            y_max=target.cross_high + _cfg.DOMAIN_CROSSWIND_MARGIN,
        )

    def polygon(self, wd: float) -> ShapelyPolygon:
        """The rectangle in world metres, target centroid at the origin."""
        e_down, e_cross = wind_basis(wd)
        corners = [(self.x_min, self.y_min), (self.x_max, self.y_min),
                   (self.x_max, self.y_max), (self.x_min, self.y_max)]
        return ShapelyPolygon([tuple(x * e_down + y * e_cross) for x, y in corners])


def _shape(spec: MacroFarmSpec) -> _FarmShape:
    polygon = spec.boundary().geometry
    if polygon.geom_type != "Polygon":
        polygon = max(polygon.geoms, key=lambda p: p.area)
    return _FarmShape(spec=spec, polygon=polygon)


def _draw_farm(
    rng: np.random.Generator, wd: float, turbine_choices: tuple[str, ...] | str | None = None
) -> _Group:
    """One single farm at the origin, as a group of one."""
    shape = _shape(_farm_spec(rng, centre=(0.0, 0.0), turbine_choices=turbine_choices))
    return _group([shape], [(0.0, 0.0)], wd)


def _draw_zone(
    rng: np.random.Generator, wd: float, n_cells: int,
    turbine_choices: tuple[str, ...] | str | None = None,
) -> _Group:
    """A zone outline split into *n_cells* adjacent farms, centred at the origin.

    Every cell is drawn exactly like a single farm -- its own turbine, count
    and spacing -- and keeps its drawn count. OOWL's `PowerDiagram` then cuts
    the zone so each cell gets the area that count and spacing need
    (``N s^2 D^2``, the regular-grid area). The zone outline is 10 % larger
    than the sum, to leave room for the corridors between cells
    (`MIN_FARM_GAP_D` diameters of the zone's largest rotor).

    A Voronoi split was dropped: its cell areas are random, so either the
    count or the spacing escaped its range (one cell asked OOWL for ~24 000
    turbines). The power diagram's cells miss their target area slightly, so
    the recorded spacing is the drawn one scaled by ``sqrt(area / nominal)``,
    the spacing a grid of the drawn count has in the cell actually cut.
    """
    lo, hi = _cfg.SPACING_D_RANGE
    for _ in range(_cfg.MAX_SCENE_ATTEMPTS // 10):
        turbines = [_draw_turbine(rng, turbine_choices) for _ in range(n_cells)]
        diameters = np.array([_diameter(t) for t in turbines])
        sizes = [sample_farm_size(rng) for _ in range(n_cells)]
        counts = [n for n, _ in sizes]
        spacings = np.array([s * d for (_, s), d in zip(sizes, diameters)])
        nominal = np.array([n * sp**2 for n, sp in zip(counts, spacings)])
        family, _, aspect, rotation, zone_seed, _ = _sample_shape(rng)
        # A zone's corridor: MIN_FARM_GAP_D diameters, or with ADJACENT_PROBABILITY
        # the gaps of farms beside each other (none, or a corridor, `_corridor`).
        gap = (_corridor(rng) if _cfg.ADJACENT_PROBABILITY > 0
               else _cfg.MIN_FARM_GAP_D * float(diameters.max()))
        zone = build_boundary(family, float(nominal.sum()) * 1.1, (0.0, 0.0), aspect, rotation,
                              zone_seed).geometry
        if zone.geom_type != "Polygon":
            zone = max(zone.geoms, key=lambda p: p.area)
        if _cfg.SHAPE_GUARDS and _too_large(zone):  # a needle outline gives needle cells: redrawn before the cut
            continue
        try:
            cells = Partition.PowerDiagram(n_cells, area_weights=nominal, gap=gap,
                                           seed=zone_seed).partition(zone)
        except ValueError:
            # An infeasible partition, redrawn. OOWL raises ValueError for all
            # of them since 01da2fb, including the GEOS overlay failures that
            # used to escape as GEOSException and killed whole v6 tasks.
            continue
        members, offsets = [], []
        for cell, turbine, n, spacing, target, d in zip(cells, turbines, counts, spacings,
                                                        nominal, diameters):
            if cell.geom_type != "Polygon":
                cell = max(cell.geoms, key=lambda p: p.area)
            realised = float(spacing * np.sqrt(cell.area / target))
            # Corridors can eat a small cell; one that no longer has a
            # plausible spacing for its count, or breaks the farm-size rule,
            # redraws the zone.
            if (not 0.9 * lo * d <= realised <= 1.1 * hi * d or cell.area > _cfg.MAX_FARM_AREA
                    or _too_large(cell)):
                break
            centroid = np.asarray(cell.centroid.coords[0])
            outline = tuple(map(tuple, np.asarray(cell.exterior.coords)[:-1] - centroid))
            spec = MacroFarmSpec(
                boundary_family="cell", layout_family=str(rng.choice(_cfg.GENERATION_LAYOUT_FAMILIES)),
                area=float(cell.area), n_turbines=int(n), centre=(0.0, 0.0), aspect=1.0,
                rotation=0.0, boundary_seed=0, layout_seed=int(rng.integers(0, 2**31 - 1)),
                turbine_type=turbine, outline=outline, spacing=realised,
            )
            members.append(_shape(spec))
            offsets.append((float(centroid[0]), float(centroid[1])))
        else:
            return _group(members, offsets, wd)
    raise SceneSamplingError(f"no feasible {n_cells}-cell zone")


def _corridor(rng: np.random.Generator) -> float:
    """Edge-to-edge gap of farms beside each other (`ADJACENT_PROBABILITY`), metres.

    Zero (the farms share the edge) with `ADJACENT_TOUCHING_SHARE`, else a
    corridor uniform over `ADJACENT_CORRIDOR_RANGE`.
    """
    if rng.random() < _cfg.ADJACENT_TOUCHING_SHARE:
        return 0.0
    return float(rng.uniform(*_cfg.ADJACENT_CORRIDOR_RANGE))


def _adjacent(
    rng: np.random.Generator, anchor: ShapelyPolygon,
    turbine_choices: tuple[str, ...] | str | None = None,
) -> tuple[MacroFarmSpec, ShapelyPolygon, float] | None:
    """A farm beside *anchor*, a farm already placed: a phased extension or a lease beside it.

    The farm is drawn as a single farm. Its outline is pushed from the
    anchor's centroid in a random direction until it clears the anchor grown
    by the gap (`_corridor`), moved back by a share `ADJACENT_OVERLAP_RANGE`
    of its own extent along that direction, and cut by the grown anchor, so it
    follows the anchor's edge at the gap. The outline is grown before the cut
    (three rounds) until the cut keeps the drawn area, so turbine count and
    spacing stay the drawn ones. The outline is then kept explicitly (family
    ``"cell"``, as a zone's cells). Returns ``(spec, polygon, rotor
    diameter)``, or None when the cut leaves more than one piece, a hole, a
    farm above `MAX_FARM_AREA` or one breaking the farm-size rule (`_too_large`), with `SHAPE_GUARDS` a cut
    that keeps less than `ADJACENT_MIN_AREA_SHARE` of the drawn area or no plausible spacing (a sliver), and
    when the anchor is in several parts (an outline OOWL returns in pieces), so another anchor is drawn.
    """
    shape = _shape(_farm_spec(rng, centre=(0.0, 0.0), turbine_choices=turbine_choices))
    gap = _corridor(rng)
    grown = anchor.buffer(gap, join_style="mitre") if gap > 0 else anchor
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    direction = np.array([np.cos(angle), np.sin(angle)])
    overlap = float(rng.uniform(*_cfg.ADJACENT_OVERLAP_RANGE))
    origin = np.asarray(anchor.centroid.coords[0])
    if grown.geom_type != "Polygon":
        return None
    reach = float(np.max(np.linalg.norm(np.asarray(grown.exterior.coords) - origin, axis=1)))
    factor, cut = 1.0, None
    for _ in range(3):
        outline = scale(shape.polygon, factor, factor, origin=(0.0, 0.0))
        low, high = 0.0, reach + float(np.max(np.linalg.norm(np.asarray(outline.exterior.coords), axis=1))) + 1.0
        for _ in range(40):  # the shortest push that clears the grown anchor
            middle = 0.5 * (low + high)
            if translate(outline, *(origin + middle * direction)).intersects(grown):
                low = middle
            else:
                high = middle
        along = np.asarray(outline.exterior.coords) @ direction
        placed = translate(outline, *(origin + (high - overlap * float(np.ptp(along))) * direction))
        cut = placed.difference(grown)
        if cut.is_empty or cut.geom_type != "Polygon" or len(cut.interiors) or cut.area > _cfg.MAX_FARM_AREA:
            return None
        factor *= float(np.sqrt(shape.spec.area / cut.area))
    if _cfg.SHAPE_GUARDS:  # a sliver: the cut kept too little of the drawn area, or no plausible spacing
        lo, hi = _cfg.SPACING_D_RANGE
        realised = shape.spec.spacing * np.sqrt(cut.area / shape.spec.area)
        if (cut.area < _cfg.ADJACENT_MIN_AREA_SHARE * shape.spec.area
                or not 0.9 * lo * shape.diameter <= realised <= 1.1 * hi * shape.diameter):
            GUARDED["sliver"] += 1
            return None
    centroid = np.asarray(cut.centroid.coords[0])
    spec = replace(shape.spec, boundary_family="cell", area=float(cut.area),
                   centre=(float(centroid[0]), float(centroid[1])), aspect=1.0, rotation=0.0, boundary_seed=0,
                   outline=tuple(map(tuple, np.asarray(cut.exterior.coords)[:-1] - centroid)),
                   spacing=float(shape.spec.spacing * np.sqrt(cut.area / shape.spec.area)))
    polygon = spec.boundary().geometry
    if _too_large(polygon):
        return None
    return spec, polygon, shape.diameter


def _keep_out(farms: list[MacroFarmSpec]) -> list[MacroFarmSpec]:
    """*farms* with `MacroFarmSpec.keep_out` set where two farms are closer than they may be.

    Of two farms closer than `minimum_gap` (`MIN_FARM_GAP_D` diameters of the
    larger rotor), which only `ADJACENT_PROBABILITY` places, the larger keeps
    its turbines out of the smaller's outline grown by `minimum_gap`, so no two
    turbines of the pair come closer than that, whatever the shapes. (Half the
    distance on each side holds only along a straight edge: near the end of a
    shared edge it let turbines come to 0.88 of it.) OOWL's `Setback` would hold
    the turbines off every edge of the farm, this holds them off the neighbour
    only. A farm that loses more than `1 - ADJACENT_KEEP_MIN_SHARE` of its area so
    redraws the scene.
    """
    polygons = [f.boundary().geometry for f in farms]
    holes: list[list] = [[] for _ in farms]
    for i in range(len(farms)):
        for j in range(i + 1, len(farms)):
            clearance = minimum_gap(farms[i].diameter, farms[j].diameter)
            if polygons[i].distance(polygons[j]) >= clearance - 1e-6:
                continue
            keeper, other = (i, j) if polygons[i].area > polygons[j].area else (j, i)
            pieces = getattr(polygons[other], "geoms", [polygons[other]])
            holes[keeper].extend((clearance, tuple(map(tuple, np.asarray(p.exterior.coords)[:-1])))
                                 for p in pieces)
    result = []
    for farm, polygon, own in zip(farms, polygons, holes):
        if not own:
            result.append(farm)
            continue
        farm = replace(farm, keep_out=tuple(own))
        try:
            kept = farm.layout_boundary().geometry.area
        except ValueError:  # OOWL refuses an outline the keep-out leaves without area: nothing kept
            kept = 0.0
        if kept < _cfg.ADJACENT_KEEP_MIN_SHARE * polygon.area:
            raise SceneSamplingError(f"a farm keeps less than {_cfg.ADJACENT_KEEP_MIN_SHARE:.0%} of its area "
                                     "clear of its neighbours")
        result.append(farm)
    return result


def crosswind_extent(spec: MacroFarmSpec, wd: float) -> float:
    """True crosswind width of a farm's boundary in the wind frame, metres.

    Uses the canonical polygon, so it accounts for the shape family, the aspect
    stretch and the orientation relative to the wind -- not just ``sqrt(area)``.
    """
    points = canonical_points(simplify_boundary(spec.boundary().geometry), wd)
    return float(np.ptp(points[:, 1]) * np.sqrt(spec.area))


def _place(centre_wind: tuple[float, float], wd: float) -> tuple[float, float]:
    """Convert a wind-frame offset from the origin into a world centre."""
    e_down, e_cross = wind_basis(wd)
    offset = centre_wind[0] * e_down + centre_wind[1] * e_cross
    return float(offset[0]), float(offset[1])


def crosswind_reach(width: float) -> float:
    """How far off-axis a source can sit and still touch the target, metres.

    Pure geometry: ``(W_target + W_source) / 2``, the sum of their half-widths.
    *width* is already that mean. No wake-model quantity enters -- wake growth
    over the separation is 0.24 km at 100 km and a typical TI, against farm
    widths of 12 km at the median, so it was dropped rather than carry an
    expansion rate that a different teacher would invalidate.
    """
    return float(width)


def _gap(rng: np.random.Generator, minimum: float, maximum: float) -> float:
    """Along-wind edge-to-edge gap for an in-line source, metres.

    Log-uniform from the pair's minimum clearance to the largest gap that
    still leaves part of the source inside the domain (`DOMAIN_UPSTREAM`,
    edge to edge), so short gaps -- where the interaction is strongest -- are
    as common per octave as long ones, and none is wasted outside the domain.
    """
    return _log_uniform(rng, minimum, max(maximum, minimum * 1.001))


def _sample_offset(
    rng: np.random.Generator, width: float, alongwind: float, is_control: bool,
    minimum_gap: float, domain: Domain, target_downwind: float, half_width: float,
) -> tuple[float, float]:
    """Sample a wind-frame ``(dx, dy)`` offset for a source farm or zone.

    Both axes are stated relative to the farms' own size: ``dx`` from an
    edge-to-edge gap beyond the combined along-wind extent (:func:`_gap`),
    ``dy`` in units of :func:`crosswind_reach`.

    Three kinds of wake-relevant placement:

    * **In line** (the bulk): gap beyond the extents, ``dy`` normal about zero,
      since the deficit has already halved by dy/W = 0.5.
    * **Interleaved** (`INTERLEAVED_FRACTION`): the source sits *within* the
      target's along-wind extent, tucked alongside it. That only fits with a
      crosswind offset near the edge of the reach, so ``dy`` is drawn there
      (`INTERLEAVED_DY_RANGE`).
    * **Controls**: downstream, or just outside the crosswind reach -- inert
      by construction, and always inside the domain.

    Membership is checked by the caller; offsets are drawn so that most land
    inside the domain in the first place (*half_width* is the source's
    crosswind half-width: it may reach in from beyond the edge).
    """
    reach = crosswind_reach(width)
    sign = float(rng.choice([-1.0, 1.0]))
    gap_max = _cfg.DOMAIN_UPSTREAM
    if is_control:
        edge = (domain.y_max if sign > 0 else -domain.y_min) + half_width
        low, high = (f * reach for f in _cfg.CONTROL_CROSSWIND_FACTOR_RANGE)
        if rng.random() < 0.5 and low < edge:
            # Just outside the reach, clipped to the domain.
            dx = -(alongwind + _gap(rng, minimum_gap, gap_max))
            dy = sign * float(rng.uniform(low, min(high, edge)))
        else:
            # Downstream, in the domain's downstream strip. With no blockage
            # in TurbOPark a downstream farm that clears the target is exactly
            # inert; the control teaches that.
            dx = target_downwind + float(rng.uniform(0.0, domain.x_max - target_downwind))
            dy = float(rng.uniform(max(-reach, domain.y_min), min(reach, domain.y_max)))
        return dx, dy

    if rng.random() < _cfg.INTERLEAVED_FRACTION:
        dx = -float(rng.uniform(0.0, 1.0)) * alongwind
        dy = sign * float(rng.uniform(*_cfg.INTERLEAVED_DY_RANGE)) * reach
        return dx, dy

    dx = -(alongwind + _gap(rng, minimum_gap, gap_max))
    # Truncated normal: resample rather than clip, so the cut-off does not
    # pile probability mass on the boundary.
    limit = _cfg.CROSSWIND_MAX_FACTOR * reach
    for _ in range(64):
        dy = float(rng.normal(0.0, _cfg.CROSSWIND_SIGMA_FACTOR * reach))
        if abs(dy) <= limit:
            break
    else:
        dy = float(rng.uniform(-limit, limit))
    return dx, dy


# ---------------------------------------------------------------------------
# Scene-level sampling
# ---------------------------------------------------------------------------


def minimum_gap(diameter_a: float, diameter_b: float) -> float:
    """Clearance two farms must keep: `MIN_FARM_GAP_D` diameters of the larger rotor."""
    return _cfg.MIN_FARM_GAP_D * max(float(diameter_a), float(diameter_b))


def _clears(candidate: ShapelyPolygon, diameter: float,
            placed: list[tuple[ShapelyPolygon, float]]) -> bool:
    """True when *candidate* neither overlaps nor comes within the pair gap of *placed*."""
    for other, other_diameter in placed:
        if candidate.intersects(other) or candidate.distance(other) < minimum_gap(diameter, other_diameter) - 1e-6:
            return False
    return True


def _build_spec(
    scene_id: int,
    seed: int,
    attempt: int,
    n_sources: int | None,
    flow: FlowConditions,
    turbine_choices: tuple[str, ...] | str | None = None,
) -> SceneSpec:
    """One attempt at a valid scene. Raises :class:`SceneSamplingError` if the
    upstream corridor saturates before every source is placed.

    The target is a single farm or, with `ZONE_TARGET_PROBABILITY`, one cell of
    a zone whose other cells become sources in place (those entirely outside
    the target's `Domain` are dropped, as CorRES would). The
    remaining sources are placed one group at a time -- a single farm, or with
    `ZONE_SOURCE_PROBABILITY` a whole zone -- each retried against the farms
    already accepted, with the pair clearance `minimum_gap`, until every
    member reaches into the domain.
    """
    rng = np.random.default_rng([seed, scene_id, attempt])

    if n_sources is None:
        weights = np.asarray(_cfg.N_NEIGHBOURS_WEIGHTS, dtype=float)
        n_sources = int(rng.choice(len(weights), p=weights / weights.sum()))
    if n_sources > _cfg.MAX_NEIGHBOURS:
        raise ValueError(f"n_sources={n_sources} exceeds MAX_NEIGHBOURS={_cfg.MAX_NEIGHBOURS}")

    lo, hi = _cfg.ZONE_CELLS_RANGE
    if n_sources >= lo - 1 and rng.random() < _cfg.ZONE_TARGET_PROBABILITY:
        zone = _draw_zone(rng, flow.wd, int(rng.integers(lo, min(hi, n_sources + 1) + 1)),
                          turbine_choices)
        index = int(rng.integers(len(zone.members)))
        ox, oy = zone.offsets[index]
        placed_zone = zone.at((-ox, -oy))
        target_spec, target_polygon, target_d = placed_zone[index]
        target = zone.members[index]
        neighbours = [m for i, m in enumerate(placed_zone) if i != index]
    else:
        target = _draw_farm(rng, flow.wd, turbine_choices).members[0]
        target_spec, target_polygon, target_d = (*target.at((0.0, 0.0)), target.diameter)
        neighbours = []
    target_group = _group([target], [(0.0, 0.0)], flow.wd)
    domain = Domain.around(target_group)
    area = domain.polygon(flow.wd)

    # The target's own zone: every cell is placed, since the zone's farms
    # exist either way, but only those reaching into the domain are sources.
    placed = [(target_polygon, target_d)] + [(p, d) for _, p, d in neighbours]
    sources: list[MacroFarmSpec] = [s for s, p, _ in neighbours if p.intersects(area)]
    while len(sources) < n_sources:
        remaining = n_sources - len(sources)
        is_control = bool(rng.random() < _cfg.CONTROL_FRACTION)
        use_zone = remaining >= lo and rng.random() < _cfg.ZONE_SOURCE_PROBABILITY
        if _cfg.ADJACENT_PROBABILITY > 0 and not use_zone and rng.random() < _cfg.ADJACENT_PROBABILITY:
            spec, polygon, diameter = _place_adjacent(rng, placed, area, turbine_choices, scene_id, attempt)
            placed.append((polygon, diameter))
            sources.append(spec)
            continue
        for position_attempt in range(_cfg.MAX_SCENE_ATTEMPTS):
            # Redraw the shape periodically: a large farm that does not fit
            # beside the ones already down cannot be rescued by more positions.
            if position_attempt % _cfg.RESHAPE_EVERY == 0:
                group = (_draw_zone(rng, flow.wd, int(rng.integers(lo, min(hi, remaining) + 1)),
                                    turbine_choices)
                         if use_zone else _draw_farm(rng, flow.wd, turbine_choices))
                width = 0.5 * (target_group.crosswind_width + group.crosswind_width)
                alongwind = target_group.upwind + group.downwind
                gap_floor = minimum_gap(target_d, group.diameter)
            dx, dy = _sample_offset(rng, width, alongwind, is_control, gap_floor, domain,
                                    target_group.downwind, 0.5 * group.crosswind_width)
            members = group.at(_place((dx, dy), flow.wd))
            if len(members) > remaining or not all(p.intersects(area) for _, p, _ in members):
                continue
            if all(_clears(p, d, placed) for _, p, d in members):
                placed.extend((p, d) for _, p, d in members)
                sources.extend(s for s, _, _ in members)
                break
        else:
            raise SceneSamplingError(
                f"scene {scene_id} attempt {attempt}: could not place source "
                f"{len(sources) + 1} of {n_sources} in "
                f"{_cfg.MAX_SCENE_ATTEMPTS} attempts"
            )

    if _cfg.ADJACENT_PROBABILITY > 0:
        target_spec, *rest = _keep_out([target_spec, *sources])
        sources = rest
    return SceneSpec(
        scene_id=scene_id, target=target_spec, sources=tuple(sources), flow=flow
    )


def _place_adjacent(
    rng: np.random.Generator, placed: list[tuple[ShapelyPolygon, float]], area: ShapelyPolygon,
    turbine_choices, scene_id: int, attempt: int,
) -> tuple[MacroFarmSpec, ShapelyPolygon, float]:
    """A source beside a farm already placed (`_adjacent`), reaching into the domain *area*.

    The anchor is drawn uniformly among the farms placed. The new farm meets
    its anchor at the drawn gap and keeps `minimum_gap` from every other farm.
    """
    for _ in range(_cfg.MAX_SCENE_ATTEMPTS):
        index = int(rng.integers(len(placed)))
        found = _adjacent(rng, placed[index][0], turbine_choices)
        if found is None:
            continue
        spec, polygon, diameter = found
        anchor = placed[index][0]
        if not polygon.intersects(area) or polygon.intersection(anchor).area > 1e-6 * polygon.area:
            continue
        if _clears(polygon, diameter, [p for k, p in enumerate(placed) if k != index]):
            return spec, polygon, diameter
    raise SceneSamplingError(f"scene {scene_id} attempt {attempt}: no farm beside a placed farm in "
                             f"{_cfg.MAX_SCENE_ATTEMPTS} attempts")


def sample_scene(
    scene_id: int,
    seed: int,
    n_sources: int | None = None,
    flow: FlowConditions | None = None,
    turbine_choices: tuple[str, ...] | str | None = None,
) -> SceneSpec:
    """Sample one valid :class:`~.scene.SceneSpec`.

    A scene can saturate legitimately: five farms of up to 400 km^2, some
    elongated to 40 x 10 km, do not always fit in a 50 km upstream corridor
    one farm-width wide. When that happens the **whole scene** is redrawn from
    a fresh sub-seed -- new target, new shapes -- rather than the source count
    being quietly reduced, which would bias the neighbour-count distribution.

    Scene ``i`` still depends only on ``(seed, i)``, because the retry index
    feeds the seed sequence deterministically.
    """
    flow = FlowConditions() if flow is None else flow
    last: SceneSamplingError | None = None
    for attempt in range(_cfg.MAX_SCENE_RESAMPLES):
        try:
            return _build_spec(
                scene_id, seed, attempt, n_sources, flow, turbine_choices
            )
        except SceneSamplingError as exc:
            last = exc
    raise SceneSamplingError(
        f"scene {scene_id}: no valid scene in {_cfg.MAX_SCENE_RESAMPLES} resamples; "
        f"last failure: {last}"
    )


def sample_realised_scene(
    scene_id: int,
    seed: int,
    n_sources: int | None = None,
    flow: FlowConditions | None = None,
    turbine_choices: tuple[str, ...] | str | None = None,
) -> RealisedScene:
    """Sample a scene and generate its hidden turbine layouts.

    Both failure modes -- a saturated scene and an OOWL layout infeasibility --
    advance the same attempt counter and redraw the whole scene, so a
    generation failure never silently changes the requested turbine count or
    neighbour count. This is the brief's "prefer controlled resampling over
    catching errors and silently continuing".
    """
    flow = FlowConditions() if flow is None else flow
    last: Exception | None = None
    for attempt in range(_cfg.MAX_SCENE_RESAMPLES):
        try:
            return realise_scene(
                _build_spec(scene_id, seed, attempt, n_sources, flow, turbine_choices)
            )
        except (FarmGenerationError, SceneSamplingError) as exc:
            last = exc
    raise SceneSamplingError(
        f"scene {scene_id}: no realisable scene in {_cfg.MAX_SCENE_RESAMPLES} "
        f"resamples; last failure: {last}"
    )


def sample_scenes(
    n_scenes: int,
    seed: int,
    n_sources: int | None = None,
    flow: FlowConditions | None = None,
    start: int = 0,
):
    """Yield *n_scenes* realised scenes, indexed from *start*.

    Scene ``i`` depends only on ``(seed, i)``, so the stream can be sharded and
    regenerated in any order.
    """
    for scene_id in range(start, start + n_scenes):
        yield sample_realised_scene(scene_id, seed, n_sources, flow)
