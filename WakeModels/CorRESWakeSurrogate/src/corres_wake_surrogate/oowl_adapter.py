"""OOWL is the single authority for farm geometry and turbine layouts.

The critical distinction this module enforces:

* a **macro farm** -- boundary polygon, area, turbine count, world position --
  is what the surrogate is allowed to see;
* a **hidden micro layout** -- the individual turbine coordinates -- is what
  PyWake is given and the surrogate never sees.

:class:`MacroFarmSpec` is the reproducible description of a farm: shape family,
layout family, area, turbine count, centre, aspect ratio, orientation and the
two seeds. :func:`realise_farm` turns one into a :class:`RealisedFarm`, which
carries the turbine positions. Only ``RealisedFarm.macro`` ever reaches a
feature encoder.

Works with two OOWL APIs (`OOWL_API`): the pinned commit 01da2fb, with which
the datasets up to rans_v3's first draw were made and with which this module's
output is unchanged, and the released 0.1.0. Both report ``__version__``
"0.1.0", so the API is detected from ``oowl.Sampler``'s signature, here and
nowhere else; every call that differs branches on it (`area_for_spacing`,
`_removal`, `_relaxation`, `_boundary_grid`, `_placed_count`).
The entry point is ``oowl.Sampler(boundary, layout, seed=...).sample()``,
which returns a tuple of scenarios and produces an exact turbine count.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field, replace

import numpy as np
import oowl
from oowl import boundaries as B
from oowl import layouts as L
from oowl import modifiers as M
from oowl.boundaries import modifiers as BM
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from . import config as _cfg
from .polygon_canonical import SimplifiedBoundary, simplify_boundary

# Which OOWL API is installed: "01da2fb" (the pinned commit: ``Sampler(spacing=)``,
# modifiers' ``type=``, a removal placing on top of the layout's count) or "0.1.0"
# (the release: ``Sampler(density=)``, ``method=``, the count left after the modifiers).
OOWL_API = "0.1.0" if "density" in inspect.signature(oowl.Sampler).parameters else "01da2fb"

__all__ = [
    "BOUNDARY_FAMILIES",
    "LAYOUT_FAMILIES",
    "DIVERSIFIED_LAYOUT_FAMILIES",
    "OOWL_API",
    "RECIPE_FAMILIES",
    "FarmGenerationError",
    "LAYOUT_MODIFIERS",
    "MacroFarmSpec",
    "RealisedFarm",
    "area_for_spacing",
    "oowl_source_hash",
    "base_shape",
    "build_boundary",
    "layout_variant",
    "outline_extent",
    "realise_farm",
]


def _removal(n_remove: int, seed: int, markov_penalty: float | None = None):
    """``TurbineRemoval`` of *n_remove* turbines: random, or row runs (``markov``) with a penalty."""
    if markov_penalty is None:
        return M.TurbineRemoval(n_remove, seed=seed)
    key = "type" if OOWL_API == "01da2fb" else "method"
    return M.TurbineRemoval(n_remove, transition_penalty=markov_penalty, seed=seed, **{key: "markov"})


def _relaxation(kind: str | None = None, **kwargs):
    """``Relaxation`` of *kind* (repulsion or gaussian; OOWL's default when None)."""
    if kind is not None:
        kwargs["type" if OOWL_API == "01da2fb" else "method"] = kind
    return M.Relaxation(**kwargs)


def _placed_count(n_turbines: int, n_removed: int) -> int:
    """The count a layout is given so *n_turbines* remain after removing *n_removed*.

    01da2fb's count is what the layout places, the removal then drops some;
    0.1.0's count is what is left, and the layout places the dropped ones on top.
    """
    return n_turbines + n_removed if OOWL_API == "01da2fb" else n_turbines


def _boundary_grid(n_turbines: int, boundary_fraction: float, min_spacing: float | None, seed: int):
    """``BoundaryGrid`` of a fixed count kept *min_spacing* apart.

    01da2fb takes the minimum as a constraint on ring and grid. 0.1.0 has no
    such constraint for a fixed count (its ``density`` minimum sets the count);
    it keeps the widest closest pair of its tries, and `_realise_layout`
    rejects a layout below *min_spacing* as for every family.
    """
    if OOWL_API == "01da2fb":
        return L.BoundaryGrid(n_turbines=n_turbines, boundary_fraction=boundary_fraction,
                              minimum_spacing=min_spacing, seed=seed)
    return L.BoundaryGrid(n_turbines=n_turbines, boundary_fraction=boundary_fraction, seed=seed)


def oowl_source_hash() -> str:
    """A short hash of the installed OOWL source, recorded in dataset provenance.

    OOWL is developed alongside this project, and Sophia once ran a copy two
    weeks behind the workstation's while both reported version 0.1.0; layouts
    and sizing differed silently. Hashing the source (every ``.py`` file,
    sorted by path) identifies the exact code without needing git on the node.
    """
    import hashlib
    from pathlib import Path

    root = Path(oowl.__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


class FarmGenerationError(RuntimeError):
    """Raised when OOWL cannot produce a usable farm for a spec."""


# ---------------------------------------------------------------------------
# Shape families
#
# Every family is generated by OOWL at unit area and centred on the origin. The
# adapter then applies an area-preserving aspect stretch and a rotation, and
# hands the result back to OOWL as a `boundaries.Polygon` with the requested
# area and centre so that OOWL re-normalises the geometry and places the
# turbines. This keeps OOWL as the geometry authority while giving us the
# independent control over aspect ratio and orientation that the brief's
# shape-dependence experiments need.
#
# `Annulus` is deliberately excluded: it is a genuine multiply-connected
# footprint, and a 16-point exterior representation cannot express its hole.
# ---------------------------------------------------------------------------

BOUNDARY_FAMILIES: tuple[str, ...] = (
    "rectangle",
    "ellipse",
    "regular_polygon",
    "random_radial",
    "smooth_blob",
    "fourier",
    "offshore",
)

# Layout families restricted to those OOWL places at a buildable density.
# Measured minimum turbine spacing for a 60-turbine, 60 km^2 farm, in rotor
# diameters of the DTU10MW (D = 178.3 m):
#
#   grid 6.3   circular 5.4   contour 4.4-5.3   poisson_disc 4.4-4.9
#   delaunay 4.3   sunflower 3.2   perimeter 2.4
#
# Excluded: uniform (0.5-0.9 D), boundary_grid (1.4-1.7 D), sobol (1.3-2.3 D).
# Those clump turbines closer than a rotor diameter, which is not a farm anyone
# would build and would make the teacher labels meaningless.
LAYOUT_FAMILIES: tuple[str, ...] = (
    "grid",
    "poisson_disc",
    "sunflower",
    "circular",
    "delaunay",
    "perimeter",
)

# Diversifications of the above, built from the same OOWL algorithms with their
# shape parameters driven by the layout seed instead of left at the defaults.
# They exist because the defaults make each family a single *fixed* point
# pattern: `Grid` at `rotation=0` is always an axis-aligned square lattice, so
# every grid farm in a dataset meets the wind at an orientation set by the wind
# direction alone. Randomising rotation -- and, for `grid_hex`, using the 60 deg
# staggered lattice a real farm is more likely to use -- turns the discrete
# families into continuous distributions at no cost in buildability
# (0 % below the 2 D floor, measured over 215 farms each).
#
# Excluded after the same screening: `contour` (26.5 % below 2 D) and
# `boundary_grid` (34.0 %), both worse than `perimeter`; `string` needs an
# explicit string count rather than a turbine count.
DIVERSIFIED_LAYOUT_FAMILIES: tuple[str, ...] = (
    "grid_hex",
    "grid_rotated",
    "sunflower_rotated",
    "circular_rotated",
)

# Layout recipes (`config.LAYOUT_RECIPES`, FarmFieldSurrogate's FF_LAYOUT_RECIPES):
# CorRESCaseStudy's demo recipes (scripts/demo_check.py ``RECIPES``) in this
# OOWL's API, each an algorithm with its own modifiers and shape parameters
# drawn from the layout seed (`_recipe`), and the rotated rings of
# `circular_rotated`. `layout_plan` draws one per farm and realisation,
# uniformly, instead of cycling `GENERATION_LAYOUT_FAMILIES`. Farms are sized
# for a grid at their spacing, so at tight spacings the irregular recipes
# often miss the 2 D floor and `realise_farm` falls back to `grid_hex`
# (22 Oct, 41 farms each with the cluster's OOWL: contour 39 %, boundary_grid
# 10 %, delaunay 10 %, the others none).
RECIPE_FAMILIES: tuple[str, ...] = (
    "grid_noise",
    "grid_rows_removed",
    "boundary_grid",
    "poisson_disc_relaxed",
    "sunflower_relaxed",
    "contour",
    "delaunay",
    "circular_rotated",
)
RECIPE_REMOVED_SHARE = 0.15  # grid_rows_removed: share of the placed grid removed

_N_SIDES_RANGE = (5, 8)  # regular_polygon
_N_VERTICES_RANGE = (6, 11)  # random_radial


def base_shape(family: str, seed: int) -> ShapelyPolygon:
    """Unit-area, origin-centred base polygon of *family*, from OOWL."""
    rng = np.random.default_rng(seed)
    if family == "rectangle":
        boundary = B.Rectangle(1.0, 1.0, area=1.0, center=(0.0, 0.0))
    elif family == "ellipse":
        boundary = B.Ellipse(1.0, 1.0, area=1.0, center=(0.0, 0.0))
    elif family == "regular_polygon":
        n_sides = int(rng.integers(*_N_SIDES_RANGE, endpoint=True))
        boundary = B.RegularPolygon(n_sides, area=1.0, center=(0.0, 0.0))
    elif family == "random_radial":
        n_vertices = int(rng.integers(*_N_VERTICES_RANGE, endpoint=True))
        boundary = B.RandomRadialPolygon(n_vertices, area=1.0, center=(0.0, 0.0), seed=seed)
    elif family == "smooth_blob":
        boundary = B.SmoothBlob(area=1.0, center=(0.0, 0.0), seed=seed)
    elif family == "fourier":
        boundary = B.FourierPolygon(area=1.0, center=(0.0, 0.0), rotation=0.0, seed=seed)
    elif family == "offshore":
        boundary = B.OffshorePolygon(area=1.0, center=(0.0, 0.0), rotation=0.0, seed=seed)
    else:
        raise ValueError(f"unknown boundary family {family!r}; expected one of {BOUNDARY_FAMILIES}")

    geometry = boundary.geometry
    if geometry.geom_type != "Polygon":
        geometry = max(geometry.geoms, key=lambda p: p.area)
    return geometry


def build_boundary(
    family: str,
    area: float,
    centre: tuple[float, float] | np.ndarray,
    aspect: float,
    rotation: float,
    seed: int,
    outline: tuple | np.ndarray | None = None,
) -> B.Boundary:
    """An OOWL boundary of *family* with the requested area, centre and pose.

    The aspect stretch is area preserving (``x`` by ``sqrt(aspect)``, ``y`` by
    ``1/sqrt(aspect)``), then the shape is rotated by *rotation* degrees
    counter-clockwise in the world frame, and OOWL re-normalises the area and
    centres the result exactly.

    *outline* (family ``"cell"``) gives the exterior explicitly, relative to
    its centroid, for shapes no family parameters can reproduce: the cells of
    a partitioned zone. Aspect, rotation and seed are then ignored.
    """
    centre = (float(centre[0]), float(centre[1]))
    if outline is not None:
        return B.Polygon(np.asarray(outline, dtype=float), area=float(area), center=centre)
    if aspect <= 0:
        raise ValueError(f"aspect must be positive, got {aspect}")
    shape = base_shape(family, seed)
    root = float(np.sqrt(aspect))
    shape = affinity.scale(shape, xfact=root, yfact=1.0 / root, origin=(0.0, 0.0))
    if rotation:
        shape = affinity.rotate(shape, float(rotation), origin=(0.0, 0.0))
    coords = np.asarray(shape.exterior.coords, dtype=float)[:-1]
    return B.Polygon(coords, area=float(area), center=centre)


def setback_polygon(geometry, distance: float) -> tuple[ShapelyPolygon | None, int]:
    """*geometry* offset inward by *distance* metres (a shapely negative buffer): its largest part and how many
    parts the offset left, or ``(None, 0)`` when nothing is left (`MacroFarmSpec.setback`)."""
    inner = geometry.buffer(-float(distance))
    if inner.is_empty or inner.area <= 0.0:
        return None, 0
    parts = [p for p in getattr(inner, "geoms", [inner]) if p.area > 0.0]
    return max(parts, key=lambda p: p.area), len(parts)


def outline_extent(polygon: ShapelyPolygon) -> tuple[float, float]:
    """``(length, aspect)`` of a farm outline, for `config.MAX_FARM_LENGTH` / `MAX_FARM_ASPECT`.

    *aspect* is OOWL's `oowl.metrics.aspect_ratio` (the square root of the
    ratio of the position covariance's eigenvalues) of turbines filling the
    outline uniformly: the outline's own area covariance, exact from its
    vertices, so the same with either OOWL API and before any layout exists.
    *length* is the outline's extent along the long principal axis of that
    covariance, metres. A multipart outline is measured by its largest part.
    """
    if polygon.geom_type != "Polygon":
        polygon = max(polygon.geoms, key=lambda p: p.area)
    ring = np.asarray(polygon.exterior.coords, dtype=float)
    ring = ring - ring[:-1].mean(axis=0)
    x, y = ring[:-1, 0], ring[:-1, 1]
    xn, yn = ring[1:, 0], ring[1:, 1]
    cross = x * yn - xn * y
    area = cross.sum() / 2.0
    cx = ((x + xn) * cross).sum() / (6.0 * area)
    cy = ((y + yn) * cross).sum() / (6.0 * area)
    sxx = ((x * x + x * xn + xn * xn) * cross).sum() / (12.0 * area) - cx * cx
    syy = ((y * y + y * yn + yn * yn) * cross).sum() / (12.0 * area) - cy * cy
    sxy = ((x * yn + 2.0 * x * y + 2.0 * xn * yn + xn * y) * cross).sum() / (24.0 * area) - cx * cy
    values, vectors = np.linalg.eigh(np.array([[sxx, sxy], [sxy, syy]]))
    length = float(np.ptp(ring @ vectors[:, 1]))
    return length, float(np.sqrt(values[1] / values[0]))


def area_for_spacing(boundary: B.Boundary, n_turbines: int, spacing: float, seed: int) -> float:
    """Area at which *n_turbines* on a regular grid have closest pair *spacing*.

    OOWL's sizing at a closest-pair spacing: draw the grid in *boundary* at
    area ``n s^2``, then scale boundary and layout together until the closest
    pair is *spacing*. With 01da2fb that is ``oowl.Sampler(..., spacing=s)``.
    0.1.0 names it ``density={"minimum_spacing": s}`` but sizes only a
    boundary without its own size, and a `B.Polygon` always has one (its
    vertices are metres), so the same two steps are taken here. A grid is used
    because its closest pair IS its typical spacing; irregular families would
    inflate the area by up to x3 for the same closest pair, and area would then
    record the hidden layout family. One turbine has no pair, so it gets
    ``spacing ** 2``.
    """
    if n_turbines < 2:
        return float(spacing) ** 2
    layout = L.Grid(n_turbines=int(n_turbines))
    try:
        if OOWL_API == "01da2fb":
            farm = oowl.Sampler(boundary, layout, spacing=float(spacing), seed=seed).sample()[0]
            return float(farm.boundary.area)
        drawn_area = int(n_turbines) * float(spacing) ** 2
        drawn = B.Polygon(np.asarray(boundary.geometry.exterior.coords, dtype=float)[:-1],
                          area=drawn_area, center=(0.0, 0.0))
        positions = np.asarray(oowl.Sampler(drawn, layout, seed=seed).sample()[0].positions, dtype=float)
    except Exception as exc:
        raise FarmGenerationError(f"OOWL could not size {n_turbines} turbines at "
                                  f"{spacing:.0f} m: {type(exc).__name__}: {exc}") from exc
    delta = positions[:, None, :] - positions[None, :, :]
    distance = np.hypot(delta[..., 0], delta[..., 1])
    np.fill_diagonal(distance, np.inf)
    return drawn_area * (float(spacing) / float(distance.min())) ** 2


# Layout modifiers, appended to a family name as ``+remove``, ``+relax``,
# ``+noise`` (e.g. ``"poisson_disc+remove+noise"``). Encoding them in the name
# keeps every existing API a list of family strings, puts them in provenance
# for free, and leaves plain names -- every dataset so far -- byte-identical.
LAYOUT_MODIFIERS: tuple[str, ...] = ("remove", "relax", "noise")


def layout_variant(family: str, seed: int) -> str:
    """*family* with modifiers drawn from *seed* at the configured rates."""
    rng = np.random.default_rng([seed, 5503])
    rates = (_cfg.LAYOUT_REMOVAL_PROBABILITY, _cfg.LAYOUT_RELAXATION_PROBABILITY,
             _cfg.LAYOUT_NOISE_PROBABILITY)
    chosen = [name for name, rate in zip(LAYOUT_MODIFIERS, rates) if rng.random() < rate]
    return "+".join([family, *chosen])


def _modifiers(
    names: list[str], n_turbines: int, seed: int, base: str, min_spacing: float | None
) -> tuple[int, list]:
    """(count the base layout is given, OOWL modifiers) for *names* (`_placed_count`).

    Row-correlated removal is only offered on the grid families, the only
    ones OOWL supports it on; position noise keeps *min_spacing*, so it never
    produces a layout the density check then rejects.
    """
    rng = np.random.default_rng([seed, 5502])
    extra, modifiers = 0, []
    for name in names:
        if name == "remove":
            # Place more, then remove: the count stays exact and the gaps sit
            # where a real farm loses positions (seabed, cables, wrecks).
            if n_turbines < _cfg.LAYOUT_REMOVAL_MIN_TURBINES:
                continue
            extra = max(1, int(round(rng.uniform(*_cfg.LAYOUT_REMOVAL_FRACTION_RANGE) * n_turbines)))
            if not base.startswith("grid") or rng.random() < 0.5:
                modifiers.append(_removal(extra, seed))
            else:  # correlated: whole runs of a row go together
                modifiers.append(_removal(extra, seed, markov_penalty=1.0))
        elif name == "relax":
            modifiers.append(_relaxation(str(rng.choice(["repulsion", "gaussian"])), max_iterations=50, seed=seed))
        elif name == "noise":
            modifiers.append(M.PositionNoise(float(rng.uniform(*_cfg.LAYOUT_NOISE_SD_RANGE)),
                                             minimum_spacing=min_spacing, seed=seed))
        else:
            raise ValueError(f"unknown layout modifier {name!r}; expected {LAYOUT_MODIFIERS}")
    return _placed_count(n_turbines, extra), modifiers


def _layout(family: str, n_turbines: int, seed: int, min_spacing: float | None = None):
    """OOWL layout algorithm of *family* sized to an exact turbine count.

    The six shipped families use OOWL's defaults, so they stay byte-identical
    for any dataset already generated. The diversified variants derive their
    shape parameters from *seed*, which is the farm's layout seed and therefore
    already varies per realisation. A ``+modifier`` suffix (`layout_variant`)
    appends OOWL layout modifiers. A recipe (`RECIPE_FAMILIES`) brings its own.
    """
    base, *names = family.split("+")
    if names:
        placed, modifiers = _modifiers(names, n_turbines, seed, base, min_spacing)
        layout = _base_layout(base, placed, seed)
        return layout.modify(*modifiers) if modifiers else layout
    if base in RECIPE_FAMILIES and base not in LAYOUT_FAMILIES + DIVERSIFIED_LAYOUT_FAMILIES:
        return _recipe(base, n_turbines, seed, min_spacing)
    return _base_layout(base, n_turbines, seed)


def _recipe(family: str, n_turbines: int, seed: int, min_spacing: float | None):
    """The OOWL layout of recipe *family*, its parameters drawn from *seed*.

    As CorRESCaseStudy's demo recipes. Rows are removed from a grid placed
    larger, so the count stays exact. Position noise keeps *min_spacing*.
    """
    rng = np.random.default_rng([seed, 5504])
    if family == "grid_noise":
        return L.Grid(n_turbines=n_turbines, rotation=float(rng.uniform(0.0, 180.0)),
                      spacing_ratio=float(rng.uniform(0.7, 1.5)), lattice_angle=float(rng.uniform(60.0, 90.0)),
                      seed=seed).modify(M.PositionNoise(0.05, minimum_spacing=min_spacing, seed=seed))
    if family == "grid_rows_removed":
        placed = int(round(n_turbines / (1.0 - RECIPE_REMOVED_SHARE)))
        layout = L.Grid(n_turbines=_placed_count(n_turbines, placed - n_turbines),
                        rotation=float(rng.uniform(0.0, 180.0)), seed=seed)
        if placed == n_turbines:
            return layout
        return layout.modify(_removal(placed - n_turbines, seed, markov_penalty=2.5))
    if family == "boundary_grid":  # minimum_spacing: 37 % of farms below 2 D without it, 10 % with
        return _boundary_grid(n_turbines, float(rng.uniform(0.3, 0.6)), min_spacing, seed)
    if family == "poisson_disc_relaxed":
        return L.PoissonDisc(n_turbines=n_turbines, seed=seed).modify(M.Relaxation(seed=seed))
    if family == "sunflower_relaxed":
        return L.Sunflower(n_turbines=n_turbines, rotation=float(rng.uniform(0.0, 360.0)),
                           seed=seed).modify(M.Relaxation(seed=seed))
    if family == "contour":
        return L.Contour(n_turbines=n_turbines, seed=seed)
    raise ValueError(f"unknown layout recipe {family!r}, expected one of {RECIPE_FAMILIES}")


def _base_layout(family: str, n_turbines: int, seed: int):
    """The unmodified OOWL layout algorithm of *family*."""
    if family == "grid":
        return L.Grid(n_turbines=n_turbines, seed=seed)
    if family == "poisson_disc":
        return L.PoissonDisc(n_turbines=n_turbines, seed=seed)
    if family == "sunflower":
        return L.Sunflower(n_turbines=n_turbines, seed=seed)
    if family == "circular":
        return L.Circular(n_turbines=n_turbines, seed=seed)
    if family == "delaunay":
        return L.Delaunay(n_turbines=n_turbines, seed=seed)
    if family == "perimeter":
        return L.Perimeter(n_turbines=n_turbines, seed=seed)

    # A separate stream from the one OOWL itself consumes, so the pose is
    # reproducible without perturbing the algorithm's own sampling.
    rng = np.random.default_rng([seed, 5501])
    rotation = float(rng.uniform(0.0, 180.0))
    if family == "grid_hex":
        # 60 deg lattice: the staggered/hexagonal arrangement, not a square one.
        return L.Grid(
            n_turbines=n_turbines, lattice_angle=60.0, rotation=rotation, seed=seed
        )
    if family == "grid_rotated":
        return L.Grid(
            n_turbines=n_turbines,
            rotation=rotation,
            spacing_ratio=float(rng.uniform(0.7, 1.4)),
            seed=seed,
        )
    if family == "sunflower_rotated":
        return L.Sunflower(n_turbines=n_turbines, rotation=rotation, seed=seed)
    if family == "circular_rotated":
        return L.Circular(
            n_turbines=n_turbines,
            rotation=rotation,
            spacing_ratio=float(rng.uniform(0.8, 1.3)),
            seed=seed,
        )
    raise ValueError(
        f"unknown layout family {family!r}; expected one of "
        f"{LAYOUT_FAMILIES + DIVERSIFIED_LAYOUT_FAMILIES}"
    )


# ---------------------------------------------------------------------------
# Specs and realisations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MacroFarmSpec:
    """Fully reproducible description of one farm.

    Everything here is *macro* except the two seeds, which select the hidden
    micro layout. Storing this makes any farm in the dataset replayable.
    """

    boundary_family: str
    layout_family: str
    area: float
    n_turbines: int
    centre: tuple[float, float]
    aspect: float
    rotation: float
    boundary_seed: int
    layout_seed: int
    # Either a name in `turbines.TURBINE_TYPES` or a `TurbineType` object. The
    # object form is what lets every farm have its OWN turbine, so the
    # surrogate cannot memorise a finite set of types.
    turbine_type: object = _cfg.TURBINE
    # Explicit exterior relative to the centroid, for zone cells (family
    # "cell"); None for every parametric family.
    outline: tuple | None = None
    # Closest-pair spacing the farm was sized for, metres. Provenance only:
    # it is not a model input and not needed to rebuild the farm.
    spacing: float | None = None
    # Areas the turbines keep out of, world metres: ``(distance, neighbour
    # exterior)`` pairs, the neighbour's outline grown by the distance
    # (`config.ADJACENT_PROBABILITY`). None for every farm of earlier datasets.
    keep_out: tuple | None = None
    # Distance the turbines keep inside the outline, metres: they are placed in
    # the outline offset inward by it (`setback_polygon`, its largest part), while
    # the farm's polygon stays its whole outline (WakeData's rotor containment,
    # WD_CONTAINMENT_SHARE). None for every farm of earlier datasets.
    setback: float | None = None

    def boundary(self) -> B.Boundary:
        """This farm's OOWL boundary."""
        return build_boundary(self.boundary_family, self.area, self.centre, self.aspect,
                              self.rotation, self.boundary_seed, self.outline)

    def layout_boundary(self) -> B.Boundary:
        """The boundary the turbines are placed in: :meth:`boundary` offset inward by `setback`, less `keep_out`."""
        boundary = self.boundary()
        if self.setback:
            inner, _ = setback_polygon(boundary.geometry, self.setback)
            if inner is None:
                raise FarmGenerationError(f"a setback of {self.setback:.0f} m leaves nothing of the outline")
            boundary = B.Polygon(np.asarray(inner.exterior.coords, dtype=float)[:-1],
                                 [np.asarray(h.coords, dtype=float)[:-1] for h in inner.interiors] or None)
        if not self.keep_out:
            return boundary
        holes = [ShapelyPolygon(exterior).buffer(distance, join_style="mitre")
                 for distance, exterior in self.keep_out]
        return boundary.modify(BM.ExclusionZones(holes))

    @property
    def turbine(self):
        """This farm's turbine, resolving a name through the registry."""
        from .turbines import TurbineType
        from .turbines import turbine_type as _lookup

        value = self.turbine_type
        return value if isinstance(value, TurbineType) else _lookup(value)

    @property
    def turbine_name(self) -> str:
        return str(self.turbine.name)

    @property
    def diameter(self) -> float:
        """Rotor diameter of this farm's turbine, metres."""
        return float(self.turbine.diameter)

    @property
    def hub_height(self) -> float:
        return float(self.turbine.hub_height)

    def with_layout(self, layout_family: str, layout_seed: int) -> "MacroFarmSpec":
        """The same macro farm with a different hidden layout realisation.

        This is the operation the Phase 3 layout-noise diagnostic is built on:
        it changes ``L`` while leaving ``X`` bit-for-bit identical.
        """
        return replace(self, layout_family=layout_family, layout_seed=layout_seed)

    def as_record(self) -> dict[str, object]:
        """JSON-compatible provenance record."""
        return {
            "boundary_family": self.boundary_family,
            "layout_family": self.layout_family,
            "area": float(self.area),
            "n_turbines": int(self.n_turbines),
            "centre_x": float(self.centre[0]),
            "centre_y": float(self.centre[1]),
            "aspect": float(self.aspect),
            "rotation": float(self.rotation),
            "boundary_seed": int(self.boundary_seed),
            "layout_seed": int(self.layout_seed),
            # The whole turbine, not just a name: with a unique turbine per
            # farm there is no registry entry a name could point back to.
            "turbine": self.turbine.as_record(),
            **({} if self.outline is None
               else {"outline": [[float(x), float(y)] for x, y in self.outline]}),
            **({} if self.spacing is None else {"spacing": float(self.spacing)}),
            **({} if self.keep_out is None
               else {"keep_out": [[float(d), [[float(x), float(y)] for x, y in e]] for d, e in self.keep_out]}),
            **({} if self.setback is None else {"setback": float(self.setback)}),
        }


@dataclass(frozen=True)
class RealisedFarm:
    """A farm with both its macro description and its hidden turbine layout.

    Attributes
    ----------
    spec
        The reproducible description.
    polygon
        The realised boundary as a shapely ``Polygon``, world metres.
    positions
        ``(N, 2)`` turbine coordinates in world metres. **Hidden variable.**
        Passed to PyWake; never to a feature encoder.
    simplified
        Wind-independent canonical geometry of :attr:`polygon`.
    """

    spec: MacroFarmSpec
    polygon: ShapelyPolygon
    positions: np.ndarray = field(repr=False)
    simplified: SimplifiedBoundary = field(repr=False)

    @property
    def n_turbines(self) -> int:
        return int(len(self.positions))

    @property
    def area(self) -> float:
        """Physical farm area, square metres. A macro quantity."""
        return self.simplified.area

    @property
    def centroid(self) -> np.ndarray:
        """Boundary centroid in world metres. A macro quantity."""
        return self.simplified.centroid

    def min_spacing(self) -> float:
        """Smallest centre-to-centre turbine distance, metres."""
        if len(self.positions) < 2:
            return np.inf
        delta = self.positions[:, None, :] - self.positions[None, :, :]
        dist = np.hypot(delta[..., 0], delta[..., 1])
        np.fill_diagonal(dist, np.inf)
        return float(dist.min())


def realise_farm(spec: MacroFarmSpec, min_spacing: float | None = None) -> RealisedFarm:
    """Generate the boundary and the hidden turbine layout for *spec*.

    Parameters
    ----------
    spec
        The farm description.
    min_spacing
        Reject a layout if any two turbines are closer than this, in metres.
        Defaults to ``config.MIN_TURBINE_SPACING_D`` rotor diameters of **this
        farm's own turbine**, so a V52 farm is allowed to be far denser in
        metres than a DTU10MW one.

    A farm is sized for a regular grid at its spacing, so at tight spacings
    the irregular families and the turbine-removal variant cannot fit the
    count. Rather than lose the whole scene realisation to one farm, the
    layout falls back in a fixed order: the planned family, the same family
    without modifiers, then ``grid_hex``, ``grid_rotated`` and finally the
    plain ``grid`` a single farm was sized with (`area_for_spacing`), which
    fits by construction even in a sliver of an outline. The order is
    deterministic, so a recorded plan replays to the same layouts, and the
    family actually used is on the returned ``spec``. Dense real farms are
    grids too.

    Raises
    ------
    FarmGenerationError
        If no layout in the fallback order fits. Callers resample.
    """
    if min_spacing is None:
        min_spacing = _cfg.MIN_TURBINE_SPACING_D * spec.diameter
    base, *names = spec.layout_family.split("+")
    # Validate before falling back, or a misspelt family would silently
    # become a grid.
    families = LAYOUT_FAMILIES + DIVERSIFIED_LAYOUT_FAMILIES + RECIPE_FAMILIES
    if base not in families or not set(names) <= set(LAYOUT_MODIFIERS):
        raise FarmGenerationError(
            f"unknown layout family {spec.layout_family!r}; expected one of "
            f"{families}, optionally with "
            f"+{'/+'.join(LAYOUT_MODIFIERS)}"
        )
    order = list(dict.fromkeys([spec.layout_family, base, "grid_hex", "grid_rotated", "grid"]))
    failures = []
    for family in order:
        try:
            return _realise_layout(spec.with_layout(family, spec.layout_seed), min_spacing)
        except FarmGenerationError as exc:
            failures.append(str(exc))
    raise FarmGenerationError(" | ".join(failures))


def _realise_layout(spec: MacroFarmSpec, min_spacing: float) -> RealisedFarm:
    """One attempt at *spec*'s layout family; raises on any infeasibility.

    With `MacroFarmSpec.keep_out` or `MacroFarmSpec.setback` the turbines are
    placed in `MacroFarmSpec.layout_boundary`, while the farm's polygon stays
    its whole outline (the lease area the model sees).
    """
    inside = bool(spec.keep_out or spec.setback)
    boundary = spec.layout_boundary() if inside else spec.boundary()
    try:
        farm = oowl.Sampler(
            boundary,
            _layout(spec.layout_family, spec.n_turbines, spec.layout_seed, min_spacing),
            seed=spec.layout_seed,
        ).sample()[0]
    except Exception as exc:  # OOWL raises a variety of errors on infeasibility
        raise FarmGenerationError(
            f"OOWL could not place {spec.n_turbines} turbines in a "
            f"{spec.area / 1e6:.1f} km^2 {spec.boundary_family} with layout "
            f"{spec.layout_family}: {type(exc).__name__}: {exc}"
        ) from exc

    positions = np.asarray(farm.positions, dtype=float)
    if len(positions) != spec.n_turbines:
        raise FarmGenerationError(
            f"OOWL placed {len(positions)} turbines, {spec.n_turbines} requested"
        )
    outline = spec.boundary().geometry if inside else farm.boundary.geometry
    realised = RealisedFarm(
        spec=spec,
        polygon=outline,
        positions=positions,
        simplified=simplify_boundary(outline),
    )
    actual = realised.min_spacing()
    if actual < min_spacing:
        raise FarmGenerationError(
            f"layout too dense: min spacing {actual:.0f} m < {min_spacing:.0f} m "
            f"({spec.layout_family} layout, {spec.n_turbines} x {spec.turbine_name}, "
            f"{spec.area / 1e6:.1f} km^2)"
        )
    return realised
