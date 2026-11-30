"""Statements, truths and encodings of the v0 training-data generator (PLAN.md, 'Generation contract').

v0 (user, 2 Nov 2026): one turbine type for every farm (`TURBINE`), a fixed ambient TI (`TI`), the flow exact (wind
speed at 100 m and direction deltas), and per farm the turbine count (a delta or uniform on an integer range) and
the positions (a delta, i.e. an exact turbine list, or the generator's layout law inside the outline).

A scene is made in this order, each step from its own random stream (`STREAMS`):

1. the statement S (`draw_statement`). WakeData's scene sampler (CorRESWakeSurrogate `sample_scene`, lognormal
   counts, every farm with `TURBINE`) places the farms and sizes each outline for its count n. The flow is drawn
   (CorRESWakeSurrogate `sample_flow`, its wind speed only). The statement law Q then decides per farm what is
   stated: the positions are known with probability p_known ~ U(0, 1) per scene (PartialLayoutField's draw), and
   a known farm is a list drawn once from the layout law at count n (`list_farm`, its count the delta at the
   list's length). Any other farm follows the layout law (`law_farm`) with its count a delta at n with probability
   `COUNT_DELTA_SHARE`, else uniform on [n - w, n + w] (`count_range`).
2. the truths x_1 .. x_T ~ S (`sample`, stream "truth" keyed by a truth seed of its own): a list farm is its list,
   a law farm draws its count from its range and then a layout from the law at that count (`draw_layout`).
3. the encoding: K more draws from S (`sample`, stream "encoding", keyed by the statement's seed), so it does not
   move when the truth seed does.
4. the model inputs (`model_inputs`), from S and the encoding alone: S's parameters, every distribution as a weighted
   set of (value, probability) (`weighted_set`), each farm's positions as a 2D probability field of weighted atoms
   (`list_atoms` for a list, `fit_atoms` of the encoding's layouts for the layout law, stream "field",
   `position_fields`), the encoding and the query points.

Flow conditions (`flow_condition`, PF_CONDITIONS in the generator): a scene may have C rows that share the farm part of
S (outlines, counts, lists, layout law) and differ in the wind speed alone, condition 0 the statement's own, condition
c > 0 a wind speed from stream "flow" (CorRESWakeSurrogate `sample_flow` at the scene's direction, as WakeData's
WD_CONDITIONS). The encoding and the position fields depend on the farm part only, so `build` makes them once for all
conditions; every condition has its own truths (stream "truth" with the condition in the key) and its own query
points (stream "points" likewise). Condition 0's keys are those of a scene without conditions.

The layout law (`draw_layout`) is WakeData's: a family uniform on `config.GENERATION_LAYOUT_FAMILIES`, OOWL's
modifiers drawn by `oowl_adapter.layout_variant`, and rotor containment as WD_CONTAINMENT_SHARE=0.75 with
WD_CONTAINMENT_OFFSET_D=0.5,0.7 (`generate_fields.realise_layout`, with its fallback to the whole outline). The
family is drawn per draw, not cycled by realisation index as `scene.layout_plan` does: the cycle fixes the family
of realisation j of farm i, so T truths would cover only T of the six families, in the same order in every scene.

Query points are WakeData's (`generate_fields._points`: box, corridors, target, blockage zone, near turbines kind 4,
near rotors kind 6) around a "layout 0" made of the lists and the encoding's first draw, which carries no
information about the truths beyond S. Points of kinds 4 and 6 are kept only where the nearest layout-0 turbine
belongs to a list farm (PartialLayoutField's rule, `partiallayout.data.near_farms`).

WakeData's generate_fields reads its WD_* options at import: this module sets them (`WAKEDATA_OPTIONS`) before
importing it and checks that they took effect.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WAKEDATA = ROOT.parent / "WakeData"

# One turbine type for every farm (v0): OOWL's idealised turbine (`oowl.turbines.Idealized`, Sørensen 2023, through
# CorRESWakeSurrogate's `GenericTurbine`) at 15 MW with a 236 m rotor at 150 m hub height (the V236-15.0 MW class),
# C_P 0.48 below rated (rated at 10.5 m/s), C_T 0.8 below rated (OOWL's default), cut-in 4 m/s, cut-out 25 m/s.
TURBINE_RECORD = {"name": "PF15", "diameter": 236.0, "hub_height": 150.0, "rated_power": 15.0e6, "cp_max": 0.48,
                  "ct_rated": 0.8, "cutin_wind_speed": 4.0, "cutout_wind_speed": 25.0}
TI = 0.06  # ambient turbulence intensity of every scene
N_DISTRIBUTION = "lognormal"  # the scene sampler's turbine-count law (WakeData's field sets)

# Statement law Q
COUNT_DELTA_SHARE = 0.5  # farms not given as a list: share whose count is stated exactly
COUNT_HALF_WIDTH = 0.2  # otherwise uniform on [n - w, n + w], w uniform on 1 .. max(1, round(0.2 n))

# Layout law: rotor containment (WakeData WD_CONTAINMENT_SHARE, WD_CONTAINMENT_OFFSET_D)
CONTAINMENT_SHARE = 0.75
CONTAINMENT_OFFSET_D = (0.5, 0.7)  # uniform, rotor diameters

# Query points per scene and the shares of WakeData's new field sets (WakeData report/new_dataset_spec.md)
POINTS = 512
NEAR_SHARE = 0.125  # kind 4
ROTOR_SHARE = 0.02  # kind 6
NEAR_KINDS = (4, 6)  # placed around turbines: kept only around list farms

# Points inside the layout-law outlines (5 Nov, report/patchiness.md; scripts/generate_interior.py, `interior_points`):
# per layout-law farm `INTERIOR_POINTS` uniform inside its outline (kind 7) and `BAND_POINTS` uniform in the band
# outside it out to `BAND_M` (kind 8), heights as WakeData's points. List farms get none (their turbines are given).
INTERIOR_POINTS, BAND_POINTS, BAND_M = 24, 8, 1000.0
INTERIOR_KIND, BAND_KIND = 7, 8

# Every distribution as a weighted set (`weighted_set`), at most this many (value, probability) entries
MAX_SET = 64
# Positions as a 2D probability field per farm (`fit_atoms`): a law farm's field from its encoding draws (PF_ENCODING,
# 128 layouts in pff_v1, 256 before) compressed into at most `ATOMS` weighted atoms (x, y, weight, spread) by weighted
# k-means, `KMEANS_ITERATIONS` Lloyd steps; a list farm's field is its turbines (weight 1/n, spread 0)
ATOMS = 64
KMEANS_ITERATIONS = 50
# Edge-aware position fields (6 Nov, report/edge_rows.md remedy 1, only when a caller asks for them: the add-on
# scripts/generate_edge_atoms.py and the figures of a PF_EDGE_ATOMS model; the stored atoms of generate_v0 are
# unchanged). A law farm's turbines within `EDGE_D` rotor diameters of its outline (the edge row) get their own atoms,
# round(atoms x their weight), fitted apart from the rest (`fit_edge_atoms`); every atom row has the columns
# `EDGE_COLUMNS`: an edge atom's along- and across-edge rms (m) in the frame of the outline segment nearest to it,
# that segment's angle to the wind (rad, [0, pi)) and the edge atoms' spacing along the outline (perimeter / edge
# atoms, m); any other atom along = across = spread / sqrt(2), angle 0, spacing 0 (a list's atoms all 0).
EDGE_D = 1.0
EDGE_COLUMNS = ("x", "y", "weight", "spread", "along", "across", "angle", "edge_spacing")

# Random streams, each keyed [seed, scene id, stream(, draw)(, condition c > 0)]
STREAMS = {"statement": 1, "encoding": 2, "truth": 3, "points": 4, "field": 5, "flow": 7, "interior": 8}

WAKEDATA_OPTIONS = {
    "WD_TEACHER": "stock", "WD_NEAR_SHARE": str(NEAR_SHARE), "WD_ROTOR_SHARE": str(ROTOR_SHARE), "WD_EDGE_SHARE": "0",
    "WD_GAPS": "0", "WD_TOUCHING_SHARE": "", "WD_CORRIDOR_M": "", "WD_SMOOTH": "0", "WD_TI_FADE_D": "0",
    "WD_CURVE_SAMPLES": "0", "WD_LAYOUT_FAMILY": "", "WD_KNOWN_SHARE": "", "WD_N_DISTRIBUTION": N_DISTRIBUTION,
    "WD_CONTAINMENT_SHARE": str(CONTAINMENT_SHARE),
    "WD_CONTAINMENT_OFFSET_D": ",".join(str(v) for v in CONTAINMENT_OFFSET_D), "WD_RECORD": "full"}
os.environ.update(WAKEDATA_OPTIONS)
sys.path.insert(0, str(WAKEDATA / "scripts"))

import generate_fields as gen  # noqa: E402
from corres_wake_surrogate import config as cws_config  # noqa: E402
from corres_wake_surrogate.flow import sample_flow  # noqa: E402
from corres_wake_surrogate.oowl_adapter import FarmGenerationError, layout_variant, realise_farm  # noqa: E402
from corres_wake_surrogate.scene_sampler import sample_scene  # noqa: E402
from corres_wake_surrogate.turbines import GenericTurbine  # noqa: E402

if (gen.NEAR_SHARE, gen.ROTOR_SHARE, gen.EDGE_SHARE, gen.STOCK, gen.SMOOTH, gen.CURVE_SAMPLES, gen.GAPS) != (
        NEAR_SHARE, ROTOR_SHARE, 0.0, True, False, 0, 0.0) \
        or gen._CONTAINMENT != (CONTAINMENT_SHARE, *CONTAINMENT_OFFSET_D):
    raise RuntimeError("generate_fields was imported before pff.statements with other WD_* options")

TURBINE = GenericTurbine(**TURBINE_RECORD)
MIN_SPACING_M = cws_config.MIN_TURBINE_SPACING_D * TURBINE.diameter  # realise_farm's floor


@dataclass(frozen=True, eq=False)
class FarmStatement:
    """One farm of a statement: outline and turbine (``spec``, its ``n_turbines`` the count the sampler sized the
    outline for), the count's distribution (uniform on ``count_low`` .. ``count_high``, a delta when equal) and
    the positions: ``positions`` (n, 2) world m for a list, None for the layout law inside the outline."""

    spec: object  # MacroFarmSpec
    polygon: object  # shapely Polygon, world m
    count_low: int
    count_high: int
    positions: np.ndarray | None = None
    list_record: dict | None = None  # how the list was drawn (provenance, not a model input)

    @property
    def listed(self) -> bool:
        return self.positions is not None

    def record(self) -> dict:
        return {"spec": self.spec.as_record(), "count": [self.count_low, self.count_high],
                "count_kind": "delta" if self.count_low == self.count_high else "uniform",
                "positions": "list" if self.listed else "law", **({"list_draw": self.list_record} if self.listed else {})}


@dataclass(frozen=True, eq=False)
class Statement:
    """A scene's statement S: the farms (`FarmStatement`), the flow (deltas) and the scene sampler's spec. *condition*
    numbers the scene's flow conditions (`flow_condition`), which share everything but the wind speed."""

    scene_id: int
    seed: int
    spec: object  # SceneSpec: target and sources (the farms, in order)
    ws: float  # m/s at 100 m
    wd: float  # deg, world
    p_known: float  # Q's share of list farms in this scene (provenance, not part of S)
    farms: tuple
    condition: int = 0

    def record(self) -> dict:
        return {"scene_id": self.scene_id, "seed": self.seed, "condition": self.condition, "ws": self.ws,
                "wd": self.wd, "ti": TI, "p_known": self.p_known, "target": self.spec.target.as_record(),
                "farms": [f.record() for f in self.farms]}


@dataclass(frozen=True, eq=False)
class Draw:
    """One draw x ~ S: per farm the turbines (n_i, 2) world m and how they were placed, and the containment
    counts of its layout-law farms (`generate_fields.CONTAINMENT_COUNTS`)."""

    positions: tuple
    records: tuple
    containment: dict


def scene_spec(scene_id: int, seed: int, n_sources: int | None = None):
    """The scene sampler's scene *scene_id* with `TURBINE` in every farm (the outlines sized for it)."""
    saved = cws_config.TURBINE, cws_config.N_TURBINES_DISTRIBUTION
    cws_config.TURBINE, cws_config.N_TURBINES_DISTRIBUTION = TURBINE, N_DISTRIBUTION
    try:
        return sample_scene(scene_id, seed, n_sources=n_sources, turbine_choices=None)
    finally:
        cws_config.TURBINE, cws_config.N_TURBINES_DISTRIBUTION = saved


def draw_layout(spec, n: int, rng: np.random.Generator, counts: dict) -> tuple[np.ndarray, dict]:
    """One layout of *n* turbines from the layout law in *spec*'s outline: ``(positions (n, 2) world m, record)``.
    *counts* (`generate_fields.CONTAINMENT_COUNTS`) is updated."""
    family = str(rng.choice(cws_config.GENERATION_LAYOUT_FAMILIES))
    seed = int(rng.integers(0, 2**31 - 1))
    contained = bool(rng.random() < CONTAINMENT_SHARE)
    offset = float(rng.uniform(*CONTAINMENT_OFFSET_D)) if contained else 0.0
    planned = layout_variant(family, seed)
    farm = gen.realise_layout(replace(spec, n_turbines=int(n)).with_layout(planned, seed), offset, counts)
    return np.asarray(farm.positions, dtype=float), {
        "n": int(n), "planned": planned, "used": farm.spec.layout_family, "seed": seed, "offset_d": offset,
        "setback_m": float(farm.spec.setback or 0.0)}


def grid_fits(spec, n: int) -> bool:
    """Whether *n* turbines fit in *spec*'s whole outline at the minimum spacing: `realise_farm`'s last fallbacks
    (plain grid, hex grid, rotated grid), which every layout-law draw reaches before it fails."""
    try:
        realise_farm(replace(spec, n_turbines=int(n)).with_layout("grid", spec.layout_seed))
    except FarmGenerationError:
        return False
    return True


def count_range(spec, rng: np.random.Generator) -> tuple[int, int]:
    """Q's count range around the sampler's count n: [n - w, n + w], w uniform on 1 .. max(1, round(0.2 n)), the
    top clipped to the largest count that fits (`grid_fits`, bisection from n, which fits by construction)."""
    n = int(spec.n_turbines)
    w = int(rng.integers(1, max(1, round(COUNT_HALF_WIDTH * n)) + 1))
    low, high = max(1, n - w), n + w
    if not grid_fits(spec, high):
        fits, fails = n, high
        while fails - fits > 1:
            middle = (fits + fails) // 2
            fits, fails = (middle, fails) if grid_fits(spec, middle) else (fits, middle)
        high = fits
    return low, high


def list_farm(spec, polygon, rng: np.random.Generator, counts: dict) -> FarmStatement:
    """A farm stated by its turbine list, the list one draw of the layout law at the sampler's count."""
    positions, record = draw_layout(spec, spec.n_turbines, rng, counts)
    return FarmStatement(spec, polygon, len(positions), len(positions), positions, record)


def law_farm(spec, polygon, rng: np.random.Generator) -> FarmStatement:
    """A farm stated by its outline and the layout law, its count a delta at n or `count_range`."""
    n = int(spec.n_turbines)
    low, high = (n, n) if rng.random() < COUNT_DELTA_SHARE else count_range(spec, rng)
    return FarmStatement(spec, polygon, low, high)


def draw_statement(scene_id: int, seed: int, n_sources: int | None = None) -> Statement:
    """Statement S of scene *scene_id* from Q. Raises `generate_fields.SceneSkipped` for a scene without farms or
    with an outline in several parts; the sampler's and OOWL's errors pass through."""
    spec = scene_spec(scene_id, seed, n_sources)
    if not spec.sources:
        raise gen.SceneSkipped("no neighbours")
    rng = np.random.default_rng([seed, scene_id, STREAMS["statement"]])
    wd = float(spec.flow.wd)
    ws = float(sample_flow(rng, 1, wd=wd)[0][0])
    p_known = float(rng.random())
    known = rng.random(len(spec.sources)) < p_known
    counts = dict.fromkeys(gen.CONTAINMENT_COUNTS, 0)
    farms = []
    for source, listed in zip(spec.sources, known):
        polygon = source.boundary().geometry
        if polygon.geom_type != "Polygon":
            raise gen.SceneSkipped("a farm outline in several parts")
        farms.append(list_farm(source, polygon, rng, counts) if listed else law_farm(source, polygon, rng))
    return Statement(scene_id, seed, spec, ws, wd, p_known, tuple(farms))


def flow_condition(statement: Statement, c: int) -> Statement:
    """Flow condition *c* of the scene of *statement* (condition 0): the same farms, direction and target, the wind
    speed at 100 m condition 0's own for c = 0, else drawn by `sample_flow` at the scene's direction from stream
    "flow" (keyed by the statement's seed, the scene and c), so it is independent of the truths and the encoding."""
    if c == 0:
        return statement
    rng = np.random.default_rng([statement.seed, statement.scene_id, STREAMS["flow"], c])
    return replace(statement, ws=float(sample_flow(rng, 1, wd=statement.wd)[0][0]), condition=int(c))


def _condition_key(statement: Statement) -> list[int]:
    """The condition's part of a random key: none for condition 0 (a scene without conditions has the same keys)."""
    return [statement.condition] if statement.condition else []


def sample(statement: Statement, rng: np.random.Generator) -> Draw:
    """One draw x ~ S: list farms their list, layout-law farms a count from their range, then a layout."""
    counts = dict.fromkeys(gen.CONTAINMENT_COUNTS, 0)
    positions, records = [], []
    for farm in statement.farms:
        if farm.listed:
            positions.append(farm.positions)
            records.append({"n": len(farm.positions), "list": True, "setback_m": farm.list_record["setback_m"]})
            continue
        xy, record = draw_layout(farm.spec, int(rng.integers(farm.count_low, farm.count_high + 1)), rng, counts)
        positions.append(xy)
        records.append(record)
    return Draw(tuple(positions), tuple(records), counts)


def encode(statement: Statement, k: int) -> list[Draw]:
    """The encoding's *k* draws from S, keyed by the statement's seed and scene alone."""
    return [sample(statement, np.random.default_rng([statement.seed, statement.scene_id, STREAMS["encoding"], i]))
            for i in range(k)]


def truths(statement: Statement, t: int, truth_seed: int) -> list[Draw]:
    """*t* hidden truths x ~ S, keyed by *truth_seed*, the scene and the flow condition (each its own truths)."""
    return [sample(statement, np.random.default_rng([truth_seed, statement.scene_id, STREAMS["truth"], j,
                                                     *_condition_key(statement)]))
            for j in range(t)]


def weighted_set(values, probabilities=None, cap: int = MAX_SET) -> np.ndarray:
    """Any distribution on a line as a weighted set ``(n, 2)``: (value, probability) sorted by value, probabilities
    summing to 1, at most *cap* entries. *values* are the support (equal values merged), *probabilities* their
    probabilities (default: equal). Beyond *cap*, neighbouring values are merged in *cap* runs of consecutive
    entries, a run's value its probability-weighted mean, its probability the sum. A delta is one entry of weight 1."""
    values = np.asarray(values, dtype=float).ravel()
    p = np.full(len(values), 1.0) if probabilities is None else np.asarray(probabilities, dtype=float).ravel()
    if not len(values) or len(p) != len(values) or np.any(p < 0) or p.sum() <= 0:
        raise ValueError("a weighted set needs values with non-negative probabilities of positive sum")
    values, inverse = np.unique(values[p > 0], return_inverse=True)
    p = np.bincount(inverse, p[p > 0])
    p = p / p.sum()
    if len(values) > cap:
        runs = np.array_split(np.arange(len(values)), cap)
        merged = np.array([p[r].sum() for r in runs])
        values = np.array([(values[r] * p[r]).sum() for r in runs]) / merged
        p = merged
    return np.column_stack([values, p])


def list_atoms(xy: np.ndarray) -> np.ndarray:
    """A list farm's position field: ``(n, 4)`` atoms (x, y, weight 1/n, spread 0) at its turbines."""
    return np.column_stack([xy, np.full(len(xy), 1.0 / len(xy)), np.zeros(len(xy))])


def _kmeans(xy: np.ndarray, weight: np.ndarray, m: int, rng: np.random.Generator, iterations: int):
    """Weighted k-means of *xy* into at most *m* clusters (k-means++ start from *rng*, Lloyd steps): ``(centres
    (m', 2), label of every point, mass per centre, m')``, empty clusters still in."""
    from scipy.spatial import cKDTree

    m = min(m, len(xy))
    centres = np.empty((m, 2))
    centres[0] = xy[rng.choice(len(xy), p=weight)]
    d2 = ((xy - centres[0]) ** 2).sum(axis=1)
    for k in range(1, m):
        p = weight * d2
        centres[k] = xy[rng.choice(len(xy), p=p / p.sum() if p.sum() > 0 else weight)]
        d2 = np.minimum(d2, ((xy - centres[k]) ** 2).sum(axis=1))
    for _ in range(iterations):
        label = cKDTree(centres).query(xy)[1]
        mass = np.bincount(label, weight, m)
        moved = np.column_stack([np.bincount(label, weight * xy[:, c], m) for c in (0, 1)])
        moved = np.where(mass[:, None] > 0, moved / np.where(mass > 0, mass, 1.0)[:, None], centres)
        if np.allclose(moved, centres, rtol=0.0, atol=1e-3):
            break
        centres = moved
    label = cKDTree(centres).query(xy)[1]
    return centres, label, np.bincount(label, weight, m), m


def fit_atoms(layouts: list, m: int, rng: np.random.Generator, iterations: int = KMEANS_ITERATIONS) -> np.ndarray:
    """A layout-law farm's position field from its draws *layouts* (each ``(n_l, 2)``): every turbine of layout l
    weighted 1 / (L n_l), so each layout carries 1 / L and the field sums to 1, compressed into at most *m* atoms
    ``(m', 4)`` (x, y, weight, spread) by weighted k-means (k-means++ start from *rng*, Lloyd steps): an atom's weight
    is its cluster's, its spread the cluster's weighted rms distance from the atom (m), empty clusters dropped."""
    xy = np.vstack(layouts).astype(float)
    weight = np.concatenate([np.full(len(p), 1.0 / (len(layouts) * len(p))) for p in layouts])
    centres, label, mass, m = _kmeans(xy, weight, m, rng, iterations)
    squared = np.bincount(label, weight * ((xy - centres[label]) ** 2).sum(axis=1), m)
    keep = mass > 0
    return np.column_stack([centres, mass, np.sqrt(squared / np.where(keep, mass, 1.0))])[keep]


def outline_frame(ring: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """For every point *xy* the unit tangent of the segment of the closed outline *ring* (open or closed, ``(v, 2)``)
    nearest to it, that tangent's angle to the wind (+x, rad in [0, pi)), and the outline's perimeter (m)."""
    ring = np.asarray(ring, dtype=float)
    if len(ring) > 1 and np.array_equal(ring[0], ring[-1]):
        ring = ring[:-1]
    a = ring
    ab = np.roll(ring, -1, axis=0) - a
    length = np.hypot(ab[:, 0], ab[:, 1])
    a, ab, length = a[length > 0], ab[length > 0], length[length > 0]
    p = np.asarray(xy, dtype=float)[:, None, :]
    t = np.clip(((p - a[None]) * ab[None]).sum(-1) / (length ** 2)[None], 0.0, 1.0)
    nearest = np.hypot(*(p - (a[None] + t[..., None] * ab[None])).transpose(2, 0, 1)).argmin(axis=1)
    tangent = ab[nearest] / length[nearest][:, None]
    angle = np.arctan2(tangent[:, 1], tangent[:, 0]) % np.pi
    return np.column_stack([np.cos(angle), np.sin(angle)]), angle, float(length.sum())


def fit_edge_atoms(layouts: list, ring: np.ndarray, m: int, rng: np.random.Generator,
                   iterations: int = KMEANS_ITERATIONS) -> np.ndarray:
    """A layout-law farm's edge-aware position field ``(m', 8)`` (`EDGE_COLUMNS`) from its draws *layouts* (weights
    as `fit_atoms`) and its outline *ring* (wind frame m): the turbines within `EDGE_D` rotor diameters of the outline
    clustered apart into round(m x their weight) atoms (at least 1 when there are any, at most m - 1 when there are
    others), the rest into the other atoms, both by `_kmeans` from *rng* (edge first). An edge atom's along and across
    rms are its cluster's in the frame of the outline segment nearest to the atom (spread = their root sum square);
    edge atoms first, then the others; empty clusters dropped; the weights sum to 1."""
    import shapely

    xy = np.vstack(layouts).astype(float)
    weight = np.concatenate([np.full(len(p), 1.0 / (len(layouts) * len(p))) for p in layouts])
    outline = shapely.Polygon(np.asarray(ring, dtype=float))
    edge = shapely.distance(outline.exterior, shapely.points(xy)) < EDGE_D * TURBINE.diameter
    m = min(m, len(xy))
    m_edge = int(round(m * weight[edge].sum()))
    if edge.any():
        m_edge = max(m_edge, 1)
    if (~edge).any():
        m_edge = min(m_edge, m - 1)
    parts = []
    for group, k in ((edge, m_edge), (~edge, m - m_edge)):
        if not group.any() or k < 1:
            continue
        gxy, gw = xy[group], weight[group]
        centres, label, _, k = _kmeans(gxy, gw / gw.sum(), k, rng, iterations)  # the group's own distribution
        mass = np.bincount(label, gw, k)
        keep = mass > 0
        safe = np.where(keep, mass, 1.0)
        offset = gxy - centres[label]
        if group is edge:
            tangent, angle, perimeter = outline_frame(ring, centres)
            normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
            along = np.sqrt(np.bincount(label, gw * (offset * tangent[label]).sum(1) ** 2, k) / safe)
            across = np.sqrt(np.bincount(label, gw * (offset * normal[label]).sum(1) ** 2, k) / safe)
            spread = np.sqrt(along ** 2 + across ** 2)
            spacing = np.full(k, perimeter / keep.sum())
        else:
            spread = np.sqrt(np.bincount(label, gw * (offset ** 2).sum(axis=1), k) / safe)
            along = across = spread / np.sqrt(2.0)
            angle, spacing = np.zeros(k), np.zeros(k)
        parts.append(np.column_stack([centres, mass, spread, along, across, angle, spacing])[keep])
    return np.vstack(parts)


def edge_list_atoms(atoms: np.ndarray) -> np.ndarray:
    """A list farm's ``(n, 4)`` atoms (`list_atoms`) in the edge-aware columns: along, across, angle, spacing 0."""
    return np.column_stack([atoms, np.zeros((len(atoms), 4))])


def edge_position_fields(rings: list, listed, list_fields: list, layouts: list, rng: np.random.Generator) -> list:
    """Every farm's edge-aware position field ``(m, 8)``, farms in slot order: a list's *list_fields* atoms
    (`edge_list_atoms`), a law farm's `fit_edge_atoms` of its encoding *layouts* in its outline *rings* (wind frame),
    the k-means starts from *rng* in that order."""
    return [edge_list_atoms(np.asarray(list_fields[i], dtype=float)) if listed[i] else
            fit_edge_atoms(layouts[i], rings[i], ATOMS, rng) for i in range(len(rings))]


def position_fields(statement: Statement, encoding: list[Draw], edge: bool = False) -> list[np.ndarray]:
    """Every farm's position field ``(m, 4)`` (x, y, weight, spread; wind frame, m): `list_atoms` for a list,
    `fit_atoms` of the encoding's layouts for the layout law (k-means starts from stream "field", keyed by the
    statement's seed and scene). It depends on the farm part of S and the encoding alone, not on the flow condition
    or any truth: one field serves every condition of a scene. *edge*: the edge-aware fields ``(m, 8)``
    (`edge_position_fields`, the same stream) of a PF_EDGE_ATOMS model."""
    frame = gen.wind_frame(statement.spec)
    field = np.random.default_rng([statement.seed, statement.scene_id, STREAMS["field"]])
    if edge:
        farms = statement.farms
        return edge_position_fields([frame(np.asarray(f.polygon.exterior.coords))[:-1] for f in farms],
                                    [f.listed for f in farms],
                                    [list_atoms(frame(f.positions)) if f.listed else None for f in farms],
                                    [None if f.listed else [frame(d.positions[i]) for d in encoding]
                                     for i, f in enumerate(farms)], field)
    return [list_atoms(frame(f.positions)) if f.listed else
            fit_atoms([frame(d.positions[i]) for d in encoding], ATOMS, field) for i, f in enumerate(statement.farms)]


def model_inputs(statement: Statement, encoding: list[Draw], atoms: list[np.ndarray]) -> dict:
    """Everything the model is given for *statement*, from S, *encoding* and its position fields *atoms*
    (`position_fields`) alone (wind frame, m):

    * ``flow`` (ws at 100 m, TI, z0), ``wd_world``, ``n_farms``;
    * every distribution as a weighted set (`weighted_set`): ``scene_sets`` {"ws", "ti", "wd"} (wd relative to the
      row's frame, degrees), ``count_sets`` per farm;
    * per farm the position field ``atoms`` ``(m, 4)`` (x, y, weight, spread), *atoms* as given;
    * per farm ``count_low``, ``count_high``, ``count_kind`` (0 delta, 1 uniform), ``position_kind`` (0 layout
      law, 1 list), ``centroid``, ``outline`` (canonical, `wakedata.farms.K` points), ``log_area``, ``rings``
      (the outline, open), ``list_points`` (a list farm's turbines, else empty);
    * ``encoding_counts`` (farms, K) every draw's counts, ``encoding_points`` per farm the K layouts of a
      layout-law farm (empty for list farms: their draws are the list);
    * ``points`` (P, 3) and ``kind`` (P,) (`generate_fields._points` around layout 0, kinds 4 and 6 kept only
      next to list farms; stream "points", keyed by the flow condition too), ``target_centroid``,
      ``target_outline``.
    """
    import shapely
    from scipy.spatial import cKDTree
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from wakedata import farms as wd_farms
    from wakedata.polygon_canonical import canonicalise_polygon

    frame = gen.wind_frame(statement.spec)
    farms = statement.farms
    rings = [frame(np.asarray(f.polygon.exterior.coords)) for f in farms]
    outlines = [Polygon(r) for r in rings]
    neighbours = unary_union(outlines)
    shapely.prepare(neighbours)
    target = Polygon(frame(np.asarray(statement.spec.target.boundary().geometry.exterior.coords)))
    every = np.vstack([np.asarray(target.exterior.coords)] + rings)  # the box of generate_fields._build
    box = (every[:, 0].min() - gen.BOX_MARGIN, every[:, 0].max() + gen.BOX_DOWNWIND,
           every[:, 1].min() - gen.BOX_MARGIN, every[:, 1].max() + gen.BOX_MARGIN)
    z_max = max(gen.Z_MAX, TURBINE.hub_height + TURBINE.diameter / 2)

    layout0 = [f.positions if f.listed else encoding[0].positions[i] for i, f in enumerate(farms)]
    xy0 = frame(np.vstack(layout0))
    owner = np.repeat(np.arange(len(farms)), [len(p) for p in layout0])
    near = (xy0, np.full(len(xy0), TURBINE.diameter), np.full(len(xy0), TURBINE.hub_height))
    rng = np.random.default_rng([statement.seed, statement.scene_id, STREAMS["points"], *_condition_key(statement)])
    points, kind = gen._points(rng, POINTS, box, neighbours, rings, target, z_max, near)
    listed = np.array([f.listed for f in farms])
    keep = ~np.isin(kind, NEAR_KINDS)
    nearest = cKDTree(xy0).query(points[~keep, :2])[1]
    keep[~keep] = listed[owner[nearest]]

    canonical = [canonicalise_polygon(o, gen.WD, k=wd_farms.K) for o in outlines]
    target_canonical = canonicalise_polygon(target, gen.WD, k=wd_farms.K)
    drawn = [[np.zeros((0, 2)) if f.listed else frame(d.positions[i]) for d in encoding] for i, f in enumerate(farms)]
    return {
        "flow": np.array([statement.ws, TI, gen.Z0]), "wd_world": statement.wd, "n_farms": len(farms),
        "count_low": np.array([f.count_low for f in farms], dtype=np.int32),
        "count_high": np.array([f.count_high for f in farms], dtype=np.int32),
        "count_kind": np.array([f.count_high > f.count_low for f in farms], dtype=np.int8),
        "position_kind": listed.astype(np.int8),
        "centroid": np.array([c.centroid for c in canonical], dtype=float),
        "outline": np.array([c.points for c in canonical], dtype=float),
        "log_area": np.log([c.area for c in canonical]),
        "rings": [r[:-1] for r in rings],
        "list_points": [frame(f.positions) if f.listed else np.zeros((0, 2)) for f in farms],
        "encoding_counts": np.array([[len(d.positions[i]) for d in encoding] for i in range(len(farms))],
                                    dtype=np.int32).reshape(len(farms), len(encoding)),
        "encoding_points": drawn,
        "scene_sets": {"ws": weighted_set([statement.ws]), "ti": weighted_set([TI]), "wd": weighted_set([0.0])},
        "count_sets": [weighted_set(np.arange(f.count_low, f.count_high + 1)) for f in farms],
        "atoms": list(atoms),
        "points": points[keep], "kind": kind[keep],
        "target_centroid": np.asarray(target_canonical.centroid, dtype=float),
        "target_outline": np.asarray(target_canonical.points, dtype=float)}


def interior_points(rings: list[np.ndarray], listed, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``(points (n, 3), kind (n,))`` inside and around the layout-law farms of a row, from the outlines *rings*
    (wind frame m, open or closed) and which farms are *listed* alone (model inputs, nothing a truth placed): per
    layout-law farm, in order, `INTERIOR_POINTS` uniform inside its outline (`INTERIOR_KIND`) then `BAND_POINTS`
    uniform in the band outside it out to `BAND_M` (`BAND_KIND`); then every point's height uniform on
    [`generate_fields.Z_MIN`, max(`generate_fields.Z_MAX`, the rotor top)] as `generate_fields._points`. *rng*: the
    generator's stream "interior" ([seed, scene id, stream, condition c > 0])."""
    import shapely

    xy, kind = [np.zeros((0, 2))], [np.zeros(0, dtype=np.int8)]
    for ring, is_list in zip(rings, listed):
        if is_list:
            continue
        outline = shapely.Polygon(np.asarray(ring, dtype=float))
        for region, n, k in ((outline, INTERIOR_POINTS, INTERIOR_KIND),
                             (outline.buffer(BAND_M).difference(outline), BAND_POINTS, BAND_KIND)):
            x0, y0, x1, y1 = region.bounds
            found = np.zeros((0, 2))
            while len(found) < n:  # uniform in the bounding box, kept inside the region (at least 1/4 of the box)
                candidates = np.column_stack([rng.uniform(x0, x1, 4 * n), rng.uniform(y0, y1, 4 * n)])
                found = np.vstack([found, candidates[shapely.contains_xy(region, candidates[:, 0], candidates[:, 1])]])
            xy.append(found[:n])
            kind.append(np.full(n, k, dtype=np.int8))
    xy = np.vstack(xy)
    z = rng.uniform(gen.Z_MIN, max(gen.Z_MAX, TURBINE.hub_height + TURBINE.diameter / 2), len(xy))
    return np.column_stack([xy, z]), np.concatenate(kind)


def build(statement: Statement, truth_seed: int, n_truths: int, n_encoding: int, conditions: int = 1) -> list[dict]:
    """The rows of *statement*'s scene, one per flow condition (`flow_condition`, 0 .. *conditions* - 1): each
    ``{"statement", "encoding", "truths", "inputs", "seconds"}``. The encoding and the position fields are made once
    and shared by every row (they depend on the farm part of S only); every row has its own *n_truths* truths and
    query points. The seconds of the encoding and the fields are counted in the first row."""
    began = time.perf_counter()
    encoding = encode(statement, n_encoding)
    encoded = time.perf_counter()
    atoms = position_fields(statement, encoding)
    fitted = time.perf_counter()
    rows, seconds = [], {"encoding": encoded - began, "field": fitted - encoded}
    for c in range(conditions):
        row = flow_condition(statement, c)
        drawing = time.perf_counter()
        hidden = truths(row, n_truths, truth_seed)
        drawn = time.perf_counter()
        inputs = model_inputs(row, encoding, atoms)
        rows.append({"statement": row, "encoding": encoding, "truths": hidden, "inputs": inputs,
                     "seconds": {**seconds, "truths": drawn - drawing, "points": time.perf_counter() - drawn}})
        seconds = {"encoding": 0.0, "field": 0.0}
    return rows
