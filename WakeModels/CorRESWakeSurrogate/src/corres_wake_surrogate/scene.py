"""The scene: what the surrogate sees, and what the simulator sees.

One scene is a target farm plus an arbitrary set of neighbouring farms under
given flow conditions. Two views of it exist and the boundary between them is
the whole point of the project:

``SceneSpec``      reproducible description; target + sources + flow.
``RealisedScene``  the above with hidden turbine layouts attached. PyWake's view.
``MacroScene``     area, turbine count, canonical polygon and wind-frame
                   position per farm. **The surrogate's view.** Contains no
                   turbine coordinates, by construction -- there is no field
                   for them.

:meth:`RealisedScene.macro` is the only bridge, and it is one-way.

Coordinate convention (from ``geometry.py``): the target-farm centroid is the
scene origin, ``+x`` is downstream, ``+y`` is crosswind, so a source with
``dx < 0`` is upstream and can wake the target.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config as _cfg
from .geometry import world_to_wind
from .oowl_adapter import MacroFarmSpec, RealisedFarm, realise_farm
from .polygon_canonical import canonical_points, shape_descriptors, simplify_boundary
from .pywake_teacher import Teacher, TeacherLabel

__all__ = [
    "FlowConditions",
    "MacroFarm",
    "MacroScene",
    "SceneSpec",
    "RealisedScene",
    "realise_scene",
    "macro_farm_from_spec",
    "coarse_points",
    "macro_from_spec",
    "ConditionLabels",
    "label_scene_conditions",
    "layout_plan",
]


@dataclass(frozen=True)
class FlowConditions:
    """Atmospheric state of a scene.

    Already per-scene rather than global, so making WS/TI inputs later is a
    feature-engineering change and not an architectural one.
    """

    ws: float = _cfg.WS
    wd: float = _cfg.WD
    ti: float = _cfg.TI

    def as_record(self) -> dict[str, float]:
        return {"ws": float(self.ws), "wd": float(self.wd), "ti": float(self.ti)}


# ---------------------------------------------------------------------------
# The surrogate's view
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MacroFarm:
    """Everything the surrogate may know about one farm.

    Attributes
    ----------
    area
        Physical farm area, m^2.
    n_turbines
        Turbine count.
    points
        ``(K, 2)`` canonical polygon: wind frame, divided by ``sqrt(area)``,
        most upstream point first. Shape and orientation only.
    points_coarse
        The same, canonicalised directly at ``K_POLYGON_POINTS_COARSE``.
    dx, dy
        Wind-frame centroid offset from the **target** centroid, metres.
        ``dx < 0`` means upstream. Both are exactly 0 for the target farm,
        whose centroid defines the origin.
    n_corners, max_turning
        Polygon complexity diagnostics, used in the evaluation breakdown.
    """

    area: float
    n_turbines: int
    points: np.ndarray
    points_coarse: np.ndarray
    dx: float
    dy: float
    n_corners: int
    max_turning: float
    # The farm's turbine: either a registry name or a `TurbineType` object.
    # Macro, not hidden -- an operator knows their own turbine model.
    turbine_type: object = _cfg.TURBINE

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
        """Rotor diameter of this farm's turbine, metres. A macro quantity."""
        return float(self.turbine.diameter)

    @property
    def hub_height(self) -> float:
        return float(self.turbine.hub_height)

    @property
    def specific_power(self) -> float:
        """Rated power per square metre of rotor, W/m^2. A macro quantity."""
        return float(self.turbine.specific_power)

    def ct_at(self, ws) -> np.ndarray:
        """Free-stream CT of this farm's turbine, as the teacher applied it."""
        return self.turbine.ct_at(ws)

    def ct_at_hub(self, ws) -> np.ndarray:
        """C_T at this farm's hub-height free-stream speed, for reference speed *ws*.

        The model input (`v6`): what CorRES reads off a farm's generic C_T curve
        at the undisturbed wind its rotors see, shear included.
        """
        from .flow import hub_wind_speed

        return self.turbine.ct_at(hub_wind_speed(ws, self.hub_height))

    @property
    def distance(self) -> float:
        """Wind-frame centroid distance from the target, metres."""
        return float(np.hypot(self.dx, self.dy))

    def descriptors(self) -> dict[str, float]:
        """Hand-crafted geometry descriptors (Baseline A)."""
        from .polygon_canonical import CanonicalPolygon

        return shape_descriptors(
            CanonicalPolygon(
                points=self.points,
                centroid=np.zeros(2),
                area=self.area,
                wd=0.0,
                n_corners=self.n_corners,
                max_turning=self.max_turning,
            )
        )


@dataclass(frozen=True)
class MacroScene:
    """The surrogate's complete view of one scene.

    There is deliberately no turbine-position field. If a future change needs
    turbine coordinates in the model, it has to add them here explicitly and
    justify it, rather than having them leak in.
    """

    scene_id: int
    target: MacroFarm
    sources: tuple[MacroFarm, ...]
    flow: FlowConditions

    @property
    def n_sources(self) -> int:
        return len(self.sources)


# ---------------------------------------------------------------------------
# The simulator's view
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SceneSpec:
    """Reproducible description of a scene."""

    scene_id: int
    target: MacroFarmSpec
    sources: tuple[MacroFarmSpec, ...] = ()
    flow: FlowConditions = field(default_factory=FlowConditions)

    def with_layouts(self, layout_families: list[str], layout_seeds: list[int]) -> "SceneSpec":
        """The same macro scene with different hidden layouts everywhere.

        Used by the layout-noise diagnostic: the macro scene ``X`` is
        unchanged, only the nuisance variable ``L`` moves. One family/seed per
        farm, target first.
        """
        farms = (self.target, *self.sources)
        if len(layout_families) != len(farms) or len(layout_seeds) != len(farms):
            raise ValueError(
                f"expected {len(farms)} layout families and seeds, got "
                f"{len(layout_families)} and {len(layout_seeds)}"
            )
        relaid = [
            farm.with_layout(family, seed)
            for farm, family, seed in zip(farms, layout_families, layout_seeds)
        ]
        return SceneSpec(
            scene_id=self.scene_id,
            target=relaid[0],
            sources=tuple(relaid[1:]),
            flow=self.flow,
        )


@dataclass(frozen=True)
class RealisedScene:
    """A scene with hidden turbine layouts. Only PyWake sees this."""

    spec: SceneSpec
    target: RealisedFarm
    sources: tuple[RealisedFarm, ...]

    @property
    def flow(self) -> FlowConditions:
        return self.spec.flow

    @property
    def farms(self) -> tuple[RealisedFarm, ...]:
        return (self.target, *self.sources)

    def _macro_farm(self, farm: RealisedFarm, origin: np.ndarray) -> MacroFarm:
        wd = self.flow.wd
        dx, dy = world_to_wind(farm.centroid, origin, wd)
        return MacroFarm(
            area=farm.area,
            n_turbines=farm.n_turbines,
            points=canonical_points(farm.simplified, wd),
            points_coarse=coarse_points(farm.polygon, wd),
            dx=float(dx),
            dy=float(dy),
            n_corners=farm.simplified.n_corners,
            max_turning=farm.simplified.max_turning,
            turbine_type=farm.spec.turbine_type,
        )

    def macro(self) -> MacroScene:
        """Project down to the surrogate's view. The one-way bridge."""
        origin = self.target.centroid
        return MacroScene(
            scene_id=self.spec.scene_id,
            target=self._macro_farm(self.target, origin),
            sources=tuple(self._macro_farm(s, origin) for s in self.sources),
            flow=self.flow,
        )

    def turbine_set(self) -> tuple:
        """This scene's turbines and the per-farm type indices into them.

        Farm *i* is turbine *i*, with the target first, matching the order the
        teacher concatenates positions in. Returning the turbines themselves
        rather than registry indices is what allows every farm to have its own
        machine: there is no shared catalogue to index into.
        """
        turbines = tuple(f.spec.turbine for f in self.farms)
        return turbines, 0, list(range(1, len(self.sources) + 1))

    def label(self, teacher: Teacher) -> TeacherLabel:
        """Run the complete scene through PyWake and return the label."""
        flow = self.flow
        turbines, target_type, source_types = self.turbine_set()
        return teacher.label(
            self.target.positions,
            [s.positions for s in self.sources],
            ws=flow.ws,
            wd=flow.wd,
            ti=flow.ti,
            turbines=turbines,
            target_type=target_type,
            source_types=source_types,
        )

    def total_turbines(self) -> int:
        return sum(f.n_turbines for f in self.farms)


def realise_scene(spec: SceneSpec) -> RealisedScene:
    """Generate every farm of *spec*, including the hidden layouts.

    Propagates :class:`~.oowl_adapter.FarmGenerationError` so the scene sampler
    can resample rather than continue with a malformed scene.
    """
    return RealisedScene(
        spec=spec,
        target=realise_farm(spec.target),
        sources=tuple(realise_farm(s) for s in spec.sources),
    )


def coarse_points(geometry, wd: float) -> np.ndarray:
    """The ``K_POLYGON_POINTS_COARSE`` canonical outline, corners anchored at K.

    Simplified at the coarse budget itself, so the corner search keeps the most
    significant corners that fit, rather than subsampling the fine outline.
    """
    k = _cfg.K_POLYGON_POINTS_COARSE
    return canonical_points(simplify_boundary(geometry, k=k), wd, k=k)


def macro_farm_from_spec(
    spec: MacroFarmSpec, origin: np.ndarray | None, wd: float
) -> MacroFarm:
    """Build the macro view of one farm **without generating any layout**.

    The surrogate's inputs are functions of the boundary, the area and the
    turbine count alone, so none of them needs turbine positions. This is the
    path a deployed CorRES would use: it has farm outlines and turbine counts,
    not micro-siting.

    *origin* is the target-farm centroid, or ``None`` for the target itself,
    whose centroid *is* the origin.
    """
    boundary = spec.boundary()
    simplified = simplify_boundary(boundary.geometry)
    if origin is None:
        dx, dy = 0.0, 0.0
    else:
        dx, dy = world_to_wind(simplified.centroid, origin, wd)
    return MacroFarm(
        area=simplified.area,
        n_turbines=spec.n_turbines,
        points=canonical_points(simplified, wd),
        points_coarse=coarse_points(boundary.geometry, wd),
        dx=float(dx),
        dy=float(dy),
        n_corners=simplified.n_corners,
        max_turning=simplified.max_turning,
        turbine_type=spec.turbine_type,
    )


def macro_from_spec(spec: SceneSpec) -> MacroScene:
    """The surrogate's view of a scene, built with no hidden layout at all.

    Identical to ``realise_scene(spec).macro()`` but skips OOWL's turbine
    placement entirely, which is both the deployment path and much faster.
    Equivalence is asserted in ``tests/test_scene_macro.py``.
    """
    target_boundary = spec.target.boundary()
    origin = simplify_boundary(target_boundary.geometry).centroid
    return MacroScene(
        scene_id=spec.scene_id,
        target=macro_farm_from_spec(spec.target, None, spec.flow.wd),
        sources=tuple(
            macro_farm_from_spec(source, origin, spec.flow.wd) for source in spec.sources
        ),
        flow=spec.flow,
    )


@dataclass(frozen=True)
class ConditionLabels:
    """Labels for one macro scene at many flow conditions and hidden layouts.

    This is the variance-reduced label the deterministic surrogate should
    actually be trained on. A single realisation is a noisy draw of
    ``E_L[F(X, L) | X]`` with a standard deviation of ~0.9 pp, comparable to
    the model's own error, so averaging over ``m`` realisations cuts that noise
    by ``sqrt(m)`` and lets the model be pushed toward its systematic limit.

    The per-condition spread over realisations is kept too: it is the measured,
    scene-specific irreducible uncertainty, which is both the honest error bar
    on the label and the ground truth for a probabilistic model.

    Semantics that matter: ``r_u_mean`` is the **mean of the per-realisation
    ratios**, i.e. an estimate of ``E_L[r_U]``, because that is what the label
    is defined as and what the surrogate targets. It is therefore *not*
    ``u_target_full_mean / u_target_isolated_mean`` -- mean-of-ratios is not
    ratio-of-means, and the gap reaches 0.68 pp on this dataset, comparable to
    the layout noise itself. The two numerator/denominator means are kept for
    debugging only; the invariant ``r_u == u_full / u_iso`` holds exactly only
    when ``n_realisations == 1``.

    All arrays are ``(n_conditions,)``.
    """

    ws: np.ndarray
    wd: np.ndarray
    ti: np.ndarray
    r_u_mean: np.ndarray
    r_u_std: np.ndarray
    u_target_full_mean: np.ndarray
    u_target_isolated_mean: np.ndarray
    n_realisations: int
    r_u_first: np.ndarray  # realisation 0 alone, for a like-for-like comparison
    # DIAGNOSTIC ONLY, never a model feature: the mean CT the teacher actually
    # applied per farm, at each turbine's own WS_eff, averaged over
    # realisations. `(n_conditions, n_farms)` with the target first, or None.
    # The surrogate is told the FREE-STREAM CT instead, and this is what makes
    # the cost of that approximation measurable rather than assumed.
    farm_ct_true: np.ndarray | None = None
    # Every realisation's ratio, `(n_conditions, n_realisations)`. Keeping them
    # rather than only their mean is what makes the number of realisations an
    # ablatable axis on identical scenes: the mean over any subset can be
    # recomputed later without re-running PyWake.
    r_u_realisations: np.ndarray | None = None

    @property
    def n_conditions(self) -> int:
        return len(self.ws)

    @property
    def standard_error(self) -> np.ndarray:
        """Standard error of :attr:`r_u_mean` as an estimate of ``E_L``."""
        return self.r_u_std / np.sqrt(max(self.n_realisations, 1))


def layout_plan(n_farms: int, seed: int, m: int) -> tuple[list[list[str]], list[list[int]]]:
    """``m`` hidden-layout assignments, cycling the structurally distinct families.

    The family set comes from ``config.GENERATION_LAYOUT_FAMILIES``; each
    assignment also carries its OOWL layout modifiers (turbines removed,
    relaxation, position noise), drawn from its own seed
    (`oowl_adapter.layout_variant`). Every scene's actual assignments are in
    its provenance, so earlier datasets stay replayable. With
    ``config.LAYOUT_RECIPES`` each assignment is instead a recipe
    (`oowl_adapter.RECIPE_FAMILIES`) drawn uniformly from its own seed, so
    realisation ``j`` of a farm does not depend on ``m``.
    """
    from .oowl_adapter import RECIPE_FAMILIES, layout_variant

    choices = _cfg.GENERATION_LAYOUT_FAMILIES
    families, seeds = [], []
    for realisation in range(m):
        row = [int(seed + 1013 * realisation + farm) for farm in range(n_farms)]
        seeds.append(row)
        if _cfg.LAYOUT_RECIPES:
            families.append([RECIPE_FAMILIES[int(np.random.default_rng([s, 5505]).integers(len(RECIPE_FAMILIES)))]
                             for s in row])
            continue
        families.append([
            layout_variant(choices[(realisation + farm) % len(choices)], row[farm])
            for farm in range(n_farms)
        ])
    return families, seeds


def label_scene_conditions(
    spec: SceneSpec,
    teacher: Teacher,
    ws: np.ndarray,
    wd: np.ndarray,
    ti: np.ndarray,
    layout_families: list[list[str]],
    layout_seeds: list[list[int]],
    farm_ct: bool = False,
) -> ConditionLabels:
    """Label *spec* over a set of flow conditions and hidden layout realisations.

    ``layout_families[j]`` / ``layout_seeds[j]`` give realisation ``j``'s
    assignment, one entry per farm with the target first -- the same contract as
    :meth:`SceneSpec.with_layouts`.

    Each farm's own turbine is taken from the spec, so a scene whose farms all
    have different machines needs nothing extra from the caller.

    Costs two PyWake calls per realisation regardless of the number of flow
    conditions. Realisations OOWL cannot place are skipped rather than
    substituted, so ``n_realisations`` may be below the number requested; it is
    recorded. Raises only if *no* realisation succeeds.
    """
    from .oowl_adapter import FarmGenerationError

    ratios: list[np.ndarray] = []
    fulls: list[np.ndarray] = []
    isolateds: list[np.ndarray] = []
    farm_cts: list[np.ndarray] = []
    for families, seeds in zip(layout_families, layout_seeds):
        try:
            realised = realise_scene(spec.with_layouts(families, seeds))
        except FarmGenerationError:
            continue
        turbines, target_type, source_types = realised.turbine_set()
        result = teacher.label_conditions(
            realised.target.positions,
            [s.positions for s in realised.sources],
            ws=ws,
            wd=wd,
            ti=ti,
            turbines=turbines,
            target_type=target_type,
            source_types=source_types,
            farm_ct=farm_ct,
        )
        ratios.append(result["r_u"])
        fulls.append(result["u_target_full"])
        isolateds.append(result["u_target_isolated"])
        if "farm_ct" in result:
            farm_cts.append(result["farm_ct"])

    if not ratios:
        raise FarmGenerationError(
            f"scene {spec.scene_id}: no layout realisation could be generated"
        )

    stacked = np.vstack(ratios)
    return ConditionLabels(
        ws=np.asarray(ws, dtype=float),
        wd=np.asarray(wd, dtype=float),
        ti=np.asarray(ti, dtype=float),
        r_u_mean=stacked.mean(axis=0),
        # ddof=1: an estimate of the population spread, not of the spread of
        # the particular sample drawn.
        r_u_std=(
            stacked.std(axis=0, ddof=1) if len(stacked) > 1 else np.zeros(stacked.shape[1])
        ),
        u_target_full_mean=np.vstack(fulls).mean(axis=0),
        u_target_isolated_mean=np.vstack(isolateds).mean(axis=0),
        n_realisations=len(stacked),
        r_u_first=stacked[0],
        # Averaged over the same realisations as the label, so it is the CT
        # that corresponds to `r_u_mean`.
        farm_ct_true=(
            np.mean(np.stack(farm_cts, axis=0), axis=0) if farm_cts else None
        ),
        # (n_conditions, n_realisations), transposed from the stacking order.
        r_u_realisations=stacked.T.copy(),
    )
