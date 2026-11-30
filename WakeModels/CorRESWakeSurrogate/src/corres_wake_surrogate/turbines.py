"""Turbine types available to the scenes, and what the surrogate sees of them.

The prototype fixed one turbine (DTU10MW), which made rotor diameter, hub
height and thrust constants and therefore invisible. They are first-order:
the same geometry gives ``r_U = 0.785`` with DTU10MW source farms and
``0.947`` with V80 ones. So a farm carries a turbine type, and the surrogate
sees three numbers for it.

Where the types come from
-------------------------
A handful of fixed turbines are a handful of points in turbine space, and a
network can memorise them instead of learning a dependence. So every farm in a
new dataset gets its **own** sampled machine (`sample_turbine`): an
`InductionTurbineType`, whose thrust and power follow one axial induction
under a rotor-speed controller (`induction_turbine`), with diameter uniform,
hub height from the installed-fleet relation and curve parameters over ranges
fitted to twelve real curves.

Two older generators remain because existing datasets refer to them: the
fixed G00-G31 catalogue of OOWL ``Idealized`` turbines (`generic_catalogue`,
referenced by index), and `GenericTurbine` records in provenance side-cars.
`turbine_from_record` rebuilds any of them.

The real and reference-design turbines (four PyWake machines, then eight
tabulated curves) follow in the registry and are **excluded from training**.
They are a held-out test of whether a model trained on parametric curves
transfers to real power/thrust curves.

Because the dataset stores the registry *index*, the catalogue is part of the
data format: it is pinned by ``config.GENERIC_TURBINE_SEED``, the generic
block comes first, and both are append-only.

What the surrogate is given per farm
------------------------------------
``diameter``        rotor diameter, m -- with the turbine count, the rotor area
                    that pushes on the flow.
``hub_height``      m -- which part of the sheared profile the rotor sees.
``specific_power``  rated power per rotor area, W/m^2 -- sets the rated wind
                    speed, above which the turbine pitches and its thrust, and
                    so its wake, collapses.

These are what CorRES can estimate for a turbine decades ahead. The thrust
curve is not given: blade and controller detail beyond these three numbers is
unknowable for future machines, so its effect belongs in the predicted spread.
The dataset still stores C_T (``ct``, ``ct_curve``) as a diagnostic.

Rotor diameter also sets the *physical* constraints on a farm: minimum turbine
spacing and sensible area per turbine both scale with ``D``, so they are
expressed here in diameters rather than metres.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache

import numpy as np

from . import config as _cfg

__all__ = [
    "TurbineType",
    "GenericTurbine",
    "InductionTurbineType",
    "PyWakeTurbine",
    "TabularTurbine",
    "TURBINE_TYPES",
    "GENERIC_TURBINES",
    "REAL_TURBINES",
    "generic_catalogue",
    "sample_turbine",
    "hub_height_for",
    "hub_ratio_on_grid",
    "turbine_from_record",
    "turbine_type",
    "turbine_index",
    "ct_of",
    "diameters",
    "hub_heights",
    "wind_turbines",
]

# The CT/power lookup grid handed to PyWake, wide enough that no scene can ask
# outside it.
_CURVE_WS = np.arange(0.0, 40.01, 0.1)


@dataclass(frozen=True)
class TurbineType:
    """One turbine model, as both PyWake needs it and the surrogate sees it."""

    name: str
    diameter: float
    hub_height: float

    @property
    def rotor_area(self) -> float:
        return float(np.pi * (0.5 * self.diameter) ** 2)

    def build(self):
        """The PyWake ``WindTurbine`` for this type."""
        raise NotImplementedError


@dataclass(frozen=True)
class PyWakeTurbine(TurbineType):
    """A turbine PyWake ships with, i.e. with measured curves."""

    module: str = ""
    attribute: str = ""

    def build(self):
        import importlib

        module = importlib.import_module(self.module)
        return getattr(module, self.attribute)()

    @cached_property
    def ct_curve(self) -> np.ndarray:
        """The measured CT curve, on ``_CURVE_WS``."""
        return np.asarray(self.build().ct(_CURVE_WS), dtype=float)

    def ct_at(self, ws: np.ndarray | float) -> np.ndarray:
        """CT at free-stream *ws*, interpolated from the measured curve."""
        return np.interp(np.asarray(ws, dtype=float), _CURVE_WS, self.ct_curve)

    @property
    def specific_power(self) -> float:
        """Rated power per square metre of rotor, W/m^2: the curve's maximum."""
        return float(np.max(self.build().power(_CURVE_WS)) / self.rotor_area)

    def as_record(self) -> dict[str, float | str]:
        return {
            "model": "pywake",
            "name": self.name,
            "diameter": self.diameter,
            "hub_height": self.hub_height,
            "module": self.module,
            "attribute": self.attribute,
        }


@dataclass(frozen=True)
class GenericTurbine(TurbineType):
    """A parametric turbine generated by ``oowl.turbines.Idealized``."""

    rated_power: float = 0.0
    cp_max: float = 0.0
    ct_rated: float = 0.0
    cutin_wind_speed: float = 4.0
    cutout_wind_speed: float = 25.0

    def oowl_turbine(self):
        """The OOWL turbine object. OOWL owns the physics, not this module."""
        from oowl.turbines import Idealized

        return Idealized(
            rated_power=self.rated_power,
            rotor_diameter=self.diameter,
            hub_height=self.hub_height,
            cp_max=self.cp_max,
            ct_rated=self.ct_rated,
            cutin_wind_speed=self.cutin_wind_speed,
            cutout_wind_speed=self.cutout_wind_speed,
            name=self.name,
        )

    @property
    def specific_power(self) -> float:
        """Rated power per square metre of rotor, W/m^2."""
        return float(self.rated_power / self.rotor_area)

    @property
    def rated_wind_speed(self) -> float:
        return float(self.oowl_turbine().rated_wind_speed)

    def build(self):
        from py_wake.wind_turbines import WindTurbine
        from py_wake.wind_turbines.power_ct_functions import PowerCtTabular

        turbine = self.oowl_turbine()
        power = np.asarray(turbine.power(_CURVE_WS), dtype=float)
        ct = np.asarray(turbine.ct(_CURVE_WS), dtype=float)
        return WindTurbine(
            name=self.name,
            diameter=self.diameter,
            hub_height=self.hub_height,
            powerCtFunction=PowerCtTabular(_CURVE_WS, power, "W", ct),
        )

    @cached_property
    def ct_curve(self) -> np.ndarray:
        """The tabulated CT PyWake is handed, on ``_CURVE_WS``."""
        return np.asarray(self.oowl_turbine().ct(_CURVE_WS), dtype=float)

    def ct_at(self, ws: np.ndarray | float) -> np.ndarray:
        """CT at free-stream *ws*, from the same table PyWake interpolates.

        Deliberately not ``oowl.ct(ws)`` directly: PyWake is given a tabulated
        curve and interpolates it linearly, so interpolating the same table is
        what makes the number the surrogate is told equal the number the
        teacher actually applied.
        """
        return np.interp(np.asarray(ws, dtype=float), _CURVE_WS, self.ct_curve)

    def as_record(self) -> dict[str, float | str]:
        """JSON-compatible parameters, enough to rebuild this turbine."""
        return {
            "model": "generic",
            "name": self.name,
            "diameter": self.diameter,
            "hub_height": self.hub_height,
            "rated_power": self.rated_power,
            "cp_max": self.cp_max,
            "ct_rated": self.ct_rated,
            "cutin_wind_speed": self.cutin_wind_speed,
            "cutout_wind_speed": self.cutout_wind_speed,
        }

    @classmethod
    def from_record(cls, record: dict) -> "GenericTurbine":
        fields = {k: v for k, v in record.items() if k != "model"}
        return cls(**{k: (v if k == "name" else float(v)) for k, v in fields.items()})


@dataclass(frozen=True)
class InductionTurbineType(TurbineType):
    """A per-farm turbine whose thrust and power follow one axial induction.

    Wraps `induction_turbine.InductionTurbine` (see that module for the
    physics). Replaces `GenericTurbine` for every newly generated farm: the
    flat below-rated thrust of OOWL's `Idealized` misfits real curves by a
    median 0.054 in C_T below rated, this model by 0.014, over twelve real or
    reference-design curves (`scripts/fit_turbine_curves.py`).
    """

    rated_power: float = 0.0
    cp_max: float = 0.0
    ct_optimal: float = 0.0
    optimal_tip_speed_ratio: float = 8.0
    minimum_rotor_speed: float = 0.0
    maximum_tip_speed: float = 0.0
    induction_exponent: float = 0.0
    thrust_slope: float = 0.0
    turbulence_smoothing: float = 0.0
    cutin_wind_speed: float = 3.0
    cutout_wind_speed: float = 25.0
    # Thrust when stopped: None keeps the model's defaults (0 below cut-in, the
    # cut-out value above), which is what every record before `v6` means.
    ct_idle: float | None = None
    ct_parked: float | None = None

    @cached_property
    def model(self):
        from .induction_turbine import InductionTurbine

        return InductionTurbine(
            rated_power=self.rated_power, rotor_diameter=self.diameter,
            hub_height=self.hub_height, cp_max=self.cp_max, ct_optimal=self.ct_optimal,
            optimal_tip_speed_ratio=self.optimal_tip_speed_ratio,
            minimum_rotor_speed=self.minimum_rotor_speed,
            maximum_tip_speed=self.maximum_tip_speed,
            induction_exponent=self.induction_exponent, thrust_slope=self.thrust_slope,
            turbulence_smoothing=self.turbulence_smoothing,
            cutin_wind_speed=self.cutin_wind_speed,
            cutout_wind_speed=self.cutout_wind_speed, ct_idle=self.ct_idle,
            ct_parked=self.ct_parked, name=self.name,
        )

    @property
    def specific_power(self) -> float:
        return float(self.rated_power / self.rotor_area)

    @property
    def rated_wind_speed(self) -> float:
        return float(self.model.rated_wind_speed)

    @cached_property
    def ct_curve(self) -> np.ndarray:
        """The tabulated C_T PyWake is handed, on ``_CURVE_WS``."""
        return np.asarray(self.model.ct(_CURVE_WS), dtype=float)

    def ct_at(self, ws: np.ndarray | float) -> np.ndarray:
        """C_T at free-stream *ws*, from the same table PyWake interpolates."""
        return np.interp(np.asarray(ws, dtype=float), _CURVE_WS, self.ct_curve)

    def build(self):
        from py_wake.wind_turbines import WindTurbine
        from py_wake.wind_turbines.power_ct_functions import PowerCtTabular

        power = np.asarray(self.model.power(_CURVE_WS), dtype=float)
        return WindTurbine(
            name=self.name, diameter=self.diameter, hub_height=self.hub_height,
            powerCtFunction=PowerCtTabular(_CURVE_WS, power, "W", self.ct_curve),
        )

    def as_record(self) -> dict[str, float | str]:
        """JSON-compatible parameters, enough to rebuild this turbine."""
        return {"model": "induction", "name": self.name, "diameter": self.diameter,
                "hub_height": self.hub_height, "rated_power": self.rated_power,
                "cp_max": self.cp_max, "ct_optimal": self.ct_optimal,
                "optimal_tip_speed_ratio": self.optimal_tip_speed_ratio,
                "minimum_rotor_speed": self.minimum_rotor_speed,
                "maximum_tip_speed": self.maximum_tip_speed,
                "induction_exponent": self.induction_exponent,
                "thrust_slope": self.thrust_slope,
                "turbulence_smoothing": self.turbulence_smoothing,
                "cutin_wind_speed": self.cutin_wind_speed,
                "cutout_wind_speed": self.cutout_wind_speed,
                **{k: v for k, v in (("ct_idle", self.ct_idle), ("ct_parked", self.ct_parked))
                   if v is not None}}

    @classmethod
    def from_record(cls, record: dict) -> "InductionTurbineType":
        fields = {k: v for k, v in record.items() if k != "model"}
        return cls(**{k: (v if k == "name" else float(v)) for k, v in fields.items()})


@dataclass(frozen=True)
class TabularTurbine(TurbineType):
    """A real or reference-design turbine given as a tabulated curve file.

    Held out of training, like the PyWake turbines: a test of transfer from
    the parametric turbines to real curves. Files live in
    ``config.DATA / "reference_turbine_curves"`` with their sources.
    """

    file: str = ""
    # (wind speed, power, C_T) column names, power unit factor to watts, and
    # the delimiter of the file.
    columns: tuple[str, str, str] = ("Wind Speed [m/s]", "Power [kW]", "Ct [-]")
    power_to_watts: float = 1.0e3
    delimiter: str = ","

    @cached_property
    def _table(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import pandas as pd

        d = pd.read_csv(_cfg.DATA / "reference_turbine_curves" / self.file, sep=self.delimiter)
        ws, power, ct = (d[c].to_numpy(float) for c in self.columns)
        order = np.argsort(ws)
        return ws[order], power[order] * self.power_to_watts, ct[order]

    @cached_property
    def ct_curve(self) -> np.ndarray:
        """C_T on ``_CURVE_WS``: zero below the table, parked above it.

        A table ends at the turbine's cut-out, and `build` gives zero power
        beyond it, so the rotor is stopped there. It used to keep the last
        tabulated C_T instead -- V82 thrust at 0.218 from 20 to 30 m/s while
        producing nothing. Parked thrust is unknown for these machines, as for
        the generic ones, so it is the middle of `TURBINE_CT_PARKED_RANGE`.
        """
        ws, _, ct = self._table
        parked = float(np.mean(_cfg.TURBINE_CT_PARKED_RANGE))
        curve = np.where(_CURVE_WS < ws[0], 0.0, np.interp(_CURVE_WS, ws, ct))
        return np.where(_CURVE_WS > ws[-1], parked, curve)

    def ct_at(self, ws: np.ndarray | float) -> np.ndarray:
        return np.interp(np.asarray(ws, dtype=float), _CURVE_WS, self.ct_curve)

    @property
    def specific_power(self) -> float:
        """Rated power per square metre of rotor, W/m^2: the table's maximum."""
        return float(self._table[1].max() / self.rotor_area)

    def build(self):
        from py_wake.wind_turbines import WindTurbine
        from py_wake.wind_turbines.power_ct_functions import PowerCtTabular

        ws, power, _ = self._table
        power = np.where((_CURVE_WS < ws[0]) | (_CURVE_WS > ws[-1]), 0.0,
                         np.interp(_CURVE_WS, ws, power))
        return WindTurbine(
            name=self.name, diameter=self.diameter, hub_height=self.hub_height,
            powerCtFunction=PowerCtTabular(_CURVE_WS, power, "W", self.ct_curve),
        )

    def as_record(self) -> dict[str, float | str]:
        return {"model": "tabular", "name": self.name, "diameter": self.diameter,
                "hub_height": self.hub_height, "file": self.file}


def turbine_from_record(record: dict) -> TurbineType:
    """Rebuild a farm's turbine from its provenance record.

    Records written before the induction turbine existed carry no ``model``
    key and are `GenericTurbine` parameters.
    """
    model = record.get("model", "generic")
    if model == "induction":
        return InductionTurbineType.from_record(record)
    if model == "generic":
        return GenericTurbine.from_record(record)
    if model in ("pywake", "tabular"):
        return turbine_type(record["name"])
    raise ValueError(f"unknown turbine model {model!r} in record")


def hub_height_for(rng: np.random.Generator, diameter: float) -> float:
    """Hub height for a rotor of *diameter*, following the installed fleet.

    ``H = HUB_HEIGHT_INTERCEPT + HUB_HEIGHT_SLOPE * D`` plus a normal residual
    with sd ``HUB_HEIGHT_SIGMA``, truncated at ``HUB_HEIGHT_TRUNCATION`` sd by
    resampling (clipping would pile probability onto the bounds), and never
    letting the tip come closer to the sea than ``TURBINE_MIN_TIP_CLEARANCE``.
    With ``TURBINE_HUB_RATIO_GRID`` set, ``H = r D`` with r drawn from
    :func:`hub_ratio_on_grid`.
    """
    if _cfg.TURBINE_HUB_RATIO_GRID is not None:
        values, probabilities = hub_ratio_on_grid(diameter, _cfg.TURBINE_HUB_RATIO_GRID)
        return float(values[rng.choice(len(values), p=probabilities)] * diameter)
    limit = _cfg.HUB_HEIGHT_TRUNCATION * _cfg.HUB_HEIGHT_SIGMA
    residual = rng.normal(0.0, _cfg.HUB_HEIGHT_SIGMA)
    while abs(residual) > limit:
        residual = rng.normal(0.0, _cfg.HUB_HEIGHT_SIGMA)
    height = _cfg.HUB_HEIGHT_INTERCEPT + _cfg.HUB_HEIGHT_SLOPE * diameter + residual
    return float(max(height, 0.5 * diameter + _cfg.TURBINE_MIN_TIP_CLEARANCE))


def hub_ratio_on_grid(diameter: float, grid: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Grid values of H/D, ``low, low + step, ..., high`` for ``grid = (low, high, step)``,
    and their probabilities for a rotor of *diameter*.

    Each value takes the probability that the fleet relation of
    :func:`hub_height_for` puts H/D within half a step of it, both restricted to
    [low, high] and normalised: the fleet's own H/D distribution at this D cut to
    the range and collected on the grid. A value whose hub would leave less than
    ``TURBINE_MIN_TIP_CLEARANCE`` below the tip passes its probability to the
    lowest value that does not.
    """
    from math import erf, sqrt

    low, high, step = grid
    values = np.round(low + step * np.arange(round((high - low) / step) + 1), 10)
    mean = _cfg.HUB_HEIGHT_INTERCEPT + _cfg.HUB_HEIGHT_SLOPE * diameter
    cut = _cfg.HUB_HEIGHT_TRUNCATION
    floor = 0.5 * diameter + _cfg.TURBINE_MIN_TIP_CLEARANCE
    phi = lambda z: 0.5 * (1.0 + erf(z / sqrt(2.0)))

    def cdf(height: float) -> float:
        """CDF of max(fleet hub, floor)."""
        if height < floor:
            return 0.0
        z = min(max((height - mean) / _cfg.HUB_HEIGHT_SIGMA, -cut), cut)
        return (phi(z) - phi(-cut)) / (phi(cut) - phi(-cut))

    edges = np.clip(np.append(values - 0.5 * step, values[-1] + 0.5 * step), low, high) * diameter
    probabilities = np.diff([cdf(h) for h in edges])
    below = values * diameter < floor
    if below.all() or probabilities.sum() <= 0.0:
        raise ValueError(f"no H/D in [{low}, {high}] for D={diameter:.1f} m")
    probabilities[np.argmin(below)] += probabilities[below].sum()
    probabilities[below] = 0.0
    return values, probabilities / probabilities.sum()


# A draw that is not a consistent machine is redrawn; this bounds the loop.
_MAX_TURBINE_DRAWS = 200


def sample_turbine(
    rng: np.random.Generator, name: str = "U", diameter: float | None = None
) -> InductionTurbineType:
    """Draw one turbine, unique to the farm that will use it.

    A fixed catalogue of N types gives the surrogate N discrete points in
    turbine space, and a network can fit N points without learning any
    dependence on them. Sampling a fresh machine per farm removes that
    possibility: no two farms share a turbine, so the only way to predict is
    to use the turbine's properties as the continuous inputs they are.

    Diameter is uniform over ``TURBINE_DIAMETER_RANGE`` unless supplied (the
    scene sampler draws it first so farm area and turbine count can follow);
    hub height follows the fleet relation (:func:`hub_height_for`); curve
    parameters are uniform over the ranges fitted to real curves (`config`).
    Controller limits are drawn as the wind speeds at which they bind and
    converted to rpm and tip speed for this rotor.
    """
    if diameter is None:
        diameter = float(rng.uniform(*_cfg.TURBINE_DIAMETER_RANGE))
    hub_height = hub_height_for(rng, diameter)
    radius = 0.5 * diameter
    area = float(np.pi * radius**2)
    for _ in range(_MAX_TURBINE_DRAWS):
        tsr = float(rng.uniform(*_cfg.TURBINE_TSR_RANGE))
        u_min = float(rng.uniform(*_cfg.TURBINE_MIN_SPEED_WIND_RANGE))
        lo, hi = _cfg.TURBINE_TIP_LIMIT_WIND_RANGE
        u_tip = float(rng.uniform(max(lo, u_min + _cfg.TURBINE_TIP_LIMIT_MIN_GAP), max(hi, u_min + 2.0)))
        turbine = InductionTurbineType(
            name=name, diameter=float(diameter), hub_height=hub_height,
            rated_power=float(rng.uniform(*_cfg.TURBINE_SPECIFIC_POWER_RANGE) * area),
            cp_max=float(rng.uniform(*_cfg.TURBINE_CP_MAX_RANGE)),
            ct_optimal=float(rng.uniform(*_cfg.TURBINE_CT_OPTIMAL_RANGE)),
            optimal_tip_speed_ratio=tsr,
            minimum_rotor_speed=tsr * u_min / radius * 60.0 / (2.0 * np.pi),
            maximum_tip_speed=tsr * u_tip,
            induction_exponent=float(rng.uniform(*_cfg.TURBINE_INDUCTION_EXPONENT_RANGE)),
            thrust_slope=float(rng.uniform(*_cfg.TURBINE_THRUST_SLOPE_RANGE)),
            turbulence_smoothing=float(rng.uniform(*_cfg.TURBINE_SMOOTHING_RANGE)),
            cutin_wind_speed=float(rng.uniform(*_cfg.TURBINE_CUTIN_RANGE)),
            cutout_wind_speed=float(rng.uniform(*_cfg.TURBINE_CUTOUT_RANGE)),
            ct_idle=float(rng.uniform(*_cfg.TURBINE_CT_IDLE_RANGE)),
            ct_parked=float(rng.uniform(*_cfg.TURBINE_CT_PARKED_RANGE)),
        )
        # `TURBINE_CT_IDLE_ZERO_SHARE` (default 0: no draw, the stream unchanged): both stopped thrusts 0.
        if _cfg.TURBINE_CT_IDLE_ZERO_SHARE > 0.0 and rng.random() < _cfg.TURBINE_CT_IDLE_ZERO_SHARE:
            turbine = replace(turbine, ct_idle=0.0, ct_parked=0.0)
        try:
            curve = turbine.ct_curve
        except ValueError:
            continue
        if curve.max() > _cfg.TURBINE_MAX_CT or curve[_CURVE_WS >= 8.0].max() > _cfg.TURBINE_MAX_CT_ABOVE_8MS:
            continue
        return turbine
    raise RuntimeError(f"no consistent turbine in {_MAX_TURBINE_DRAWS} draws for D={diameter:.0f} m")


def generic_catalogue(
    n: int | None = None, seed: int | None = None
) -> tuple[GenericTurbine, ...]:
    """Sample a reproducible catalogue of parametric OOWL turbines.

    Diameter, specific power, hub/diameter ratio, ``cp_max``, ``ct_rated`` and
    the cut-in/cut-out speeds are drawn independently over the ranges in
    `config`. Rated power follows from specific power and rotor area, which is
    what sets the rated wind speed, so every sampled turbine is a physically
    consistent machine rather than an arbitrary parameter tuple.
    """
    n = _cfg.N_GENERIC_TURBINES if n is None else int(n)
    seed = _cfg.GENERIC_TURBINE_SEED if seed is None else int(seed)
    rng = np.random.default_rng(seed)

    # Stratified in diameter so the catalogue covers the range evenly instead
    # of clumping, which matters with only ~32 samples.
    lo, hi = _cfg.GENERIC_DIAMETER_RANGE
    edges = np.linspace(lo, hi, n + 1)
    diameter = edges[:-1] + rng.uniform(size=n) * np.diff(edges)

    specific_power = rng.uniform(*_cfg.GENERIC_SPECIFIC_POWER_RANGE, size=n)
    hub_ratio = rng.uniform(*_cfg.GENERIC_HUB_DIAMETER_RATIO_RANGE, size=n)
    cp_max = rng.uniform(*_cfg.GENERIC_CP_MAX_RANGE, size=n)
    ct_rated = rng.uniform(*_cfg.GENERIC_CT_RATED_RANGE, size=n)
    cutin = rng.uniform(*_cfg.GENERIC_CUTIN_RANGE, size=n)
    cutout = rng.uniform(*_cfg.GENERIC_CUTOUT_RANGE, size=n)

    area = np.pi * (0.5 * diameter) ** 2
    return tuple(
        GenericTurbine(
            name=f"G{i:02d}",
            diameter=float(diameter[i]),
            hub_height=float(hub_ratio[i] * diameter[i]),
            rated_power=float(specific_power[i] * area[i]),
            cp_max=float(cp_max[i]),
            ct_rated=float(ct_rated[i]),
            cutin_wind_speed=float(cutin[i]),
            cutout_wind_speed=float(cutout[i]),
        )
        for i in range(n)
    )


# The generated catalogue the scenes draw from.
GENERIC_TURBINES: tuple[GenericTurbine, ...] = generic_catalogue()

# Real, measured PyWake turbines. Held out of training; see the module
# docstring. Ordered by rotor diameter.
REAL_TURBINES: tuple[TurbineType, ...] = (
    PyWakeTurbine("V52", 52.0, 44.0, "py_wake.examples.data.v52", "V52"),
    PyWakeTurbine("V80", 80.0, 70.0, "py_wake.examples.data.hornsrev1", "V80"),
    PyWakeTurbine("SWT23", 93.0, 65.0, "py_wake.examples.data.lillgrund", "SWT23"),
    PyWakeTurbine(
        "DTU10MW", 178.3, 119.0, "py_wake.examples.data.dtu10mw", "DTU10MW"
    ),
    # Appended later: reference and measured curves from NREL's turbine-models
    # archive and the IEA 22 MW reference turbine. Hub heights from the
    # archive's spec files (V82: the middle of its 59-80 m options).
    TabularTurbine("V82", 82.0, 70.0, "VestasV82_1.65MW_82.csv"),
    TabularTurbine("NREL5MW", 126.0, 90.0, "NREL_Reference_5MW_126.csv"),
    TabularTurbine("IEA3.4MW", 130.0, 110.0, "IEA_Reference_3.4MW_130.csv"),
    TabularTurbine("LEANWIND8MW", 164.0, 110.0, "LEANWIND_Reference_8MW_164.csv"),
    TabularTurbine("Bespoke6MW", 170.0, 115.0, "2023NREL_Bespoke_6MW_170.csv"),
    TabularTurbine("IEA10MW", 198.0, 119.0, "IEA_Reference_10MW_198.csv"),
    TabularTurbine("IEA15MW", 240.0, 150.0, "IEA_Reference_15MW_240.csv"),
    TabularTurbine(
        "IEA22MW", 284.0, 170.0, "IEA-22-280-RWT_tabular.csv",
        columns=("Wind [m/s]", "Power [MW]", "Thrust Coefficient [-]"),
        power_to_watts=1.0e6, delimiter=";",
    ),
)

# The index into this tuple is the `type` PyWake is given, and is what the
# dataset stores, so the order is part of the data format: append only, and the
# generic block stays first.
TURBINE_TYPES: tuple[TurbineType, ...] = GENERIC_TURBINES + REAL_TURBINES

_BY_NAME = {t.name: (i, t) for i, t in enumerate(TURBINE_TYPES)}

if len(_BY_NAME) != len(TURBINE_TYPES):  # pragma: no cover - guards the format
    raise AssertionError("turbine names must be unique")


def turbine_type(key: str | int) -> TurbineType:
    """Look up a turbine by name or by stored index."""
    if isinstance(key, (int, np.integer)):
        return TURBINE_TYPES[int(key)]
    if key not in _BY_NAME:
        raise ValueError(f"unknown turbine {key!r}; expected one of {sorted(_BY_NAME)}")
    return _BY_NAME[key][1]


def turbine_index(key: str | int) -> int:
    """The PyWake ``type`` index for a turbine name or index."""
    if isinstance(key, (int, np.integer)):
        index = int(key)
        if not 0 <= index < len(TURBINE_TYPES):
            raise ValueError(f"turbine index {index} out of range")
        return index
    if key not in _BY_NAME:
        raise ValueError(f"unknown turbine {key!r}; expected one of {sorted(_BY_NAME)}")
    return _BY_NAME[key][0]


@lru_cache(maxsize=1)
def wind_turbines():
    """A PyWake ``WindTurbines`` holding every type, indexed as above."""
    from py_wake.wind_turbines import WindTurbines

    combined = WindTurbines.from_WindTurbine_lst([t.build() for t in TURBINE_TYPES])

    # The registry's diameters and hub heights are used for the model features
    # and for the spacing constraints, so they must match what PyWake will
    # actually simulate. Checked once, here, rather than trusted.
    for index, spec in enumerate(TURBINE_TYPES):
        actual_d = float(combined.diameter(index))
        actual_h = float(combined.hub_height(index))
        if abs(actual_d - spec.diameter) > 0.05 or abs(actual_h - spec.hub_height) > 0.05:
            raise AssertionError(
                f"{spec.name}: registry says D={spec.diameter}, hub={spec.hub_height} "
                f"but PyWake says D={actual_d}, hub={actual_h}"
            )
    return combined


@lru_cache(maxsize=None)
def _ct_table(index: int) -> tuple[np.ndarray, np.ndarray]:
    turbines = wind_turbines()
    values = np.atleast_1d(
        turbines.ct(_CURVE_WS, type=np.full(len(_CURVE_WS), index, dtype=int))
    ).astype(float)
    return _CURVE_WS, values


def ct_of(turbine: np.ndarray | int | str, ws: np.ndarray | float) -> np.ndarray:
    """Thrust coefficient at free-stream *ws* for each turbine type given.

    Interpolated from PyWake's own curve for that type, so the value the
    surrogate is told matches the physics the teacher applied.
    """
    if isinstance(turbine, str):
        turbine = turbine_index(turbine)
    # Always at least 1-d, so a scalar call still returns an indexable array.
    index = np.atleast_1d(np.asarray(turbine, dtype=int))
    speeds = np.atleast_1d(np.asarray(ws, dtype=float))
    # Broadcasting would silently accept some genuinely mismatched pairs, and a
    # wrong CT per turbine is a label-corrupting bug, so it is checked.
    if index.size != 1 and speeds.size != 1 and index.shape != speeds.shape:
        raise ValueError(
            f"turbine and ws must align: got shapes {index.shape} and {speeds.shape}"
        )
    index, speeds = np.broadcast_arrays(index, speeds)
    out = np.empty(index.shape, dtype=float)
    for value in np.unique(index):
        grid, curve = _ct_table(int(value))
        mask = index == value
        out[mask] = np.interp(speeds[mask], grid, curve)
    return out


def diameters(turbine: np.ndarray | int | str) -> np.ndarray:
    """Rotor diameter for each given turbine type."""
    if isinstance(turbine, str):
        turbine = turbine_index(turbine)
    return np.asarray(
        [TURBINE_TYPES[int(i)].diameter for i in np.asarray(turbine, dtype=int).ravel()]
    ).reshape(np.shape(turbine))


def hub_heights(turbine: np.ndarray | int | str) -> np.ndarray:
    """Hub height for each given turbine type."""
    if isinstance(turbine, str):
        turbine = turbine_index(turbine)
    return np.asarray(
        [
            TURBINE_TYPES[int(i)].hub_height
            for i in np.asarray(turbine, dtype=int).ravel()
        ]
    ).reshape(np.shape(turbine))
