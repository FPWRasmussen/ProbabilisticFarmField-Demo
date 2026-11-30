"""Turbines whose power and C_T curves PyWake is given at a few sampled speeds only (27 Oct).

`generate_fields.py` ``WD_CURVE_SAMPLES=1``, ``2`` or ``3`` (default off): every turbine type of a scene (each
neighbour farm's and the target's) is handed to PyWake as its turbine model's power and C_T at
a drawn set of speeds (the knots), `PowerCtTabular` with its linear method, and exactly those
knots are stored as the farm's C_T table. A network reading the table then sees exactly what
PyWake used, and tables of every length from `KNOTS_MIN` to `KNOTS_MAX` rows teach it to read a
table of any length.

Knots, ``WD_CURVE_SAMPLES=1`` (`draw_knots`): with probability `RANDOM_SHARE` n distinct speeds
uniform on `SPEED_RANGE`, n log-uniform integer in [`KNOTS_MIN`, `KNOTS_MAX`] (`_random_knots`);
else a data-sheet grid: step from `GRID_STEPS`, start uniform on `GRID_START`, end uniform on
`GRID_END`, the n speeds start, start + step, ... up to the end (at most `KNOTS_MAX`).

Knots, ``WD_CURVE_SAMPLES=2`` ("mixed", 27 Oct; `draw_mixed_knots`), from the turbine's own cut-in,
rated and cut-out speeds: with probability `PURE_RANDOM_SHARE` mode 1's random knots; else the
union of a grid covering the operating range (step from `MIXED_STEPS` with probabilities
`MIXED_STEP_PROBABILITIES`; start uniform in [0, max(0, cut-in - step)], the first point a random
phase uniform in [0, step) above it, so the grid begins below cut-in off round numbers; end
uniform in [cut-out, min(40, cut-out + `MIXED_END_MARGIN`)], the points up to the end, plus one
more when the last is still below cut-out and the next within `SPEED_RANGE`), m uniform integer in
[0, `MIXED_EXTRA_MAX`] extra speeds uniform on `SPEED_RANGE`, and each of the exact cut-in, rated
and cut-out speeds independently with probability `KEY_POINT_SHARE`; distinct in float32, at most
`KNOTS_MAX` (above, the grid and key points stay and the last-drawn extras go).

Knots, ``WD_CURVE_SAMPLES=3`` ("coarse", 28 Oct; `coarse_knots`): no draw at all, every turbine a plain
grid of ``WD_COARSE_KNOTS`` speeds evenly spaced inclusive over `SPEED_RANGE` (5: 0, 10, 20, 30, 40 m/s;
8: step 40/7; 15: step 40/14; 21: step 2) or, ``WD_COARSE_RANGE=cutin_cutout``, over the turbine's own
cut-in to cut-out (a real 5-point data sheet), far coarser than any data sheet the model trained on: the
test of the set encoder on tables it has rarely seen.

``WD_KNOT_MAX=cutout`` (modes 1 and 2; default the 40 m/s of `SPEED_RANGE`): the random speeds and the
grids end at the turbine's cut-out plus ``WD_KNOT_MARGIN_MS`` (2 m/s) instead of 40 m/s, so the knots are
spent where the curve lives (PyWake holds the last knot's value beyond it, zero above cut-out either way);
the last knot is kept at or beyond cut-out so the step is represented (random knots: the largest moved to
the top; grids: more steps until one is). *cutout_margin* None in the functions = off.

``WD_CT_CLOSURE=mixed`` (29 Oct; modes 1 and 2; default off, every table as drawn): how a table closes at
cut-in and cut-out, drawn per table with `CLOSURE_SHARES` from its own random stream (`close_knots`):

* ``sheet``: as drawn (the current tables: C_T ramps from the turbine's idle value to its operating one over
  the knot gap around cut-in, median 0.5 m/s in mode 2);
* ``sheet_zero``: as drawn with C_T and power zero at every knot outside cut-in to cut-out (a data sheet whose
  rows outside the operating range are zero, real_clusters.py's step closure);
* ``hard``: knots at cut-in and `HARD_STEP_MS` below it, at cut-out and that far above it (any drawn knot
  between dropped), so C_T steps within 0.01 m/s, the turbine's idle and parked values outside;
* ``hard_zero``: that with zeros outside (OOWL's ``Tabulated``: real_clusters.py's "hard" sets);
* ``open``: only the knots from cut-in to cut-out, both included: a data sheet without the rows outside its
  operating range, so PyWake holds the operating C_T below cut-in and the cut-out value above.

The cut-in and cut-out knots are float32 values at or inside the operating range, so the turbine operates at
both; tables longer than `KNOTS_MAX` lose drawn knots at random (never the closure's).

``WD_CURVE_SAMPLES=4`` ("both", 19 Nov, the final data set: report/final_dataset.md): each table's knots by mode 2 with
probability ``WD_CURVE_MODE2_SHARE`` (0.5) and else by mode 1, drawn per table from its own stream before the knots
(``mode`` 1 or 2 in the table's ``sampled_curve`` record), so the v22-v25 mixture's half of tables of each mode comes
from one folder. ``WD_CT_CLOSURE_SHARE`` (with ``WD_CT_CLOSURE=mixed``, default 1: every table closed as in v24 and
v25): only that share of the tables gets a closure drawn from `CLOSURE_SHARES`, the others stay as drawn (no
``closure`` in the record, as v22 and v23). 0.5 gives the mixture's shares per table.

Knots and C_T values are rounded to float32 before PyWake sees them, so the stored float32 table
is the table PyWake interpolates.

PyWake's linear method is ``np.interp`` over the knots (`py_wake.utils.gradients.interp`), which
holds the first and last knot's values outside the knots; `SampledCurveTurbine.ct_at` is the same
``np.interp``. PyWake's default additional models (`SimpleYawModel`, `DensityScale(1.225)`) leave
C_T unchanged at zero yaw and without an air-density input, as in the teacher.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

KNOTS_MIN, KNOTS_MAX = 5, 200  # knots per curve; KNOTS_MAX is also the stored table width
SPEED_RANGE = (0.0, 40.0)  # m/s, random knots
RANDOM_SHARE = 0.5  # of the curves with random knots; the rest data-sheet grids
GRID_STEPS = (0.25, 0.5, 1.0, 2.0)  # m/s
GRID_START = (0.0, 4.0)  # m/s, uniform
GRID_END = (20.0, 40.0)  # m/s, uniform
# WD_CURVE_SAMPLES=2 ("mixed").
PURE_RANDOM_SHARE = 0.2  # of the curves with mode 1's random knots only; the rest mixed
MIXED_STEPS = (0.5, 1.0, 2.0)  # m/s, grid step
MIXED_STEP_PROBABILITIES = (0.25, 0.55, 0.2)
MIXED_END_MARGIN = 5.0  # m/s, grid end uniform in [cut-out, min(40, cut-out + this)]
MIXED_EXTRA_MAX = 50  # extra random speeds, uniform integer count in [0, this]
KEY_POINT_SHARE = 0.5  # each of cut-in, rated and cut-out included independently with this

# WD_CURVE_SAMPLES=3 ("coarse"): WD_COARSE_KNOTS knots, default; at least 2, at most KNOTS_MAX.
COARSE_KNOTS_DEFAULT = 21  # step 2 m/s over SPEED_RANGE

# WD_CT_CLOSURE=mixed: closures and their shares per table (`close_knots`). Half the tables close with a step
# within HARD_STEP_MS (the catalogue's tables as OOWL's Tabulated reads them), a third as the data-sheet step of
# every set so far (the generated tables), a tenth open (an unclosed data sheet).
CLOSURES = ("sheet", "sheet_zero", "hard", "hard_zero", "open")
CLOSURE_SHARES = (0.35, 0.15, 0.2, 0.2, 0.1)
HARD_STEP_MS = 0.01  # m/s, OOWL's Tabulated and real_clusters.py's "hard" sets
ZERO_CLOSURES = ("sheet_zero", "hard_zero")


def _random_knots(rng: np.random.Generator, top: float = SPEED_RANGE[1], cut_out: float | None = None) -> np.ndarray:
    """n log-uniform in [`KNOTS_MIN`, `KNOTS_MAX`] distinct float32 speeds uniform on [`SPEED_RANGE`'s start,
    *top*]; with *cut_out* the largest moved to *top* when all are below it."""
    n = int(np.exp(rng.uniform(np.log(KNOTS_MIN), np.log(KNOTS_MAX + 1))))
    n = min(max(n, KNOTS_MIN), KNOTS_MAX)
    knots = np.empty(0, dtype=np.float32)
    while len(knots) < n:  # distinct in float32 (a repeat is all but impossible)
        knots = np.unique(np.concatenate([knots, rng.uniform(SPEED_RANGE[0], top, n - len(knots)).astype(np.float32)]))
    if cut_out is not None and knots[-1] < cut_out:
        knots[-1] = np.float32(top)
    return knots


def _top(turbine, cutout_margin: float | None) -> tuple[float, float | None]:
    """``(top, cut_out)``: the knots' upper end, `SPEED_RANGE`'s or the turbine's cut-out plus
    *cutout_margin*, and the cut-out to keep a knot at or beyond (None when off)."""
    if cutout_margin is None:
        return SPEED_RANGE[1], None
    cut_out = float(turbine.cutout_wind_speed)
    return cut_out + cutout_margin, cut_out


def draw_knots(rng: np.random.Generator, turbine=None, cutout_margin: float | None = None) -> tuple[float, ...]:
    """One curve's knots, ``WD_CURVE_SAMPLES=1`` (sorted, distinct, float32 values as Python
    floats; see the module); *turbine* only with *cutout_margin* (``WD_KNOT_MAX=cutout``)."""
    top, cut_out = _top(turbine, cutout_margin)
    if rng.random() < RANDOM_SHARE:
        knots = _random_knots(rng, top, cut_out)
    else:
        step = float(rng.choice(GRID_STEPS))
        start, end = rng.uniform(*GRID_START), rng.uniform(min(GRID_END[0], top), min(GRID_END[1], top))
        n = min(int(np.floor((end - start) / step)) + 1, KNOTS_MAX)
        grid = start + step * np.arange(n)
        while cut_out is not None and grid[-1] < cut_out and len(grid) < KNOTS_MAX:  # cover cut-out
            grid = np.append(grid, grid[-1] + step)
        knots = np.unique(grid.astype(np.float32))
    return tuple(float(k) for k in knots)


def draw_mixed_knots(rng: np.random.Generator, turbine, cutout_margin: float | None = None) -> tuple[float, ...]:
    """One curve's knots, ``WD_CURVE_SAMPLES=2``, for *turbine* (its ``cutin_wind_speed``,
    ``rated_wind_speed``, ``cutout_wind_speed``; sorted, distinct, float32 values as Python
    floats; see the module); *cutout_margin*: ``WD_KNOT_MAX=cutout``."""
    top, cut_out_top = _top(turbine, cutout_margin)
    if rng.random() < PURE_RANDOM_SHARE:
        return tuple(float(k) for k in _random_knots(rng, top, cut_out_top))
    cut_in, rated, cut_out = (float(v) for v in (turbine.cutin_wind_speed, turbine.rated_wind_speed,
                                                  turbine.cutout_wind_speed))
    step = float(rng.choice(MIXED_STEPS, p=MIXED_STEP_PROBABILITIES))
    first = rng.uniform(0.0, max(0.0, cut_in - step)) + rng.uniform(0.0, step)
    end = rng.uniform(cut_out, max(cut_out, min(top, cut_out + MIXED_END_MARGIN)))
    grid = first + step * np.arange(int(np.floor((end - first) / step)) + 1)
    if grid[-1] < cut_out and grid[-1] + step <= top:  # cover cut-out (always possible with a cut-out top)
        grid = np.append(grid, grid[-1] + step)
    extras = rng.uniform(SPEED_RANGE[0], top, int(rng.integers(0, MIXED_EXTRA_MAX + 1))).astype(np.float32)
    keys = [v for v in (cut_in, rated, cut_out) if rng.random() < KEY_POINT_SHARE]
    base = np.unique(np.concatenate([grid.astype(np.float32), np.asarray(keys, dtype=np.float32)]))
    extras = extras[~np.isin(extras, base)]
    _, first_seen = np.unique(extras, return_index=True)
    extras = extras[np.sort(first_seen)][:max(0, KNOTS_MAX - len(base))]  # distinct, in draw order
    knots = np.unique(np.concatenate([base[:KNOTS_MAX], extras]))
    return tuple(float(k) for k in knots)


def coarse_knots(n: int, low: float = SPEED_RANGE[0], high: float = SPEED_RANGE[1]) -> tuple[float, ...]:
    """*n* speeds evenly spaced from *low* to *high*, both included (``WD_CURVE_SAMPLES=3``;
    float32 values as Python floats, distinct for 2 <= n <= `KNOTS_MAX`)."""
    if not 2 <= n <= KNOTS_MAX:
        raise ValueError(f"WD_COARSE_KNOTS={n}: 2 to {KNOTS_MAX}")
    return tuple(float(k) for k in np.linspace(low, high, n).astype(np.float32))


def _inside(value: float, up: bool) -> np.float32:
    """*value* in float32, moved one float32 step *up* (or down) when rounding put it outside."""
    f = np.float32(value)
    if (up and float(f) < value) or (not up and float(f) > value):
        f = np.nextafter(f, np.float32(np.inf if up else -np.inf))
    return f


def close_knots(rng: np.random.Generator, knots: tuple[float, ...], turbine, closure: str) -> tuple[float, ...]:
    """*knots* closed by *closure* at *turbine*'s cut-in and cut-out (`CLOSURES`; the values follow in
    `SampledCurveTurbine.table`); *rng* only drops knots above `KNOTS_MAX`."""
    if closure in ("sheet", "sheet_zero"):
        return knots
    cut_in = _inside(float(turbine.cutin_wind_speed), up=True)
    cut_out = _inside(float(turbine.cutout_wind_speed), up=False)
    drawn = np.asarray(knots, dtype=np.float32)
    if closure == "open":
        closing = np.array([cut_in, cut_out], dtype=np.float32)
        drawn = drawn[(drawn > cut_in) & (drawn < cut_out)]
    elif closure in ("hard", "hard_zero"):
        below, above = np.float32(float(cut_in) - HARD_STEP_MS), np.float32(float(cut_out) + HARD_STEP_MS)
        closing = np.array([below, cut_in, cut_out, above], dtype=np.float32)
        drawn = drawn[~(((drawn >= below) & (drawn <= cut_in)) | ((drawn >= cut_out) & (drawn <= above)))]
    else:
        raise ValueError(f"closure {closure!r}: one of {CLOSURES}")
    excess = len(drawn) + len(closing) - KNOTS_MAX
    if excess > 0:
        drawn = np.delete(drawn, rng.choice(len(drawn), excess, replace=False))
    return tuple(float(k) for k in np.unique(np.concatenate([drawn, closing])))


def _curves(turbine):
    """The object with the turbine's ``power(ws)`` and ``ct(ws)`` (CorRESWakeSurrogate turbines)."""
    if hasattr(turbine, "model"):  # InductionTurbineType
        return turbine.model
    if hasattr(turbine, "oowl_turbine"):  # GenericTurbine
        return turbine.oowl_turbine()
    raise TypeError(f"no power and C_T curves for {type(turbine).__name__}")


@dataclass(frozen=True)
class SampledCurveTurbine:
    """*turbine* (a CorRESWakeSurrogate turbine type) known to PyWake only at *knots* (m/s).

    Hashable and equal for equal turbine and knots (the teacher caches its PyWake model by the
    scene's turbines). Everything WakeData reads of a turbine is here: `build`, `ct_at`,
    `ct_curve`, `as_record`, `rated_wind_speed`, the geometry."""

    turbine: object
    knots: tuple[float, ...]
    closure: str = ""  # `CLOSURES` (WD_CT_CLOSURE), "" = as drawn without the option
    mode: int = 0  # the table's knot mode with WD_CURVE_SAMPLES=4 (1 or 2), 0 = the folder's one mode

    @property
    def name(self) -> str:
        return self.turbine.name

    @property
    def diameter(self) -> float:
        return self.turbine.diameter

    @property
    def hub_height(self) -> float:
        return self.turbine.hub_height

    @property
    def rotor_area(self) -> float:
        return self.turbine.rotor_area

    @property
    def rated_wind_speed(self) -> float:
        return self.turbine.rated_wind_speed

    @property
    def specific_power(self) -> float:
        return self.turbine.specific_power

    @cached_property
    def table(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(speeds, power W, C_T)`` at the knots, float64; speeds and C_T float32 values. A zero closure
        (`ZERO_CLOSURES`) sets power and C_T to zero at the knots outside cut-in to cut-out."""
        curves = _curves(self.turbine)
        ws = np.asarray(self.knots, dtype=np.float64)
        ct = np.asarray(curves.ct(ws), dtype=np.float32).astype(np.float64)
        power = np.asarray(curves.power(ws), dtype=np.float64)
        if self.closure in ZERO_CLOSURES:
            outside = (ws < float(self.turbine.cutin_wind_speed)) | (ws > float(self.turbine.cutout_wind_speed))
            ct[outside], power[outside] = 0.0, 0.0
        return ws, power, ct

    def build(self):
        """PyWake's ``WindTurbine``: `PowerCtTabular` on the knots, linear interpolation."""
        from py_wake.wind_turbines import WindTurbine
        from py_wake.wind_turbines.power_ct_functions import PowerCtTabular

        ws, power, ct = self.table
        return WindTurbine(name=self.name, diameter=self.diameter, hub_height=self.hub_height,
                           powerCtFunction=PowerCtTabular(ws, power, "W", ct, method="linear"))

    def ct_at(self, ws: np.ndarray | float) -> np.ndarray:
        """C_T at *ws* as PyWake interpolates the knots (the end values outside them)."""
        knots, _, ct = self.table
        return np.interp(np.asarray(ws, dtype=float), knots, ct)

    @property
    def ct_curve(self) -> np.ndarray:
        """`ct_at` on CorRESWakeSurrogate's ``_CURVE_WS``."""
        from corres_wake_surrogate.turbines import _CURVE_WS

        return self.ct_at(_CURVE_WS)

    def as_record(self) -> dict:
        """The turbine's record plus ``sampled_curve``: the knots (m/s) and C_T PyWake was given (and the
        ``closure`` with WD_CT_CLOSURE, the knot ``mode`` with WD_CURVE_SAMPLES=4)."""
        ws, _, ct = self.table
        return {**self.turbine.as_record(), "sampled_curve": {"ws": ws.tolist(), "ct": ct.tolist(),
                                                              **({"closure": self.closure} if self.closure else {}),
                                                              **({"mode": self.mode} if self.mode else {})}}


def sample_curves(turbines, rng: np.random.Generator, mode: int = 1, coarse: int = COARSE_KNOTS_DEFAULT,
                  coarse_range: str = "", cutout_margin: float | None = None,
                  closures: np.random.Generator | None = None, closure_share: float = 1.0,
                  modes: np.random.Generator | None = None, mode2_share: float = 0.5) -> tuple[SampledCurveTurbine, ...]:
    """Each of *turbines* with knots drawn from *rng* in turn: ``WD_CURVE_SAMPLES`` *mode* 1 `draw_knots`, 2
    `draw_mixed_knots` (both with *cutout_margin*, ``WD_KNOT_MAX=cutout``), 4 ("both", 19 Nov) per table mode 2 with
    probability *mode2_share* drawn from *modes*, else mode 1, and 3 every turbine `coarse_knots` (*coarse* knots over
    `SPEED_RANGE` or, *coarse_range* ``cutin_cutout``, its own cut-in to cut-out, no draw). With *closures*
    (``WD_CT_CLOSURE=mixed``, modes 1, 2 and 4) each table's closure is drawn from it (`CLOSURE_SHARES`,
    `close_knots`) after all the knots, and with *closure_share* below 1 (``WD_CT_CLOSURE_SHARE``) only for that share
    of the tables, one draw per table first, the others kept as drawn (closure "")."""
    if mode in (1, 2, 4):
        if mode == 4:
            table_modes = [2 if modes.random() < mode2_share else 1 for _ in turbines]
        else:
            table_modes = [mode] * len(turbines)
        knots = [(draw_knots if m == 1 else draw_mixed_knots)(rng, t, cutout_margin) for t, m in zip(turbines, table_modes)]
        recorded = table_modes if mode == 4 else [0] * len(turbines)
        if closures is None:
            return tuple(SampledCurveTurbine(t, k, mode=m) for t, k, m in zip(turbines, knots, recorded))
        if closure_share >= 1.0:
            kinds = [str(closures.choice(CLOSURES, p=CLOSURE_SHARES)) for _ in turbines]
        else:
            kinds = [str(closures.choice(CLOSURES, p=CLOSURE_SHARES)) if closures.random() < closure_share else ""
                     for _ in turbines]
        return tuple(SampledCurveTurbine(t, close_knots(closures, k, t, c) if c else k, c, m)
                     for t, k, c, m in zip(turbines, knots, kinds, recorded))
    if closures is not None:
        raise ValueError("WD_CT_CLOSURE closes the drawn tables of modes 1, 2 and 4")
    if mode == 3:
        if coarse_range == "cutin_cutout":
            return tuple(SampledCurveTurbine(t, coarse_knots(coarse, float(t.cutin_wind_speed), float(t.cutout_wind_speed)))
                         for t in turbines)
        if coarse_range:
            raise ValueError(f"WD_COARSE_RANGE={coarse_range!r}: '' (0-40 m/s) or 'cutin_cutout'")
        knots = coarse_knots(coarse)
        return tuple(SampledCurveTurbine(t, knots) for t in turbines)
    raise ValueError(f"WD_CURVE_SAMPLES mode {mode}: 1, 2, 3 or 4")
