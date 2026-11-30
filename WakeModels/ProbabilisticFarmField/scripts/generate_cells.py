"""Training data for the agreed definition of PFF v2 stage 1 (report/pff_v2_cells.md, 'Generator'): pilot only.

A statement of a farm is its outline (holes sometimes), its turbine and count (known, stage 1), a minimum spacing
and a preference field over the outline. Its valid layouts follow the hard-core process with that preference:
density proportional to prod_i f(x_i) over the layouts with every turbine inside the outline and every pair at least
the minimum spacing apart. The map is the mean of the valid layouts: K encoding layouts are drawn and stored, and the
cells' weights are their mean counts (`pff.cells.cells_from_draws`), so the map matches the hidden truth's
distribution by construction. The hidden truths are further, independent layouts of the same process (their own
random stream, keyed by the truth seed), labelled by PyWake through pff.statements' stock path.

Per scene (WakeData's scene sampler through `pff.statements.scene_spec`: the outlines, counts, target and wind
direction, the turbine PF15), each farm is, with the scene's share p_known ~ U(0, 1), a known farm (a list: one
layout of its statement, given exactly), else with probability `SHIFT_SHARE` a shifted design (a design layout moved
as a whole by an unknown offset, uniform in a disc of radius U(`SHIFT_D`) rotor diameters, kept inside the outline),
else a map. Preference fields (`draw_field`, each in (0, 1]): flat, edge band, half farm, clusters, smooth random
field. Holes: with probability `HOLE_SHARE` one or two ellipses cut out of the outline. Minimum spacing: `SPACING_D`
rotor diameters (the floor) with probability `FLOOR_SHARE`, else uniform up to `SPACING_SHARE` of the mean spacing
sqrt(area / n), never above a packing fraction of `MAX_PACKING`.

Sampler (`sample_layouts`): random sequential adsorption with the preference as acceptance probability for the
starts, then Metropolis sweeps over the turbines, all chains at once: JointStructure's `mcmc` (scripts/joint_cases.py:
local Gaussian moves adapted in the first half, a share of global uniform moves, accepted when valid) with the
preference ratio f(new) / f(old) as acceptance probability. Every stored layout is the end of its own chain, so the
encoding layouts and the truths are independent draws. Sweeps: `SWEEPS` by packing fraction.

Points: WakeData's (`generate_fields._points`, kinds 4 and 6 kept only at known farms, as pff_v1) and, per map or
shifted farm, `INTERIOR` points inside its area and `BAND` in the 1 km band around it (holes included).

Stages (PF_STAGE): ``pilot`` generates PF_SCENES scenes from PF_FIRST_SCENE into PF_OUT and runs the checks
(``check`` alone: the checks on an existing folder): the map equals the mean of the draws (cell weights against an
independent count per patch, their sum the count), every layout valid, the truths independent of the encoding (another
truth seed leaves every input bit-identical and moves the truths, the same seeds reproduce the scene, no truth equals
an encoding layout), labels finite, and the cost per statement.

Options: PF_STAGE, PF_OUT (outputs/data/pff_cells_v2_pilot), PF_SCENES (20), PF_FIRST_SCENE (3 000 000), PF_SEED,
PF_TRUTH_SEED, PF_ENCODING (256 layouts per map), PF_TRUTHS (1), PF_MAX_TURBINES (0: no limit; else scenes with more
turbines are skipped, the local pilot's guard), PF_WORKERS (1: processes, one scene each).

The agreed input definition of 10 Nov (PF_V2=1, report/pff_v2_generator.md, off: everything above, unchanged). A farm
is stated by its map, a regularity and a minimum spacing, the last two as ranges (pff/layouts.py: the regularity dial,
the hard core and the jittered lattice with a preference, what a regularity allows of the minimum spacing, the
compiled samplers). Per farm the statement law draws the preference field (`FIELDS_V2`, flattened just as far as
needed for the statement's mean spacing to be at least `ROOM_D` rotor diameters), then the regularity range and,
within what it allows, the minimum-spacing range (`statement_ranges`: each the full default, a sub-range or a single
value, shares `RANGE_SHARES`). Every encoding layout and every truth draws its own regularity, then its own minimum spacing
(`layouts.draw_process`), then its layout (`layouts.draw_layouts`): the encoding from stream "encoding", the truths
from stream "truth", so the map (the mean of the encoding layouts) is the mean of the statement's layouts and the
truth is one more of them. A known farm is one layout of its statement. A shifted design is one layout of its
statement inside the outline set back by the shift radius (so every offset keeps it inside) and is stated with that
layout's own regularity and minimum spacing. PF_CONDITIONS flow conditions per scene share the statement, the
encoding and the points, each with its own wind speed (stream "flow", as pff.statements.flow_condition) and truths.

More stages: ``sampler`` compares the compiled samplers with the pilot's `sample_layouts` and with dial_cases'
jittered lattice on `SAMPLER_CASES` (density map, closest pair, nearest-neighbour statistics, edge share, row
index) and the sweep schedule with `SAMPLER_LONG` times as many sweeps (report/pff_v2_generator_sampler.json).
``generate`` makes one task of a full set: parts PF_TASK x PF_TASK_PARTS onwards (SLURM_ARRAY_TASK_ID overrides
PF_TASK), part p the scene ids PF_FIRST_SCENE + p x PF_PART_SCENES onwards, as ``part_PPPPP.npz`` with its checks in
``part_PPPPP.json`` (a part that exists is skipped). PF_SPLIT_PARTS (0, no limit) is the split's part count: no task
writes a part at or beyond it, so the last task of a split that does not divide evenly stops there (`task_parts`).
More options: PF_V2, PF_CONDITIONS (1), PF_TASK (0), PF_TASK_PARTS (1), PF_PART_SCENES (100).

PF_FLOOR_ATOM (17 Nov, report/pff_v2_cells3.md Sections 11 and 12; default 0, off: as above, the same draws): with
this probability a farm's minimum-spacing statement is at the floor whatever its density (`statement_ranges`): half
of them the single value of the floor, half a sub-range from the floor to at most `FLOOR_ATOM_WIDTH_D` above it. The
generator otherwise states the floor only for packed farms (no room above it), while the uniform farm's hard core and
PFF's stored farms are sparse farms stated there. One more draw per farm when on.

PF_FLOW_TI=1 (12 Nov, report/pff_v2_cells3.md; default off: every scene at the one ambient TI `statements.TI`, 0.06):
each flow condition's ambient TI is the one CorRESWakeSurrogate `sample_flow` draws with its wind speed (Dimitrov's
bounds at that speed, capped at `config.TI_MAX`), as WakeData's field sets (WakeField3D's training data) draw it.
The wind speeds are the same as without it (the same draws), z0 and the wind frame stay fixed as in WakeData. The
truths are labelled at their condition's TI, kept as ``condition_ti`` (rows, C) beside ``condition_ws``.

PF_PAIRED (18 Nov, report/pff_v2_cells3.md Section 13; default 0, off: as above, the same draws and files): this share
of the scene ids (stream "pair", ``generate`` only) is made PF_PAIR_STATEMENTS (3) times, as rows of one part with
the same ``scene_id`` and ``scene_variant`` 0, 1, ... Variant 0 is the scene as without the option. In variant v > 0
every map farm keeps its whole statement but the upper end of its minimum-spacing range, which is drawn again
uniformly from its lower end to the largest any of its layouts allows (`paired_spacing`, stream "pair" per farm and
variant). Every other draw is the same in every variant: the statement stream, the encoding and truth seeds (common
random numbers: a truth draws the same regularity, component and spacing quantile and the same chain seed, so the
variants' truths differ only where the spacing forces it), the flows and the points' stream. The model so sees one
farm under several spacing statements, with far less layout noise in the difference than independent truths give.

Uncertain inputs beside the positions (27 Nov, PLAN.md 'Every input a distribution', report/pff_uncertain.md; each
default off: as above, the same draws and files; each needs PF_V2=1). PF_WS_LAW=1: each flow condition states its
wind speed at the reference height as a law around the condition's drawn speed (`pff.uncertain.draw_ws_law`: a delta
at it, a uniform or a truncated normal), and each truth draws its own speed from it, labelled at that speed (a
delta's truths keep the condition's speed, so its labels are today's). PF_TYPE_LAW=1: each farm states its turbine
type as a law (`pff.uncertain.draw_type_law`: a delta at PF15, a weighted set of whole types, a box of rotor diameter,
hub height and rated power, every type OOWL's idealised turbine), each truth draws one type per farm, and PyWake
labels it with those turbines (a farm whose truths are all PF15 gets `statements.TURBINE` itself). The laws come from
their own stream "law", the truths' speeds and types from "truth_law", so the positions, the points' stream and every
other draw stay as they were; the positions' statements keep their metres (their law does not read the type).
PF_ROTOR_INSIDE=1: every rotor inside the outline, not only its centre: the layouts are drawn in the outline set back
by half the largest diameter the farm's type allows (`rotor_region`; a set-back that leaves less than
`ROTOR_MIN_AREA` of the area keeps the outline and is recorded), a shifted design inside that set back further.

PF_TI_LAW=1 and PF_WD_LAW=1 (28 Nov, report/pff_uncertain.md Section 7; each default off: as above, the same draws and
files; each needs PF_V2=1): each flow condition states its ambient TI as a law around the condition's TI
(`pff.uncertain.draw_ti_law`) and its direction as a law of the offset from the scene's direction, around 0
(`draw_wd_law`), drawn from stream "law" after the speed's and the types' laws. Each truth draws its own TI and its own
offset from stream "truth_law" after its speed and types, and PyWake labels it at that TI with the wind from 270 plus
that offset in the frame (positions and points unchanged). A delta's truths keep the condition's TI and the frame's
direction, so its labels are those without the option.

PF_CORR_LAW=1 (30 Nov, report/pff_uncertain.md Section 10.2; default off: as above, the same draws and files; needs
PF_WS_LAW, PF_TI_LAW and PF_WD_LAW): each condition also states three rank correlations of its speed, TI and direction
(`pff.uncertain.draw_correlation`, stream "corr"), and its truths draw the three values together through the Gaussian
copula (`copula_uniforms`) from stream "truth_law" where the speed's were drawn, the types' after them. Stored as
``condition_corr`` (rows, C, 3). PF_CORR_FIXED=<rho> (the test arms): every condition states rho(ws, ti) = rho where
both laws are open, the other two 0 (`fixed_correlation`), the arms paired by their seeds.

Generator v3 options (1 Dec, report/pff_uncertain.md Section 13, the user's principles in PLAN.md; each default off: as
above, the same draws and files):
* PF_TYPE_V3=1 (with PF_TYPE_LAW): type laws by `pff.uncertain.draw_type_law_v3`: deltas and weighted sets of random
  valid turbines, and copula laws (each property its own law kind and width, symmetric rank correlations, no driver
  property). A share `MIXED_SHARE` of farms is mixed: each turbine of a truth draws its own type. Stored as
  ``farm_type_marginals`` (F, 3, 5), ``farm_type_corr`` (F, 3), ``farm_type_mixed`` (F,), and a mixed farm's per
  turbine types in ``truth_type_turbines`` (its rows of ``truth_type`` hold their mean).
* PF_WIDTH_LOG=1: the flow laws' half widths and sds log-uniform from near zero (`uncertain.WIDTH_LOG_RANGES`).
* PF_FLOW_CENTRES=1: each condition's wind speed and TI uniform and independent on `CENTRE_WS` and `CENTRE_TI`
  (instead of CorRESWakeSurrogate's site sampler with TI tied to the speed), so no site prior enters.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import shapely  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from pff import uncertain as uc  # noqa: E402

STAGE = os.environ.get("PF_STAGE", "") or "pilot"
V2 = os.environ.get("PF_V2", "") == "1"
FLOW_TI = os.environ.get("PF_FLOW_TI", "") not in ("", "0")
FLOOR_ATOM = float(os.environ.get("PF_FLOOR_ATOM", "") or 0.0)
PAIRED = float(os.environ.get("PF_PAIRED", "") or 0.0)
PAIR_STATEMENTS = int(os.environ.get("PF_PAIR_STATEMENTS", "") or 3)
OUT = Path(os.environ.get("PF_OUT", "") or ROOT / "outputs" / "data" / ("pff_gen2_pilot" if V2 else "pff_cells_v2_pilot"))
SCENES = int(os.environ.get("PF_SCENES", "") or 20)
FIRST_SCENE = int(os.environ.get("PF_FIRST_SCENE", "") or 3_000_000)
SEED = int(os.environ.get("PF_SEED", "") or 20261110)
TRUTH_SEED = int(os.environ.get("PF_TRUTH_SEED", "") or 20261111)
ENCODING = int(os.environ.get("PF_ENCODING", "") or 256)
TRUTHS = int(os.environ.get("PF_TRUTHS", "") or 1)
MAX_TURBINES = int(os.environ.get("PF_MAX_TURBINES", "") or 0)
WORKERS = int(os.environ.get("PF_WORKERS", "") or 1)
CONDITIONS = int(os.environ.get("PF_CONDITIONS", "") or 1)
TASK = int(os.environ.get("SLURM_ARRAY_TASK_ID", "") or os.environ.get("PF_TASK", "") or 0)
TASK_PARTS = int(os.environ.get("PF_TASK_PARTS", "") or 1)
PART_SCENES = int(os.environ.get("PF_PART_SCENES", "") or 100)
SPLIT_PARTS = int(os.environ.get("PF_SPLIT_PARTS", "") or 0)
WS_LAW = os.environ.get("PF_WS_LAW", "") == "1"
TYPE_LAW = os.environ.get("PF_TYPE_LAW", "") == "1"
ROTOR_INSIDE = os.environ.get("PF_ROTOR_INSIDE", "") == "1"
TI_LAW = os.environ.get("PF_TI_LAW", "") == "1"
WD_LAW = os.environ.get("PF_WD_LAW", "") == "1"
UNCERTAIN_ANY = WS_LAW or TYPE_LAW or ROTOR_INSIDE or TI_LAW or WD_LAW
if UNCERTAIN_ANY and not V2:
    raise SystemExit("PF_WS_LAW, PF_TYPE_LAW, PF_ROTOR_INSIDE, PF_TI_LAW and PF_WD_LAW belong to the agreed definition: "
                     "PF_V2=1")
CORR_LAW = os.environ.get("PF_CORR_LAW", "") == "1"
CORR_FIXED = float(os.environ["PF_CORR_FIXED"]) if os.environ.get("PF_CORR_FIXED", "") else None
if (CORR_LAW or CORR_FIXED is not None) and not (WS_LAW and TI_LAW and WD_LAW):
    raise SystemExit("PF_CORR_LAW and PF_CORR_FIXED correlate the three flow laws: PF_WS_LAW, PF_TI_LAW, PF_WD_LAW")
if CORR_FIXED is not None and not CORR_LAW:
    raise SystemExit("PF_CORR_FIXED states the test arms of PF_CORR_LAW=1")
TYPE_V3 = os.environ.get("PF_TYPE_V3", "") == "1"
WIDTH_LOG = os.environ.get("PF_WIDTH_LOG", "") == "1"
FLOW_CENTRES = os.environ.get("PF_FLOW_CENTRES", "") == "1"
if TYPE_V3 and not TYPE_LAW:
    raise SystemExit("PF_TYPE_V3 draws the type laws of PF_TYPE_LAW=1")
uc.WIDTH_LOG = WIDTH_LOG
MIXED_SHARE = 0.2  # PF_TYPE_V3: farms whose turbines draw their types one by one
CENTRE_WS, CENTRE_TI = (4.0, 25.0), (0.02, 0.30)  # PF_FLOW_CENTRES: m/s, ambient TI

SPACING_D, FLOOR_SHARE, SPACING_SHARE, MAX_PACKING = 2.0, 0.5, 0.7, 0.4
SHIFT_SHARE, SHIFT_D = 0.15, (0.5, 3.0)
HOLE_SHARE, HOLE_AXES_D, MIN_AREA_SHARE = 0.25, (2.0, 6.0), 0.7
FIELDS = ("flat", "edge", "half", "clusters", "smooth")
SWEEPS = ((0.1, 300), (0.25, 1000), (1.0, 3000))  # (packing fraction up to, Metropolis sweeps)
GLOBAL_SHARE, TARGET_ACCEPT = 0.1, 0.4  # joint_cases.py's
RSA_BATCH, RSA_TRIES = 16, 4000
POINTS, INTERIOR, BAND, BAND_M = 512, 24, 8, 1000.0
STREAMS = {"statement": 1, "encoding": 2, "truth": 3, "points": 4, "flow": 7, "pair": 8, "law": 9, "truth_law": 10,
           "corr": 11}
ROTOR_MIN_AREA, ROTOR_SEGMENTS = 0.3, 8  # PF_ROTOR_INSIDE: least area share of the set-back, arc segments a quarter
# its check: the arcs' chords (0.7 m at 8 segments and r = 150 m) and the samplers' own margin (pff_unc_v1: 28 of its
# training positions more than 1 m inside the rotor's margin, the one inspected 1.55 m) may cut this far in. The
# largest cut is recorded (``rotor_overhang_m``)
ROTOR_TOLERANCE_M = 2.0
KINDS = ("map", "list", "shifted")

# PF_V2=1: the statement law of the agreed definition (the processes' own constants are pff/layouts.py's)
RANGE_SHARES = (0.4, 0.4, 0.2)  # the full default range, a sub-range, a single value (regularity and spacing alike)
SINGLE_ENDS = 0.25  # of the single regularities: this share at each end (0 no rows, 1 a perfect lattice)
FLOOR_ATOM_WIDTH_D = 0.25  # PF_FLOOR_ATOM's sub-ranges reach at most this far above the floor (rotor diameters)
FIELDS_V2 = {"flat": 0.3, "edge": 0.14, "half": 0.14, "part": 0.14, "clusters": 0.14, "smooth": 0.14}
ROOM_D = 2.5  # the statement's mean spacing (rotor diameters) that a preference must leave: flattened until it does
INSET_AREA, INSET_TRIES = 0.3, 4  # a shifted design's set-back outline keeps this share of the area (else half the radius)
READ_MIN = 20  # fewest turbines for a dial reading (dial_report.REAL_MIN_TURBINES)
# Row index below which a layout of n turbines shows no rows, a n^b: 1.6 times the 95 % point of random layouts in
# regularity_dial.md's table of real farms (5.05 n^-0.82), which hard-core layouts at a high minimum spacing exceed
READ_NULL = (8.0, -0.82)
READ_TOL = 0.03  # the reading's allowance around a stated jitter range (mean spacings)
CELL_BUDGET = 1024  # cells per scene of the check's cut (tonight's run's)
SAMPLER_OUTLINE_D = ((0, 0), (44, 0), (48, 28), (20, 36), (-4, 18))  # the sampler check's outline (rotor diameters)
SAMPLER_HOLE_D = (20.0, 16.0, 4.0)  # its hole: centre and radius
SAMPLER_N, SAMPLER_CHAINS, SAMPLER_ROWS, SAMPLER_GRID = 40, 256, 128, 6  # turbines, layouts, of them read, density grid
SAMPLER_CASES = (  # name, preference field, with the hole, minimum spacing (rotor diameters)
    ("flat, hole, packing 0.09", {"kind": "flat"}, True, 2.0),
    ("half, packing 0.21", {"kind": "half", "point": [5192.0, 3776.0], "angle": 0.3, "floor": 0.05, "width_m": 472.0},
     False, 3.1),
    ("clusters, hole, packing 0.36", {"kind": "clusters", "centres": [[2360.0, 1888.0], [7552.0, 5664.0]],
                                      "radius_m": [1652.0, 2124.0], "floor": 0.1}, True, 4.0))
SAMPLER_DIAL = (0.1, 2.0)  # the jittered-lattice case against dial_cases: jitter, minimum spacing (rotor diameters)
SAMPLER_LONG, SAMPLER_LONG_SPACING = 4, (0.6, 0.75, 0.9)  # sweeps factor, minimum spacings (mean spacings)


# ---- preference fields ----

def draw_field(polygon, d: float, rng, kind: str | None = None) -> dict:
    """A preference field over *polygon* (rotor diameter *d*) as its parameters (JSON), of *kind* or one of `FIELDS`."""
    kind = str(rng.choice(FIELDS)) if kind is None else kind
    x0, y0, x1, y1 = polygon.bounds
    inside = lambda n: _inside(polygon, n, rng).tolist()  # noqa: E731
    if kind == "edge":
        return {"kind": kind, "floor": float(rng.uniform(0.05, 0.5)), "width_m": float(rng.uniform(0.5, 3.0) * d)}
    if kind == "half":
        return {"kind": kind, "point": inside(1)[0], "angle": float(rng.uniform(0, 2 * np.pi)),
                "floor": float(rng.uniform(0.02, 0.3)), "width_m": float(rng.uniform(0.5, 4.0) * d)}
    if kind == "clusters":
        k = int(rng.integers(1, 5))
        return {"kind": kind, "centres": inside(k), "radius_m": (rng.uniform(3.0, 10.0, k) * d).tolist(),
                "floor": float(rng.uniform(0.02, 0.3))}
    if kind == "smooth":
        m = 6
        wave = 2 * np.pi / (rng.uniform(10.0, 40.0, m) * d)
        angle = rng.uniform(0, 2 * np.pi, m)
        return {"kind": kind, "k": np.column_stack([wave * np.cos(angle), wave * np.sin(angle)]).tolist(),
                "phase": rng.uniform(0, 2 * np.pi, m).tolist(), "strength": float(rng.uniform(0.5, 1.5)),
                "origin": [0.5 * (x0 + x1), 0.5 * (y0 + y1)]}
    if kind == "part":  # a strip across the outline is filled (or left empty) and the rest nearly not
        return {"kind": kind, "point": inside(1)[0], "angle": float(rng.uniform(0, np.pi)),
                "half_m": float(rng.uniform(0.15, 0.4) * np.sqrt(polygon.area)), "empty": bool(rng.random() < 0.3),
                "floor": float(rng.uniform(0.005, 0.03)), "width_m": float(rng.uniform(0.25, 1.0) * d)}
    return {"kind": "flat"}


def field_values(field: dict, polygon, xy: np.ndarray) -> np.ndarray:
    """The preference f in (0, 1] at *xy* ``(N, 2)``."""
    kind = field["kind"]
    if kind == "flat":
        return np.ones(len(xy))
    if kind == "edge":
        distance = shapely.distance(polygon.boundary, shapely.points(xy))
        return field["floor"] + (1.0 - field["floor"]) * np.exp(-distance / field["width_m"])
    if kind == "half":
        normal = np.array([np.cos(field["angle"]), np.sin(field["angle"])])
        side = (xy - np.asarray(field["point"])) @ normal / field["width_m"]
        return field["floor"] + (1.0 - field["floor"]) / (1.0 + np.exp(-np.clip(side, -50, 50)))
    if kind == "part":
        normal = np.array([np.cos(field["angle"]), np.sin(field["angle"])])
        side = (field["half_m"] - np.abs((xy - np.asarray(field["point"])) @ normal)) / field["width_m"]
        side = -side if field["empty"] else side
        return field["floor"] + (1.0 - field["floor"]) / (1.0 + np.exp(-np.clip(side, -50, 50)))
    if kind == "clusters":
        centres, radius = np.asarray(field["centres"]), np.asarray(field["radius_m"])
        bumps = np.exp(-((xy[:, None] - centres[None]) ** 2).sum(-1) / (2.0 * radius[None] ** 2)).max(1)
        return field["floor"] + (1.0 - field["floor"]) * bumps
    g = np.cos((xy - np.asarray(field["origin"])) @ np.asarray(field["k"]).T + np.asarray(field["phase"])).sum(1)
    g = g / np.sqrt(len(field["phase"]))
    return np.exp(field["strength"] * (np.clip(g, -2.0, 2.0) - 2.0))


def _inside(polygon, n: int, rng) -> np.ndarray:
    """*n* points uniform in *polygon* (joint_cases.inside_points)."""
    x0, y0, x1, y1 = polygon.bounds
    share = polygon.area / ((x1 - x0) * (y1 - y0))
    out, have = [], 0
    while have < n:
        xy = rng.uniform((x0, y0), (x1, y1), size=(int(1.3 * (n - have) / share) + 16, 2))
        xy = xy[shapely.contains_xy(polygon, xy[:, 0], xy[:, 1])]
        out.append(xy)
        have += len(xy)
    return np.vstack(out)[:n]


def with_holes(polygon, d: float, rng):
    """*polygon* with one or two ellipses cut out (at least `MIN_AREA_SHARE` of its area and one piece left), or
    unchanged when that fails."""
    out = polygon
    for centre in _inside(polygon, int(rng.integers(1, 3)), rng):
        a, b = rng.uniform(*HOLE_AXES_D, 2) * d
        ellipse = shapely.affinity.rotate(shapely.affinity.scale(shapely.Point(centre).buffer(1.0, 16), a, b),
                                          float(rng.uniform(0, 180)))
        cut = out.difference(ellipse)
        if cut.geom_type == "Polygon" and cut.area >= MIN_AREA_SHARE * polygon.area:
            out = cut
    return out


# ---- the sampler ----

def sample_layouts(polygon, n: int, spacing: float, field: dict, chains: int, rng, sweeps: int | None = None) -> tuple:
    """``(chains, n, 2)`` layouts of the hard-core process with preference *field* in *polygon* (module docstring),
    each the end of its own chain, and a record (sweeps, local acceptance, the chains' edge share and mean nearest
    distance at half the sweeps and at the end)."""
    shapely.prepare(polygon)
    packing = n * np.pi * spacing ** 2 / 4.0 / polygon.area
    if sweeps is None:
        sweeps = next(s for limit, s in SWEEPS if packing <= limit)
    d2 = spacing ** 2
    xy = np.full((chains, n, 2), np.nan)
    f = np.ones((chains, n))
    for i in range(n):  # the starts: sequential adsorption, the preference as acceptance probability
        need = np.ones(chains, bool)
        tries = 0
        while need.any():
            k = np.flatnonzero(need)
            cand = _inside(polygon, len(k) * RSA_BATCH, rng)
            value = field_values(field, polygon, cand)
            ok = (rng.random(len(cand)) < value).reshape(len(k), RSA_BATCH)
            cand, value = cand.reshape(len(k), RSA_BATCH, 2), value.reshape(len(k), RSA_BATCH)
            if i:
                ok &= ((xy[k, None, :i] - cand[:, :, None]) ** 2).sum(-1).min(-1) >= d2
            hit, first = ok.any(1), ok.argmax(1)
            xy[k[hit], i], f[k[hit], i] = cand[hit, first[hit]], value[hit, first[hit]]
            need[k[hit]] = False
            tries += 1
            if tries > RSA_TRIES:
                raise RuntimeError(f"no room for turbine {i} of {n} at packing {packing:.2f}")
    step = np.full(chains, 0.5 * spacing)
    accepted, proposed, trace = np.zeros(chains), np.zeros(chains), {}
    for sweep in range(sweeps):
        acc, prop = np.zeros(chains), np.zeros(chains)
        for i in range(n):
            glob = rng.random(chains) < GLOBAL_SHARE
            cand = xy[:, i] + rng.normal(size=(chains, 2)) * step[:, None]
            if glob.any():
                cand[glob] = _inside(polygon, int(glob.sum()), rng)
            ok = shapely.contains_xy(polygon, cand[:, 0], cand[:, 1])
            gap = ((xy - cand[:, None]) ** 2).sum(-1)
            gap[:, i] = np.inf
            ok &= gap.min(1) >= d2
            value = np.ones(chains)
            value[ok] = field_values(field, polygon, cand[ok])
            ok &= rng.random(chains) * f[:, i] < value
            xy[ok, i], f[ok, i] = cand[ok], value[ok]
            acc += ok & ~glob
            prop += ~glob
        if sweep < sweeps // 2:
            step = np.clip(step * np.exp(0.5 * (acc / np.maximum(prop, 1.0) - TARGET_ACCEPT)), 0.01 * spacing,
                           4.0 * np.sqrt(polygon.area))
        else:
            accepted += acc
            proposed += prop
        if sweep + 1 in (sweeps // 2, sweeps):
            trace[sweep + 1] = _chain_stats(polygon, xy, spacing)
    half, end = trace[sweeps // 2], trace[sweeps]
    se = np.sqrt(half.var(0, ddof=1) / chains + end.var(0, ddof=1) / chains) if chains > 1 else np.full(2, np.nan)
    return xy, {"sweeps": int(sweeps), "packing": float(packing), "acceptance": float((accepted / np.maximum(proposed, 1)).mean()),
                "edge_share": [float(half[:, 0].mean()), float(end[:, 0].mean())],
                "nearest_over_spacing": [float(half[:, 1].mean()), float(end[:, 1].mean())],
                "half_to_end_z": ((end.mean(0) - half.mean(0)) / np.where(se > 0, se, np.nan)).tolist()}


def _chain_stats(polygon, xy: np.ndarray, spacing: float) -> np.ndarray:
    """(chains, 2): the share of turbines within spacing / 2 of the outline and the mean nearest distance / spacing."""
    chains, n = xy.shape[:2]
    edge = shapely.distance(polygon.boundary, shapely.points(xy.reshape(-1, 2))).reshape(chains, n) < 0.5 * spacing
    if n < 2:
        return np.column_stack([edge.mean(1), np.ones(chains)])
    diff = xy[:, None] - xy[:, :, None]
    dist = np.hypot(diff[..., 0], diff[..., 1]) + np.where(np.eye(n, dtype=bool), np.inf, 0.0)
    return np.column_stack([edge.mean(1), dist.min(-1).mean(1) / spacing])


def shifted_layouts(polygon, base: np.ndarray, radius: float, chains: int, rng) -> np.ndarray:
    """``(chains, n, 2)``: the design *base* moved as a whole by an offset uniform in the disc of *radius*, kept only
    with every turbine inside *polygon* (the zero offset is valid, so this ends)."""
    out = np.empty((chains, *base.shape))
    need = np.arange(chains)
    while len(need):
        r, a = radius * np.sqrt(rng.random(len(need))), rng.uniform(0, 2 * np.pi, len(need))
        cand = base[None] + np.stack([r * np.cos(a), r * np.sin(a)], -1)[:, None]
        ok = shapely.contains_xy(polygon, cand[..., 0].ravel(), cand[..., 1].ravel()).reshape(len(need), -1).all(1)
        out[need[ok]] = cand[ok]
        need = need[~ok]
    return out


def rotor_region(polygon, radius: float):
    """PF_ROTOR_INSIDE: *polygon* set back by *radius* (its largest piece), so a turbine centred in it keeps its whole
    rotor inside the outline; the outline itself where the set-back keeps less than `ROTOR_MIN_AREA` of its area."""
    inner = polygon.buffer(-radius, quad_segs=ROTOR_SEGMENTS)
    if inner.geom_type == "MultiPolygon":
        inner = max(inner.geoms, key=lambda g: g.area)
    if inner.is_empty or inner.geom_type != "Polygon" or inner.area < ROTOR_MIN_AREA * polygon.area:
        return polygon
    return inner


@lru_cache(maxsize=None)
def _turbine(diameter: float, hub: float, power: float):
    """PF_TYPE_LAW: OOWL's idealised turbine of (D, H, P) with PF15's other values (`pff.uncertain.RECORD`);
    PF15 itself is `statements.TURBINE`."""
    from pff import statements as st
    from pff.statements import GenericTurbine

    if uc.is_pf15((diameter, hub, power)):
        return st.TURBINE
    return GenericTurbine(name=f"PF_{diameter:.1f}_{hub:.1f}_{power / 1e6:.3f}", diameter=float(diameter),
                          hub_height=float(hub), rated_power=float(power), **uc.RECORD)


def truth_turbines(types: list, counts: list) -> tuple[np.ndarray, tuple]:
    """PF_TYPE_LAW: a truth's turbines for PyWake from each farm's drawn type *types* (D, H, P) and turbine count:
    ``(type index per turbine, turbines)``, PF15 alone as ``(zeros, (statements.TURBINE,))``."""
    keys = []
    for t, n in zip(types, counts):  # a farm's one type, or (PF_TYPE_V3 mixed) one per turbine
        t = np.asarray(t, dtype=float)
        keys += [tuple(float(v) for v in t)] * n if t.ndim == 1 else [tuple(float(v) for v in r) for r in t]
    unique = list(dict.fromkeys(keys))
    turbines = tuple(_turbine(*k) for k in unique)
    return np.array([unique.index(k) for k in keys], dtype=np.int64), turbines


# ---- scenes ----

def farm_statement(polygon, n: int, d: float, kind: str, rng) -> dict:
    """The statement of one farm: the (possibly holed) outline, count, minimum spacing, preference field and kind."""
    if kind != "list" and rng.random() < HOLE_SHARE:
        polygon = with_holes(polygon, d, rng)
    mean_spacing = np.sqrt(polygon.area / n)
    spacing = SPACING_D * d if rng.random() < FLOOR_SHARE else float(rng.uniform(SPACING_D * d, max(
        SPACING_D * d, SPACING_SHARE * mean_spacing)))
    spacing = min(spacing, np.sqrt(MAX_PACKING * 4.0 * polygon.area / (np.pi * n)))
    out = {"kind": kind, "polygon": polygon, "n": int(n), "diameter": d, "spacing": float(spacing),
           "field": draw_field(polygon, d, rng)}
    if kind == "shifted":
        out["shift_radius"] = float(rng.uniform(*SHIFT_D) * d)
    return out


# ---- PF_V2: statements of the agreed definition ----

def preference(field: dict, polygon):
    """The preference of *field* as a function of points ``(N, 2)``: its values over its largest (``peak``), a share
    ``blend`` of it flat."""
    blend, peak = field.get("blend", 0.0), field.get("peak", 1.0)
    return lambda xy: (1.0 - blend) * field_values(field, polygon, xy) / peak + blend


def statement_region(polygon, n: int, d: float, field: dict):
    """The sampler's region of a statement and its spacing limits. A preference that leaves a mean spacing below
    `ROOM_D` rotor diameters is flattened by the smallest flat share that restores it (``blend`` and ``peak``, set in
    *field*): with f over its largest value averaging a over the outline, the share t gives the area
    A ((1 - t) a + t), so t = (q - a) / (1 - a) for the needed share q of the outline's area (all flat when q >= 1)."""
    from pff import layouts

    if field["kind"] == "flat":
        region = layouts.Region(polygon, d)
        return region, layouts.spacing_limits(region, n)
    region = layouts.Region(polygon, d, preference(field, polygon))
    share, needed = region.peak_area / region.area, n * (ROOM_D * d) ** 2 / region.area
    if share < needed:
        field["blend"] = 1.0 if needed >= 1.0 else min(1.0, (needed - share) / (1.0 - share) * (1.0 + 1e-6))
        field["peak"] = region.peak
        region = layouts.Region(polygon, d, preference(field, polygon) if field["blend"] < 1.0 else None)
    return region, layouts.spacing_limits(region, n)


def statement_ranges(limits: dict, n: int, rng, diameter: float | None = None) -> tuple[tuple, tuple, tuple]:
    """Q's regularity range and minimum-spacing range (m) of a farm, and their kinds (0 the full default, 1 a
    sub-range, 2 a single value, shares `RANGE_SHARES`). Regularity: the whole dial, two uniform draws, or one value
    (the ends 0 and 1 with `SINGLE_ENDS` each, else uniform). Minimum spacing, within what the regularity range
    allows (`layouts.range_caps`): from the floor to the largest any of its layouts allows, two uniform draws on
    that (the lower end no higher than every layout allows), or one value every layout allows. Each layout then
    draws its spacing up to what its own regularity allows (`layouts.draw_process`). With `FLOOR_ATOM` (*diameter*
    needed) that share of the statements is at the floor instead (module docstring)."""
    from pff import layouts

    kind_r, kind_s = (int(k) for k in rng.choice(3, 2, p=RANGE_SHARES))
    u, w = rng.random(2), rng.random(2)
    atom = rng.random(2) if FLOOR_ATOM > 0.0 else None
    if kind_r == 0:
        regularity = (0.0, 1.0)
    elif kind_r == 1:
        regularity = (float(u.min()), float(u.max()))
    else:
        value = 0.0 if u[0] < SINGLE_ENDS else 1.0 if u[0] < 2 * SINGLE_ENDS else float(u[1])
        regularity = (value, value)
    every, some = layouts.range_caps(regularity, limits, n)
    floor = limits["floor"]
    if some - floor < 1e-9:  # no room above the floor
        return regularity, (floor, floor), (kind_r, 2)
    if atom is not None and atom[0] < FLOOR_ATOM:
        if atom[1] < 0.5:
            return regularity, (floor, floor), (kind_r, 2)
        high = floor + 2.0 * (atom[1] - 0.5) * min(FLOOR_ATOM_WIDTH_D * float(diameter), some - floor)
        return regularity, (float(floor), float(high)), (kind_r, 1)
    if kind_s == 0:
        spacing = (floor, some)
    elif kind_s == 1:
        low, high = floor + np.sort(w) * (some - floor)
        spacing = (float(min(low, every)), float(high))
    else:
        value = float(floor + w[0] * (every - floor))
        spacing = (value, value)
    return regularity, spacing, (kind_r, kind_s)


def paired_spacing(regularity: tuple, spacing: tuple, limits: dict, n: int, u: float) -> tuple[tuple, int]:
    """A paired variant's minimum-spacing range (PF_PAIRED, module docstring): the statement's lower end, the upper
    end at quantile *u* of the way from it to the largest any layout of *regularity* allows, and its kind (1 a
    sub-range, 2 a single value)."""
    from pff import layouts

    some = layouts.range_caps(regularity, limits, n)[1]
    high = float(spacing[0] + u * max(some - spacing[0], 0.0))
    return (float(spacing[0]), high), (1 if high > spacing[0] else 2)


def farm_v2(polygon, n: int, d: float, kind: str, rng, key_e, key_t, encoding: int, truths: int,
            upper: float | None = None, rotor: float = 0.0) -> dict:
    """One farm of the agreed definition (module docstring): its statement from *rng*, the encoding layouts from
    *key_e*, the truths from *key_t*. ``truth_process``: every truth's own regularity, jitter, component and minimum
    spacing (a list's and a shifted design's: the design's). *upper* (a map farm of a paired variant, PF_PAIRED): the
    quantile of its minimum spacing's upper end (`paired_spacing`). *rotor* (PF_ROTOR_INSIDE, 0: centres inside the
    outline): the rotor radius every layout keeps inside it (`rotor_region`)."""
    from pff import layouts

    if kind != "list" and rng.random() < HOLE_SHARE:
        polygon = with_holes(polygon, d, rng)
    field = draw_field(polygon, d, rng, str(rng.choice(list(FIELDS_V2), p=list(FIELDS_V2.values()))))
    place = rotor_region(polygon, rotor) if rotor else polygon  # where the turbines' centres may stand
    radius, inner = 0.0, place
    if kind == "shifted":
        radius = float(rng.uniform(*SHIFT_D) * d)
        for _ in range(INSET_TRIES):
            inner = place.buffer(-radius)
            if inner.geom_type == "Polygon" and inner.area >= INSET_AREA * place.area:
                break
            radius /= 2.0
        else:
            kind, inner = "map", place
    region, limits = statement_region(inner, n, d, field)
    regularity, spacing, range_kind = statement_ranges(limits, n, rng, d)
    if upper is not None and kind == "map":
        spacing, kind_s = paired_spacing(regularity, spacing, limits, n, upper)
        range_kind = (range_kind[0], kind_s)
    farm = {"kind": kind, "polygon": polygon, "n": int(n), "diameter": d, "field": field, "limits": limits}
    if rotor:
        farm["rotor_inside"] = place is not polygon  # False: the set-back left too little, centres inside only
    began = time.perf_counter()
    if kind == "map":
        process = layouts.draw_process(regularity, spacing, limits, n, encoding, key_e)
        farm["encoding"], record = layouts.draw_layouts(region, n, process, int(key_e.integers(2 ** 32)))
        truth = layouts.draw_process(regularity, spacing, limits, n, truths, key_t)
        farm["truths"] = layouts.draw_layouts(region, n, truth, int(key_t.integers(2 ** 32)))[0]
        farm["encoding_process"] = process
    else:  # a design: one layout of the statement, part of the statement itself
        process = layouts.draw_process(regularity, spacing, limits, n, 1, rng)
        design, record = layouts.draw_layouts(region, n, process, int(rng.integers(2 ** 32)))
        farm["design"] = design[0]
        truth = {k: np.repeat(v, truths) for k, v in process.items()}
        if kind == "list":
            farm["encoding"], farm["truths"] = None, np.repeat(design, truths, 0)
        else:
            farm["shift_radius"] = radius
            regularity, spacing, range_kind = (float(process["regularity"][0]),) * 2, (float(process["spacing"][0]),) * 2, (2, 2)
            farm["encoding"] = shifted_layouts(place, design[0], radius, encoding, key_e)
            farm["truths"] = shifted_layouts(place, design[0], radius, truths, key_t)
    hard = process["component"] == layouts.HARD
    farm.update(regularity=regularity, spacing_range=spacing, range_kind=range_kind, spacing=float(spacing[0]),
                truth_process=truth)
    farm["sampler"] = {"seconds": time.perf_counter() - began, "hard_share": float(hard.mean()),
                       "sweeps": float(record["sweeps"].mean()), "acceptance": float(record["acceptance"].mean()),
                       "lattice_starts": int(record["lattice_start"].sum()), "lattices_tried": float(record["tries"].mean()),
                       "mean_spacing_d": limits["mean_spacing"] / d}
    return farm



def build_scene(scene_id: int, seed: int = SEED, truth_seed: int = TRUTH_SEED, encoding: int = ENCODING,
                truths: int = TRUTHS, labels: bool = True, conditions: int = CONDITIONS, variant: int = 0) -> dict | None:
    """One scene's row: the statements, the encoding layouts, the truths, the points and PyWake's labels (module
    docstring). None for a scene without farms, with an outline in several parts or above PF_MAX_TURBINES."""
    from pff import statements as st
    from pff.statements import gen, sample_flow

    spec = st.scene_spec(scene_id, seed)
    if not spec.sources or any(s.boundary().geometry.geom_type != "Polygon" for s in spec.sources):
        return None
    if MAX_TURBINES and sum(int(s.n_turbines) for s in spec.sources) > MAX_TURBINES:
        return None
    seconds = {"sampling": 0.0, "points": 0.0, "pywake": 0.0}
    frame = gen.wind_frame(spec)
    d = st.TURBINE.diameter
    rng = np.random.default_rng([seed, scene_id, STREAMS["statement"]])
    if FLOW_CENTRES:  # independent uniform centres (module docstring)
        streams = [rng] + [np.random.default_rng([seed, scene_id, STREAMS["flow"], c]) for c in range(1, conditions)]
        drawn = [(float(s.uniform(*CENTRE_WS)), float(s.uniform(*CENTRE_TI))) for s in streams]
        speeds, tis = [v[0] for v in drawn], [v[1] for v in drawn]
    else:
        flows = [sample_flow(rng, 1, wd=float(spec.flow.wd))] + [
            sample_flow(np.random.default_rng([seed, scene_id, STREAMS["flow"], c]), 1, wd=float(spec.flow.wd))
            for c in range(1, conditions)]
        speeds = [float(f[0][0]) for f in flows]
        tis = [float(f[2][0]) for f in flows] if FLOW_TI else [st.TI] * conditions  # each condition's ambient TI
    ws = speeds[0]
    n_truths = truths * conditions  # the truths of condition c: layouts c x truths onwards
    p_known = float(rng.random())
    # PF_WS_LAW, PF_TYPE_LAW: the laws from their own stream, the truths' values from theirs (module docstring)
    law_rng = np.random.default_rng([seed, scene_id, STREAMS["law"]])
    ws_laws = [uc.draw_ws_law(s, law_rng) for s in speeds] if WS_LAW else None
    type_laws = ([uc.draw_type_law_v3(law_rng, MIXED_SHARE) if TYPE_V3 else uc.draw_type_law(law_rng)
                  for _ in spec.sources] if TYPE_LAW else None)
    ti_laws = [uc.draw_ti_law(t, law_rng) for t in tis] if TI_LAW else None
    wd_laws = [uc.draw_wd_law(law_rng) for _ in range(conditions)] if WD_LAW else None
    corr = None
    if CORR_LAW:  # PF_CORR_LAW: each condition's rank correlations (module docstring)
        corr_rng = np.random.default_rng([seed, scene_id, STREAMS["corr"]])
        corr = np.array([uc.fixed_correlation(laws, CORR_FIXED) if CORR_FIXED is not None
                         else uc.draw_correlation(laws, corr_rng) for laws in zip(ws_laws, ti_laws, wd_laws)])
    farms = []
    began = time.perf_counter()
    for i, source in enumerate(spec.sources):
        polygon = shapely.Polygon(frame(np.asarray(source.boundary().geometry.exterior.coords)))
        kind = "list" if rng.random() < p_known else ("shifted" if rng.random() < SHIFT_SHARE else "map")
        key_e = np.random.default_rng([seed, scene_id, STREAMS["encoding"], i])
        key_t = np.random.default_rng([truth_seed, scene_id, STREAMS["truth"], i])
        if V2:
            upper = None if variant == 0 else float(
                np.random.default_rng([seed, scene_id, STREAMS["pair"], i, variant]).random())
            rotor = 0.0 if not ROTOR_INSIDE else (uc.largest_diameter(type_laws[i]) if TYPE_LAW else d) / 2.0
            farms.append(farm_v2(polygon, int(source.n_turbines), d, kind, rng, key_e, key_t, encoding, n_truths, upper,
                                 rotor))
            continue
        farm = farm_statement(polygon, int(source.n_turbines), d, kind, rng)
        poly, n, s = farm["polygon"], farm["n"], farm["spacing"]
        farm_began = time.perf_counter()
        if kind == "map":
            farm["encoding"], farm["sampler"] = sample_layouts(poly, n, s, farm["field"], encoding, key_e)
            farm["truths"] = sample_layouts(poly, n, s, farm["field"], n_truths, key_t, farm["sampler"]["sweeps"])[0]
        else:  # a design: one layout of the statement, part of the statement itself
            design, farm["sampler"] = sample_layouts(poly, n, s, farm["field"], 1, rng)
            farm["design"] = design[0]
            if kind == "list":
                farm["encoding"], farm["truths"] = None, np.repeat(design, n_truths, 0)
            else:
                farm["encoding"] = shifted_layouts(poly, design[0], farm["shift_radius"], encoding, key_e)
                farm["truths"] = shifted_layouts(poly, design[0], farm["shift_radius"], n_truths, key_t)
        farm["sampler"]["seconds"] = time.perf_counter() - farm_began
        farms.append(farm)
    seconds["sampling"] = time.perf_counter() - began
    truth_rng = np.random.default_rng([truth_seed, scene_id, STREAMS["truth_law"]])
    if CORR_LAW:  # the three values of a truth together through the copula
        joint = [uc.copula_uniforms(rho, truths, truth_rng) for rho in corr]
        truth_ws, truth_ti, truth_wd = (np.concatenate([uc.ws_inverse(laws[k], u[:, k]) for laws, u in zip(
            zip(ws_laws, ti_laws, wd_laws), joint)]) for k in range(3))
    else:
        truth_ws = np.concatenate([uc.truth_ws(law, truths, truth_rng) for law in ws_laws]) if WS_LAW else None
    hubs = np.full(len(farms), st.TURBINE.hub_height)
    diameters = np.full(len(farms), d)
    if TYPE_LAW:
        for f, law in zip(farms, type_laws):
            f["type_law"], f["nominal"] = law, uc.nominal(law)
            if law.get("mixed"):  # each turbine of a truth its own type
                f["truth_types"] = uc.truth_types(law, n_truths * int(f["n"]), truth_rng).reshape(n_truths, int(f["n"]), 3)
            else:
                f["truth_types"] = uc.truth_types(law, n_truths, truth_rng)
            f["table"] = gen.pywake_table(_turbine(*f["nominal"]))
        diameters, hubs = np.array([f["nominal"][0] for f in farms]), np.array([f["nominal"][1] for f in farms])
    if not CORR_LAW:
        truth_ti = np.concatenate([uc.truth_ws(law, truths, truth_rng) for law in ti_laws]) if TI_LAW else None
        truth_wd = np.concatenate([uc.truth_ws(law, truths, truth_rng) for law in wd_laws]) if WD_LAW else None
    # points: WakeData's around the lists and the first encoding layouts, then inside and around the uncertain farms
    began = time.perf_counter()
    from scipy.spatial import cKDTree
    from shapely.ops import unary_union

    rings = [np.asarray(f["polygon"].exterior.coords) for f in farms]
    neighbours = unary_union([shapely.Polygon(r) for r in rings])
    shapely.prepare(neighbours)
    target = shapely.Polygon(frame(np.asarray(spec.target.boundary().geometry.exterior.coords)))
    every = np.vstack([np.asarray(target.exterior.coords)] + rings)
    box = (every[:, 0].min() - gen.BOX_MARGIN, every[:, 0].max() + gen.BOX_DOWNWIND,
           every[:, 1].min() - gen.BOX_MARGIN, every[:, 1].max() + gen.BOX_MARGIN)
    z_max = max(gen.Z_MAX, st.TURBINE.hub_height + d / 2)
    if TYPE_LAW:
        z_max = max(gen.Z_MAX, max(uc.top(law) for law in type_laws))
    layout0 = [f["design"] if f["kind"] == "list" else f["encoding"][0] for f in farms]
    xy0 = np.vstack(layout0)
    owner = np.repeat(np.arange(len(farms)), [len(p) for p in layout0])
    key_p = np.random.default_rng([seed, scene_id, STREAMS["points"]])
    points, kind = gen._points(key_p, POINTS, box, neighbours, rings, target, z_max,
                               (xy0, diameters[owner], hubs[owner]))
    listed = np.array([f["kind"] == "list" for f in farms])
    keep = ~np.isin(kind, st.NEAR_KINDS)
    keep[~keep] = listed[owner[cKDTree(xy0).query(points[~keep, :2])[1]]]
    extra, extra_kind = [], []
    for f in farms:
        if f["kind"] == "list":
            continue
        for region, count, code in ((f["polygon"], INTERIOR, st.INTERIOR_KIND),
                                    (f["polygon"].buffer(BAND_M).difference(f["polygon"]), BAND, st.BAND_KIND)):
            extra.append(_inside(region, count, key_p))
            extra_kind.append(np.full(count, code, dtype=np.int8))
    if extra:
        xy = np.vstack(extra)
        extra = np.column_stack([xy, key_p.uniform(gen.Z_MIN, z_max, len(xy))])
        points, kind = np.vstack([points[keep], extra]), np.concatenate([kind[keep], *extra_kind])
    else:
        points, kind = points[keep], kind[keep]
    seconds["points"] = time.perf_counter() - began
    row = {"scene_id": scene_id, "flow": np.array([ws, tis[0], gen.Z0]), "wd_world": float(spec.flow.wd),
           "p_known": p_known, "farms": farms, "points": points, "kind": kind, "seconds": seconds,
           "condition_ws": np.array(speeds), **({"condition_ti": np.array(tis)} if FLOW_TI else {}),
           **({"variant": variant} if PAIRED else {}),
           **({"ws_laws": np.array(ws_laws), "truth_ws": truth_ws} if WS_LAW else {}),
           **({"ti_laws": np.array(ti_laws), "truth_ti": truth_ti} if TI_LAW else {}),
           **({"wd_laws": np.array(wd_laws), "truth_wd": truth_wd} if WD_LAW else {}),
           **({"corr": corr} if CORR_LAW else {})}
    if labels:
        began = time.perf_counter()
        ti_of = [float(np.float32(t)) for t in tis]
        deficit, local = [], []
        for t in range(n_truths):
            xy = np.vstack([f["truths"][t] for f in farms])
            speed = float(truth_ws[t]) if WS_LAW else speeds[t // truths]
            types, turbines = np.zeros(len(xy), int), (st.TURBINE,)
            if TYPE_LAW:
                types, turbines = truth_turbines([f["truth_types"][t] for f in farms], [len(f["truths"][t]) for f in farms])
            ambient = float(np.float32(truth_ti[t])) if TI_LAW else ti_of[t // truths]
            wd = gen.WD + float(truth_wd[t]) if WD_LAW else gen.WD
            u, turbulence = gen._teacher().flow_at_points(xy, points, speed, wd, ambient,
                                                          types=types, turbines=turbines, with_ti=True)
            deficit.append(np.clip(1.0 - u / gen.log_profile(speed, points[:, 2]), -1.0, 1.0))
            local.append(turbulence)
        row["deficit_truths"], row["ti_truths"] = np.stack(deficit, 1).astype(np.float32), np.stack(local, 1).astype(
            np.float32)
        seconds["pywake"] = time.perf_counter() - began
    return row


def write(rows: list[dict], folder: Path, meta: dict, name: str = "part_0000") -> None:
    """The rows as one part (no pickles): per row ``scene_id``, ``flow``, ``wd_world``, ``farm_counts``,
    ``point_offsets``; per farm (rows concatenated) ``farm_kind`` (index into `KINDS`), ``farm_n``,
    ``farm_spacing_m``, ``farm_diameter``, ``farm_wkb`` with ``farm_wkb_counts`` (the outline with its holes, wind frame),
    ``farm_statement`` (JSON: field, sampler record, shift radius), ``encoding_counts`` (layouts stored) and
    ``encoding_points`` (float32: a farm's layouts in order, n turbines each; a list farm none), ``design_points``
    (a list's or shifted design's layout), ``truth_points`` (truths x n per farm); per point ``points``, ``kind``,
    ``deficit_truths``, ``ti_truths`` (P, T).

    PF_V2 rows also: the model's farm-level inputs ``farm_regularity`` (F, 2) and ``farm_spacing_range_m`` (F, 2) (the
    stated ranges' ends, a list farm's are the ranges its layout was drawn from and no input as its turbines are given,
    ``farm_spacing_m`` is the lower end, the floor of every layout of the farm), their
    ``farm_range_kind`` (F, 2) (0 the full default, 1 a sub-range, 2 a single value) and ``farm_mean_spacing_m`` (the
    statement's mean spacing). Hidden, per truth and farm: ``truth_regularity``, ``truth_spacing_m`` and
    ``truth_component`` (0 hard core, 1 jittered lattice), a farm's truths in order. With PF_V2 or several flow
    conditions: ``condition_ws`` (rows, C) the conditions' wind speeds (m/s, ``flow`` is condition 0's), and the T columns
    of ``deficit_truths`` and ``ti_truths`` and a farm's truths are condition by condition (T / C each).
    PF_WS_LAW: ``condition_ws_law`` (rows, C, 5) each condition's law (`pff.uncertain`: kind, a, b, low, high) and
    ``truth_ws`` (rows, T) every truth's speed. PF_TYPE_LAW, per farm: ``farm_type_kind`` (0 delta, 1 set, 2 box),
    ``farm_type_set`` (F, SET_MAX, 4), ``farm_type_box`` (F, 3, 2), ``farm_type_nominal`` (F, 3) and the nominal type's
    PyWake table ``farm_table_ws``, ``farm_table_ct`` (F, W, NaN padded); hidden ``truth_type`` (truths x farms, 3)
    (D, H, P), a farm's truths in order. PF_ROTOR_INSIDE: ``rotor_inside`` in ``farm_statement``.
    *meta* goes to ``meta.json`` (the pilot's part) or ``<name>.json``."""
    farms = [f for r in rows for f in r["farms"]]
    wkb = [np.frombuffer(shapely.to_wkb(f["polygon"]), dtype=np.uint8) for f in farms]
    record = lambda f: json.dumps({k: f[k] for k in ("field", "sampler", "shift_radius", "rotor_inside")  # noqa: E731
                                   if k in f})
    empty = np.zeros((0, 2), np.float32)
    folder.mkdir(parents=True, exist_ok=True)
    extra = {}
    if "regularity" in farms[0]:
        extra.update(farm_regularity=np.array([f["regularity"] for f in farms]),
                     farm_spacing_range_m=np.array([f["spacing_range"] for f in farms]),
                     farm_range_kind=np.array([f["range_kind"] for f in farms], np.int8),
                     farm_mean_spacing_m=np.array([f["limits"]["mean_spacing"] for f in farms]),
                     truth_regularity=np.concatenate([f["truth_process"]["regularity"] for f in farms]),
                     truth_spacing_m=np.concatenate([f["truth_process"]["spacing"] for f in farms]),
                     truth_component=np.concatenate([f["truth_process"]["component"] for f in farms]))
    if extra or len(rows[0]["condition_ws"]) > 1:
        extra["condition_ws"] = np.array([r["condition_ws"] for r in rows], np.float32)
    if "condition_ti" in rows[0]:
        extra["condition_ti"] = np.array([r["condition_ti"] for r in rows], np.float32)
    if "variant" in rows[0]:
        extra["scene_variant"] = np.array([r["variant"] for r in rows], np.int8)
    if "ws_laws" in rows[0]:
        extra["condition_ws_law"] = np.array([r["ws_laws"] for r in rows])
        extra["truth_ws"] = np.array([r["truth_ws"] for r in rows])
    for law in ("ti", "wd"):
        if f"{law}_laws" in rows[0]:
            extra[f"condition_{law}_law"] = np.array([r[f"{law}_laws"] for r in rows])
            extra[f"truth_{law}"] = np.array([r[f"truth_{law}"] for r in rows])
    if "corr" in rows[0]:
        extra["condition_corr"] = np.array([r["corr"] for r in rows])
    if "type_law" in farms[0]:
        width = max(len(f["table"][0]) for f in farms)
        pad = lambda v: np.pad(np.asarray(v, float), (0, width - len(v)), constant_values=np.nan)  # noqa: E731
        extra.update(farm_type_kind=np.array([f["type_law"]["kind"] for f in farms], np.int8),
                     farm_type_set=np.array([f["type_law"]["set"] for f in farms]),
                     farm_type_box=np.array([f["type_law"]["box"] for f in farms]),
                     farm_type_nominal=np.array([f["nominal"] for f in farms]),
                     farm_table_ws=np.array([pad(f["table"][0]) for f in farms]),
                     farm_table_ct=np.array([pad(f["table"][2]) for f in farms]),
                     truth_type=np.concatenate([f["truth_types"] if f["truth_types"].ndim == 2
                                                else f["truth_types"].mean(1) for f in farms]))
        if TYPE_V3:
            extra.update(farm_type_marginals=np.array([f["type_law"].get("marginals", np.zeros((3, 5))) for f in farms]),
                         farm_type_corr=np.array([f["type_law"].get("corr", np.zeros(3)) for f in farms]),
                         farm_type_mixed=np.array([bool(f["type_law"].get("mixed")) for f in farms], np.int8),
                         truth_type_turbines=np.concatenate([np.zeros((0, 3))] + [
                             f["truth_types"].reshape(-1, 3) for f in farms if f["truth_types"].ndim == 3]))
    np.savez_compressed(
        folder / f"{name}.npz", scene_id=np.array([r["scene_id"] for r in rows]),
        flow=np.array([r["flow"] for r in rows], np.float32), wd_world=np.array([r["wd_world"] for r in rows]),
        farm_counts=np.array([len(r["farms"]) for r in rows]),
        point_offsets=np.concatenate([[0], np.cumsum([len(r["points"]) for r in rows])]),
        farm_kind=np.array([KINDS.index(f["kind"]) for f in farms], np.int8), farm_n=np.array([f["n"] for f in farms]),
        farm_spacing_m=np.array([f["spacing"] for f in farms]), farm_diameter=np.array([f["diameter"] for f in farms]),
        farm_wkb=np.concatenate(wkb), farm_wkb_counts=np.array([len(w) for w in wkb]),
        farm_statement=np.array([record(f) for f in farms]),
        encoding_counts=np.array([0 if f["encoding"] is None else len(f["encoding"]) for f in farms]),
        encoding_points=np.concatenate([empty] + [f["encoding"].reshape(-1, 2).astype(np.float32) for f in farms
                                                  if f["encoding"] is not None]),
        design_points=np.concatenate([empty] + [f["design"].astype(np.float32) for f in farms if "design" in f]),
        truth_points=np.concatenate([f["truths"].reshape(-1, 2).astype(np.float32) for f in farms]),
        points=np.concatenate([r["points"] for r in rows]).astype(np.float32),
        kind=np.concatenate([r["kind"] for r in rows]).astype(np.int8),
        deficit_truths=np.concatenate([r["deficit_truths"] for r in rows]),
        ti_truths=np.concatenate([r["ti_truths"] for r in rows]), **extra)
    (folder / ("meta.json" if name == "part_0000" else f"{name}.json")).write_text(json.dumps(meta, indent=1))


# ---- the checks ----

def checks(rows: list[dict]) -> dict:
    from pff import cells

    out = {"farms": {k: 0 for k in KINDS}, "map_weight_sum_error": 0.0, "map_patch_count_error": 0.0,
           "spacing_violation_m": 0.0, "outside": 0, "labels_finite": True, "truth_equals_encoding": 0}
    rng = np.random.default_rng(SEED)
    for row in rows:
        out["labels_finite"] &= bool(np.isfinite(row["deficit_truths"]).all() and np.isfinite(row["ti_truths"]).all())
        for f in row["farms"]:
            out["farms"][f["kind"]] += 1
            layouts = f["truths"] if f["encoding"] is None else np.concatenate([f["encoding"], f["truths"]])
            flat = layouts.reshape(-1, 2)
            out["outside"] += int((~shapely.contains_xy(f["polygon"].buffer(1e-6), flat[:, 0], flat[:, 1])).sum())
            if f["n"] > 1:
                diff = layouts[:, None] - layouts[:, :, None]
                dist = np.hypot(diff[..., 0], diff[..., 1]) + np.where(np.eye(f["n"], dtype=bool), np.inf, 0.0)
                out["spacing_violation_m"] = max(out["spacing_violation_m"], float(f["spacing"] - dist.min()))
            if f["encoding"] is None:
                continue
            # the truths are not copies of encoding layouts
            out["truth_equals_encoding"] += int((np.abs(f["encoding"][:, None] - f["truths"][None]).max((2, 3)) == 0).sum())
            # the map equals the mean of the draws: cell weights against an independent count per patch
            made = cells.cut(f["polygon"], 4.0 * f["diameter"], 1.0 * f["diameter"], rng.uniform(0, 900, 2),
                             float(rng.uniform(0, 1.5)))
            tokens = cells.cells_from_draws(made, list(f["encoding"]))
            out["map_weight_sum_error"] = max(out["map_weight_sum_error"], abs(float(tokens["weight"].sum()) - f["n"]))
            patches = made.patches()
            every = f["encoding"].reshape(-1, 2)
            for c in rng.choice(len(tokens["cell"]), min(8, len(tokens["cell"])), replace=False):
                patch = patches[tokens["cell"][c]]
                count = shapely.contains_xy(patch, every[:, 0], every[:, 1]).sum() / len(f["encoding"])
                out["map_patch_count_error"] = max(out["map_patch_count_error"], abs(float(count - tokens["weight"][c])))
    return out


def independence(rows: list[dict]) -> dict:
    """The first rows rebuilt (no labels) with the same seeds (identical) and with another truth seed (every input
    identical, the truths moved)."""
    same = other = moved = 0
    tested = rows[:3]
    for row in tested:
        again = build_scene(row["scene_id"], labels=False)
        new = build_scene(row["scene_id"], truth_seed=TRUTH_SEED + 1, labels=False)
        inputs = lambda r: [r["points"], r["kind"], r["flow"]] + [  # noqa: E731
            v for f in r["farms"] for v in (np.asarray(f["polygon"].exterior.coords), np.array(
                [f["n"], f["spacing"], *f.get("regularity", ()), *f.get("spacing_range", ())]),
                                            f["encoding"] if f["encoding"] is not None else f["design"])]
        truths = lambda r: [f["truths"] for f in r["farms"] if f["kind"] != "list"]  # noqa: E731
        same += all(np.array_equal(a, b) for a, b in zip(inputs(row) + truths(row), inputs(again) + truths(again)))
        other += all(np.array_equal(a, b) for a, b in zip(inputs(row), inputs(new)))
        moved += all(not np.array_equal(a, b) for a, b in zip(truths(row), truths(new)))
    return {"rows": len(tested), "same_seeds_identical": int(same), "other_truth_seed_inputs_identical": int(other),
            "other_truth_seed_truths_moved": int(moved)}


# ---- PF_V2: the checks of the agreed definition, the sampler check, a task of a full set ----

def closest_pair(layouts: np.ndarray) -> np.ndarray:
    """(K,) the closest pair of every layout of ``(K, n, 2)`` (inf for a single turbine)."""
    from scipy.spatial import cKDTree

    if layouts.shape[1] < 2:
        return np.full(len(layouts), np.inf)
    return np.array([cKDTree(p).query(p, 2)[0][:, 1].min() for p in layouts])


def reading(xy: np.ndarray) -> tuple[float, float, bool]:
    """A layout's row index B, its dial reading (the jitter in mean spacings, report/regularity_dial.md section 3) and
    whether B stands above the level of layouts without rows of its count (`READ_NULL`)."""
    import dial_report as dr

    b, q, _ = dr.row_index(xy, dr.spacing_estimate(xy))
    return b, float(np.sqrt(max(-np.log(b), 0.0)) / (2 * np.pi * q)), bool(b > READ_NULL[0] * len(xy) ** READ_NULL[1])


def reading_fits(jitter: float, rows: bool, regularity: tuple, limits: dict, n: int, tolerance: float) -> bool:
    """Whether a layout's reading agrees with a stated *regularity* range: rows resolved and the reading inside the
    jitters of the range's lattices (`layouts.lattice_jitter`) widened by *tolerance*, or no rows and the range
    holding hard-core layouts or reaching the jitter at which a lattice of *n* turbines stops showing rows."""
    from pff import layouts

    low, high = (float(layouts.lattice_jitter(r, limits)) for r in (regularity[1], regularity[0]))
    if rows:
        return bool(low - tolerance <= jitter <= high + tolerance)
    return bool(float(layouts.hard_share(regularity[0], limits, n)) > 0.0 or high + tolerance >= np.sqrt(-np.log(min(
        READ_NULL[0] * n ** READ_NULL[1], 1.0))) / (2 * np.pi))


def checks_v2(rows: list[dict], readings: bool = True) -> dict:
    """The agreed definition's checks: every layout keeps its own minimum spacing, every truth's hidden regularity
    and minimum spacing lie in the stated ranges, no truth's closest pair is below the stated range. With *readings*
    also the pilot's distributions: the first truth of every farm of at least `READ_MIN` turbines read on the dial
    against its stated range, closest pairs, statement kinds, and the cells and seconds of a random cut per scene."""
    from pff import cells, layouts

    rng = np.random.default_rng(SEED + 1)
    farms = [f for r in rows for f in r["farms"]]
    out = {"farms": len(farms), "floor_violation_m": -np.inf, "hidden_outside_range": 0, "closest_below_range": 0}
    records = []
    for f in farms:
        t, (low_r, high_r), (low_s, high_s) = f["truth_process"], f["regularity"], f["spacing_range"]
        out["hidden_outside_range"] += int(((t["regularity"] < low_r - 1e-12) | (t["regularity"] > high_r + 1e-12)
                                            | (t["spacing"] < low_s - 1e-9) | (t["spacing"] > high_s + 1e-9)).sum())
        closest = closest_pair(f["truths"])
        if f["n"] > 1:
            out["floor_violation_m"] = max(out["floor_violation_m"], float((t["spacing"] - closest).max()))
            if f["kind"] == "map":
                own = f["encoding_process"]["spacing"] - closest_pair(f["encoding"])
                out["floor_violation_m"] = max(out["floor_violation_m"], float(own.max()))
            out["closest_below_range"] += int((closest < low_s - 1e-6).sum())
        s = f["limits"]["mean_spacing"]
        record = {"kind": f["kind"], "n": f["n"], "field": f["field"]["kind"], "blend": f["field"].get("blend", 0.0),
                  "hole": len(f["polygon"].interiors) > 0, "mean_spacing_d": s / f["diameter"],
                  "range_kind": list(f["range_kind"]), "regularity": list(f["regularity"]),
                  "spacing_s": [low_s / s, high_s / s], "spacing_d": [low_s / f["diameter"], high_s / f["diameter"]],
                  "truth_regularity": float(t["regularity"][0]), "truth_hard": bool(t["component"][0] == layouts.HARD),
                  "truth_spacing_s": float(t["spacing"][0] / s), "closest_s": float(closest[0] / s),
                  "closest_in_range": bool(closest[0] <= high_s + 1e-6)}
        if readings and f["n"] >= READ_MIN:
            b, jitter, resolved = reading(f["truths"][0])
            record.update(row_index=b, reading=jitter, rows=resolved, room=f["limits"]["room"],
                          truth_jitter=float(t["jitter"][0]),
                          fits=reading_fits(jitter, resolved, f["regularity"], f["limits"], f["n"], 0.0),
                          fits_tolerance=reading_fits(jitter, resolved, f["regularity"], f["limits"], f["n"], READ_TOL))
        records.append(record)
    if not readings:
        return out
    share = lambda values: float(np.mean(values)) if len(values) else None  # noqa: E731
    stated = [r for r in records if r["kind"] != "list"]  # farms whose ranges the model is given
    read = [r for r in records if "reading" in r]
    lattice = [r for r in read if not r["truth_hard"] and r["rows"]]
    out["kinds"] = {k: sum(r["kind"] == k for r in records) for k in KINDS}
    out["fields"] = {k: sum(r["field"] == k for r in stated) for k in FIELDS_V2}
    out["fields_flattened"] = sum(r["blend"] > 0 for r in stated)
    out["holes"] = sum(r["hole"] for r in stated)
    maps = [r for r in records if r["kind"] == "map"]
    out["range_kinds"] = {name: [sum(r["range_kind"][i] == k for r in maps) for k in range(3)]
                          for i, name in enumerate(("regularity", "spacing"))}
    out["truths_hard_share"] = share([r["truth_hard"] for r in records])
    out["turbines"] = np.percentile([r["n"] for r in records], (0, 10, 50, 90, 100)).tolist()
    out["mean_spacing_d"] = np.percentile([r["mean_spacing_d"] for r in records], (0, 10, 50, 90, 100)).tolist()
    edges = np.linspace(0.0, 1.0, 6)
    realised = np.array([1.0 - min(r["reading"], layouts.J_MAX) / layouts.J_MAX for r in read if r["rows"]])
    out["reading"] = {
        "farms": len(read), "rows_resolved": sum(r["rows"] for r in read), "fits": share([r["fits"] for r in read]),
        "fits_with_tolerance": share([r["fits_tolerance"] for r in read]), "tolerance": READ_TOL,
        "hard_core_with_rows": share([r["rows"] for r in read if r["truth_hard"]]),
        "lattice_without_rows": share([not r["rows"] for r in read if not r["truth_hard"]]),
        "room_below_handover": share([r["room"] < layouts.J_MAX * (1.0 - layouts.HANDOVER) for r in read]),
        "regularity_edges": edges.tolist(), "realised_regularity": np.histogram(realised, edges)[0].tolist(),
        "no_rows": sum(not r["rows"] for r in read),
        "hidden_regularity": np.histogram([r["truth_regularity"] for r in read], edges)[0].tolist(),
        "reading_less_jitter": np.percentile(
            [r["reading"] - r["truth_jitter"] for r in lattice] or [np.nan],
            (5, 16, 50, 84, 95)).tolist(), "lattice_truths_with_rows": len(lattice)}
    several = [r for r in records if r["n"] > 1]
    spacing_edges = np.linspace(0.0, 1.2, 13)
    out["closest_pair"] = {
        "in_stated_range": share([r["closest_in_range"] for r in several]),
        "edges_mean_spacings": spacing_edges.tolist(),
        "closest": np.histogram(np.clip([r["closest_s"] for r in several], 0, 1.2), spacing_edges)[0].tolist(),
        "hidden": np.histogram([r["truth_spacing_s"] for r in several], spacing_edges)[0].tolist(),
        "stated_low_d": np.percentile([r["spacing_d"][0] for r in stated], (0, 10, 50, 90, 100)).tolist(),
        "stated_high_d": np.percentile([r["spacing_d"][1] for r in stated], (0, 10, 50, 90, 100)).tolist()}
    counts, leaves, seconds = [], [], []
    for row in rows:
        items = [{"positions": f["design"]} if f["kind"] == "list" else {"polygon": f["polygon"],
                                                                         "draws": list(f["encoding"])} for f in row["farms"]]
        began = time.perf_counter()
        record = cells.scene_cells(items, row["farms"][0]["diameter"], CELL_BUDGET, rng)[1]
        seconds.append(time.perf_counter() - began)
        counts.append([record["cells"], record["known"]])
        leaves.append(record["leaf_d"])
        row["seconds"]["cells"] = seconds[-1]
    counts = np.array(counts)
    out["cells"] = {"budget": CELL_BUDGET, "cells_percentiles": np.percentile(counts[:, 0], (0, 10, 50, 90, 100)).tolist(),
                    "cells_mean": float(counts[:, 0].mean()), "known_tokens_mean": float(counts[:, 1].mean()),
                    "leaf_d": {str(k): int(v) for k, v in zip(*np.unique(leaves, return_counts=True))},
                    "seconds_per_scene": float(np.mean(seconds))}
    out["records"] = records
    return out


def layout_stats(polygon, xy: np.ndarray, spacing: float, mean_spacing: float) -> dict:
    """Per layout of ``(K, n, 2)``: closest pair over the minimum spacing, mean and coefficient of variation of the
    nearest-neighbour distance (mean spacings), share within half a minimum spacing of the outline, the row index
    (the first `SAMPLER_ROWS` layouts) and the turbine counts on the `SAMPLER_GRID` squared grid of the bounds."""
    import dial_report as dr
    from scipy.spatial import cKDTree

    k, n = xy.shape[:2]
    nearest = np.array([cKDTree(p).query(p, 2)[0][:, 1] for p in xy])
    edge = shapely.distance(polygon.boundary, shapely.points(xy.reshape(-1, 2))).reshape(k, n) < 0.5 * spacing
    x0, y0, x1, y1 = polygon.bounds
    cell = (np.clip(((xy[..., 0] - x0) / (x1 - x0) * SAMPLER_GRID).astype(int), 0, SAMPLER_GRID - 1) * SAMPLER_GRID
            + np.clip(((xy[..., 1] - y0) / (y1 - y0) * SAMPLER_GRID).astype(int), 0, SAMPLER_GRID - 1))
    return {"closest pair / minimum spacing": nearest.min(1) / spacing,
            "nearest neighbour / mean spacing": nearest.mean(1) / mean_spacing,
            "nearest-neighbour CV": nearest.std(1) / nearest.mean(1), "edge share": edge.mean(1),
            "row index": np.array([dr.row_index(p, dr.spacing_estimate(p))[0] for p in xy[:SAMPLER_ROWS]]),
            "density": np.array([np.bincount(c, minlength=SAMPLER_GRID ** 2) for c in cell], float)}


def compare(a: dict, b: dict) -> dict:
    """Two samplers' `layout_stats`: per statistic both means and the difference in standard errors, the density map
    as the rms and the largest of that over the grid cells holding at least 0.2 turbines."""
    se = lambda v: v.var(0, ddof=1) / len(v)  # noqa: E731
    out = {}
    for key in a:
        z = (a[key].mean(0) - b[key].mean(0)) / np.sqrt(np.maximum(se(a[key]) + se(b[key]), 1e-300))
        if key == "density":
            z = z[0.5 * (a[key].mean(0) + b[key].mean(0)) >= 0.2]
            out["density map"] = {"cells": int(z.size), "z_rms": float(np.sqrt((z ** 2).mean())),
                                  "z_max": float(np.abs(z).max())}
        else:
            out[key] = {"reference": float(a[key].mean()), "compiled": float(b[key].mean()), "z": float(z)}
    return out


def sampler_check() -> None:
    """The compiled samplers against the pilot's `sample_layouts` (hard core) and dial_cases (jittered lattice), and
    the sweep schedule against `SAMPLER_LONG` times as many sweeps (module docstring)."""
    import dial_cases as dc
    from pff import layouts

    d = 236.0
    plain = shapely.Polygon(np.array(SAMPLER_OUTLINE_D) * d)
    holed = plain.difference(shapely.Point(SAMPLER_HOLE_D[0] * d, SAMPLER_HOLE_D[1] * d).buffer(SAMPLER_HOLE_D[2] * d))
    n, k = SAMPLER_N, SAMPLER_CHAINS
    process = lambda component, jitter, spacing: {  # noqa: E731
        "component": np.full(k, component, np.int8), "jitter": np.full(k, float(jitter)), "spacing": np.full(k, spacing)}
    result = {"turbines": n, "layouts": k, "cases": {}, "sweeps": {}}
    for i, (name, field, hole, spacing_d) in enumerate(SAMPLER_CASES):
        polygon, spacing = holed if hole else plain, spacing_d * d
        began = time.perf_counter()
        old, record = sample_layouts(polygon, n, spacing, field, k, np.random.default_rng([SEED, 50, i]))
        seconds_old = time.perf_counter() - began
        region = layouts.Region(polygon, d, None if field["kind"] == "flat" else preference(field, polygon))
        s = layouts.spacing_limits(region, n)["mean_spacing"]
        began = time.perf_counter()
        new, made = layouts.draw_layouts(region, n, process(layouts.HARD, 0.0, spacing), SEED + i)
        seconds_new = time.perf_counter() - began
        case = compare(layout_stats(polygon, old, spacing, s), layout_stats(polygon, new, spacing, s))
        case.update(packing=record["packing"], sweeps_reference=record["sweeps"], sweeps_compiled=int(made["sweeps"][0]),
                    seconds_reference=seconds_old, seconds_compiled=seconds_new)
        result["cases"][name] = case
        print(f"{name}: packing {record['packing']:.2f}, {seconds_old:.0f} s against {seconds_new:.2f} s", flush=True)
    jitter, spacing = SAMPLER_DIAL[0], SAMPLER_DIAL[1] * d
    rng = np.random.default_rng([SEED, 51])
    began = time.perf_counter()
    sites = np.array([dc.fit_sites(holed, n, "broad", spacing, rng)[0] for _ in range(k)])
    old = dc.tether_mcmc(holed, sites, sites, jitter * np.sqrt(holed.area / n), spacing, dc.TETHER_SWEEPS, rng)[0]
    seconds_old = time.perf_counter() - began
    region = layouts.Region(holed, d)
    s = layouts.spacing_limits(region, n)["mean_spacing"]
    began = time.perf_counter()
    new, made = layouts.draw_layouts(region, n, process(layouts.LATTICE, jitter, spacing), SEED + 9)
    seconds_new = time.perf_counter() - began
    case = compare(layout_stats(holed, old, spacing, s), layout_stats(holed, new, spacing, s))
    case.update(sweeps_reference=dc.TETHER_SWEEPS, sweeps_compiled=int(made["sweeps"][0]), seconds_reference=seconds_old,
                seconds_compiled=seconds_new)
    result["cases"][f"jittered lattice, j {jitter:g}, hole"] = case
    for name, field in (("flat", SAMPLER_CASES[0][1]), ("half", SAMPLER_CASES[1][1])):  # the schedule against more sweeps
        region = layouts.Region(plain, d, None if field["kind"] == "flat" else preference(field, plain))
        s = layouts.spacing_limits(region, n)["mean_spacing"]
        for share in SAMPLER_LONG_SPACING:
            for component, jitter in ((layouts.HARD, 0.0), (layouts.LATTICE, 0.15)):
                if component == layouts.LATTICE and share > layouts.FIT - layouts.GAP * jitter:
                    continue
                p = process(component, jitter, share * s)
                began = time.perf_counter()
                short, made = layouts.draw_layouts(region, n, p, SEED + 20)
                seconds = time.perf_counter() - began
                long = layouts.draw_layouts(region, n, p, SEED + 21, sweeps=SAMPLER_LONG * made["sweeps"])[0]
                case = compare(layout_stats(plain, long, share * s, s), layout_stats(plain, short, share * s, s))
                case.update(sweeps=int(made["sweeps"][0]), seconds=seconds, lattice_starts=int(made["lattice_start"].sum()),
                            nanoseconds_per_proposal=1e9 * seconds / (k * n * max(int(made["sweeps"][0]), 1)))
                label = "hard core" if component == layouts.HARD else f"lattice j {jitter:g}"
                result["sweeps"][f"{name}, {label}, minimum spacing {share:g} s"] = case
    path = ROOT / "report" / "pff_v2_generator_sampler.json"
    path.write_text(json.dumps(result, indent=1))
    for group in ("cases", "sweeps"):
        for name, case in result[group].items():
            z = {key: round(v["z"], 1) for key, v in case.items() if isinstance(v, dict) and "z" in v}
            print(f"{name}: z {z}, density map rms z {case['density map']['z_rms']:.2f} (largest "
                  f"{case['density map']['z_max']:.1f} of {case['density map']['cells']} cells)")
    print(f"wrote {path}")


def checks_uncertain(rows: list[dict]) -> dict:
    """PF_WS_LAW, PF_TYPE_LAW, PF_ROTOR_INSIDE: every truth's speed inside its condition's law, every truth's type one
    of its farm's set or inside its box, a delta's truths at the delta, and with rotors inside every layout's
    turbines at least the rotor radius (less `ROTOR_TOLERANCE_M`) inside the outline (a farm whose set-back fell back
    to the outline counted apart)."""
    out = {"ws_outside": 0, "ws_delta_moved": 0, "type_outside": 0, "rotor_overhang": 0, "rotor_fallback": 0,
           "rotor_overhang_m": 0.0, "ti_outside": 0, "ti_delta_moved": 0, "wd_outside": 0, "wd_delta_moved": 0,
           "ws_laws": {k: 0 for k in uc.WS_KINDS},
           "type_laws": {k: 0 for k in (uc.TYPE_KIND_NAMES if TYPE_V3 else uc.TYPE_KINDS)},
           "ti_laws": {k: 0 for k in uc.WS_KINDS}, "wd_laws": {k: 0 for k in uc.WS_KINDS}}
    for row in rows:
        for name in ("ws", "ti", "wd"):
            if f"{name}_laws" not in row:
                continue
            per = len(row[f"truth_{name}"]) // len(row["condition_ws"])
            for c, law in enumerate(row[f"{name}_laws"]):
                values = row[f"truth_{name}"][c * per:(c + 1) * per]
                out[f"{name}_laws"][uc.WS_KINDS[int(law[0])]] += 1
                out[f"{name}_outside"] += int(((values < law[3] - 1e-9) | (values > law[4] + 1e-9)).sum())
                out[f"{name}_delta_moved"] += int(law[0] == 0 and not np.all(values == law[1]))
        if "corr" in row:  # PF_CORR_LAW: a pair with a delta at zero, |rho| within the bound, R positive definite
            for c, rho in enumerate(row["corr"]):
                open_ = [int(row[f"{n}_laws"][c][0]) != 0 for n in ("ws", "ti", "wd")]
                bad = any(rho[k] != 0 and not (open_[i] and open_[j]) for k, (i, j) in enumerate(uc.CORR_PAIRS))
                bad |= bool(np.abs(rho).max() > uc.CORR_MAX + 1e-12)
                bad |= bool(np.linalg.eigvalsh(uc.normal_correlation(rho)).min() <= 0)
                out["corr_invalid"] = out.get("corr_invalid", 0) + int(bad)
                out["corr_stated"] = out.get("corr_stated", 0) + int(np.any(rho != 0))
        for f in row["farms"]:
            if "type_law" in f:
                law, t = f["type_law"], np.asarray(f["truth_types"]).reshape(-1, 3)
                name = uc.TYPE_KIND_NAMES[law["kind"]]
                out["type_laws"][name] = out["type_laws"].get(name, 0) + 1
                if law["kind"] in (2, uc.COPULA):  # inside the box, or the copula law's marginal ends
                    box = law["box"]
                    tol = 1e-9 if law["kind"] == 2 else 1e-6 * np.abs(box[:, 1])  # a copula's float rounding
                    inside = ((t >= box[:, 0] - tol) & (t <= box[:, 1] + tol)).all(1)
                else:
                    table = law["set"][law["set"][:, 3] > 0, :3]
                    inside = (np.abs(t[:, None] - table[None]).max(-1) < 1e-9).any(1)
                out["type_outside"] += int((~inside).sum())
            if "rotor_inside" in f:
                if not f["rotor_inside"]:
                    out["rotor_fallback"] += 1
                    continue
                r = (uc.largest_diameter(f["type_law"]) if "type_law" in f else f["diameter"]) / 2.0
                xy = np.vstack([f["truths"].reshape(-1, 2)] + ([f["encoding"].reshape(-1, 2)] if f["encoding"]
                                                              is not None else []))
                gap = shapely.distance(f["polygon"].boundary, shapely.points(xy))
                out["rotor_overhang"] += int((gap < r - ROTOR_TOLERANCE_M).sum())
                out["rotor_overhang_m"] = max(out["rotor_overhang_m"], float(r - gap.min()))
    return out


def uncertain_check() -> None:
    """PF_STAGE=uncertain_check: the parts of PF_OUT (``generate``'s) hold rows, no failed scene, finite labels and
    no truth outside its law, no delta moved, no rotor over the outline (`checks_uncertain`): exits 1 otherwise."""
    metas = [json.loads(p.read_text()) for p in sorted(OUT.glob("part_*.json"))]
    checked = [m["checks"]["uncertain"] for m in metas if "checks" in m]
    bad = {k: sum(c.get(k, 0) for c in checked) for k in ("ws_outside", "ws_delta_moved", "type_outside",
                                                          "rotor_overhang", "ti_outside", "ti_delta_moved",
                                                          "wd_outside", "wd_delta_moved", "corr_invalid")}
    scenes, failed = sum(m["scenes"] for m in metas), sum(len(m["failed"]) for m in metas)
    finite = all(m["checks"]["labels_finite"] for m in metas if "checks" in m)
    print(json.dumps({"parts": len(metas), "scenes": scenes, "failed": failed, "labels_finite": finite,
                      "uncertain": merge_checks(checked) if checked else None}, indent=1))
    if not scenes or failed or not finite or any(bad.values()):
        print(f"uncertain check FAILED: {bad}", flush=True)
        sys.exit(1)
    print(f"uncertain check passed: {scenes} scenes", flush=True)


def _checked_scene(item: int | tuple[int, int]) -> dict | None:
    """`_timed_scene` with the scene's own checks (``checks``), made in its worker. *item*: a scene id, or a scene id
    and its paired variant (PF_PAIRED). A scene WakeData gives up (its `SceneSkipped`: no room for its points) is
    skipped as a scene without farms is. A scene that fails otherwise is reported (``failed``, ``error``) and left out.
    No exception leaves the worker (one of WakeData's would not unpickle in a parent that has not imported it, and the
    pool would hang)."""
    scene_id, variant = item if isinstance(item, tuple) else (item, 0)
    try:
        row = _timed_scene(scene_id, variant)
        if row is not None:
            row["checks"] = checks([row])
            if V2:
                row["checks"]["v2"] = checks_v2([row], readings=False)
            if UNCERTAIN_ANY:
                row["checks"]["uncertain"] = checks_uncertain([row])
        return row
    except Exception as error:  # noqa: BLE001
        if type(error).__name__ == "SceneSkipped":
            print(f"scene {scene_id} skipped: {error}", flush=True)
            return None
        print(f"scene {scene_id} variant {variant} failed: {error!r}", flush=True)
        return {"failed": scene_id, "variant": variant, "error": f"{type(error).__name__}: {error}"}


def variants_of(scene_id: int) -> int:
    """How many times a scene id is made (PF_PAIRED, module docstring): `PAIR_STATEMENTS` for a paired one, else 1."""
    if not PAIRED:
        return 1
    return PAIR_STATEMENTS if np.random.default_rng([SEED, scene_id, STREAMS["pair"]]).random() < PAIRED else 1


def merge_checks(results: list[dict]) -> dict:
    """Per-scene check results as one: counts summed, errors and violations the largest, flags all true."""
    out = {}
    for key, first in results[0].items():
        values = [r[key] for r in results]
        if isinstance(first, dict):
            out[key] = merge_checks(values)
        elif isinstance(first, bool):
            out[key] = all(values)
        else:
            out[key] = max(values) if key.endswith(("_error", "_m")) else sum(values)
    return out


def task_parts(task: int, per_task: int, split_parts: int = 0) -> range:
    """The parts one array task makes: per_task of them from task x per_task, none at or beyond split_parts (0: no
    limit)."""
    end = (task + 1) * per_task
    return range(task * per_task, min(end, split_parts) if split_parts else end)


def generate() -> None:
    """One task of a full set (module docstring). The scenes of all its missing parts go to the workers at once, so
    they keep working while a part is written."""
    import multiprocessing as mp

    pool = mp.get_context("spawn").Pool(WORKERS) if WORKERS > 1 else None
    OUT.mkdir(parents=True, exist_ok=True)
    parts = [p for p in task_parts(TASK, TASK_PARTS, SPLIT_PARTS) if not (OUT / f"part_{p:05d}.json").exists()]
    items = {p: [(FIRST_SCENE + p * PART_SCENES + i, v) for i in range(PART_SCENES)
                 for v in range(variants_of(FIRST_SCENE + p * PART_SCENES + i))] for p in parts}
    order = [item for p in parts for item in items[p]]
    scenes = pool.imap(_checked_scene, order) if pool is not None else map(_checked_scene, order)
    began = time.perf_counter()
    for part in parts:
        name = f"part_{part:05d}"
        made = [next(scenes) for _ in items[part]]
        rows = [r for r in made if r is not None and "failed" not in r]
        meta = {"part": part, "scenes": len(rows), "skipped": sum(r is None for r in made),
                "failed": [r for r in made if r is not None and "failed" in r],
                "first_scene": FIRST_SCENE + part * PART_SCENES, "seed": SEED, "truth_seed": TRUTH_SEED,
                "encoding": ENCODING, "truths": TRUTHS, "conditions": CONDITIONS, "v2": V2, "workers": WORKERS,
                "commit": os.environ.get("PF_COMMIT", ""), **({"flow_ti": True} if FLOW_TI else {}),
                **({"paired": PAIRED, "pair_statements": PAIR_STATEMENTS} if PAIRED else {}),
                **({"ws_law": True} if WS_LAW else {}), **({"type_law": True} if TYPE_LAW else {}),
                **({"rotor_inside": True} if ROTOR_INSIDE else {}), **({"ti_law": True} if TI_LAW else {}),
                **({"wd_law": True} if WD_LAW else {})}
        if rows:
            meta["checks"] = merge_checks([r["checks"] for r in rows])
            meta["seconds_per_scene"] = {k: float(np.mean([r["seconds"][k] for r in rows]))
                                         for k in ("sampling", "points", "pywake", "total")}
            meta["turbines_per_scene"] = float(np.mean([sum(f["n"] for f in r["farms"]) for r in rows]))
            meta["task_seconds"] = time.perf_counter() - began
            write(rows, OUT, meta, name)
        else:
            (OUT / f"{name}.json").write_text(json.dumps(meta, indent=1))
        print(f"{name}: {len(rows)} scenes, {meta['skipped']} skipped, {len(meta['failed'])} failed, "
              f"{time.perf_counter() - began:.0f} s since the task began", flush=True)
    if pool is not None:
        pool.close()
        pool.join()


def _timed_scene(scene_id: int, variant: int = 0) -> dict | None:
    started = time.perf_counter()
    row = build_scene(scene_id, variant=variant)
    if row is not None:
        row["seconds"]["total"] = time.perf_counter() - started
    return row


def main() -> None:
    import multiprocessing as mp

    if STAGE == "uncertain_check":
        return uncertain_check()
    if STAGE in ("sampler", "generate"):
        return sampler_check() if STAGE == "sampler" else generate()
    began = time.perf_counter()
    rows, skipped, failed, scene_id = [], 0, [], FIRST_SCENE
    pool = mp.get_context("spawn").Pool(WORKERS) if WORKERS > 1 else None
    scene = _checked_scene if V2 else _timed_scene
    while len(rows) < SCENES:  # scene ids in order, the first PF_SCENES that give a row
        ids = list(range(scene_id, scene_id + max(WORKERS, SCENES - len(rows))))
        scene_id = ids[-1] + 1
        for row in (pool.map(scene, ids) if pool is not None else map(scene, ids)):
            if row is None:
                skipped += 1
                continue
            if "failed" in row:
                failed.append(row)
                continue
            if len(rows) == SCENES:
                break
            rows.append(row)
            kinds = [f["kind"] for f in row["farms"]]
            print(f"scene {row['scene_id']}: {len(kinds)} farms ({kinds.count('map')} maps, {kinds.count('list')} lists, "
                  f"{kinds.count('shifted')} shifted), {sum(f['n'] for f in row['farms'])} turbines, "
                  f"{len(row['points'])} points, sampling {row['seconds']['sampling']:.1f} s, PyWake "
                  f"{row['seconds']['pywake']:.1f} s", flush=True)
    if pool is not None:
        pool.close()
    result = checks(rows)
    result["independence"] = independence(rows)
    if V2:
        result["v2"] = checks_v2(rows)
        if UNCERTAIN_ANY:
            result["uncertain"] = checks_uncertain(rows)
    keys = ("sweeps", "hard_share", "acceptance", "lattice_starts") if V2 else ("sweeps", "packing", "acceptance",
                                                                                "half_to_end_z")
    maps = [f for r in rows for f in r["farms"] if f["kind"] == "map"]
    total = {k: float(np.sum([r["seconds"].get(k, 0.0) for r in rows])) for k in (
        "sampling", "points", "pywake", "total", *(("cells",) if V2 else ()))}
    meta = {"scenes": len(rows), "skipped": skipped, "first_scene": FIRST_SCENE, "seed": SEED, "truth_seed": TRUTH_SEED,
            "encoding": ENCODING, "truths": TRUTHS, "max_turbines": MAX_TURBINES, "checks": result,
            "seconds_per_scene": {k: v / len(rows) for k, v in total.items()},
            "turbines_per_scene": float(np.mean([sum(f["n"] for f in r["farms"]) for r in rows])),
            "map_turbines_per_scene": float(np.sum([f["n"] for f in maps]) / len(rows)),
            "points_per_scene": float(np.mean([len(r["points"]) for r in rows])),
            "fields": {k: int(sum(f["field"]["kind"] == k for f in maps)) for k in (FIELDS_V2 if V2 else FIELDS)},
            "holes": int(sum(len(f["polygon"].interiors) > 0 for f in maps)),
            "sampler": {**{k: [f["sampler"][k] for f in maps] for k in keys}, "n": [f["n"] for f in maps],
                        "seconds": [f["sampler"]["seconds"] for f in maps]},
            "wall_seconds": time.perf_counter() - began, "workers": WORKERS, "options": {"SPACING_D": SPACING_D, "SWEEPS": SWEEPS}}
    if V2:
        from pff import layouts

        meta.update(v2=True, conditions=CONDITIONS, failed=failed, commit=os.environ.get("PF_COMMIT", ""), options={
            "RANGE_SHARES": RANGE_SHARES, "SINGLE_ENDS": SINGLE_ENDS, "FIELDS_V2": FIELDS_V2, "ROOM_D": ROOM_D,
            **({"FLOOR_ATOM": FLOOR_ATOM, "FLOOR_ATOM_WIDTH_D": FLOOR_ATOM_WIDTH_D} if FLOOR_ATOM else {}),
            **{k: getattr(layouts, k) for k in ("J_MAX", "HANDOVER", "LATTICE_MIN", "SPACING_D", "FIT", "GAP",
                                                "TETHER_SWEEPS", "HARD_SWEEPS", "RASTER_D")}})
    write(rows, OUT, meta)
    print(json.dumps({k: v for k, v in meta.items() if k != "sampler"} if not V2 else {
        **{k: v for k, v in meta.items() if k not in ("sampler", "checks")},
        "checks": {**{k: v for k, v in result.items() if k != "v2"},
                   "v2": {k: v for k, v in result["v2"].items() if k != "records"}}}, indent=1))
    if V2:
        print(f"wrote {OUT}")
        return
    z = np.abs(np.array(meta["sampler"]["half_to_end_z"], dtype=float))
    print(f"sampler: half-to-end z of the edge share and nearest distance, share above 3: "
          f"{np.nanmean(z > 3, 0).round(3).tolist()} over {len(maps)} maps; wrote {OUT}")


if __name__ == "__main__":
    main()
