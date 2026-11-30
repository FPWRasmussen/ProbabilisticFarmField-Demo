"""Generate neighbour-only wind fields of CorRES scenes with PyWake, in farm-level parts.

Run locally with

    PYTHONPATH=$HOME/Documents/WakeModels/CorRESWakeSurrogate/src \
        WD_SCENES=20 python3 scripts/generate_fields.py
    WD_FINALISE=1 python3 scripts/generate_fields.py      # once every task is done

or on Computerome as an array (`WD_ARRAY_TASKS` in `scripts/computerome.sh`)::

    WD_NAME=fields_pilot WD_OUT=fields_pilot WD_SCENES=2000 WD_ARRAY_TASKS=4 WD_WORKERS=30 \
        bash scripts/computerome.sh scripts/generate_fields.py

Scenes are CorRES v7-style scenes (`scene_sampler.sample_scene`, lognormal turbine
counts, a unique turbine per farm) from a new seed and id range, so none collides with
v7, v7sg, v7sg_val or rans_v1. The wind blows from the scene's direction (always 270 in
the sampler); everything is in the wind frame: x along the wind, y crosswind, z above
the sea, origin at the target farm's centroid. PyWake is run in that frame with wd 270.

Sources are the scene's NEIGHBOUR farms only (their realised OOWL layouts); the target
farm is absent from the simulation and recorded as metadata (outline, turbine). Teacher:
CorRES `Teacher`, Schoeler's RANS-calibrated super-Gaussian (`scholer_sg`), blockage on,
log shear with z0 = `config.ROUGHNESS_LENGTH`. `WD_CONDITIONS` flows per scene from
CorRES `flow.sample_flow` (ws at 100 m, TI), each its own row, with its own points.

Query points (`WD_POINTS` per row), never inside a neighbour outline (`SHARES`): 3/8
uniform over the scene box (all outlines' bounding box plus `BOX_MARGIN` upwind and
sideways and `BOX_DOWNWIND` downwind), a quarter in the neighbours' wake corridors (from
a neighbour's downwind edge to the end of the box, its crosswind extent plus
`CORRIDOR_MARGIN`), a quarter within `TARGET_REACH` of the target outline (inside it
too), an eighth in the blockage zone (within `BLOCKAGE_REACH` in front of a neighbour's
upwind edge, across its width). Heights uniform from `Z_MIN` to the higher of `Z_MAX`
and the highest rotor top in the scene. ``WD_NEAR_SHARE`` (default 0; fields_v6 on) moves
that share of the box points next to turbines of layout 0: from `NEAR_UPWIND_D` upwind to
`NEAR_DOWNWIND_D` downwind of a turbine (denser close to it), within `NEAR_SIDE_D` across
and `NEAR_HEIGHT_D` of its hub, outside every outline as all points (WakeField3D's near
wakes; kind 4). ``WD_EDGE_SHARE`` (default 0; 28 Oct, PartialLayoutField's edge zone) moves
that share of the box points to the band within ``WD_EDGE_BAND_M`` (1000 m) outside every
neighbour outline (all around: front, sides and back alike; uniform over the band's area, never
inside an outline; kind 5). ``WD_ROTOR_SHARE`` (default 0; 2 Nov, WakeField3D's added-TI cone tip
just behind each rotor) moves that share of the box points close around the rotors of layout 0's
turbines (kind 6, `rotor_offsets`): half behind the rotor plane, a quarter in front of it and a
quarter in a sphere around the hub, all at distances down to 0.005 D, outside every outline as
all points (so only around turbines with open sea on that side, the ones on an outline's edge).

Label: deficit = 1 - U / U_free(z), U_free the log profile (signed, negative is a
speed-up), clipped to [-1, 1]. Validation scenes (`WD_VAL_FRACTION`, chosen by id) are
simulated with `WD_VAL_LAYOUTS` neighbour layouts at the same points and flows; the
others with one.

Farms are described from the true OOWL outline (`farms.describe_outline`), not from the
turbines, so the description does not depend on the layout. Turbine columns from the
CorRES turbine record: ct_nominal = ct_optimal, ct_idle (0 when the record has none),
cut-in, cut-out, rated speed (where rated power is first reached), C_Pr = rated power /
(rho/2 A U_rated^3); yaw 0 (CorRES turbines are not yawed).

Output ``<DATA_ROOT>/<WD_OUT>/part_TTTT_CCC.npz`` (`wakedata.DATA_ROOT`; task, chunk of `WD_CHUNK` scenes),
as `scripts/convert_gpsencoder.py` writes, one row per (scene, condition):

* ``scene`` (S,) row index (local to the part until `WD_FINALISE` numbers them 0..)
* ``flow`` (S, 3) ws (m/s, 100 m), TI, z0 (m)
* ``farm_mask`` (S, F), ``farm`` (S, F, C) `farms.COLUMNS`, ``centroid`` (S, F, 2) m,
  ``outline`` (S, F, K, 2) canonical, size-normalised (F = `MAX_FARMS`)
* ``point_offsets`` (S+1,), ``points`` (P, 3) m, ``deficit`` (P,) layout 0
* ``u``, ``u_free`` (P,) m/s of layout 0; ``kind`` (P,) 0 box, 1 corridor, 2 target, 3 blockage zone,
  4 near turbines, 5 outline band, 6 near rotors
* ``deficit_layouts`` (P, `WD_VAL_LAYOUTS`), NaN for layouts not simulated
* ``boundary_counts`` (S, F), ``boundary_points``: the neighbours' true boundaries
  (`boundary_arrays`; older folders get them from ``scripts/add_geometry.py``)
* ``turbine_counts`` (S, `WD_VAL_LAYOUTS`), ``turbine_points``, ``turbine_farm``: every
  simulated layout's turbines (`turbine_arrays`; older folders: ``add_geometry.py``)
* ``ti_layouts`` (P, `WD_VAL_LAYOUTS`): local TI (PyWake's TI_eff: ambient plus the wakes'
  Crespo-Hernandez added TI), NaN as above; from fields_v4 on
* ``scene_id``, ``condition``, ``layouts`` (S,) ids, condition index, layouts simulated
* ``target_farm`` (S, C), ``target_centroid`` (S, 2), ``target_outline`` (S, K, 2)
* ``target_turbine`` (S,) JSON record, ``wd_world`` (S,)
* ``farm_known`` (S, F) with WD_KNOWN_SHARE only: the neighbours whose layout is the same in
  every simulated layout of the scene (PartialLayoutField's evaluation data)

plus ``task_TTTT.json`` (per-scene cost and failures) and ``meta.json``.

Options (environment): WD_OUT (fields_pilot), WD_SCENES (scenes in total, 2000),
WD_TASK_COUNT (1; the array size), PBS_ARRAYID (task), WD_WORKERS, WD_CHUNK (100),
WD_CONDITIONS (2), WD_POINTS (512), WD_VAL_FRACTION (0.2), WD_VAL_LAYOUTS (4),
WD_SCENE_TIMEOUT (900 s; slower scenes are skipped and logged), WD_FINALISE (0), WD_SEED and
WD_SCENE_OFFSET (scene seed and first id; fields_pilot and fields_v1: 20261011, 8 000 000;
fields_v2: 20261012, 9 000 000; fields_v3: 20261013, 10 000 000; fields_v4: 20261014,
11 000 000), WD_KNOWN_SHARE ("" off; "uniform" or a probability, `KNOWN_SHARE`), WD_TEACHER
("" or "stock": PyWake's own blockage and added TI, `STOCK`; recorded as ``teacher`` in meta.json),
WD_CURVE_SAMPLES (default off; `CURVE_SAMPLES`), WD_EDGE_SHARE (0) and WD_EDGE_BAND_M (1000 m; `EDGE_SHARE`;
recorded as ``edge_band_m`` in meta.json when on), WD_ROTOR_SHARE (0; `ROTOR_SHARE`, recorded with its
placement constants as ``rotor_points`` in meta.json when on). Each task prints the teacher's PyWake objects
(`describe_pywake`).

``WD_CURVE_SAMPLES=1`` (27 Oct; WakeField3D ``WF_CURVES=set``): every turbine type of a scene (each
neighbour's and the target's) is given to PyWake only at its own sampled speeds
(`wakedata.curve_samples`: 5-200 knots, random or data-sheet grids, drawn from the scene id), and
each part also holds exactly those tables: ``farm_ct_table_ws`` and ``farm_ct_table`` (rows, farm
slots, `curve_samples.KNOTS_MAX`) float32, the knots and the C_T PyWake interpolates there, NaN
after the knots and in empty slots, ``farm_ct_table_n`` (rows, farm slots) int32 (0 in empty
slots), the target's likewise as ``target_ct_table_ws``, ``target_ct_table`` (rows,
`curve_samples.KNOTS_MAX`) and ``target_ct_table_n`` (rows,), and add_curves.py's ``farm_ct``
(C_T on ``ct_ws`` = `CT_WS`, from the knots). ``target_turbine`` records the knots
(``sampled_curve``); the farm columns keep the turbine's parameters (C_T optimum and idle, cut-in,
cut-out, rated speed, C_Pr). ``WD_CURVE_SAMPLES=2`` ("mixed", 27 Oct): the same with knots drawn
around each turbine's own cut-in, rated and cut-out speeds (`curve_samples.draw_mixed_knots`:
mostly a phase-shifted grid over the operating range plus random extras and, each with
probability one half, the exact cut-in, rated and cut-out speeds; a fifth mode 1's random knots).
``WD_CURVE_SAMPLES=3`` ("coarse", 28 Oct): the same with every turbine's knots the one plain grid of
``WD_COARSE_KNOTS`` (default 21: 0, 2, ... 40 m/s) speeds evenly spaced over 0-40 m/s inclusive
(`curve_samples.coarse_knots`; 5: 0, 10, 20, 30, 40 m/s), no random knots and no key points: a test
of WakeField3D's set encoder on far coarser tables than it trained on. ``WD_COARSE_RANGE=cutin_cutout``
(default off): mode 3's knots evenly spaced from each turbine's own cut-in to its cut-out inclusive (a real
5-point data sheet). ``WD_KNOT_MAX=cutout`` (modes 1 and 2; default off, knots unchanged): random speeds and
grids end at the turbine's cut-out plus ``WD_KNOT_MARGIN_MS`` (2 m/s) instead of 40 m/s, one knot kept at or
beyond cut-out (recorded as ``knot_max`` / ``knot_margin_ms`` in ``curve_samples``). ``WD_CT_CLOSURE=mixed``
(29 Oct; modes 1 and 2; default off, tables unchanged): each table's closure at cut-in and cut-out drawn per
table from `curve_samples.CLOSURES` (as drawn; as drawn with zero C_T outside cut-in to cut-out; a hard step of
`curve_samples.HARD_STEP_MS` as OOWL's ``Tabulated``, real_clusters.py's "hard" sets; that with zeros; open,
the knots ending at cut-in and cut-out), recorded as ``closure`` in ``curve_samples`` and per table in
``target_turbine``'s ``sampled_curve``; PyWake gets exactly the stored table.

Dense zones (29 Oct; default off, scenes unchanged): ``WD_GAPS=<probability>`` places farms beside a farm of
the scene, sharing its edge or across a corridor (CorRESWakeSurrogate's ``config.ADJACENT_PROBABILITY``, as
generate_scene_labels.py), ``WD_TOUCHING_SHARE`` the share of those sharing the edge (sampler default 0.5) and
``WD_CORRIDOR_M="low,high"`` the corridor range (500,2000 m). Recorded as ``gaps``, ``touching_share``,
``corridor_m`` and ``oowl`` in meta.json; a script rebuilding such a folder's scenes calls `configure_scenes`
with its meta.json.

Turbine curves (30 Oct; default off, turbines unchanged): ``WD_CUTIN_MAX`` (m/s) draws each sampled turbine's
cut-in uniform from 2.5 m/s (``WD_CUTIN_MIN``, 2 Nov; equal to the maximum: a fixed cut-in) to this instead of 4.0
(CorRESWakeSurrogate ``config.TURBINE_CUTIN_RANGE``) and
``WD_IDLE_ZERO_SHARE`` gives that share of turbines idle and parked thrust both exactly 0
(``config.TURBINE_CT_IDLE_ZERO_SHARE``; one more draw per turbine). Recorded as ``cutin_range`` and
``idle_zero_share`` in meta.json and applied by `configure_scenes`.

Cut-in redraw (5 Nov; default off, turbines unchanged): a folder whose meta.json has ``cutin_redraw`` (made by
scripts/redraw_cutin.py from a folder sampled with a fixed cut-in) holds every sampled turbine with its cut-in drawn
again, uniform on ``cutin_redraw.range``, on the turbine's own stream (`redraw_cutin`). `configure_scenes` with such a
meta makes CorRESWakeSurrogate's `sample_scene` return those turbines, the sampler's stream untouched, so every
script that rebuilds the folder's scenes gets its turbines.

Rotor containment (2 Nov; default off, layouts unchanged): ``WD_CONTAINMENT_SHARE`` lays that share of the farm
layouts (per scene, layout and farm, its own random stream) out in the farm's outline offset inward by
``WD_CONTAINMENT_OFFSET_D`` of its rotor diameter (default 0.5, or "low,high": uniform per farm on that range;
`realise_layout`, CorRESWakeSurrogate's `MacroFarmSpec.setback`), as real farms keep the rotor
inside the lease. The stored outline and every farm column stay the real outline's. Recorded as ``containment``
in meta.json (applied by `configure_scenes`) and counted per scene in the task json and in total as
``containment_counts`` (`CONTAINMENT_COUNTS`) by WD_FINALISE. generate_scene_labels.py and real_clusters.py's
random layouts use the same path.

Realistic layout law (6 Nov; default off, layouts unchanged): ``WD_LAYOUT_LAW=realistic`` places every farm by
`wakedata.realistic_layout` (mostly grids along the outline's edges, partial and off-centre use of the outline, edge or
margin set-back, its parameters fitted to real offshore farms, data/layout_law_realistic.json, report/layout_law.md)
instead of `layout_plan`'s family, and narrows the sampler's spacing range to the law's. Not with WD_CONTAINMENT_SHARE
or WD_LAYOUT_FAMILY. Recorded as ``layout_law`` and ``layout_law_params`` in meta.json (applied by `configure_scenes`).

Scene extent (2 Nov; default off, scenes unchanged): ``WD_UPWIND_KM`` sets how far beyond the target's upwind edge the
scene reaches (CorRESWakeSurrogate's ``config.DOMAIN_UPSTREAM``, 100 km: CorRES 1.0.0's neighbour box), so sources
are placed up to that far upwind; downwind and aside stay 20 km. Recorded as ``upwind_km`` in meta.json and applied
by `configure_scenes`. Meant for the scene sets (generate_scene_labels.py, report/corres_scene_spec.md); the models
reading such a folder must use the same upwind reach in their neighbour box.

Flow focus (10 Nov; default off, flows unchanged): ``WD_FLOW_FOCUS=rare`` draws each row's flow where the stock sets
are thin (`focus_flow`): per row one band, a third each, near the cut-in (+-1 m/s), near the cut-out (+-1.5 m/s, both
sides of the C_T step) or high wind (18-30 m/s), and one neighbour turbine, picked uniform, whose free hub speed (the
log profile) is drawn uniform in that band, cut to the hub speeds `config.WS_RANGE` (3-30 m/s at the reference height)
allows; TI by `sample_flow`'s law at that speed. Rows hold ``flow_focus_band`` (0 cut-in, 1 cut-out, 2 high) and
``flow_focus_farm`` (the farm slot), meta.json ``flow_focus``. With ``WD_VAL_FRACTION=0`` every row has one layout (a
training sample for WakeField3D), as fields_v26_stock_rare.

Final data set (19 Nov, report/final_dataset.md, each default off with the data unchanged): the v22-v25 mixture from
one folder. ``WD_DENSE_SHARE`` (with WD_GAPS) gives that share of the scenes the dense options and the others none, per
scene (`dense_scene`, rows ``scene_dense``). ``WD_CURVE_SAMPLES=4`` draws each table's knots by mode 2 with
probability ``WD_CURVE_MODE2_SHARE``, else mode 1. ``WD_CT_CLOSURE_SHARE`` closes only that share of the tables
(WD_CT_CLOSURE=mixed). ``WD_SHAPE_GUARDS=1`` redraws needle outlines and slivers (CorRESWakeSurrogate
``config.SHAPE_GUARDS``, report/data_extremes.md), ``WD_LAYOUT_FAMILIES=random`` draws each farm's layout family per
layout instead of `layout_plan`'s cycle over the farm slots, and ``WD_KEEP=train,validation,test`` makes WD_FINALISE
keep the first that many ok scenes of each of WakeField3D's splits (`trim_part`). Recorded in meta.json as
``dense_share``, ``curve_samples`` (mode "both"), ``closure.table_share``, ``shape_guards``, ``layout_families``,
``keep``. ``WD_FLOW_FOCUS_SHARE`` (with WD_FLOW_FOCUS=rare) gives only that share of the scenes the rare flows
(`is_focus`), recorded as ``flow_focus.scene_share``.

Record (2 Nov): ``WD_RECORD=full`` also stores everything the labels were made
from, so a part alone reruns PyWake on any row (scripts/rerun_record.py): per turbine of every simulated layout,
aligned with ``turbine_points``, ``turbine_speed_ratio`` (WS_eff over the free hub speed), ``turbine_ct`` (the C_T
applied) and ``turbine_power`` (W) from the labelling solve itself, per scene the power and C_T tables PyWake got
(``pywake_table_*``, ``row_pywake_table``) and ``scene_records`` (JSON bytes: every farm's turbine record and, per
layout, its planned and used layout family, seed, containment offset and set-back). PyWake then gets the stored
float32 positions, points and flow. ``WD_RECORD=lean`` (2 Nov, the default for every new folder; `wakedata.record`):
the same without ``turbine_ct``, ``turbine_power`` and ``pywake_table_ws``, the power and C_T tables float32 on the
speeds the turbine records imply, and PyWake gets exactly those float32 tables. ``WD_RECORD=labels``: the parts of
every set before 2 Nov exactly. Recorded as ``record`` in meta.json (`RECORD_META`, `RECORD_META_LEAN`).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import importlib.metadata
import json
import multiprocessing as mp
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from corres_wake_surrogate import config as cws_config  # noqa: E402

from wakedata import DATA_ROOT, curve_samples, farms, realistic_layout  # noqa: E402
from wakedata import record as lean_record  # noqa: E402
from wakedata.curve_samples import sample_curves  # noqa: E402

OUT = DATA_ROOT / (os.environ.get("WD_OUT", "") or "fields_pilot")
N_SCENES = int(os.environ.get("WD_SCENES", "") or 2000)
TASK_COUNT = int(os.environ.get("WD_TASK_COUNT", "") or 1)
TASK = int(os.environ.get("PBS_ARRAYID", "") or os.environ.get("WD_TASK", "") or 0)
WORKERS = int(os.environ.get("WD_WORKERS", "") or max(1, (os.cpu_count() or 2) - 1))
CHUNK = int(os.environ.get("WD_CHUNK", "") or 100)
CONDITIONS = int(os.environ.get("WD_CONDITIONS", "") or 2)
POINTS = int(os.environ.get("WD_POINTS", "") or 512)
VAL_FRACTION = float(os.environ.get("WD_VAL_FRACTION", "") or 0.2)
VAL_LAYOUTS = int(os.environ.get("WD_VAL_LAYOUTS", "") or 4)
FINALISE = os.environ.get("WD_FINALISE", "") not in ("", "0")
# A scene taking longer is abandoned and recorded with where it was (the slowest pilot
# scene took 203 s; one pilot task hung on a scene for over 10 minutes).
SCENE_TIMEOUT = int(os.environ.get("WD_SCENE_TIMEOUT", "") or 900)

SEED = int(os.environ.get("WD_SEED", "") or 20261011)  # v7 20261005, v7sg 20261009, v7sg_val 20261010
SCENE_OFFSET = int(os.environ.get("WD_SCENE_OFFSET", "") or 8_000_000)  # ids SCENE_OFFSET + i; v7 4 M.., rans_v1 5 M.., v7sg 6 M.., v7sg_val 7 M..
# Turbine-count law of every farm: "lognormal" (v7's, the CorRES mix) or "loguniform" (v6 and
# final_test: every decade alike, many 1-5-turbine farms and neighbours).
N_DISTRIBUTION = os.environ.get("WD_N_DISTRIBUTION", "") or "lognormal"
TURBINE_CHOICES = "unique"  # v7: a fresh turbine per farm
CURVE_SAMPLES = int(os.environ.get("WD_CURVE_SAMPLES", "") or 0)  # 0 off, 1, 2, 3 or 4 (`curve_samples`)
if CURVE_SAMPLES not in (0, 1, 2, 3, 4):
    raise SystemExit(f"WD_CURVE_SAMPLES={CURVE_SAMPLES}: 0 (off), 1, 2, 3 or 4")
# WD_CURVE_SAMPLES=4 ("both", 19 Nov, the final data set): each table's knots by mode 2 with probability
# WD_CURVE_MODE2_SHARE (0.5), else by mode 1, per table from its own stream (`curve_samples.sample_curves`).
CURVE_MODE2_SHARE = float(os.environ.get("WD_CURVE_MODE2_SHARE", "") or 0.5)
if not 0.0 <= CURVE_MODE2_SHARE <= 1.0 or (os.environ.get("WD_CURVE_MODE2_SHARE") and CURVE_SAMPLES != 4):
    raise SystemExit(f"WD_CURVE_MODE2_SHARE={CURVE_MODE2_SHARE} is a probability for WD_CURVE_SAMPLES=4")
COARSE_KNOTS = int(os.environ.get("WD_COARSE_KNOTS", "") or curve_samples.COARSE_KNOTS_DEFAULT)  # mode 3's knots
# WD_COARSE_RANGE=cutin_cutout (mode 3; default "" = 0-40 m/s): the knots evenly spaced from each turbine's
# own cut-in to its cut-out speed inclusive.
COARSE_RANGE = os.environ.get("WD_COARSE_RANGE", "")
if COARSE_RANGE not in ("", "cutin_cutout"):
    raise SystemExit(f"WD_COARSE_RANGE={COARSE_RANGE!r}: '' (0-40 m/s) or 'cutin_cutout'")
# WD_KNOT_MAX=cutout (modes 1 and 2; default "" = 40 m/s, knots as every set so far): random speeds and
# grids end at the turbine's cut-out plus WD_KNOT_MARGIN_MS (2 m/s), one knot kept at or beyond cut-out.
KNOT_MAX = os.environ.get("WD_KNOT_MAX", "")
if KNOT_MAX not in ("", "cutout"):
    raise SystemExit(f"WD_KNOT_MAX={KNOT_MAX!r}: '' (40 m/s) or 'cutout'")
KNOT_MARGIN_MS = float(os.environ.get("WD_KNOT_MARGIN_MS", "") or 2.0)
CUTOUT_MARGIN = KNOT_MARGIN_MS if KNOT_MAX == "cutout" else None
_KNOT_MAX_META = {"knot_max": "cutout", "knot_margin_ms": KNOT_MARGIN_MS} if CUTOUT_MARGIN is not None else {}
# WD_CT_CLOSURE=mixed (modes 1, 2 and 4, default "" = every table closes as its knots fall, as every set so far):
# each table's closure at cut-in and cut-out drawn per table (`curve_samples.CLOSURES`, `CLOSURE_SHARES`):
# the data-sheet step as drawn, with zeros outside, a hard step (`HARD_STEP_MS`), with zeros outside, or open
# (the knots end at cut-in and cut-out, PyWake holds the end values). Its own random stream, so a table that
# closes as drawn ("sheet") has the knots and values the option off gives. WD_CT_CLOSURE_SHARE (19 Nov, default 1:
# every table): only that share of the tables, drawn per table, gets a closure, the others stay as drawn.
CT_CLOSURE = os.environ.get("WD_CT_CLOSURE", "")
if CT_CLOSURE not in ("", "mixed"):
    raise SystemExit(f"WD_CT_CLOSURE={CT_CLOSURE!r}: '' (off) or 'mixed'")
if CT_CLOSURE and CURVE_SAMPLES not in (1, 2, 4):
    raise SystemExit("WD_CT_CLOSURE=mixed closes sampled tables: WD_CURVE_SAMPLES=1, 2 or 4")
CT_CLOSURE_SHARE = float(os.environ.get("WD_CT_CLOSURE_SHARE", "") or 1.0)
if not 0.0 <= CT_CLOSURE_SHARE <= 1.0 or (CT_CLOSURE_SHARE < 1.0 and not CT_CLOSURE):
    raise SystemExit(f"WD_CT_CLOSURE_SHARE={CT_CLOSURE_SHARE} is a probability, with WD_CT_CLOSURE=mixed")
_CLOSURE_META = ({"closure": {"mode": "mixed", "closures": list(curve_samples.CLOSURES),
                              "shares": list(curve_samples.CLOSURE_SHARES), "hard_step_ms": curve_samples.HARD_STEP_MS,
                              **({"table_share": CT_CLOSURE_SHARE} if CT_CLOSURE_SHARE < 1.0 else {})}}
                 if CT_CLOSURE else {})
CT_WS = np.arange(3.0, 25.01, 0.5)  # m/s, ``farm_ct`` (add_curves.py's grid)
# WD_WAKE_MODEL=<name> (19 Nov, WakeField3D report/data_scaling.md; default scholer_sg, every set so far): the teacher's
# wake deficit model, one of CorRESWakeSurrogate's `pywake_teacher._reference_model` names (zong: Zong and Porte-Agel's
# Gaussian with a near wake, the stand-in labels of the RANS bridge), recorded as ``wake_model`` in meta.json as always.
WAKE_MODEL = os.environ.get("WD_WAKE_MODEL", "") or "scholer_sg"
BLOCKAGE = True
# WD_SMOOTH=1: the teacher's smooth labels (`corres_wake_surrogate.config.TEACHER_SMOOTH`:
# blockage upstream of the rotor only, added TI without top-hat or cut edges).
SMOOTH = (os.environ.get("WD_SMOOTH", "") or "0") != "0"
# WD_TI_FADE_D (smooth labels only, rotor diameters, default 0 = the labels of every set so far):
# the smooth added-TI weight faded in over this distance behind each rotor
# (`corres_wake_surrogate.config.TEACHER_TI_FADE_D`), removing its steps at every rotor plane.
TI_FADE_D = float(os.environ.get("WD_TI_FADE_D", "") or 0.0)
# WD_TEACHER=stock (24 Oct; default "" = the labels of every set so far): PyWake's own blockage and
# added TI (`corres_wake_surrogate.config.TEACHER_STOCK`: `SelfSimilarityDeficit2020()` and
# `STF2017TurbulenceModel()` with all their defaults), the same wake model, shear and solver; not
# with WD_SMOOTH or WD_TI_FADE_D. The "_stock" folders (fields_v7_stock, scene_g1_stock, ...).
TEACHER = os.environ.get("WD_TEACHER", "")
if TEACHER not in ("", "stock"):
    raise SystemExit(f"WD_TEACHER is '' or 'stock', got {TEACHER!r}")
STOCK = TEACHER == "stock"
if STOCK and (SMOOTH or TI_FADE_D):
    raise SystemExit("WD_TEACHER=stock is PyWake's own blockage and added TI: no WD_SMOOTH or WD_TI_FADE_D with it")
STOCK_TEACHER = ("stock PyWake (WD_TEACHER=stock): SelfSimilarityDeficit2020() blockage with its defaults "
                 "(upstream_only False, superposition PyWake's choice: the wake's LinearSum), "
                 "STF2017TurbulenceModel() added TI with its defaults (FrandsenWeight, cut at the view angle; "
                 "LinearSum), no TI fade")
# WD_LAYOUT_FAMILY (validation only, not for training data): every neighbour layout drawn from
# this one OOWL family, without modifiers (e.g. "poisson_disc": turbines spread evenly at random
# with a minimum spacing), instead of `layout_plan`'s mix.
LAYOUT_FAMILY = os.environ.get("WD_LAYOUT_FAMILY", "")
# WD_KNOWN_SHARE (evaluation data of PartialLayoutField; default "" = off, data unchanged): some
# neighbours' layouts are known and fixed, i.e. such a farm keeps layout 0's draw in every layout
# of the scene and only the other farms' layouts vary. "uniform": each scene's share drawn uniform
# from 0 to 1, then each farm known with that probability (none and all included); a number: that
# probability in every scene. Written per row as ``farm_known`` (S, `MAX_FARMS`).
KNOWN_SHARE = os.environ.get("WD_KNOWN_SHARE", "")
Z0 = cws_config.ROUGHNESS_LENGTH  # m, v7's fixed roughness
REFERENCE_HEIGHT = cws_config.SHEAR_REFERENCE_HEIGHT  # m, where ws is given
WD = 270.0  # wind frame
MAX_FARMS = cws_config.MAX_NEIGHBOURS  # 25 neighbours at most
AIR_DENSITY = 1.225  # kg/m^3, in C_Pr (as CorRES rans_gpsencoder)
SCENES_PER_WORKER = 8  # workers are replaced after this many scenes (PyWake memory)

BOX_MARGIN = 5_000.0  # m beyond the outlines upwind and sideways
BOX_DOWNWIND = 20_000.0  # m beyond the outlines downwind
CORRIDOR_MARGIN = 2_000.0  # m beyond a neighbour's crosswind extent
TARGET_REACH = 3_000.0  # m around the target outline
BLOCKAGE_REACH = 3_000.0  # m in front of a neighbour's upwind edge
NEAR_SHARE = float(os.environ.get("WD_NEAR_SHARE", "") or 0.0)
# WD_EDGE_SHARE (28 Oct; default 0 = the points of every set so far): that share of the box points
# moves to the band within WD_EDGE_BAND_M outside the neighbours' outlines (kind 5, the last).
EDGE_SHARE = float(os.environ.get("WD_EDGE_SHARE", "") or 0.0)
EDGE_BAND_M = float(os.environ.get("WD_EDGE_BAND_M", "") or 1000.0)
if not 0.0 <= EDGE_SHARE <= 0.375 - NEAR_SHARE or EDGE_BAND_M <= 0.0:
    raise SystemExit(f"WD_EDGE_SHARE={EDGE_SHARE} must be in [0, 0.375 - WD_NEAR_SHARE], WD_EDGE_BAND_M > 0")
# WD_ROTOR_SHARE (2 Nov; default 0 = the points of every set so far): that share of the box points moves close
# around the rotors of layout 0's turbines (kind 6, the last; `rotor_offsets`). The pilot sets held no point in
# PyWake's added-TI cone tip just behind a rotor (0 < dx < 0.1 D, radius < dx) and 17 of 294 912 within 0.05 D of
# a rotor plane inside the disc.
ROTOR_SHARE = float(os.environ.get("WD_ROTOR_SHARE", "") or 0.0)
if not 0.0 <= ROTOR_SHARE <= 0.375 - NEAR_SHARE - EDGE_SHARE:
    raise SystemExit(f"WD_ROTOR_SHARE={ROTOR_SHARE} must be in [0, 0.375 - WD_NEAR_SHARE - WD_EDGE_SHARE]")
# PyWake data v29 (29 Nov, WakeField3D report/data_v29_plan.md; every option default off = the points of every set so
# far). WD_INSIDE_SHARE: that share of every row's points lies inside the neighbours' outlines (kind 7, the last;
# uniform over their union, heights as the box's), taken from kinds 0-3 in proportion to their shares.
# WD_NEAR_INSIDE=1: the near-turbine and near-rotor kinds (4, 6) keep candidates inside an outline too, so every
# turbine gets them, not only those on an outline's edge. WD_NEAR_HEIGHT=reject (default clip): the near kind's
# heights outside [Z_MIN, top] are redrawn instead of clipped onto the bounds (30 % of its points in v27). With
# WD_INSIDE_SHARE or WD_NEAR_INSIDE the parts hold ``inside_farm`` (int8 per point: the farm slot whose outline holds
# it, -1 outside). WD_UNCONVERGED=record|drop: meta.json gets the teacher's runs that hit the solver's iteration cap
# (finalise: summed from the task JSONs) with the cap and tolerance; drop also skips such a scene (status
# "unconverged").
INSIDE_SHARE = float(os.environ.get("WD_INSIDE_SHARE", "") or 0.0)
NEAR_INSIDE = os.environ.get("WD_NEAR_INSIDE", "") == "1"
NEAR_HEIGHT = os.environ.get("WD_NEAR_HEIGHT", "") or "clip"
UNCONVERGED = os.environ.get("WD_UNCONVERGED", "")
if not 0.0 <= INSIDE_SHARE < 1.0 - NEAR_SHARE - EDGE_SHARE - ROTOR_SHARE:
    raise SystemExit(f"WD_INSIDE_SHARE={INSIDE_SHARE} must be in [0, 1 - the near, band and rotor shares)")
if NEAR_HEIGHT not in ("clip", "reject") or UNCONVERGED not in ("", "record", "drop"):
    raise SystemExit(f"WD_NEAR_HEIGHT={NEAR_HEIGHT} (clip or reject), WD_UNCONVERGED={UNCONVERGED} (record or drop)")
INSIDE_FLAG = bool(INSIDE_SHARE or NEAR_INSIDE)
# Dense zones (29 Oct; CorRESWakeSurrogate's scene sampler, default off = the scenes of every field set so far):
# WD_GAPS=<probability> each single source farm is cut against a farm already placed (`config.ADJACENT_PROBABILITY`),
# and every zone's corridor is drawn the same way; WD_TOUCHING_SHARE of these share the edge
# (`ADJACENT_TOUCHING_SHARE`, else 0.5) and the rest keep a corridor uniform on WD_CORRIDOR_M="low,high" metres
# (`ADJACENT_CORRIDOR_RANGE`, else 500,2000). The scene format reads the same options (generate_scene_labels).
GAPS = float(os.environ.get("WD_GAPS", "") or 0.0)
if not 0.0 <= GAPS <= 1.0:
    raise SystemExit(f"WD_GAPS is a probability, got {GAPS}")
TOUCHING_SHARE = os.environ.get("WD_TOUCHING_SHARE", "")
CORRIDOR_M = os.environ.get("WD_CORRIDOR_M", "")
if (TOUCHING_SHARE or CORRIDOR_M) and not GAPS:
    raise SystemExit("WD_TOUCHING_SHARE and WD_CORRIDOR_M shape the farms WD_GAPS places: set WD_GAPS")
# WD_DENSE_SHARE (19 Nov, the final data set, default "" = the dense options in every scene or none): with WD_GAPS, only
# that share of the scenes, drawn per scene from its own stream (`dense_scene`), gets the dense options, the others
# none, so one folder holds the v22-v25 mixture's half dense scenes. Rows store it as ``scene_dense``.
DENSE_SHARE = os.environ.get("WD_DENSE_SHARE", "")
if DENSE_SHARE and (not GAPS or not 0.0 <= float(DENSE_SHARE) <= 1.0):
    raise SystemExit(f"WD_DENSE_SHARE={DENSE_SHARE!r} is a probability, with WD_GAPS")
# WD_SHAPE_GUARDS=1 (19 Nov, default off = the scenes of every set so far): CorRESWakeSurrogate's `config.SHAPE_GUARDS`,
# needle outlines (longer than `MAX_FARM_ELONGATION` x sqrt(area), zone outlines before their cut too), slivers (a farm
# cut beside another keeping less than `ADJACENT_MIN_AREA_SHARE` of its drawn area or no plausible spacing) and single
# farms with less area than their rotor discs are redrawn (report/data_extremes.md, report/final_dataset.md). Recorded
# as ``shape_guards`` in meta.json, applied by `configure_scenes`.
SHAPE_GUARDS = os.environ.get("WD_SHAPE_GUARDS", "") not in ("", "0")
# WD_LAYOUT_FAMILIES=random (19 Nov, default "" = `layout_plan`'s cycle, layout r of farm index k (the target 0) family
# (r + k) mod 6, every set so far): each farm's layout family per layout drawn uniform from
# `config.GENERATION_LAYOUT_FAMILIES` on its own stream, its modifiers as before (`random_families`). Recorded as
# ``layout_families`` in meta.json.
LAYOUT_FAMILIES = os.environ.get("WD_LAYOUT_FAMILIES", "")
if LAYOUT_FAMILIES not in ("", "random"):
    raise SystemExit(f"WD_LAYOUT_FAMILIES is '' (layout_plan's cycle) or 'random', got {LAYOUT_FAMILIES!r}")
# WD_RANS_ENVELOPE=1 (19 Nov, default off = the scenes of every set so far): the envelope agreed with DTU's RANS-AWF
# for its first 100 cases (CorRESWakeSurrogate scripts/rans_dataset.py, rans_v3; Paul 28 Oct; user 19 Nov), sampled
# inside where the sampler allows: every rotor diameter uniform on `RANS_ENVELOPE` ``diameter_m`` (80-320 m, RANS-AWF's
# grid reference diameter) in place of `config.TURBINE_DIAMETER_RANGE`; every H/D on RANS-AWF's look-up grid
# (`config.TURBINE_HUB_RATIO_GRID`, 0.55-1.0 in steps of 0.01; with D >= 80 m the tip clearance keeps every hub at
# least 50 m); every farm at most ``max_farm_length_m`` long with aspect at most ``max_farm_aspect`` (rans_v3's
# farm-size rule, redrawn by the sampler); TI inside ``ti_range`` (each flow keeps its
# quantile within `flow.ti_range_at` at its speed, the band cut to 0.035-0.25: `envelope_ti`). The wind speed range
# 3-30 m/s at 100 m is `config.WS_RANGE` already. Only the turbine count is a filter: a scene whose neighbours hold
# more than ``max_turbines`` turbines is skipped ("envelope: ..."). Recorded as ``rans_envelope`` in meta.json and
# applied by `configure_scenes`.
RANS_ENVELOPE = ({"diameter_m": [80.0, 320.0], "hub_ratio_grid": [0.55, 1.0, 0.01], "min_hub_m": 50.0,
                  "max_turbines": 700, "max_farm_length_m": 50_000.0, "max_farm_aspect": 10.0,
                  "ws_range": list(cws_config.WS_RANGE), "ti_range": [0.035, 0.25]}
                 if os.environ.get("WD_RANS_ENVELOPE", "") == "1" else None)
# WD_LAYOUT_SOURCE=<folder> (24 Nov, default off = every set so far): layout 0's turbine positions and the neighbours'
# outlines taken from that folder's RANS hand-over scenes (``scene_<id>/scene.json``, scripts/rans_scenes.py's, the
# float32 values RANS-AWF got) in place of the realised ones, everything else (turbines and tables, flow, points'
# streams) as generated. Why: the same code realises other layouts on the cluster than on the workstation, where
# rans_scenes.py wrote the hand-over (19 Nov; GEOS 3.14.1 / numpy 2.5.3 / scipy 1.18.1 against GEOS 3.13.1 / numpy
# 2.5.2 / scipy 1.18.0, WakeField3D report/rans_finetune_plan.md Section 10), so fields_v28_stock_limited holds other
# positions than RANS-AWF ran in 451 of its first 1 500 RANS scenes. With this option a PyWake twin of the RANS cases
# is exact on any machine. A scene without a hand-over scene, or whose farms' turbine counts differ, is skipped
# ("layout source: ..."); one layout per scene only. Recorded as ``layout_source`` in meta.json, applied by
# `configure_scenes`.
LAYOUT_SOURCE = os.environ.get("WD_LAYOUT_SOURCE", "")
# WD_KEEP="train,validation,test" (19 Nov, WD_FINALISE only, default "" = every scene): the finalise keeps the first
# that many ok scenes of each split in id order (WakeField3D's rule: one layout train, several layouts validation for
# an even scene id and test for an odd one) and removes the rows of the others from the parts (`trim_part`), so the
# folder holds round numbers. Generate a few per cent more scenes than kept. Recorded as ``keep`` in meta.json.
KEEP = tuple(int(v) for v in os.environ.get("WD_KEEP", "").split(",") if v)
if KEEP and len(KEEP) != 3:
    raise SystemExit(f"WD_KEEP is 'train,validation,test' scene counts, got {os.environ.get('WD_KEEP')!r}")
# Turbine curves (30 Oct; CorRESWakeSurrogate's `sample_turbine`, default off = the turbines of every set so far):
# WD_CUTIN_MAX and WD_CUTIN_MIN (m/s; 2 Nov) the ends of the uniform cut-in range (`config.TURBINE_CUTIN_RANGE`,
# 2.5-4.0 m/s; both 4 gives a fixed cut-in of 4 m/s, the same draws), and WD_IDLE_ZERO_SHARE the share of turbines
# with idle and parked thrust both exactly 0 (`config.TURBINE_CT_IDLE_ZERO_SHARE`; the others keep their draws from
# `TURBINE_CT_IDLE_RANGE` / `_PARKED_`).
CUTIN_MAX = os.environ.get("WD_CUTIN_MAX", "")
CUTIN_MIN = os.environ.get("WD_CUTIN_MIN", "")
IDLE_ZERO_SHARE = float(os.environ.get("WD_IDLE_ZERO_SHARE", "") or 0.0)
_CUTIN_DEFAULT = cws_config.TURBINE_CUTIN_RANGE
CUTIN_RANGE = (float(CUTIN_MIN or _CUTIN_DEFAULT[0]), float(CUTIN_MAX or _CUTIN_DEFAULT[1]))
if not 0.0 < CUTIN_RANGE[0] <= CUTIN_RANGE[1] or not 0.0 <= IDLE_ZERO_SHARE <= 1.0:
    raise SystemExit(f"WD_CUTIN_MIN={CUTIN_MIN!r} / WD_CUTIN_MAX={CUTIN_MAX!r} must give 0 < min <= max (default "
                     f"{_CUTIN_DEFAULT}), WD_IDLE_ZERO_SHARE={IDLE_ZERO_SHARE} a probability")
# Cut-in redraw (5 Nov, scripts/redraw_cutin.py; off unless a folder's meta.json has ``cutin_redraw``): draws per
# turbine before it keeps its sampled cut-in (`redraw_cutin`).
CUTIN_REDRAW_DRAWS = 100
# Rotor containment (2 Nov; default 0 = the layouts of every set so far): real farms keep their hubs about D/2
# inside the lease (ProbabilisticFarmField/report/boundary_distance.json), while OOWL puts about a fifth of the
# turbines on the outline itself. WD_CONTAINMENT_SHARE: that share of the farm layouts is laid out in the farm's
# outline offset inward by WD_CONTAINMENT_OFFSET_D of its rotor diameter (`realise_layout`; a shapely negative
# buffer, of several parts the largest), the farm keeping its real outline as every model input. The offset is one
# value (default 0.5: D/2) or "low,high", then drawn uniform on that range per contained farm. Drawn per scene,
# layout and farm from its own random stream (`containment_offsets`).
CONTAINMENT_SHARE = float(os.environ.get("WD_CONTAINMENT_SHARE", "") or 0.0)
CONTAINMENT_D = tuple(float(v) for v in (os.environ.get("WD_CONTAINMENT_OFFSET_D", "") or "0.5").split(","))
CONTAINMENT_D = CONTAINMENT_D * 2 if len(CONTAINMENT_D) == 1 else CONTAINMENT_D  # (low, high) rotor diameters
if not 0.0 <= CONTAINMENT_SHARE <= 1.0 or len(CONTAINMENT_D) != 2 or not 0.0 < CONTAINMENT_D[0] <= CONTAINMENT_D[1]:
    raise SystemExit(f"WD_CONTAINMENT_SHARE={CONTAINMENT_SHARE} is a probability, WD_CONTAINMENT_OFFSET_D "
                     f"{CONTAINMENT_D} one positive value or 'low,high' with 0 < low <= high")
# meta.json's ``offset_d``: the value, or [low, high] for a range
_OFFSET_META = CONTAINMENT_D[0] if CONTAINMENT_D[0] == CONTAINMENT_D[1] else list(CONTAINMENT_D)
# Per scene (task json) and in total (meta.json ``containment_counts``): farm layouts drawn to be contained, laid
# out in the offset outline, of those offsets in several parts (largest kept), and fallbacks to the whole outline
# when the offset leaves nothing or no layout fits in it; ``family_changed``: contained layouts that fell back to
# another layout family (`realise_farm`'s order) in the offset outline.
CONTAINMENT_COUNTS = ("drawn", "applied", "largest_part", "fallback_vanished", "fallback_no_room", "family_changed")
# WD_LAYOUT_LAW (6 Nov; default "" = `layout_plan`'s generator mix, the layouts of every set so far): "realistic", the
# realistic layout law fitted to the real offshore farms (`wakedata.realistic_layout`, its parameters
# data/layout_law_realistic.json, report/layout_law.md "Realistic law") places every farm in place of its planned
# family (`realise_layout`) and narrows the scene sampler's spacing range to the law's (`configure_scenes`). It draws
# its own set-back, so not with WD_CONTAINMENT_SHARE or WD_LAYOUT_FAMILY. meta.json records the law and its parameters.
LAYOUT_LAW = os.environ.get("WD_LAYOUT_LAW", "")
if LAYOUT_LAW not in ("", "realistic"):
    raise SystemExit(f"WD_LAYOUT_LAW is '' (the generator mix) or 'realistic', got {LAYOUT_LAW!r}")
if LAYOUT_LAW and (CONTAINMENT_SHARE or LAYOUT_FAMILY):
    raise SystemExit("WD_LAYOUT_LAW=realistic draws its own set-back and layouts: no WD_CONTAINMENT_SHARE or "
                     "WD_LAYOUT_FAMILY with it")
# Scene extent (2 Nov; default "" = CorRESWakeSurrogate's `config.DOMAIN_UPSTREAM`, 100 km, the scenes of every set
# so far): WD_UPWIND_KM, km beyond the target's upwind edge in which the sampler places sources (`configure_scenes`).
_UPWIND_DEFAULT_KM = cws_config.DOMAIN_UPSTREAM / 1e3
UPWIND_KM = os.environ.get("WD_UPWIND_KM", "")
if UPWIND_KM and not float(UPWIND_KM) > 0.0:
    raise SystemExit(f"WD_UPWIND_KM is a positive distance in km, got {UPWIND_KM!r}")
# WD_FLOW_FOCUS (10 Nov; default "" = `sample_flow`'s flows, the rows of every set so far): "rare", each row's wind speed
# drawn where the stock sets are thin (`focus_flow`): one band per row, picked with FOCUS_SHARES, and one of the scene's
# neighbour turbines, picked uniform, whose free hub speed (the generator's log profile, `log_profile`) is drawn
# uniform in that band: near its cut-in (FOCUS_CUTIN_MS either side), near its cut-out (FOCUS_CUTOUT_MS either side, so
# rows cross the C_T step) or high wind (FOCUS_HIGH_MS). The band is cut to the hub speeds `config.WS_RANGE` at the
# reference height gives (the flows of every stock set), TI drawn by `sample_flow`'s law at that speed (a quantile
# uniform on `config.TI_QUANTILE_RANGE` of `flow.ti_range_at`). Its own random stream. Rows store the band and the
# farm slot as ``flow_focus_band`` / ``flow_focus_farm``, meta.json ``flow_focus``.
FLOW_FOCUS = os.environ.get("WD_FLOW_FOCUS", "")
if FLOW_FOCUS not in ("", "rare"):
    raise SystemExit(f"WD_FLOW_FOCUS is '' (sample_flow's flows) or 'rare', got {FLOW_FOCUS!r}")
# WD_FLOW_FOCUS_SHARE (19 Nov, the final data set, default 1: every scene, as fields_v26_stock_rare): with
# WD_FLOW_FOCUS, only that share of the scenes, drawn per scene from its own stream (`is_focus`), get the focused flows,
# the others `sample_flow`'s, with ``flow_focus_band`` and ``flow_focus_farm`` -1. Recorded in meta.json ``flow_focus``.
FLOW_FOCUS_SHARE = float(os.environ.get("WD_FLOW_FOCUS_SHARE", "") or 1.0)
if not 0.0 <= FLOW_FOCUS_SHARE <= 1.0 or (FLOW_FOCUS_SHARE < 1.0 and not FLOW_FOCUS):
    raise SystemExit(f"WD_FLOW_FOCUS_SHARE={FLOW_FOCUS_SHARE} is a probability, with WD_FLOW_FOCUS")
FOCUS_BANDS = ("cutin", "cutout", "high")  # ``flow_focus_band`` codes 0, 1, 2
FOCUS_SHARES = (1 / 3, 1 / 3, 1 / 3)
FOCUS_CUTIN_MS = 1.0  # m/s either side of the cut-in
FOCUS_CUTOUT_MS = 1.5  # m/s either side of the cut-out
FOCUS_HIGH_MS = (18.0, 30.0)  # m/s, hub speeds of the high-wind band
# WD_RECORD (2 Nov): "full" (the default for every new folder) also stores everything the labels were made from
# (`record_arrays`, meta.json ``record``): per turbine of every simulated layout PyWake's WS_eff over the free hub speed,
# applied C_T and power from the labelling solve, per scene the power and C_T tables PyWake got and a JSON record of
# every farm's turbine and layout (family planned and used, seed, containment offset and set-back), and gives PyWake
# the stored float32 positions, points and flow, so the parts alone rerun the labels (scripts/rerun_record.py).
# "labels": the parts of every set before 2 Nov exactly (no ``record`` in meta.json). "lean" (2 Nov, the default for
# every new folder; `wakedata.record`): full's record without the per-turbine C_T and power, the tables float32 without
# their speed grid (implied by the turbine records), and PyWake gets exactly those float32 tables.
RECORD = os.environ.get("WD_RECORD", "") or "lean"
if RECORD not in ("lean", "full", "labels"):
    raise SystemExit(f"WD_RECORD is 'lean' (default), 'full' or 'labels', got {RECORD!r}")
RECORD_META = {
    "mode": "full",
    "turbines": "turbine_speed_ratio (PyWake's WS_eff / WS at hub), turbine_ct (the C_T applied), turbine_power (W) "
                "per turbine, aligned with turbine_points (row by row, layout by layout), from the solve that made "
                "the labels; float32",
    "tables": "pywake_table_ws / _power (W) / _ct float64, flat: the PowerCtTabular tables PyWake got (linear), per "
              "scene of the part and farm slot from pywake_table_start, pywake_table_count (scenes x max_farms); "
              "row_pywake_table the (scene, slot 0) entry of each row",
    "scene_records": "uint8 JSON {scene_id: {turbines: [as_record() per farm slot], layouts: [[{planned, used, seed, "
                     "offset_d, setback_m[, kept_from_layout_0]} per farm] per simulated layout]}}",
    "inputs": "PyWake got the stored float32 turbine_points, points and flow (ws, TI; z0 and wd 270 as meta.json); "
              "D and hub from the turbine records",
}
RECORD_META_LEAN = lean_record.lean_meta(RECORD_META)
# The sampler options as meta.json records them (only those set, so earlier metas are unchanged).
SCENE_OPTIONS = {**({"gaps": GAPS} if GAPS else {}),
                 **({"touching_share": float(TOUCHING_SHARE)} if TOUCHING_SHARE else {}),
                 **({"corridor_m": [float(v) for v in CORRIDOR_M.split(",")]} if CORRIDOR_M else {}),
                 **({"cutin_range": list(CUTIN_RANGE)} if CUTIN_MAX or CUTIN_MIN else {}),
                 **({"idle_zero_share": IDLE_ZERO_SHARE} if IDLE_ZERO_SHARE else {}),
                 **({"containment": {"share": CONTAINMENT_SHARE, "offset_d": _OFFSET_META}} if CONTAINMENT_SHARE
                    else {}),
                 **({"upwind_km": float(UPWIND_KM)} if UPWIND_KM else {}),
                 **({"layout_law": LAYOUT_LAW, "layout_law_params": realistic_layout.load_params()} if LAYOUT_LAW
                    else {}),
                 **({"dense_share": float(DENSE_SHARE)} if DENSE_SHARE else {}),
                 **({"shape_guards": {"max_elongation": cws_config.MAX_FARM_ELONGATION,
                                      "adjacent_min_area_share": cws_config.ADJACENT_MIN_AREA_SHARE,
                                      "adjacent_spacing_d": [0.9 * cws_config.SPACING_D_RANGE[0],
                                                             1.1 * cws_config.SPACING_D_RANGE[1]],
                                      "checked": "single farms (also no less area than their rotor discs), zone "
                                                 "outlines before the cut, zone cells, farms cut beside another "
                                                 "(CorRESWakeSurrogate config.SHAPE_GUARDS)"}}
                    if SHAPE_GUARDS else {}),
                 **({"layout_families": LAYOUT_FAMILIES} if LAYOUT_FAMILIES else {}),
                 **({"rans_envelope": RANS_ENVELOPE} if RANS_ENVELOPE else {}),
                 **({"layout_source": LAYOUT_SOURCE} if LAYOUT_SOURCE else {})}
if not 0.0 <= SCENE_OPTIONS.get("touching_share", 0.0) <= 1.0 or len(SCENE_OPTIONS.get("corridor_m", [0, 1])) != 2:
    raise SystemExit(f"WD_TOUCHING_SHARE={TOUCHING_SHARE!r} must be a probability, WD_CORRIDOR_M={CORRIDOR_M!r} 'low,high'")
_TOUCHING_DEFAULT, _CORRIDOR_DEFAULT = cws_config.ADJACENT_TOUCHING_SHARE, cws_config.ADJACENT_CORRIDOR_RANGE
_SPACING_DEFAULT = cws_config.SPACING_D_RANGE
_ELONGATION_DEFAULT, _AREA_SHARE_DEFAULT = cws_config.MAX_FARM_ELONGATION, cws_config.ADJACENT_MIN_AREA_SHARE
_DIAMETER_DEFAULT, _HUB_GRID_DEFAULT = cws_config.TURBINE_DIAMETER_RANGE, cws_config.TURBINE_HUB_RATIO_GRID
_FARM_SIZE_DEFAULT = (cws_config.MAX_FARM_LENGTH, cws_config.MAX_FARM_ASPECT)
# box, corridors, target, blockage zone, near turbines[, outline band[, near rotors[, inside farms]]] (fields_pilot,
# fields_v1: 0.5, 0.25, 0.25); a later kind present gives the ones before it a 0 share (kind codes are fixed).
_BASE_SHARES = (0.375 - NEAR_SHARE - EDGE_SHARE - ROTOR_SHARE, 0.25, 0.25, 0.125)
if INSIDE_SHARE:  # WD_INSIDE_SHARE: taken from kinds 0-3 in proportion
    _BASE_SHARES = tuple(s * (sum(_BASE_SHARES) - INSIDE_SHARE) / sum(_BASE_SHARES) for s in _BASE_SHARES)
SHARES = (_BASE_SHARES + (NEAR_SHARE,) + ((EDGE_SHARE,) if EDGE_SHARE or ROTOR_SHARE or INSIDE_SHARE else ())
          + ((ROTOR_SHARE,) if ROTOR_SHARE or INSIDE_SHARE else ()) + ((INSIDE_SHARE,) if INSIDE_SHARE else ()))
NEAR_KIND, EDGE_KIND, ROTOR_KIND, INSIDE_KIND = 4, 5, 6, 7
NEAR_UPWIND_D, NEAR_DOWNWIND_D, NEAR_SIDE_D, NEAR_HEIGHT_D = 2.0, 10.0, 2.0, 1.0  # rotor diameters
# Near rotors (kind 6, `rotor_offsets`; rotor diameters D of the turbine drawn, about its hub, x along the wind).
# Shares of the regions: behind the rotor plane, in front of it, in a sphere around the hub.
ROTOR_REGIONS = (0.5, 0.25, 0.25)
ROTOR_BEHIND_D = (0.005, 2.0)  # distance behind the plane, log-uniform
# Behind: radius from the rotor axis up to max(ROTOR_RADIUS_D, ROTOR_RADIUS_GROWTH x distance behind), uniform in
# area (the disc edge and the cone edge crossing it), or for ROTOR_CONE_SHARE of them uniform in radius up to
# ROTOR_CONE_WIDTH x the distance behind (within that reach): PyWake's added-TI cone, half-width about the distance
# behind near the rotor, half of these inside it.
ROTOR_RADIUS_D, ROTOR_RADIUS_GROWTH = 0.7, 1.2
ROTOR_CONE_SHARE, ROTOR_CONE_WIDTH = 0.5, 2.0
ROTOR_FRONT_D = (0.005, 1.0)  # distance in front of the plane, log-uniform; radius uniform in area to ROTOR_RADIUS_D
ROTOR_SPHERE_D = (0.005, 1.0)  # distance from the hub, log-uniform; direction uniform on the sphere
# Candidates per wanted point and round: most land inside an outline (only turbines on an outline's edge have
# open sea next to their rotor; ~7 % of the turbines at 0.05 D behind in fields_v7_stock_edge).
ROTOR_OVERDRAW = 32
Z_MIN, Z_MAX = 20.0, 250.0  # m; the top rises to the highest rotor top in the scene
MAX_DRAWS = 200  # rounds of candidate points per kind before a scene is given up
ROTOR_META = {"share": ROTOR_SHARE, "kind": ROTOR_KIND, "regions_behind_front_sphere": list(ROTOR_REGIONS),
              "behind_d": list(ROTOR_BEHIND_D), "radius_d": ROTOR_RADIUS_D, "radius_growth": ROTOR_RADIUS_GROWTH,
              "cone_share": ROTOR_CONE_SHARE, "cone_width": ROTOR_CONE_WIDTH, "front_d": list(ROTOR_FRONT_D),
              "sphere_d": list(ROTOR_SPHERE_D), "overdraw": ROTOR_OVERDRAW,
              "placement": "a turbine of layout 0 uniformly per candidate, offsets in its rotor diameter about its hub "
                           "(rotor_offsets: log-uniform distances behind / in front of the rotor plane / from the hub; "
                           "behind, radius uniform in area to max(radius_d, radius_growth x behind) or for cone_share "
                           "uniform in radius to cone_width x behind; in front uniform in area to radius_d; sphere "
                           "direction uniform); kept outside every outline and with z in z_range"}


class SceneSkipped(RuntimeError):
    """A scene whose points cannot be placed (no room outside the neighbour outlines)."""


def is_validation(scene_id: int) -> bool:
    """Validation scenes by id alone, so the choice does not depend on how many are made."""
    return bool(np.random.default_rng([SEED, scene_id, 3]).random() < VAL_FRACTION)


def known_farms(scene_id: int, n_farms: int) -> np.ndarray:
    """``(n_farms,)`` bool: the neighbours whose layout is fixed (`KNOWN_SHARE`), by scene id alone."""
    if not KNOWN_SHARE:
        return np.zeros(n_farms, dtype=bool)
    rng = np.random.default_rng([SEED, scene_id, 13])
    share = rng.random() if KNOWN_SHARE == "uniform" else float(KNOWN_SHARE)
    return rng.random(n_farms) < share


def redraw_cutin(turbine, redraw: dict) -> tuple[object, int]:
    """*turbine* (CorRESWakeSurrogate's `InductionTurbineType`) with its cut-in drawn uniform on ``redraw["range"]``
    (meta.json ``cutin_redraw``) and the number of draws, 0 when it keeps its own. Its own stream, seeded by
    ``redraw["seed"]`` and the float64 bits of its other parameters (its record without name and cut-in), so the same
    turbine gets the same cut-in wherever it is rebuilt (`configure_scenes`, scripts/redraw_cutin.py). A draw the
    sampler would reject (`sample_turbine`: rated speed between cut-in and cut-out, C_T at most
    ``TURBINE_MAX_CT``, above 8 m/s at most ``TURBINE_MAX_CT_ABOVE_8MS``) is drawn again, at most ``redraw["draws"]``
    times, after which the turbine keeps its cut-in."""
    from dataclasses import replace

    from corres_wake_surrogate.turbines import _CURVE_WS

    record = turbine.as_record()
    key = np.array([record[k] for k in sorted(record) if k not in ("model", "name", "cutin_wind_speed")], dtype=np.float64)
    rng = np.random.default_rng([int(redraw["seed"]), *key.view(np.uint32).tolist()])
    low, high = (float(v) for v in redraw["range"])
    for draw in range(1, int(redraw["draws"]) + 1):
        candidate = replace(turbine, cutin_wind_speed=float(rng.uniform(low, high)))
        try:
            curve = candidate.ct_curve
        except ValueError:
            continue
        if curve.max() <= cws_config.TURBINE_MAX_CT and curve[_CURVE_WS >= 8.0].max() <= cws_config.TURBINE_MAX_CT_ABOVE_8MS:
            return candidate, draw
    return turbine, 0


_REDRAW: dict | None = None  # meta.json ``cutin_redraw`` of the folder being rebuilt (`configure_scenes`), None: off
_SAMPLER_DRAW = None  # CorRESWakeSurrogate's scene_sampler._draw_turbine, once `_draw_redrawn` replaces it


def _draw_redrawn(rng, turbine_choices):
    """The sampler's turbine draw, then with `_REDRAW` set a sampled turbine's cut-in redrawn (`redraw_cutin`)."""
    from corres_wake_surrogate.turbines import InductionTurbineType

    turbine = _SAMPLER_DRAW(rng, turbine_choices)
    if _REDRAW and isinstance(turbine, InductionTurbineType):
        return redraw_cutin(turbine, _REDRAW)[0]
    return turbine


def configure_scenes(meta: dict) -> None:
    """Set CorRESWakeSurrogate's sampler options of a folder written here or by generate_scene_labels, from
    its meta.json (or `SCENE_OPTIONS`): ``gaps``, ``touching_share``, ``corridor_m``, ``layout_recipes``,
    ``cutin_range``, ``idle_zero_share``, ``upwind_km`` (`config.DOMAIN_UPSTREAM`), and this module's ``containment``
    (`realise_layout`) and ``cutin_redraw`` (`redraw_cutin`: the sampler's turbine draw is wrapped the first time a
    meta has it, and passes the turbines through unchanged for a meta without it), ``layout_law`` with
    ``layout_law_params`` (`realise_layout` and `config.SPACING_D_RANGE`), ``dense_share`` (`dense_scene`),
    ``shape_guards`` (`config.SHAPE_GUARDS`, `MAX_FARM_ELONGATION`, `ADJACENT_MIN_AREA_SHARE`),
    ``layout_families`` (`random_families`) and ``rans_envelope`` (`config.TURBINE_DIAMETER_RANGE`,
    `TURBINE_HUB_RATIO_GRID`, `MAX_FARM_LENGTH`, `MAX_FARM_ASPECT`; this module's `_ENVELOPE`).

    `sample_scene` and `layout_plan` then rebuild its scenes. With ``dense_share`` call `dense_scene` with the
    scene's id before each `sample_scene` (`realise` and `boundaries` do). Options a meta lacks (every folder
    before 22 Oct lacks all) take the sampler's defaults. Applied at import from the WD_* options. A script
    rebuilding another folder's scenes calls it with that folder's meta.json.
    """
    global _CONTAINMENT, _REDRAW, _SAMPLER_DRAW, _LAYOUT_PARAMS, _DENSE, _RANDOM_FAMILIES, _ENVELOPE, _LAYOUT_SOURCE
    cws_config.ADJACENT_PROBABILITY = float(meta.get("gaps", 0.0))
    cws_config.ADJACENT_TOUCHING_SHARE = float(meta.get("touching_share", _TOUCHING_DEFAULT))
    cws_config.ADJACENT_CORRIDOR_RANGE = tuple(float(v) for v in meta.get("corridor_m", _CORRIDOR_DEFAULT))
    cws_config.LAYOUT_RECIPES = bool(meta.get("layout_recipes", False))
    cws_config.TURBINE_CUTIN_RANGE = tuple(float(v) for v in meta.get("cutin_range", _CUTIN_DEFAULT))
    cws_config.TURBINE_CT_IDLE_ZERO_SHARE = float(meta.get("idle_zero_share", 0.0))
    cws_config.DOMAIN_UPSTREAM = float(meta.get("upwind_km", _UPWIND_DEFAULT_KM)) * 1e3
    containment = meta.get("containment", {})
    offset = containment.get("offset_d", 0.5)  # a value or [low, high]
    _CONTAINMENT = (float(containment.get("share", 0.0)), *(float(v) for v in np.broadcast_to(offset, 2)))
    _REDRAW = meta.get("cutin_redraw")
    _LAYOUT_PARAMS = meta.get("layout_law_params") if meta.get("layout_law") == "realistic" else None
    cws_config.SPACING_D_RANGE = tuple(_LAYOUT_PARAMS["spacing_d_range"]) if _LAYOUT_PARAMS else _SPACING_DEFAULT
    _DENSE = (float(meta["dense_share"]), float(meta.get("gaps", 0.0))) if "dense_share" in meta else None
    guards = meta.get("shape_guards")
    cws_config.SHAPE_GUARDS = bool(guards)
    cws_config.MAX_FARM_ELONGATION = float(guards["max_elongation"]) if guards else _ELONGATION_DEFAULT
    cws_config.ADJACENT_MIN_AREA_SHARE = float(guards["adjacent_min_area_share"]) if guards else _AREA_SHARE_DEFAULT
    _RANDOM_FAMILIES = meta.get("layout_families") == "random"
    _ENVELOPE = meta.get("rans_envelope")
    _LAYOUT_SOURCE = meta.get("layout_source")
    if _ENVELOPE:
        cws_config.TURBINE_DIAMETER_RANGE = tuple(float(v) for v in _ENVELOPE["diameter_m"])
        cws_config.TURBINE_HUB_RATIO_GRID = tuple(float(v) for v in _ENVELOPE["hub_ratio_grid"])
        cws_config.MAX_FARM_LENGTH = float(_ENVELOPE["max_farm_length_m"])
        cws_config.MAX_FARM_ASPECT = float(_ENVELOPE["max_farm_aspect"])
    else:
        cws_config.TURBINE_DIAMETER_RANGE, cws_config.TURBINE_HUB_RATIO_GRID = _DIAMETER_DEFAULT, _HUB_GRID_DEFAULT
        cws_config.MAX_FARM_LENGTH, cws_config.MAX_FARM_ASPECT = _FARM_SIZE_DEFAULT
    if _REDRAW and _SAMPLER_DRAW is None:
        from corres_wake_surrogate import scene_sampler

        _SAMPLER_DRAW, scene_sampler._draw_turbine = scene_sampler._draw_turbine, _draw_redrawn


_CONTAINMENT = (0.0, *CONTAINMENT_D)  # (share, low, high offset in rotor diameters), set by `configure_scenes`
_LAYOUT_PARAMS = None  # the realistic law's parameters (WD_LAYOUT_LAW), set by `configure_scenes`
_DENSE = None  # (share of dense scenes, WD_GAPS) with WD_DENSE_SHARE, set by `configure_scenes`
_RANDOM_FAMILIES = False  # WD_LAYOUT_FAMILIES=random, set by `configure_scenes`
_ENVELOPE = None  # WD_RANS_ENVELOPE's `RANS_ENVELOPE`, set by `configure_scenes`
_LAYOUT_SOURCE = None  # WD_LAYOUT_SOURCE's folder, set by `configure_scenes`
configure_scenes(SCENE_OPTIONS)


def is_dense(scene_id: int) -> bool | None:
    """With WD_DENSE_SHARE (`_DENSE`) whether scene *scene_id* gets the dense options, drawn from its own stream.
    None without the option."""
    if _DENSE is None:
        return None
    return bool(np.random.default_rng([SEED, scene_id, 31]).random() < _DENSE[0])


def dense_scene(scene_id: int) -> bool | None:
    """`is_dense`, with the sampler set so (`config.ADJACENT_PROBABILITY` WD_GAPS or 0). Nothing is set without
    WD_DENSE_SHARE."""
    dense = is_dense(scene_id)
    if dense is not None:
        cws_config.ADJACENT_PROBABILITY = _DENSE[1] if dense else 0.0
    return dense


def random_families(scene_id: int, seeds: list[list[int]]) -> list[list[str]]:
    """WD_LAYOUT_FAMILIES=random: per layout ``j`` and farm (`layout_plan`'s *seeds*, the target first) a family
    uniform on `config.GENERATION_LAYOUT_FAMILIES` from the stream ``[SEED, scene_id, 37, j]``, with the modifiers
    `layout_variant` draws from the farm's seed, as `layout_plan`. Layout ``j`` is the same for any number of
    layouts."""
    from corres_wake_surrogate.oowl_adapter import layout_variant

    choices = cws_config.GENERATION_LAYOUT_FAMILIES
    families = []
    for j, row in enumerate(seeds):
        picks = np.random.default_rng([SEED, scene_id, 37, j]).integers(len(choices), size=len(row))
        families.append([layout_variant(choices[p], s) for p, s in zip(picks, row)])
    return families


def containment_offsets(scene_id: int, layout: int, n_farms: int) -> np.ndarray:
    """``(n_farms,)`` the offset (rotor diameters) the farms of layout *layout* of scene *scene_id* are laid out
    inside their outline by, 0 for the farms not contained (`CONTAINMENT_SHARE`). Their own random stream (no draw
    with the option off): first which farms, then with a range of offsets (`CONTAINMENT_D`) each farm's offset
    uniform on it, so layout ``j`` is the same for any number of layouts."""
    share, low, high = _CONTAINMENT
    if not share:
        return np.zeros(n_farms)
    rng = np.random.default_rng([SEED, scene_id, 23, layout])
    picked = rng.random(n_farms) < share
    return np.where(picked, rng.uniform(low, high, n_farms) if high > low else low, 0.0)


def realise_layout(spec, offset_d: float, counts: dict, min_spacing: float | None = None):
    """`realise_farm` of *spec*; with *offset_d* > 0 (`containment_offsets`) its turbines placed in its outline
    offset inward by that many of its rotor diameters (`MacroFarmSpec.setback`), falling back to the whole outline
    when the offset leaves nothing or no layout fits in it. *counts* (`CONTAINMENT_COUNTS`) is updated. With the
    realistic law (WD_LAYOUT_LAW) the law places the farm (`realistic_layout.realise`, no containment)."""
    from dataclasses import replace

    from corres_wake_surrogate.oowl_adapter import FarmGenerationError, realise_farm, setback_polygon

    if _LAYOUT_PARAMS is not None:
        return realistic_layout.realise(spec, _LAYOUT_PARAMS, min_spacing)
    if not offset_d:
        return realise_farm(spec, min_spacing)
    counts["drawn"] += 1
    distance = float(offset_d) * spec.diameter
    inner, parts = setback_polygon(spec.boundary().geometry, distance)
    if inner is None:
        counts["fallback_vanished"] += 1
        return realise_farm(spec, min_spacing)
    try:
        farm = realise_farm(replace(spec, setback=distance), min_spacing)
    except FarmGenerationError:
        counts["fallback_no_room"] += 1
        return realise_farm(spec, min_spacing)
    counts["applied"] += 1
    counts["largest_part"] += int(parts > 1)
    counts["family_changed"] += int(farm.spec.layout_family != spec.layout_family)
    return farm


def oowl_record() -> dict:
    """The OOWL that made the layouts: its path, `oowl_source_hash` and version (meta.json ``oowl``)."""
    import oowl
    from corres_wake_surrogate.oowl_adapter import oowl_source_hash

    return {"path": str(Path(oowl.__file__).resolve().parents[1]), "source_hash": oowl_source_hash(),
            "version": oowl.__version__}


def turbine_values(turbine) -> np.ndarray:
    """`farms.TURBINE_KEYS` values of a CorRES turbine."""
    record = turbine.as_record()
    rated = float(turbine.rated_wind_speed)
    area = np.pi * turbine.diameter ** 2 / 4.0
    return np.array([turbine.diameter, turbine.hub_height, record["ct_optimal"], record.get("ct_idle", 0.0),
                     record["cutin_wind_speed"], record["cutout_wind_speed"], rated,
                     record["rated_power"] / (0.5 * AIR_DENSITY * area * rated ** 3)])


def log_profile(ws: float, z: np.ndarray) -> np.ndarray:
    return ws * np.log(np.asarray(z) / Z0) / np.log(REFERENCE_HEIGHT / Z0)


def envelope_ti(ws: np.ndarray, ti: np.ndarray) -> np.ndarray:
    """WD_RANS_ENVELOPE: TI drawn as a quantile q of `flow.ti_range_at` at *ws* (`sample_flow`, `focus_flow`) moved to
    the same quantile of that band cut to the envelope's ``ti_range``, so the flows stay on their streams."""
    from corres_wake_surrogate.flow import ti_range_at

    low, high = ti_range_at(np.asarray(ws, dtype=float))
    quantile = np.clip((np.asarray(ti, dtype=float) - low) / (high - low), 0.0, 1.0)
    low_cut, high_cut = (np.clip(v, *_ENVELOPE["ti_range"]) for v in (low, high))
    return low_cut + quantile * (high_cut - low_cut)


def is_focus(scene_id: int) -> bool:
    """With WD_FLOW_FOCUS whether scene *scene_id* gets the focused flows (`focus_flow`): every scene with
    `FLOW_FOCUS_SHARE` 1 (no draw), else drawn from the stream ``[SEED, scene_id, 43]``."""
    if FLOW_FOCUS_SHARE >= 1.0:
        return True
    return bool(np.random.default_rng([SEED, scene_id, 43]).random() < FLOW_FOCUS_SHARE)


def focus_flow(scene_id: int, turbines) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """WD_FLOW_FOCUS=rare: ``(ws at the reference height, TI, band, farm slot)`` (`CONDITIONS`,) of scene *scene_id*
    with neighbour *turbines*: per row a band of `FOCUS_BANDS` (`FOCUS_SHARES`) and a farm (uniform), its free hub
    speed uniform in the band cut to what `config.WS_RANGE` allows, TI by `sample_flow`'s law at the speed."""
    from corres_wake_surrogate.flow import ti_range_at

    rng = np.random.default_rng([SEED, scene_id, 29])
    band = rng.choice(len(FOCUS_BANDS), size=CONDITIONS, p=FOCUS_SHARES)
    farm = rng.integers(len(turbines), size=CONDITIONS)
    ws = np.empty(CONDITIONS)
    for c in range(CONDITIONS):
        values = turbine_values(turbines[farm[c]])
        hub, cutin, cutout = values[1], values[4], values[5]
        low, high = ((cutin - FOCUS_CUTIN_MS, cutin + FOCUS_CUTIN_MS),
                     (cutout - FOCUS_CUTOUT_MS, cutout + FOCUS_CUTOUT_MS), FOCUS_HIGH_MS)[band[c]]
        low, high = np.clip([low, high], *log_profile(np.asarray(cws_config.WS_RANGE, dtype=float), hub))
        ws[c] = rng.uniform(low, high) / log_profile(1.0, hub)
    ti_low, ti_high = ti_range_at(ws)
    ti = ti_low + rng.uniform(*cws_config.TI_QUANTILE_RANGE, size=CONDITIONS) * (ti_high - ti_low)
    return ws, ti, band.astype(np.int8), farm.astype(np.int8)


def rotor_offsets(rng: np.random.Generator, k: int) -> np.ndarray:
    """``(k, 3)`` offsets from a hub in its rotor diameters (along the wind, across it, up) for the near-rotor
    kind: a region per offset by `ROTOR_REGIONS`; behind the rotor plane (log-uniform `ROTOR_BEHIND_D`, radius
    from the axis uniform in area up to max(`ROTOR_RADIUS_D`, `ROTOR_RADIUS_GROWTH` x the distance behind), or
    for `ROTOR_CONE_SHARE` of them uniform in radius up to `ROTOR_CONE_WIDTH` x the distance behind within that
    reach), in front of it (log-uniform `ROTOR_FRONT_D`, radius uniform in area up to `ROTOR_RADIUS_D`) or in a
    sphere about the hub (log-uniform `ROTOR_SPHERE_D`, direction uniform); azimuth uniform about the axis."""
    def log_uniform(span: tuple) -> np.ndarray:
        return span[0] * (span[1] / span[0]) ** rng.random(k)

    region = rng.choice(len(ROTOR_REGIONS), k, p=ROTOR_REGIONS)
    behind, front, distance = log_uniform(ROTOR_BEHIND_D), log_uniform(ROTOR_FRONT_D), log_uniform(ROTOR_SPHERE_D)
    reach = np.maximum(ROTOR_RADIUS_D, ROTOR_RADIUS_GROWTH * behind)
    cone, u = rng.random(k) < ROTOR_CONE_SHARE, rng.random(k)
    cos_polar = rng.uniform(-1.0, 1.0, k)
    azimuth = rng.uniform(0.0, 2.0 * np.pi, k)
    along = np.select([region == 0, region == 1], [behind, -front], distance * cos_polar)
    radius = np.select([region == 0, region == 1],
                       [np.where(cone, np.minimum(ROTOR_CONE_WIDTH * behind, reach) * u, reach * np.sqrt(u)),
                        ROTOR_RADIUS_D * np.sqrt(u)], distance * np.sqrt(1.0 - cos_polar ** 2))
    return np.column_stack([along, radius * np.cos(azimuth), radius * np.sin(azimuth)])


def _points(rng: np.random.Generator, n: int, box: tuple, neighbours, rings: list[np.ndarray], target,
            z_max: float, turbines: tuple | None = None, inside=None) -> tuple[np.ndarray, np.ndarray]:
    """``(points (n, 3), kind (n,))`` outside every neighbour outline (`SHARES` of the kinds), except the inside kind
    (inside one) and with WD_NEAR_INSIDE the near kinds (anywhere); *turbines* ``(xy (T, 2), diameter (T,), hub (T,))``
    of layout 0 for the near and near-rotor kinds. *inside* (default None: every point as always): a shapely geometry
    the points must also lie in (rans_v3_fields.py: the RANS grid)."""
    import shapely

    x0, x1, y0, y1 = box
    counts = [int(round(s * n)) for s in SHARES[:NEAR_KIND]]
    extra = [int(round(s * n)) for s in SHARES[NEAR_KIND + 1:]]  # outline band, near rotors, inside farms
    counts += [n - sum(counts) - sum(extra)] + extra  # the near kind takes the rounding, as before the band
    reach = target.buffer(TARGET_REACH)
    tx0, ty0, tx1, ty1 = reach.bounds
    if EDGE_SHARE:  # each neighbour's outline grown by the band; drawn in its bounding box
        grown = np.array([shapely.Polygon(r).buffer(EDGE_BAND_M) for r in rings])
        shapely.prepare(grown)
        bounds = shapely.bounds(grown)
        weight = (bounds[:, 2] - bounds[:, 0]) * (bounds[:, 3] - bounds[:, 1])

    def candidates(kind: int, m: int) -> np.ndarray:
        """``(m', 3)``: x, y and a height (NaN: drawn with all heights below)."""
        if kind == NEAR_KIND:
            xy_t, diameter, hub = turbines
            which = rng.integers(0, len(xy_t), m)
            d = diameter[which]
            along = -NEAR_UPWIND_D + (NEAR_UPWIND_D + NEAR_DOWNWIND_D) * rng.random(m) ** 2  # denser near the rotor
            xy = xy_t[which] + np.column_stack([along * d, rng.uniform(-NEAR_SIDE_D, NEAR_SIDE_D, m) * d])
            z = hub[which] + rng.uniform(-NEAR_HEIGHT_D, NEAR_HEIGHT_D, m) * d
            if NEAR_HEIGHT == "reject":  # redrawn by the next round, as the rotor kind
                return np.column_stack([xy, z])[(z >= Z_MIN) & (z <= z_max)]
            return np.column_stack([xy, np.clip(z, Z_MIN, z_max)])
        if kind == INSIDE_KIND:  # uniform in the union's bounding box, kept inside it below
            ux0, uy0, ux1, uy1 = neighbours.bounds
            return np.column_stack([rng.uniform(ux0, ux1, m), rng.uniform(uy0, uy1, m), np.full(m, np.nan)])
        if kind == ROTOR_KIND:  # `ROTOR_OVERDRAW` per point: most fall inside an outline; heights in [Z_MIN, z_max]
            xy_t, diameter, hub = turbines
            k = ROTOR_OVERDRAW * m
            which = rng.integers(0, len(xy_t), k)
            xyz = np.column_stack([xy_t[which], hub[which]]) + rotor_offsets(rng, k) * diameter[which, None]
            return xyz[(xyz[:, 2] >= Z_MIN) & (xyz[:, 2] <= z_max)]
        if kind == EDGE_KIND:
            # A grown outline chosen by its box's area and a point uniform in that box, kept inside
            # the grown outline and then with probability 1 / (grown outlines holding it): uniform
            # over their union; the points inside an outline go with every kind's below.
            which = rng.choice(len(grown), m, p=weight / weight.sum())
            xy = bounds[which, :2] + rng.random((m, 2)) * (bounds[which, 2:] - bounds[which, :2])
            cover = sum(shapely.contains_xy(g, xy[:, 0], xy[:, 1]).astype(int) for g in grown)
            keep = shapely.contains_xy(grown[which], xy[:, 0], xy[:, 1]) & (rng.random(m) * cover < 1.0)
            return np.column_stack([xy[keep], np.full(int(keep.sum()), np.nan)])
        xy = plain(kind, m)  # the target kind keeps only points inside its reach: fewer than m
        return np.column_stack([xy, np.full(len(xy), np.nan)])

    def plain(kind: int, m: int) -> np.ndarray:
        if kind == 0:
            return np.column_stack([rng.uniform(x0, x1, m), rng.uniform(y0, y1, m)])
        if kind == 1:
            which = rng.integers(0, len(rings), m)
            start = np.array([r[:, 0].max() for r in rings])[which]
            low = np.array([r[:, 1].min() for r in rings])[which] - CORRIDOR_MARGIN
            high = np.array([r[:, 1].max() for r in rings])[which] + CORRIDOR_MARGIN
            return np.column_stack([start + rng.random(m) * (x1 - start), low + rng.random(m) * (high - low)])
        if kind == 3:
            which = rng.integers(0, len(rings), m)
            front = np.array([r[:, 0].min() for r in rings])[which]
            low = np.array([r[:, 1].min() for r in rings])[which]
            high = np.array([r[:, 1].max() for r in rings])[which]
            return np.column_stack([front - rng.random(m) * BLOCKAGE_REACH, low + rng.random(m) * (high - low)])
        xy = np.column_stack([rng.uniform(tx0, tx1, m), rng.uniform(ty0, ty1, m)])
        return xy[shapely.contains_xy(reach, xy[:, 0], xy[:, 1])]

    chosen = []
    for kind, m in enumerate(counts):
        found = np.empty((0, 3))
        for _ in range(MAX_DRAWS):
            if len(found) >= m:
                break
            xy = candidates(kind, 2 * m)
            within = shapely.contains_xy(neighbours, xy[:, 0], xy[:, 1])
            if kind == INSIDE_KIND:
                keep = within
            elif NEAR_INSIDE and kind in (NEAR_KIND, ROTOR_KIND):
                keep = np.ones(len(xy), dtype=bool)
            else:
                keep = ~within
            if inside is not None:
                keep &= shapely.contains_xy(inside, xy[:, 0], xy[:, 1])
            found = np.vstack([found, xy[keep]])
        if len(found) < m:
            raise SceneSkipped(f"no room for kind {kind} points: {len(found)} of {m} in {MAX_DRAWS} draws")
        chosen.append(found[:m])
    found = np.vstack(chosen)
    z = rng.uniform(Z_MIN, z_max, n)
    z = np.where(np.isnan(found[:, 2]), z, found[:, 2])  # near points keep their rotor-height draw
    return np.column_stack([found[:, :2], z]), np.repeat(np.arange(len(SHARES), dtype=np.int8), counts)


class SceneTimeout(BaseException):
    """Raised by the alarm; a BaseException, so a library's ``except Exception`` cannot swallow it."""


def _timeout(signum, frame) -> None:
    raise SceneTimeout(f"timeout after {SCENE_TIMEOUT} s")


def _scene(scene_id: int) -> dict:
    """`_build` with a time limit; a skipped scene's status says why and where it was. Any other error is
    the scene's status too ("error: ..."), as generate_scene_labels logs it, so one scene cannot end the task."""
    import signal
    import traceback

    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(SCENE_TIMEOUT)
    try:
        return _build(scene_id)
    except (SceneSkipped, SceneTimeout) as exc:
        where = " <- ".join(f"{Path(f.filename).name}:{f.lineno} {f.name}"
                            for f in reversed(traceback.extract_tb(exc.__traceback__)[-5:]))
        return {"scene_id": scene_id, "status": f"skipped: {exc} (in {where})"}
    except Exception as exc:
        where = " <- ".join(f"{Path(f.filename).name}:{f.lineno} {f.name}"
                            for f in reversed(traceback.extract_tb(exc.__traceback__)[-5:]))
        return {"scene_id": scene_id, "status": f"error: {type(exc).__name__}: {exc} (in {where})"}
    finally:
        signal.alarm(0)


def wind_frame(spec):
    """The scene's wind frame: world (m) to x along the wind, y across, origin at the
    target farm's centroid."""
    from corres_wake_surrogate.geometry import wind_basis

    e_down, e_cross = wind_basis(float(spec.flow.wd))
    origin = np.asarray(spec.target.boundary().geometry.centroid.coords[0])
    return lambda xy: np.column_stack([(np.asarray(xy) - origin) @ e_down, (np.asarray(xy) - origin) @ e_cross])


def boundaries(scene_id: int) -> list[np.ndarray] | None:
    """The neighbours' true boundaries (wind frame, m, open rings) of scene *scene_id*, from
    the scene description alone (no layouts placed: ~1.4 s), or None if it has no neighbours
    or cannot be sampled. The same rings as `realise` (checked identical, 13 Oct)."""
    from corres_wake_surrogate.scene_sampler import SceneSamplingError, sample_scene

    cws_config.N_TURBINES_DISTRIBUTION = N_DISTRIBUTION
    dense_scene(scene_id)  # WD_DENSE_SHARE: this scene's sampler options
    try:
        spec = sample_scene(scene_id, SEED, turbine_choices=TURBINE_CHOICES)
    except SceneSamplingError:
        return None
    frame = wind_frame(spec)
    return [frame(np.asarray(s.boundary().geometry.exterior.coords)[:-1]) for s in spec.sources] or None


def realise(scene_id: int, n_layouts: int) -> dict:
    """Scene *scene_id* with *n_layouts* realised neighbour layouts, in the wind frame, or
    ``{"scene_id", "status"}`` when it cannot be built. Layout ``j`` is the same for any
    *n_layouts* > ``j`` (`layout_plan`)."""
    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from corres_wake_surrogate.oowl_adapter import FarmGenerationError
    from corres_wake_surrogate.scene import layout_plan
    from corres_wake_surrogate.scene_sampler import SceneSamplingError, sample_scene

    cws_config.N_TURBINES_DISTRIBUTION = N_DISTRIBUTION  # read by the sampler
    dense_scene(scene_id)  # WD_DENSE_SHARE: this scene's sampler options
    try:
        spec = sample_scene(scene_id, SEED, turbine_choices=TURBINE_CHOICES)
    except (SceneSamplingError, FarmGenerationError) as exc:  # OOWL can fail while sizing a farm (fields_v5)
        return {"scene_id": scene_id, "status": f"sampling failed: {exc}"}
    if not spec.sources:
        return {"scene_id": scene_id, "status": "no neighbours"}
    families, seeds = layout_plan(1 + len(spec.sources), SEED + scene_id, n_layouts)
    if _RANDOM_FAMILIES:
        families = random_families(scene_id, seeds)
    if LAYOUT_FAMILY:
        families = [[LAYOUT_FAMILY] * len(row) for row in families]
    known = known_farms(scene_id, len(spec.sources))
    counts = dict.fromkeys(CONTAINMENT_COUNTS, 0)
    try:
        layouts, records = [], []
        for j in range(n_layouts):  # a known farm keeps layout 0's draw (`KNOWN_SHARE`)
            offsets = containment_offsets(scene_id, j, len(spec.sources))
            layouts.append([layouts[0][i] if j and known[i] else
                            realise_layout(s.with_layout(families[j][1 + i], seeds[j][1 + i]), offsets[i], counts)
                            for i, s in enumerate(spec.sources)])
            # Per farm what placed it (`record_arrays`): a known farm's is layout 0's.
            records.append([{**records[0][i], "kept_from_layout_0": True} if j and known[i] else
                            {"planned": families[j][1 + i], "used": f.spec.layout_family, "seed": int(seeds[j][1 + i]),
                             "offset_d": float(offsets[i]), "setback_m": float(f.spec.setback or 0.0)}
                            for i, f in enumerate(layouts[j])])
    except FarmGenerationError as exc:
        return {"scene_id": scene_id, "status": f"layout failed: {exc}"}
    if any(f.polygon.geom_type != "Polygon" for f in layouts[0]):  # WD_GAPS: a keeper's whole outline in parts
        return {"scene_id": scene_id, "status": "layout failed: a neighbour outline in several parts"}
    if _ENVELOPE and max(sum(f.n_turbines for f in layout) for layout in layouts) > _ENVELOPE["max_turbines"]:
        return {"scene_id": scene_id, "status": f"envelope: more than {_ENVELOPE['max_turbines']} neighbour turbines"}

    frame = wind_frame(spec)
    target_world = spec.target.boundary().geometry
    rings = [frame(np.asarray(f.polygon.exterior.coords)) for f in layouts[0]]  # boundaries: layout-independent
    positions = [np.vstack([frame(f.positions) for f in layout]) for layout in layouts]
    if _LAYOUT_SOURCE:  # WD_LAYOUT_SOURCE: the hand-over's positions and outlines (`LAYOUT_SOURCE`)
        path = Path(_LAYOUT_SOURCE) / f"scene_{scene_id}" / "scene.json"
        if not path.exists():
            return {"scene_id": scene_id, "status": "layout source: no hand-over scene"}
        farms = json.loads(path.read_text())["neighbours"]
        if n_layouts != 1 or [n["n_turbines"] for n in farms] != [f.n_turbines for f in layouts[0]]:
            return {"scene_id": scene_id, "status": "layout source: farms or layouts differ from the hand-over's"}
        positions = [np.vstack([np.asarray(n["positions"], dtype=float) for n in farms])]
        rings = [np.asarray(n["outline"], dtype=float) for n in farms]
    outlines = [Polygon(r) for r in rings]
    neighbours = unary_union(outlines)
    shapely.prepare(neighbours)
    turbines, target_turbine = tuple(s.turbine for s in spec.sources), spec.target.turbine
    if CURVE_SAMPLES:  # each turbine type known to PyWake at its own sampled speeds only
        rng = np.random.default_rng([SEED, scene_id, 17])
        closures = np.random.default_rng([SEED, scene_id, 19]) if CT_CLOSURE else None
        modes = np.random.default_rng([SEED, scene_id, 41]) if CURVE_SAMPLES == 4 else None
        *turbines, target_turbine = sample_curves((*turbines, target_turbine), rng, CURVE_SAMPLES, COARSE_KNOTS,
                                                  COARSE_RANGE, CUTOUT_MARGIN, closures, CT_CLOSURE_SHARE, modes,
                                                  CURVE_MODE2_SHARE)
        turbines = tuple(turbines)
    return {"status": "ok", "spec": spec, "frame": frame, "rings": rings, "outlines": outlines,
            "neighbours": neighbours, "target": Polygon(frame(np.asarray(target_world.exterior.coords))),
            "turbines": turbines, "target_turbine": target_turbine,
            # Per layout: turbine positions (wind frame) and the farm index of each turbine.
            "positions": positions,
            "types": [np.concatenate([np.full(f.n_turbines, i) for i, f in enumerate(layout)]) for layout in layouts],
            "n_turbines": int(sum(f.n_turbines for f in layouts[0])), "known": known, "layout_records": records,
            **({"containment": counts} if _CONTAINMENT[0] else {})}


def _build(scene_id: int) -> dict:
    """Every row of one scene, or ``{"scene_id", "status"}`` when it is skipped."""
    from corres_wake_surrogate.flow import sample_flow

    began = time.perf_counter()
    validation = is_validation(scene_id)
    n_layouts = VAL_LAYOUTS if validation else 1
    scene = realise(scene_id, n_layouts)
    dense = {"dense": is_dense(scene_id)} if _DENSE is not None else {}  # WD_DENSE_SHARE: task json and rows
    if scene["status"] != "ok":
        return {**scene, **dense}
    sampled = time.perf_counter()
    spec, rings, outlines, target, turbines = (scene[k] for k in ("spec", "rings", "outlines", "target", "turbines"))
    target_turbine = scene["target_turbine"]
    wd = float(spec.flow.wd)

    farm = np.zeros((MAX_FARMS, len(farms.COLUMNS)))
    centroid = np.zeros((MAX_FARMS, 2))
    outline = np.zeros((MAX_FARMS, farms.K, 2))
    for i, (s, polygon) in enumerate(zip(spec.sources, outlines)):
        farm[i], centroid[i], outline[i] = farms.describe_outline(polygon, s.n_turbines, turbine_values(turbines[i]))
    target_farm, target_centroid, target_outline = farms.describe_outline(
        target, spec.target.n_turbines, turbine_values(target_turbine))

    every = np.vstack([np.asarray(target.exterior.coords)] + rings)
    box = (every[:, 0].min() - BOX_MARGIN, every[:, 0].max() + BOX_DOWNWIND,
           every[:, 1].min() - BOX_MARGIN, every[:, 1].max() + BOX_MARGIN)
    z_max = max(Z_MAX, max(t.hub_height + t.diameter / 2 for t in (*turbines, target_turbine)))

    near = None
    if NEAR_SHARE or ROTOR_SHARE:
        kinds = np.asarray(scene["types"][0])
        near = (np.asarray(scene["positions"][0]), np.array([turbines[k].diameter for k in kinds]),
                np.array([turbines[k].hub_height for k in kinds]))
    if FLOW_FOCUS and is_focus(scene_id):  # the rows' flows where the stock sets are thin (`focus_flow`)
        ws, ti, focus_band, focus_farm = focus_flow(scene_id, turbines)
    else:
        rng = np.random.default_rng([SEED, scene_id, 7])
        ws, _, ti = sample_flow(rng, CONDITIONS, wd=wd)
        focus_band = focus_farm = np.full(CONDITIONS, -1, dtype=np.int8)  # WD_FLOW_FOCUS_SHARE: not focused
    if _ENVELOPE:  # WD_RANS_ENVELOPE: each flow's TI quantile kept, the band cut to the envelope (`envelope_ti`)
        ti = envelope_ti(ws, ti)
    # WD_RECORD=full / lean: PyWake gets the stored float32 values of the positions, points and flow (and lean: the
    # float32 tables, `pywake_turbines`), so the stored arrays alone reproduce the labels (`record_arrays`,
    # scripts/rerun_record.py).
    stored = (lambda a: np.asarray(a, dtype=np.float32).astype(float)) if RECORD != "labels" else np.asarray  # noqa: E731
    positions = [stored(p) for p in scene["positions"]]
    solved = pywake_turbines(turbines)
    teacher = _teacher()
    unconverged = teacher.n_unconverged
    rows = []
    for c in range(CONDITIONS):
        points, kind = _points(np.random.default_rng([SEED, scene_id, 11, c]), POINTS, box, scene["neighbours"],
                               rings, target, z_max, near)
        points, ws_c, ti_c = stored(points), float(stored(ws[c])), float(stored(ti[c]))
        inside_farm = None
        if INSIDE_FLAG:  # the farm slot whose outline holds each point, -1 outside every outline
            import shapely

            inside_farm = np.full(len(points), -1, dtype=np.int8)
            for i, polygon in enumerate(outlines):
                inside_farm[(inside_farm < 0) & shapely.contains_xy(polygon, points[:, 0], points[:, 1])] = i
        u_free = log_profile(ws_c, points[:, 2])
        u = np.empty((POINTS, n_layouts))
        local_ti = np.empty((POINTS, n_layouts))
        states = []  # per layout the turbines' state in the labelling solve
        for j in range(n_layouts):
            if j and scene["known"].all():  # every layout the same (`KNOWN_SHARE`): simulated once
                u[:, j], local_ti[:, j] = u[:, 0], local_ti[:, 0]
                states.append(states[0])
                continue
            states.append({})
            u[:, j], local_ti[:, j] = teacher.flow_at_points(positions[j], points, ws_c, WD, ti_c,
                                                             types=scene["types"][j], turbines=solved, with_ti=True,
                                                             turbine_state=states[j])
        deficit = np.full((POINTS, VAL_LAYOUTS), np.nan)
        deficit[:, :n_layouts] = np.clip(1.0 - u / u_free[:, None], -1.0, 1.0)
        ti_layouts = np.full((POINTS, VAL_LAYOUTS), np.nan)
        ti_layouts[:, :n_layouts] = local_ti
        rows.append({"flow": [ws_c, ti_c, Z0], "points": points, "kind": kind, "u": u[:, 0], "u_free": u_free,
                     "deficit_layouts": deficit, "ti_layouts": ti_layouts, "condition": c, "states": states,
                     **({"focus": (focus_band[c], focus_farm[c])} if FLOW_FOCUS else {}),
                     **({"inside_farm": inside_farm} if INSIDE_FLAG else {})})
    missed = int(teacher.n_unconverged - unconverged)
    if UNCONVERGED == "drop" and missed:  # WD_UNCONVERGED=drop: a solve hit the iteration cap
        return {"scene_id": scene_id, "status": f"unconverged: {missed} runs at the iteration cap", **dense,
                "unconverged": missed, "seconds": time.perf_counter() - began}
    return {"scene_id": scene_id, "status": "ok", "rows": rows, "farm": farm, "centroid": centroid, **dense,
            "outline": outline, "n_farms": len(spec.sources), "layouts": n_layouts, "wd": wd,
            "target_farm": target_farm, "target_centroid": target_centroid, "target_outline": target_outline,
            "target_turbine": json.dumps(target_turbine.as_record()),
            **({"curves": [t.table for t in (*turbines, target_turbine)]} if CURVE_SAMPLES else {}),
            "turbines": scene["n_turbines"], "rings": [r[:-1] for r in rings],
            "positions": scene["positions"], "types": scene["types"], "known": scene["known"],
            "seconds_sampling": sampled - began, "seconds": time.perf_counter() - began,
            "unconverged": missed,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            **({"containment": scene["containment"]} if "containment" in scene else {}),
            **({"pywake_tables": [pywake_table(t) for t in solved],
                "scene_record": {"turbines": [t.as_record() for t in turbines], "layouts": scene["layout_records"]}}
               if RECORD != "labels" else {})}


_TEACHER = None


def _teacher():
    global _TEACHER
    if _TEACHER is None:
        from corres_wake_surrogate.pywake_teacher import Teacher

        _TEACHER = Teacher(roughness_length=Z0, blockage=BLOCKAGE, wake_model=WAKE_MODEL, smooth=SMOOTH,
                           ti_fade_d=TI_FADE_D, stock=STOCK)
    return _TEACHER


def describe_pywake(teacher) -> str:
    """*teacher*'s PyWake objects and their options (for the task log): the wind-farm model, the
    wake, blockage and turbulence models, their superpositions and the added-TI weight."""
    wfm = teacher.wfm
    parts = [type(wfm).__name__, f"wake {type(wfm.wake_deficitModel).__name__} "
                                 f"(superposition {type(wfm.superpositionModel).__name__})"]
    blockage = getattr(wfm, "blockage_deficitModel", None)
    if blockage is not None:
        parts.append(f"blockage {type(blockage).__name__} (upstream_only {blockage.upstream_only}, "
                     f"superposition {type(blockage.superpositionModel).__name__})")
    turbulence = wfm.turbulenceModel
    weight = getattr(getattr(turbulence, "apply_weight", None), "__self__", None)
    parts.append(f"turbulence {type(turbulence).__name__} (added-TI superposition "
                 f"{type(turbulence.addedTurbulenceSuperpositionModel).__name__}"
                 + (f", c {turbulence.c}" if hasattr(turbulence, "c") else "")
                 + (f", weight {type(weight).__name__}{f' fade_d {weight.fade_d}' if hasattr(weight, 'fade_d') else ''}"
                    if weight is not None else "") + ")")
    return "; ".join(parts)


def boundary_arrays(rings_per_row: list[list[np.ndarray]]) -> dict[str, np.ndarray]:
    """``boundary_counts`` (S, `MAX_FARMS`) vertices per farm slot (0 for empty slots) and
    ``boundary_points`` (their sum, 2) wind-frame m, open rings, row by row and slot by slot."""
    counts = np.zeros((len(rings_per_row), MAX_FARMS), dtype=np.int32)
    for i, rings in enumerate(rings_per_row):
        counts[i, :len(rings)] = [len(r) for r in rings]
    points = [r for rings in rings_per_row for r in rings]
    return {"boundary_counts": counts,
            "boundary_points": np.vstack(points).astype(np.float32) if points else np.zeros((0, 2), np.float32)}


def turbine_arrays(positions_per_row: list[list[np.ndarray]], types_per_row: list[list[np.ndarray]]) -> dict:
    """The neighbours' turbines of every simulated layout (WakeField3D): ``turbine_counts``
    (S, `VAL_LAYOUTS`) per row and layout (0 for layouts not simulated), ``turbine_points``
    (their sum, 2) wind-frame m and ``turbine_farm`` (their sum,) the farm slot of each turbine
    (its type: one turbine per farm), row by row, layout by layout. Every row of a scene
    repeats the scene's turbines (the rows differ only in flow and points)."""
    counts = np.zeros((len(positions_per_row), VAL_LAYOUTS), dtype=np.int32)
    for i, layouts in enumerate(positions_per_row):
        counts[i, :len(layouts)] = [len(p) for p in layouts]
    points = [p for layouts in positions_per_row for p in layouts]
    farm = [t for layouts in types_per_row for t in layouts]
    return {"turbine_counts": counts,
            "turbine_points": np.vstack(points).astype(np.float32) if points else np.zeros((0, 2), np.float32),
            "turbine_farm": np.concatenate(farm).astype(np.int8) if farm else np.zeros(0, np.int8)}


def _write(path: Path, scenes: list[dict]) -> int:
    """One part from the finished scenes; returns its rows."""
    rows = [(s, r) for s in scenes for r in s["rows"]]
    if not rows:
        return 0
    per_scene = lambda key: np.stack([s[key] for s, _ in rows])  # noqa: E731
    per_row = lambda key: np.concatenate([r[key] for _, r in rows])  # noqa: E731
    np.savez(path,
             scene=np.arange(len(rows)), flow=np.array([r["flow"] for _, r in rows], dtype=np.float32),
             farm_mask=np.arange(MAX_FARMS)[None, :] < np.array([s["n_farms"] for s, _ in rows])[:, None],
             farm=per_scene("farm").astype(np.float32), centroid=per_scene("centroid").astype(np.float32),
             outline=per_scene("outline").astype(np.float32),
             point_offsets=np.arange(len(rows) + 1, dtype=np.int64) * POINTS,
             points=per_row("points").astype(np.float32), deficit=per_row("deficit_layouts")[:, 0].astype(np.float32),
             u=per_row("u").astype(np.float32), u_free=per_row("u_free").astype(np.float32),
             kind=per_row("kind"), deficit_layouts=per_row("deficit_layouts").astype(np.float32),
             **({"inside_farm": per_row("inside_farm")} if INSIDE_FLAG else {}),
             ti_layouts=per_row("ti_layouts").astype(np.float32),
             scene_id=np.array([s["scene_id"] for s, _ in rows], dtype=np.int64),
             condition=np.array([r["condition"] for _, r in rows], dtype=np.int8),
             layouts=np.array([s["layouts"] for s, _ in rows], dtype=np.int8),
             wd_world=np.array([s["wd"] for s, _ in rows], dtype=np.float32),
             target_farm=per_scene("target_farm").astype(np.float32),
             target_centroid=per_scene("target_centroid").astype(np.float32),
             target_outline=per_scene("target_outline").astype(np.float32),
             target_turbine=np.array([s["target_turbine"] for s, _ in rows]),
             **boundary_arrays([s["rings"] for s, _ in rows]),
             **turbine_arrays([s["positions"] for s, _ in rows], [s["types"] for s, _ in rows]),
             **({"farm_known": np.stack([np.pad(s["known"], (0, MAX_FARMS - len(s["known"]))) for s, _ in rows])}
                if KNOWN_SHARE else {}),
             **(curve_arrays([s["curves"] for s, _ in rows]) if CURVE_SAMPLES else {}),
             **({"flow_focus_band": np.array([r["focus"][0] for _, r in rows], dtype=np.int8),
                 "flow_focus_farm": np.array([r["focus"][1] for _, r in rows], dtype=np.int8)} if FLOW_FOCUS else {}),
             **({"scene_dense": np.array([s["dense"] for s, _ in rows], dtype=np.int8)} if _DENSE is not None else {}),
             **(record_arrays([(s["scene_id"], s["pywake_tables"], r["states"], s["scene_record"]) for s, r in rows])
                if RECORD != "labels" else {}))
    return len(rows)


def pywake_table(turbine) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(speeds, power W, C_T)`` float64: the `PowerCtTabular` table of *turbine*'s PyWake model (every turbine
    of the teacher is one, linear), read from the built model itself."""
    function = turbine.build().powerCtFunction
    if type(function).__name__ != "PowerCtTabular" or function.method != "linear":
        raise ValueError(f"{turbine.name}: PyWake model {type(function).__name__} ({getattr(function, 'method', '')}), "
                         "the record holds linear PowerCtTabular tables only")
    power, ct = np.asarray(function.power_ct_tab, dtype=float)
    return np.asarray(function.ws_tab, dtype=float), power * function.power_scale, ct


def pywake_turbines(turbines):
    """The turbines PyWake gets: *turbines* themselves, or with WD_RECORD=lean each as its PyWake table with power
    and C_T rounded to float32 (`wakedata.record.lean_turbine`), as the lean part stores them."""
    if RECORD != "lean":
        return turbines
    return tuple(lean_record.lean_turbine(t, pywake_table(t)) for t in turbines)


def record_arrays(rows: list[tuple]) -> dict[str, np.ndarray]:
    """`RECORD_META`'s arrays from each row's ``(scene_id, PyWake tables per farm slot (`pywake_table`), turbine
    states per simulated layout (`Teacher.flow_at_points`' turbine_state), scene record)``."""
    ratio = np.concatenate([s["ws_eff"] / s["ws"] for _, _, states, _ in rows for s in states])
    ct = np.concatenate([s["ct"] for _, _, states, _ in rows for s in states])
    power = np.concatenate([s["power"] for _, _, states, _ in rows for s in states])
    scenes, start, count, row_table, ws, power_tab, ct_tab, at = {}, [], [], [], [], [], [], 0
    for scene_id, tables, _, _ in rows:
        if scene_id not in scenes:
            scenes[scene_id] = len(scenes)
            for slot in range(MAX_FARMS):
                knots = tables[slot] if slot < len(tables) else (np.zeros(0),) * 3
                start.append(at)
                count.append(len(knots[0]))
                at += len(knots[0])
                ws.append(knots[0])
                power_tab.append(knots[1])
                ct_tab.append(knots[2])
        row_table.append(scenes[scene_id] * MAX_FARMS)
    records = {str(scene_id): record for scene_id, _, _, record in rows}
    arrays = {"turbine_speed_ratio": ratio.astype(np.float32), "turbine_ct": ct.astype(np.float32),
              "turbine_power": power.astype(np.float32), "pywake_table_ws": np.concatenate(ws),
              "pywake_table_power": np.concatenate(power_tab), "pywake_table_ct": np.concatenate(ct_tab),
              "pywake_table_start": np.array(start, dtype=np.int64),
              "pywake_table_count": np.array(count, dtype=np.int32),
              "row_pywake_table": np.array(row_table, dtype=np.int64),
              "scene_records": np.frombuffer(json.dumps(records).encode(), dtype=np.uint8)}
    return lean_record.lean_arrays(arrays) if RECORD == "lean" else arrays


def curve_arrays(curves_per_row: list[list[tuple]]) -> dict[str, np.ndarray]:
    """`CURVE_SAMPLES`' arrays (see the module) from each row's ``(knots, power, C_T)`` tables,
    the neighbours' in slot order, then the target's."""
    rows, width = len(curves_per_row), curve_samples.KNOTS_MAX
    table_ws = np.full((rows, MAX_FARMS + 1, width), np.nan, dtype=np.float32)
    table_ct, count = table_ws.copy(), np.zeros((rows, MAX_FARMS + 1), dtype=np.int32)
    farm_ct = np.full((rows, MAX_FARMS, len(CT_WS)), np.nan, dtype=np.float32)
    for i, curves in enumerate(curves_per_row):
        slots = list(range(len(curves) - 1)) + [MAX_FARMS]  # the target last
        for slot, (ws, _, ct) in zip(slots, curves):
            n = count[i, slot] = len(ws)
            table_ws[i, slot, :n], table_ct[i, slot, :n] = ws, ct
            if slot < MAX_FARMS:
                farm_ct[i, slot] = np.interp(CT_WS, ws, ct)
    return {"farm_ct_table_ws": table_ws[:, :MAX_FARMS], "farm_ct_table": table_ct[:, :MAX_FARMS],
            "farm_ct_table_n": count[:, :MAX_FARMS], "target_ct_table_ws": table_ws[:, MAX_FARMS],
            "target_ct_table": table_ct[:, MAX_FARMS], "target_ct_table_n": count[:, MAX_FARMS],
            "farm_ct": farm_ct, "ct_ws": CT_WS.astype(np.float32)}


_PYWAKE_TABLES = "PowerCtTabular(knots, power, 'W', ct, method='linear'), end values held outside the knots"
_MODE1_META = {"knots": [curve_samples.KNOTS_MIN, curve_samples.KNOTS_MAX], "random_share": curve_samples.RANDOM_SHARE,
               "speed_range": list(curve_samples.SPEED_RANGE), "grid_steps": list(curve_samples.GRID_STEPS),
               "grid_start": list(curve_samples.GRID_START), "grid_end": list(curve_samples.GRID_END)}
_MODE2_META = {"mode": "mixed", "knots_max": curve_samples.KNOTS_MAX, "speed_range": list(curve_samples.SPEED_RANGE),
               "pure_random_share": curve_samples.PURE_RANDOM_SHARE,
               "pure_random_knots": [curve_samples.KNOTS_MIN, curve_samples.KNOTS_MAX],
               "grid_steps": list(curve_samples.MIXED_STEPS),
               "grid_step_probabilities": list(curve_samples.MIXED_STEP_PROBABILITIES),
               "grid_start": "uniform [0, max(0, cut-in - step)], first point a random phase uniform [0, step) above it",
               "grid_end": f"uniform [cut-out, min(40, cut-out + {curve_samples.MIXED_END_MARGIN})], "
                           "one more point if the last is below cut-out",
               "extra_random": [0, curve_samples.MIXED_EXTRA_MAX], "key_points": ["cut-in", "rated", "cut-out"],
               "key_point_share": curve_samples.KEY_POINT_SHARE}


def _meta(**extra) -> dict:
    return {"seed": SEED, "scene_offset": SCENE_OFFSET, "scenes_requested": N_SCENES, "task_count": TASK_COUNT,
            "conditions": CONDITIONS, "points": POINTS, "val_fraction": VAL_FRACTION, "val_layouts": VAL_LAYOUTS,
            "n_distribution": N_DISTRIBUTION, "turbine_choices": TURBINE_CHOICES, "wake_model": WAKE_MODEL,
            "blockage": BLOCKAGE, "smooth": SMOOTH, **({"ti_fade_d": TI_FADE_D} if TI_FADE_D else {}),
            **({"teacher": STOCK_TEACHER} if STOCK else {}), **({"known_share": KNOWN_SHARE} if KNOWN_SHARE else {}),
            **({"curve_samples": {**_MODE1_META, **_KNOT_MAX_META, **_CLOSURE_META, "pywake": _PYWAKE_TABLES}}
               if CURVE_SAMPLES == 1 else {}),
            **({"curve_samples": {**_MODE2_META, **_KNOT_MAX_META, **_CLOSURE_META, "pywake": _PYWAKE_TABLES}}
               if CURVE_SAMPLES == 2 else {}),
            **({"curve_samples": {"mode": "both", "mode2_share": CURVE_MODE2_SHARE,
                                  "rule": "per table mode 2 ('mixed') with mode2_share, else mode 1, from the stream "
                                          "default_rng([seed, scene_id, 41]), recorded in the table's sampled_curve",
                                  "mode1": _MODE1_META, "mode2": {k: v for k, v in _MODE2_META.items() if k != "mode"},
                                  **_KNOT_MAX_META, **_CLOSURE_META, "pywake": _PYWAKE_TABLES}}
               if CURVE_SAMPLES == 4 else {}),
            **({"curve_samples": {"mode": "coarse", "knots": COARSE_KNOTS,
                                  **({"range": "cutin_cutout: each turbine's own cut-in to cut-out inclusive"}
                                     if COARSE_RANGE else {"range": list(curve_samples.SPEED_RANGE),
                                                           "speeds": list(curve_samples.coarse_knots(COARSE_KNOTS))}),
                                  "knots_max": curve_samples.KNOTS_MAX,
                                  "pywake": "PowerCtTabular(knots, power, 'W', ct, method='linear'), "
                                            "end values held outside the knots"}} if CURVE_SAMPLES == 3 else {}),
            "z0": Z0, "reference_height": REFERENCE_HEIGHT, "wd": WD,
            "max_farms": MAX_FARMS, "k": farms.K, "farm_columns": list(farms.COLUMNS),
            "flow_columns": ["ws_100m", "ti", "z0"], "shares_box_corridor_target_blockage": list(SHARES),
            "box_margin": BOX_MARGIN, "box_downwind": BOX_DOWNWIND, "corridor_margin": CORRIDOR_MARGIN,
            "target_reach": TARGET_REACH, "blockage_reach": BLOCKAGE_REACH,
            **({"edge_band_m": EDGE_BAND_M} if EDGE_SHARE else {}),
            **({"rotor_points": ROTOR_META} if ROTOR_SHARE else {}),
            **({"inside_points": {"share": INSIDE_SHARE, "kind": INSIDE_KIND, "near_inside": NEAR_INSIDE,
                                  "near_height": NEAR_HEIGHT,
                                  "inside_farm": "int8 per point, the farm slot whose outline holds it, -1 outside",
                                  "plan": "WakeField3D report/data_v29_plan.md"}}
               if INSIDE_FLAG or NEAR_HEIGHT != "clip" else {}),
            **({"unconverged": {"rule": UNCONVERGED, "solver_max_iterations": cws_config.BLOCKAGE_SOLVER_MAX_ITERATIONS,
                                "solver_tolerance_ms": cws_config.BLOCKAGE_SOLVER_TOLERANCE}} if UNCONVERGED else {}),
            "z_range": [Z_MIN, Z_MAX, "top raised to the highest rotor top"],
            "outline": "true OOWL boundary, canonical 16 points; spacing sqrt(area / n); yaw 0",
            "field": "neighbour farms only, target absent; deficit = 1 - U / U_free(z), clipped to [-1, 1]; "
                     + ("ti_layouts = PyWake's local TI_eff (ambient + STF2017's added TI, Frandsen's weight, linear sum)"
                        if STOCK else
                        "ti_layouts = PyWake's local TI_eff (ambient + Crespo-Hernandez added TI, quadratic max sum)"),
            "oowl_version": importlib.metadata.version("oowl"),
            **({"record": RECORD_META_LEAN if RECORD == "lean" else RECORD_META} if RECORD != "labels" else {}),
            **({"flow_focus": {"mode": FLOW_FOCUS, "bands": list(FOCUS_BANDS), "shares": list(FOCUS_SHARES),
                               "cutin_ms": FOCUS_CUTIN_MS, "cutout_ms": FOCUS_CUTOUT_MS,
                               "high_ms": list(FOCUS_HIGH_MS), "ws_range": list(cws_config.WS_RANGE),
                               "rule": "per row a band (shares) and a neighbour farm (uniform); its free hub speed "
                                       "(log profile, z0, reference height) uniform on cut-in +- cutin_ms, cut-out +- "
                                       "cutout_ms or high_ms, cut to the hub speeds ws_range at the reference height "
                                       "gives; TI a quantile uniform on TI_QUANTILE_RANGE of flow.ti_range_at(ws); "
                                       "stream default_rng([seed, scene_id, 29]); rows: flow_focus_band (codes of "
                                       "bands), flow_focus_farm (farm slot)",
                               **({"scene_share": FLOW_FOCUS_SHARE,
                                   "scene_rule": "each scene focused with scene_share from the stream "
                                                 "default_rng([seed, scene_id, 43]), the others sample_flow's flows "
                                                 "with flow_focus_band and flow_focus_farm -1"}
                                  if FLOW_FOCUS_SHARE < 1.0 else {})}} if FLOW_FOCUS else {}),
            **SCENE_OPTIONS, **({"oowl": oowl_record()} if SCENE_OPTIONS else {}),
            **extra}


SPLITS = ("train", "validation", "test")  # WD_KEEP's order
# Arrays of a part by what they run over (`trim_part`). Every other array has one entry per row.
POINT_ARRAYS = ("points", "deficit", "u", "u_free", "kind", "deficit_layouts", "ti_layouts", "inside_farm")
TURBINE_ARRAYS = ("turbine_points", "turbine_farm", "turbine_speed_ratio", "turbine_ct", "turbine_power")
FLAT_TABLE_ARRAYS = ("pywake_table_ws", "pywake_table_power", "pywake_table_ct")
SCENE_SLOT_ARRAYS = ("pywake_table_start", "pywake_table_count")


def row_split(layouts: np.ndarray, scene_id: np.ndarray) -> np.ndarray:
    """Index into `SPLITS` per row, WakeField3D's rule (`Samples`): one layout train, several layouts validation for
    an even scene id and test for an odd one."""
    return np.where(layouts > 1, np.where(scene_id % 2 == 1, 2, 1), 0)


def trim_part(arrays: dict, keep: np.ndarray) -> dict:
    """*arrays* of one part with only the rows *keep* (bool per row, whole scenes): per-row arrays, points, the
    boundaries' and turbines' points, the record's tables and scene records, offsets renumbered."""
    out = {}
    points = np.repeat(keep, np.diff(arrays["point_offsets"]))
    boundary = np.repeat(keep, arrays["boundary_counts"].sum(1))
    turbines = np.repeat(keep, arrays["turbine_counts"].sum(1))
    for key, value in arrays.items():
        if key in POINT_ARRAYS:
            out[key] = value[points]
        elif key == "boundary_points":
            out[key] = value[boundary]
        elif key in TURBINE_ARRAYS:
            out[key] = value[turbines]
        elif key == "point_offsets":
            out[key] = np.concatenate([[0], np.cumsum(np.diff(value)[keep])]).astype(value.dtype)
        elif key == "scene_records":
            kept = {str(int(s)) for s in arrays["scene_id"][keep]}
            records = {k: v for k, v in json.loads(value.tobytes()).items() if k in kept}
            out[key] = np.frombuffer(json.dumps(records).encode(), dtype=np.uint8)
        elif key == "ct_ws" or key in FLAT_TABLE_ARRAYS or key in SCENE_SLOT_ARRAYS or key == "row_pywake_table":
            out[key] = value  # constant, or the record's tables below
        else:
            if len(value) != len(keep):
                raise ValueError(f"{key}: {len(value)} entries, not one per row ({len(keep)}): unknown array")
            out[key] = value[keep]
    if "row_pywake_table" in arrays:  # entries (scene of the part) x MAX_FARMS, the flat tables per entry and slot
        entries = arrays["row_pywake_table"]
        kept_entries = np.unique(entries[keep])
        slots = (kept_entries[:, None] + np.arange(MAX_FARMS)).ravel()
        start, count = arrays["pywake_table_start"][slots], arrays["pywake_table_count"][slots]
        flat = np.concatenate([np.arange(a, a + n) for a, n in zip(start, count)]) if len(slots) else np.zeros(0, int)
        for key in FLAT_TABLE_ARRAYS:
            if key in arrays:
                out[key] = arrays[key][flat]
        out["pywake_table_start"] = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(start.dtype)
        out["pywake_table_count"] = count
        out["row_pywake_table"] = (np.searchsorted(kept_entries, entries[keep]) * MAX_FARMS).astype(entries.dtype)
    return out


def finalise() -> None:
    """Number the rows of every part 0.. in part order and write the totals to meta.json. With WD_KEEP first keep the
    first that many ok scenes of each split (`SPLITS`, `row_split`) in id order and remove the other rows
    (`trim_part`, a part left without rows is deleted)."""
    parts = sorted(OUT.glob("part_*.npz"))
    first = 0
    kept, dropped = dict.fromkeys(SPLITS, 0), dict.fromkeys(SPLITS, 0)
    for path in parts:
        with np.load(path) as p:
            arrays = dict(p)
        if KEEP:  # the part's scenes in id order (parts in task and chunk order, scenes in order within)
            split = row_split(arrays["layouts"], arrays["scene_id"])
            keep = np.zeros(len(split), dtype=bool)
            decided: dict[int, bool] = {}
            for i, (scene_id, s) in enumerate(zip(arrays["scene_id"].tolist(), split)):
                if scene_id not in decided:
                    name = SPLITS[s]
                    decided[scene_id] = kept[name] < KEEP[s]
                    (kept if decided[scene_id] else dropped)[name] += 1
                keep[i] = decided[scene_id]
            if not keep.any():
                path.unlink()
                continue
            if not keep.all():
                arrays = trim_part(arrays, keep)
        arrays["scene"] = np.arange(first, first + len(arrays["scene"]))
        first += len(arrays["scene"])
        np.savez(path.with_suffix(".tmp.npz"), **arrays)
        path.with_suffix(".tmp.npz").replace(path)
    tasks = [json.loads(p.read_text()) for p in sorted(OUT.glob("task_*.json"))]
    status, containment = {}, {}
    for t in tasks:
        for s in t["scenes"]:
            key = s["status"].split(":")[0]
            status[key] = status.get(key, 0) + 1
            for k, v in s.get("containment", {}).items():  # WD_CONTAINMENT_SHARE: the written scenes' farm layouts
                containment[k] = containment.get(k, 0) + v
    meta = json.loads((OUT / "meta.json").read_text())
    parts = sorted(OUT.glob("part_*.npz"))
    meta.update(finalised=True, rows=first, parts=len(parts), scene_status=status,
                **({"containment_counts": containment} if containment else {}))
    if "unconverged" in meta:  # WD_UNCONVERGED: the solves at the iteration cap, every scene generated
        missed = [int(s.get("unconverged", 0)) for t in tasks for s in t["scenes"]]
        meta["unconverged"].update(runs=sum(missed), scenes=sum(m > 0 for m in missed))
    if KEEP:
        meta["keep"] = {"requested": dict(zip(SPLITS, KEEP)), "kept": kept, "dropped": dropped,
                        "complete": all(kept[s] == n for s, n in zip(SPLITS, KEEP)),
                        "rule": "the first ok scenes of each split in id order: train one layout, validation several "
                                "layouts and an even scene id, test several layouts and an odd one (WakeField3D's "
                                "Samples). scene_status and containment_counts count every scene generated"}
        print(f"keep: {meta['keep']}")
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(parts)} parts, {first} rows; scenes {status}")


def _warm_up() -> None:
    """Import CorRES, OOWL and PyWake and solve a two-turbine farm once in the parent, so
    the forked workers (replaced every `SCENES_PER_WORKER` scenes) start warm: the first
    cluster pilot spent ~20 s per new worker importing from the shared filesystem."""
    import oowl.resources  # noqa: F401
    import shapely  # noqa: F401

    import corres_wake_surrogate.flow  # noqa: F401
    import corres_wake_surrogate.oowl_adapter  # noqa: F401
    import corres_wake_surrogate.scene  # noqa: F401
    import corres_wake_surrogate.scene_sampler  # noqa: F401

    _teacher().flow_at_points(np.array([[0.0, 0.0], [1000.0, 0.0]]), np.array([[3000.0, 0.0, 100.0]]), 10.0, WD, 0.1)


def main() -> None:
    if FINALISE:
        finalise()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    per_task = -(-N_SCENES // TASK_COUNT)
    start, stop = TASK * per_task, min((TASK + 1) * per_task, N_SCENES)
    if start >= stop:
        raise SystemExit(f"task {TASK} of {TASK_COUNT} has no scenes of {N_SCENES}")
    if TASK == 0:
        (OUT / "meta.json").write_text(json.dumps(_meta(finalised=False), indent=1))
    ids = list(range(SCENE_OFFSET + start, SCENE_OFFSET + stop))
    print(f"task {TASK}/{TASK_COUNT}: scenes {ids[0]}..{ids[-1]}, {CONDITIONS} conditions x {POINTS} points, "
          f"{WORKERS} workers -> {OUT}", flush=True)
    _warm_up()
    print(f"teacher: {describe_pywake(_teacher())}", flush=True)
    began = time.time()
    log, finished, rows = [], [], 0
    with mp.get_context("fork").Pool(WORKERS, maxtasksperchild=SCENES_PER_WORKER) as pool:
        for done, result in enumerate(pool.imap(_scene, ids), start=1):
            record = {k: v for k, v in result.items() if k in ("scene_id", "status", "n_farms", "turbines", "layouts",
                                                                "seconds", "seconds_sampling", "unconverged",
                                                                "peak_rss_mb", "containment", "dense")}
            log.append(record)
            if result["status"] == "ok":
                finished.append(result)
                print(f"  scene {result['scene_id']}: {result['n_farms']} neighbours, {result['turbines']} turbines, "
                      f"{result['layouts']} layouts, {result['seconds']:.0f} s "
                      f"(sampling {result['seconds_sampling']:.0f} s), peak {result['peak_rss_mb']:.0f} MB "
                      f"[{done}/{len(ids)}, {time.time() - began:.0f} s]", flush=True)
            else:
                print(f"  scene {result['scene_id']}: {result['status']} [{done}/{len(ids)}]", flush=True)
            if done % CHUNK == 0 or done == len(ids):
                rows += _write(OUT / f"part_{TASK:04d}_{(done - 1) // CHUNK:03d}.npz", finished)
                finished = []
                (OUT / f"task_{TASK:04d}.json").write_text(json.dumps({"task": TASK, "scenes": log}))
    ok = [r for r in log if r["status"] == "ok"]
    elapsed = time.time() - began
    print(f"task {TASK}: {len(ok)}/{len(ids)} scenes, {rows} rows in {elapsed:.0f} s "
          f"({elapsed / len(ids):.1f} s/scene wall, {np.mean([r['seconds'] for r in ok]):.1f} s/scene per worker)",
          flush=True)


if __name__ == "__main__":
    main()
