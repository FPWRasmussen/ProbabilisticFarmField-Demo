"""Scenes as cell tokens for `pff.model_cells.CellField`: PFF's stored rows (their statements, truths and the stored
encoding draws as maps), any scene given as farms, and WakeField3D's known-layout batches as collapsed statements.

An item (numpy, `scene_item`) is one scene with one flow: its tokens (``xy`` (T, 2), ``weight``, ``cov`` (T, 3) xx,
yy, xy, ``farm`` (T,), ``diameter``, ``hub``, ``curve`` (T,) into ``curves``, a list of (ws, C_T) tables),
``spacing`` (F,) each farm's minimum spacing (m), ``flow`` (ws at 100 m, ambient TI) and ``points`` (P, 3).
`collate` joins items into the model's batch (WakeField3D's keys and the cell keys of pff/model_cells.py).

The minimum spacing of a farm: the statement's where it has one (PFF's rows: `SPACING_D` rotor diameters, OOWL's floor,
cws_config.MIN_TURBINE_SPACING_D), capped for a known farm just below its turbines' smallest distance
(`known_spacing`), so the spacing rule removes a known turbine's own unit of mass and nothing else.

PFF rows (`load_part`): `pff.data.load_part`'s rows (so PFF v1's batch and scores can be made from the same rows) with
each layout-law farm's stored encoding draws (``draws``: every drawn turbine and K, shared by the scene's flow
conditions), the outlines as polygons and PyWake's C_T table. The encoding draws are independent of every truth
(pff.statements `encode`: keyed by the statement alone).

Farm-level values (11 Nov, report/pff_v2_cells2.md): every item carries ``values`` (F, `FARM_VALUES`) per farm,
log(m_low / D), log(m_high / D), r_low and r_high, the ends of the stated minimum-spacing range and of the regularity
range (report/pff_v2_generator.md). A farm without them states its spacing as a single value and the full default
regularity range (`REGULARITY_DEFAULT`): PFF's rows (OOWL's floor of 2 D, families of every regularity), the uniform
farm. A known farm's values are those of its capped spacing (not read: its gate is 0).

A farm stated without a minimum spacing (17 Nov, report/pff_v2_cells3.md Sections 11 and 12): `SILENT_SPACING`
"floor" (the default, every run before it) encodes it as `SPACING_D` to `SPACING_D` diameters, which the generator
states only for a farm exactly at its floor; "full" as the generator's full default (scripts/generate_cells.py
`statement_ranges` kind 0): the floor up to the largest minimum spacing any of its layouts allows
(`silent_spacing_range`, `pff.layouts.range_caps` of a flat statement with the farm's mean count); "drawn" (29 Nov,
report/pff_v2_cells6.md Section 29) as the floor up to the floor plus a width drawn once per farm as the generator
draws the widths of its ranges (`drawn_spacing_range`), so that the stated width does not tell such a farm from the
generator's. A run keeps its choice in its settings (scripts/train_cells.py PF_SILENT_SPACING),
scripts/score_cells.py sets it from there.

The generator of the agreed definition (`load_gen2_part`, scripts/generate_cells.py PF_V2=1, data set pff_gen2_v1):
one row per scene and flow condition, its farms given whole (``farms``, `scene_item`'s farms with their statements),
the 256 encoding layouts of a map or shifted design as its draws, a list as its turbines.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import cells
from . import data as pdata

SPACING_D = 2.0  # the layout law's minimum spacing in rotor diameters (cws_config.MIN_TURBINE_SPACING_D)
KNOWN_MARGIN = 0.999
PF15 = (236.0, 150.0)  # pff.statements.TURBINE_RECORD: rotor diameter and hub height (m)
# The standard evaluation cut: root 4 D, leaf 1 D, no shift, the grid turned by 0.5 rad from the wind (a grid along the
# wind puts cell centres exactly behind each other, a special case no random training cut shows; the cut tests score it)
EVAL_CUT = {"root_d": 4.0, "leaf_d": 1.0, "angle": 0.5}
LABELS = ("deficit", "ti", "deficit_truths", "ti_truths", "deficit_mean", "deficit_std", "ti_mean", "ti_std")
FARM_VALUES = 4  # log(m_low / D), log(m_high / D), r_low, r_high
REGULARITY_DEFAULT = (0.0, 1.0)  # the full default regularity range: a statement silent on it
SILENT_ENCODINGS = ("floor", "full", "drawn")
# "drawn": scripts/generate_cells.py's RANGE_SHARES, pff_gen2_v5's PF_FLOOR_ATOM and FLOOR_ATOM_WIDTH_D, and the key
DRAWN_SHARES, DRAWN_FLOOR_ATOM, DRAWN_ATOM_WIDTH_D, DRAWN_SEED = (0.4, 0.4, 0.2), 0.2, 0.25, 20261129
SILENT_SPACING = "floor"  # how `scene_item` encodes a map farm stated without a minimum spacing (module docstring)
GEN2_KINDS = ("map", "list", "shifted")  # scripts/generate_cells.py KINDS
# `statement_pairs` (24 Nov, report/pff_v2_cells6.md Section 13.3): a pair's stated upper ends differ by at least
# PAIR_MIN_D rotor diameters in some map farm, and it shares at least PAIR_MIN_POINTS points (the same place within
# PAIR_TOLERANCE_M) outside the map farms
PAIR_MIN_D, PAIR_MIN_POINTS, PAIR_TOLERANCE_M = 0.1, 32, 1e-3
# The item sets of the wind speed and turbine type (27 Nov, `pff.uncertain`, `pff.model_cells.UncertainInputs`):
# `row_item` adds them when this is an encoding (scripts/train_cells.py PF_UNCERTAIN sets it), None: none
UNCERTAIN: str | None = None
UNCERTAIN_K = 16
UNCERTAIN_EVAL_STREAM = 99  # the ``random`` encoding's fixed draws outside training: keyed [scene, condition, this]
# 28 Nov (report/pff_uncertain.md Section 7): the scalars read as quantile vectors (``ws`` always; ``ti``, ``wd`` with
# the ``quantile`` encoding, scripts/train_cells.py PF_UNCERTAIN_SCALARS)
UNCERTAIN_SCALARS: tuple = ("ws",)
# 30 Nov (report/pff_uncertain.md Section 10.2): the statement's three rank correlations as ``corr`` (3,) and
# ``corr_open`` (any non-zero) beside the item sets (scripts/train_cells.py PF_UNCERTAIN_CORR), False: none
UNCERTAIN_CORR = False
# 1 Dec (report/pff_uncertain.md Section 11.6): uncertain farms as density rasters (`cells.cells_from_density`): a
# generator part's stored rasters (`part_rasters`), else one of the farm's own draws (`own_raster`); False: draws
DENSITY = False
DENSITY_PIXEL_D = 0.25  # rotor diameters, as scripts/density_rasters.py


def known_spacing(xy: np.ndarray, nominal: float) -> float:
    """A known farm's minimum spacing: *nominal*, or just below its closest pair if that is closer."""
    from scipy.spatial import cKDTree

    if len(xy) < 2:
        return float(nominal)
    return float(min(nominal, KNOWN_MARGIN * cKDTree(xy).query(xy, k=2)[0][:, 1].min()))


def scene_item(farms: list[dict], curves: list, flow, points: np.ndarray, budget: int,
               rng: np.random.Generator | None = None, fixed: dict | None = None, moments: str = "draws",
               leaves: tuple = cells.LEAVES_D) -> dict:
    """One scene as tokens. *farms*: per farm ``diameter``, ``hub``, ``curve`` (index into *curves*) and either
    ``positions`` (known) or ``polygon`` and ``draws`` (a map, `cells.scene_cells`), optionally ``spacing`` (m, default
    `SPACING_D` diameters), ``spacing_high`` (m, default ``spacing``) and ``regularity`` (default
    `REGULARITY_DEFAULT`), the farm's ``values`` (module docstring). The cut: random with *rng*, or *fixed*; *budget*
    tokens for the maps."""
    tokens, record = cells.scene_cells(farms, [f["diameter"] for f in farms], budget, rng, fixed, moments, leaves)
    record = {k: v for k, v in record.items() if k != "cuts"}
    spacing, values = [], []
    for f in farms:
        if "positions" not in f and "spacing" not in f and SILENT_SPACING != "floor":
            low, high = silent_spacing_range(f) if SILENT_SPACING == "full" else drawn_spacing_range(f)
        else:
            nominal = float(f.get("spacing", SPACING_D * f["diameter"]))
            low = known_spacing(f["positions"], nominal) if "positions" in f else nominal
            high = low if "positions" in f else max(low, float(f.get("spacing_high", low)))
        regularity = f.get("regularity", REGULARITY_DEFAULT)
        spacing.append(low)
        values.append([np.log(low / f["diameter"]), np.log(high / f["diameter"]), regularity[0], regularity[1]])
    counts = [len(t["weight"]) for t in tokens]
    cov = np.concatenate([t["cov"] for t in tokens])
    per = lambda key: np.repeat(np.array([f[key] for f in farms]), counts)  # noqa: E731
    return {"xy": np.concatenate([t["xy"] for t in tokens]).astype(np.float32),
            "weight": np.concatenate([t["weight"] for t in tokens]).astype(np.float32),
            "cov": np.stack([cov[:, 0, 0], cov[:, 1, 1], cov[:, 0, 1]], -1).astype(np.float32),
            "farm": np.repeat(np.arange(len(farms)), counts), "spacing": np.array(spacing, dtype=np.float32),
            "values": np.array(values, dtype=np.float32).reshape(len(farms), FARM_VALUES),
            "diameter": per("diameter").astype(np.float32), "hub": per("hub").astype(np.float32),
            "curve": per("curve").astype(np.int64), "curves": curves,
            "flow": np.asarray(flow, dtype=np.float32)[:2], "points": np.asarray(points, dtype=np.float32),
            "record": record}


def silent_spacing_range(farm: dict) -> tuple[float, float]:
    """The generator's full default minimum-spacing range (m) of a map *farm* (``polygon``, ``draws``, ``diameter``,
    optionally ``regularity``): its floor up to the largest any of its layouts allows, the statement's mean spacing
    from the outline's area and the draws' mean turbine count (a flat statement)."""
    from . import layouts

    draws = farm["draws"]
    n = len(draws[0]) / int(draws[1]) if isinstance(draws, tuple) else float(np.mean([len(d) for d in draws]))
    n = max(int(round(n)), 1)
    limits = layouts.limits_of(np.sqrt(farm["polygon"].area / n), farm["diameter"])
    some = layouts.range_caps(tuple(farm.get("regularity", REGULARITY_DEFAULT)), limits, n)[1]
    return float(limits["floor"]), float(max(limits["floor"], some))


def drawn_spacing_range(farm: dict) -> tuple[float, float]:
    """A map *farm* stated without a minimum spacing as its floor up to the floor plus a drawn width (m): the width
    of the range scripts/generate_cells.py `statement_ranges` would draw for it (the full default regularity,
    pff_gen2_v5's floor atom: `DRAWN_SHARES`, `DRAWN_FLOOR_ATOM`, `DRAWN_ATOM_WIDTH_D`), drawn once per farm (keyed
    by its outline, so the same in every flow condition and at every use). The lower end stays the floor, at which
    such a farm's layouts were drawn."""
    import zlib

    from . import layouts

    draws = farm["draws"]
    n = len(draws[0]) / int(draws[1]) if isinstance(draws, tuple) else float(np.mean([len(d) for d in draws]))
    n = max(int(round(n)), 1)
    limits = layouts.limits_of(np.sqrt(farm["polygon"].area / n), farm["diameter"])
    every, some = layouts.range_caps(tuple(farm.get("regularity", REGULARITY_DEFAULT)), limits, n)
    floor = float(limits["floor"])
    rng = np.random.default_rng([DRAWN_SEED, zlib.crc32(farm["polygon"].wkb)])
    kind, w, atom = int(rng.choice(3, p=DRAWN_SHARES)), rng.random(2), rng.random(2)
    if some - floor < 1e-9:  # no room above the floor
        return floor, floor
    if atom[0] < DRAWN_FLOOR_ATOM:  # at the floor, or a narrow range from it
        width = 0.0 if atom[1] < 0.5 else 2.0 * (atom[1] - 0.5) * min(DRAWN_ATOM_WIDTH_D * farm["diameter"], some - floor)
    elif kind == 0:  # the full default
        width = some - floor
    elif kind == 1:  # a sub-range: its lower end no higher than every layout allows
        low, high = floor + np.sort(w) * (some - floor)
        width = high - min(low, every)
    else:  # a single value
        width = 0.0
    return floor, float(floor + width)


def collate(items: list[dict], scaler) -> dict:
    """The model's batch (CPU tensors) of *items*: WakeField3D's keys (each token a turbine, each (item, curve) a C_T
    table), the cell keys, ``points`` and ``point_sample``, and the items' label arrays (`LABELS`, ``kind``) when
    every item has them. With `UNCERTAIN` set, an item made without item sets (`scene_item` alone: the scorers' cases)
    states deltas (`delta_sets`)."""
    if UNCERTAIN and any("ws_points" not in i for i in items):
        items = [i if "ws_points" in i else {**i, **delta_sets(i)} for i in items]
    counts = np.array([len(i["weight"]) for i in items])
    sample = np.repeat(np.arange(len(items)), counts)
    raw = np.column_stack([np.concatenate([i["diameter"] for i in items]), np.concatenate([i["hub"] for i in items])])
    flow = np.stack([i["flow"] for i in items]).astype(np.float32)
    tables = [c for i in items for c in i["curves"]]
    width = max(len(c[0]) for c in tables)
    pad = lambda v: np.pad(np.asarray(v, dtype=np.float32), (0, width - len(v)))  # noqa: E731
    curve_first = np.concatenate([[0], np.cumsum([len(i["curves"]) for i in items])[:-1]])
    farm_first = np.concatenate([[0], np.cumsum([len(i["spacing"]) for i in items])[:-1]])
    curve_hub = np.zeros(len(tables), dtype=np.float32)
    for i, first in zip(items, curve_first):
        curve_hub[first + i["curve"]] = i["hub"]
    points = [i["points"] for i in items]
    out = {"turbine_xy": np.concatenate([i["xy"] for i in items]), "diameter": raw[:, 0], "hub": raw[:, 1],
           "types": (raw - scaler.type_mean) / scaler.type_std, "turbine_sample": sample,
           "flow": (flow - scaler.flow_mean) / scaler.flow_std, "ws": flow[:, 0], "ti": flow[:, 1],
           "curve_ws": np.stack([pad(c[0]) for c in tables]), "curve_ct": np.stack([pad(c[1]) for c in tables]),
           "curve_count": np.array([len(c[0]) for c in tables]), "curve_hub": curve_hub,
           "curve_sample": np.repeat(np.arange(len(items)), [len(i["curves"]) for i in items]),
           "turbine_curve": np.concatenate([first + i["curve"] for i, first in zip(items, curve_first)]),
           "cell_weight": np.concatenate([i["weight"] for i in items]),
           "cell_cov": np.concatenate([i["cov"] for i in items]),
           "cell_farm": np.concatenate([first + i["farm"] for i, first in zip(items, farm_first)]),
           "farm_spacing": np.concatenate([i["spacing"] for i in items]),
           "farm_values": np.concatenate([i["values"] for i in items]),
           "points": np.concatenate(points), "point_sample": np.repeat(np.arange(len(items)), [len(p) for p in points])}
    out["turbine_group"] = out["cell_farm"]
    whole = ("curve_count", "turbine_curve", "turbine_group", "cell_farm")
    batch = {k: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.long if k.endswith("sample") or k in whole
                                else torch.float32) for k, v in out.items()}
    if all("deficit" in i for i in items):
        width = max(i["deficit_truths"].shape[1] for i in items)
        for key in (*LABELS, "kind"):
            parts = [i[key] for i in items]
            if key.endswith("_truths"):
                parts = [np.pad(v, ((0, 0), (0, width - v.shape[1])), constant_values=np.nan) for v in parts]
            batch[key] = torch.as_tensor(np.concatenate(parts), dtype=torch.long if key == "kind" else torch.float32)
    if "ws_points" in items[0]:  # the item sets (`item_sets`): each farm's set padded to the longest at weight 0
        batch["ws_points"] = torch.as_tensor(np.stack([i["ws_points"] for i in items]))
        batch["ws_weights"] = torch.as_tensor(np.stack([i["ws_weights"] for i in items]))
        for key in ("ws_vector", "ti_vector", "wd_vector"):
            if key in items[0]:
                batch[key] = torch.as_tensor(np.stack([i[key] for i in items]))
        counts = np.concatenate([i["type_counts"] for i in items])
        points = np.zeros((len(counts), counts.max(), items[0]["type_points"].shape[1]), np.float32)
        weights = np.zeros((len(counts), counts.max()), np.float32)
        farm = np.repeat(np.arange(len(counts)), counts)
        slot = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        points[farm, slot] = np.concatenate([i["type_points"] for i in items])
        weights[farm, slot] = np.concatenate([i["type_weights"] for i in items])
        batch["type_points"], batch["type_weights"] = torch.as_tensor(points), torch.as_tensor(weights)
        batch["uncertain_open"] = torch.as_tensor(np.array([float(i["uncertain_open"]) for i in items], np.float32))
        if "corr" in items[0]:
            batch["corr"] = torch.as_tensor(np.stack([i["corr"] for i in items]))
            batch["corr_open"] = torch.as_tensor(np.array([float(i["corr_open"]) for i in items], np.float32))
    return batch


def to(batch: dict, device) -> dict:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def known_batch(batch: dict, spacing_d: float = SPACING_D) -> dict:
    """A WakeField3D batch (`wakefield3d.data.Samples.batch`, `scripts/mc_wakefield3d.wf3d_batch`) as collapsed
    statements: every turbine a cell of weight 1 and covariance 0, the farms from ``turbine_group``, each farm's
    minimum spacing *spacing_d* of its diameters, capped just below its closest pair of turbines (`known_spacing`),
    and its values (module docstring). Marked ``known_rows``: a model with uncertain inputs reads them without those
    terms (`pff.model_cells.CellField._uncertain`)."""
    xy, sample, diameter = batch["turbine_xy"], batch["turbine_sample"], batch["diameter"]
    _, farm = torch.unique(batch["turbine_group"], return_inverse=True)
    n = int(farm.max()) + 1
    nearest = torch.full((len(xy),), float("inf"), device=xy.device)
    for k in torch.unique(sample).tolist():
        index = torch.nonzero(sample == k).squeeze(1)
        d = torch.cdist(xy[index].double(), xy[index].double())
        d = torch.where((farm[index][:, None] == farm[index][None, :]) & ~torch.eye(len(index), dtype=torch.bool,
                                                                                   device=xy.device), d, float("inf"))
        nearest[index] = d.min(1).values.float()
    closest = torch.full((n,), float("inf"), device=xy.device).scatter_reduce(0, farm, nearest, "amin")
    nominal = torch.zeros(n, device=xy.device).scatter_reduce(0, farm, spacing_d * diameter, "amax")
    spacing = torch.minimum(nominal, KNOWN_MARGIN * closest)
    farm_d = torch.zeros(n, device=xy.device).scatter_reduce(0, farm, diameter, "amax")
    log_spacing = torch.log(spacing / farm_d)
    values = torch.stack([log_spacing, log_spacing, torch.full_like(log_spacing, REGULARITY_DEFAULT[0]),
                          torch.full_like(log_spacing, REGULARITY_DEFAULT[1])], dim=-1)
    return {**batch, "cell_weight": torch.ones_like(diameter), "cell_cov": torch.zeros(len(xy), 3, device=xy.device),
            "cell_farm": farm, "farm_spacing": spacing, "farm_values": values, "known_rows": True}


# ---- PFF's stored rows ----

def load_part(path: Path, addon: Path | None = None, polygons: bool = True) -> list[dict]:
    """The rows of the generate_v0 part *path* (`pff.data.load_part`, with the point add-on's points when *addon* is
    its folder) with what the cells need: ``draws`` per farm (None for a list farm, else every turbine of the scene's
    K stored encoding draws ``(N, 2)`` float32 and K), ``polygons`` (shapely, the outlines; with *polygons* False a
    list of None for `add_polygons`, which a caller loading parts in threads runs afterwards in one thread) and
    ``table`` (PyWake's C_T table: ws, C_T). The rows of a scene (its flow conditions) share ``draws`` and
    ``polygons``: cut them in one thread at a time."""
    rows = pdata.load_part(path)
    if addon is not None:
        rows = pdata.append_points(rows, Path(addon) / Path(path).name)
    with np.load(path) as p:
        mask, kind, condition = p["farm_mask"], p["position_kind"], p["condition"]
        counts, points = p["encoding_counts"], p["encoding_points"]
        table = (p["pywake_table_ws"].astype(np.float32), p["pywake_table_ct"].astype(np.float32))
    law = (kind == 0) & mask
    stored = np.where(condition[:, None, None] == 0, counts * law[..., None], 0)  # only condition 0 holds the draws
    start = np.concatenate([[0], np.cumsum(stored.reshape(len(counts), -1).sum(1))])
    first = {r["scene_id"]: s for s, r in enumerate(rows) if r["condition"] == 0}
    shared: dict[int, tuple] = {}
    for s, row in enumerate(rows):
        c0 = first[row["scene_id"]]
        if c0 not in shared:
            at, draws, polygons = int(start[c0]), [], []
            for f in range(len(row["atoms"])):
                polygons.append(None)
                if kind[c0, f] == 1:
                    draws.append(None)
                    continue
                n = int(counts[c0, f].sum())
                draws.append((points[at:at + n], counts.shape[2]))
                at += n
            shared[c0] = (draws, polygons)
        row["draws"], row["polygons"] = shared[c0]
        row["table"] = table
    return add_polygons(rows) if polygons else rows


def add_polygons(rows: list[dict]) -> list[dict]:
    """The outlines of *rows* (`load_part` with polygons False) as shapely polygons, once per scene."""
    import shapely

    for row in rows:
        made = row["polygons"]
        if made and made[0] is None:
            made[:] = [shapely.Polygon(np.asarray(ring, dtype=float)) for ring in row["rings"]]
    return rows


def row_farms(row: dict, draws: int = 0) -> list[dict]:
    """`scene_item`'s farms of a row: a generator row's own (``farms``, `load_gen2_part`), else of a PFF row a list
    farm its turbines, a layout-law farm its outline and stored draws. *draws* (PFF rows): 0, or only the turbines of
    the first that many draws (K then that; the counts per draw are not stored with the row, so this takes the same
    share of the stored turbines in their order, a layout-law farm's draws being of nearly equal counts)."""
    if "farms" in row:
        return row["farms"]
    out = []
    for k, atoms in enumerate(row["atoms"]):
        farm = {"diameter": PF15[0], "hub": PF15[1], "curve": 0}
        if row["draws"][k] is None:
            farm["positions"] = np.asarray(atoms[:, :2], dtype=float)
        else:
            xy, total = row["draws"][k]
            if draws and draws < total:
                xy, total = xy[:int(round(len(xy) * draws / total))], draws
            farm.update(polygon=row["polygons"][k], draws=(xy, total))
            if DENSITY:
                farm["density"] = own_raster(farm)
        out.append(farm)
    return out


def row_item(row: dict, budget: int, rng: np.random.Generator | None = None, fixed: dict | None = None,
             truth: int | None = None, points: int = 0, moments: str = "draws", leaves: tuple = cells.LEAVES_D,
             keep: np.ndarray | None = None) -> dict:
    """A PFF row as an item with its labels (`pff.data.batch`'s: the drawn *truth*'s deficit and added TI, every
    truth's, their mean and spread, the points' kinds). *points*: 0, or that many of the row's points drawn with *rng*
    (training). *keep* (default None: as said): these points of the row, in this order (`pair_items`)."""
    if keep is None:
        keep = slice(None)
        if points and len(row["points"]) > points:
            keep = np.sort(rng.choice(len(row["points"]), points, replace=False))
    item = scene_item(row_farms(row), row.get("curves", [row["table"]]), row["flow"], row["points"][keep], budget, rng,
                      fixed, moments, leaves)
    ambient = float(row["flow"][1])
    j = 0 if truth is None else truth
    item.update(kind=row["kind"][keep], deficit=row["deficit_truths"][keep, j], ti=row["ti_truths"][keep, j] - ambient,
                deficit_truths=row["deficit_truths"][keep], ti_truths=row["ti_truths"][keep] - ambient,
                deficit_mean=row["deficit_mean"][keep], deficit_std=row["deficit_std"][keep],
                ti_mean=row["ti_mean"][keep] - ambient, ti_std=row["ti_std"][keep])
    if UNCERTAIN:
        item.update(item_sets(row, UNCERTAIN, rng if rng is not None and fixed is None else None, UNCERTAIN_K))
    return item


def item_sets(row: dict, encoding: str, rng: np.random.Generator | None = None, k: int = UNCERTAIN_K) -> dict:
    """A row's wind speed and turbine type laws as the model's item sets (`pff.uncertain.encode_ws`, `encode_type`):
    ``ws_points``, ``ws_weights`` (and ``ws_vector`` for ``quantile``), ``type_points`` and ``type_weights`` (the
    farms' sets one after another) with ``type_counts``, and with `UNCERTAIN_SCALARS` ``ti_vector`` and ``wd_vector``
    (`uncertain.encode_scalar`), and with `UNCERTAIN_CORR` ``corr`` (the row's, zero without) and ``corr_open``. A row
    without laws (PFF's rows, the generator's earlier sets) states a delta at its speed, its TI, the frame's direction
    and PF15. *rng* (``random``): a showing's, None the row's fixed draws."""
    from . import uncertain

    if rng is None:
        rng = np.random.default_rng([int(row["scene_id"]), int(row.get("condition", 0)), UNCERTAIN_EVAL_STREAM])
    flow = row["flow"]
    return _sets(row.get("ws_law", _delta(float(flow[0]))), row.get("ti_law", _delta(float(flow[1]))),
                 row.get("wd_law", _delta(0.0)),
                 [f.get("type_law", _type_delta(uncertain.PF15)) for f in row_farms(row)], encoding, rng, k,
                 row.get("corr"))


def delta_sets(item: dict) -> dict:
    """The item sets of an item without laws (`collate`): deltas at its wind speed and TI, the frame's direction and
    each farm's turbine, PF15 itself or (D, hub) with PF15's specific power for the rated power (an item holds no
    power)."""
    from . import uncertain

    types = []
    for g in range(int(item["farm"].max()) + 1):
        token = int(np.flatnonzero(item["farm"] == g)[0])
        d, hub = float(item["diameter"][token]), float(item["hub"][token])
        pf15 = abs(d - uncertain.PF15[0]) < 1e-3 and abs(hub - uncertain.PF15[1]) < 1e-3
        types.append(_type_delta(uncertain.PF15 if pf15 else (d, hub, uncertain.SPECIFIC_POWER * np.pi * d * d / 4)))
    flow = item["flow"]
    return _sets(_delta(float(flow[0])), _delta(float(flow[1])), _delta(0.0), types, UNCERTAIN,
                 np.random.default_rng(UNCERTAIN_EVAL_STREAM), UNCERTAIN_K)


def _delta(value: float) -> np.ndarray:
    return np.array([0.0, value, 0.0, value, value])


def _type_delta(t: tuple) -> dict:
    from . import uncertain

    return uncertain.law_from(0, np.array([[*t, 1.0]] + [[0.0] * 4] * (uncertain.SET_MAX - 1)), np.zeros((3, 2)))


def _sets(ws_law, ti_law, wd_law, type_laws: list, encoding: str, rng, k: int, corr=None) -> dict:
    from . import uncertain

    ws = uncertain.encode_ws(ws_law, encoding, rng, k)
    types = [uncertain.encode_type(law, encoding, rng, k) for law in type_laws]
    out = {"ws_points": ws["points"], "ws_weights": ws["weights"],
           "type_points": np.concatenate([t["points"] for t in types]),
           "type_weights": np.concatenate([t["weights"] for t in types]),
           "type_counts": np.array([len(t["weights"]) for t in types]),
           # some input a law (not a delta): the gate of `CellField(uncertain_gate=True)`
           "uncertain_open": bool(any(int(law[0]) != 0 for law in (ws_law, ti_law, wd_law))
                                  or any(int(law["kind"]) != 0 for law in type_laws))}
    if "vector" in ws:
        out["ws_vector"] = ws["vector"]
    if "ti" in UNCERTAIN_SCALARS:
        out["ti_vector"] = uncertain.encode_scalar(ti_law, "ti", k)
    if "wd" in UNCERTAIN_SCALARS:
        out["wd_vector"] = uncertain.encode_scalar(wd_law, "wd", k)
    if UNCERTAIN_CORR:
        out["corr"] = np.zeros(3, np.float32) if corr is None else np.asarray(corr, np.float32)
        out["corr_open"] = bool(np.any(out["corr"] != 0.0))
    return out


def configure(settings: dict) -> None:
    """The item sets of a run's *settings* (scripts/train_cells.py's): its encoding, points, scalars and correlations,
    so every reader of a restored model builds the items it was trained on (`pff.model_cells.restore`)."""
    global UNCERTAIN, UNCERTAIN_K, UNCERTAIN_SCALARS, UNCERTAIN_CORR, DENSITY
    UNCERTAIN = settings.get("uncertain") or None
    UNCERTAIN_K = int(settings.get("uncertain_k", 16))
    UNCERTAIN_SCALARS = tuple(settings.get("uncertain_scalars", ("ws",)))
    UNCERTAIN_CORR = bool(settings.get("uncertain_corr", False))
    DENSITY = bool(settings.get("density", False))


def statement_pairs(rows: list[dict]) -> list[tuple]:
    """The paired statements among generator *rows* (``variant``, `load_gen2_part`: the paired variants of
    scripts/generate_cells.py PF_PAIRED): per pair the row of the scene as drawn (variant 0), the row of a variant
    above 0 of the same set, scene and flow condition, and the indices of the points both have (the same place
    within `PAIR_TOLERANCE_M`, row for row) outside the map farms (not `pff.data.INTERIOR_KINDS`). Kept: pairs whose
    stated upper ends of the minimum spacing differ by at least `PAIR_MIN_D` rotor diameters in some map farm and
    that share at least `PAIR_MIN_POINTS` such points."""
    first = {(r.get("set"), r["scene_id"], r["condition"]): r for r in rows if r.get("variant", 0) == 0}
    pairs = []
    for row in rows:
        base = first.get((row.get("set"), row["scene_id"], row["condition"]))
        if row.get("variant", 0) == 0 or base is None or row["points"].shape != base["points"].shape \
                or len(row["farms"]) != len(base["farms"]) or not np.array_equal(row["kind"], base["kind"]):
            continue
        moved = max((abs(a.get("spacing_high", 0.0) - b.get("spacing_high", 0.0)) / a["diameter"]
                     for a, b in zip(row["farms"], base["farms"]) if "polygon" in a and "polygon" in b), default=0.0)
        same = (np.abs(row["points"] - base["points"]).max(1) < PAIR_TOLERANCE_M) \
            & ~np.isin(row["kind"], pdata.INTERIOR_KINDS)
        if moved >= PAIR_MIN_D and same.sum() >= PAIR_MIN_POINTS:
            pairs.append((base, row, np.flatnonzero(same)))
    return pairs


def pair_items(pair: tuple, budget: int, rng: np.random.Generator, points: int = 0,
               leaves: tuple = cells.LEAVES_D) -> list[dict]:
    """The two items of a pair of `statement_pairs`: the same truth draw (common random numbers), the same points
    (*points*: 0, or that many of the shared ones drawn with *rng*) and the same cut (the first item's random one,
    as it came out within *budget*, given to the second)."""
    base, row, keep = pair
    if points and len(keep) > points:
        keep = np.sort(rng.choice(keep, points, replace=False))
    truth = int(rng.integers(min(base["n_truths"], row["n_truths"])))
    one = row_item(base, budget, rng, truth=truth, leaves=leaves, keep=keep)
    cut = {k: one["record"][k] for k in ("root_d", "leaf_d", "origin", "angle")}
    return [one, row_item(row, budget, fixed=cut, truth=truth, leaves=leaves, keep=keep)]


def parts_of(folder: Path) -> tuple[Path, Path | None, list[Path]]:
    """The base folder, the point add-on folder (None for a base) and the base's parts of the dataset *folder*."""
    import json

    meta = json.loads((Path(folder) / "meta.json").read_text())
    base, addon = (Path(folder).parent / meta["base"]["name"], Path(folder)) if "base" in meta else (Path(folder), None)
    return base, addon, sorted(base.glob("part_*.npz"))


def zone_keys(rows: list[dict], batch: dict) -> dict:
    """*batch* (`collate` of *rows*' items with every point) with the keys of PFF v1's scoring groups (scripts/train.py
    `zones`): ``owner``, ``mask``, ``listed`` (a farm without draws) and ``rings``, as `pff.data.batch` gives them."""
    f = max(len(r["draws"]) for r in rows)
    mask = np.zeros((len(rows), f), dtype=bool)
    listed = np.zeros((len(rows), f), dtype=bool)
    for i, r in enumerate(rows):
        mask[i, :len(r["draws"])] = True
        listed[i, :len(r["draws"])] = [d is None for d in r["draws"]]
    device = batch["points"].device
    return {**batch, "owner": batch["point_sample"], "mask": torch.as_tensor(mask, device=device),
            "listed": torch.as_tensor(listed, device=device), "rings": [r["rings"] for r in rows]}


# ---- the generator of the agreed definition (scripts/generate_cells.py PF_V2=1) ----

def pf15_table(data_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """PyWake's C_T table of the turbine PF15 (every farm of PFF's rows and of the generator's), as PFF's parts store
    it: from the first part of a pff_v1 data set in *data_root*."""
    for name in ("pff_v1", "pff_v1_pilot"):
        found = sorted((Path(data_root) / name).glob("part_*.npz"))
        if found:
            with np.load(found[0]) as p:
                return p["pywake_table_ws"].astype(np.float32), p["pywake_table_ct"].astype(np.float32)
    raise FileNotFoundError(f"no pff_v1 part in {data_root} for PF15's C_T table")


def gen2_parts(folder: Path, split: str) -> list[Path]:
    """The parts of the generator's data set *folder* (pff_gen2_v1) of *split* (train, val, test)."""
    return sorted((Path(folder) / split).glob("part_*.npz"))


def load_gen2_part(path: Path, table: tuple, split: int) -> list[dict]:
    """The rows of a generator part *path* (scripts/generate_cells.py `write`, PF_V2=1): one per scene and flow
    condition, with the keys `row_item`, `zone_keys` and the scorers read (PFF rows' names: ``points``, ``kind``,
    ``deficit_truths`` and ``ti_truths`` (the condition's truths), their mean and spread (ddof 1), ``n_truths``,
    ``flow`` (the condition's wind speed, TI (``condition_ti`` where the set draws it, PF_FLOW_TI), z0), ``rings``
    (exteriors), ``draws`` (None for a list), ``polygons``,
    ``table``, ``split``) and ``farms`` (`scene_item`'s, shared by the conditions) and ``statements`` (per farm: kind,
    count, the range ends and kinds, mean spacing). *table*: PF15's C_T table (`pf15_table`). Labels are float32 as
    stored, the encoding layouts views of the part's array. A set with the uncertain inputs (generate_cells.py
    PF_WS_LAW, PF_TYPE_LAW) also gives each row its ``ws_law`` and ``truth_ws`` (the condition's), ``flow``'s speed
    the law's mean, and each farm its ``type_law`` with the nominal type's diameter and hub height, its ``curve`` the
    nominal type's table in the row's ``curves`` (PF15's first, as ``table``). PF_TI_LAW: ``ti_law`` and ``truth_ti``,
    ``flow``'s TI the law's mean, and ``ti_truths`` each truth's local TI less its own ambient TI plus that mean (so the
    added TI comes out right where the scorers subtract ``flow``'s TI). PF_WD_LAW: ``wd_law`` and ``truth_wd``. With
    `DENSITY` each uncertain farm also has its ``density`` raster (`part_rasters`, else `own_raster`)."""
    from . import uncertain
    import shapely

    with np.load(path) as p:
        a = {k: p[k] for k in p.files if k not in ("truth_points", "farm_statement")}
    starts = lambda counts: np.concatenate([[0], np.cumsum(counts)])  # noqa: E731
    first_farm, first_wkb = starts(a["farm_counts"]), starts(a["farm_wkb_counts"])
    first_layout = starts(a["encoding_counts"] * a["farm_n"])
    designed = a["farm_kind"] != GEN2_KINDS.index("map")
    first_design = starts(np.where(designed, a["farm_n"], 0))
    conditions = a["condition_ws"].shape[1]
    per = a["deficit_truths"].shape[1] // conditions
    rows = []
    rasters = part_rasters(Path(path)) if DENSITY else {}
    typed = "farm_type_kind" in a
    for s in range(len(a["scene_id"])):
        farms, draws, polygons, rings, statements, curves = [], [], [], [], [], [table]
        for k in range(first_farm[s], first_farm[s + 1]):
            d, n = float(a["farm_diameter"][k]), int(a["farm_n"][k])
            polygon = shapely.from_wkb(a["farm_wkb"][first_wkb[k]:first_wkb[k + 1]].tobytes())
            kind = GEN2_KINDS[int(a["farm_kind"][k])]
            farm = {"diameter": d, "hub": PF15[1], "curve": 0, "spacing": float(a["farm_spacing_m"][k])}
            if typed:
                law = uncertain.law_from(a["farm_type_kind"][k], a["farm_type_set"][k], a["farm_type_box"][k],
                                         *((a["farm_type_marginals"][k], a["farm_type_corr"][k],
                                            bool(a["farm_type_mixed"][k])) if "farm_type_marginals" in a else ()))
                nominal = a["farm_type_nominal"][k]
                farm["type_law"] = law
                if not uncertain.is_pf15(nominal):
                    have = np.isfinite(a["farm_table_ws"][k])
                    curves.append((a["farm_table_ws"][k][have].astype(np.float32),
                                   a["farm_table_ct"][k][have].astype(np.float32)))
                    farm.update(diameter=float(nominal[0]), hub=float(nominal[1]), curve=len(curves) - 1)
            if kind == "list":
                farm["positions"] = a["design_points"][first_design[k]:first_design[k + 1]].astype(float)
                draws.append(None)
            else:
                layouts = (a["encoding_points"][first_layout[k]:first_layout[k + 1]], int(a["encoding_counts"][k]))
                farm.update(polygon=polygon, draws=layouts, spacing_high=float(a["farm_spacing_range_m"][k, 1]),
                            regularity=tuple(float(v) for v in a["farm_regularity"][k]))
                if DENSITY:  # the farm's raster (`density_rasters`), else one of its own draws
                    farm["density"] = rasters.get((int(a["scene_id"][s]), k - first_farm[s])) or own_raster(farm)
                draws.append(layouts)
            farms.append(farm)
            polygons.append(polygon)
            rings.append(np.asarray(polygon.exterior.coords))
            statements.append({"kind": kind, "n": n, "regularity": a["farm_regularity"][k].tolist(),
                               "spacing_range_d": (a["farm_spacing_range_m"][k] / d).tolist(),
                               "range_kind": a["farm_range_kind"][k].tolist(),
                               "mean_spacing_d": float(a["farm_mean_spacing_m"][k] / d)})
        p = slice(a["point_offsets"][s], a["point_offsets"][s + 1])
        for c in range(conditions):
            columns = slice(c * per, (c + 1) * per)
            deficit, ti = a["deficit_truths"][p, columns], a["ti_truths"][p, columns]
            law = a["condition_ws_law"][s, c] if "condition_ws_law" in a else None
            ti_law = a["condition_ti_law"][s, c] if "condition_ti_law" in a else None
            ambient = a["condition_ti"][s, c] if "condition_ti" in a else a["flow"][s, 1]
            extra = {}
            if ti_law is not None:  # each truth's added TI over its own ambient TI, kept over the law's mean
                ambient = np.float32(uncertain.ws_mean(ti_law))
                own = a["truth_ti"][s, columns].astype(np.float32)
                ti = (ti - own[None, :] + ambient).astype(np.float32)
                extra.update(ti_law=ti_law, truth_ti=a["truth_ti"][s, columns])
            if "condition_wd_law" in a:
                extra.update(wd_law=a["condition_wd_law"][s, c], truth_wd=a["truth_wd"][s, columns])
            if "condition_corr" in a:  # PF_CORR_LAW: the condition's rank correlations
                extra["corr"] = a["condition_corr"][s, c]
            rows.append({"scene_id": int(a["scene_id"][s]), "condition": c, "split": split, "n_truths": per,
                         "variant": int(a["scene_variant"][s]) if "scene_variant" in a else 0,
                         "flow": np.array([a["condition_ws"][s, c] if law is None else uncertain.ws_mean(law),
                                           ambient, a["flow"][s, 2]], np.float32),
                         "points": a["points"][p], "kind": a["kind"][p].astype(np.int64),
                         "deficit_truths": deficit, "ti_truths": ti,
                         "deficit_mean": deficit.mean(1), "deficit_std": deficit.std(1, ddof=1),
                         "ti_mean": ti.mean(1), "ti_std": ti.std(1, ddof=1),
                         "farms": farms, "draws": draws, "polygons": polygons, "rings": rings, "table": table,
                         "statements": statements,
                         **({"ws_law": law, "truth_ws": a["truth_ws"][s, columns]} if law is not None else {}),
                         **({"curves": curves} if typed else {}), **extra})
    return rows


def part_rasters(path: Path) -> dict:
    """The stored density rasters of generator part *path* (scripts/density_rasters.py: <set>_density/<split>/
    density_<part>.npz beside the set's folder), (scene id, farm index in the scene) to its sparse raster; {} if none."""
    target = path.parent.parent.with_name(f"{path.parent.parent.name}_density") / path.parent.name / f"density_{path.stem}.npz"
    if not target.exists():
        return {}
    with np.load(target) as z:
        r = {k: z[k] for k in z.files}
    return {(int(r["scene_id"][i]), int(r["farm"][i])): {
        "origin": tuple(r["origin"][i]), "pixel": float(r["pixel"][i]), "shape": tuple(r["shape"][i]),
        "index": r["index"][r["offsets"][i]:r["offsets"][i + 1]], "rho": r["rho"][r["offsets"][i]:r["offsets"][i + 1]]}
        for i in range(len(r["scene_id"]))}


def own_raster(farm: dict) -> dict:
    """A farm's density raster of its own draws (`cells.density_from_draws`, `DENSITY_PIXEL_D` diameters, sparse)."""
    pixel = DENSITY_PIXEL_D * float(farm["diameter"])
    x0, y0, x1, y1 = farm["polygon"].bounds
    return cells.sparse_raster(cells.density_from_draws(farm["draws"], pixel, (x0 - pixel, y0 - pixel, x1 + pixel,
                                                                               y1 + pixel)))
