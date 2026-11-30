"""Turbine-level samples from WakeData's generated field data (`fields_v*`).

A sample is one row (one flow, its query points) with one of the row's simulated neighbour
layouts: its turbines (wind frame, m), each turbine's type (its farm's turbine), and at the
row's points the deficit 1 - U / U_free(z) and, where the data has TI (fields_v4 on), the
added TI (local minus ambient) of that layout. Training rows have one layout; validation
and test rows four (the same points), i.e. four exact samples.

Everything stays in host memory; `Samples.batch` gathers a batch as torch tensors.

For sets with many points per row (WakeData fields_v27_stock_final: 2 048, 19 Nov) `load` takes ``held_points``
(the rows with several layouts, validation and test, keep a fixed subset of that many points, seeded by
`HELD_POINTS_SEED`, scene id and condition only, so every model is scored on the same points) and ``compact`` (the
labels of each row only for its simulated layouts, flat: ``deficit_flat``, ``ti_flat`` and ``label_start`` in place
of ``deficit_layouts`` and ``ti_layouts``, a quarter of the memory for training rows). `Samples.batch` takes
``points`` and ``rng``: that many of a row's points drawn at random (uniform, without replacement) on each call.
Both default off and the arrays and batches are then those of every run so far. ``stored`` (19 Nov, WakeField3D
report/data_scaling.md, default 0: off) makes a training row keep the fixed nested `stored_subset` of its points first,
as if the set had stored only that many (the points arm of the limited-data study).
"""

from __future__ import annotations

import ctypes
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# Turbine type: these columns of the farm descriptions (WakeData wakedata/farms.py COLUMNS).
TYPE_COLUMNS = ("diameter", "hub_height", "ct_nominal", "ct_idle", "ws_cutin", "ws_cutout", "ws_rated", "c_pr")
# Only the rotor's geometry: with C_T tables of sampled knots (WakeData WD_CURVE_SAMPLES=1) PyWake gets
# the knots, the diameter and the hub height; the other six columns come from the full curve.
GEOMETRY_TYPE_COLUMNS = ("diameter", "hub_height")
# With ``curves``: each farm's C_T at these inflow speeds (m/s) appended to its type
# (``farm_ct``, WakeData scripts/add_curves.py): the eight columns do not fix a
# turbine's C_T curve, which sets its wakes' strength.
CT_FEATURE_WS = np.array([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 21, 25], dtype=np.float64)
ROW_KEYS = ("flow", "farm", "farm_mask", "scene_id", "layouts", "turbine_counts")
REQUIRED = ROW_KEYS + ("points", "deficit_layouts", "point_offsets", "turbine_points", "turbine_farm")
# With ``curves`` one of TABLE_CURVES: each farm's C_T table (WakeData add_curves.py WD_CT_TABLE=1), its
# (speed, C_T) rows, once per scene and farm: ``curve_ws``, ``curve_ct`` (curves, K) and
# ``curve_count`` (curves,), and ``farm_curve`` (rows, farm slots) the curve of each farm (-1: none).
CURVE_KEYS = ("curve_ws", "curve_ct", "curve_count", "farm_curve")
TABLE_CURVES = ("set", "lookup", "settf", "interp", "ratio_grid")  # the model's encodings of the C_T tables
HELD_POINTS_SEED = 20261119  # `load(held_points=...)`: the fixed subset of a held row's points, the same for every model
STORED_POINTS_SEED = 20261120  # `stored_subset`: the fixed points a training row keeps (WakeField3D WF_STORED_POINTS)


def held_subset(scene_id: int, condition: int, n: int, k: int) -> np.ndarray:
    """The sorted indices of the fixed *k* of a held row's *n* points (all of them when *n* <= *k*), drawn from the
    stream ``[HELD_POINTS_SEED, scene_id, condition]``: the data alone decides them."""
    if n <= k:
        return np.arange(n)
    return np.sort(np.random.default_rng([HELD_POINTS_SEED, int(scene_id), int(condition)]).choice(n, k, replace=False))


def stored_subset(scene_id: int, n: int, k: int) -> np.ndarray:
    """The sorted indices of the fixed *k* of a training row's *n* points that `Samples.batch` (``stored``) keeps (all of
    them when *n* <= *k*): the first *k* of one permutation from the stream ``[STORED_POINTS_SEED, scene_id]``, so the
    subsets are nested over *k* (512 within 2 048 within 16 384) and the data alone decides them. Rows of one scene
    share the positions (their points differ)."""
    if n <= k:
        return np.arange(n)
    return np.sort(np.random.default_rng([STORED_POINTS_SEED, int(scene_id)]).permutation(n)[:k])


def _part_points(p, n: int, label_key: str, ti_key: str, kinds: bool, held_points: int, compact: bool) -> dict:
    """The point arrays of the first *n* rows of part *p* for `load`: ``points``, ``kind``, the labels (``deficit_layouts``
    and ``ti_layouts``, or compact ``deficit_flat``, ``ti_flat`` and the rows' ``label_count``) and the rows' point
    counts ``point_offsets`` (differences), with *held_points* the held rows' fixed subsets."""
    offsets = p["point_offsets"][:n + 1]
    deficit = p[label_key][:offsets[-1]]
    ti = p[ti_key][:offsets[-1]] if ti_key in p.files else np.full_like(deficit, np.nan)
    points = p["points"][:offsets[-1]]
    kind = p["kind"][:offsets[-1]] if kinds else None
    layouts = p["layouts"][:n].astype(np.int64)
    if held_points:
        conditions = p["condition"][:n]
        keep = np.concatenate([offsets[r] + (held_subset(p["scene_id"][r], conditions[r], offsets[r + 1] - offsets[r],
                                                         held_points) if layouts[r] > 1
                                             else np.arange(offsets[r + 1] - offsets[r])) for r in range(n)])
        counts = np.diff(offsets).astype(np.int64)
        counts = np.where(layouts > 1, np.minimum(counts, held_points), counts)
        points, deficit, ti = points[keep], deficit[keep], ti[keep]
        kind = kind[keep] if kinds else None
    else:
        counts = np.diff(offsets).astype(np.int64)
    out = {"points": points, "point_offsets": counts, **({"kind": kind} if kinds else {})}
    if not compact:
        return {**out, "deficit_layouts": deficit, "ti_layouts": ti}
    starts = np.concatenate([[0], np.cumsum(counts)])
    blocks = [(starts[r], starts[r + 1], layouts[r]) for r in range(n)]  # each row's layouts, layout-major
    return {**out, "label_count": counts * layouts,
            "deficit_flat": np.concatenate([deficit[a:b, :L].T.ravel() for a, b, L in blocks]) if n else deficit[:0, 0],
            "ti_flat": np.concatenate([ti[a:b, :L].T.ravel() for a, b, L in blocks]) if n else ti[:0, 0]}


def load(root: Path, names: str, limit: int = 0, curves: bool | str = False, label: str = "deficit",
         speeds: bool = False, kinds: bool = False, held_points: int = 0, compact: bool = False) -> tuple[dict, dict]:
    """Folders under *root* joined by "+", concatenated (``limit``: the first rows of each).
    Parts without turbines (not yet through add_geometry.py) are an error; with *curves*
    True, parts without ``farm_ct`` (add_curves.py) too, with *curves* one of `TABLE_CURVES` parts
    without its C_T tables (add_curves.py WD_CT_TABLE=1). *label* (default "deficit": PyWake's
    ``deficit_layouts`` and ``ti_layouts``): another label's arrays ``<label>_layouts`` and, with "deficit"
    replaced by "ti" in its name, its TI (WakeData's fields_rans_v3_stock: ``deficit_rans`` reads
    ``deficit_rans_layouts`` and ``ti_rans_layouts``), returned under the default names. *speeds*: also
    PyWake's ``turbine_speed_ratio`` (WS_eff over the free hub speed, aligned with ``turbine_points``; WakeData
    add_turbine_speeds.py), parts without it an error. *kinds*: also each point's ``kind`` (WakeData
    generate_fields.py's point kind code, aligned with ``points``), parts without it an error. *held_points* and
    *compact*: see the module (default off: the arrays of every run so far). With more than one folder (25 Nov,
    WF_SOURCES) also ``source`` (rows,) int64: the index of each row's folder in *names*, so the model can tell
    the sets apart (`Samples.batch` ``source`` and ``point_source``); one folder: no ``source``, as before."""
    table = curves in TABLE_CURVES
    samples = bool(curves) and not table
    label_key, ti_key = f"{label}_layouts", f"{label.replace('deficit', 'ti', 1)}_layouts"
    keys = (REQUIRED[:-4] + ("deficit_flat", "ti_flat", "label_count") + REQUIRED[-3:] if compact
            else REQUIRED + ("ti_layouts",))
    out: dict[str, list] = {k: [] for k in keys + (("farm_ct",) if samples else ())
                            + (CURVE_KEYS if table else ()) + (("turbine_speed_ratio",) if speeds else ())
                            + (("kind",) if kinds else ()) + (("source",) if "+" in names else ())}
    meta, n_curves = None, 0
    for folder_index, name in enumerate(names.split("+")):
        folder = root / name
        meta = meta or json.loads((folder / "meta.json").read_text())
        rows = 0
        for path in sorted(folder.glob("part_*.npz")):
            with np.load(path) as p:
                missing = [k for k in REQUIRED if k not in p.files]
                if missing:
                    raise ValueError(f"{path}: no {missing} (run WakeData scripts/add_geometry.py)")
                if label_key not in p.files:
                    raise ValueError(f"{path}: no label {label_key}")
                if samples and "farm_ct" not in p.files:
                    raise ValueError(f"{path}: no farm_ct (run WakeData scripts/add_curves.py)")
                if table and "farm_ct_table" not in p.files:
                    raise ValueError(f"{path}: no farm_ct_table (run WakeData scripts/add_curves.py, WD_CT_TABLE=1)")
                if speeds and "turbine_speed_ratio" not in p.files:
                    raise ValueError(f"{path}: no turbine_speed_ratio (run WakeData scripts/add_turbine_speeds.py)")
                if kinds and "kind" not in p.files:
                    raise ValueError(f"{path}: no point kind")
                n = len(p["flow"]) if not limit else min(len(p["flow"]), limit - rows)
                n_points = int(p["point_offsets"][n])
                n_turbines = int(p["turbine_counts"][:n].sum())
                for k in ROW_KEYS:
                    out[k].append(p[k][:n])
                if samples:  # C_T on CT_FEATURE_WS from the stored grid
                    grid, ct = p["ct_ws"].astype(np.float64), p["farm_ct"][:n]
                    at = np.searchsorted(grid, CT_FEATURE_WS)
                    out["farm_ct"].append(ct[..., at])
                if table:  # the rows of a scene share their farms' tables: kept once
                    _, first, inverse = np.unique(p["scene_id"][:n], return_index=True, return_inverse=True)
                    count = p["farm_ct_table_n"][:n]
                    if not np.array_equal(count[first][inverse], count):
                        raise ValueError(f"{path}: rows of one scene with different C_T tables")
                    have = count[first] > 0
                    index = np.full(have.shape, -1, dtype=np.int64)
                    index[have] = n_curves + np.arange(int(have.sum()))
                    n_curves += int(have.sum())
                    out["farm_curve"].append(index[inverse])
                    out["curve_ws"].append(p["farm_ct_table_ws"][:n][first][have])
                    out["curve_ct"].append(p["farm_ct_table"][:n][first][have])
                    out["curve_count"].append(count[first][have].astype(np.int64))
                if held_points or compact:  # `_part_points`: the held rows' fixed subsets, compact labels
                    for k, v in _part_points(p, n, label_key, ti_key, kinds, held_points, compact).items():
                        out[k].append(v)
                else:
                    out["points"].append(p["points"][:n_points])
                    if kinds:
                        out["kind"].append(p["kind"][:n_points])
                    out["deficit_layouts"].append(p[label_key][:n_points])
                    out["ti_layouts"].append(p[ti_key][:n_points] if ti_key in p.files
                                             else np.full_like(p[label_key][:n_points], np.nan))
                    out["point_offsets"].append(np.diff(p["point_offsets"][:n + 1]))
                out["turbine_points"].append(p["turbine_points"][:n_turbines])
                out["turbine_farm"].append(p["turbine_farm"][:n_turbines])
                if speeds:
                    out["turbine_speed_ratio"].append(p["turbine_speed_ratio"][:n_turbines])
                if "source" in out:
                    out["source"].append(np.full(n, folder_index, dtype=np.int64))
                rows += n
            if limit and rows >= limit:
                break
    # Key by key, each list freed as soon as it is joined: the peak is the parts plus one key's copy, not two
    # copies of everything (v11-v18 together did not fit 180 GB the old way, 28 Oct). Values unchanged.
    width = max(v.shape[1] for v in out["curve_ws"]) if table else 0  # one table width (NaN padded)
    arrays = {}
    for k in list(out):
        parts = out.pop(k)
        if k in ("curve_ws", "curve_ct"):
            parts = [np.pad(v, ((0, 0), (0, width - v.shape[1])), constant_values=np.nan) for v in parts]
        arrays[k] = _join(parts) if compact else np.concatenate(parts)
        del parts
    arrays["point_offsets"] = np.concatenate([[0], np.cumsum(arrays["point_offsets"])]).astype(np.int64)
    if compact:  # each row's first label (layout 0's first point) in the flat labels
        arrays["label_start"] = np.concatenate([[0], np.cumsum(arrays.pop("label_count"))[:-1]]).astype(np.int64)
    return arrays, meta


# glibc's `malloc_trim` (None elsewhere). The parts are a few MB each and glibc keeps them in its heap, interleaved
# key by key, so freeing one key's parts returns nothing to the system until the heap is trimmed.
_MALLOC_TRIM = getattr(ctypes.CDLL(None), "malloc_trim", None)
TRIM_BYTES = 1 << 30  # `_join`: the heap is trimmed after every GiB of freed parts


def _join(parts: list) -> np.ndarray:
    """`np.concatenate` of *parts*, each part freed once copied (`load(compact=True)`): the joined array's pages are
    committed as they are written, and the heap is trimmed every `TRIM_BYTES` of freed parts, so the peak is the parts
    plus about a GiB, not plus the whole key (without the trims it was nearly the parts twice: fields_v27_stock_final
    did not fit 180 GB, job 89175, 19 Nov)."""
    out = np.empty((sum(len(v) for v in parts),) + parts[0].shape[1:], dtype=np.result_type(*parts))
    at = freed = 0
    for i in range(len(parts)):
        out[at:at + len(parts[i])] = parts[i]
        at += len(parts[i])
        freed += parts[i].nbytes
        parts[i] = None
        if _MALLOC_TRIM is not None and freed >= TRIM_BYTES:
            _MALLOC_TRIM(0)
            freed = 0
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)
    return out


@dataclass
class Scaler:
    """Standardisation of the turbine types and the flow (ws, TI)."""

    type_mean: np.ndarray
    type_std: np.ndarray
    flow_mean: np.ndarray
    flow_std: np.ndarray

    def state(self) -> dict:
        return {k: v.tolist() for k, v in self.__dict__.items()}

    @classmethod
    def from_state(cls, state: dict) -> "Scaler":
        return cls(**{k: np.asarray(v, dtype=np.float32) for k, v in state.items()})


class Samples:
    """The (row, layout) samples of loaded field data; `columns` names the farm columns, *type_columns*
    those of them in each turbine's type (default `TYPE_COLUMNS`)."""

    def __init__(self, arrays: dict, columns: list[str], type_columns: tuple = TYPE_COLUMNS):
        self.a = arrays
        index = [columns.index(c) for c in type_columns]
        self.types = arrays["farm"][..., index].astype(np.float32)  # (R, F, len(type_columns))
        if "farm_ct" in arrays:  # (R, F, 8 + len(CT_FEATURE_WS)); empty slots 0
            self.types = np.concatenate([self.types, np.nan_to_num(arrays["farm_ct"]).astype(np.float32)], axis=-1)
        for k in ("curve_ws", "curve_ct"):  # the C_T tables' padding: 0 (masked by curve_count in the model)
            if k in arrays:
                np.nan_to_num(arrays[k], copy=False)
        counts = arrays["turbine_counts"]  # (R, L)
        self.turbine_start = np.concatenate([[0], np.cumsum(counts.ravel())[:-1]]).reshape(counts.shape)
        rows, layouts = np.nonzero(counts > 0)
        self.row, self.layout = rows, layouts
        self.held = arrays["layouts"][rows] > 1
        self.test = self.held & (arrays["scene_id"][rows] % 2 == 1)
        self.val = self.held & ~self.test

    def splits(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample indices: train (rows with one layout), validation and test (rows of the
        scenes simulated with several layouts, by scene id; every layout a sample)."""
        return np.flatnonzero(~self.held), np.flatnonzero(self.val), np.flatnonzero(self.test)

    def fit_scaler(self, train: np.ndarray) -> Scaler:
        rows = np.unique(self.row[train])
        types = self.types[rows][self.a["farm_mask"][rows]]
        flow = self.a["flow"][rows][:, :2]
        spread = lambda v: np.where(v.std(0) < 1e-6, 1.0, v.std(0)).astype(np.float32)  # noqa: E731
        return Scaler(types.mean(0).astype(np.float32), spread(types), flow.mean(0).astype(np.float32), spread(flow))

    def batch(self, samples: np.ndarray, scaler: Scaler, device: str, points: int = 0,
              rng: np.random.Generator | None = None, stored: int = 0, small: tuple | None = None) -> dict:
        """Turbines and points of *samples*, concatenated, with their sample index.

        ``turbine_xy`` (T, 2) m, ``diameter``, ``hub`` (T,) m, ``types`` (T, 8) scaled,
        ``turbine_sample`` (T,); ``points`` (P, 3) m, ``point_sample`` (P,); ``deficit``,
        ``added_ti`` (P,) (NaN without TI); ``flow`` (B, 2) scaled, ``ws``, ``ti`` (B,) raw.
        With the C_T tables (``load(curves=...)`` one of `TABLE_CURVES`), one per sample and farm with turbines in it:
        ``curve_ws``, ``curve_ct`` (C, K) (0 beyond ``curve_count`` (C,) rows), ``curve_hub`` (C,)
        ``curve_sample`` (C,), and ``turbine_curve`` (T,) each turbine's curve. ``turbine_group`` (T,): an id of
        each turbine's (sample, farm), increasing with the sample (the model's farm tokens, ``pair_tiers``).
        *points* > 0 (WF_TRAIN_POINTS): of a row with more points that many, drawn from *rng* uniformly without
        replacement (in their stored order), on every call; default 0: every point. *stored* > 0 (WF_STORED_POINTS):
        first a row with more points keeps the fixed `stored_subset` of that many, from which *points* draws (all of
        them without *points*); default 0: every stored point. *small* ``(share, level)`` (WF_SMALL_DRAW, with
        *points*, no *stored*): that share of a row's *points* drawn from its points whose deficit (the sample's layout)
        is below *level* in magnitude, the rest from the others (all of one kind and the rest from the other when a row
        has too few); default None: the uniform draw."""
        a = self.a
        rows, layouts = self.row[samples], self.layout[samples]
        t_start, t_count = self.turbine_start[rows, layouts], a["turbine_counts"][rows, layouts]
        t_index = np.concatenate([np.arange(s, s + c) for s, c in zip(t_start, t_count)])
        t_sample = np.repeat(np.arange(len(samples)), t_count)
        types = self.types[rows[t_sample], a["turbine_farm"][t_index]]
        p_start, p_end = a["point_offsets"][rows], a["point_offsets"][rows + 1]
        if stored:
            pools = [s + stored_subset(a["scene_id"][r], e - s, stored) for r, s, e in zip(rows, p_start, p_end)]
            picks = [pool[np.sort(rng.choice(len(pool), points, replace=False))] if points and len(pool) > points
                     else pool for pool in pools]
            p_index = np.concatenate(picks)
            p_sample = np.repeat(np.arange(len(samples)), [len(p) for p in picks])
        elif points:
            draw = ((lambda r, lay, s, e: s + self._small_draw(r, lay, s, e, points, rng, *small)) if small else
                    (lambda r, lay, s, e: s + np.sort(rng.choice(e - s, points, replace=False))))
            p_index = np.concatenate([draw(r, lay, s, e) if e - s > points else np.arange(s, e)
                                      for r, lay, s, e in zip(rows, layouts, p_start, p_end)])
            p_sample = np.repeat(np.arange(len(samples)), np.minimum(p_end - p_start, points))
        else:
            p_index = np.concatenate([np.arange(s, e) for s, e in zip(p_start, p_end)])
            p_sample = np.repeat(np.arange(len(samples)), p_end - p_start)
        p_layout = layouts[p_sample]
        flow = a["flow"][rows][:, :2]
        out = {"turbine_xy": a["turbine_points"][t_index], "diameter": types[:, 0], "hub": types[:, 1],
               "types": (types - scaler.type_mean) / scaler.type_std, "turbine_sample": t_sample,
               "points": a["points"][p_index], "point_sample": p_sample,
               **({"deficit": a["deficit_layouts"][p_index, p_layout],
                   "added_ti": a["ti_layouts"][p_index, p_layout] - flow[p_sample, 1]} if "label_start" not in a else
                  self._compact_labels(rows, p_sample, p_layout, p_index, p_start, p_end, flow)),
               "flow": (flow - scaler.flow_mean) / scaler.flow_std, "ws": flow[:, 0], "ti": flow[:, 1],
               "turbine_group": t_sample * a["farm"].shape[1] + a["turbine_farm"][t_index]}
        if "turbine_speed_ratio" in a:  # load(speeds=True): PyWake's WS_eff / free hub speed (T,)
            out["turbine_speed_ratio"] = a["turbine_speed_ratio"][t_index]
        if "source" in a:  # load of several folders: each sample's and each point's folder index (WF_SOURCES)
            out["source"], out["point_source"] = a["source"][rows], a["source"][rows][p_sample]
        if "farm_curve" in a:
            slots = a["farm_curve"].shape[1]
            pairs, turbine_curve = np.unique(t_sample * slots + a["turbine_farm"][t_index], return_inverse=True)
            c_sample, c_farm = pairs // slots, pairs % slots
            curve = a["farm_curve"][rows[c_sample], c_farm]
            if (curve < 0).any():
                raise ValueError("a turbine's farm has no C_T table")
            out.update(curve_ws=a["curve_ws"][curve], curve_ct=a["curve_ct"][curve], curve_count=a["curve_count"][curve],
                       curve_hub=self.types[rows[c_sample], c_farm, 1], curve_sample=c_sample,
                       turbine_curve=turbine_curve)
        return {k: torch.as_tensor(np.ascontiguousarray(v), device=device,
                                   dtype=torch.long if k.endswith("sample") or k in ("curve_count", "turbine_curve",
                                                                                     "turbine_group", "source",
                                                                                     "point_source")
                                   else torch.float32)
                for k, v in out.items()}

    def _compact_labels(self, rows, p_sample, p_layout, p_index, p_start, p_end, flow) -> dict:
        """``deficit`` and ``added_ti`` of the points from `load(compact=True)`'s flat labels: a row's layouts follow
        each other from its ``label_start``, each over all the row's points."""
        a = self.a
        at = a["label_start"][rows][p_sample] + p_layout * (p_end - p_start)[p_sample] + (p_index - p_start[p_sample])
        return {"deficit": a["deficit_flat"][at], "added_ti": a["ti_flat"][at] - flow[p_sample, 1]}

    def _small_draw(self, row: int, layout: int, s: int, e: int, points: int, rng: np.random.Generator,
                    share: float, level: float) -> np.ndarray:
        """`batch`'s *small* draw for one row: *points* of its offsets 0 .. e - s, a *share* of them among the points
        whose deficit (*layout*) is below *level* in magnitude, sorted."""
        a = self.a
        deficit = (a["deficit_flat"][a["label_start"][row] + layout * (e - s) + np.arange(e - s)]
                   if "label_start" in a else a["deficit_layouts"][s:e, layout])
        is_small = np.abs(deficit) < level
        small, other = np.flatnonzero(is_small), np.flatnonzero(~is_small)
        k = min(max(int(round(share * points)), points - len(other)), len(small))
        return np.sort(np.concatenate([rng.choice(small, k, replace=False),
                                       rng.choice(other, points - k, replace=False)]))


def rans_ct_fix(arrays: dict, meta: dict, path: Path, ct: float = 0.05) -> int:
    """report/rans_finetune_plan.md Section 30 (WF_RANS_CT_FIX): in a RANS field set loaded with C_T tables, the
    farms of *path*'s ``farms`` ([hand-over group, farm slot], ...) get the constant C_T *ct* in their tables (their
    knot speeds kept), so the inputs match RANS-AWF, which ran them without thrust (0.05: Paul's explanation, an
    assumption). Each RANS row is one scene with its own tables. Returns the farms changed."""
    farms = json.loads(Path(path).read_text())["farms"]
    row_of = {int(g): i for i, g in enumerate(meta["rans_groups"][:len(arrays["farm_curve"])])}
    changed = 0
    for group, farm in farms:
        if group not in row_of:
            continue
        c = int(arrays["farm_curve"][row_of[group], farm])
        if c < 0:
            raise ValueError(f"WF_RANS_CT_FIX: case {group} farm {farm} has no C_T table")
        arrays["curve_ct"][c, :int(arrays["curve_count"][c])] = ct
        changed += 1
    return changed


def rans_hard_cut(arrays: dict, meta: dict, path: Path) -> int:
    """report/rans_finetune_plan.md Section 35 (WF_RANS_HARD_CUT): Paul's corrected RANS-LUT switches each turbine off
    (ct_star 0) below its type's cut-in and above its cut-out (the first and last power-table knot with power > 0), while
    the hand-over's C_T tables carry a standstill C_T (0.03-0.09) there. In the field set's rows of *path*'s ``cases``
    ({hand-over group: {farm slot: [cut_in, cut_out]}}, scripts/rans_v4_cut_tables.py) every C_T knot outside
    [cut_in, cut_out] is set to 0, so the inputs carry the convention the labels were made with. Between the last
    zero knot and cut-in the linear table ramps over one knot step (the tables' own resolution). Returns the farms
    changed."""
    cases = json.loads(Path(path).read_text())["cases"]
    row_of = {int(g): i for i, g in enumerate(meta["rans_groups"][:len(arrays["farm_curve"])])}
    changed = 0
    for group, farms in cases.items():
        if int(group) not in row_of:
            continue
        for farm, cut in farms.items():
            if cut is None:  # a type that never runs: its table is C_T 0 throughout already (rans_v4_cut_tables.py)
                continue
            cut_in, cut_out = cut
            c = int(arrays["farm_curve"][row_of[int(group)], int(farm)])
            if c < 0:
                raise ValueError(f"WF_RANS_HARD_CUT: case {group} farm {farm} has no C_T table")
            n = int(arrays["curve_count"][c])
            ws = arrays["curve_ws"][c, :n]
            arrays["curve_ct"][c, :n][(ws < cut_in) | (ws > cut_out)] = 0.0
            changed += 1
    return changed


def nearest_turbine_distance(batch: dict) -> torch.Tensor:
    """``(P,)`` horizontal distance from each point to the nearest turbine of its sample, in
    that turbine's rotor diameters (the near-wake weighting and the scores by distance)."""
    points, ps = batch["points"], batch["point_sample"]
    xy, ts, d = batch["turbine_xy"], batch["turbine_sample"], batch["diameter"]
    out = torch.full((len(points),), float("inf"), device=points.device)
    for k in torch.unique(ps).tolist():
        p_idx, t_idx = torch.nonzero(ps == k).squeeze(1), torch.nonzero(ts == k).squeeze(1)
        if len(t_idx):
            out[p_idx] = (torch.cdist(points[p_idx, :2], xy[t_idx]) / d[t_idx][None, :]).min(1).values
    return out


def rotor_zone(points: torch.Tensor, point_sample: torch.Tensor, turbine_xy: torch.Tensor,
               turbine_sample: torch.Tensor, diameter: torch.Tensor, hub: torch.Tensor,
               reach_d: float = 1.0) -> torch.Tensor:
    """``(P,)`` bool: the point is within *reach_d* rotor diameters behind a rotor plane of its
    sample (0 < dx < reach_d D) and within *reach_d* D of that rotor's axis (dy and the height
    above or below the hub together), where every engineering wake starts with a step."""
    out = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    for k in torch.unique(point_sample).tolist():
        p_idx, t_idx = torch.nonzero(point_sample == k).squeeze(1), torch.nonzero(turbine_sample == k).squeeze(1)
        if not len(t_idx):
            continue
        p, d = points[p_idx], diameter[t_idx][None, :]
        dx = (p[:, None, 0] - turbine_xy[t_idx][None, :, 0]) / d
        dy = (p[:, None, 1] - turbine_xy[t_idx][None, :, 1]) / d
        dz = (p[:, None, 2] - hub[t_idx][None, :]) / d
        out[p_idx] = ((dx > 0) & (dx < reach_d) & (dy * dy + dz * dz < reach_d * reach_d)).any(1)
    return out
