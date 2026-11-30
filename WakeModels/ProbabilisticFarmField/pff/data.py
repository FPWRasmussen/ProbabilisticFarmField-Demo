"""The v0 training data (scripts/generate_v0.py parts) for the model (pff/model.py): scenes in memory and batches of
scenes with one truth each.

A batch holds only what the model is given (the weighted sets, the position fields, the outlines and the points, all
from the statement and its encoding) and, apart, the labels: the chosen truth's deficit and added TI (local TI less the
ambient TI), and for scoring every truth of the scene, their mean and spread. Nothing a truth placed reaches the model
inputs: the generator's leak tests check that for the stored arrays.

Items of the weighted sets (`ITEMS`): the scene's wind speed at 100 m, ambient TI and wind direction relative to the row's
frame, and each farm's turbine count. Every set is a list of (value, probability) rows (`statements.weighted_set`).

Point add-ons (5 Nov, scripts/generate_interior.py): a folder whose meta.json names a ``base`` dataset holds more
labelled points for every row of the base, part by part under the base's part names; `load` of the add-on gives the
base's rows with those points appended (kinds `INTERIOR_KINDS`).

Atoms add-ons (6 Nov, scripts/generate_edge_atoms.py, PF_EDGE_ATOMS): a folder of the same kind holding every row's
position fields again in the edge-aware columns (`statements.EDGE_COLUMNS`); `load` with *atoms* gives the rows with
their atoms replaced (`replace_atoms`), and `batch` passes the extra columns on as ``atom_shape``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

ITEMS = ("ws", "ti", "wd", "count")  # set items: the three scene items in their stored order, then the farm count
SCENE_ITEMS = 3
SPLITS = ("train", "validation", "test")
INTERIOR_KINDS = (7, 8)  # the add-on's points: 7 inside a layout-law farm's outline, 8 in the band around it
ADDON_KEYS = ("deficit_truths", "ti_truths", "deficit_mean", "deficit_std", "ti_mean", "ti_std")  # per point


def _cuts(counts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(np.asarray(counts).ravel())]).astype(np.int64)


# The part arrays a loaded row needs (`load_part` reads only these: the encoding layouts and records stay on disk)
KEYS = ("scene_id", "farm_mask", "point_offsets", "scene_set_counts", "scene_set", "count_set_counts", "count_set",
        "atom_counts", "atoms", "boundary_counts", "boundary_points", "outline", "centroid", "log_area",
        "position_kind", "count_kind", "flow", "points", "kind", "split", "n_truths", "deficit_truths", "ti_truths",
        "deficit_mean", "deficit_std", "ti_mean", "ti_std")


def load_part(path: Path) -> list[dict]:
    """Every row (scene and flow condition) of the part *path*, each a dict of numpy arrays."""
    with np.load(path) as p:
        a = {k: p[k] for k in KEYS}
        condition = p["condition"] if "condition" in p.files else np.zeros(len(a["scene_id"]), dtype=np.int8)
    slots = a["farm_mask"].shape[1]
    points, sets = _cuts(np.diff(a["point_offsets"])), _cuts(a["scene_set_counts"])
    counts, atoms, rings = _cuts(a["count_set_counts"]), _cuts(a["atom_counts"]), _cuts(a["boundary_counts"])
    rows = []
    for s in range(len(a["scene_id"])):
        f = int(a["farm_mask"][s].sum())
        p = slice(points[s], points[s + 1])
        farms = range(s * slots, s * slots + f)
        n = int(a["n_truths"][s])
        rows.append({
            "scene_id": int(a["scene_id"][s]), "condition": int(condition[s]), "split": int(a["split"][s]),
            "n_truths": n,
            "scene_sets": [a["scene_set"][sets[s * SCENE_ITEMS + i]:sets[s * SCENE_ITEMS + i + 1]]
                           for i in range(SCENE_ITEMS)],
            "count_sets": [a["count_set"][counts[k]:counts[k + 1]] for k in farms],
            "atoms": [a["atoms"][atoms[k]:atoms[k + 1]] for k in farms],
            "rings": [a["boundary_points"][rings[k]:rings[k + 1]] for k in farms],
            "outline": a["outline"][s, :f], "centroid": a["centroid"][s, :f], "log_area": a["log_area"][s, :f],
            "position_kind": a["position_kind"][s, :f], "count_kind": a["count_kind"][s, :f],
            "flow": a["flow"][s], "points": a["points"][p], "kind": a["kind"][p],
            "deficit_truths": a["deficit_truths"][p, :n].copy(), "ti_truths": a["ti_truths"][p, :n].copy(),
            "deficit_mean": a["deficit_mean"][p], "deficit_std": a["deficit_std"][p],
            "ti_mean": a["ti_mean"][p], "ti_std": a["ti_std"][p]})
    return rows


def load(folder: Path, atoms: Path | None = None) -> tuple[list[dict], dict]:
    """Every row of the parts in *folder* (`load_part`) and the folder's meta.json. For a point add-on (meta
    ``base``): the base's rows (base folder beside *folder*) with the add-on's points appended (`append_points`).
    *atoms*: an atoms add-on of the same base, every row's atoms replaced by its (`replace_atoms`, meta
    ``atoms_addon``)."""
    meta = json.loads((Path(folder) / "meta.json").read_text())
    if "base" in meta:
        base = Path(folder).parent / meta["base"]["name"]
        parts = sorted(base.glob("part_*.npz"))
        rows_of = lambda path: append_points(load_part(path), Path(folder) / path.name)  # noqa: E731
        meta = {**json.loads((base / "meta.json").read_text()), "addon": meta}
    else:
        parts = sorted(Path(folder).glob("part_*.npz"))
        rows_of = load_part
    if atoms is None:
        return [row for path in parts for row in rows_of(path)], meta
    rows = [row for path in parts for row in replace_atoms(rows_of(path), Path(atoms) / path.name)]
    return rows, {**meta, "atoms_addon": json.loads((Path(atoms) / "meta.json").read_text())}


def replace_atoms(rows: list[dict], path: Path) -> list[dict]:
    """*rows* (one base part's) with every farm's atoms replaced by those of the atoms add-on part *path* (scene,
    condition and atom counts per farm checked: the same farms, slot by slot)."""
    with np.load(path) as p:
        a = {k: p[k] for k in ("scene_id", "condition", "atom_counts", "atoms")}
    if not (np.array_equal(a["scene_id"], [r["scene_id"] for r in rows])
            and np.array_equal(a["condition"], [r["condition"] for r in rows])):
        raise ValueError(f"{path}: rows do not match its base part")
    cuts = _cuts(a["atom_counts"])
    slots = a["atom_counts"].shape[1]
    for s, r in enumerate(rows):
        f = len(r["atoms"])
        if (a["atom_counts"][s, f:] != 0).any() or (a["atom_counts"][s, :f] == 0).any():
            raise ValueError(f"{path} row {s}: farm slots differ from the base")
        r["atoms"] = [a["atoms"][cuts[s * slots + k]:cuts[s * slots + k + 1]] for k in range(f)]
    return rows


def append_points(rows: list[dict], path: Path) -> list[dict]:
    """*rows* (one base part's, `load_part`) with the points of the add-on part *path* appended, row by row (scene
    and flow condition checked)."""
    with np.load(path) as p:
        a = {k: p[k] for k in ("scene_id", "condition", "point_offsets", "points", "kind", *ADDON_KEYS)}
    if not (np.array_equal(a["scene_id"], [r["scene_id"] for r in rows])
            and np.array_equal(a["condition"], [r["condition"] for r in rows])):
        raise ValueError(f"{path}: rows do not match its base part")
    cuts = a["point_offsets"]
    for s, r in enumerate(rows):
        p, n = slice(cuts[s], cuts[s + 1]), r["n_truths"]
        r["points"], r["kind"] = np.concatenate([r["points"], a["points"][p]]), np.concatenate([r["kind"], a["kind"][p]])
        for k in ADDON_KEYS:
            extra = a[k][p, :n] if k.endswith("_truths") else a[k][p]
            r[k] = np.concatenate([r[k], extra])
    return rows


def batch(scenes: list[dict], truths: list[int] | None = None, points: list[np.ndarray] | None = None) -> dict:
    """Tensors of *scenes* for the model (`pff.model.ProbabilisticFieldModel`) and its loss and scores.

    *truths*: the truth whose labels each scene gets (default 0). *points*: other query points per scene ``(P_s, 3)``
    (wind frame, m), without labels (figures). Inputs: ``set_value``, ``set_weight``, ``set_item`` (index into
    `ITEMS`) and ``set_owner`` (scene sets: b * 3 + item; farm counts: the farm's cell b * F + f, offset by B * 3),
    ``mask``, ``outline``, ``centroid``, ``log_area`` (B, F, ...), ``atom_xy``, ``atom_weight``, ``atom_spread``,
    ``atom_item`` (b), ``atom_cell`` (b * F + f), ``points``, ``owner``, ``kind``; with labels ``deficit``, ``ti``
    (added), ``deficit_truths``, ``ti_truths`` (P, T_max, NaN padded), ``deficit_mean``, ``deficit_std``, ``ti_mean``,
    ``ti_std``; ``rings`` (scoring only)."""
    b = len(scenes)
    f = max(len(s["atoms"]) for s in scenes)
    truths = truths or [0] * b
    value, weight, item, owner = [], [], [], []
    for i, s in enumerate(scenes):
        for k, entries in enumerate(s["scene_sets"]):
            value.append(entries[:, 0]), weight.append(entries[:, 1])
            item.append(np.full(len(entries), k)), owner.append(np.full(len(entries), i * SCENE_ITEMS + k))
    for i, s in enumerate(scenes):
        for k, entries in enumerate(s["count_sets"]):
            value.append(entries[:, 0]), weight.append(entries[:, 1])
            item.append(np.full(len(entries), ITEMS.index("count")))
            owner.append(np.full(len(entries), b * SCENE_ITEMS + i * f + k))
    mask = np.zeros((b, f), dtype=bool)
    outline, centroid, log_area = np.zeros((b, f, 16, 2)), np.zeros((b, f, 2)), np.zeros((b, f))
    for i, s in enumerate(scenes):
        n = len(s["atoms"])
        mask[i, :n] = True
        outline[i, :n], centroid[i, :n], log_area[i, :n] = s["outline"], s["centroid"], s["log_area"]
    atoms = np.vstack([a for s in scenes for a in s["atoms"]])
    atom_item = np.concatenate([np.full(len(a), i) for i, s in enumerate(scenes) for a in s["atoms"]])
    atom_cell = np.concatenate([np.full(len(a), i * f + k) for i, s in enumerate(scenes) for k, a in enumerate(s["atoms"])])
    query = points if points is not None else [s["points"] for s in scenes]
    t = lambda a, dtype=torch.float32: torch.as_tensor(np.asarray(a), dtype=dtype)  # noqa: E731
    out = {"set_value": t(np.concatenate(value)), "set_weight": t(np.concatenate(weight)),
           "set_item": t(np.concatenate(item), torch.long), "set_owner": t(np.concatenate(owner), torch.long),
           "mask": t(mask, torch.bool), "outline": t(outline), "centroid": t(centroid), "log_area": t(log_area),
           "atom_xy": t(atoms[:, :2]), "atom_weight": t(atoms[:, 2]), "atom_spread": t(atoms[:, 3]),
           **({"atom_shape": t(atoms[:, 4:8])} if atoms.shape[1] > 4 else {}),
           "atom_item": t(atom_item, torch.long), "atom_cell": t(atom_cell, torch.long),
           "points": t(np.vstack(query)),
           "owner": t(np.concatenate([np.full(len(q), i) for i, q in enumerate(query)]), torch.long),
           "rings": [s["rings"] for s in scenes],
           "listed": t(np.stack([np.pad(s["position_kind"] == 1, (0, f - len(s["atoms"]))) for s in scenes]), torch.bool)}
    if points is not None:
        return out
    ambient = [float(s["flow"][1]) for s in scenes]
    width = max(s["deficit_truths"].shape[1] for s in scenes)
    pad = lambda a: np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=np.nan)  # noqa: E731
    out.update({
        "kind": t(np.concatenate([s["kind"] for s in scenes]), torch.long),
        "deficit": t(np.concatenate([s["deficit_truths"][:, j] for s, j in zip(scenes, truths)])),
        "ti": t(np.concatenate([s["ti_truths"][:, j] - a for s, j, a in zip(scenes, truths, ambient)])),
        "deficit_truths": t(np.vstack([pad(s["deficit_truths"]) for s in scenes])),
        "ti_truths": t(np.vstack([pad(s["ti_truths"] - a) for s, a in zip(scenes, ambient)])),
        "deficit_mean": t(np.concatenate([s["deficit_mean"] for s in scenes])),
        "deficit_std": t(np.concatenate([s["deficit_std"] for s in scenes])),
        "ti_mean": t(np.concatenate([s["ti_mean"] - a for s, a in zip(scenes, ambient)])),
        "ti_std": t(np.concatenate([s["ti_std"] for s in scenes]))})
    return out


def to(batch_: dict, device) -> dict:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch_.items()}
