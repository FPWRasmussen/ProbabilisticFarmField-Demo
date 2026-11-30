"""Interactive explorer of the probabilistic farm field: state the uncertainties of a scene (wind speed, TI and direction
as laws, per farm the layout as a density raster with count, spacing and regularity ranges, the turbine type as an
exact type, a weighted set of catalogue types or a box) and see the mean hub-height deficit and its sigma, from one
forward pass (CPU, or a GPU where there is one).

    python3 app/explorer.py                 serves http://127.0.0.1:8050 and opens it in the browser
    python3 app/explorer.py --no-browser --port 8060

No Monte Carlo (PLAN.md, standing principle): a layout enters as a density raster (`pff.cells.cells_from_density`,
report/pff_uncertain.md Section 11), the wind speed, TI and direction as quantile vectors, a type law as its weighted
atoms (`pff.uncertain.type_atoms`), and one forward pass of the checkpoint (`RUN`, the pilot vector arm, which passed the
raster check of Section 11.5) gives the mean and sigma at every point. A farm's raster is either uniform in its outline
or the scene's own (the histogram of its stored 256 encoding layouts, `cells_data.own_raster`, stored data, not drawn
here), scaled to the mean of the stated count range. The test scenes are pff_unc_v2's test split, flow condition 0.

The pass is split where the model allows it (`CellField.encode`, then `decode` at any points): the token states of a
statement are kept (`CACHE` statements), so a change of the map's height, grid step or profile position only decodes
its own points, and the map, the profile and the farms' own points are decoded apart (each point reads the token
states alone, so the numbers are those of one pass over every point, up to float rounding). Rasters and C_T tables are
kept per farm and type.

Runs from the project folder or anywhere (paths are taken from this file). Needs torch, flask, shapely, matplotlib,
py_wake and oowl (the C_T tables), ../WakeField3D, ../WakeData and CorRESWakeSurrogate importable, and the IFI deck's
style module (`STYLE`, or the folder in PFF_DECK_STYLE). scripts/sync_demo.sh copies exactly what it imports into
the public demo repository (github.com/FPWRasmussen/ProbabilisticFarmField-Demo, with a Colab notebook).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
import webbrowser
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STYLE = Path(os.environ.get("PFF_DECK_STYLE", "") or "/home/fpwra/Documents/Presentations/figures_ifi_2026-12")
RUN = "pff_unc_dvec_s1"  # the pilot vector arm, seed 1: quantile vectors for ws, TI and direction, type atoms
SET = ROOT / "outputs" / "data" / "pff_unc_v2"
START_SCENE = 7800005  # 8 farms: three maps, four lists, one shifted design
# generate_cells reads its options at import (`_turbine`, the C_T table of a nominal type): the set's, as density_check
GEN_OPTIONS = {"PF_V2": "1", "PF_FLOW_TI": "1", "PF_WS_LAW": "1", "PF_TYPE_LAW": "1", "PF_ROTOR_INSIDE": "1",
               "PF_TI_LAW": "1", "PF_WD_LAW": "1", "PF_SEED": "20261129", "PF_TRUTH_SEED": "20261130"}
MARGIN_M, BEHIND_M = 4000.0, 25000.0  # the map: around the farms, and behind the downwind-most edge
PROFILE_POINTS = 161
FARM_POINTS = 48  # points of a farm's own summary, on a regular lattice inside its outline at its hub height
CACHE = 8  # statements whose token states are kept (and maps and profiles per statement)
# decoder pairs per block (pff.model_cells.CHUNK_PAIRS, 300 000 for training): blocks of whole receivers, so the same
# numbers, but smaller blocks stay in the CPU's cache (decode about 1.5 times faster on the laptop)
DECODE_CHUNK_PAIRS = 15_000

os.environ.update(GEN_OPTIONS)
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(STYLE)]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402
import torch  # noqa: E402
from flask import Flask, jsonify, request  # noqa: E402

import deck_style as ds  # noqa: E402
from pff import cells, cells_data, model_cells  # noqa: E402
from pff import uncertain as uc  # noqa: E402
from pff.model_cells import restore  # noqa: E402

model_cells.CHUNK_PAIRS = DECODE_CHUNK_PAIRS


SCALAR_RANGES = {  # name: (bounds of the value, training sd range, training half-width range), pff.uncertain
    "ws": (uc.WS_BOUNDS, uc.WS_SD, uc.WS_HALF_WIDTH), "ti": (uc.TI_BOUNDS, uc.TI_SD, uc.TI_HALF_WIDTH),
    "wd": (None, uc.WD_SD, uc.WD_HALF_WIDTH)}
LAYOUT_TEXT = {"exact": "exact positions", "stated": "stated raster", "uniform": "uniform raster"}
TYPE_MODES = ("exact", "set", "box")  # the controls' names of pff.uncertain's type kinds (delta, set, box)
PF15_INDEX = uc.CATALOGUE.index(uc.PF15)


def type_name(t) -> str:
    d, h, p = (float(v) for v in t)
    return f"{p / 1e6:.0f} MW, D {d:.0f} m, hub {h:.0f} m"


# ---- statements: the scene's stored one as the controls' values, and the controls' values as laws ----

def law_spec(law) -> dict:
    """A stored scalar law (kind, a, b, low, high) as the controls' law, mean and sd."""
    kind, a, b, low, high = (float(v) for v in law)
    if kind == 0:
        return {"law": "normal", "mean": a, "sd": 0.0}
    if kind == 1:
        return {"law": "uniform", "mean": 0.5 * (low + high), "sd": (high - low) / np.sqrt(12.0)}
    return {"law": "normal", "mean": a, "sd": b}


def scalar_law(spec: dict, name: str) -> np.ndarray:
    """The controls' law of *name* (ws, ti, wd) as pff.uncertain stores it: sd 0 a delta, a normal truncated at
    `uc.WS_TRUNCATE` sd, a uniform of the same sd; ends clipped to the generator's bounds (none for the direction)."""
    bounds = SCALAR_RANGES[name][0]
    mean = 0.0 if name == "wd" else float(spec["mean"])
    sd = max(float(spec["sd"]), 0.0)
    if sd == 0.0:
        return np.array([0.0, mean, 0.0, mean, mean])
    if spec["law"] == "uniform":
        low, high = uc._bounds(mean, np.sqrt(3.0) * sd, bounds)
        return np.array([1.0, low, high, low, high])
    return np.array([2.0, mean, sd, *uc._bounds(mean, uc.WS_TRUNCATE * sd, bounds)])


def type_spec(law: dict) -> dict:
    """A stored type law as the controls' three forms (the active one ``mode``), the others around its nominal type."""
    d, h, p = (float(v) for v in uc.nominal(law))
    weights = [0.0] * len(uc.CATALOGUE)
    if law["kind"] == 1:
        for row in law["set"]:
            if row[3] > 0:
                weights[[np.allclose(row[:3], t) for t in uc.CATALOGUE].index(True)] = float(row[3])
    else:
        weights[PF15_INDEX] = 1.0
    box = law["box"] if law["kind"] == 2 else np.array([[d - 15.0, d + 15.0], [h - 5.0, h + 5.0],
                                                        [0.95 * p, 1.05 * p]])
    exact = law["set"][0, :3] if law["kind"] == 0 else (d, h, p)
    return {"mode": TYPE_MODES[law["kind"]],
            "exact": {"d": float(exact[0]), "h": float(exact[1]), "p_mw": float(exact[2]) / 1e6},
            "weights": weights,
            "box": {"d": [float(v) for v in box[0]], "h": [float(v) for v in box[1]],
                    "p_mw": [float(v) / 1e6 for v in box[2]]}}


def type_law(spec: dict) -> dict:
    """The controls' type as a pff.uncertain type law."""
    table, box = np.zeros((uc.SET_MAX, 4)), np.zeros((3, 2))
    if spec["mode"] == "exact":
        e = spec["exact"]
        table[0] = (float(e["d"]), float(e["h"]), 1e6 * float(e["p_mw"]), 1.0)
        return uc.law_from(0, table, box)
    if spec["mode"] == "set":
        chosen = [(t, float(w)) for t, w in zip(uc.CATALOGUE, spec["weights"]) if float(w) > 0]
        if not chosen:
            raise ValueError("a weighted set needs at least one type with a weight above 0")
        table = np.zeros((max(uc.SET_MAX, len(chosen)), 4))
        total = sum(w for _, w in chosen)
        for k, (t, w) in enumerate(chosen):
            table[k] = (*t, w / total)
        return uc.law_from(1, table, box)
    if spec["mode"] != "box":
        raise ValueError(f"a turbine type is exact, set or box, got {spec['mode']!r}")
    b = spec["box"]
    box = np.array([sorted(map(float, b["d"])), sorted(map(float, b["h"])), sorted(1e6 * float(v) for v in b["p_mw"])])
    return uc.law_from(2, table, box)


def type_text(law: dict) -> str:
    if law["kind"] == 0:
        return f"exact: {type_name(law['set'][0, :3])}"
    if law["kind"] == 1:
        rows = [r for r in law["set"] if r[3] > 0]
        return "set: " + ", ".join(f"{r[2] / 1e6:.0f} MW ({100 * r[3]:.0f} %)" for r in rows)
    b = law["box"]
    return f"box: D {b[0, 0]:.0f}-{b[0, 1]:.0f} m, hub {b[1, 0]:.0f}-{b[1, 1]:.0f} m, " \
           f"{b[2, 0] / 1e6:.1f}-{b[2, 1] / 1e6:.1f} MW"


def statement_key(spec: dict, reads_corr: bool) -> str:
    """What the token states depend on in the controls' values *spec*: the scene, the flow laws, the correlations (if
    read), per farm its layout input and its active type form. Not the map or profile settings."""
    farms = []
    for f in spec["farms"]:
        t = f["type"]
        layout = {k: f[k] for k in ("layout", "n", "spacing_d", "regularity")} if f["layout"] != "exact" \
            else {"layout": "exact"}
        active = {"exact": t["exact"], "set": t["weights"], "box": t["box"]}[t["mode"]]
        farms.append({**layout, "type": [t["mode"], active]})
    flow = {name: {**spec["flow"][name], **({"mean": 0.0} if name == "wd" else {})} for name in ("ws", "ti", "wd")}
    return json.dumps({"scene": int(spec["scene"]), "flow": flow, "corr": spec.get("corr") if reads_corr else None,
                       "farms": farms}, sort_keys=True)


def training_notes(spec: dict, laws: dict, type_laws: list) -> list[str]:
    """Where the statement leaves what the checkpoint was trained on (pff.uncertain's statement law)."""
    notes = []
    labels = {"ws": ("wind speed", "m/s", 2), "ti": ("TI", "", 3), "wd": ("direction", "°", 1)}
    for name, (bounds, sd_range, half_range) in SCALAR_RANGES.items():
        law, (label, unit, digits) = laws[name], labels[name]
        if bounds is not None and not bounds[0] <= uc.ws_mean(law) <= bounds[1]:
            notes.append(f"{label} mean outside {bounds[0]}-{bounds[1]}")
        if law[0] == 2 and not sd_range[0] <= law[2] <= sd_range[1]:
            notes.append(f"{label} sd {law[2]:.{digits}f}{unit} outside training's {sd_range[0]}-{sd_range[1]}{unit}")
        if law[0] == 1:
            half = 0.5 * (law[4] - law[3])
            if not half_range[0] - 1e-9 <= half <= half_range[1] + 1e-9:
                notes.append(f"{label} half width {half:.{digits}f}{unit} outside training's "
                             f"{half_range[0]}-{half_range[1]}{unit}")
    for k, law in enumerate(type_laws):
        name = chr(65 + k)
        if law["kind"] == 0 and not uc.is_pf15(law["set"][0, :3]):
            notes.append(f"farm {name}: an exact type other than 15 MW (training's exact types were all 15 MW)")
        if law["kind"] == 1 and int((law["set"][:, 3] > 0).sum()) > uc.SET_MAX:
            notes.append(f"farm {name}: more than {uc.SET_MAX} types in the set (training: 2 to {uc.SET_MAX})")
        if law["kind"] == 2:
            b = law["box"]
            half_d = 0.5 * (b[0, 1] - b[0, 0])
            if not uc.BOX_HALF_WIDTH[0] <= half_d <= uc.BOX_HALF_WIDTH[1]:
                notes.append(f"farm {name}: diameter half width {half_d:.0f} m outside training's "
                             f"{uc.BOX_HALF_WIDTH[0]:.0f}-{uc.BOX_HALF_WIDTH[1]:.0f} m")
            if b[1, 0] < b[0, 1] / 2.0 + uc.CLEARANCE:
                notes.append(f"farm {name}: lowest hub below the largest rotor's clearance ({uc.CLEARANCE:.0f} m)")
    if spec.get("corr") and any(abs(float(v)) > uc.CORR_MAX for v in spec["corr"]):
        notes.append(f"a correlation beyond ±{uc.CORR_MAX}")
    return notes


def lattice(polygon, target: int = FARM_POINTS) -> np.ndarray:
    """``(n, 2)`` points of a regular lattice inside *polygon*, about *target* of them (a farm's summary points)."""
    step = np.sqrt(polygon.area / target)
    x0, y0, x1, y1 = polygon.bounds
    for _ in range(8):
        xx, yy = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
        inside = shapely.contains_xy(polygon, xx, yy)
        if inside.sum() >= target // 2:
            break
        step /= 1.5
    return np.column_stack([xx[inside], yy[inside]])


# ---- the model ----

class Explorer:
    """The checkpoint, the test scenes and the forward pass of a statement (`run`)."""

    def __init__(self, run: str = RUN, device: str = "cpu"):
        saved = torch.load(ROOT / "outputs" / "runs" / run / "model.pt", map_location="cpu", weights_only=False)
        self.run_name = run
        self.device = torch.device(device)
        self.model, self.scaler = restore(saved, ROOT.parent / "WakeField3D", self.device)
        self.settings = saved["settings"]
        if not self.settings.get("uncertain"):
            raise SystemExit(f"{run} reads no uncertain inputs (no 'uncertain' in its settings): use {RUN}")
        cells_data.configure(self.settings)
        self.reads_corr = bool(self.settings.get("uncertain_corr", False))
        self.pf15 = cells_data.pf15_table(ROOT / "outputs" / "data")
        rows = [r for p in cells_data.gen2_parts(SET, "test") for r in cells_data.load_gen2_part(p, self.pf15, 2)
                if int(r["condition"]) == 0]
        self.rows = {int(r["scene_id"]): r for r in sorted(rows, key=lambda r: int(r["scene_id"]))}
        self.lock = threading.Lock()
        self._tables: dict = {}
        self._rasters: dict = {}
        self._encoded: OrderedDict = OrderedDict()  # statement key: token states, batch, farm summaries
        self._fields: OrderedDict = OrderedDict()  # (statement key, what, settings): decoded mean and sigma

    def scenes(self) -> list[dict]:
        out = []
        for sid, row in self.rows.items():
            kinds = [s["kind"] for s in row["statements"]]
            text = ", ".join(f"{kinds.count(k)} {k}" for k in ("map", "list", "shifted") if kinds.count(k))
            out.append({"id": sid, "label": f"{sid}: {len(kinds)} farm{'s' * (len(kinds) > 1)} ({text})"})
        return out

    def statement(self, sid: int) -> dict:
        """The scene's stored statement as the controls' values, and what the controls need (catalogue, x range)."""
        row = self.rows[sid]
        farms = []
        for k, (f, s, polygon) in enumerate(zip(row["farms"], row["statements"], row["polygons"])):
            d = float(f["diameter"])
            known = "positions" in f
            n = len(f["positions"]) if known else int(s["n"])
            if known:  # stated as a list: the floor up to about the mean spacing, every regularity, if made a raster
                spacing = [cells_data.SPACING_D,
                           round(max(cells_data.SPACING_D, 0.9 * np.sqrt(polygon.area / n) / d), 2)]
                regularity = list(cells_data.REGULARITY_DEFAULT)
            else:
                spacing = [float(f["spacing"]) / d, float(f.get("spacing_high", f["spacing"])) / d]
                regularity = [float(v) for v in f["regularity"]]
            farms.append({"name": chr(65 + k), "kind": s["kind"], "layout": "exact" if known else "stated",
                          "layouts": ["exact", "uniform"] if known else ["stated", "uniform"], "n": [n, n],
                          "spacing_d": spacing, "regularity": regularity, "type": type_spec(f["type_law"]),
                          "area_km2": float(polygon.area / 1e6)})
        every = np.vstack([np.asarray(p.exterior.coords) for p in row["polygons"]])
        x0, x1 = every[:, 0].min() - MARGIN_M, every[:, 0].max() + BEHIND_M
        return {"scene": sid, "flow": {name: law_spec(row[f"{name}_law"]) for name in ("ws", "ti", "wd")},
                "corr": [float(v) for v in row.get("corr", np.zeros(3))], "reads_corr": self.reads_corr,
                "farms": farms, "height": 150.0, "step_km": 2.0,
                "profile_x_km": round(float(min(every[:, 0].max() + 5000.0, x1)) / 1e3, 1),
                "x_range_km": [round(x0 / 1e3, 1), round(x1 / 1e3, 1)],
                "catalogue": [type_name(t) for t in uc.CATALOGUE],
                "catalogue_values": [[t[0], t[1], t[2] / 1e6] for t in uc.CATALOGUE]}

    def _curve(self, law: dict, curves: list) -> tuple[int, np.ndarray]:
        """The index in *curves* of the C_T table of the law's nominal type (PF15's is curves[0]), and the type."""
        import generate_cells as gc
        from pff.statements import gen

        nominal = uc.nominal(law)
        if uc.is_pf15(nominal):
            return 0, nominal
        key = tuple(round(float(v), 6) for v in nominal)
        if key not in self._tables:
            table = gen.pywake_table(gc._turbine(*nominal))
            self._tables[key] = (table[0].astype(np.float32), table[2].astype(np.float32))
        curves.append(self._tables[key])
        return len(curves) - 1, nominal

    def _raster(self, sid: int, k: int, layout: str, count: float) -> dict:
        """Farm *k*'s density raster (sparse, `cells.cells_from_density`) of *layout* holding *count* turbines."""
        key = (sid, k, layout)
        if key not in self._rasters:
            row = self.rows[sid]
            if layout == "stated":
                raster = cells_data.own_raster(row["farms"][k])
            else:
                polygon = row["polygons"][k]
                pixel = cells_data.DENSITY_PIXEL_D * float(row["farms"][k]["diameter"])
                x0, y0, x1, y1 = polygon.bounds
                xs, ys = np.arange(x0 - pixel, x1 + pixel, pixel), np.arange(y0 - pixel, y1 + pixel, pixel)
                cx, cy = np.meshgrid(xs + pixel / 2, ys + pixel / 2)
                raster = cells.sparse_raster({"origin": (float(xs[0]), float(ys[0])), "pixel": float(pixel),
                                              "rho": shapely.contains_xy(polygon, cx, cy).astype(float)})
            mass = float(np.sum(raster["rho"], dtype=float)) * raster["pixel"] ** 2
            self._rasters[key] = {**raster, "rho": np.asarray(raster["rho"], float) / mass}
        raster = self._rasters[key]
        return {**raster, "rho": raster["rho"] * count}

    def stated(self, spec: dict) -> dict:
        """The controls' statement *spec* as the model's inputs: the laws, flow, C_T tables and `scene_item` farms."""
        sid = int(spec["scene"])
        row = self.rows[sid]
        laws = {name: scalar_law(spec["flow"][name], name) for name in ("ws", "ti", "wd")}
        flow = np.array([uc.ws_mean(laws["ws"]), uc.ws_mean(laws["ti"])], np.float32)
        curves, farms, type_laws, nominals = [self.pf15], [], [], []
        for k, fs in enumerate(spec["farms"]):
            law = type_law(fs["type"])
            curve, nominal = self._curve(law, curves)
            d = float(nominal[0])
            farm = {"diameter": d, "hub": float(nominal[1]), "curve": curve, "type_law": law}
            stored = row["farms"][k]
            if fs["layout"] == "exact":
                if "positions" not in stored:
                    raise ValueError(f"farm {chr(65 + k)} is stated as a map: it has no exact positions")
                farm.update(positions=stored["positions"], spacing=float(stored.get("spacing", 2.0 * d)))
            else:
                n_low, n_high = sorted(float(v) for v in fs["n"])
                s_low, s_high = sorted(float(v) for v in fs["spacing_d"])
                r_low, r_high = sorted(float(v) for v in fs["regularity"])
                farm.update(polygon=row["polygons"][k], density=self._raster(sid, k, fs["layout"], 0.5 * (n_low + n_high)),
                            spacing=s_low * d, spacing_high=s_high * d, regularity=(r_low, r_high))
            farms.append(farm)
            type_laws.append(law)
            nominals.append(nominal)
        corr = np.asarray(spec.get("corr") or (0.0, 0.0, 0.0), np.float32)
        return {"sid": sid, "row": row, "laws": laws, "flow": flow, "curves": curves, "farms": farms,
                "type_laws": type_laws, "nominals": nominals, "corr": corr}

    def item(self, stated: dict, points: np.ndarray) -> dict:
        """The model's item of a `stated` statement at *points* ``(P, 3)``: cell tokens on the scorers' fixed cut and
        the item sets (quantile vectors, type atoms)."""
        settings = self.settings
        item = cells_data.scene_item(stated["farms"], stated["curves"], stated["flow"], points.astype(np.float32),
                                     int(settings["budget"]), fixed=cells_data.EVAL_CUT)
        row = {"scene_id": stated["sid"], "condition": 0, "flow": stated["flow"], "farms": stated["farms"],
               **{f"{name}_law": law for name, law in stated["laws"].items()}}
        if self.reads_corr:
            row["corr"] = stated["corr"]
        item.update(cells_data.item_sets(row, settings["uncertain"], k=int(settings.get("uncertain_k", 16))))
        return item

    def _decode(self, batch: dict, state: torch.Tensor, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The mean and sigma (% of U) at *points* ``(P, 3)`` from a statement's token states."""
        with self.lock, torch.inference_mode():
            out = self.model.decode(batch, state, torch.as_tensor(points, dtype=torch.float32, device=self.device),
                                    torch.zeros(len(points), dtype=torch.long, device=self.device))
            return 100.0 * out[0].cpu().numpy(), 100.0 * out[1].cpu().numpy()

    def _encoded_of(self, spec: dict) -> tuple[str, dict, bool]:
        """The statement's key, its token states with what they were made of and its farm summaries, and whether
        they were kept from an earlier Update."""
        key = statement_key(spec, self.reads_corr)
        if key in self._encoded:
            self._encoded.move_to_end(key)
            return key, self._encoded[key], True
        stated = self.stated(spec)
        item = self.item(stated, np.zeros((0, 3), np.float32))
        batch = cells_data.to(cells_data.collate([item], self.scaler), self.device)
        began = time.perf_counter()
        with self.lock, torch.inference_mode():
            state = self.model.encode(batch)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        encode_s = time.perf_counter() - began
        # each farm's own numbers: a regular lattice inside its outline at its own hub height
        row = stated["row"]
        own = [lattice(p) for p in row["polygons"]]
        began = time.perf_counter()
        mean, sigma = self._decode(batch, state, np.vstack([np.column_stack([o, np.full(len(o), f["hub"])])
                                                            for o, f in zip(own, stated["farms"])]))
        own_s = time.perf_counter() - began
        summary, at = [], 0
        for k, (fs, o, law, nominal) in enumerate(zip(spec["farms"], own, stated["type_laws"], stated["nominals"])):
            m, s = mean[at:at + len(o)], sigma[at:at + len(o)]
            at += len(o)
            tokens = item["farm"] == k
            summary.append({"farm": chr(65 + k), "stated": row["statements"][k]["kind"],
                            "layout": LAYOUT_TEXT[fs["layout"]], "expected": float(item["weight"][tokens].sum()),
                            "tokens": int(tokens.sum()), "type": type_text(law),
                            "nominal": type_name(nominal), "mean": float(m.mean()), "sigma": float(s.mean()),
                            "sigma_max": float(s.max())})
        entry = {"stated": stated, "item": item, "batch": batch, "state": state, "summary": summary,
                 "encode_s": encode_s, "own_s": own_s}
        self._encoded[key] = entry
        while len(self._encoded) > CACHE:
            old, _ = self._encoded.popitem(last=False)
            for name in [n for n in self._fields if n[0] == old]:
                del self._fields[name]
        return key, entry, False

    def _field(self, key: tuple, entry: dict, points) -> tuple[tuple, float | None]:
        """The decoded mean and sigma of *key* (statement key, what, its settings), kept, or decoded at *points* (a
        function giving them); and the seconds it took (None: kept)."""
        if key in self._fields:
            self._fields.move_to_end(key)
            return self._fields[key], None
        began = time.perf_counter()
        out = self._decode(entry["batch"], entry["state"], points())
        self._fields[key] = out
        while len(self._fields) > 4 * CACHE:
            self._fields.popitem(last=False)
        return out, time.perf_counter() - began

    def run(self, spec: dict) -> dict:
        began = time.perf_counter()
        key, entry, kept = self._encoded_of(spec)
        stated, item = entry["stated"], entry["item"]
        row, laws, type_laws = stated["row"], stated["laws"], stated["type_laws"]

        # the hub-height grid and the profile across the wakes, decoded apart
        every = np.vstack([np.asarray(p.exterior.coords) for p in row["polygons"]])
        step, height = 1e3 * float(spec["step_km"]), float(spec["height"])
        x = np.arange(every[:, 0].min() - MARGIN_M, every[:, 0].max() + BEHIND_M + step / 2, step)
        y = np.arange(every[:, 1].min() - MARGIN_M, every[:, 1].max() + MARGIN_M + step / 2, step)
        xx, yy = np.meshgrid(x, y)
        x_profile = float(np.clip(1e3 * float(spec["profile_x_km"]), x[0], x[-1]))
        y_profile = np.linspace(y[0], y[-1], PROFILE_POINTS)
        (grid_mean, grid_sigma), map_s = self._field((key, "map", height, step), entry, lambda: np.column_stack(
            [xx.ravel(), yy.ravel(), np.full(xx.size, height)]))
        grid_mean, grid_sigma = grid_mean.reshape(xx.shape), grid_sigma.reshape(xx.shape)
        profile, profile_s = self._field((key, "profile", height, x_profile), entry, lambda: np.column_stack(
            [np.full(PROFILE_POINTS, x_profile), y_profile, np.full(PROFILE_POINTS, height)]))
        inside = np.any([shapely.contains_xy(p, xx, yy) for p in row["polygons"]], axis=0)
        png = self.figure(row, x, y, grid_mean, grid_sigma, inside, x_profile, y_profile, profile, item, spec, laws)
        total = time.perf_counter() - began

        def part(name: str, seconds: float | None, extra: str = "") -> str:
            return f"{name} kept" if seconds is None else f"{name} {seconds:.1f} s{extra}"

        where = f"on the CPU ({torch.get_num_threads()} threads)" if self.device.type == "cpu" else f"on {self.device}"
        encode_s, own_s = (None, None) if kept else (entry["encode_s"], entry["own_s"])
        forward = sum(v for v in (encode_s, own_s, map_s, profile_s) if v is not None)
        status = (f"model {forward:.1f} s {where}: {part('encoder', encode_s)}, "
                  f"{part('map', map_s, f' ({xx.size:,} points)')}, {part('profile', profile_s)}, "
                  f"{part('farm points', own_s)}; {len(item['weight']):,} tokens "
                  f"(cut {item['record']['root_d']:g} D / {item['record']['leaf_d']:g} D); total {total:.1f} s")
        return {"png": base64.b64encode(png).decode(), "status": status, "forward_s": forward, "total_s": total,
                "notes": training_notes(spec, laws, type_laws), "farms": entry["summary"],
                "scene_mean": float(grid_mean[~inside].mean()), "scene_sigma": float(grid_sigma[~inside].mean())}

    def figure(self, row, x, y, mean, sigma, inside, x_profile, y_profile, profile, item, spec, laws) -> bytes:
        ds.apply()
        km = 1e-3
        fig = plt.figure(figsize=(ds.WIDTH, 8.4), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.0])
        extent = (x[0] * km - 0.5 * (x[1] - x[0]) * km, x[-1] * km + 0.5 * (x[1] - x[0]) * km,
                  y[0] * km - 0.5 * (y[1] - y[0]) * km, y[-1] * km + 0.5 * (y[1] - y[0]) * km)
        outside = ~inside
        top_mean = max(0.5, float(np.percentile(mean[outside], 99.5)))
        top_sigma = max(0.2, float(np.percentile(sigma[outside], 99.5)))
        rings = [np.asarray(p.exterior.coords) * km for p in row["polygons"]]
        weight, xy = item["weight"], item["xy"] * km
        panels = (("Mean deficit", mean, ds.SEQ, top_mean), ("Sigma of the deficit", sigma, ds.TI_SEQ, top_sigma))
        for c, (title, field, cmap, top) in enumerate(panels):
            ax = fig.add_subplot(grid[0, c])
            image = ax.imshow(np.ma.masked_where(inside, field), origin="lower", extent=extent, cmap=cmap, vmin=0.0,
                              vmax=top, aspect="equal", interpolation="nearest")
            for k, ring in enumerate(rings):
                ax.fill(*ring.T, color=ds.FARM, ec=ds.FARM_EDGE, lw=0.6, zorder=2,
                        label="wind farm" if k == 0 else None)
                ax.text(*ring[:-1].mean(0), chr(65 + k), ha="center", va="center", fontsize=ds.TICK - 2, zorder=5,
                        fontweight="bold")
            ax.scatter(xy[:, 0], xy[:, 1], s=np.clip(6.0 * weight, 0.3, 12.0), color="0.25", lw=0, zorder=3,
                       label="turbines, cells (size: expected turbines)")
            ax.axvline(x_profile * km, color="0.2", lw=0.9, ls="--", zorder=4)
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ds.map_axes(ax)
            ax.set_title(f"{title} at {float(spec['height']):.0f} m", fontsize=ds.LABEL)
            ax.set_xlabel("x (km), wind frame", fontsize=ds.TICK)
            if c == 0:
                ax.set_ylabel("y (km)", fontsize=ds.TICK)
                ds.compass(ax, "lower right", size=22.0)
                ax.legend(loc="upper left", fontsize=ds.TICK - 3, handlelength=1.0, borderaxespad=0.2,
                          markerscale=2.0)
            ds.colorbar(fig, image, ax, "% of U", pad=0.01, aspect=14, shrink=0.75)

        ax = fig.add_subplot(grid[1, :])
        m, s = profile
        yk = y_profile * km
        ax.fill_between(yk, m - s, m + s, color=ds.BLUE, alpha=0.22, lw=0, label="mean ± sigma")
        ax.plot(yk, m, color=ds.BLUE, lw=2.0, label="mean deficit")
        for ring in rings:  # the farms the profile crosses
            crossing = shapely.intersection(shapely.Polygon(ring), shapely.LineString(
                [(x_profile * km, yk[0]), (x_profile * km, yk[-1])]))
            if not crossing.is_empty:
                lo, hi = crossing.bounds[1], crossing.bounds[3]
                ax.axvspan(lo, hi, color=ds.FARM, alpha=0.5, lw=0, zorder=0)
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.set_xlim(yk[0], yk[-1])
        ax.set_xlabel(f"y (km), across the wakes at x = {x_profile * km:.1f} km (dashed line above)", fontsize=ds.TICK)
        ax.set_ylabel(f"deficit at {float(spec['height']):.0f} m (% of U)", fontsize=ds.TICK)
        ax.legend(loc="upper right", fontsize=ds.TICK - 1)
        ax.set_title(f"Scene {int(spec['scene'])}: wind speed {law_line(laws['ws'], 'm/s', 1)}, "
                     f"TI {law_line(laws['ti'], '', 3)}, direction {law_line(laws['wd'], '°', 1)} about the wind frame",
                     fontsize=ds.TICK)
        out = io.BytesIO()
        fig.savefig(out, format="png", dpi=90)
        plt.close(fig)
        return out.getvalue()


def law_line(law, unit: str, digits: int) -> str:
    kind, a, b, low, high = (float(v) for v in law)
    sep = "" if unit in ("", "°") else " "
    if kind == 0:
        return f"exactly {a:.{digits}f}{sep}{unit}"
    if kind == 1:
        return f"uniform {low:.{digits}f} to {high:.{digits}f}{sep}{unit}"
    return f"normal {a:.{digits}f} ± {b:.{digits}f}{sep}{unit}"


# ---- the web page ----

PAGE = r"""<!doctype html>
<html lang="en-GB"><head><meta charset="utf-8"><title>Probabilistic farm field explorer</title>
<style>
body{font-family:"Liberation Sans",Arial,sans-serif;margin:0;display:flex;font-size:13px;color:#111}
#side{width:340px;min-width:340px;height:100vh;overflow-y:auto;padding:10px 14px;box-sizing:border-box;
  background:#f4f4f4;border-right:1px solid #ccc}
#main{flex:1;padding:10px 16px;overflow:auto;height:100vh;box-sizing:border-box}
h1{font-size:17px;margin:4px 0 8px}h2{font-size:14px;margin:14px 0 4px;border-bottom:1px solid #bbb}
label{display:block;margin:5px 0 1px}.row{display:flex;align-items:center;gap:6px}
.row input[type=range]{flex:1}output{width:62px;text-align:right;font-variant-numeric:tabular-nums}
select{max-width:100%}input[type=number]{width:72px}.small{color:#555;font-size:11px}
.off{opacity:.4;pointer-events:none}#run{margin:14px 0 6px;font-size:15px;padding:6px 22px;background:#0072B2;
  color:#fff;border:0;border-radius:4px;cursor:pointer}#run:disabled{background:#8c8c8c}
#status{font-family:monospace;font-size:12px;margin:4px 0}#notes{color:#a04000;font-size:12px}
table{border-collapse:collapse;margin-top:8px}td,th{border-bottom:1px solid #ddd;padding:3px 7px;text-align:left}
th{background:#eee}td.n{text-align:right;font-variant-numeric:tabular-nums}#figure{max-width:100%}
.grid3{display:grid;grid-template-columns:auto 72px 72px;gap:3px 6px;align-items:center}
</style></head><body>
<div id="side">
<h1>Probabilistic farm field</h1>
<div class="small">One forward pass of <b id="runname"></b>: no sampling.</div>
<h2>Scene</h2><select id="scene"></select>
<h2>Flow (wind frame: the wind blows along +x)</h2>
<label>Wind speed at 100 m</label><select id="ws_law"><option value="normal">normal</option><option value="uniform">uniform</option></select>
<div class="row"><span>mean</span><input type="range" id="ws_mean" min="3" max="25" step="0.1"><output id="ws_mean_o"></output></div>
<div class="row"><span>sd</span><input type="range" id="ws_sd" min="0" max="3" step="0.05"><output id="ws_sd_o"></output></div>
<label>Ambient turbulence intensity</label><select id="ti_law"><option value="normal">normal</option><option value="uniform">uniform</option></select>
<div class="row"><span>mean</span><input type="range" id="ti_mean" min="0.02" max="0.3" step="0.005"><output id="ti_mean_o"></output></div>
<div class="row"><span>sd</span><input type="range" id="ti_sd" min="0" max="0.04" step="0.001"><output id="ti_sd_o"></output></div>
<label>Wind direction about the nominal (frame) direction</label><select id="wd_law"><option value="normal">normal</option><option value="uniform">uniform</option></select>
<div class="row"><span>sd (°)</span><input type="range" id="wd_sd" min="0" max="15" step="0.5"><output id="wd_sd_o"></output></div>
<div id="corrbox"><label>Rank correlations</label>
<div class="row"><span>ws, TI</span><input type="range" id="corr0" min="-0.8" max="0.8" step="0.05"><output id="corr0_o"></output></div>
<div class="row"><span>ws, dir</span><input type="range" id="corr1" min="-0.8" max="0.8" step="0.05"><output id="corr1_o"></output></div>
<div class="row"><span>TI, dir</span><input type="range" id="corr2" min="-0.8" max="0.8" step="0.05"><output id="corr2_o"></output></div></div>
<div id="nocorr" class="small">This checkpoint does not read correlations: the three inputs are independent.</div>
<h2>Farm</h2><select id="farm"></select> <span id="farminfo" class="small"></span>
<label>Layout</label><select id="layout"></select>
<div id="layoutbox">
<div class="row"><span>turbines from</span><input type="range" id="n0" min="1" step="1"><output id="n0_o"></output></div>
<div class="row"><span>turbines to</span><input type="range" id="n1" min="1" step="1"><output id="n1_o"></output></div>
<div class="small">The raster holds the mean of the count range (the checkpoint reads no count spread).</div>
<div class="row"><span>min spacing from (D)</span><input type="range" id="s0" min="1.5" max="10" step="0.05"><output id="s0_o"></output></div>
<div class="row"><span>min spacing to (D)</span><input type="range" id="s1" min="1.5" max="10" step="0.05"><output id="s1_o"></output></div>
<div class="row"><span>regularity from</span><input type="range" id="r0" min="0" max="1" step="0.01"><output id="r0_o"></output></div>
<div class="row"><span>regularity to</span><input type="range" id="r1" min="0" max="1" step="0.01"><output id="r1_o"></output></div>
</div>
<div id="exactnote" class="small">Exact positions: the count, spacing and regularity are those of the list.</div>
<label>Turbine type</label><select id="tmode"><option value="exact">exact</option><option value="set">weighted set of catalogue types</option><option value="box">box of D, hub and power</option></select>
<div id="t_exact"><select id="t_pick"></select>
<div class="grid3"><span>D (m)</span><input type="number" id="t_d" step="1"><span></span>
<span>hub (m)</span><input type="number" id="t_h" step="1"><span></span>
<span>power (MW)</span><input type="number" id="t_p" step="0.1"><span></span></div></div>
<div id="t_set" class="grid3"></div>
<div id="t_box" class="grid3"><span></span><span>from</span><span>to</span>
<span>D (m)</span><input type="number" id="b_d0" step="1"><input type="number" id="b_d1" step="1">
<span>hub (m)</span><input type="number" id="b_h0" step="1"><input type="number" id="b_h1" step="1">
<span>power (MW)</span><input type="number" id="b_p0" step="0.1"><input type="number" id="b_p1" step="0.1"></div>
<h2>Map</h2>
<div class="row"><span>height (m)</span><input type="range" id="height" min="20" max="320" step="5"><output id="height_o"></output></div>
<div class="row"><span>grid step</span><select id="step"><option>1</option><option>1.5</option><option>2</option><option>3</option></select> km</div>
<div class="row"><span>profile at x (km)</span><input type="range" id="px" step="0.5"><output id="px_o"></output></div>
<button id="run">Update</button>
<div class="small">Nothing runs until you press Update (or pick another scene).</div>
</div>
<div id="main"><div id="status">loading…</div><div id="notes"></div><img id="figure" alt="maps and profile">
<table id="summary"></table></div>
<script>
let S = null, cur = 0, scenes = [];
const $ = id => document.getElementById(id);
const F = () => S.farms[cur];
const fmt = (v, d) => Number(v).toFixed(d);
// [id, getter of [object, key], digits]
const flowBind = [["ws_mean", () => [S.flow.ws, "mean"], 1], ["ws_sd", () => [S.flow.ws, "sd"], 2],
  ["ti_mean", () => [S.flow.ti, "mean"], 3], ["ti_sd", () => [S.flow.ti, "sd"], 3],
  ["wd_sd", () => [S.flow.wd, "sd"], 1], ["corr0", () => [S.corr, 0], 2], ["corr1", () => [S.corr, 1], 2],
  ["corr2", () => [S.corr, 2], 2], ["height", () => [S, "height"], 0], ["px", () => [S, "profile_x_km"], 1]];
const farmBind = [["n0", () => [F().n, 0], 0], ["n1", () => [F().n, 1], 0], ["s0", () => [F().spacing_d, 0], 2],
  ["s1", () => [F().spacing_d, 1], 2], ["r0", () => [F().regularity, 0], 2], ["r1", () => [F().regularity, 1], 2]];
const numBind = [["t_d", () => [F().type.exact, "d"], 1], ["t_h", () => [F().type.exact, "h"], 1],
  ["t_p", () => [F().type.exact, "p_mw"], 2], ["b_d0", () => [F().type.box.d, 0], 1],
  ["b_d1", () => [F().type.box.d, 1], 1], ["b_h0", () => [F().type.box.h, 0], 1],
  ["b_h1", () => [F().type.box.h, 1], 1], ["b_p0", () => [F().type.box.p_mw, 0], 2],
  ["b_p1", () => [F().type.box.p_mw, 1], 2]];
function show(list) {
  for (const [id, path, d] of list) {
    const [o, k] = path(); $(id).value = $(id).type === "number" ? fmt(o[k], d) : o[k];
    if ($(id + "_o")) $(id + "_o").textContent = fmt(o[k], d);
  }
}
function wire(list) {
  for (const [id, path, d] of list) {
    $(id).addEventListener("input", () => {
      const [o, k] = path(); o[k] = parseFloat($(id).value);
      if ($(id + "_o")) $(id + "_o").textContent = fmt(o[k], d);
    });
  }
}
wire(flowBind); wire(farmBind); wire(numBind);
for (const n of ["ws", "ti", "wd"]) $(n + "_law").addEventListener("change", () => { S.flow[n].law = $(n + "_law").value; });
$("step").addEventListener("change", () => { S.step_km = parseFloat($("step").value); });
$("layout").addEventListener("change", () => { F().layout = $("layout").value; showFarm(); });
$("tmode").addEventListener("change", () => { F().type.mode = $("tmode").value; showFarm(); });
$("farm").addEventListener("change", () => { cur = parseInt($("farm").value); showFarm(); });
$("t_pick").addEventListener("change", () => {
  const v = S.catalogue_values[parseInt($("t_pick").value)];
  Object.assign(F().type.exact, {d: v[0], h: v[1], p_mw: v[2]}); show(numBind);
});
$("scene").addEventListener("change", () => loadScene(parseInt($("scene").value), true));
$("run").addEventListener("click", run);
const LAYOUTS = {exact: "exact positions (the list)", stated: "stated raster (the scene's own statement)",
                 uniform: "uniform raster in the outline"};
function showFarm() {
  const f = F();
  $("farminfo").textContent = `stated as ${f.kind}, ${fmt(f.area_km2, 0)} km²`;
  $("layout").innerHTML = f.layouts.map(l => `<option value="${l}">${LAYOUTS[l]}</option>`).join("");
  $("layout").value = f.layout;
  const nmax = Math.max(3 * Math.max(f.n[0], f.n[1]), 60);
  $("n0").max = nmax; $("n1").max = nmax;
  show(farmBind);
  const exact = f.layout === "exact";
  $("layoutbox").classList.toggle("off", exact); $("exactnote").style.display = exact ? "" : "none";
  $("tmode").value = f.type.mode;
  for (const m of ["exact", "set", "box"]) $("t_" + m).style.display = f.type.mode === m ? "" : "none";
  $("t_set").innerHTML = S.catalogue.map((name, i) =>
    `<span>${name}</span><input type="number" min="0" max="1" step="0.05" id="w${i}" value="${f.type.weights[i]}"><span></span>`).join("");
  S.catalogue.forEach((_, i) => $("w" + i).addEventListener("input", () => {
    F().type.weights[i] = Math.max(0, parseFloat($("w" + i).value) || 0); }));
  const hit = S.catalogue_values.findIndex(v => Math.abs(v[0] - f.type.exact.d) < 0.5 && Math.abs(v[1] - f.type.exact.h) < 0.5
    && Math.abs(v[2] - f.type.exact.p_mw) < 0.05);
  $("t_pick").value = hit >= 0 ? String(hit) : "custom";
  show(numBind);
}
function showAll() {
  $("runname").textContent = `${S.run} on the ${S.device === "cpu" ? "CPU" : S.device}`;
  for (const n of ["ws", "ti", "wd"]) $(n + "_law").value = S.flow[n].law;
  $("px").min = S.x_range_km[0]; $("px").max = S.x_range_km[1];
  $("step").value = String(S.step_km);
  $("corrbox").style.display = S.reads_corr ? "" : "none"; $("nocorr").style.display = S.reads_corr ? "none" : "";
  show(flowBind);
  $("farm").innerHTML = S.farms.map((f, i) => `<option value="${i}">${f.name} (${f.kind}, ${f.n[0]} turbines)</option>`).join("");
  $("t_pick").innerHTML = S.catalogue.map((n, i) => `<option value="${i}">${n}</option>`).join("") +
    `<option value="custom">custom</option>`;
  cur = 0; $("farm").value = "0"; showFarm();
}
async function loadScene(id, go) {
  const r = await fetch(`/api/scene/${id}`); S = await r.json(); showAll();
  $("status").textContent = `scene ${id} loaded`;
  if (go) run();
}
async function run() {
  $("run").disabled = true; $("status").textContent = "running the forward pass…";
  const began = performance.now();
  try {
    const r = await fetch("/api/run", {method: "POST", headers: {"Content-Type": "application/json"},
                                       body: JSON.stringify(S)});
    const out = await r.json();
    if (!r.ok) throw new Error(out.error);
    $("figure").src = "data:image/png;base64," + out.png;
    $("status").textContent = out.status + ` (page round trip ${fmt((performance.now() - began) / 1000, 1)} s)`;
    $("notes").textContent = out.notes.length ? "Beyond training: " + out.notes.join("; ") : "";
    $("summary").innerHTML = "<tr><th>farm</th><th>stated as</th><th>layout input</th><th>expected turbines</th>" +
      "<th>tokens</th><th>turbine type</th><th>nominal type</th><th>mean deficit (% of U)</th><th>mean sigma</th>" +
      "<th>max sigma</th></tr>" + out.farms.map(f => `<tr><td>${f.farm}</td><td>${f.stated}</td><td>${f.layout}</td>` +
      `<td class="n">${fmt(f.expected, 1)}</td><td class="n">${f.tokens}</td><td>${f.type}</td><td>${f.nominal}</td>` +
      `<td class="n">${fmt(f.mean, 2)}</td><td class="n">${fmt(f.sigma, 2)}</td><td class="n">${fmt(f.sigma_max, 2)}</td></tr>`).join("") +
      `<tr><td colspan="10" class="small">Farm values: at the farm's own hub height on a regular lattice inside its outline. ` +
      `Outside the farms on the map: mean deficit ${fmt(out.scene_mean, 2)}, mean sigma ${fmt(out.scene_sigma, 2)} % of U.</td></tr>`;
  } catch (e) { $("status").textContent = "error: " + e.message; }
  $("run").disabled = false;
}
(async () => {
  scenes = await (await fetch("/api/scenes")).json();
  $("scene").innerHTML = scenes.items.map(s => `<option value="${s.id}">${s.label}</option>`).join("");
  $("scene").value = String(scenes.start);
  await loadScene(scenes.start, true);
})();
</script></body></html>
"""


def make_app(explorer: Explorer) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def page():
        return PAGE

    @app.get("/api/scenes")
    def scenes():
        start = START_SCENE if START_SCENE in explorer.rows else next(iter(explorer.rows))
        return jsonify({"items": explorer.scenes(), "start": start})

    @app.get("/api/scene/<int:sid>")
    def scene(sid: int):
        if sid not in explorer.rows:
            return jsonify({"error": f"no test scene {sid}"}), 404
        return jsonify({**explorer.statement(sid), "run": explorer.run_name, "device": str(explorer.device)})

    @app.post("/api/run")
    def run():
        try:
            return jsonify(explorer.run(request.get_json()))
        except (ValueError, KeyError) as error:
            return jsonify({"error": f"{type(error).__name__}: {error}"}), 400

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--run", default=RUN, help="checkpoint folder under outputs/runs (default %(default)s)")
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (default: torch's own choice)")
    parser.add_argument("--device", default="auto", help="cpu, cuda, or auto: cuda where there is one")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    began = time.perf_counter()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    explorer = Explorer(args.run, device)
    url = f"http://{args.host}:{args.port}/"
    print(f"{args.run} on {device} and {len(explorer.rows)} test scenes loaded in {time.perf_counter() - began:.1f} s; "
          f"{url}", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    make_app(explorer).run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
