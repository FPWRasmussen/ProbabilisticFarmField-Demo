"""The lean record (``WD_RECORD=lean``, 2 Nov; user: keep every input exactly, keep only the outputs a model uses).

Against ``WD_RECORD=full`` a lean part drops the per-turbine ``turbine_ct`` and ``turbine_power``, keeps
``turbine_speed_ratio`` (float32), and stores the PyWake power and C_T tables as float32 without their speed grid
(``pywake_table_power``, ``pywake_table_ct``; ``pywake_table_start`` / ``_count`` as before). The grid is implied by
the turbine record in ``scene_records`` (`table_ws`): its ``sampled_curve`` knots where it has them (WD_CURVE_SAMPLES,
the tabulated real turbines), else CorRESWakeSurrogate's 0-40 m/s grid at 0.1 m/s (`TABLE_WS`), recorded as
``table_ws`` in meta.json's ``record`` (`lean_meta`). In a lean set PyWake got exactly the float32 tables
(`StoredTurbine`), so a part alone reruns its labels (scripts/rerun_record.py, scripts/rerun_scene_record.py).
scripts/lean_record.py converts a full folder to lean in place.
"""

from __future__ import annotations

import numpy as np

# CorRESWakeSurrogate's ``turbines._CURVE_WS``: the grid of every OOWL turbine's PowerCtTabular table.
TABLE_WS = np.arange(0.0, 40.01, 0.1)
DROPPED = ("turbine_ct", "turbine_power", "pywake_table_ws")
LEAN_TABLES = ("pywake_table_power (W) / _ct float32, flat: PyWake's PowerCtTabular tables (linear) exactly as it got "
               "them; pywake_table_start / _count per scene and farm slot (max_farms per scene), row_pywake_table the "
               "(scene, slot 0) entry of each row. No speed grid stored: see table_ws")
CONVERTED_TABLES = ("pywake_table_power (W) / _ct float32, flat: PyWake's PowerCtTabular tables (linear) rounded to "
                    "float32 (PyWake got the float64 tables of the full record this folder was converted from); "
                    "pywake_table_start / _count per scene and farm slot (max_farms per scene), row_pywake_table the "
                    "(scene, slot 0) entry of each row. No speed grid stored: see table_ws")
TABLE_WS_META = {"rule": "the slot's turbine record in scene_records: sampled_curve.ws where present, else the grid",
                 "grid": "numpy.arange(0.0, 40.01, 0.1) float64 (0 to 40 m/s at 0.1 m/s, 401 knots; "
                         "CorRESWakeSurrogate's turbines._CURVE_WS)",
                 "first": 0.0, "last": 40.0, "step": 0.1, "n": len(TABLE_WS)}


def lean_meta(full: dict, converted: bool = False) -> dict:
    """meta.json's ``record`` of a lean set from its full one (generate_fields' or generate_scene_labels'
    ``RECORD_META``): mode ``lean``, the tables as `LEAN_TABLES`, ``table_ws`` and the arrays not stored. *converted*:
    a full folder made lean afterwards (scripts/lean_record.py), whose labels PyWake made from the float64 tables."""
    tables = "tables" if "tables" in full else "pywake_tables"
    return {**full, "mode": full["mode"].replace("full", "lean", 1),
            tables: CONVERTED_TABLES if converted else LEAN_TABLES, "table_ws": TABLE_WS_META,
            "not_stored": "turbine_ct and turbine_power (the applied C_T and power per turbine; turbine_speed_ratio "
                          "is kept, float32) and pywake_table_ws (see table_ws)",
            "inputs": full["inputs"] + ("; the float64 power and C_T tables (stored rounded to float32)" if converted
                                        else "; the float32 power and C_T tables on the speeds of table_ws")}


def table_ws(turbine_record: dict) -> np.ndarray:
    """The speed grid (m/s, float64) of the PyWake table of the turbine with *turbine_record* (`TABLE_WS_META`)."""
    curve = turbine_record.get("sampled_curve")
    return np.asarray(curve["ws"], dtype=np.float64) if curve else TABLE_WS


def lean_arrays(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """A full record's part *arrays* as lean: `DROPPED` removed, the power and C_T tables float32, the rest as is."""
    return {k: v.astype(np.float32) if k in ("pywake_table_power", "pywake_table_ct") else v
            for k, v in arrays.items() if k not in DROPPED}


class StoredTurbine:
    """A turbine as the record holds it: PyWake's `PowerCtTabular` table (linear), rotor diameter and hub height."""

    def __init__(self, name: str, diameter: float, hub_height: float, ws, power, ct):
        self.name, self.diameter, self.hub_height = name, diameter, hub_height
        self.ws, self.power, self.ct = ws, power, ct

    def build(self):
        from py_wake.wind_turbines import WindTurbine
        from py_wake.wind_turbines.power_ct_functions import PowerCtTabular

        return WindTurbine(name=self.name, diameter=self.diameter, hub_height=self.hub_height,
                           powerCtFunction=PowerCtTabular(self.ws, self.power, "W", self.ct, method="linear"))


def lean_turbine(turbine, table: tuple[np.ndarray, np.ndarray, np.ndarray]) -> StoredTurbine:
    """*turbine* as PyWake gets it in a lean set: its PyWake *table* (``(speeds, power W, C_T)``,
    generate_fields' `pywake_table`) with power and C_T rounded to float32, on the implied grid (checked)."""
    ws, power, ct = table
    if not np.array_equal(ws, table_ws(turbine.as_record())):
        raise ValueError(f"{turbine.name}: PyWake's table speeds are not the grid the lean record implies")
    return StoredTurbine(turbine.name, float(turbine.diameter), float(turbine.hub_height), ws,
                         power.astype(np.float32).astype(np.float64), ct.astype(np.float32).astype(np.float64))


def slot_turbines(part: dict, entry: int, turbine_records: list[dict]) -> list[StoredTurbine]:
    """The `StoredTurbine` of every farm slot of a scene (its ``row_pywake_table`` *entry*) from a full or lean
    *part*: float64 tables with their stored speeds (full), the float32 tables on the implied grid (lean)."""
    lean = "pywake_table_ws" not in part
    turbines = []
    for slot, record in enumerate(turbine_records):
        a, n = int(part["pywake_table_start"][entry + slot]), int(part["pywake_table_count"][entry + slot])
        ws = table_ws(record) if lean else part["pywake_table_ws"][a:a + n]
        if len(ws) != n:
            raise ValueError(f"slot {slot}: {n} table knots stored, {len(ws)} in the implied grid")
        turbines.append(StoredTurbine(f"slot{slot}", float(record["diameter"]), float(record["hub_height"]), ws,
                                      *(part[f"pywake_table_{k}"][a:a + n].astype(np.float64) for k in ("power", "ct"))))
    return turbines
