"""Uncertain inputs beside the positions (27 Nov 2026, PLAN.md 'Every input a distribution', report/pff_uncertain.md).

The statement laws of the generator (scripts/generate_cells.py PF_WS_LAW, PF_TYPE_LAW), the hidden truths drawn from
them, and the encodings the model reads (pff/model_cells.py `UncertainInputs`). No WakeData import here: the training
reads this module too.

Wind speed at the reference height (100 m, WakeData's ``REFERENCE_HEIGHT``), one law per flow condition around the
condition's drawn speed c (the speed of today's rows): with shares `WS_SHARES` a delta at c, a uniform on [c - h, c + h]
(h uniform on `WS_HALF_WIDTH`) or a normal (c, sd) (sd uniform on `WS_SD`) truncated at c -+ `WS_TRUNCATE` sd, every
bound clipped to `WS_BOUNDS`. Stored as (kind, a, b, low, high): a delta (0, c, 0, c, c), a uniform (1, low, high, low,
high), a truncated normal (2, c, sd, low, high).

Turbine type, one law per farm, every type OOWL's idealised turbine (`oowl.turbines.Idealized` through
CorRESWakeSurrogate's `GenericTurbine`, C_P 0.48, C_T 0.8 below rated, cut-in 4 m/s, cut-out 25 m/s, PF15's record but
for rotor diameter D, hub height H and rated power P), so a (D, H, P) has one C_T table: with shares `TYPE_SHARES` a
delta at PF15, a weighted set of 2 to `SET_MAX` whole types of `CATALOGUE` (weights Dirichlet(1)) or a box of
(D, H, P), each uniform on its own interval (`draw_type_law`). Stored as the kind (0 delta, 1 set, 2 box), the set
(`SET_MAX`, 4) of (D, H, P, weight) rows (padding weight 0, a delta its one row) and the box (3, 2) of (low, high).
The nominal type, what the wrapped WakeField3D reads: the delta's, the set's probability-weighted mean (D, H, P), the
box's centre (`nominal`).

Encodings of a law (each item a weighted point set of `FEATURES` columns read by one set encoder):

* ``qmc`` (the user's choice of 27 Nov): one fixed scrambled Sobol set of `K` points in [0, 1)^3 (`base_points`, seed
  `SOBOL_SEED`, the same for every statement, row and item) pushed through the law's inverse transform: the wind
  speed's quantile function at the first coordinate, a set's categorical quantile function at the first, a box's
  three uniform quantile functions at the three. A delta is `K` identical points. Weights 1 / K.
* ``random``: the same pushes of `K` fresh uniform points (a new set every showing in training, a fixed one per row
  in validation and scoring).
* ``quantile``: the wind speed as its quantile vector at the levels (i + 1/2) / K (an ordered vector, its own network)
  and the type as its own weighted set: a delta one atom, a set its whole types at their weights, a box its 8 corners
  at 1/8 (`type_atoms`). Adopted by the user on 28 Nov (report/pff_uncertain.md Section 6).

Ambient turbulence intensity and wind direction (28 Nov, report/pff_uncertain.md Section 7, generate_cells.py PF_TI_LAW,
PF_WD_LAW), one law per flow condition, in the wind speed's format and by the same draw (`draw_law`): TI around the
condition's TI c (`TI_SHARES`, half width `TI_HALF_WIDTH`, sd `TI_SD`, bounds `TI_BOUNDS`), the direction as an offset
in degrees from the scene's direction, around 0 (`WD_SHARES`, `WD_HALF_WIDTH`, `WD_SD`, no bounds). A truth draws its
own TI and its own offset. The model reads both as quantile vectors (`encode_scalar`) and the wrapped WakeField3D the
law's mean. A direction offset delta turns the wind relative to the frame: wind from 270 + delta degrees in the frame's
coordinates is the frame's wind (from 270, along +x) on coordinates turned anticlockwise by delta (`rotate`).

Correlated inputs (30 Nov, report/pff_uncertain.md Section 10.2, generate_cells.py PF_CORR_LAW): beside the three
marginal laws a statement may state three rank (Spearman) correlations, rho(ws, ti), rho(ws, wd), rho(ti, wd)
(`CORR_PAIRS`), joined by a Gaussian copula: normal-score correlation r = 2 sin(pi rho / 6) (`normal_correlation`),
z ~ N(0, R), u = Phi(z), each value from its own law's quantile function (`copula_uniforms`). A pair with a delta has
rho 0. `draw_correlation`: independent with probability `CORR_INDEPENDENT`, else the open pairs' rho uniform in
[-`CORR_MAX`, `CORR_MAX`] until R's smallest eigenvalue is above `CORR_MIN_EIGEN`.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import ndtr, ndtri

ENCODINGS = ("qmc", "quantile", "random")
K = 16  # points per item
SOBOL_SEED = 20261127
FEATURES = 4  # columns of a point: wind speed (1 used) or D, H, P and rated speed
KINDS = ("ws", "type")  # the input-kind tags of the shared set encoder

# Wind speed law
WS_SHARES = (0.4, 0.3, 0.3)  # delta, uniform, truncated normal
WS_HALF_WIDTH = (0.5, 3.0)  # m/s
WS_SD = (0.3, 1.5)  # m/s
WS_TRUNCATE = 2.5  # sd
WS_BOUNDS = (3.0, 25.0)  # m/s
# 1 Dec (report/pff_uncertain.md Section 13, generate_cells.py PF_WIDTH_LOG; False: the ranges above, uniform): the
# flow laws' half widths and sds log-uniform from near zero, so narrow statements are as common as wide ones
WIDTH_LOG = False
WIDTH_LOG_RANGES = {"ws": ((0.05, 3.0), (0.03, 1.5)), "ti": ((0.0005, 0.04), (0.0003, 0.02)),
                    "wd": ((0.2, 15.0), (0.1, 8.0))}  # (half width, sd) ranges of each law
WS_KINDS = ("delta", "uniform", "normal")

# Ambient TI and direction laws (module docstring)
TI_SHARES, TI_HALF_WIDTH, TI_SD, TI_BOUNDS = (0.4, 0.3, 0.3), (0.01, 0.04), (0.005, 0.02), (0.02, 0.30)
WD_SHARES, WD_HALF_WIDTH, WD_SD = (0.4, 0.3, 0.3), (2.0, 15.0), (2.0, 8.0)  # degrees
SCALARS = ("ws", "ti", "wd")  # the quantile vectors' kinds
SCALAR_SCALE = {"ws": (10.0, 10.0), "ti": (0.06, 0.03), "wd": (0.0, 10.0)}  # a vector's value: (x - a) / b

# Correlated inputs (module docstring)
CORR_PAIRS = ((0, 1), (0, 2), (1, 2))  # (ws, ti), (ws, wd), (ti, wd) in `SCALARS` order
CORR_INDEPENDENT, CORR_MAX, CORR_MIN_EIGEN = 0.5, 0.8, 0.01

# Turbine type law
PF15 = (236.0, 150.0, 15.0e6)  # pff.statements.TURBINE_RECORD
RECORD = {"cp_max": 0.48, "ct_rated": 0.8, "cutin_wind_speed": 4.0, "cutout_wind_speed": 25.0}
TYPE_SHARES = (0.4, 0.3, 0.3)  # delta, weighted set, box
TYPE_KINDS = ("delta", "set", "box")
SET_MAX = 4
CATALOGUE = (  # (D m, H m, P W): offshore classes as idealised turbines
    (164.0, 110.0, 8.0e6), (193.0, 125.0, 10.0e6), (220.0, 140.0, 12.0e6), (222.0, 140.0, 14.0e6), PF15,
    (240.0, 150.0, 15.0e6), (260.0, 160.0, 18.0e6), (284.0, 170.0, 22.0e6))
BOX_DIAMETER = (160.0, 290.0)  # m: the box's centre is uniform here
BOX_HALF_WIDTH = (5.0, 30.0)  # m: half widths of the diameter interval
HUB_FIT = (25.0, 0.517)  # H = a + b D (CorRESWakeSurrogate's HUB_HEIGHT_INTERCEPT and _SLOPE)
HUB_HALF_WIDTH = (0.0, 10.0)  # m
SPECIFIC_POWER = 343.0  # W/m^2, PF15's: the box's power centre is this times the rotor area at its centre diameter
POWER_HALF_SHARE = (0.0, 0.15)  # half width of the power interval, share of its centre
CLEARANCE = 10.0  # m: lowest tip height kept
RHO = 1.225  # kg/m^3, for the rated-speed feature only

# Turbine type laws v3 (1 Dec, report/pff_uncertain.md Section 13, generate_cells.py PF_TYPE_V3): a copula law states
# each property (D, hub, P) as its own scalar law (`draw_law`'s format) and their symmetric rank correlations
# (`CORR_PAIRS` order: (D, hub), (D, P), (hub, P)), joined by the Gaussian copula; no property drives another
COPULA = 3  # its kind, after `TYPE_KINDS`
TYPE_KIND_NAMES = (*TYPE_KINDS, "copula")
PROPERTIES = ("diameter", "hub", "power")
V3_SHARES = (0.25, 0.30, 0.45)  # delta, weighted set of random valid turbines, copula
V3_DIAMETER = (100.0, 300.0)  # m: a centre (or a set's turbine) uniform here
V3_HUB_ABOVE = (0.0, 80.0)  # m: a hub centre above the lowest hub every diameter of the law keeps
V3_SPECIFIC_POWER = (200.0, 500.0)  # W/m^2: a power centre's specific power at the centre diameter
V3_LAW_SHARES = (0.2, 0.4, 0.4)  # a property's law: delta, uniform, truncated normal
V3_WIDTH_SHARE = (0.01, 0.15)  # a property law's half width (uniform) or sd (normal), share of its centre, log-uniform
CATALOGUE_MIN = 5  # `estimate_type_correlation`: fewer catalogue turbines in the box give independence
TRUNCATE_V3 = 2.5  # sd: a v3 property's normal law is truncated here


@lru_cache(maxsize=8)
def base_points(k: int = K) -> np.ndarray:
    """The fixed scrambled Sobol set ``(k, 3)`` in [0, 1)^3 (seed `SOBOL_SEED`), the same everywhere."""
    from scipy.stats import qmc

    points = qmc.Sobol(3, scramble=True, seed=SOBOL_SEED).random(k)
    points.setflags(write=False)
    return points


# ---- the laws ----

def _bounds(c: float, half: float, bounds: tuple | None = WS_BOUNDS) -> tuple[float, float]:
    """[c - half, c + half] clipped to *bounds* (None: none), never past *c* (a centre outside the bounds keeps it)."""
    if bounds is None:
        return c - half, c + half
    return max(c - half, min(bounds[0], c)), min(c + half, max(bounds[1], c))


def draw_law(c: float, rng: np.random.Generator, shares: tuple, half_width: tuple, sd: tuple,
             bounds: tuple | None, log: bool = False) -> np.ndarray:
    """A scalar law around *c* (module docstring): ``(5,)`` kind, a, b, low, high: a delta, a uniform of half width
    uniform on *half_width*, a normal of sd uniform on *sd* truncated at `WS_TRUNCATE` sd, ends within *bounds*.
    *log*: the half width and the sd log-uniform on their ranges instead."""
    width = (lambda r: float(np.exp(rng.uniform(*np.log(r))))) if log else (lambda r: rng.uniform(*r))  # noqa: E731
    kind = int(rng.choice(3, p=shares))
    if kind == 0:
        return np.array([0.0, c, 0.0, c, c])
    if kind == 1:
        low, high = _bounds(c, width(half_width), bounds)
        return np.array([1.0, low, high, low, high])
    s = width(sd)
    return np.array([2.0, c, s, *_bounds(c, WS_TRUNCATE * s, bounds)])


def draw_ws_law(c: float, rng: np.random.Generator) -> np.ndarray:
    """A wind speed law around the condition's speed *c* (module docstring)."""
    return draw_law(c, rng, WS_SHARES, *(WIDTH_LOG_RANGES["ws"] if WIDTH_LOG else (WS_HALF_WIDTH, WS_SD)), WS_BOUNDS,
                    WIDTH_LOG)


def draw_ti_law(c: float, rng: np.random.Generator) -> np.ndarray:
    """An ambient TI law around the condition's TI *c*."""
    return draw_law(c, rng, TI_SHARES, *(WIDTH_LOG_RANGES["ti"] if WIDTH_LOG else (TI_HALF_WIDTH, TI_SD)), TI_BOUNDS,
                    WIDTH_LOG)


def draw_wd_law(rng: np.random.Generator) -> np.ndarray:
    """A direction offset law (degrees) around 0."""
    return draw_law(0.0, rng, WD_SHARES, *(WIDTH_LOG_RANGES["wd"] if WIDTH_LOG else (WD_HALF_WIDTH, WD_SD)), None,
                    WIDTH_LOG)


def ws_inverse(law: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The law's quantile function at *u* (any shape in [0, 1))."""
    u = np.asarray(u, dtype=float)
    kind, a, b, low, high = law
    if kind == 0:
        return np.full(u.shape, a)
    if kind == 1:
        return low + u * (high - low)
    lo, hi = ndtr((low - a) / b), ndtr((high - a) / b)
    return np.clip(a + b * ndtri(lo + u * (hi - lo)), low, high)


def ws_mean(law: np.ndarray) -> float:
    """The law's mean (the nominal speed the wrapped model reads): a delta's value, a uniform's centre, a truncated
    normal's mean."""
    kind, a, b, low, high = law
    if kind == 0:
        return float(a)
    if kind == 1:
        return float(0.5 * (low + high))
    alpha, beta = (low - a) / b, (high - a) / b
    pdf = lambda x: np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)  # noqa: E731
    return float(a + b * (pdf(alpha) - pdf(beta)) / (ndtr(beta) - ndtr(alpha)))


def hub_of(d: float) -> float:
    return HUB_FIT[0] + HUB_FIT[1] * d


def draw_type_law(rng: np.random.Generator) -> dict:
    """A turbine type law (module docstring): ``kind``, ``set`` (`SET_MAX`, 4), ``box`` (3, 2)."""
    kind = int(rng.choice(3, p=TYPE_SHARES))
    table = np.zeros((SET_MAX, 4))
    box = np.zeros((3, 2))
    if kind == 0:
        table[0] = (*PF15, 1.0)
    elif kind == 1:
        m = int(rng.integers(2, SET_MAX + 1))
        chosen = np.sort(rng.choice(len(CATALOGUE), m, replace=False))
        table[:m, :3] = np.array(CATALOGUE)[chosen]
        table[:m, 3] = rng.dirichlet(np.ones(m))
    else:
        d = rng.uniform(*BOX_DIAMETER)
        hd = rng.uniform(*BOX_HALF_WIDTH)
        hh = rng.uniform(*HUB_HALF_WIDTH)
        p = SPECIFIC_POWER * np.pi * d * d / 4.0
        hp = rng.uniform(*POWER_HALF_SHARE) * p
        box[0] = (d - hd, d + hd)
        low = max(hub_of(d) - hh, (d + hd) / 2.0 + CLEARANCE)  # the largest rotor keeps its clearance
        box[1] = (low, max(low, hub_of(d) + hh))
        box[2] = (p - hp, p + hp)
    return {"kind": kind, "set": table, "box": box}


def type_inverse(law: dict, u: np.ndarray) -> np.ndarray:
    """``(n, 3)`` (D, H, P) of the law's inverse transform at *u* ``(n, 3)`` (module docstring)."""
    u = np.asarray(u, dtype=float)
    if law["kind"] == 0:
        return np.repeat(law["set"][:1, :3], len(u), 0)
    if law["kind"] == 1:
        table = law["set"][law["set"][:, 3] > 0]
        edges = np.cumsum(table[:, 3])
        pick = np.minimum(np.searchsorted(edges / edges[-1], u[:, 0], side="right"), len(table) - 1)
        return table[pick, :3]
    if law["kind"] == COPULA:  # the marginals at the copula's correlated uniforms (independent *u* turned by R)
        z = ndtri(np.clip(u, 1e-12, 1.0 - 1e-12)) @ np.linalg.cholesky(normal_correlation(law["corr"])).T
        v = ndtr(z)
        return np.column_stack([ws_inverse(law["marginals"][k], v[:, k]) for k in range(3)])
    box = law["box"]
    return box[:, 0] + u * (box[:, 1] - box[:, 0])


def nominal(law: dict) -> np.ndarray:
    """``(3,)`` the type the wrapped model reads (module docstring)."""
    if law["kind"] == 2:
        return law["box"].mean(1)
    if law["kind"] == COPULA:
        return np.array([ws_mean(m) for m in law["marginals"]])
    table = law["set"]
    w = table[:, 3] / table[:, 3].sum()
    return (table[:, :3] * w[:, None]).sum(0)


def top(law: dict) -> float:
    """The highest rotor top (m) the law allows."""
    if law["kind"] in (2, COPULA):
        return float(law["box"][1, 1] + law["box"][0, 1] / 2.0)
    table = law["set"][law["set"][:, 3] > 0]
    return float((table[:, 1] + table[:, 0] / 2.0).max())


def largest_diameter(law: dict) -> float:
    if law["kind"] in (2, COPULA):
        return float(law["box"][0, 1])
    return float(law["set"][law["set"][:, 3] > 0, 0].max())


def type_atoms(law: dict) -> tuple[np.ndarray, np.ndarray]:
    """The ``quantile`` encoding's type set: ``(m, 3)`` values and ``(m,)`` weights (module docstring; a copula law's
    `copula_atoms`)."""
    if law["kind"] == COPULA:
        return copula_atoms(law)
    if law["kind"] == 2:
        box = law["box"]
        corners = np.array([[box[0, i], box[1, j], box[2, k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        return corners, np.full(8, 1.0 / 8.0)
    table = law["set"][law["set"][:, 3] > 0]
    return table[:, :3].copy(), table[:, 3] / table[:, 3].sum()


# ---- encodings ----

def ws_features(ws: np.ndarray) -> np.ndarray:
    """``(n, FEATURES)`` of wind speeds *ws* (m/s): (ws / 10 - 1, 0, 0, 0)."""
    out = np.zeros((len(ws), FEATURES), dtype=np.float32)
    out[:, 0] = np.asarray(ws) / 10.0 - 1.0
    return out


def rated_speed(t: np.ndarray) -> np.ndarray:
    """The idealised turbine's rated speed (m/s) of types *t* ``(n, 3)``: P = cp rho A v^3 / 2 solved for v."""
    return (2.0 * t[:, 2] / (RECORD["cp_max"] * RHO * np.pi * t[:, 0] ** 2 / 4.0)) ** (1.0 / 3.0)


def type_features(t: np.ndarray) -> np.ndarray:
    """``(n, FEATURES)`` of types *t* ``(n, 3)``: their D, H, P and rated speed relative to PF15's."""
    t = np.asarray(t, dtype=float)
    ref = rated_speed(np.array([PF15]))[0]
    return np.column_stack([t[:, 0] / PF15[0] - 1.0, t[:, 1] / PF15[1] - 1.0, t[:, 2] / PF15[2] - 1.0,
                            rated_speed(t) / ref - 1.0]).astype(np.float32)


def encode_ws(law: np.ndarray, encoding: str, rng: np.random.Generator | None = None, k: int = K) -> dict:
    """One wind speed law as the model's item: ``points`` (k, FEATURES) and ``weights`` (k,), with ``quantile`` also
    ``vector`` (k,) (the quantile vector, ws / 10 - 1)."""
    if encoding == "quantile":
        q = ws_inverse(law, (np.arange(k) + 0.5) / k)
        return {"points": ws_features(q), "weights": np.full(k, 1.0 / k, np.float32),
                "vector": (q / 10.0 - 1.0).astype(np.float32)}
    u = base_points(k)[:, 0] if encoding == "qmc" else rng.random(k)
    return {"points": ws_features(ws_inverse(law, u)), "weights": np.full(k, 1.0 / k, np.float32)}


def encode_type(law: dict, encoding: str, rng: np.random.Generator | None = None, k: int = K) -> dict:
    """One turbine type law as the model's item: ``points`` (m, FEATURES) and ``weights`` (m,)."""
    if encoding == "quantile":
        values, weights = type_atoms(law)
        return {"points": type_features(values), "weights": weights.astype(np.float32)}
    u = base_points(k) if encoding == "qmc" else rng.random((k, 3))
    return {"points": type_features(type_inverse(law, u)), "weights": np.full(k, 1.0 / k, np.float32)}


def encode_scalar(law: np.ndarray, kind: str, k: int = K) -> np.ndarray:
    """A scalar law of *kind* (`SCALARS`) as its quantile vector ``(k,)`` at the levels (i + 1/2) / k, scaled by
    `SCALAR_SCALE` (the wind speed's equals ``encode_ws``'s ``vector``)."""
    a, b = SCALAR_SCALE[kind]
    return ((ws_inverse(law, (np.arange(k) + 0.5) / k) - a) / b).astype(np.float32)


def rotate(xy: np.ndarray, offset_deg: float) -> np.ndarray:
    """Coordinates ``(n, 2)`` turned anticlockwise by *offset_deg* about the origin: the frame's wind (from 270, along
    +x) on them is wind from 270 + offset on *xy* (module docstring)."""
    a = np.deg2rad(offset_deg)
    c, s = np.cos(a), np.sin(a)
    return np.column_stack([c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]])


# ---- truths ----

def truth_ws(law: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """*n* hidden wind speeds of the law (a delta: its value exactly)."""
    return ws_inverse(law, rng.random(n))


def truth_types(law: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """``(n, 3)`` hidden types (D, H, P) of the law."""
    return type_inverse(law, rng.random((n, 3)))


def normal_correlation(rho: np.ndarray) -> np.ndarray:
    """``(3, 3)`` the Gaussian copula's normal-score correlation of the rank correlations *rho* ``(3,)``."""
    r = np.eye(3)
    for (i, j), value in zip(CORR_PAIRS, rho):
        r[i, j] = r[j, i] = 2.0 * np.sin(np.pi * value / 6.0)
    return r


def draw_correlation(laws: tuple, rng: np.random.Generator) -> np.ndarray:
    """``(3,)`` rank correlations of a statement whose (ws, ti, wd) laws are *laws* (module docstring)."""
    open_ = [int(law[0]) != 0 for law in laws]
    pairs = [k for k, (i, j) in enumerate(CORR_PAIRS) if open_[i] and open_[j]]
    rho = np.zeros(3)
    if not pairs or rng.random() < CORR_INDEPENDENT:
        return rho
    while True:
        rho[pairs] = rng.uniform(-CORR_MAX, CORR_MAX, len(pairs))
        if np.linalg.eigvalsh(normal_correlation(rho)).min() > CORR_MIN_EIGEN:
            return rho


def fixed_correlation(laws: tuple, value: float) -> np.ndarray:
    """``(3,)`` the test arms' rank correlations: rho(ws, ti) = *value* where both laws are open, the others 0."""
    rho = np.zeros(3)
    if int(laws[0][0]) != 0 and int(laws[1][0]) != 0:
        rho[0] = value
    return rho


def copula_uniforms(rho: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """``(n, 3)`` uniforms of the Gaussian copula of *rho* (the same normal draws for every *rho*: paired arms)."""
    z = rng.standard_normal((n, 3)) @ np.linalg.cholesky(normal_correlation(rho)).T
    return np.clip(ndtr(z), 1e-12, 1.0 - 1e-12)


def is_pf15(t) -> bool:
    return tuple(float(v) for v in t) == PF15


def law_record(law: dict) -> dict:
    """A type law as JSON."""
    return {"kind": TYPE_KINDS[law["kind"]], "set": law["set"].tolist(), "box": law["box"].tolist()}


def law_from(kind: int, table: np.ndarray, box: np.ndarray, marginals: np.ndarray | None = None,
             corr: np.ndarray | None = None, mixed: bool = False) -> dict:
    """A type law from its stored parts (a copula law's ``marginals`` (3, 5) and ``corr`` (3,) too; *mixed*: each
    turbine of the farm draws its own type, else the farm's turbines share one)."""
    law = {"kind": int(kind), "set": np.asarray(table, dtype=float), "box": np.asarray(box, dtype=float)}
    if int(kind) == COPULA:
        law.update(marginals=np.asarray(marginals, dtype=float), corr=np.asarray(corr, dtype=float))
    if mixed:
        law["mixed"] = True
    return law


# ---- turbine type laws v3: marginals plus a copula, no driver property ----

def type_copula_law(marginals, corr=None, mixed: bool = False) -> dict:
    """A copula type law from *marginals* (three scalar laws, (kind, a, b, low, high) as `draw_law`'s, or a dict of
    `PROPERTIES` to them; delta 0, uniform 1, truncated normal 2) and *corr* (three rank correlations in `CORR_PAIRS`
    order, a (3, 3) matrix, or None: independent). Validated (`validate_type_copula`)."""
    if isinstance(marginals, dict):
        marginals = [marginals[p] for p in PROPERTIES]
    marginals = np.asarray(marginals, dtype=float).reshape(3, 5)
    corr = np.zeros(3) if corr is None else np.asarray(corr, dtype=float)
    if corr.shape == (3, 3):
        if not np.allclose(corr, corr.T) or not np.allclose(np.diag(corr), 1.0):
            raise ValueError("a rank correlation matrix is symmetric with ones on its diagonal")
        corr = np.array([corr[i, j] for i, j in CORR_PAIRS])
    law = {"kind": COPULA, "set": np.zeros((SET_MAX, 4)), "box": marginals[:, 3:5].copy(), "marginals": marginals,
           "corr": corr, **({"mixed": True} if mixed else {})}
    validate_type_copula(law)
    return law


def validate_type_copula(law: dict) -> None:
    """A copula type law's checks: rank correlations in (-1, 1) with a positive definite normal-score matrix, every
    marginal inside its own ends, positive diameters and powers, and the lowest hub at least the largest radius plus
    `CLEARANCE` (so every turbine the law allows keeps its tip clearance)."""
    m, corr = law["marginals"], law["corr"]
    if np.any(np.abs(corr) >= 1.0):
        raise ValueError(f"rank correlations {corr} must lie in (-1, 1)")
    smallest = float(np.linalg.eigvalsh(normal_correlation(corr)).min())
    if smallest <= 0.0:
        raise ValueError(f"rank correlations {corr} give a matrix that is not positive definite (eigenvalue {smallest:.3g})")
    for name, row in zip(PROPERTIES, m):
        if int(row[0]) not in (0, 1, 2) or row[3] > row[4] or (int(row[0]) == 0 and row[3] != row[4]):
            raise ValueError(f"{name}: law {row} is not a delta, uniform or truncated normal with low <= high")
    if m[0, 3] <= 0.0 or m[2, 3] <= 0.0:
        raise ValueError("diameters and powers are positive")
    if m[1, 3] < m[0, 4] / 2.0 + CLEARANCE:
        raise ValueError(f"the lowest hub {m[1, 3]:.1f} m is below the largest radius plus {CLEARANCE:.0f} m")


def estimate_type_correlation(catalogue, box, min_count: int = CATALOGUE_MIN) -> np.ndarray:
    """Rank correlations (`CORR_PAIRS` order) of the turbines of *catalogue* ``(n, 3)`` (D, hub, P) inside *box*
    ``(3, 2)`` (each property's low and high), so a planner need not guess them: Spearman's rho of each pair, zero
    for a pair whose values do not vary, independence (zeros) with fewer than *min_count* turbines inside, and shrunk
    towards zero until the normal-score matrix is positive definite (smallest eigenvalue above `CORR_MIN_EIGEN`)."""
    from scipy.stats import spearmanr

    t, box = np.asarray(catalogue, dtype=float).reshape(-1, 3), np.asarray(box, dtype=float)
    inside = t[np.all((t >= box[:, 0]) & (t <= box[:, 1]), axis=1)]
    rho = np.zeros(3)
    if len(inside) < min_count:
        return rho
    for k, (i, j) in enumerate(CORR_PAIRS):
        if np.ptp(inside[:, i]) > 0 and np.ptp(inside[:, j]) > 0:
            rho[k] = float(spearmanr(inside[:, i], inside[:, j])[0])
    rho = np.clip(rho, -0.95, 0.95)
    for shrink in np.linspace(1.0, 0.0, 21):
        if np.linalg.eigvalsh(normal_correlation(shrink * rho)).min() > CORR_MIN_EIGEN:
            return shrink * rho
    return np.zeros(3)


def copula_atoms(law: dict) -> tuple[np.ndarray, np.ndarray]:
    """A copula law as 8 weighted atoms, no sampling: the corners of each property's 1/4 and 3/4 quantiles, weighted
    by the copula's probability of the matching orthant of normal scores (positive and negative correlations move
    weight to the agreeing or the opposite corners; independence gives 1/8 each)."""
    from scipy.stats import multivariate_normal

    q = np.array([ws_inverse(m, np.array([0.25, 0.75])) for m in law["marginals"]])  # (3, 2)
    r = normal_correlation(law["corr"])
    corners, weights = [], []
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                s = np.array([1.0 if b else -1.0 for b in (i, j, k)])
                corners.append([q[0, i], q[1, j], q[2, k]])
                weights.append(multivariate_normal(mean=np.zeros(3), cov=r * np.outer(s, s)).cdf(np.zeros(3)))
    weights = np.maximum(np.array(weights), 0.0)
    return np.array(corners), weights / weights.sum()


def _v3_marginal(c: float, rng: np.random.Generator, low_bound: float = 0.0) -> np.ndarray:
    """A property's law around *c* (`V3_LAW_SHARES`, a log-uniform width share of *c*), its ends at least *low_bound*."""
    kind = int(rng.choice(3, p=V3_LAW_SHARES))
    if kind == 0:
        return np.array([0.0, c, 0.0, c, c])
    share = float(np.exp(rng.uniform(*np.log(V3_WIDTH_SHARE))))
    if kind == 1:
        low, high = max(c * (1.0 - share), low_bound), c * (1.0 + share)
        return np.array([1.0, low, high, low, high])
    sd = c * share
    return np.array([2.0, c, sd, max(c - TRUNCATE_V3 * sd, low_bound), c + TRUNCATE_V3 * sd])


def draw_type_law_v3(rng: np.random.Generator, mixed_share: float = 0.0) -> dict:
    """A v3 turbine type law (`V3_SHARES`): a delta or a weighted set of random valid turbines (D uniform on
    `V3_DIAMETER`, the hub `V3_HUB_ABOVE` above its lowest valid value, P at a specific power uniform on
    `V3_SPECIFIC_POWER`), or a copula law whose three properties draw their own law kinds and widths around such a
    turbine (the hub's lower end raised to keep the clearance of the largest diameter) and whose rank correlations
    are drawn as the flow's (`draw_correlation`: half independent, the rest up to `CORR_MAX`). With probability
    *mixed_share* the farm is mixed: each turbine draws its own type."""
    def turbine() -> tuple[float, float, float]:
        d = float(rng.uniform(*V3_DIAMETER))
        hub = d / 2.0 + CLEARANCE + float(rng.uniform(*V3_HUB_ABOVE))
        return d, hub, float(rng.uniform(*V3_SPECIFIC_POWER)) * np.pi * d * d / 4.0

    kind = int(rng.choice(3, p=V3_SHARES))
    mixed = bool(rng.random() < mixed_share)
    table = np.zeros((SET_MAX, 4))
    if kind == 0:
        table[0] = (*turbine(), 1.0)
        return law_from(0, table, np.zeros((3, 2)), mixed=mixed)
    if kind == 1:
        m = int(rng.integers(2, SET_MAX + 1))
        table[:m, :3] = [turbine() for _ in range(m)]
        table[:m, 3] = rng.dirichlet(np.ones(m))
        return law_from(1, table, np.zeros((3, 2)), mixed=mixed)
    d, hub, power = turbine()
    m_d = _v3_marginal(d, rng)
    m_hub = _v3_marginal(hub, rng)
    lowest = m_d[4] / 2.0 + CLEARANCE
    if m_hub[3] < lowest:  # raise the hub law so every diameter keeps its clearance
        m_hub = m_hub + np.array([0.0, lowest - m_hub[3], 0.0, lowest - m_hub[3], lowest - m_hub[3]])
        if int(m_hub[0]) == 1:
            m_hub[1], m_hub[2] = m_hub[3], m_hub[4]
    m_p = _v3_marginal(power, rng)
    corr = draw_correlation((m_d, m_hub, m_p), rng)
    return type_copula_law([m_d, m_hub, m_p], corr, mixed=mixed)
