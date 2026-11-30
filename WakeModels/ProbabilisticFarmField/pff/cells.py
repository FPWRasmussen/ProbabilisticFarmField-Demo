"""PFF v2 stage 1: a farm as a set of cells (report/pff_v2_cells.md, design approved 10 Nov 2026).

The map of a farm statement is the mean of its valid layouts: the expected number of turbines at each place. A cell is
a patch of the farm area, clipped exactly to the outline, that carries

* its weight: the expected number of turbines in it (the map integrated over the patch),
* its centre and its size and shape: the mean and the second central moments (covariance, m^2) of where a turbine of
  the cell stands.

A known turbine is the collapsed cell: weight 1, its exact position, covariance 0 (`known_cells`).

The cut (`cut`): a square grid in a frame rotated by *angle* about the origin and shifted by *origin*, adaptive: squares
of side *root* are halved wherever they touch the outline (its holes' rings included) down to side *leaf*, then clipped
to the farm with shapely. A clipped piece smaller than `SLIVER` of its square joins the neighbour it shares the longest
border with. Holes and farms of several pieces work (a square's clip may itself have several parts: one cell). The
cells partition the farm exactly: their areas sum to the farm's area and nothing lies outside it.

The map is given as layout draws (`cells_from_draws`): a cell's weight is the mean count of drawn turbines in it, so
the weights sum exactly to the mean turbine count. The centre and covariance come from the drawn turbines of the cell,
shrunk towards the patch's own centroid and second moments (uniform over the patch) with `PRIOR_COUNT` pseudo-turbines,
so a cell with few drawn turbines falls back to its patch. Cells without drawn turbines carry no weight and give no
token.

A map may instead be given as a stated density raster (1 Dec, report/pff_uncertain.md Section 11, `cells_from_density`):
expected turbines per m^2 on square pixels, each pixel's mass going to the cell holding its centre, the weight its sum,
the centre and covariance its mass-weighted moments plus each pixel's own spread. No draws, no shrinkage: the limit
of `cells_from_draws` for many draws. `density_from_draws` makes such a raster from layout draws (training, checks).

Random cuts (`scene_cells`): every time a statement is shown the leaf size, the grid's offset and its rotation are
drawn anew, and the leaf (then the root) is doubled until the scene's cells fit a token budget, so the finest cells
stay at the outline edges. `halved` gives the same cut with the leaf halved (the cut test after training).

Everything here is numpy and shapely (>= 2.0) in one frame (m), the caller's (the wind frame of a row).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely

SLIVER = 0.2  # a clipped piece below this share of its square joins a neighbour
PRIOR_COUNT = 2.0  # pseudo-turbines of the patch's own moments in a cell's centre and covariance
ROOT_D, LEAVES_D = 4.0, (0.5, 1.0, 2.0)  # largest square and the leaf sizes a random cut draws from (rotor diameters)
MAX_ROOT_D = 16.0  # the budget never coarsens beyond this


def _moments(geoms: np.ndarray, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per polygon (or multipolygon, holes allowed) of *geoms*: area, first moments ``(N, 2)`` and second raw moments
    ``(N, 2, 2)`` of the uniform measure on it, in coordinates less *shift* (Green's formulas over every ring;
    `shapely.normalize` orients exteriors clockwise and holes counter-clockwise, so the signed sums subtract holes)."""
    geoms = np.asarray(geoms, dtype=object)
    parts, part_owner = shapely.get_parts(shapely.normalize(geoms), return_index=True)  # a multipolygon's polygons
    rings, ring_part = shapely.get_rings(parts, return_index=True)
    owner = part_owner[ring_part]
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    xy = xy - shift
    same = ring[:-1] == ring[1:]
    x0, y0, x1, y1 = xy[:-1, 0][same], xy[:-1, 1][same], xy[1:, 0][same], xy[1:, 1][same]
    of = owner[ring[:-1][same]]
    n = len(geoms)
    c = x0 * y1 - x1 * y0
    total = lambda v: -np.bincount(of, v, n)  # noqa: E731  (clockwise exteriors: signed sums are negative)
    area = total(c) / 2.0
    first = np.stack([total((x0 + x1) * c), total((y0 + y1) * c)], -1) / 6.0
    xx = total((x0 * x0 + x0 * x1 + x1 * x1) * c) / 12.0
    yy = total((y0 * y0 + y0 * y1 + y1 * y1) * c) / 12.0
    xy_ = total((x0 * y1 + 2.0 * x0 * y0 + 2.0 * x1 * y1 + x1 * y0) * c) / 24.0
    second = np.stack([np.stack([xx, xy_], -1), np.stack([xy_, yy], -1)], -2)
    return area, first, second


@dataclass
class Cut:
    """A farm cut into C cells. ``area`` (C,), ``centre`` (C, 2) and ``cov`` (C, 2, 2): the patches' areas, centroids
    and second central moments (the caller's frame). ``side`` (C,): the largest square of each cell. ``pieces``: the
    clipped squares (shapely, the caller's frame) and ``piece_cell`` their cells. ``settings``: root, leaf, origin,
    angle. `locate` gives the cell of points."""

    area: np.ndarray
    centre: np.ndarray
    cov: np.ndarray
    side: np.ndarray
    pieces: np.ndarray
    piece_cell: np.ndarray
    settings: dict
    _levels: list = field(default_factory=list, repr=False)  # (side, sorted keys, cells) per square size

    def __len__(self) -> int:
        return len(self.area)

    def patches(self) -> list:
        """Each cell's patch (shapely, the union of its pieces)."""
        return [shapely.union_all(self.pieces[self.piece_cell == c]) for c in range(len(self))]

    def locate(self, xy: np.ndarray) -> np.ndarray:
        """``(N,)`` the cell of every point: the cell of the square holding it, else (a point outside every clipped
        square, e.g. a turbine a rounding error outside the outline) the cell with the nearest centre."""
        from scipy.spatial import cKDTree

        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = np.full(len(xy), -1, dtype=np.int64)
        local = _rotate(xy, -self.settings["angle"]) - np.asarray(self.settings["origin"])
        for side, keys, cells in self._levels:
            ij = np.floor(local / side).astype(np.int64)
            key = _key(ij[:, 0], ij[:, 1])
            at = np.clip(np.searchsorted(keys, key), 0, len(keys) - 1)
            hit = (keys[at] == key) & (out < 0)
            out[hit] = cells[at[hit]]
        if (out < 0).any():
            out[out < 0] = cKDTree(self.centre).query(xy[out < 0])[1]
        return out


def _key(i: np.ndarray, j: np.ndarray) -> np.ndarray:
    return (i.astype(np.int64) + (1 << 30)) * (1 << 31) + (j.astype(np.int64) + (1 << 30))


def _rotate(xy: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return xy @ np.array([[c, s], [-s, c]])


def _rotate_geometry(geom, angle: float):
    c, s = np.cos(angle), np.sin(angle)
    return shapely.transform(geom, lambda p: p @ np.array([[c, s], [-s, c]]))


def _polygonal(geoms: np.ndarray) -> np.ndarray:
    """*geoms* with every geometry collection (a clip that also touches the outline along a line or at a point)
    reduced to its polygons."""
    geoms = np.asarray(geoms, dtype=object).copy()
    for k in np.flatnonzero(shapely.get_type_id(geoms) == 7):
        parts = shapely.get_parts(geoms[k])
        geoms[k] = shapely.multipolygons(parts[shapely.get_type_id(parts) == 3])
    return geoms


def cut(farm, root: float, leaf: float, origin=(0.0, 0.0), angle: float = 0.0, sliver: float = SLIVER) -> Cut:
    """*farm* (shapely Polygon or MultiPolygon, holes allowed) cut into cells (module docstring): squares of side
    *root* (m) on the grid through *origin* rotated by *angle* (rad), halved where they touch the outline down to
    *leaf* (root / leaf is rounded to a power of two), clipped, slivers merged."""
    levels = max(0, int(round(np.log2(root / leaf))))
    root = leaf * 2 ** levels
    origin = np.asarray(origin, dtype=float)
    local = _rotate_geometry(farm, -angle) if angle else farm
    shapely.prepare(local)
    boundary = local.boundary
    shapely.prepare(boundary)
    x0, y0, x1, y1 = local.bounds
    i = np.arange(np.floor((x0 - origin[0]) / root), np.ceil((x1 - origin[0]) / root))
    j = np.arange(np.floor((y0 - origin[1]) / root), np.ceil((y1 - origin[1]) / root))
    ii, jj = (v.ravel().astype(np.int64) for v in np.meshgrid(i, j, indexing="ij"))
    side = root
    pieces, sides, keys = [], [], []
    for level in range(levels + 1):
        boxes = shapely.box(origin[0] + ii * side, origin[1] + jj * side, origin[0] + (ii + 1) * side,
                            origin[1] + (jj + 1) * side)
        hit = shapely.intersects(local, boxes)
        ii, jj, boxes = ii[hit], jj[hit], boxes[hit]
        edge = shapely.intersects(boundary, boxes)
        whole = ~edge
        pieces.append(boxes[whole]), sides.append(np.full(int(whole.sum()), side)), keys.append((ii[whole], jj[whole]))
        ii, jj, boxes = ii[edge], jj[edge], boxes[edge]
        if level == levels:
            clipped = _polygonal(shapely.intersection(boxes, local))
            keep = shapely.area(clipped) > 0.0
            pieces.append(clipped[keep]), sides.append(np.full(int(keep.sum()), side)), keys.append((ii[keep], jj[keep]))
            break
        ii, jj = (np.concatenate([2 * ii + a for a in (0, 0, 1, 1)]), np.concatenate([2 * jj + b for b in (0, 1, 0, 1)]))
        side = side / 2.0
    pieces, sides = np.concatenate(pieces), np.concatenate(sides)
    ki, kj = np.concatenate([k[0] for k in keys]), np.concatenate([k[1] for k in keys])
    if not len(pieces):
        raise ValueError("the farm has no area")
    cell = _merge_slivers(pieces, sides, sliver)
    n = int(cell.max()) + 1
    shift = np.asarray(shapely.centroid(local).coords[0])
    area_p, first_p, second_p = _moments(pieces, shift)
    area = np.bincount(cell, area_p, n)
    first = np.stack([np.bincount(cell, first_p[:, c], n) for c in (0, 1)], -1)
    second = np.stack([np.stack([np.bincount(cell, second_p[:, c, d], n) for d in (0, 1)], -1) for c in (0, 1)], -2)
    mean = first / area[:, None]
    cov = second / area[:, None, None] - mean[:, :, None] * mean[:, None, :]
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    centre = (mean + shift) @ rotation.T
    cov = rotation @ cov @ rotation.T
    cell_side = np.zeros(n)
    np.maximum.at(cell_side, cell, sides)
    levels_ = []
    for s in np.unique(sides):
        at = sides == s
        key = _key(ki[at], kj[at])
        order = np.argsort(key)
        levels_.append((float(s), key[order], cell[at][order]))
    world = _rotate_geometry(pieces, angle) if angle else pieces
    return Cut(area, centre, 0.5 * (cov + cov.transpose(0, 2, 1)), cell_side, world, cell,
               {"root": float(root), "leaf": float(leaf), "origin": origin.tolist(), "angle": float(angle),
                "sliver": float(sliver)}, levels_)


def _merge_slivers(pieces: np.ndarray, sides: np.ndarray, sliver: float) -> np.ndarray:
    """The cell of every piece: each piece its own, then (smallest first) every cell whose area is below *sliver* of its
    square joins the neighbouring cell it shares the longest border with (none: it stays)."""
    n = len(pieces)
    area = shapely.area(pieces)
    small = np.flatnonzero(area < sliver * sides ** 2)
    parent = np.arange(n)
    if not len(small):
        return parent

    def find(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    tree = shapely.STRtree(pieces)
    members = {int(k): [int(k)] for k in small}
    total = area.copy()
    for k in small[np.argsort(area[small], kind="stable")]:
        k = int(k)
        if find(k) != k or total[k] >= sliver * sides[k] ** 2:  # joined already, or grown by smaller slivers
            continue
        shared: dict[int, float] = {}
        for piece in members[k]:
            near = tree.query(pieces[piece], predicate="intersects")
            length = shapely.length(shapely.intersection(pieces[piece], pieces[near]))
            for other, border in zip(near.tolist(), length.tolist()):
                group = find(other)
                if group != k and border > 0.0:
                    shared[group] = shared.get(group, 0.0) + border
        if not shared:
            continue
        best = max(shared, key=lambda g: (shared[g], -g))
        parent[k] = best
        total[best] += total[k]
        members.setdefault(best, [best]).extend(members.pop(k))
    root = np.array([find(k) for k in range(n)])
    return np.unique(root, return_inverse=True)[1]


def halved(farm, made: Cut) -> Cut:
    """The cut *made* with its leaf halved (same root, origin and rotation): finer cells at the outline only."""
    s = made.settings
    return cut(farm, s["root"], s["leaf"] / 2.0, s["origin"], s["angle"], s["sliver"])


def cells_from_draws(made: Cut, draws: list[np.ndarray], moments: str = "draws", prior: float = PRIOR_COUNT) -> dict:
    """The cell tokens of a map given as layout *draws* (each ``(n_k, 2)``, K of them, or the tuple of every drawn
    turbine ``(N, 2)`` and K) on the cut *made*: ``xy``
    (A, 2) centres, ``weight`` (A,) mean counts (their sum is exactly the mean turbine count), ``cov`` (A, 2, 2),
    ``cell`` (A,) the cells of *made* that hold drawn turbines (the others give no token), ``count`` (A,) their drawn
    turbines. *moments*: "draws" (the drawn turbines' mean and covariance shrunk towards the patch's with *prior*
    pseudo-turbines) or "patch" (the patch's centroid and second moments)."""
    if isinstance(draws, tuple):  # (every drawn turbine (N, 2), K)
        xy, k = np.asarray(draws[0], dtype=float).reshape(-1, 2), int(draws[1])
    else:
        k = len(draws)
        xy = np.vstack(draws).astype(float) if k else np.zeros((0, 2))
    label = made.locate(xy)
    c = len(made)
    n = np.bincount(label, minlength=c).astype(float)
    used = np.flatnonzero(n > 0)
    centre, cov = made.centre[used], made.cov[used]
    if moments == "draws":
        shift = made.centre.mean(0)
        p = xy - shift
        s1 = np.stack([np.bincount(label, p[:, a], c) for a in (0, 1)], -1)[used]
        s2 = np.stack([np.stack([np.bincount(label, p[:, a] * p[:, b], c) for b in (0, 1)], -1) for a in (0, 1)],
                      -2)[used]
        m0 = centre - shift
        total = (n[used] + prior)[:, None]
        mean = (s1 + prior * m0) / total
        second = (s2 + prior * (cov + m0[:, :, None] * m0[:, None, :])) / total[:, :, None]
        cov = second - mean[:, :, None] * mean[:, None, :]
        centre = mean + shift
    elif moments != "patch":
        raise ValueError(f"moments is 'draws' or 'patch', got {moments!r}")
    return {"xy": centre, "weight": n[used] / k, "cov": 0.5 * (cov + cov.transpose(0, 2, 1)), "cell": used,
            "count": n[used]}


def density_from_draws(draws, pixel: float, bounds: tuple) -> dict:
    """A density raster (`cells_from_density`) of layout *draws* (as `cells_from_draws` takes them): drawn turbines per
    pixel of side *pixel* (m) over the box *bounds* (x0, y0, x1, y1), divided by K and the pixel's area."""
    if isinstance(draws, tuple):
        xy, k = np.asarray(draws[0], dtype=float).reshape(-1, 2), int(draws[1])
    else:
        k, xy = len(draws), np.vstack(draws).astype(float)
    x0, y0, x1, y1 = bounds
    nx, ny = int(np.ceil((x1 - x0) / pixel)), int(np.ceil((y1 - y0) / pixel))
    counts, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=(ny, nx),
                                  range=((y0, y0 + ny * pixel), (x0, x0 + nx * pixel)))
    return {"origin": (float(x0), float(y0)), "pixel": float(pixel), "rho": counts / (k * pixel * pixel)}


def cells_from_density(made: Cut, density: dict) -> dict:
    """The cell tokens of a map given as a density raster *density* (``origin`` (x0, y0) of its lower left corner,
    ``pixel`` side (m), and either ``rho`` (ny, nx) expected turbines per m^2 or, sparse, ``shape`` (ny, nx) with the
    non-zero pixels' flat ``index`` and their ``rho``, `sparse_raster`) on the cut *made*, keys as `cells_from_draws`'s:
    each pixel's mass rho p^2 in the cell holding its centre, ``weight`` its sum, ``xy`` and ``cov`` its mass-weighted
    mean and second central moments plus p^2 / 12 per axis (the pixel's own spread), ``count`` the mass too."""
    p = float(density["pixel"])
    if "index" in density:
        iy, ix = np.divmod(np.asarray(density["index"], dtype=np.int64), int(density["shape"][1]))
        mass = np.asarray(density["rho"], dtype=float) * p * p
    else:
        rho = np.asarray(density["rho"], dtype=float)
        iy, ix = np.nonzero(rho > 0)
        mass = rho[iy, ix] * p * p
    xy = np.column_stack([density["origin"][0] + (ix + 0.5) * p, density["origin"][1] + (iy + 0.5) * p])
    label = made.locate(xy) if len(xy) else np.zeros(0, np.int64)
    c = len(made)
    w = np.bincount(label, mass, c)
    used = np.flatnonzero(w > 0)
    shift = made.centre.mean(0)
    q = xy - shift
    s1 = np.stack([np.bincount(label, mass * q[:, a], c) for a in (0, 1)], -1)[used]
    s2 = np.stack([np.stack([np.bincount(label, mass * q[:, a] * q[:, b], c) for b in (0, 1)], -1) for a in (0, 1)],
                  -2)[used]
    weight = w[used]
    mean = s1 / weight[:, None]
    cov = s2 / weight[:, None, None] - mean[:, :, None] * mean[:, None, :] + np.eye(2) * p * p / 12.0
    return {"xy": mean + shift, "weight": weight, "cov": 0.5 * (cov + cov.transpose(0, 2, 1)), "cell": used,
            "count": weight}


def sparse_raster(density: dict) -> dict:
    """A dense raster (`density_from_draws`) as its non-zero pixels (`cells_from_density`'s sparse form)."""
    flat = np.asarray(density["rho"]).ravel()
    index = np.flatnonzero(flat > 0)
    return {"origin": density["origin"], "pixel": density["pixel"], "shape": np.asarray(density["rho"]).shape,
            "index": index.astype(np.int32), "rho": flat[index].astype(np.float32)}


def known_cells(xy: np.ndarray) -> dict:
    """A known farm (turbines *xy* ``(n, 2)``) as collapsed cells: weight 1 at each exact position, covariance 0."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return {"xy": xy.copy(), "weight": np.ones(len(xy)), "cov": np.zeros((len(xy), 2, 2)),
            "cell": np.arange(len(xy)), "count": np.ones(len(xy))}


def split_cell(cells: dict, index: int, share: float = 0.5) -> dict:
    """*cells* with token *index* split into two tokens at the same place (same centre and covariance) carrying
    *share* and 1 - *share* of its weight: the invariance test's input."""
    out = {}
    for key, value in cells.items():
        value = np.asarray(value)
        out[key] = np.concatenate([value, value[index:index + 1]])
    out["weight"][index] = cells["weight"][index] * share
    out["weight"][-1] = cells["weight"][index] * (1.0 - share)
    return out


def scene_cells(farms: list[dict], diameter, budget: int, rng: np.random.Generator | None = None,
                fixed: dict | None = None, moments: str = "draws", leaves: tuple = LEAVES_D) -> tuple[list[dict], dict]:
    """The cell tokens of every farm of a scene (`cells_from_draws`, `cells_from_density`, `known_cells`) and the cut's
    record.

    *farms*: per farm ``{"positions": (n, 2)}`` (a known farm) or ``{"polygon": shapely, "draws": [K layouts]}`` (a
    map), or ``{"polygon": shapely, "density": raster}`` (a map stated as a density raster, `cells_from_density`).
    *diameter*: the rotor diameter (m) the cell sizes are counted in, one number or one per farm. One cut for
    the scene: with *rng* a random one (leaf from *leaves* x *diameter*, root `ROOT_D` x
    *diameter*, origin uniform in a root square, rotation uniform on [0, pi / 2)); with *fixed* (``root_d``,
    ``leaf_d``, optional ``origin``, ``angle``) that one (neither: root `ROOT_D`, leaf 1 D, no shift or rotation). While the cells of the maps exceed *budget* tokens the cut
    is coarsened, the root and the leaf doubled in turn (the root first, to `MAX_ROOT_D`, the leaf never above the
    root): the interior coarsens before the outline edges, where the finest cells stay. Record: ``root_d``,
    ``leaf_d``, ``origin``, ``angle``, ``cells`` (tokens of the maps), ``known`` (tokens of the known farms),
    ``within_budget``."""
    size = np.broadcast_to(np.asarray(diameter, dtype=float), (len(farms),))
    if fixed is None and rng is None:
        fixed = {"root_d": ROOT_D, "leaf_d": 1.0}
    if fixed is not None:
        root_d, leaf_d = float(fixed["root_d"]), float(fixed["leaf_d"])
        origin, angle = np.asarray(fixed.get("origin", (0.0, 0.0)), dtype=float), float(fixed.get("angle", 0.0))
    else:
        root_d, leaf_d = ROOT_D, float(rng.choice(leaves))
        origin, angle = rng.uniform(0.0, ROOT_D * float(size.max()), 2), float(rng.uniform(0.0, np.pi / 2))
    maps = [k for k, f in enumerate(farms) if "polygon" in f]
    root_next = True
    while True:
        made = {k: cut(farms[k]["polygon"], root_d * size[k], leaf_d * size[k], origin, angle) for k in maps}
        tokens = {k: cells_from_density(made[k], farms[k]["density"]) if "density" in farms[k]
                  else cells_from_draws(made[k], farms[k]["draws"], moments) for k in maps}
        total = sum(len(t["weight"]) for t in tokens.values())
        if total <= budget or (root_d >= MAX_ROOT_D and leaf_d >= root_d):
            break
        if (root_next and root_d < MAX_ROOT_D) or leaf_d >= root_d:
            root_d *= 2.0
        else:
            leaf_d *= 2.0
        root_next = not root_next
    out = [tokens[k] if k in tokens else known_cells(f["positions"]) for k, f in enumerate(farms)]
    known = sum(len(f["positions"]) for f in farms if "polygon" not in f)
    return out, {"root_d": root_d, "leaf_d": leaf_d, "origin": origin.tolist(), "angle": angle, "cells": int(total),
                 "known": int(known), "within_budget": bool(total <= budget), "cuts": made}
