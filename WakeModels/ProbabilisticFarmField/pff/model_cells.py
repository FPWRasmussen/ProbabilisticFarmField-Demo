"""PFF v2 stage 1: WakeField3D with cells as tokens (report/pff_v2_cells.md, design approved 10 Nov 2026).

One network pass per question. A farm is a set of cells (pff/cells.py): a token has a centre, a weight w (expected
turbines in it), a covariance (where a turbine of the cell stands) and its turbine (D, hub, C_T table). A known turbine
is the collapsed cell (w = 1, covariance 0). `CellField` wraps WakeField3D's final model (*base*, its modules and
weights unchanged in form: initial state, C_T read, pair network, score, update, readout) and reads the tokens so that

* **position** enters only through pair offsets (cell to cell in the encoder, query point to cell in the decoder), wind
  frame, in rotor diameters of the source, exactly as turbines today (`base._pair_inputs`);
* **size and shape** enter as three extra pair inputs, the covariance of the offset (encoder: the sum of both cells',
  decoder: the source cell's) as `spread_features` (zero for known turbines), through linear maps without bias that
  start at zero and are added after the pair network's first layer (``encoder_extra``, ``decoder_extra``), so the model
  starts as WakeField3D. Three corrections give the read of cells its own capacity without touching the read of
  known turbines: ``pair_delta`` (a network of the pair inputs and the spread features, added to the pair's
  contribution), ``update_delta`` and ``readout_delta`` (networks of the update's and the readout's inputs and the
  attention-weighted mean spread features of the receiver's sources, added to the state update and to the mean
  outputs). Each is multiplied by `gate` of its spread features, which is 0 where they are 0, and its last layer starts
  at zero: for known turbines these terms vanish by construction, before and after training;
* **weight** is only the multiplicity of a source in every aggregation, never a feature. The softmax average with
  the sink is sum_b m_b e^{s_b} h_b / (1 + sum_b m_b e^{s_b}) (log m in the logits: m copies of a source). The max
  channel is replaced by the top unit of mass (`top_mass`): per channel the m-weighted sum of the largest values
  v_b = w_cone h_b until one turbine's worth of mass is used, the rest 0 (the sink). With unit weights that is the
  max with its floor of 0, so a known farm is WakeField3D exactly, one cell of weight 0.4 equals two of 0.2 at the
  same place, and a cell of weight 0.01 counts 0.01 of its value. A cell as RECEIVER asks "if a turbine stands here,
  what inflow does it see": its state never reads its own weight;
* **the minimum spacing** s of a farm (given once per farm, ``farm_spacing``) removes map mass from a receiving cell's
  sources. Given a turbine at X in cell a, no other turbine of its farm is within s of X and the farm holds n_f - 1
  others. To first order their intensity is the map outside the disc, renormalised:
  m_ab = w_b (1 - e_ab) (n_f - 1) / (n_f - E_a) for b in a's farm, m_ab = w_b otherwise, with e_ab = P(|X - Y| < s)
  for X in a and Y in b (`excluded_share`: the offset is the centres' difference plus a Gaussian of the summed
  covariances, `QUADRATURE` nodes; exactly 0 or 1 for collapsed cells), E_a = sum_b w_b e_ab the map mass excluded
  and n_f = sum_b w_b the farm's count. For a known farm E_a = 1 (the turbine itself), the factor is (n - 1) / (n - 1) =
  1 and the rule is WakeField3D's "no self pair", exactly. Query points are not turbines: the decoder uses m_b = w_b.
  The spacing also enters each token's initial state as log(s / D) through ``farm_value`` (starts at zero, times
  `gate` of the token's own spread features: a known turbine's state does not read it);
* **farm-level ranges** (*farm_values* 4, 11 Nov, report/pff_v2_cells2.md; default 1: none of this, the model as
  above): a farm states the ends of its minimum-spacing and regularity ranges, ``farm_values`` (G, 4) = log(m_low / D),
  log(m_high / D), r_low, r_high (`pff.cells_data`). The four enter the token's initial state through ``farm_value``
  (its first column is the spacing's of the default), and, times `gate` of the source's own spread (0 for a known
  turbine), every pair's ``pair_delta`` and ``sigma_pair`` and, as their attention-weighted mean over a receiver's
  sources, ``update_delta``, ``readout_delta`` and ``sigma_head``. The regularity moves the spread and hardly the mean
  (report/regularity_dial.md), so it must reach the sigma path, which reads detached states. Every new input column is
  appended last, so a checkpoint without them loads with those columns at zero (`load_padded`). The exclusion keeps
  the lower end m_low, which every layout of the farm keeps;
* **the expected exclusion** (*expected_exclusion*, 18 Nov, report/pff_v2_cells3.md Section 12.9; default off: the
  exclusion at m_low as above; needs *farm_values* 4): the generator draws each layout's minimum spacing uniformly on
  the stated range (`pff.layouts.draw_process`), so a pair's excluded share is its expectation over that law,
  e_ab = mean over m of P(|X - Y| < m), m uniform on [m_low, m_high], by `SPACING_NODES` Gauss-Legendre nodes in m.
  A farm whose range has no width (m_high within 1e-5 of m_low) keeps the term at m_low bit for bit;
* **output**: the mean deficit and added TI from WakeField3D's readout, and their sigmas (the standard deviation, as
  PFF v1's Student-t `Spread` reads it: sigma = `SIGMA_SCALE` softplus(raw) + `SIGMA_FLOOR`) from ``sigma_head`` on the
  detached readout inputs and a small per-pair read (``sigma_pair`` of the detached contribution and the spread
  features, the same detached attention) and the sources' mean spread features;
* **the tail shape per point** (*point_nu*, 12 Nov, report/pff_v2_cells3.md; default off: one nu per output, held by
  scripts/train.py's `Spread`, and the model as above): the Student-t's nu of each output at each point,
  nu = 2 + softplus(``nu_base`` + ``nu_head``(the sigma head's inputs)), returned as `PredictionNu`. ``nu_head``'s
  last layer starts at zero, so the model starts with the one nu of ``nu_base`` (set from the starting run's).
  It reads the same detached inputs as ``sigma_head`` and shares no weight with it, so nu's loss cannot move sigma.
  *nu_min* (17 Nov, report/pff_v2_cells3.md Sections 11 and 12; default 2, the above): nu = nu_min + softplus(...),
  so nu - 2 >= nu_min - 2. With nu_min = 3 it cannot collapse to 2 (run pff_cells3_a's NaN: float32 rounded nu - 2 to
  zero at points whose truths are a spike at the mean) and nu - 2 >= 1 is exact to float32's relative precision.
* **the base's own decoder** (22 Nov, report/pff_v2_cells6.md Section 2): the final WakeField3D
  (wf_final_v27_interp_dim256_speed01_film256_s1) has a decoder pair network and score of its own (``decoder_pair``,
  ``decoder_score``), which reads the geometry alone and takes the source's state through FiLM of its hidden layers
  (``decoder_film``: z (1 + gamma) + beta per hidden unit, (gamma, beta) a head of the normalised state, once per
  token). The cells' decoder runs that network, the spread term added to its first layer before the modulation, so a
  known turbine's pair is the base's number for number, and the decoder's pair correction has its own weights
  (``decoder_pair_delta``, reading the geometry, the source's state, the spread features and the farm's values. The
  encoder keeps ``pair_delta``). The encoder and point cones and the C_T read without neighbours are the base's own
  settings and modules (`base.encoder_cone`, `base.point_cone`, `base.curve_interp`). A base whose decoder shares the
  encoder's pair network (the interim final, every run before 22 Nov) is read as before, bit for bit;
* **the spacing response** (*spacing_response*, 22 Nov, report/pff_v2_cells6.md Section 4. default off: the model as
  above. needs *farm_values* 4): the learned corrections of the mean no longer read the stated upper end of the minimum
  spacing (their column of log(m_high / D) holds log(m_low / D)), and the range's width w = log(m_high / m_low) enters
  the mean only through the expected exclusion and one term in the token's initial state, w times `gate` of the
  token's own spread times ``spacing_state`` (a network of log(m_low / D), w and the regularity range, its last layer
  starting at zero). At zero width that term is exactly zero, so the mean at a statement like 2 to 2 D cannot be moved
  by what the model learns about wider ranges. The sigma and nu heads read the four values as before.
* **uncertain inputs beside the positions** (*uncertain*, 27 Nov, PLAN.md 'Every input a distribution',
  report/pff_uncertain.md; default None: none of this, the model as above): the wind speed (per sample) and the turbine
  type (per farm) are laws (`pff.uncertain`), each given as a weighted point set of `uncertain.FEATURES` columns
  (batch keys ``ws_points`` (B, K, F) and ``ws_weights`` (B, K), ``type_points`` (G, M, F) and ``type_weights`` (G, M),
  padding weight 0). `UncertainInputs` reads them: ``qmc`` and ``random`` through ONE shared set encoder (phi of the
  point and its one-hot input-kind tag, the weighted mean, then rho), ``quantile`` the wind speed's quantile vector
  (``ws_vector`` (B, K)) through its own network and the type set through a set encoder of its own without a tag. The
  wrapped WakeField3D reads the nominal values (the law's mean speed, the nominal type's D, hub and C_T table), and
  the embeddings enter as three terms whose last layers start at zero, so the model starts as without them: the
  token's initial state (``uncertain_state`` of the sample's and the farm's embeddings), the mean
  (``uncertain_readout`` of the readout's inputs and the sample's embedding) and sigma (``uncertain_sigma`` of the
  same, detached, added before the softplus). A delta is a set of identical points and reaches the same terms. A
  batch without the item sets (WakeField3D's known rows, ``known_rows``) is read without these terms, any other batch
  without them is an error (a reader that did not configure the run). *uncertain_gate* (29 Nov, report/pff_uncertain.md
  Section 8.4; default off: the terms as above): the three terms are multiplied by the sample's ``uncertain_open``
  (1 where some input of the sample is a law, 0 where every one is exact), so a statement whose every input is exact
  gives what the model gives without the uncertain inputs: on known farms the base, bit for bit.
  28 Nov (report/pff_uncertain.md Section 7): with the ``quantile`` encoding the ambient TI and the direction offset
  add their quantile vectors' embeddings to the speed's (*uncertain_scalars*).
  30 Nov (report/pff_uncertain.md Section 10.2, *uncertain_corr*, default off: none of it): the statement's three rank
  correlations of speed, TI and direction (``corr``, `pff.uncertain` copula) go through ``uncertain_corr_net``, whose
  last layer starts at zero, and are added to the speed's embedding times ``corr_open`` (1 where any is non-zero), so
  an independent statement gives exactly the model without them.

Blocks: pairs are grouped by receiver, so each checkpointed block holds whole receivers (`_blocks`) and the top-mass
bisection runs inside it.

Batch keys (`pff.cells_data`): WakeField3D's (``turbine_xy``, ``diameter``, ``hub``, ``types``, ``turbine_sample``,
``flow``, ``ws``, ``ti``, ``curve_*``, ``turbine_curve``) plus ``cell_weight`` (T,), ``cell_cov`` (T, 3) m^2 (xx, yy,
xy, wind frame), ``cell_farm`` (T,) index into the batch's farms, ``farm_spacing`` (G,) m, ``farm_values`` (G, 4).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.utils.checkpoint
from torch import nn

PAIR_EXTRA = 3  # spread features of a pair
FARM_VALUES = 1  # farm-level values in a token's state by default: log(minimum spacing / D)
RANGE_VALUES = 4  # with the farm-level ranges: log(m_low / D), log(m_high / D), r_low, r_high
SIGMA_PAIR, SIGMA_HIDDEN = 64, 128
DELTA_HIDDEN = 128  # hidden width of the cell corrections (``pair_delta``, ``update_delta``, ``readout_delta``)
SIGMA_SCALE, SIGMA_FLOOR = 0.01, 1e-4  # sigma = SIGMA_SCALE softplus(raw) + SIGMA_FLOOR (PFF v1)
BISECTIONS = 8  # top-mass: the threshold's bracket is the channel's largest value / 2^BISECTIONS wide
CHUNK_PAIRS = 300_000  # pairs per checkpointed block (whole receivers)
# `excluded_share`: Gauss-Hermite nodes per axis of the offset's Gaussian, and the pairs it is evaluated for: centres
# closer than the spacing + EXCLUDE_REACH standard deviations (the others share nothing)
QUADRATURE, EXCLUDE_REACH = 7, 4.0
SPACING_NODES = 4  # *expected_exclusion*: Gauss-Legendre nodes in the minimum spacing over its stated range
WIDTH_TOLERANCE = 1e-5  # a stated range narrower than this share of m_low is a single value
RESPONSE_HIDDEN = 64  # *spacing_response*: hidden width of ``spacing_state``
CHECKPOINT = True
NU_START = 5.0  # ``nu_base``'s nu before a starting run's is set (scripts/train.py NU_START)
UNCERTAIN_HIDDEN, UNCERTAIN_WIDTH = 64, 32  # *uncertain*: hidden width of the set encoders, embedding width


class Prediction(NamedTuple):
    """Outputs at the query points ``(P,)``: mean deficit and its sigma, mean added TI and its sigma (fractions)."""

    deficit: torch.Tensor
    sigma: torch.Tensor
    ti: torch.Tensor
    ti_sigma: torch.Tensor


class PredictionNu(NamedTuple):
    """`Prediction` with the Student-t's nu of each output per point (*point_nu*): ``out[4 + k]`` for output k."""

    deficit: torch.Tensor
    sigma: torch.Tensor
    ti: torch.Tensor
    ti_sigma: torch.Tensor
    nu: torch.Tensor
    ti_nu: torch.Tensor


def spread_features(cov: torch.Tensor, diameter: torch.Tensor) -> torch.Tensor:
    """``(N, PAIR_EXTRA)`` of covariances *cov* ``(N, 3)`` (xx, yy, xy; m^2) in rotor diameters: log1p(sigma_x / D),
    log1p(sigma_y / D), sign(c_xy) log1p(sqrt|c_xy| / D). All zero for a collapsed cell."""
    d = diameter[:, None]
    root = torch.sqrt(cov.abs()) / d
    return torch.cat([torch.log1p(root[:, :2]), torch.sign(cov[:, 2:3]) * torch.log1p(root[:, 2:3])], dim=-1)


def gate(features: torch.Tensor) -> torch.Tensor:
    """``(N, 1)`` in [0, 1): tanh of the summed absolute spread features, 0 for collapsed cells."""
    return torch.tanh(features.abs().sum(-1, keepdim=True))


def _hermite(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    import numpy as np

    x, w = np.polynomial.hermite_e.hermegauss(n)
    return torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(w / w.sum(), dtype=torch.float32)


def excluded_share(offset: torch.Tensor, cov: torch.Tensor, spacing: torch.Tensor) -> torch.Tensor:
    """``(N,)`` P(|offset + xi| < spacing), xi Gaussian with covariance *cov* ``(N, 3)`` (xx, yy, xy): the share of a
    pair of cells closer than the minimum spacing. `QUADRATURE` x `QUADRATURE` Gauss-Hermite nodes through the
    covariance's Cholesky factor, so a collapsed pair (covariance 0) gives exactly 1[|offset| < spacing]."""
    x, w = _hermite(QUADRATURE)
    x, w = x.to(offset.device), w.to(offset.device)
    a = torch.sqrt(cov[:, 0].clamp_min(0.0))
    b = torch.where(a > 0, cov[:, 2] / a.clamp_min(1e-12), torch.zeros_like(a))
    c = torch.sqrt((cov[:, 1] - b * b).clamp_min(0.0))
    dx = offset[:, 0, None, None] + a[:, None, None] * x[None, :, None]
    dy = offset[:, 1, None, None] + b[:, None, None] * x[None, :, None] + c[:, None, None] * x[None, None, :]
    inside = (dx * dx + dy * dy < (spacing * spacing)[:, None, None]).to(offset.dtype)
    return (inside * (w[:, None] * w[None, :])[None]).sum((1, 2)).clamp(0.0, 1.0)


def expected_share(offset: torch.Tensor, cov: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """``(N,)`` the mean of `excluded_share` over a minimum spacing uniform on [*low*, *high*] ``(N,)``:
    `SPACING_NODES` Gauss-Legendre nodes (the generator's per-layout law, `pff.layouts.draw_process`)."""
    import numpy as np

    x, w = np.polynomial.legendre.leggauss(SPACING_NODES)
    share = torch.zeros_like(low)
    for node, weight in zip((x + 1.0) / 2.0, w / 2.0):
        share = share + float(weight) * excluded_share(offset, cov, low + float(node) * (high - low))
    return share.clamp(0.0, 1.0)


def top_mass(n: int, r: torch.Tensor, v: torch.Tensor, m: torch.Tensor, bisections: int = BISECTIONS,
             unit_shortcut: bool = True, bracket: dict | None = None) -> torch.Tensor:
    """``(n, dim)``: per receiver (index *r* ``(N,)``) and channel the *m*-weighted sum of its largest values *v*
    ``(N, dim)`` up to one unit of mass, values below 0 not counted (the floor of WakeField3D's max, the sink).

    The functional is F = min over t >= 0 of t + sum_b m_b (v_b - t)+. The threshold is bracketed by bisection on the
    mass above it ((lo, hi] with mass above lo >= 1 > mass above hi, hi starting at the largest value), then
    F = sum over v_b > hi of m_b v_b + (1 - mass above hi) x (the largest value in the bracket). With unit masses
    this is the largest value exactly, whatever the bracket. It depends on the sources only through their measure
    sum_b m_b delta(v_b): splitting a source into parts at the same value changes nothing. *unit_shortcut*: all masses
    1 give the max directly (the same number). *bracket*: None, or a dict that keeps the bracket of the first call and
    gives it to the next (a checkpointed block's recomputation in the backward pass: the same values, so the same
    bracket, without the bisection)."""
    dim = v.shape[1]
    index = r[:, None].expand(-1, dim)
    top = torch.zeros(n, dim, device=v.device, dtype=v.dtype).scatter_reduce(0, index, v, "amax", include_self=True)
    if unit_shortcut and bool((m == 1.0).all()):
        return top
    mass = m[:, None].to(v.dtype)
    zero = torch.zeros((), device=v.device, dtype=v.dtype)
    with torch.no_grad():
        value = v.detach()
        if bracket is not None and "lo" in bracket:
            lo, hi = bracket["lo"], bracket["hi"]
        else:
            hi = top.detach().clone()
            lo = torch.zeros_like(hi)
            for _ in range(bisections):
                mid = 0.5 * (lo + hi)
                above = torch.zeros_like(hi).index_add_(0, r, torch.where(value > mid[r], mass, zero))
                up = above >= 1.0
                lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid)
            if bracket is not None:
                bracket["lo"], bracket["hi"] = lo, hi
        over = value > hi[r]
        bracket = ~over & (value > lo[r])
        mass_over = torch.zeros_like(hi).index_add_(0, r, torch.where(over, mass, zero))
    sum_over = torch.zeros_like(hi).index_add_(0, r, torch.where(over, v, zero) * mass)
    edge = torch.zeros_like(hi).scatter_reduce(0, index, torch.where(bracket, v, zero), "amax", include_self=True)
    return sum_over + (1.0 - mass_over).clamp_min(0.0) * edge


class UncertainInputs(nn.Module):
    """The item sets as embeddings ``(e_ws (B, UNCERTAIN_WIDTH), e_type (G, UNCERTAIN_WIDTH))`` (module docstring,
    *uncertain*): *encoding* ``qmc`` or ``random`` one shared set encoder with input-kind tags, ``quantile`` the wind
    speed's quantile vector of *k* levels and a type set encoder of its own. *scalars* (28 Nov): the quantile vectors'
    kinds, ``ws`` alone or with ``ti`` and ``wd`` (their embeddings added to the speed's)."""

    def __init__(self, encoding: str, k: int, hidden: int = UNCERTAIN_HIDDEN, width: int = UNCERTAIN_WIDTH,
                 scalars: tuple = ("ws",)):
        super().__init__()
        from wakefield3d.model import mlp

        from . import uncertain

        if encoding not in uncertain.ENCODINGS:
            raise ValueError(f"uncertain {encoding}: one of {uncertain.ENCODINGS}")
        if tuple(scalars) != ("ws",) and (encoding != "quantile" or scalars[0] != "ws"
                                          or not set(scalars) <= set(uncertain.SCALARS)):
            raise ValueError(f"scalars {scalars}: ws first, then ti and wd, with the quantile encoding")
        self.encoding, self.k, self.scalars = encoding, int(k), tuple(scalars)
        self.tags = 0 if encoding == "quantile" else len(uncertain.KINDS)
        self.phi = mlp([uncertain.FEATURES + self.tags, hidden, hidden])
        self.rho = mlp([hidden, hidden, width])
        if encoding == "quantile":
            self.ws_vector = mlp([self.k, hidden, hidden, width])
        for kind in self.scalars[1:]:  # 28 Nov: TI's and the direction's quantile vectors, added to the speed's
            setattr(self, f"{kind}_vector", mlp([self.k, hidden, hidden, width]))

    def pool(self, points: torch.Tensor, weights: torch.Tensor, tag: int | None) -> torch.Tensor:
        """``(N, width)``: rho of the weighted mean of phi over each set's points, with the kind *tag* one-hot."""
        if tag is not None:
            onehot = torch.zeros(*points.shape[:-1], self.tags, device=points.device, dtype=points.dtype)
            onehot[..., tag] = 1.0
            points = torch.cat([points, onehot], dim=-1)
        w = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        return self.rho((self.phi(points) * w[..., None]).sum(-2))

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        shared = self.encoding != "quantile"
        e_type = self.pool(batch["type_points"], batch["type_weights"], 1 if shared else None)
        e_ws = self.pool(batch["ws_points"], batch["ws_weights"], 0) if shared else self.ws_vector(batch["ws_vector"])
        for kind in self.scalars[1:]:
            e_ws = e_ws + getattr(self, f"{kind}_vector")(batch[f"{kind}_vector"])
        return e_ws, e_type


class CellField(nn.Module):
    """WakeField3D's final model (*base*: softmax aggregation with a soft cone, relative geometry, C_T interpolation,
    cone rounds, the decoder the encoder's pair network or its own with or without FiLM. checked) reading cells
    (module docstring). *unit_shortcut*: receivers
    blocks whose sources all have mass 1 take the plain max (the same number as the top-mass sum). *delta_hidden*: the
    hidden width of the three corrections. *farm_values*: `FARM_VALUES` (the spacing alone) or `RANGE_VALUES` (the
    four range ends). *point_nu*: nu per point and output (module docstring), `PredictionNu` out; *nu_min* its lower
    bound (module docstring). *expected_exclusion*: the exclusion over the stated spacing range (module docstring).
    *spacing_response*: the range's width in the mean only through a term that is zero at zero width (module
    docstring). *uncertain*: None, or the encoding of the wind speed and turbine type sets (`UncertainInputs`, module
    docstring) with *uncertain_k* points a set, *uncertain_scalars* its quantile vectors (`UncertainInputs`).
    *uncertain_gate*: the uncertain terms off for samples whose every input is exact (module docstring).
    *uncertain_corr*: the stated rank correlations read too (module docstring)."""

    def __init__(self, base: nn.Module, unit_shortcut: bool = True, delta_hidden: int = DELTA_HIDDEN,
                 farm_values: int = FARM_VALUES, point_nu: bool = False, nu_min: float = 2.0,
                 expected_exclusion: bool = False, spacing_response: bool = False, uncertain: str | None = None,
                 uncertain_k: int = 16, uncertain_scalars: tuple = ("ws",), uncertain_gate: bool = False,
                 uncertain_corr: bool = False):
        super().__init__()
        from wakefield3d.model import mlp

        if (base.encoder != "rounds" or base.aggregation != "softmax" or base.geometry != "relative"
                or base.curve_interp is None or base.decoder_form or base.encoder_form or base.pair_tiers
                or base.learned_cone is not None or base.factored is not None or base.decoder_select is not None
                or base.positions != "relative" or base.round_damping != 1.0
                or base.reach != "cone" or base.soft_cone <= 0 or base.point_region is not None
                or base.oracle_state or getattr(base, "decoder_gate", None) is not None
                or getattr(base, "decoder_region", None) is not None or getattr(base, "lookup_once", False)):
            raise ValueError("CellField reads the final model's path only")
        own = base.decoder_pair is not None  # the base's decoder has its own pair network and score
        if own and getattr(base, "decoder_film", None) is None and \
                base.decoder_pair[0].in_features != base.pair[0].in_features:
            raise ValueError("CellField reads a decoder pair network of the encoder's inputs, or one with FiLM")
        self.base = base
        self.unit_shortcut = unit_shortcut
        if farm_values not in (FARM_VALUES, RANGE_VALUES):
            raise ValueError(f"farm_values {farm_values}: {FARM_VALUES} or {RANGE_VALUES}")
        self.farm_values = farm_values
        v = self.pair_values = RANGE_VALUES if farm_values == RANGE_VALUES else 0  # per-pair value inputs
        dim, state = base.pair[0].out_features, base.initial[-1].out_features
        decoder = base.decoder_pair if own else base.pair
        self.encoder_extra = nn.Linear(PAIR_EXTRA, dim, bias=False)
        self.decoder_extra = nn.Linear(PAIR_EXTRA, decoder[0].out_features, bias=False)
        self.farm_value = nn.Linear(farm_values, state, bias=False)
        for layer in (self.encoder_extra, self.decoder_extra, self.farm_value):
            nn.init.zeros_(layer.weight)
        self.delta_hidden = delta_hidden
        self.pair_delta = mlp([base.pair[0].in_features + PAIR_EXTRA + v, delta_hidden, delta_hidden, dim])
        self.update_delta = mlp([base.update[0].in_features + PAIR_EXTRA + v, delta_hidden, state])
        self.readout_delta = mlp([base.readout[0].in_features + PAIR_EXTRA + v, delta_hidden, 2])
        for net in (self.pair_delta, self.update_delta, self.readout_delta):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
        self.sigma_pair = mlp([decoder[-1].out_features + PAIR_EXTRA + v, SIGMA_PAIR, SIGMA_PAIR])
        self.sigma_head = mlp([base.readout[0].in_features + PAIR_EXTRA + SIGMA_PAIR + v, SIGMA_HIDDEN, 2])
        self.point_nu = point_nu
        if nu_min != 2.0 and not point_nu:
            raise ValueError("nu_min bounds the nu per point: point_nu=True")
        self.nu_min = float(nu_min)
        if expected_exclusion and farm_values != RANGE_VALUES:
            raise ValueError("expected_exclusion reads the stated range: farm_values 4")
        self.expected_exclusion = expected_exclusion
        if point_nu:  # made last, so the weights above draw what they draw without it
            self.nu_base = nn.Parameter(torch.full((2,), math.log(math.expm1(NU_START - self.nu_min))))
            self.nu_head = mlp([base.readout[0].in_features + PAIR_EXTRA + SIGMA_PAIR + v, SIGMA_HIDDEN, 2])
            nn.init.zeros_(self.nu_head[-1].weight)
            nn.init.zeros_(self.nu_head[-1].bias)
        if own:  # made after everything a base without it has
            self.decoder_pair_delta = mlp([base.pair[0].in_features + PAIR_EXTRA + v, delta_hidden, delta_hidden,
                                           decoder[-1].out_features])
            nn.init.zeros_(self.decoder_pair_delta[-1].weight)
            nn.init.zeros_(self.decoder_pair_delta[-1].bias)
        if spacing_response and farm_values != RANGE_VALUES:
            raise ValueError("spacing_response reads the stated range: farm_values 4")
        self.spacing_response = spacing_response
        if spacing_response:
            self.spacing_state = mlp([RANGE_VALUES, RESPONSE_HIDDEN, state])
            nn.init.zeros_(self.spacing_state[-1].weight)
            nn.init.zeros_(self.spacing_state[-1].bias)
        self.uncertain = uncertain
        self.uncertain_gate = bool(uncertain_gate)
        if uncertain:  # made last, so the weights above draw what they draw without it
            self.uncertain_inputs = UncertainInputs(uncertain, uncertain_k, scalars=uncertain_scalars)
            readout = base.readout[0].in_features + UNCERTAIN_WIDTH
            self.uncertain_state = mlp([2 * UNCERTAIN_WIDTH, delta_hidden, state])
            self.uncertain_readout = mlp([readout, delta_hidden, 2])
            self.uncertain_sigma = mlp([readout, SIGMA_HIDDEN, 2])
            for net in (self.uncertain_state, self.uncertain_readout, self.uncertain_sigma):
                nn.init.zeros_(net[-1].weight)
                nn.init.zeros_(net[-1].bias)
        self.uncertain_corr = bool(uncertain_corr)
        if self.uncertain_corr:  # 30 Nov: made after every other weight, so those draw what they drew without it
            if not uncertain:
                raise ValueError("uncertain_corr correlates the uncertain inputs: set uncertain")
            self.uncertain_corr_net = mlp([3, delta_hidden, UNCERTAIN_WIDTH])
            nn.init.zeros_(self.uncertain_corr_net[-1].weight)
            nn.init.zeros_(self.uncertain_corr_net[-1].bias)
        self.stats: dict = {}

    def new_parameters(self) -> list:
        return [p for n, p in self.named_parameters() if not n.startswith("base.")]

    def sigma_parameters(self) -> list:
        """The sigma path's weights (clipped apart from the mean's), with *point_nu* nu's too."""
        nu = [self.nu_base, *self.nu_head.parameters()] if self.point_nu else []
        own = list(self.uncertain_sigma.parameters()) if self.uncertain else []
        return list(self.sigma_pair.parameters()) + list(self.sigma_head.parameters()) + nu + own

    def _uncertain(self, batch: dict) -> tuple | None:
        """The item sets' embeddings (`UncertainInputs`) and each sample's gate ``(B,)`` (*uncertain_gate*: 1 where
        some input of the sample is a law, 0 where every one is exact; else 1), None without *uncertain*. A batch
        without the sets is WakeField3D's known rows (``known_rows``, `cells_data.known_batch`, read without these
        terms as in training) or an error: a reader that did not `cells_data.configure` the run's settings."""
        if not self.uncertain:
            return None
        if "ws_points" not in batch:
            if batch.get("known_rows"):
                return None
            raise RuntimeError("a model with uncertain inputs got a batch without item sets: call "
                               "pff.cells_data.configure(the run's settings) before building its items")
        e_ws, e_type = self.uncertain_inputs(batch)
        if self.uncertain_corr:  # the stated correlations, zero for an independent statement (module docstring)
            if "corr" not in batch:
                raise RuntimeError("a model with stated correlations got a batch without them: call "
                                   "pff.cells_data.configure(the run's settings) before building its items")
            e_ws = e_ws + batch["corr_open"].to(e_ws.dtype)[:, None] * self.uncertain_corr_net(batch["corr"].to(e_ws.dtype))
        open_ = batch["uncertain_open"].to(e_ws.dtype) if self.uncertain_gate else torch.ones_like(e_ws[:, 0])
        return e_ws, e_type, open_

    def _mean_values(self, values):
        """Farm *values* ``(N, 4)`` as the mean's corrections read them: with *spacing_response* the upper end's column
        holds the lower end's (no width), else as they are."""
        if values is None or not self.spacing_response:
            return values
        return torch.cat([values[:, :1], values[:, :1], values[:, 2:]], dim=-1)

    # ---- pairs ----
    def _pair(self, receiver, r, s, xy, diameter, hub, state, extra, extra_net, values=None, film=None,
              decoder: bool = False) -> torch.Tensor:
        """The pair network's contributions with the spread term added after its first layer, plus the pair correction
        for the pairs with a spread (reading the source farm's *values* too when given). *decoder*: the base's own
        decoder pair network when it has one, with *film* (its FiLM rows per token, `base._decoder_sources`) the
        modulation of `wakefield3d.model.film_layers`, the spread term added before the first one."""
        base = self.base
        own = decoder and base.decoder_pair is not None
        network, delta = (base.decoder_pair, self.decoder_pair_delta) if own else (base.pair, self.pair_delta)
        features = base._pair_inputs(receiver, r, s, xy, diameter, hub)
        if film is None:
            x = torch.cat(features + [state[s]], dim=-1)
            h = network[0](x) + extra_net(extra)
            for layer in list(network)[1:]:
                h = layer(h)
        else:
            x = torch.cat(features, dim=-1)
            rows, width = film[s], network[0].out_features
            h = network[0](x) + extra_net(extra)
            for i, layer in enumerate(network):
                if i:
                    h = layer(h)
                if isinstance(layer, nn.Linear) and i < len(network) - 1:
                    o = i // 2 * 2 * width
                    h = h * (1.0 + rows[:, o:o + width]) + rows[:, o + width:o + 2 * width]
        spread = torch.nonzero(extra.abs().sum(-1) > 0).squeeze(1)
        if len(spread):
            e = extra[spread]
            inputs = [x[spread]] + ([state[s[spread]]] if film is not None else []) + [e] \
                + ([values[spread]] if values is not None else [])
            h = h.index_add(0, spread, (gate(e) * delta(torch.cat(inputs, dim=-1))).to(h.dtype))
        return h

    def _reduce(self, n: int, r, h, cone, mass, extra, sigma: bool = False, bracket=None, values=None,
                score=None) -> torch.Tensor:
        """A block reduced per receiver: the softmax average with the sink and log(cone weight x mass) in the logits,
        the top unit of mass of cone weight x h, the mean spread features *extra* of the sources under the same
        (detached) attention, with *sigma* (decoder) the sigma read under it, and the mean of the pairs' farm *values*
        (when given) last. *score*: the softmax scores' network (None: the base's ``score``)."""
        from wakefield3d.model import CONE_WEIGHT_FLOOR

        dim = h.shape[-1]
        score = (self.base.score if score is None else score)(h).squeeze(-1) \
            + torch.log(cone.clamp_min(CONE_WEIGHT_FLOOR)) + torch.log(mass)
        peak = torch.zeros(n, device=h.device, dtype=score.dtype).scatter_reduce(0, r, score, "amax", include_self=True)
        weight = torch.exp(score - peak[r])
        total = torch.zeros(n, device=h.device, dtype=weight.dtype).index_add_(0, r, weight) + torch.exp(-peak)
        first = torch.zeros(n, dim, device=h.device, dtype=h.dtype).index_add_(0, r, h * weight[:, None])
        out = [first / total[:, None], top_mass(n, r, h * cone[:, None].to(h.dtype), mass, BISECTIONS,
                                                self.unit_shortcut, bracket)]
        share = (weight / total[r]).detach()
        out.append(torch.zeros(n, extra.shape[-1], device=h.device, dtype=h.dtype).index_add_(
            0, r, (extra * share[:, None]).to(h.dtype)))
        if sigma:
            g = self.sigma_pair(torch.cat([h.detach(), extra] + ([values] if values is not None else []), dim=-1))
            out.append(torch.zeros(n, g.shape[-1], device=h.device, dtype=g.dtype).index_add_(0, r, g * share[:, None]))
        if values is not None:
            out.append(torch.zeros(n, values.shape[-1], device=h.device, dtype=h.dtype).index_add_(
                0, r, (values * share[:, None]).to(h.dtype)))
        return torch.cat(out, dim=-1)

    def _blocks(self, fn, n: int, r: torch.Tensor, width: int, like: torch.Tensor, *tensors) -> torch.Tensor:
        """``(n, width)``: *fn* (a, b, receivers' compact index, *tensors*) over blocks of whole receivers (the pairs
        *r* are grouped by receiver), each checkpointed when gradients are on; receivers without pairs 0."""
        out = torch.zeros(n, width, device=like.device, dtype=like.dtype)
        if not len(r):
            return out
        change = torch.nonzero(r[1:] != r[:-1]).squeeze(1) + 1
        starts = torch.cat([change.new_zeros(1), change]).tolist() + [len(r)]
        a = 0
        cuts = [0]
        for k in range(1, len(starts)):
            if starts[k] - a > CHUNK_PAIRS and starts[k - 1] > a:
                cuts.append(starts[k - 1])
                a = starts[k - 1]
        cuts.append(len(r))
        for a, b in zip(cuts[:-1], cuts[1:]):
            receivers, compact = torch.unique_consecutive(r[a:b], return_inverse=True)
            args = (torch.tensor(a), torch.tensor(b), compact, *tensors)
            part = torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False) \
                if torch.is_grad_enabled() and CHECKPOINT else fn(*args)
            out = out.index_add(0, receivers, part.to(out.dtype))
        return out

    # ---- the model ----
    def encode(self, batch: dict) -> torch.Tensor:
        """Token states ``(T, state)``: WakeField3D `encode`'s rounds over the cells (module docstring)."""
        from wakefield3d.model import REFERENCE_HEIGHT, Z0, cone_weight, pairs

        base = self.base
        sample, hub, diameter, xy = batch["turbine_sample"], batch["hub"], batch["diameter"], batch["turbine_xy"]
        weight, cov, farm, spacing = batch["cell_weight"], batch["cell_cov"], batch["cell_farm"], batch["farm_spacing"]
        free = torch.log(hub / Z0) / math.log(REFERENCE_HEIGHT / Z0)
        farm_value = self._mean_values(batch["farm_values"][farm]) if self.pair_values \
            else torch.log(spacing[farm] / diameter)[:, None]
        state = base.initial(torch.cat([batch["types"], batch["flow"][sample], free[:, None]], dim=-1)) \
            + gate(spread_features(cov, diameter)) * self.farm_value(farm_value)
        if self.spacing_response:  # the range's width, zero at zero width (module docstring)
            stated = batch["farm_values"][farm]
            wide = stated[:, 1:2] - stated[:, :1]
            state = state + gate(spread_features(cov, diameter)) * wide * self.spacing_state(
                torch.cat([stated[:, :1], wide, stated[:, 2:]], dim=-1))
        embedded = self._uncertain(batch)
        if embedded is not None:  # the item sets (module docstring)
            state = state + embedded[2][sample][:, None] * self.uncertain_state(
                torch.cat([embedded[0][sample], embedded[1][farm]], dim=-1))
        read = base.curve_interp.reader(batch)
        cone = base.encoder_cone
        r, s = pairs(xy, sample, xy, sample, diameter, "cone", exclude_self=False, upstream=cone[0], lateral=cone[1])
        # the map mass excluded by the minimum spacing, and each pair's mass (module docstring)
        same = farm[r] == farm[s]
        offset = xy[r] - xy[s]
        pair_cov = cov[r] + cov[s]
        limit = spacing[farm[r]]
        high = limit
        if self.expected_exclusion:  # the stated upper end (module docstring); no width: the term at m_low
            high = torch.exp(batch["farm_values"][farm[r], 1].to(xy.dtype)) * diameter[r]
            high = torch.where(high > limit * (1.0 + WIDTH_TOLERANCE), high, limit)
        reach = high + EXCLUDE_REACH * torch.sqrt(pair_cov[:, 0] + pair_cov[:, 1])
        near = torch.nonzero(same & (offset.pow(2).sum(1) < reach * reach)).squeeze(1)
        share = torch.zeros(len(r), device=xy.device, dtype=xy.dtype)
        share[near] = excluded_share(offset[near], pair_cov[near], limit[near])
        if self.expected_exclusion:
            wide = near[high[near] > limit[near]]
            share[wide] = expected_share(offset[wide], pair_cov[wide], limit[wide], high[wide])
        count = torch.zeros(len(spacing), device=xy.device, dtype=xy.dtype).index_add_(0, farm, weight)
        excluded = torch.zeros(len(xy), device=xy.device, dtype=xy.dtype).index_add_(0, r, weight[s] * share)
        others = (count[farm] - 1.0).clamp_min(0.0) / (count[farm] - excluded).clamp_min(1e-6)
        mass = weight[s] * torch.where(same, (1.0 - share) * others[r], torch.ones_like(share))
        keep = mass > 0
        r, s, mass, pair_cov = r[keep], s[keep], mass[keep], pair_cov[keep]
        extra = spread_features(pair_cov, diameter[s])
        values = self._mean_values(gate(spread_features(cov[s], diameter[s])) * batch["farm_values"][farm[s]]) \
            if self.pair_values else None
        self.stats = {"encoder_pairs": int(len(r)), "tokens": int(len(xy)),
                      "excluded_mass": excluded.detach(), "others_factor": others.detach()}
        receiver = torch.cat([xy, hub[:, None]], dim=-1)
        dim = base.pair[-1].out_features
        width = 2 * dim + PAIR_EXTRA + self.pair_values

        brackets = self._brackets()

        def block(a, b, compact, y, k):
            rb, sb = r[a:b], s[a:b]
            vb = None if values is None else values[a:b]
            h = self._pair(receiver, rb, sb, xy, diameter, hub, y, extra[a:b], self.encoder_extra, vb)
            w = cone_weight(xy[rb], xy[sb], diameter[sb], base.soft_cone, *cone)
            return self._reduce(int(compact.max()) + 1, compact, h, w, mass[a:b], extra[a:b],
                                bracket=None if brackets is None else brackets.setdefault((int(k), int(a)), {}),
                                values=vb)

        x = y = state
        for k in range(base.rounds + 1):
            y = read(x)
            if k == base.rounds:
                break
            read_k = self._blocks(block, len(xy), r, width, state, y, torch.tensor(k))
            inputs = torch.cat([state, read_k[:, :2 * dim]], dim=-1)
            mean_spread = read_k[:, 2 * dim:2 * dim + PAIR_EXTRA]
            x = state + base.update(inputs) + gate(mean_spread) * self.update_delta(torch.cat(
                [inputs, read_k[:, 2 * dim:]], dim=-1))
        return y

    @staticmethod
    def _brackets() -> dict | None:
        """A forward's store of top-mass brackets when its blocks are checkpointed (`top_mass`), else None."""
        return {} if torch.is_grad_enabled() and CHECKPOINT else None

    def decode(self, batch: dict, state: torch.Tensor, points: torch.Tensor, point_sample: torch.Tensor) -> Prediction:
        """The means and sigmas at *points* ``(P, 3)``: WakeField3D `decode` over the cells with their weights."""
        from wakefield3d.model import OUTPUT_SCALE, cone_weight, pairs

        base = self.base
        xy, diameter, hub = batch["turbine_xy"], batch["diameter"], batch["hub"]
        upstream, lateral, spread = base.point_cone
        r, s = pairs(points[:, :2], point_sample, xy, batch["turbine_sample"], diameter, "cone", upstream=upstream,
                     lateral=lateral, spread=spread)
        mass = batch["cell_weight"][s]
        extra = spread_features(batch["cell_cov"][s], diameter[s])
        values = gate(extra) * batch["farm_values"][batch["cell_farm"][s]] if self.pair_values else None
        self.stats["decoder_pairs"] = int(len(r))
        own = base.decoder_pair is not None  # the base's own decoder pair network, score and FiLM rows
        dim = (base.decoder_pair if own else base.pair)[-1].out_features
        film = (base._decoder_sources(state),) if own and base.decoder_film is not None else ()
        score = base.decoder_score if own else None

        brackets = self._brackets()

        def block(a, b, compact, y, rows=None):
            rb, sb = r[a:b], s[a:b]
            vb = None if values is None else values[a:b]
            h = self._pair(points, rb, sb, xy, diameter, hub, y, extra[a:b], self.decoder_extra, self._mean_values(vb),
                           rows, True)
            w = cone_weight(points[rb, :2], xy[sb], diameter[sb], base.soft_cone, base.upstream_d, base.lateral_d)
            return self._reduce(int(compact.max()) + 1, compact, h, w, mass[a:b], extra[a:b], True,
                                None if brackets is None else brackets.setdefault(int(a), {}), vb, score)

        read = self._blocks(block, len(points), r, 2 * dim + PAIR_EXTRA + SIGMA_PAIR + self.pair_values, points, state,
                            *film)
        context = torch.cat([batch["flow"][point_sample], points[:, 2:3] / 100.0], dim=-1)
        features = torch.cat([read[:, :2 * dim], context], dim=-1)
        mean_spread = read[:, 2 * dim:2 * dim + PAIR_EXTRA]
        delta_in = [features, mean_spread] + ([self._mean_values(read[:, -self.pair_values:])] if self.pair_values
                                              else [])
        mean = OUTPUT_SCALE * (base.readout(features)
                               + gate(mean_spread) * self.readout_delta(torch.cat(delta_in, dim=-1)))
        sigma_in = torch.cat([features.detach(), read[:, 2 * dim:]], dim=-1)
        raw = self.sigma_head(sigma_in)
        embedded = self._uncertain(batch)
        if embedded is not None:  # the item sets (module docstring)
            e, g = embedded[0][point_sample], embedded[2][point_sample][:, None]
            mean = mean + OUTPUT_SCALE * g * self.uncertain_readout(torch.cat([features, e], dim=-1))
            raw = raw + g * self.uncertain_sigma(torch.cat([features.detach(), e.detach()], dim=-1))
        sigma = SIGMA_SCALE * torch.nn.functional.softplus(raw) + SIGMA_FLOOR
        if self.point_nu:
            nu = self.nu_min + torch.nn.functional.softplus(self.nu_base + self.nu_head(sigma_in))
            return PredictionNu(mean[:, 0], sigma[:, 0], mean[:, 1], sigma[:, 1], nu[:, 0], nu[:, 1])
        return Prediction(mean[:, 0], sigma[:, 0], mean[:, 1], sigma[:, 1])

    def forward(self, batch: dict) -> Prediction:
        return self.decode(batch, self.encode(batch), batch["points"], batch["point_sample"])


def load_base(wakefield3d, run: str, device, weights: bool = True):
    """WakeField3D's model and scaler of *run* from the checkout *wakefield3d* (holding its wakefield3d package and
    outputs/runs/<run>/model.pt), the saved record too; *weights* False: the settings' model without the weights."""
    import sys

    sys.path.insert(0, str(wakefield3d))
    from wakefield3d.data import Scaler
    from wakefield3d.model import WakeField3D

    saved = torch.load(wakefield3d / "outputs" / "runs" / run / "model.pt", weights_only=False, map_location=device)
    if saved.get("curves") != "interp" or tuple(saved["type_columns"]) != ("diameter", "hub_height"):
        raise SystemExit(f"{run}: not the final model's inputs (C_T tables, diameter and hub height)")
    model = WakeField3D(**saved["settings"]).to(device)
    if weights:
        model.load_state_dict(saved["state_dict"])
    model.settings = saved["settings"]
    return model, Scaler.from_state(saved["scaler"]), saved


def restore(saved: dict, wakefield3d, device="cpu") -> tuple:
    """The `CellField` of a checkpoint *saved* (scripts/train_cells.py's model.pt: ``base_settings``, ``scaler``,
    ``state_dict``) in eval mode, and its scaler; *wakefield3d*: the checkout with the wakefield3d package."""
    import sys

    sys.path.insert(0, str(wakefield3d))
    from wakefield3d.data import Scaler
    from wakefield3d.model import WakeField3D

    settings = saved.get("settings", {})
    model = CellField(WakeField3D(**saved["base_settings"]),
                      delta_hidden=int(settings.get("delta_hidden", DELTA_HIDDEN)),
                      farm_values=int(settings.get("farm_values", FARM_VALUES)),
                      point_nu=bool(settings.get("point_nu", False)), nu_min=float(settings.get("nu_min", 2.0)),
                      expected_exclusion=bool(settings.get("expected_exclusion", False)),
                      spacing_response=bool(settings.get("spacing_response", False)),
                      uncertain=settings.get("uncertain") or None, uncertain_k=int(settings.get("uncertain_k", 16)),
                      uncertain_scalars=tuple(settings.get("uncertain_scalars", ("ws",))),
                      uncertain_gate=bool(settings.get("uncertain_gate", False)),
                      uncertain_corr=bool(settings.get("uncertain_corr", False)))
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), Scaler.from_state(saved["scaler"])


def load_padded(model: nn.Module, state: dict, fresh: tuple[str, ...] = ()) -> list[str]:
    """*state* (a checkpoint's state dict) into *model*: a tensor of the same shape is copied, a tensor that has grown
    (the new input columns of the farm-level ranges, appended last) gets the old values in its leading block and keeps
    zeros in the rest, so the model computes what the checkpoint did. Returns the names that grew; a missing or
    unexpected name, or one that shrank, is an error. *fresh*: name prefixes of the model's own new weights that the
    checkpoint may lack (``("nu_",)``: *point_nu*'s); they keep their initial values."""
    own = {k: v for k, v in model.state_dict().items() if not (k.startswith(fresh) and k not in state)} \
        if fresh else model.state_dict()
    if set(own) != set(state):
        raise KeyError(f"checkpoint and model differ: {sorted(set(own) ^ set(state))}")
    grown = []
    with torch.no_grad():
        for name, target in own.items():
            old = state[name].to(target.device, target.dtype)
            if old.shape == target.shape:
                target.copy_(old)
                continue
            if old.dim() != target.dim() or any(o > t for o, t in zip(old.shape, target.shape)):
                raise ValueError(f"{name}: {tuple(old.shape)} does not fit {tuple(target.shape)}")
            target.zero_()
            target[tuple(slice(0, o) for o in old.shape)] = old
            grown.append(name)
    return grown
