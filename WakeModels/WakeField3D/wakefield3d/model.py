"""Learned superposition: the field at a point is built from every turbine's contribution.

For a receiver (a query point, or a turbine's hub in the encoder) and a source turbine j,
a pair network maps the receiver's offset from j in j's rotor diameters (and a few derived
features: wake-width-scaled radius, height above the ground) together with j's state to a
contribution vector. Contributions are aggregated per receiver and read out:

* ``aggregation="sum"``: sum and max over the sources (wake deficits superpose by sums,
  added TI by max-type rules), the default;
* ``aggregation="softmax"``: a softmax-weighted average (attention, as GPSencoder's decoder)
  and the max; the switch for experiment A;
* ``aggregation="sum_softmax"``: the (cone-weighted) sum, the softmax-weighted average and the
  max, concatenated: the sum grows with the number of sources, so effects that keep
  accumulating over a farm are easy to represent, where the average and the max saturate.

A turbine's state starts from its type and its free-stream inflow; ``rounds`` times it is
updated from the same aggregation evaluated at its own hub (the other turbines' influence
on its inflow, as a wind-farm solver iterates). ``reach="cone"`` keeps only the point-turbine
pairs a wake or blockage can join: the point less than `UPSTREAM_D` rotor diameters upstream
of the turbine, and within `LATERAL_D` + `SPREAD` x (distance downstream) beside it; ``"all"``
keeps every pair. The encoder's turbine pairs always use the cone (all pairs: ~6x the pairs,
356 000 per scene on average, too much memory for training), by default `UPSTREAM_D` and
`LATERAL_D` (``encoder_upstream_d``, ``encoder_lateral_d`` below). ``positions="absolute"`` adds
Fourier features of the receiver's and the source's positions in the scene (as GPSencoder)
to the relative ones. ``pair_fourier`` > 0 adds multi-frequency (Fourier) features of the
receiver's offset from the source, ``asinh`` of (dx, dy, dz) in rotor diameters, so the pair
network can draw sharp features (the asinh makes the resolution finest near the rotor,
~0.25 D at 6 levels, and coarser far away, the same everywhere around every turbine).

``soft_cone`` > 0 (rotor diameters) fades every cone pair out over the last ``soft_cone`` D
inside the cone's upstream and lateral edges (a smoothstep weight w from 1 to 0, see
`cone_weight`), so a turbine entering or leaving a point's cone changes the prediction
continuously instead of by a jump. The sum is over w x contribution and the max over
w x contribution with a floor of 0 (an absent source counts as 0); the softmax adds log w to
the scores and a sink of score 0 and value 0 to the normalisation, so a pair at w -> 0 has no
effect even when it is a receiver's only one. It applies wherever the cone selects pairs (the
encoder's turbine pairs always, the points' with ``reach="cone"``). 0 (default): the hard
cut-off.

``round_upstream`` > 0 (24 Nov, report/cone_fix.md; default 0: the box, every run so far): the points' cone's upstream
box (``upstream`` D ahead, ``lateral`` D to each side) becomes a half-disc of that radius (D) in front of the source,
faded over ``round_fade`` D (default 0: ``soft_cone``) at its round edge and over the first ``soft_cone`` D behind the
rotor plane, joined to the unchanged downstream wedge by the larger of the two weights (`cone_weight`), so the
receptive field upstream is round like a blockage bubble. ``encoder_round_upstream`` does the same for the encoder's
turbine cone (same ``round_fade``). ``no_pair_offset`` (24 Nov, report/cone_fix.md's arm A, not adopted) was removed on
30 Nov: a checkpoint with it set raises when built.

``rotor_step`` adds two pair features that are discontinuous at the source's rotor plane: the
indicator 1[dx > 0] (the receiver is behind the rotor) and asinh(relu(dx)) (its distance behind
the rotor, 0 in front), so the pair network can switch a wake on at the rotor plane and let it
grow from there, as every engineering wake model does, instead of rounding the step off.

``upstream_d`` and ``lateral_d`` set the point pairs' cone (defaults `UPSTREAM_D` and
`LATERAL_D`): a longer reach lets a farm's blockage halo reach points further in front of and
beside it. ``encoder_upstream_d`` and ``encoder_lateral_d`` (5 Nov; defaults `UPSTREAM_D` and `LATERAL_D`,
in the settings only when set) the same for the encoder's turbine pairs, the soft fade at their edges: with two
rounds the encoder sees about twice ``encoder_upstream_d`` upstream, so a longer one lets the front rows of a deep
farm feel the blockage of turbines further downstream (report/encoder_reach.md).

``learned_cone`` (5 Nov, default None; report/learned_cone.md): the encoder cone's shape is trained instead. A dict
``{"superset": [U, L, S], "init": {...}, "eps": e}``: the parameters are the upstream reach ``upstream`` (D), the
half-width at the source ``lateral`` (D) and its growth per D downstream ``spread``, with ``lateral_up`` in
``init`` also a separate half-width on the upstream (blockage) side and with ``fade`` the fade width (D) too, else
``soft_cone``. Each is its superset bound (U, L, S; L for ``lateral_up``) x sigmoid(raw), so it stays positive and
inside the superset cone, the fade `CONE_FADE_MIN` + softplus(raw). A pair's weight is `cone_weight` of the
learned shape (the half-width blends from ``lateral`` behind the source to ``lateral_up`` more than a fade width
in front of it), so the parameters get their gradients from the pairs in the fade band. Only pairs with weight above
``eps`` are evaluated, drawn from the learned shape's bounding cone (`_learned_pairs`): those below have weight 0
(eps 0) and no gradient, so this equals the soft evaluation of every superset pair (``cone_prune=False``) and
training and inference cost the learned cone's pairs. ``shape`` in the dict (written at save time,
`saved_settings`) is the learned shape, the parameters' start when the model is built from saved settings.

``geometry="relative"`` (default "engineered", the features above): the pair inputs are the
receiver's offset from the source in rotor diameters (asinh and linear) and the two heights above
the ground, nothing else (no wake width, no Gaussian of the radius; user, 23 Oct: no assumptions
built into a model). ``pair_hash`` > 0 adds a learned multiresolution hash encoding of the
asinh offsets (`HashGrid`, Müller et al. 2022, levels as given): trainable features on grids from
coarse to about 0.06 asinh units at 8 levels (0.06 D near a rotor), so the pair network can draw sharp changes wherever the data has
them, without being told where (as Fourier features, ``pair_fourier``, with learned instead of
fixed frequencies). Both are ways to learn discontinuities such as the rotor plane's (23 Oct).

``encoder`` (default ``"rounds"``, the cone rounds above): ``"transformer"`` and ``"gps"`` replace
them by GPSencoder's attention layers with absolute Fourier positions (14 Oct); ``"transformer_rel"``
by ``rounds`` pre-norm transformer layers over all turbines of a scene with relative positions only
(`RelativeAttentionLayer`: a score bias per head and a value term from an MLP of the pair features
of receiver i relative to source j, those the pair network gets with ``geometry="relative"``);
``"rounds_global"``: the cone rounds followed by one such layer. The point decoder is the same for
every encoder.

``curves="set"`` (default "": none): each turbine's C_T table (data.py ``load(curves="set")``, its
own (speed, C_T) rows, any number) enters the turbine state through a permutation-invariant set
encoder (`curve_summary`) instead of C_T samples at fixed speeds in its type: per row u / 35 m/s,
u / U_hub and C_T, with Fourier features of the first two (U_hub the flow's ws at 100 m times the
log profile's factor at the turbine's hub, as for the free inflow below), an MLP per row, the mean
and the max over the turbine's rows, an MLP to `CURVE_SUMMARY` numbers appended to its type.
``curve_ratio=False`` (27 Oct; default True): the same without u / U_hub and its Fourier features,
per row only u / 35 m/s, C_T and Fourier features of u (what PyWake gets).

``curves="lookup"`` (27 Oct): the C_T table as PyWake uses it. PyWake (All2AllIterative) guesses
every turbine's waked speed, reads its C_T from the table there (linear interpolation), recomputes
the wakes and repeats; here the encoder's rounds are those iterations and the network learns the
reading itself, with no hand-made relation (no u / U_hub, no interpolation). Each table's rows
(u / 35 m/s and C_T, Fourier features of u) through one Set-Transformer layer (pre-norm self-attention
of the rows over the rows of the same table, the padding masked, then a pre-norm MLP; residuals),
once per forward: the row encodings. At the start of every encoder round, and once more after the
last (so the states the point decoder gets have read the curve at their final estimate; one lookup
with ``rounds=0``), each turbine attends from its current state over its own table's rows only
(`CurveLookup`, `WakeField3D._curve_reader`: query from the state, keys and values linear in the row encodings,
`CURVE_HEADS` heads), the result through a small MLP added to the state. The initial state has no
curve summary.

``curves="settf"`` (27 Oct): a Set Transformer read once. The rows and the Set-Transformer layer as
for "lookup", then pooling by multi-head attention with one learned query (PMA, Lee et al. 2019,
`CurvePool`) and an MLP to `CURVE_SUMMARY` numbers appended to the type, as "set" does; no
reading per round.

C_T encoder ablations (29 Oct; why the Deep Set ("set") trails the lookup, each default off and the model
as before): ``curve_summary_size`` and ``curve_hidden`` set the Deep Set's summary width (`CURVE_SUMMARY`)
and its row network's width (`CURVE_HIDDEN`; a Deep Set of the lookup's parameter count).
``curve_every_round``: the Deep Set's summary, besides entering the initial state, is read again at the
start of every encoder round and after the last, as the lookup reads: the turbine's normalised state and
its table's summary through a small MLP (`CURVE_LOOKUP_HIDDEN` wide) added to the state.
``curve_conditional``: a conditional Deep Set (`CurveConditional`) instead of the summary, read when the
lookup reads: each turbine pools phi(row, its state) over its own table's rows (mean and max, no
attention), through an MLP added to the state; the lookup's per-turbine reading without its attention.
``lookup_self=False``: the lookup's rows without their self-attention (each row encoded alone, as the
Deep Set's). ``lookup_once``: the lookup read once, from the initial state (the read state is the
rounds' base), not every round. ``lookup_window`` (with ``lookup_ratio``): the lookup's attention biased
towards the rows near a predicted speed (a Gaussian window on u / U_hub per head, Luong et al. 2015's
local-p attention; `CurveLookup`).

``curves="interp"`` (29 Oct): no learned curve encoder. Each turbine reads C_T from its own table by the
interpolation PyWake applies to it (`CURVE_INTERP`, ``curve_interp`` in the settings: PowerCtTabular's
"linear", np.interp with the end values held, as the data's teacher; or "pchip"; `table_interp`), at its
own speed estimate u = U_hub r with r = 2 sigmoid of a head on the state (1 at initialisation), when the
lookup reads (the start of every round and after the last): C_T(u), the knot interval's slope, C_T at u
(1 -+ `INTERP_STEP`) and r through a small MLP added to the state (`CurveInterp`). The initial state has no
curve summary. ``interp_step`` (19 Nov, report/interp_step.md; default `INTERP_STEP`): the neighbours' step, 0 for
no neighbour reads (the MLP then reads C_T(u), the slope and r, 3 inputs instead of 5).

``curves="ratio_grid"`` (29 Oct): the same exact read of each turbine's table, once, before the encoder, at
fixed fractions of its free hub speed, u = r U_hub for r from `RATIO_GRID_MIN` to `RATIO_GRID_MAX` in steps
of ``ratio_step`` (`RATIO_GRID_STEP`: 21 values); the C_T values appended to the type as the Deep Set's
summary (`curve_summary`). No learned curve encoder and no reading per round: a waked turbine's speed lies
in a known range below its free hub speed, so the type holds the C_T it would apply at any of them.

Pair speed (29 Oct, report/pair_speed_design.md).
``pair_tiers`` (scheme c, approximate): a receiver (hub or point) reads a cone source turbine by turbine
only inside a near box (`TIER_UPSTREAM_D` in front, `TIER_DOWNSTREAM_D` behind, `TIER_LATERAL_D` +
`SPREAD` dx beside), and each farm with cone sources beyond the box as one token (`tier_pairs`): the
farm's turbine states pooled per round (mean and max through `farm_pool`), its geometry relative to the
receiver (`token_inputs`: centroid offsets with Fourier features, bounding-box edges, spreads, size)
through a second pair network `token_pair` into the same aggregation. A source leaving the box fades
out of its own pair (over ``soft_cone`` D outside the box) and into its farm's token weight (the
largest `cone_weight` x (1 - box weight) of the farm's sources), so the field stays continuous.

``factored`` (5 Nov, report/factored_attention.md): the encoder's softmax attention split into a cheap scorer and
the heavy message. Every candidate pair (all pairs of a scene's turbines, self pairs excluded, or with
``candidates="cone"`` the encoder cone's) gets a logit from `FactoredScorer` alone (low-rank queries and keys of
the two turbines' states plus a small network of the pair's geometry on long-range scales), with no pair network.
Per receiver the pairs within ``threshold`` of its largest logit (the sink's 0 included) and among its ``topk``
largest are kept (`select_pairs`); only those go through the pair network, and the softmax is renormalised over
them and the sink, in training as in inference. The element-wise max is over the kept pairs (``max="kept"``) or
left out (``max="none"``: the update reads the softmax average only). Not settings: ``prune`` (False: every
candidate kept, the dense phase of WF_PRUNE_FROM_EPOCH), ``factored_stats`` and ``factored_tally`` (pair counts
and the scorer's and the messages' forward seconds). The scorer is written for any receivers, so the decoder's
point pairs can take the same split later.

``encoder_gate="sigmoid"`` (6 Nov, report/free_attention.md; default "": the softmax): with ``factored`` the
encoder's aggregation is a gated SUM instead of the softmax average. Each candidate pair gets an independent
relevance gate g_ij = sigmoid(l_ij), l_ij the `FactoredScorer` logit (its geometric network's last bias starts at
`GATE_BIAS`, so a typical receiver's gates sum to about 1 at the start), and the update reads sum_j g_ij h_ij and
the element-wise max of g_ij h_ij with a floor of 0 (``max="kept"``; ``max="none"``: the sum alone), h the pair
network's message (`_reduce` with the gates as weights, as the soft cone's). No normalisation and no sink: many
weak pairs add up (wakes and blockage superpose linearly in the reference), and a pair with a small gate changes
both the sum and the max by at most g |h|, so dropping it at inference is bounded by its gate. Selection (6 Nov,
report/factored_attention.md, "Training with the selection"): the ``mass`` rule on the gates themselves, the
proxy of a pair's share g |h| known before its message (``threshold`` must be 0, ``topk`` the cap; all 0: every
candidate computed).

Training only, for both aggregations (not settings, `WakeField3D.__init__`): ``prune_ramp`` eases the mass rule
(the phased start after the dense epochs), and ``prune_explore`` adds about k of each receiver's dropped candidates
per round, drawn with known inclusion probabilities pi (`explore_pairs`): in the gated sum with weight g / pi (the
softmax: e^l / pi in its numerator and normaliser), outside the max, so the sum over the kept and explored pairs is
an unbiased estimate of the sum over every candidate and the dropped pairs get gradients. Evaluation mode never
explores or ramps, so a pruned training forward without exploration equals the evaluation forward.

``oracle_state=True`` (9 Nov, the oracle-state ablation; default False): no encoder rounds. Each turbine's state is
the state network of its own inputs plus PyWake's speed ratio (``turbine_speed_ratio``, WS_eff over the free hub
speed, as (ratio - 1) / `ORACLE_RATIO_SCALE`), then the C_T read (`CurveInterp`) at PyWake's operating speed (r that
ratio instead of the speed head's). The decoder is unchanged. The data has no per-turbine effective TI, so the state
gets none. With it the encoder's update, the speed head and its norm are not built (no unused parameters).

Cheaper decoders (9 Nov, report/speed_profile.md Sections 4, 5 and 8; each default off, the model then as before;
the final's decoder form: soft cone, softmax, relative geometry and positions, the point cone). ``decoder_pair``: the
decoder gets its own pair network and score (``decoder_pair``, ``decoder_score``), the encoder keeps ``pair`` and
``score``. ``decoder_select`` (route 1, a dict of ``eps``, ``rank``, ``hidden``, ``levels``): every cone pair gets a
selector logit l = u(g) . v(s) + log w, u a small network (``hidden`` wide, ``rank`` outputs) of the relative geometry
and its Fourier features at ``levels`` levels, v linear in the source's state; only pairs with l >= ln ``eps`` go
through the pair network, the softmax (with its sink) and the max (`_select`; the sink's 0 bounds a dropped pair's
weight by e^l, no sort). ``decoder_form="separable"`` (route 2): h_ij = t(g_ij) * b(s_j) with ``decoder_rank`` K
channels, the trunk t an MLP [relative geometry + Fourier features at ``trunk_fourier`` levels, ``trunk_hidden``, K],
the branch b an MLP of the state once per turbine, the score a . h + log w, the softmax with the sink and the max over
the K channels, and per receiver `expand` (2K to the readout's inputs). For inference the trunk can be read from tables
per farm type (``trunk_table``, `_table_trunk`). ``decoder_form="separable_sum"`` (route 3, convolution-ready): every
pair term is a product of a trunk and a branch, t (2K + 1 channels, the cone weight w times it) and b, and the
receiver reads only sums of them: N = sum_j a_ij t_avg b_avg, D = sum_j a_ij with the positive separable weight
a_ij = w_ij exp(bound(t_tau)) exp(bound(b_beta)) (`soft_bound`), and S = sum_j w_ij t_sum b_sum; the readout gets
`expand` of N / (1 + D) (a normalised average with the sink's 1) and asinh(S), no max. Within a farm type and a
height every sum over the sources is then a convolution of the type's source map with the tabulated trunk, so a
regular grid takes FFTs at a cost independent of the turbine count (wakefield3d/fast_decoder.py). ``conv_mesh``
(evaluation): that P3M form at any receivers (`_mesh_chunk`). ``point_region`` (route 4, a dict of ``upstream``,
``lateral``, ``spread``): the point pairs come from that region (the cone's shape with its own numbers, fit to where
the trained final's needed pairs lie, scripts/profile_speed.py ``envelope``) instead of the point cone, faded over
``soft_cone`` at its edges as the cone (``point_cone``), so the pair search returns only those pairs.
``encoder_form="separable"`` (with ``decoder_form="separable"``, or with ``fast_decoder`` "gauss" or "embed", or "mesh"
with ``decoder_pair``, at the default K, trunk width and Fourier levels): the encoder rounds get the same separable
pair form with their own modules, h_ij = t_enc(g_ij) * b_enc(s_j) at the decoder's K, trunk width and Fourier levels,
over the encoder cone, the score a . h + log w, the softmax with the sink and the max, and `encoder_expand` (2K to the
update's message inputs): fused.py `SeparableEncoder`'s form, so the encoder runs in fused.py's encoder kernel and the
pair network is dropped.
``trunk_stretch`` (10 Nov, with ``decoder_form="separable"``): each source turbine reads its trunk at offsets in its own
units, (dx / s_x, dy / s_y, dz / s_z) with (s_x, s_y, s_z) = `STRETCH_MIN` + softplus of a head of its state (1 at the
start), and the receiver's height from the stretched dz, so a wake's width and recovery can follow C_T and TI while t
stays a function of the geometry alone (one table per farm type, read at the stretched offsets); the encoder's trunk
(``encoder_form``) with its own head. ``trunk_condition="ct_ti"``: the trunk (the encoder's too) also reads the source's
C_T at its last read and `CONDITION_TI_SCALE` sqrt(ambient TI), its tables then over those two as well.
``branch_bound`` B (with ``decoder_form="separable"``): the separable branches end in B tanh(b / B) (`SoftBound`), so h,
the score and every message are bounded functions of a turbine's state (the guard against the rare runaway states of
report/separable_screen.md Section 1).
``source_norm`` (10 Nov, report/separable_v2.md; with ``decoder_form="separable"``): every per-source head (the branch,
``score_form``'s key and ``trunk_stretch``'s scales) reads the source's state through its own LayerNorm (the decoder's,
and with ``encoder_form`` the encoder's), as pre-norm attention normalises its inputs, so no state, however rare, makes
a branch row outside the range of a function on that normalised set. ``score_form="qk"`` (needs ``source_norm``): the
softmax score of a pair is decoupled from its message, score_ij = q(g_ij) . k(LN s_j) / sqrt(`SCORE_RANK`) + log w_ij,
q the trunk's last `SCORE_RANK` channels (a slice of the same trunk, so of the geometry alone and in the same tables)
and k a linear key of the normalised state, instead of a . (t(g) * b(s)); the encoder's form too.
``trunk_film`` (12 Nov, report/separable_v2.md Section 8; needs ``source_norm``): the conditioned trunk. Each source
turbine modulates the trunk's hidden layers, per hidden unit z becomes z (1 + gamma_j) + beta_j before the activation,
with (gamma_j, beta_j) a head of LN(s_j) computed once per turbine (last layer 0, so the trunk starts as without it),
so its state can widen, narrow or reshape its wake's t while a pair still runs only the trunk on g (2 x hidden extra
numbers per turbine, hidden multiply-adds per pair, no per-pair state network); the encoder's trunk with its own head.
t then depends on the source, so no trunk tables.
``decoder_film`` (17 Nov, report/film_pair.md; a width W, default 0: off; with ``decoder_pair``, without
``decoder_select``): the decoder's own pair network reads the geometry alone, an MLP [relative geometry + Fourier
features, W, W, W] (its score W -> 1, the readout then reads 2W + 3 numbers, its hidden width as before), and the
source's state enters only through FiLM of its two hidden layers: z (1 + gamma_j) + beta_j per hidden unit before the
activation, (gamma_j, beta_j) from a head [state, W, 4W] of LN(s_j) once per turbine (``decoder_film_norm``,
``decoder_film``, last layer 0), built last so every module above starts as without it.
``decoder_width`` (18 Nov, report/film_pair.md Section 8; a width W, default 0: dim; with ``decoder_pair``, without
``decoder_film``): the decoder's own pair network as before, [geometry + Fourier features + state, W, W, W], its score
W -> 1, the readout then reads 2W + 3 numbers (its hidden width as before, rebuilt last when W is not dim). The
parameter-matched control of ``decoder_film``.

``decoder_gate`` (10 Nov, report/gated_decoder.md; a dict of ``code``, ``hidden``, ``levels``; default None, the model
then as before; the final's decoder form as the cheaper decoders above, and none of them with it): the decoder's
aggregation is a gated SUM, with no softmax, no sink and no max. Every cone pair gets a gate g_ij = sigmoid(l_ij) w_ij,
w the point cone's fade weight and l the gate network's logit: an MLP [relative geometry + Fourier features at
``levels`` levels + the source's code, ``hidden``, 1] minus `GATE_DISTANCE_PRIOR` asinh(horizontal distance in D) (a
start the network sees and can undo), the code ``code`` numbers linear in the source's state, once per turbine
(`_gate_logit`). The decoder's own pair network ``gate_pair`` (the encoder keeps ``pair`` and ``score``) gives the
message h_ij, scaled to unit size (its root mean square over the ``dim`` channels 1, `GATE_NORM_EPS`), and the readout
reads asinh(sum_j g_ij h_ij) (``dim`` numbers), the flow and the height. A message has no size of its own, so a pair
reaches the output only through its gate, which is the size of its term: the gate sum G_i is the summed size of a
point's terms, and dropping pairs whose gates sum to at most 1 - q of G_i changes the sum by at most (1 - q) G_i (root
mean square over the channels) and the readout's inputs by no more (asinh is 1-Lipschitz). A pair that should not
matter can only be removed by a small gate, not by a small message, so the gates carry the relevance the selection
reads. Selection (`gate_select`; not settings: ``gate_mass`` q, default 1, every
cone pair through the pair network, and ``gate_topk``, a cap, default 0: none): the gate runs on every cone pair, the
pair network on the kept ones only, in training and evaluation alike (the kept pairs' gates with their gradients), so
q is free at inference. ``gate_stats`` and ``gate_tally`` count the cone pairs and the kept ones (`_gate_record`).

``decoder_region`` (11 Nov, report/parametric_cone.md; a dict of ``init`` and ``state``; default None, the model then
as before; the final's decoder form as the cheaper decoders above, and none of them with it): the decoder's point
pairs come from a parametric region per source whose dimensions are trained (`region_shape`, D of the source): the
reach in front of the source ``upstream`` U and the half-width there ``lateral_up`` A_up (blockage), the half-width at
the source behind it ``lateral`` A, its growth per D downstream ``spread`` B and the downstream ``length`` X. A pair's
weight is `region_weight`, the cone's smooth fade (``soft_cone`` f at the upstream and lateral edges, the last
`REGION_LENGTH_FADE` x X of the length), so the loss's gradient reaches the dimensions through the pairs in the fade
bands. U, A_up and A are f + exp(raw) (the rotor plane and the axis always at full weight), B and X exp(raw), the raw
numbers ``region_raw`` (no bound: the region may grow past the cone it starts from). With ``state`` a head
``region_head`` (`REGION_HIDDEN` wide, last layer 0 so it starts as the global region) adds to the raw numbers per
source from its C_T at the last read, `CONDITION_TI_SCALE` sqrt(ambient TI) and log(D / `REGION_D_REF`), inputs without
gradients. Every forward draws the pairs from the current regions (`region_pairs`, per source) and keeps those of
weight above 0 (`_region_pairs`), so training and inference cost the region's pairs. ``region_stats`` (the last
decode's soft pair count with its gradient, its pairs and, when training or tallying, the pairs of the cone of
``upstream_d``, ``lateral_d`` and `SPREAD`) and ``region_tally`` (None, or a dict the decodes add to) are not settings.

Outputs per point: the deficit and the added TI (local minus ambient), both linear.
"""

from __future__ import annotations

import contextlib
import math
import time

import torch
import torch.utils.checkpoint  # used by `_aggregate`; not loaded by `import torch` alone (torch 2.6 without an optimiser)
from torch import nn

UPSTREAM_D = 20.0  # rotor diameters: blockage reach upstream of a source
LATERAL_D, SPREAD = 10.0, 0.15  # cone half-width at the source (D), growth per D downstream
# ``learned_cone``: the learned fade width's floor (D) and the margin (D) of the bounding cone the pairs are drawn from
CONE_FADE_MIN, CONE_BOX_MARGIN = 0.5, 1e-3
CONE_KEYS = ("upstream", "lateral", "spread", "lateral_up", "fade")  # ``learned_cone``'s parameters, in this order
WIDTH0, WIDTH_GROWTH = 0.3, 0.04  # rough wake width (D) for the scaled radius feature
OUTPUT_SCALE = 0.05  # outputs = OUTPUT_SCALE x raw
Z0 = 2e-4  # m, the field data's fixed roughness (CorRES config.ROUGHNESS_LENGTH)
REFERENCE_HEIGHT = 100.0  # m, where ws is given
GEOMETRY = 9
ROTOR_STEP_FEATURES = 2  # with ``rotor_step``: 1[dx > 0], asinh(relu(dx))
RELATIVE_GEOMETRY = 8  # ``geometry="relative"``: offset (asinh and / 100) and two heights above the ground
PAIR_FOURIER_SCALE = 4.0  # asinh offsets / this: 6 levels give periods 8 down to 0.25 (asinh units)
# `HashGrid`: features per level, table entries per level, coarsest grid, growth per level, and
# the asinh-offset box it covers (offsets beyond are clamped to its faces).
HASH_FEATURES, HASH_TABLE, HASH_BASE, HASH_GROWTH, HASH_BOX = 2, 2 ** 15, 16, 1.5, 8.0
ABS_LEVELS = 6
ABS_SCALE = 50_000.0  # m: absolute positions enter in units of 50 km
TRANSFORMER_HEADS = 4
RELATIVE_HIDDEN = 64  # `RelativeAttentionLayer`: hidden width of the MLP from pair features to score bias and value term
EDGE_SCALE = 10_000.0  # m: Delaunay edge offsets enter the Fourier features in units of 10 km
CHUNK_PAIRS = 4_000_000  # pairs built per block (memory)
# ``factored``: the scorer's query and key width, its geometric network's width and Fourier levels (periods 8 down to
# 1 asinh unit: relevance, not the field's detail; 4 instead of the pair network's 8 halve the scorer's cost, CPU
# timing 5 Nov), a fixed -FACTORED_DISTANCE_PRIOR x asinh(distance in D) in every logit (the first selection: the
# nearest turbines; the network sees asinh(distance) and can undo it), the geometric network's last layer x
# FACTORED_INIT at the start, and candidate pairs scored per block (memory).
FACTORED_RANK, FACTORED_HIDDEN, FACTORED_LEVELS, FACTORED_DISTANCE_PRIOR, FACTORED_INIT = 16, 32, 4, 1.0, 0.1
FACTORED_GEOMETRY = RELATIVE_GEOMETRY + 3  # `factored_geometry` without its Fourier features
SCORE_CHUNK = 1_000_000
PAIR_CHUNK = 500_000  # pairs through the pair network per checkpointed block (memory)
# Checkpointing of the pair blocks (the pair network's activations recomputed in the backward pass,
# only the per-receiver results kept). CHECKPOINT = False (scripts/train.py WF_CHECKPOINT=0) keeps the
# activations instead: no recompute (about 30 % of a training step's GPU time, 28 Oct profile) for
# more memory. The arithmetic is the same, so the outputs and gradients are the same.
CHECKPOINT = True
# ``pair_tiers`` (scheme c of the design note): a receiver reads a source turbine by turbine only in the
# near box (`TIER_UPSTREAM_D` in front of the source, `TIER_DOWNSTREAM_D` behind it, `TIER_LATERAL_D` +
# `SPREAD` dx beside it, faded out over ``soft_cone`` D outside it), and every farm with cone sources
# beyond the box as one token. `FARM_FEATURES`: a token's geometry besides `relative_geometry` of the
# farm's centroid (four edge offsets, two spreads, log count, mean diameter).
TIER_UPSTREAM_D, TIER_DOWNSTREAM_D, TIER_LATERAL_D = 10.0, 50.0, 5.0
FARM_FEATURES = 8
PAIR_INIT = 0.05  # the pair network's last layer starts this small: a sum over hundreds of
# turbines starts near zero (with "all" pairs it diverged in two steps otherwise)
# ``encoder_gate="sigmoid"``: the scorer's geometric network's last bias at the start, so sigmoid(l) ~ exp(l) and a
# receiver's gates sum to about exp(GATE_BIAS) x sum_j exp(-asinh r_ij + q.k) (the distance prior) ~ 1 for the median
# receiver (sigmoid attention's bias -log n, Ramapuram et al. 2024, with the prior's effective count n = 4.1 in place
# of the 759 candidates; pilot v22-v25 training scenes at initialisation, width 256: n 2.1 / 4.1 / 7.1 / 10.8 at the
# 10 / 50 / 90 / 99 % quantiles, so the gate sums start at 0.5 / 1.0 / 1.7 / 2.6).
GATE_BIAS = -1.4
CONE_WEIGHT_FLOOR = 1e-30  # soft cone: log w clamped here (w underflows to 0 only at the very edge)
# `receiver_amax`: the device types whose per-receiver max over sorted pairs is a segmented max (no atomics; the same
# values and gradients as scatter_reduce's). The CPU keeps scatter_reduce, which is faster there.
SEGMENTED_MAX = ("cuda",)
# ``curves="set"``: the C_T tables' rows enter as u / CURVE_SPEED_SCALE and u / U_hub / CURVE_RATIO_SCALE,
# each with Fourier features at CURVE_LEVELS levels (periods 70 m/s down to 2.2 m/s, and 8 down to 0.25 U_hub);
# with ``curve_ratio=False`` only u and its Fourier features (and C_T).
CURVE_SPEED_SCALE, CURVE_RATIO_SCALE, CURVE_LEVELS = 35.0, 4.0, 6
CURVE_HIDDEN, CURVE_SUMMARY = 64, 32  # row network width; numbers per curve into the turbine state
# ``curves="lookup"`` and ``"settf"``: rows (u / CURVE_SPEED_SCALE, C_T) and Fourier features of u at
# CURVE_LEVELS levels, embedded to CURVE_HIDDEN, one Set-Transformer layer (CURVE_HEADS heads, feed-forward
# CURVE_FFN wide); "lookup": the turbines' lookup, CURVE_HEADS heads, then an MLP CURVE_LOOKUP_HIDDEN wide
# into the state; "settf": pooling by attention (one learned query, CURVE_HEADS heads), an MLP to CURVE_SUMMARY.
CURVE_HEADS, CURVE_FFN, CURVE_LOOKUP_HIDDEN = 4, 4 * CURVE_HIDDEN, 64
# ``curves="interp"``: no learned curve encoder; C_T read from each turbine's own table by PyWake's own
# interpolation, CURVE_INTERP: "linear" (PyWake's PowerCtTabular method='linear', np.interp: the end values
# held outside the knots; what the data's teacher uses, WakeData generate_fields.py) or "pchip" (method='pchip',
# scipy's PchipInterpolator, which extrapolates its end pieces), at the turbine's speed estimate U_hub x r and
# at U_hub x r x (1 -+ INTERP_STEP); the read's features (`INTERP_FEATURES`) through an MLP CURVE_LOOKUP_HIDDEN
# wide into the state.
CURVE_INTERP = "linear"
# ``lookup_window``: the Gaussian window's width (in u / U_hub) at initialisation.
WINDOW_WIDTH = 0.1
INTERP_STEP = 0.05
INTERP_FEATURES = 5  # C_T(u), asinh of the knot interval's slope dC_T/du (s/m), C_T(u (1 - step)), C_T(u (1 + step)), r
# (``interp_step`` 0: the two neighbour reads left out, INTERP_FEATURES - 2 inputs)
# ``curves="ratio_grid"``: each turbine's table read once, before the encoder, by the same interpolation
# (CURVE_INTERP) at u = r U_hub for r from RATIO_GRID_MIN to RATIO_GRID_MAX in steps of ``ratio_step``
# (default RATIO_GRID_STEP: 21 values); the C_T values appended to the type as the Deep Set's summary.
RATIO_GRID_MIN, RATIO_GRID_MAX, RATIO_GRID_STEP = 0.20, 1.20, 0.05
# ``oracle_state``: PyWake's speed ratio r enters the state network as (r - 1) / ORACLE_RATIO_SCALE (the median waked
# slowdown of the pilot v22-v25 sets is about 0.1, scripts/train.py SPEED_LOG_SCALE).
ORACLE_RATIO_SCALE = 0.1
# Cheaper decoders (9 Nov, report/speed_profile.md Sections 4, 5 and 8; each default off).
# ``decoder_select`` (route 1): the selector's defaults (a pair is kept when its selector logit is at least ln eps; the
# logit's rank, its geometric network's width and Fourier levels: periods 8 down to 1 asinh unit) and its fit in
# training: SELECT_FIT_PAIRS cone pairs drawn per forward, the squared error to the decoder's own logit where that is
# at least ln SELECT_FIT_FLOOR, else the selector's excess over ln SELECT_FIT_FLOOR squared.
SELECT_EPS, SELECT_RANK, SELECT_HIDDEN, SELECT_LEVELS = 1e-4, 3, 32, 4
SELECT_FIT_PAIRS, SELECT_FIT_FLOOR = 65_536, 1e-6
# ``decoder_form`` (routes 2 and 3): the separable decoder's terms K, its trunk's (and branch's) width and the trunk's
# Fourier levels, and with "separable_sum" the soft bound (tanh) of the trunk's and the branch's log-weights.
DECODER_RANK, TRUNK_HIDDEN, TRUNK_FOURIER, SUM_BOUND = 32, 64, 4, 10.0
# ``trunk_table`` (inference): the tables' reach downstream (D; farther offsets read the last node) and the trunk
# evaluations per block while a table is built.
TABLE_DX_MAX_D, TABLE_CHUNK = 5_000.0, 1_000_000
# ``trunk_stretch``: the scales' floor and the softplus's shift that makes them 1 at a head output of 0.
STRETCH_MIN = 0.2
STRETCH_OFFSET = math.log(math.expm1(1.0 - STRETCH_MIN))
# ``trunk_condition="ct_ti"``: the trunk's conditions C_T and CONDITION_TI_SCALE sqrt(TI), their tables' ranges, nodes per
# condition and dz nodes (`_table_trunk_nd`; one node where every receiver of a call is at one height).
CONDITION_TI_SCALE = 2.0
CONDITION_RANGES = ((0.0, 1.05), (0.0, 1.8))
TABLE_CONDITION_NODES, TABLE_CONDITION_Z = 8, 32
# ``score_form="qk"``: the rank of the decoupled score's query (the trunk's extra channels) and key (per source).
SCORE_RANK = 16
# ``conv_mesh`` (inference, "separable_sum"): the P3M near box (upstream, downstream, lateral half-width, fade; D of
# the source): pairs inside it exactly, x `near_window`, the rest from the source spread onto the mesh.
NEAR_BOX = (4.0, 40.0, 5.0, 2.0)
# ``decoder_gate`` (10 Nov, report/gated_decoder.md): the gate network's defaults (the source code's numbers, its hidden
# width and Fourier levels: periods 8 down to 1 asinh unit, relevance and not the field's detail), the fixed
# -GATE_DISTANCE_PRIOR x asinh(horizontal distance in D) in every gate logit (as the factored scorer's: nearer sources
# first, the network sees the offset and can undo it), the gate network's last bias at the start (-log of the median
# over points of sum_j w_ij exp(-asinh r_ij), so a typical point's gates sum to about 1: sigmoid attention's -log n,
# Ramapuram et al. 2024; pilot v22-v25 training scenes, 25 batches of 8, the 120 / 30 D cone faded over 3 D: 128 cone
# pairs at the median point and that sum 0.10 / 0.63 / 2.06 / 3.84 at the 10 / 50 / 90 / 99 % quantiles), the mass
# rule's bins (`gate_select`: per factor 2 below the receiver's largest gate, and the factors of 2 covered; smaller
# gates in the last bin) and the bins of ``gate_tally``'s histogram of the points' kept shares.
GATE_CODE, GATE_HIDDEN, GATE_LEVELS = 8, 32, 4
GATE_DISTANCE_PRIOR, DECODER_GATE_BIAS = 1.0, 0.46
GATE_BINS_PER_OCTAVE, GATE_OCTAVES, GATE_SHARE_BINS, GATE_NORM_EPS = 4, 40, 1000, 1e-12
# ``decoder_region`` (11 Nov, report/parametric_cone.md): its parameters in this order (`region_shape`), the share of
# the length its downstream fade takes (a fixed 3 D at a length of thousands of D would hold almost no pairs, so almost
# no gradient), the state head's width, the diameter (m) its log D is read against, and ``region_tally``'s rows: every
# REGION_ROW_STRIDE-th source of a decode, at most REGION_TALLY_ROWS.
REGION_KEYS = ("upstream", "lateral_up", "lateral", "spread", "length")
REGION_LENGTH_FADE, REGION_HIDDEN, REGION_D_REF = 0.1, 16, 100.0
REGION_ROW_STRIDE, REGION_TALLY_ROWS = 16, 400_000
# ``fast_decoder`` (26 Nov, report/fast_model.md; a dict with ``form``, default None: off). "embed": the pair's geometry
# through a deep network of the geometry alone (tabulable per farm type, its own Fourier levels), its last hidden layer
# FiLM'd per source, then H -> K; "gauss": per source a few wake parameters from a head of LN(state), evaluated in
# closed form per pair (Gaussian wakes in their own widths, a blockage dipole), summed, squared-summed and maxed, a
# small readout; "mesh": the full decoder at the nodes of a lattice (spacing m across, dz m up), each point reads its
# cell's 8 nodes through a small network.
EMBED_HIDDEN, EMBED_OUT, EMBED_LEVELS = 64, 64, 4
GAUSS_COMPONENTS, GAUSS_HIDDEN, GAUSS_READOUT = 2, 64, 64
GAUSS_EPS0, GAUSS_GROWTH0, GAUSS_RHO0 = 0.3, 0.04, 1.0  # D, D per D, D: the start of width, growth, blockage core
GAUSS_START = (0.3, 0.1, 0.05)  # the start of the deficit amplitude, the TI amplitude and the blockage strength
GAUSS_LOG_RANGE = 2.0  # widths, growths and the core each within e^(+-2) of their start
GAUSS_ONSET = 4.0  # 1 / D: the wakes' smooth onset sigmoid(4 dx)
GAUSS_SCALE = 0.01  # the readout reads asinh(v / GAUSS_SCALE) of the pooled numbers
GAUSS_DRIFT, GAUSS_POWER = 0.05, 1.5  # "extended": the drifts' scale (D per D per raw unit), the decay exponent's range
# gauss ``combine`` (27 Nov, report/fast_model.md Addendum 6; default "": the sum, root of squares and max alone): more
# pooled numbers per point from the same closed-form terms. "bands": per term the sums in soft bands of dx (hat
# functions on GAUSS_KNOTS, D), and the cone weights' sum per band; "channels": GAUSS_CHANNELS learned mixes of the
# terms, each gated by a sigmoid of the pair's features (`_gauss_features`), summed and maxed; "softmax":
# GAUSS_HEADS learned attentions over the pairs (score from the terms and the features, the cone weight, a sink),
# per head the softmax average of the terms and the log of the normaliser.
GAUSS_KNOTS = (-10.0, 0.0, 5.0, 15.0, 40.0, 100.0)
GAUSS_CHANNELS, GAUSS_HEADS = 8, 2
# gauss physics (30 Nov, report/fast_model.md Addendum 14; fast_decoder keys, each default off: unchanged). ``shape``
# "super": each component's cross-section is a super-Gaussian exp(-(r / sigma)^n / 2) with its order
# n(x) = 2 + (n0 - 2) exp(-softplus(dx) / L_n) decaying to the Gaussian's 2 (Blondel and Cathelain 2020's form, n0 and
# L_n per turbine and component from the head: n0 = 2 + GAUSS_SUPER_RANGE sigmoid(raw), starting at GAUSS_SUPER_N0;
# L_n within e^(+-GAUSS_LOG_RANGE) of GAUSS_SUPER_LENGTH0 D), the deficit's amplitude factor (eps / sigma)^2 kept, the
# added TI's the same order in its own width. GAUSS_SUPER_TINY under the power keeps log(0) out of the order's gradient
# on the axis. ``blockage`` "selfsim": the dipole replaced by the self-similar induction of an actuator disc (Troldborg
# and Meyer Forsting 2017, used by Branlard et al. 2020 and PyWake's SelfSimilarityDeficit2020): with eps = 2 dx (in
# rotor radii) and r~ = 2 r, the term is beta (1 - |eps| / sqrt(1 + eps^2)) sech(SELFSIM_ALPHA r~ / r_half)^SELFSIM_BETA
# with r_half = s sqrt(SELFSIM_LAMBDA (SELFSIM_ETA + eps^2)); upstream it slows the flow, behind the disc its mirror
# (the potential part of the disc's flow is antisymmetric) speeds it up, blended by 1 - 2 sigmoid(GAUSS_ONSET dx).
# beta (the strength, free sign, start GAUSS_START[2]) and s (the half width's scale, start GAUSS_RHO0 = 1) are the
# blockage's two head outputs. ``merge`` "momentum": one more readout input, the convection-weighted sum in the style
# of Zong and Porte-Agel's momentum-conserving superposition: per point sum_i d_i u_i / U_c with d_i turbine i's
# deficit terms, u_i = 1 / (1 + c_i / 2) its wake's convection velocity over U (c_i the wake's local centreline
# deficit, a Gaussian's convection velocity being U (1 - c / 2)) and U_c = 1 / (1 + sum_i d_i / 2) the combined wake's
# (the reciprocal forms stay positive where the raw terms exceed 1); the readout still learns the merge.
GAUSS_SUPER_RANGE, GAUSS_SUPER_N0, GAUSS_SUPER_LENGTH0, GAUSS_SUPER_TINY = 6.0, 4.0, 5.0, 1e-12
SELFSIM_ALPHA, SELFSIM_BETA, SELFSIM_LAMBDA, SELFSIM_ETA = 8.0 / 9.0, math.sqrt(2.0), 0.587, 1.32
# ``hybrid_gauss`` (28 Nov, report/fast_model.md Addendum 9; a dict of ``near`` N in D and ``upstream`` "gauss" or
# "film", default None: off; with decoder_form="separable"): the pairs whose receiver is 0 to N D downstream of the
# source (and with ``upstream`` "film" those upstream of it too) go to the separable pair message, the rest to gauss's
# closed form (its wakes, and upstream its blockage dipole), with a smooth split: the near share is
# sigmoid(dx / HYBRID_FADE) (1 upstream with "film") times 1 - sigmoid((dx - N) / HYBRID_FADE), the separable part's
# cone weight times it, gauss's times 1 minus it, pairs whose share is below HYBRID_SKIP left out of that part; the
# readout reads both parts' aggregates.
HYBRID_FADE, HYBRID_SKIP = 1.0, 1e-3
# gauss ``farm`` (28 Nov, report/fast_model.md Addendum 10; fast_decoder key, default off): closed-form farm-scale terms
# beside gauss's per-turbine ones. Per farm (`farm_summary`, wind frame) its pooled state (`farm_pool` of its turbines'
# mean and max states, as farm_tokens') gives through `farm_head` FARM_PARAMS numbers: the deficit and added-TI
# amplitudes, the edge width at the farm's rear sigma_0 (D) and its growth k (D per D behind the rear), the recovery
# length L (D), the vertical scale H (D), the blockage strength and its core's scale (times the farm's half diagonal).
# Every point gets per farm of its sample a top-hat wake across the farm's width W, 0.5 [erf((y + W/2) / (sqrt2 sigma))
# - erf((y - W/2) / (sqrt2 sigma))] with sigma = sigma_0 + k softplus(x), x behind the rear edge, y from the farm's
# axis, times exp(-dz^2 / 2 H^2), sigmoid(distance behind the front edge) and 1 / (1 + softplus(x) / L), the added TI
# of the same form, and a farm-scale blockage doublet about the farm's centre; per point their sum, root of squares
# and max over the farms (asinh(v / GAUSS_SCALE)) go to the readout beside gauss's. Starts: FARM_START (deficit, TI,
# blockage amplitudes), FARM_SCALE0 (sigma_0, k, L, H, core scale), each scale within e^(+-GAUSS_LOG_RANGE).
FARM_PARAMS, FARM_TERMS = 8, 3
FARM_START = (0.02, 0.01, 0.01)
FARM_SCALE0 = (3.0, 0.03, 50.0, 1.5, 1.0)
MESH_SPACING, MESH_DZ, MESH_CODE, MESH_HIDDEN = 1000.0, 100.0, 64, 64
MESH_CORNERS = ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1))
# ``tree_theta`` (28 Nov, report/tree_attention.md; default 0: off; the plain decoder with decoder_pair): every point
# reads every turbine of its sample through a k-d tree per farm on the turbines' xy (wind frame, `turbine_tree`, built
# once per decode; farms, each one turbine type and C_T table, are never grouped together): near turbines one by one,
# farther ones in ever larger groups. Starting from its sample's farm roots, a point reads a node whole when the node is
# a single turbine or its bounding box spans less than theta in both of the pair network's offset coordinates asinh(dx
# / D) and asinh(dy / D) seen from the point (`tree_pairs`; far away the box's size over its distance along each axis,
# an opening angle per axis), else it opens the node's two halves. A group enters the decoder's softmax and max as one
# entry: the decoder's pair network at the group's centroid with its mean rotor and hub, its FiLM rows the mean of its
# turbines' (`tree_pool`), its TREE_FEATURES extent features through `tree_extent` (zero at the start) added to the
# first layer's pre-activation, and log(count) added to its score, so its softmax weight approximates the sum of its
# members'. The extent features are 0 for a single turbine: theta -> 0 opens every group and reads every turbine
# exactly as the plain decoder does, whatever the weights. FastInference refuses it.
TREE_FEATURES = 5  # asinh of the spreads in x and y (mean D) and log count, then the box's two spans (`tree_span`)
# ``tree_dual`` (30 Nov, report/tree_attention.md Section 13; default False): the decoder's tree walk as a dual tree walk
# (`tree_pairs_dual`), the points grouped by a k-d tree of their own and each turbine node decided once per point box
# where the decision is the same for all its points. The same pairs in the same order as `tree_pairs`, so the outputs are
# bit-identical; only the walk's cost changes. A point box's decision is taken only when its bound clears the opening
# bound by TREE_DUAL_MARGIN in asinh units (far above float32's error in a span), otherwise the box is split.
TREE_DUAL_MARGIN = 1e-4
# ``fast_tree`` (29 Nov, report/fast_model.md Addendum 11; default 0: off): `turbine_tree`'s groups (``tree_theta``'s k-d
# tree per farm and opening test `tree_pairs` at theta ``fast_tree``) for the fast decoders, every point reading every
# turbine. decoder_form="separable": a group's entry is the separable message at the group's centroid with its mean D
# and hub, its source rows (branch, key and the trunk's FiLM rows) the mean of its turbines' (`tree_pool`), the
# TREE_FEATURES extent features through `fast_tree_extent` (zero at the start) added to the trunk's first layer, and
# log(count) added to its score (`_separable_tree_chunk`). fast_decoder "gauss": a group's closed-form terms with its
# turbines' mean parameters (`tree_pool` of `_gauss_parameters`) at the centroid, the wakes widened laterally by the
# turbines' spread s_y (D): sigma_y^2 = sigma^2 + s_y^2 in the lateral exponent and the deficit and added TI times
# sigma / sigma_y (a Gaussian convolved with the members' spread keeps its lateral integral), each term counted n times
# in the sum and the sum of squares and once in the max. A single turbine's every input is its own (spread 0, log 1 =
# 0), so theta -> 0 reads every turbine as the plain fast decoder does, up to the order of the sums.
# the modules of the decoder (``freeze`` of the encoder: every other module; scripts/train.py WF_FREEZE_ENCODER)
DECODER_MODULES = ("readout", "decoder_pair", "decoder_score", "selector", "selector_state", "trunk", "branch",
                   "separable_score", "expand", "stretch", "source_norm", "key", "gate_pair", "gate_code", "gate",
                   "region_raw", "region_head", "film", "decoder_film_norm", "decoder_film", "source_bias",
                   "embed_net", "embed_out", "embed_score", "embed_norm", "embed_film", "gauss_norm", "gauss_head",
                   "gauss_mix", "gauss_gate", "gauss_score_terms", "gauss_score_features", "farm_norm", "farm_head",
                   "mesh_code", "mesh_point", "tree_extent", "fast_tree_extent")


def mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


def film_layers(network: nn.Sequential, x: torch.Tensor, film: torch.Tensor,
                first: torch.Tensor | None = None) -> torch.Tensor:
    """*network* (`mlp`) of *x* with each hidden layer's pre-activation z (1 + gamma) + beta, *film* per row holding
    (gamma, beta) per hidden layer in order (``trunk_film``, ``decoder_film``); *first* (``tree_theta``): None, or
    added to the first layer's z before its FiLM."""
    width = network[0].out_features
    for i, layer in enumerate(network):
        x = layer(x)
        if i == 0 and first is not None:
            x = x + first
        if isinstance(layer, nn.Linear) and i < len(network) - 1:
            o = i // 2 * 2 * width
            x = x * (1.0 + film[:, o:o + width]) + film[:, o + width:o + 2 * width]
    return x


def fourier(p: torch.Tensor, levels: int) -> torch.Tensor:
    scales = (2.0 ** torch.arange(levels, device=p.device, dtype=p.dtype)) * math.pi
    angles = p[..., None] * scales
    return torch.cat([angles.sin().flatten(-2), angles.cos().flatten(-2)], dim=-1)


def pair_geometry(receiver: torch.Tensor, source_xy: torch.Tensor, diameter: torch.Tensor,
                  hub: torch.Tensor, rotor_step: bool = False) -> torch.Tensor:
    """``(N, GEOMETRY)``: the receiver ``(N, 3)`` m as seen from source turbines (wind frame);
    with *rotor_step* ``(N, GEOMETRY + ROTOR_STEP_FEATURES)``."""
    dx = (receiver[:, 0] - source_xy[:, 0]) / diameter
    dy = (receiver[:, 1] - source_xy[:, 1]) / diameter
    dz = (receiver[:, 2] - hub) / diameter
    radius = torch.sqrt(dy * dy + dz * dz)
    width = WIDTH0 + WIDTH_GROWTH * torch.relu(dx)
    features = [torch.asinh(dx), dx / 100.0, torch.asinh(dy), dz, torch.asinh(radius),
                torch.exp(-0.5 * (radius / width) ** 2), radius / width / 10.0,
                receiver[:, 2] / diameter, hub / diameter]
    if rotor_step:
        features += [(dx > 0).to(dx.dtype), torch.asinh(torch.relu(dx))]
    return torch.stack(features, dim=-1)


def relative_geometry(receiver: torch.Tensor, source_xy: torch.Tensor, diameter: torch.Tensor,
                      hub: torch.Tensor) -> torch.Tensor:
    """``(N, RELATIVE_GEOMETRY)``: the receiver's offset from the source in rotor diameters (asinh,
    and / 100) and the receiver's and the source hub's heights above the ground in diameters."""
    d = torch.stack([receiver[:, 0] - source_xy[:, 0], receiver[:, 1] - source_xy[:, 1],
                     receiver[:, 2] - hub], dim=-1) / diameter[:, None]
    return torch.cat([torch.asinh(d), d / 100.0, (receiver[:, 2] / diameter)[:, None], (hub / diameter)[:, None]],
                     dim=-1)


class HashGrid(nn.Module):
    """A multiresolution hash encoding of points in ``[-HASH_BOX, HASH_BOX]^3`` (Müller et al.
    2022): per level a grid `HASH_BASE` x `HASH_GROWTH` ^ level cells wide, its corners' features
    in a trainable table of `HASH_TABLE` entries (indexed directly where the grid fits, else by a
    spatial hash), trilinearly interpolated; the levels' features concatenated."""

    PRIMES = (1, 2654435761, 805459861)

    def __init__(self, levels: int):
        super().__init__()
        self.levels = levels
        self.tables = nn.Parameter(torch.empty(levels, HASH_TABLE, HASH_FEATURES).uniform_(-1e-4, 1e-4))
        self.resolutions = [int(HASH_BASE * HASH_GROWTH ** level) for level in range(levels)]

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        u = ((p.clamp(-HASH_BOX, HASH_BOX) + HASH_BOX) / (2 * HASH_BOX))  # (N, 3) in [0, 1]
        corners = torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], device=p.device)
        out = []
        for level, n in enumerate(self.resolutions):
            x = u * n
            base = x.floor().long().clamp(max=n - 1)
            frac = x - base
            at = base[:, None, :] + corners[None]  # (N, 8, 3)
            if (n + 1) ** 3 <= HASH_TABLE:
                index = (at[..., 0] * (n + 1) + at[..., 1]) * (n + 1) + at[..., 2]
            else:
                index = (at[..., 0] * self.PRIMES[0]) ^ (at[..., 1] * self.PRIMES[1]) ^ (at[..., 2] * self.PRIMES[2])
                index = index % HASH_TABLE
            # the three factors multiplied out: torch's prod kernel fails on the cluster's V100s ("CUDA
            # driver error: invalid argument", 23 Oct, as lgamma in PartialCorRES)
            w = torch.where(corners[None].bool(), frac[:, None, :], 1.0 - frac[:, None, :])  # (N, 8, 3)
            weight = w[..., 0] * w[..., 1] * w[..., 2]  # (N, 8)
            out.append((self.tables[level][index] * weight[..., None]).sum(1))
        return torch.cat(out, dim=-1)


def smoothstep(t: torch.Tensor) -> torch.Tensor:
    t = t.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def cone_weight(receiver_xy: torch.Tensor, source_xy: torch.Tensor, diameter: torch.Tensor,
                fade: float, upstream: float = UPSTREAM_D, lateral: float = LATERAL_D, spread: float = SPREAD,
                lateral_up: float | None = None, round_up: float = 0.0, round_fade: float = 0.0) -> torch.Tensor:
    """``(N,)`` in [0, 1]: 1 deeper than *fade* rotor diameters inside the cone of `pairs`,
    falling smoothly to 0 at its upstream and lateral edges. *lateral_up* (``learned_cone``): the half-width
    in front of the source, blended from *lateral* at dx = 0 to *lateral_up* at dx = -*fade*. The cone's
    numbers may be tensors (the learned shape), so the weight has their gradients. *round_up* > 0 (``round_upstream``,
    needs *fade* > 0): the upstream box replaced by a half-disc of that radius, faded over *round_fade* (0: *fade*) at
    its round edge and over the first *fade* behind the rotor plane, the larger of its weight and the downstream
    wedge's (faded in over the last *fade* in front of the rotor plane). The fades lie inside the region, so `pairs`'
    region is the same whatever the fades."""
    dx = (receiver_xy[:, 0] - source_xy[:, 0]) / diameter
    dy = (receiver_xy[:, 1] - source_xy[:, 1]) / diameter
    side = lateral + spread * torch.relu(dx) - dy.abs()
    if lateral_up is not None:
        side = side + (lateral_up - lateral) * smoothstep(-dx / fade)
    if round_up > 0:
        disc = smoothstep((round_up - torch.hypot(dx, dy)) / (round_fade or fade)) * smoothstep((fade - dx) / fade)
        return torch.maximum(disc, smoothstep(dx / fade + 1.0) * smoothstep(side / fade))
    return smoothstep((dx + upstream) / fade) * smoothstep(side / fade)


def near_window(dx: torch.Tensor, dy: torch.Tensor, box: tuple = NEAR_BOX) -> torch.Tensor:
    """``conv_mesh``'s near weight phi in [0, 1] of offsets *dx*, *dy* (D): 1 deeper than the fade inside the box
    (upstream, downstream, lateral, fade), falling smoothly to 0 at its edges, 0 outside."""
    upstream, downstream, lateral, fade = box
    return (smoothstep((dx + upstream) / fade) * smoothstep((downstream - dx) / fade)
            * smoothstep((lateral - dy.abs()) / fade))


def soft_bound(x: torch.Tensor, bound: float = SUM_BOUND) -> torch.Tensor:
    """*x* softly bounded to (-bound, bound): bound tanh(x / bound) (``decoder_form="separable_sum"``'s log-weights)."""
    return bound * torch.tanh(x / bound)


class SoftBound(nn.Module):
    """`soft_bound` as a module (no parameters): ``branch_bound``'s last step of the separable branches."""

    def __init__(self, bound: float):
        super().__init__()
        self.bound = bound

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return soft_bound(x, self.bound)


def pairs(receiver_xy: torch.Tensor, receiver_sample: torch.Tensor, source_xy: torch.Tensor,
          source_sample: torch.Tensor, diameter: torch.Tensor, reach: str, exclude_self: bool = False,
          upstream: float = UPSTREAM_D, lateral: float = LATERAL_D, spread: float = SPREAD,
          round_up: tuple | None = None):
    """Index pairs (receiver, source) of the same sample, within reach (the cone *upstream*
    D in front of the source and *lateral* + *spread* dx D beside it). *round_up* ``(radius, fade)``
    (``round_upstream``): the half-disc and the wedge of `cone_weight`'s *round_up*, exactly where its weight is above 0."""
    out_r, out_s = [], []
    r_order, s_order = torch.argsort(receiver_sample), torch.argsort(source_sample)
    n = int(max(receiver_sample.max(), source_sample.max())) + 1
    r_counts = torch.bincount(receiver_sample, minlength=n).tolist()
    s_counts = torch.bincount(source_sample, minlength=n).tolist()
    r_at, s_at = 0, 0
    for rc, sc in zip(r_counts, s_counts):
        r_idx, s_idx = r_order[r_at:r_at + rc], s_order[s_at:s_at + sc]
        r_at, s_at = r_at + rc, s_at + sc
        if not rc or not sc:
            continue
        step = max(1, CHUNK_PAIRS // sc)
        for a in range(0, rc, step):
            rr = r_idx[a:a + step]
            ri, si = rr[:, None].expand(-1, sc), s_idx[None, :].expand(len(rr), -1)
            keep = torch.ones_like(ri, dtype=torch.bool)
            if reach == "cone":
                d = diameter[si]
                dx = (receiver_xy[ri, 0] - source_xy[si, 0]) / d
                dy = (receiver_xy[ri, 1] - source_xy[si, 1]) / d
                keep = (dx > -upstream) & (dy.abs() < lateral + spread * torch.relu(dx))
                if round_up is not None:
                    radius, fade = round_up
                    keep = (((dx * dx + dy * dy < radius * radius) & (dx < fade))
                            | ((dx > -fade) & (dy.abs() < lateral + spread * torch.relu(dx))))
            if exclude_self:
                keep &= ri != si
            out_r.append(ri[keep])
            out_s.append(si[keep])
    return torch.cat(out_r), torch.cat(out_s)


def region_pairs(receiver_xy: torch.Tensor, receiver_sample: torch.Tensor, source_xy: torch.Tensor,
                 source_sample: torch.Tensor, diameter: torch.Tensor, upstream: torch.Tensor, lateral: torch.Tensor,
                 spread: torch.Tensor, length: torch.Tensor):
    """``decoder_region``: index pairs (receiver, source) of the same sample inside each source's own bounding region,
    *upstream*, *lateral* (its wider half-width), *spread* and *length* ``(T,)`` per source (D): dx > -upstream,
    dx < length and |dy| < lateral + spread relu(dx), as `pairs`' cone with a length and numbers per source."""
    out_r, out_s = [], []
    r_order, s_order = torch.argsort(receiver_sample), torch.argsort(source_sample)
    n = int(max(receiver_sample.max(), source_sample.max())) + 1
    r_counts = torch.bincount(receiver_sample, minlength=n).tolist()
    s_counts = torch.bincount(source_sample, minlength=n).tolist()
    r_at, s_at = 0, 0
    for rc, sc in zip(r_counts, s_counts):
        r_idx, s_idx = r_order[r_at:r_at + rc], s_order[s_at:s_at + sc]
        r_at, s_at = r_at + rc, s_at + sc
        if not rc or not sc:
            continue
        d, up, side, grow, far = (v[s_idx][None, :] for v in (diameter, upstream, lateral, spread, length))
        step = max(1, CHUNK_PAIRS // sc)
        for a in range(0, rc, step):
            rr = r_idx[a:a + step]
            dx = (receiver_xy[rr, 0][:, None] - source_xy[s_idx, 0][None, :]) / d
            dy = (receiver_xy[rr, 1][:, None] - source_xy[s_idx, 1][None, :]) / d
            keep = (dx > -up) & (dx < far) & (dy.abs() < side + grow * torch.relu(dx))
            i, j = keep.nonzero(as_tuple=True)
            out_r.append(rr[i])
            out_s.append(s_idx[j])
    return torch.cat(out_r), torch.cat(out_s)


def region_weight(dx: torch.Tensor, dy: torch.Tensor, fade: float, shape: dict) -> torch.Tensor:
    """``decoder_region``: ``(N,)`` in [0, 1] of offsets *dx*, *dy* (D) from sources of region *shape* (`region_shape`,
    each ``(N,)`` or a number): `cone_weight`'s fade over *fade* D at the upstream and lateral edges (the half-width
    blended from ``lateral`` at dx = 0 to ``lateral_up`` at dx = -fade) times the fade over the last
    `REGION_LENGTH_FADE` of the ``length``. Exactly 0 outside the region, with 0 gradient there."""
    side = (shape["lateral"] + shape["spread"] * torch.relu(dx)
            + (shape["lateral_up"] - shape["lateral"]) * smoothstep(-dx / fade) - dy.abs())
    length = shape["length"]
    return (smoothstep((dx + shape["upstream"]) / fade) * smoothstep(side / fade)
            * smoothstep((length - dx) / (REGION_LENGTH_FADE * length)))


def _clock(device: torch.device) -> float:
    """Seconds (`time.perf_counter`), after the device's queued work (``factored``'s timings)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


class _SortedReceiverMax(torch.autograd.Function):
    """`receiver_amax` for receivers *r* sorted in ascending order: the forward a segmented max (torch.segment_reduce,
    no atomics), the backward scatter_reduce's own (PyTorch's scatter_reduce_backward for "amax" with include_self,
    the gradient split evenly over the ties, the start value counted as a tie), so values and gradients are those of
    ``torch.full(start).scatter_reduce(0, r, src, "amax", include_self=True)`` to the bit."""

    @staticmethod
    def forward(ctx, src, r, lengths, start):
        out = torch.segment_reduce(src, "max", lengths=lengths, axis=0, unsafe=True, initial=start)
        ctx.save_for_backward(src, r, lengths, out)
        ctx.start = start
        return out

    @staticmethod
    def backward(ctx, grad):
        src, r, lengths, out = ctx.saved_tensors
        index = r.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
        value = out.gather(0, index)
        self_is_result = (torch.full_like(out, ctx.start) == out).to(src.dtype)
        src_is_result = (src == value).to(src.dtype)
        # the ties counted per receiver: whole numbers, so the segmented sum equals scatter_add's to the bit
        ties = self_is_result + torch.segment_reduce(src_is_result, "sum", lengths=lengths, axis=0, unsafe=True,
                                                     initial=0.0)
        distributed = grad / ties
        return src_is_result * distributed.gather(0, index), None, None, None


def receiver_amax(src: torch.Tensor, r: torch.Tensor, n_receivers: int, start: float) -> torch.Tensor:
    """``torch.full((n_receivers, ...), start).scatter_reduce(0, r, src, "amax", include_self=True)`` (*src*
    ``(N,)`` or ``(N, F)``, *r* ``(N,)``) with the same values and gradients. On the devices of `SEGMENTED_MAX`,
    receivers sorted in ascending order (the pair lists of `pairs`) take a segmented max in place of the atomic one,
    which every receiver's thousands of pairs (every turbine in the encoder) made the training step's largest cost
    (report/tree_attention.md Section 9). Unsorted receivers (the tree's lists, a few hundred entries each) keep the
    atomic max: sorting them first cost more than it saved."""
    if src.device.type in SEGMENTED_MAX and len(r) and bool((r[1:] >= r[:-1]).all()):
        return _SortedReceiverMax.apply(src, r, torch.bincount(r, minlength=n_receivers), start)
    index = r if src.dim() == 1 else r[:, None].expand(-1, src.shape[-1])
    return torch.full((n_receivers,) + src.shape[1:], start, device=src.device, dtype=src.dtype).scatter_reduce(
        0, index, src, "amax", include_self=True)


def receiver_ranking(r: torch.Tensor, value: torch.Tensor, n_receivers: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The pairs ordered by receiver *r*, each receiver's largest *value* first (ties in the pairs' order), and each
    receiver's first position in that order ``(n_receivers,)``."""
    order = torch.argsort(value, descending=True, stable=True)
    order = order[torch.argsort(r[order], stable=True)]
    counts = torch.bincount(r, minlength=n_receivers)
    return order, torch.cumsum(counts, 0) - counts


def prefix_before(values: torch.Tensor, r: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
    """Per element of *values* (ordered by receiver *r*, `receiver_ranking`) the sum of its receiver's elements before
    it, in float64."""
    total = torch.cumsum(values.double(), 0)
    before = total - values.double()  # all elements before it
    return before - before[first[r]]


def select_pairs(r: torch.Tensor, logit: torch.Tensor, n_receivers: int, threshold: float, topk: int,
                 mass: float = 0.0, gated: bool = False) -> torch.Tensor:
    """``factored``: the kept pairs ``(N,)`` bool of candidate pairs with receivers *r* and *logit*: within
    *threshold* (> 0; 0: no such rule) of the receiver's largest logit or the sink's 0, among its *topk* (> 0)
    largest (ties in the pairs' order) and, with *mass* q > 0, among its largest that hold the softmax mass: a pair is
    dropped only with every smaller one, while their mass (all candidates and the sink, as the full softmax) is at
    most 1 - q of the receiver's total. The rules apply together. *gated* (``encoder_gate``): the mass is the gates
    sigmoid(logit) over all candidates, no sink (the selection proxy of the gated sum, see the module's docstring),
    and no threshold rule."""
    if gated and threshold > 0:
        raise ValueError("encoder_gate selects by mass and topk only (threshold 0)")
    keep = torch.ones_like(r, dtype=torch.bool)
    peak = None
    if threshold > 0 or mass > 0 and not gated:
        peak = torch.zeros(n_receivers, device=logit.device, dtype=logit.dtype).scatter_reduce(
            0, r, logit, "amax", include_self=True)
    if threshold > 0:
        keep = logit >= peak[r] - threshold
    if topk > 0 or mass > 0:
        order, first = receiver_ranking(r, logit, n_receivers)
        r_sorted = r[order]
        if topk > 0:
            keep[order] &= torch.arange(len(r), device=r.device) - first[r_sorted] < topk
        if mass > 0:
            weight = torch.sigmoid(logit.double()) if gated else torch.exp(logit - peak[r]).double()
            total = torch.zeros(n_receivers, device=r.device, dtype=torch.float64).index_add_(0, r, weight)
            sorted_weight = weight[order]
            tail = total[r_sorted] - prefix_before(sorted_weight, r_sorted, first)  # this pair and every smaller one
            whole = total if gated else total + torch.exp(-peak.double())  # with the sink
            keep[order] &= tail > (1.0 - mass) * whole[r_sorted]
    return keep


def gate_select(r: torch.Tensor, gate: torch.Tensor, n_receivers: int, mass: float, topk: int = 0) -> tuple:
    """``decoder_gate``'s mass rule: the kept pairs ``(N,)`` bool of pairs with receivers *r* and gates *gate* (>= 0),
    and per receiver the share of its gate sum held by its dropped pairs ``(n_receivers,)`` (float64). A receiver's
    pairs are binned by their gate below its largest (`GATE_BINS_PER_OCTAVE` bins per factor 2 over `GATE_OCTAVES`
    factors, every smaller gate in the last bin), and its smallest bins are dropped while their gates sum to at most
    1 - *mass* of its gate sum. A pair is dropped only with every pair of its bin and of the smaller bins, so the
    dropped share never exceeds 1 - *mass*, in one pass with no sort (the exact rule, largest gates first, would drop
    at most part of one more bin). *topk* > 0 (the cap): of those only the receiver's *topk* largest (`receiver_ranking`,
    ties in the pairs' order; the dropped share may then exceed 1 - *mass*)."""
    bins = GATE_BINS_PER_OCTAVE * GATE_OCTAVES + 1
    g = gate.detach().double()
    total = torch.zeros(n_receivers, device=r.device, dtype=torch.float64).index_add_(0, r, g)
    peak = torch.zeros(n_receivers, device=r.device, dtype=torch.float64).scatter_reduce(0, r, g, "amax",
                                                                                         include_self=True)
    # a gate of 0 (the cone's very edge): log2 0 = -inf, the last bin
    which = (-torch.log2(g / peak[r].clamp_min(1e-300)) * GATE_BINS_PER_OCTAVE).clamp(0, bins - 1).long()
    table = torch.zeros(n_receivers * bins, device=r.device, dtype=torch.float64).index_add_(
        0, r * bins + which, g).view(n_receivers, bins)
    tail = table.flip(1).cumsum(1).flip(1)  # per bin the gates of it and of the smaller bins (non-increasing)
    cut = (tail > ((1.0 - mass) * total)[:, None]).sum(1)  # the first bin dropped
    keep = which < cut[r]
    dropped = torch.cat([tail, tail.new_zeros(n_receivers, 1)], dim=1).gather(1, cut[:, None]).squeeze(1)
    if topk > 0:
        order, first = receiver_ranking(r, g, n_receivers)
        capped = torch.zeros_like(keep)
        capped[order] = torch.arange(len(r), device=r.device) - first[r[order]] < topk
        keep &= capped
        dropped = total - torch.zeros(n_receivers, device=r.device, dtype=torch.float64).index_add_(0, r[keep], g[keep])
    return keep, dropped / total.clamp_min(1e-300)


def explore_pairs(r: torch.Tensor, weight: torch.Tensor | None, n_receivers: int, k: float) -> tuple:
    """``factored`` training (``prune_explore``): about *k* of each receiver's dropped candidates *r* ``(N,)``, each
    drawn on its own (Poisson sampling) with the inclusion probability pi = min(1, k v / the sum of v over the
    receiver's dropped candidates), v the sampling weights *weight* (None: uniform, pi = min(1, k / dropped)). Returns
    the drawn ones ``(N,)`` bool and their 1 / pi (float64), so a sum over the kept pairs plus the drawn ones each x
    1 / pi is an unbiased estimate of the sum over every candidate (Horvitz-Thompson)."""
    v = torch.ones(len(r), device=r.device, dtype=torch.float64) if weight is None else weight.double()
    total = torch.zeros(n_receivers, device=r.device, dtype=torch.float64).index_add_(0, r, v)
    pi = (k * v / total[r]).clamp(max=1.0)
    drawn = torch.rand(len(r), device=r.device, dtype=torch.float64) < pi
    return drawn, 1.0 / pi[drawn]


def factored_geometry(receiver: torch.Tensor, source_xy: torch.Tensor, diameter: torch.Tensor, hub: torch.Tensor,
                      levels: int) -> torch.Tensor:
    """``(N, FACTORED_GEOMETRY + 6 levels)``: `relative_geometry`, asinh of the offset / 10 D (dx, dy) and of the
    horizontal distance in D, and Fourier features of the asinh offset / PAIR_FOURIER_SCALE at *levels* levels
    (`FACTORED_LEVELS`), so the scorer sees the near wake and reaches hundreds of D on a log scale."""
    geometry = relative_geometry(receiver, source_xy, diameter, hub)
    d = geometry[:, 3:5] * 100.0  # dx, dy in D
    distance = torch.sqrt((d * d).sum(-1, keepdim=True))
    features = [geometry, torch.asinh(d / 10.0), torch.asinh(distance)]
    if levels:
        features.append(fourier(geometry[:, :3] / PAIR_FOURIER_SCALE, levels))
    return torch.cat(features, dim=-1)


def tier_pairs(receiver_xy: torch.Tensor, receiver_sample: torch.Tensor, source_xy: torch.Tensor,
               source_sample: torch.Tensor, diameter: torch.Tensor, source_group: torch.Tensor,
               group_sample: torch.Tensor, fade: float, upstream: float, lateral: float, exclude_self: bool = False):
    """``pair_tiers``: the cone pairs of `pairs` split into the near ones and farm tokens.

    Returns ``(near_r, near_s, near_w)``, the pairs inside the near box or its fade zone with their
    weight `cone_weight` x b (b: 1 inside the box, falling to 0 over *fade* D outside its edges), and
    ``(token_r, token_g, token_w)``, one token per receiver and farm (*source_group*, ids contiguous per
    sample in *group_sample*'s order) with cone sources where b < 1, weighted by the largest of their
    `cone_weight` x (1 - b): a source leaving the box fades from its own pair into its farm's token."""
    near_r, near_s, near_w, token_r, token_g, token_w = [], [], [], [], [], []
    r_order, s_order = torch.argsort(receiver_sample), torch.argsort(source_sample)
    n = int(max(receiver_sample.max(), source_sample.max())) + 1
    r_counts = torch.bincount(receiver_sample, minlength=n).tolist()
    s_counts = torch.bincount(source_sample, minlength=n).tolist()
    g_counts = torch.bincount(group_sample, minlength=n).tolist()
    r_at = s_at = g_at = 0
    for rc, sc, gc in zip(r_counts, s_counts, g_counts):
        r_idx, s_idx, g0 = r_order[r_at:r_at + rc], s_order[s_at:s_at + sc], g_at
        r_at, s_at, g_at = r_at + rc, s_at + sc, g_at + gc
        if not rc or not sc:
            continue
        step = max(1, CHUNK_PAIRS // sc)
        for a in range(0, rc, step):
            rr = r_idx[a:a + step]
            row = torch.arange(len(rr), device=rr.device)[:, None].expand(-1, sc)
            ri, si = rr[:, None].expand(-1, sc), s_idx[None, :].expand(len(rr), -1)
            d = diameter[si]
            dx = (receiver_xy[ri, 0] - source_xy[si, 0]) / d
            dy = (receiver_xy[ri, 1] - source_xy[si, 1]) / d
            keep = (dx > -upstream) & (dy.abs() < lateral + SPREAD * torch.relu(dx))
            if exclude_self:
                keep &= ri != si
            ri, si, row, dx, dy = ri[keep], si[keep], row[keep], dx[keep], dy[keep]
            w = cone_weight(receiver_xy[ri], source_xy[si], diameter[si], fade, upstream, lateral)
            side = TIER_LATERAL_D + SPREAD * torch.relu(dx) - dy.abs()
            b = (smoothstep((dx + TIER_UPSTREAM_D + fade) / fade) * smoothstep((TIER_DOWNSTREAM_D + fade - dx) / fade)
                 * smoothstep((side + fade) / fade))
            near = b > 0
            near_r.append(ri[near])
            near_s.append(si[near])
            near_w.append((w * b)[near])
            far = b < 1
            key = row[far] * gc + (source_group[si[far]] - g0)
            best = torch.zeros(len(rr) * gc, device=w.device, dtype=w.dtype).scatter_reduce(
                0, key, (w * (1.0 - b))[far], "amax", include_self=True)
            at = torch.nonzero(best > 0).squeeze(1)
            token_r.append(rr[at // gc])
            token_g.append(at % gc + g0)
            token_w.append(best[at])
    cat = torch.cat
    return (cat(near_r), cat(near_s), cat(near_w)), (cat(token_r), cat(token_g), cat(token_w))


def farm_summary(batch: dict) -> dict:
    """``pair_tiers``: the batch's farms (one per sample and farm with turbines, ids sorted by sample):
    ``group`` (T,) each turbine's farm, ``sample``, ``count`` (G,), ``centre`` (G, 2) m, ``diameter`` and
    ``hub`` (G,) means, ``lo`` and ``hi`` (G, 2) the turbines' bounding box, ``spread`` (G, 2) their standard
    deviation in x and y (m, wind frame)."""
    keys, group = torch.unique(batch["turbine_group"], return_inverse=True)
    xy, n = batch["turbine_xy"], len(keys)
    count = torch.bincount(group, minlength=n).to(xy.dtype)
    mean = lambda v: torch.zeros((n,) + v.shape[1:], device=v.device, dtype=v.dtype).index_add_(0, group, v) / (  # noqa: E731
        count if v.dim() == 1 else count[:, None])
    centre = mean(xy)
    spread = mean((xy - centre[group]) ** 2).sqrt()
    index = group[:, None].expand(-1, 2)
    lo = torch.full((n, 2), math.inf, device=xy.device, dtype=xy.dtype).scatter_reduce(0, index, xy, "amin")
    hi = torch.full((n, 2), -math.inf, device=xy.device, dtype=xy.dtype).scatter_reduce(0, index, xy, "amax")
    sample = torch.zeros(n, device=xy.device, dtype=torch.long).scatter_(0, group, batch["turbine_sample"])
    return {"group": group, "sample": sample, "count": count, "centre": centre, "diameter": mean(batch["diameter"]),
            "hub": mean(batch["hub"]), "lo": lo, "hi": hi, "spread": spread}


def token_inputs(receiver: torch.Tensor, farms: dict, r: torch.Tensor, g: torch.Tensor, pair_fourier: int) -> torch.Tensor:
    """``(N, RELATIVE_GEOMETRY + 6 pair_fourier + FARM_FEATURES)``: the token network's inputs other than
    the farm's pooled state, for receivers *r* ``(N,)`` (rows of *receiver* ``(R, 3)`` m) and farms *g*:
    `relative_geometry` of the receiver from the farm's centroid at the farm's mean diameter and hub
    height, Fourier features of its asinh offset as the pair network's, the asinh offsets (in mean
    diameters) from the four edges of the farm's bounding box, asinh of its spreads in x and y, the log of
    its turbine count and its mean diameter / 100 m."""
    p, d = receiver[r], farms["diameter"][g]
    geometry = relative_geometry(p, farms["centre"][g], d, farms["hub"][g])
    lo, hi, spread = farms["lo"][g], farms["hi"][g], farms["spread"][g]
    extra = torch.stack([torch.asinh((p[:, 0] - lo[:, 0]) / d), torch.asinh((p[:, 0] - hi[:, 0]) / d),
                         torch.asinh((p[:, 1] - lo[:, 1]) / d), torch.asinh((p[:, 1] - hi[:, 1]) / d),
                         torch.asinh(spread[:, 0] / d), torch.asinh(spread[:, 1] / d), torch.log(farms["count"][g]),
                         d / 100.0], dim=-1)
    features = [geometry] + ([fourier(geometry[:, :3] / PAIR_FOURIER_SCALE, pair_fourier)] if pair_fourier else [])
    return torch.cat(features + [extra], dim=-1)


def tree_farms(batch: dict) -> dict:
    """`turbine_tree`'s trees: one per farm and turbine type of the *batch* (``turbine_group`` with the C_T table
    ``turbine_curve`` and the scaled ``types`` row, where given), so no group mixes farms or types. ``group`` ``(T,)``
    each turbine's tree, ``count`` and ``sample`` ``(G,)``, ordered by farm first: for farms of one type (every batch
    of `Samples`, whose types are per farm) the same trees in the same order as `farm_summary`'s farms."""
    columns = [batch["turbine_group"][:, None].double()]
    if "turbine_curve" in batch:
        columns.append(batch["turbine_curve"][:, None].double())
    if "types" in batch:
        columns.append(batch["types"].double())
    keys, group = torch.unique(torch.cat(columns, dim=1), dim=0, return_inverse=True)
    n = len(keys)
    sample = torch.zeros(n, device=group.device, dtype=torch.long).scatter_(0, group, batch["turbine_sample"])
    return {"group": group, "count": torch.bincount(group, minlength=n), "sample": sample}


def turbine_tree(batch: dict) -> dict:
    """``tree_theta``: a k-d tree per farm and turbine type of the *batch* (`tree_farms`, so no group mixes farms or
    types) on the turbines' xy (m, wind frame), each node split at its middle turbine along its bounding box's longer
    side (turbines at the same coordinate along it ordered by the other coordinate, so the tree does not depend on the
    turbines' order in the batch), down to single turbines. Per node ``(N,)``: ``left`` and ``right`` (its halves, -1
    for a single turbine), ``count``, ``centre`` ``(N, 2)``, ``diameter`` and ``hub`` (the means), ``lo`` and ``hi``
    ``(N, 2)`` (the bounding box) and ``extent`` ``(N, 3)``: asinh of the turbines' spreads in x and y in mean
    diameters and log count (0 for a single turbine); ``root`` and ``root_sample`` ``(F,)`` each tree's root node and
    sample; ``node`` and ``member`` ``(M,)`` every node's turbines (`tree_pool`). Geometry only."""
    with torch.no_grad():
        xy, diameter, hub = batch["turbine_xy"], batch["diameter"], batch["hub"]
        farms = tree_farms(batch)
        device, n_farms = xy.device, len(farms["count"])
        counts = farms["count"]
        order = torch.argsort(farms["group"], stable=True)
        end = torch.cumsum(counts, 0)
        start = end - counts
        starts, ends, lefts, rights, n_nodes = [start], [end], [], [], n_farms
        while True:  # one level per pass: every node with more than one turbine split in two
            count = end - start
            split = torch.nonzero(count > 1).squeeze(1)
            left, right = torch.full_like(start, -1), torch.full_like(start, -1)
            lefts.append(left)
            rights.append(right)
            k = len(split)
            if not k:
                break
            s0, c0 = start[split], count[split]
            seg = torch.repeat_interleave(torch.arange(k, device=device), c0)
            pos = s0[seg] + torch.arange(len(seg), device=device) - (torch.cumsum(c0, 0) - c0)[seg]
            members = order[pos]
            p = xy[members]
            index = seg[:, None].expand(-1, 2)
            lo = torch.full((k, 2), math.inf, device=device, dtype=xy.dtype).scatter_reduce(0, index, p, "amin")
            hi = torch.full((k, 2), -math.inf, device=device, dtype=xy.dtype).scatter_reduce(0, index, p, "amax")
            axis = ((hi[:, 1] - lo[:, 1]) > (hi[:, 0] - lo[:, 0])).long()
            along = torch.gather(p, 1, axis[seg][:, None]).squeeze(1)
            o = torch.argsort(torch.gather(p, 1, 1 - axis[seg][:, None]).squeeze(1), stable=True)  # ties: across
            o = o[torch.argsort(along[o], stable=True)]
            o = o[torch.argsort(seg[o], stable=True)]  # by node, then along its axis
            order[pos] = members[o]
            mid = s0 + c0 // 2
            child = n_nodes + 2 * torch.arange(k, device=device)
            left[split], right[split] = child, child + 1
            start, end = torch.stack([s0, mid], 1).flatten(), torch.stack([mid, s0 + c0], 1).flatten()
            starts.append(start)
            ends.append(end)
            n_nodes += 2 * k
        start, end = torch.cat(starts), torch.cat(ends)
        count = end - start
        node = torch.repeat_interleave(torch.arange(n_nodes, device=device), count)
        member = order[start[node] + torch.arange(len(node), device=device) - (torch.cumsum(count, 0) - count)[node]]
        n = count.to(xy.dtype)
        mean = lambda v: torch.zeros((n_nodes,) + v.shape[1:], device=device, dtype=v.dtype).index_add_(  # noqa: E731
            0, node, v[member]) / (n if v.dim() == 1 else n[:, None])
        centre, d = mean(xy), mean(diameter)
        spread = (torch.zeros(n_nodes, 2, device=device, dtype=xy.dtype).index_add_(
            0, node, (xy[member] - centre[node]) ** 2) / n[:, None]).sqrt()
        index = node[:, None].expand(-1, 2)
        lo = torch.full((n_nodes, 2), math.inf, device=device, dtype=xy.dtype).scatter_reduce(0, index, xy[member], "amin")
        hi = torch.full((n_nodes, 2), -math.inf, device=device, dtype=xy.dtype).scatter_reduce(0, index, xy[member],
                                                                                              "amax")
        return {"left": torch.cat(lefts), "right": torch.cat(rights), "root": torch.arange(n_farms, device=device),
                "root_sample": farms["sample"], "count": n, "centre": centre, "diameter": d, "hub": mean(hub), "lo": lo,
                "hi": hi, "extent": torch.cat([torch.asinh(spread / d[:, None]), torch.log(n)[:, None]], dim=-1),
                "node": node, "member": member}


def tree_span(p: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, diameter: torch.Tensor) -> torch.Tensor:
    """``(N, 2)``: the span of each bounding box *lo* to *hi* ``(N, 2)`` m in the pair network's offset coordinates
    asinh(dx / D) and asinh(dy / D) seen from *p* ``(N, 2)``, *diameter* ``(N,)`` (0 for a single turbine)."""
    d = diameter[:, None]
    return torch.asinh((p - lo) / d) - torch.asinh((p - hi) / d)


def tree_wake_side(p: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, diameter: torch.Tensor) -> torch.Tensor:
    """``tree_wake``: ``(N,)`` True where the point *p* ``(N, 2)`` may lie in the wake of a turbine of the box *lo* to
    *hi* ``(N, 2)`` m, *diameter* ``(N,)`` its mean D: part of the box upstream of the point (dx from the box's upstream
    edge > 0) and the box's lateral gap to the point within the module's default cone, LATERAL_D + SPREAD dx D."""
    dx = (p[:, 0] - lo[:, 0]) / diameter
    gap = torch.maximum(lo[:, 1] - p[:, 1], p[:, 1] - hi[:, 1]).clamp_min(0.0) / diameter
    return (dx > 0) & (gap < LATERAL_D + SPREAD * dx)


def tree_pairs(receiver_xy: torch.Tensor, receiver_sample: torch.Tensor, tree: dict,
               theta: float, wake: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """``tree_theta``: index pairs (receiver, node of `turbine_tree`) covering each receiver's sample's turbines once:
    from the roots of its sample's farms down, a node is read whole when it is a single turbine or its bounding box spans
    less than *theta* in both asinh(dx / D) and asinh(dy / D) seen from the receiver (`tree_span`, the node's mean D: far
    away its size over its distance along each axis), else its two halves are tried. *wake* > 0 (``tree_wake``): the
    bound is *theta* only where the receiver may lie in the node's wake (`tree_wake_side`) and *wake* x *theta* elsewhere
    (across the wind and downstream of the node), so groups open finely along the wake lines and coarsely elsewhere."""
    with torch.no_grad():
        r, farm = torch.nonzero(receiver_sample[:, None] == tree["root_sample"][None, :], as_tuple=True)
        n = tree["root"][farm]
        out_r, out_n = [], []
        while len(r):
            p, lo, hi, d = receiver_xy[r], tree["lo"][n], tree["hi"][n], tree["diameter"][n]
            span = tree_span(p, lo, hi, d).amax(1)
            bound = theta if not wake else torch.where(tree_wake_side(p, lo, hi, d), theta, wake * theta)
            read = (tree["left"][n] < 0) | (span < bound)
            out_r.append(r[read])
            out_n.append(n[read])
            r, n = r[~read], n[~read]
            r, n = torch.cat([r, r]), torch.cat([tree["left"][n], tree["right"][n]])
        return torch.cat(out_r), torch.cat(out_n)


def tree_order(tree: dict) -> dict:
    """Per node of `turbine_tree`: ``depth`` (0 at a farm's root), ``path`` (its left / right choices with the deepest
    the most significant bit) and ``farm`` (the index of its root), the keys of `tree_pairs`' output order (cached in
    *tree*)."""
    if "path" not in tree:
        n_nodes, device = len(tree["count"]), tree["left"].device
        depth = torch.zeros(n_nodes, dtype=torch.long, device=device)
        path = torch.zeros(n_nodes, dtype=torch.long, device=device)
        farm = torch.zeros(n_nodes, dtype=torch.long, device=device)
        farm[tree["root"]] = torch.arange(len(tree["root"]), device=device)
        level = tree["root"]
        while len(level):
            level = level[tree["left"][level] >= 0]
            for side, child in ((0, tree["left"][level]), (1, tree["right"][level])):
                depth[child] = depth[level] + 1
                path[child] = path[level] + side * 2 ** depth[level]
                farm[child] = farm[level]
            level = torch.cat([tree["left"][level], tree["right"][level]])
        tree.update(depth=depth, path=path, farm=farm)
    return tree


def tree_pairs_dual(receiver_xy: torch.Tensor, receiver_sample: torch.Tensor, tree: dict, theta: float,
                    wake: float = 0.0, ordered: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """`tree_pairs` as a dual tree walk (``tree_dual``): the receivers' own k-d tree per sample (`turbine_tree` on
    their xy) walked against the turbines' tree. A pair (point box, turbine node) is decided for the whole point box
    when the opening test has the same outcome for every point in it: the span along an axis, asinh((p - lo) / D) -
    asinh((p - hi) / D), is largest at the node's middle and falls away from it on both sides, so over the box's x
    range its largest value is at the middle clamped into the range and its smallest at an end (the same in y, and the
    test is the larger of the two). Read for all if the largest is below the bound (theta, the smallest bound with
    *wake*) by `TREE_DUAL_MARGIN`, opened for all if the smallest of the larger spans is above the largest bound by
    it, otherwise the point box is split, down to single points, which take `tree_pairs`' own test. Returns the same
    pairs as `tree_pairs` in its order (sorted by `tree_order`'s keys), so whatever reads them gives the same result;
    *ordered* False (scripts/tree_dual.py's timing only) leaves them unsorted, the same set."""
    with torch.no_grad():
        device = receiver_xy.device
        points = turbine_tree({"turbine_xy": receiver_xy, "turbine_group": receiver_sample,
                               "turbine_sample": receiver_sample, "diameter": torch.ones_like(receiver_xy[:, 0]),
                               "hub": torch.zeros_like(receiver_xy[:, 0])})
        count_p = points["count"].long()
        first = torch.cumsum(count_p, 0) - count_p  # each point node's members: points["member"][first:first + count]
        b, farm = torch.nonzero(points["root_sample"][:, None] == tree["root_sample"][None, :], as_tuple=True)
        b, n = points["root"][b], tree["root"][farm]
        low, high = theta, max(theta, wake * theta) if wake else theta
        out_b, out_n = [], []
        while len(b):
            plo, phi = points["lo"][b], points["hi"][b]
            lo, hi, d = tree["lo"][n], tree["hi"][n], tree["diameter"][n]
            leaf = tree["left"][n] < 0
            single = count_p[b] == 1
            span = tree_span(plo, lo, hi, d)  # a single point's own spans (plo is the point)
            if wake:
                exact = span.amax(1) < torch.where(tree_wake_side(plo, lo, hi, d), theta, wake * theta)
            else:
                exact = span.amax(1) < theta
            largest = tree_span(torch.minimum(torch.maximum((lo + hi) / 2, plo), phi), lo, hi, d).amax(1)
            smallest = torch.minimum(span, tree_span(phi, lo, hi, d)).amax(1)
            read = leaf | torch.where(single, exact, largest < low - TREE_DUAL_MARGIN)
            opened = ~read & (single | (smallest >= high + TREE_DUAL_MARGIN))
            split = ~read & ~opened
            out_b.append(b[read])
            out_n.append(n[read])
            nb, nn = b[opened], n[opened]
            sb, sn = b[split], n[split]
            b = torch.cat([nb, nb, points["left"][sb], points["right"][sb]])
            n = torch.cat([tree["left"][nn], tree["right"][nn], sn, sn])
        b, n = torch.cat(out_b), torch.cat(out_n)
        size = count_p[b]
        pair = torch.repeat_interleave(torch.arange(len(b), device=device), size)
        offset = torch.arange(len(pair), device=device) - (torch.cumsum(size, 0) - size)[pair]
        r, n = points["member"][first[b][pair] + offset], n[pair]
        if not ordered:
            return r, n
        order = tree_order(tree)
        key = torch.argsort(r * len(tree["root"]) + order["farm"][n], stable=True)
        r, n = r[key], n[key]
        key = torch.argsort(order["depth"][n] * (1 << 40) + order["path"][n], stable=True)
        return r[key], n[key]


def tree_pool(rows: torch.Tensor, tree: dict) -> torch.Tensor:
    """``tree_theta``: ``(N, F)`` each node of `turbine_tree` the mean of its turbines' *rows* ``(T, F)`` (summed in fp32;
    a single turbine's row exactly)."""
    total = torch.zeros(len(tree["count"]), rows.shape[-1], device=rows.device, dtype=torch.float32).index_add_(
        0, tree["node"], rows[tree["member"]].float())
    return (total / tree["count"][:, None].float()).to(rows.dtype)


def drop_own_pairs(r: torch.Tensor, s: torch.Tensor, own: torch.Tensor,
                   tree: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """`decode`'s *own*: the pairs ``(r, s)`` without each receiver's own turbine (*own* ``(P,)``, a turbine index or
    -1 for none). With *tree* (`turbine_tree`; *s* its nodes) the own turbine must be read as its own single-turbine
    node, as it is at the hub of a turbine (any group around it spans more than theta from there): a receiver whose own
    turbine sits inside a group read whole raises, since that group cannot leave it out."""
    if tree is None:
        target = own[r]
    else:
        single = tree["count"][tree["node"]] == 1  # each turbine's single-turbine node
        leaf = torch.full((len(tree["member"]),), -1, device=s.device, dtype=s.dtype)
        leaf[tree["member"][single]] = tree["node"][single]
        mine = own[r]
        target = torch.where(mine >= 0, leaf[mine.clamp_min(0)], -1)
    hit = s == target
    if tree is not None:
        found = torch.bincount(r[hit], minlength=len(own))
        if bool(((own >= 0) & (found != 1)).any()):
            raise ValueError("decode own: a receiver's own turbine lies inside a group the tree reads whole, so its pair "
                             "cannot be left out (only at the hubs, theta below the group's span)")
    return r[~hit], s[~hit]


def delaunay(xy: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
    """Both directions of every Delaunay edge within each sample's turbines ``(2, E)``
    (GPSencoder's graph; scipy on the CPU)."""
    import numpy as np
    from scipy.spatial import Delaunay, QhullError

    points, owner = xy.detach().cpu().numpy(), sample.cpu().numpy()
    edges = []
    for s in np.unique(owner):
        index = np.flatnonzero(owner == s)
        if len(index) < 2:
            local = np.zeros((0, 2), int)
        else:
            try:
                tri = Delaunay(points[index]).simplices
                local = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])
            except QhullError:  # 2 turbines or all on one line: no triangle exists, the graph is the chain along it
                centred = points[index] - points[index].mean(axis=0)
                axis = np.linalg.svd(centred, full_matrices=False)[2][0]
                along = np.argsort(centred @ axis)
                local = np.column_stack([along[:-1], along[1:]])
            local = np.unique(np.concatenate([local, local[:, ::-1]]), axis=0)
        edges.append(index[local])
    return torch.as_tensor(np.concatenate(edges).T, device=xy.device, dtype=torch.long)


class GPSLayer(nn.Module):
    """GraphGPS's layer as in GPSencoder (`gpsencoder.model.gps.GPSLayer`, without dropout
    and FiLM, whose flow input is in the state here): GATv2 attention along the Delaunay
    edges with edge features, global multi-head attention, both projected and added, then a
    feed-forward; post-norm."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.source, self.target = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.edge = nn.Linear(dim, dim, bias=False)
        self.attend = nn.Parameter(torch.randn(heads, dim // heads) / math.sqrt(dim // heads))
        self.global_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.proj = nn.Linear(2 * dim, dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ffn = mlp([dim, 2 * dim, dim])

    def forward(self, x: torch.Tensor, edges: torch.Tensor, edge_attr: torch.Tensor, dense_of, back) -> torch.Tensor:
        j, i = edges  # message from j to i
        h, d = self.heads, x.shape[-1] // self.heads
        message = self.source(x)[j].view(-1, h, d)
        score = (nn.functional.leaky_relu(message + (self.target(x)[i] + self.edge(edge_attr)).view(-1, h, d), 0.2)
                 * self.attend).sum(-1)  # (E, heads)
        peak = torch.full((len(x), h), torch.finfo(x.dtype).min, device=x.device, dtype=x.dtype).scatter_reduce(
            0, i[:, None].expand(-1, h), score, "amax", include_self=True)
        weight = torch.exp(score - peak[i])
        total = torch.zeros(len(x), h, device=x.device, dtype=x.dtype).index_add_(0, i, weight)
        local = torch.zeros(len(x), h, d, device=x.device, dtype=x.dtype).index_add_(
            0, i, message * (weight / total[i].clamp_min(1e-30))[..., None]).reshape(len(x), -1)
        dense, mask = dense_of(x)
        global_ = back(self.global_attn(dense, dense, dense, key_padding_mask=~mask, need_weights=False)[0])
        x = self.norm1(x + self.proj(torch.cat([local, global_], dim=-1)))
        return self.norm2(x + self.ffn(x))


class RelativeAttentionLayer(nn.Module):
    """A pre-norm transformer layer over all turbines of each scene with relative positions only:
    multi-head attention of receiver i over every turbine j of its scene (itself included) with
    score q_i . k_j / sqrt(d) + b_h(i, j) and value v_j + u(i, j), where (b, u) is a small MLP of
    the pair features of i relative to j (`WakeField3D._relative_attention`, the inputs the pair
    network has); then a feed-forward; residual connections around both. No absolute positions.

    Computed per scene in blocks of receivers against all the scene's turbines (dense matrix
    products and an exact softmax, at most `PAIR_CHUNK` pairs a block), each block recomputed in
    the backward pass: memory grows with the turbines, not with the pairs. (A first version over a
    flat pair list with gathers, scatters and an online softmax gave the same outputs, but its
    index backward passes made an epoch over twice the cone's on the V100s, 26 Oct.)"""

    def __init__(self, state: int, pair_features: int, hidden: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(state), nn.LayerNorm(state)
        self.qkv = nn.Linear(state, 3 * state)
        self.relative = mlp([pair_features, hidden, heads + state])  # score bias per head, value term
        self.out = nn.Linear(state, state)
        self.ffn = mlp([state, 4 * state, state])

    def _block(self, q, k, v, a: int, b: int, lo: int, hi: int, pair_features):
        """Receivers a:b (their *q*) over the scene's turbines lo:hi (*k*, *v*)."""
        m, n, h = b - a, hi - lo, self.heads
        d = q.shape[-1] // h
        relative = self.relative(pair_features(a, b, lo, hi)).view(m, n, h + h * d)  # inside the checkpoint
        score = torch.einsum("mhd,nhd->mnh", q.view(m, h, d), k.view(n, h, d)) / math.sqrt(d) + relative[..., :h]
        weight = torch.softmax(score, dim=1)  # over the scene's turbines, the receiver itself included
        out = torch.einsum("mnh,nhd->mhd", weight, v.view(n, h, d)) + torch.einsum(
            "mnh,mnhd->mhd", weight, relative[..., h:].reshape(m, n, h, d))
        return out.reshape(m, h * d)

    def forward(self, x: torch.Tensor, scenes: list[tuple[int, int]], pair_features) -> torch.Tensor:
        """*x* ``(T, state)``, each scene's turbines contiguous: *scenes* their (first, end) rows;
        *pair_features* (a, b, lo, hi) -> the features of receivers a:b relative to sources lo:hi,
        ``((b - a) (hi - lo), features)``, receiver-major."""
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        out = []
        for lo, hi in scenes:
            step = max(1, PAIR_CHUNK // (hi - lo))
            for a in range(lo, hi, step):
                b = min(a + step, hi)
                args = (q[a:b], k[lo:hi], v[lo:hi], a, b, lo, hi, pair_features)
                if torch.is_grad_enabled() and CHECKPOINT:
                    out.append(torch.utils.checkpoint.checkpoint(self._block, *args, use_reentrant=False))
                else:
                    out.append(self._block(*args))
        x = x + self.out(torch.cat(out))
        return x + self.ffn(self.norm2(x))


class CurveRows(nn.Module):
    """The C_T tables' row encoder of ``curves="lookup"`` and ``"settf"`` (`rows`): each row
    (u / CURVE_SPEED_SCALE, C_T and Fourier features of u) embedded, then one pre-norm Set-Transformer
    layer (multi-head self-attention of each row over the valid rows of the same table, a
    feed-forward; residuals), once per forward. *self_attention* False (``lookup_self=False``): the
    layer without its attention, each row encoded alone."""

    def __init__(self, ratio: bool = False, self_attention: bool = True, heads: int = CURVE_HEADS):
        super().__init__()
        self.ratio = ratio  # rows also with u / U_hub and its Fourier features (28 Oct)
        self.embed = nn.Linear((3 + 2 * 2 * CURVE_LEVELS) if ratio else (2 + 2 * CURVE_LEVELS), CURVE_HIDDEN)
        self.norm1 = nn.LayerNorm(CURVE_HIDDEN) if self_attention else None
        self.norm2 = nn.LayerNorm(CURVE_HIDDEN)
        self.attention = nn.MultiheadAttention(CURVE_HIDDEN, heads, batch_first=True) if self_attention else None
        self.ffn = mlp([CURVE_HIDDEN, CURVE_FFN, CURVE_HIDDEN])
        self.norm_rows = nn.LayerNorm(CURVE_HIDDEN)

    def rows(self, ws: torch.Tensor, ct: torch.Tensor, count: torch.Tensor,
             u_hub: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """The row encodings ``(C, K, CURVE_HIDDEN)`` of the tables *ws*, *ct* ``(C, K)`` and their
        padding ``(C, K)`` (True beyond each table's *count* rows); with ``ratio`` also from
        u / *u_hub* ``(C,)`` (the free hub speed of each table's sample)."""
        padding = torch.arange(ws.shape[1], device=ws.device)[None, :] >= count[:, None]
        speed = ws / CURVE_SPEED_SCALE
        if self.ratio:
            speeds = torch.stack([speed, ws / u_hub[:, None] / CURVE_RATIO_SCALE], dim=-1)
        else:
            speeds = speed[..., None]
        x = self.embed(torch.cat([speeds, ct[..., None], fourier(speeds, CURVE_LEVELS)], dim=-1))
        if self.attention is not None:
            h = self.norm1(x)
            x = x + self.attention(h, h, h, key_padding_mask=padding, need_weights=False)[0]
        x = x + self.ffn(self.norm2(x))
        return self.norm_rows(x), padding


class CurveLookup(CurveRows):
    """``curves="lookup"``: each turbine reads its own C_T table from its current state, as PyWake
    reads C_T at its current estimate of the waked speed. `rows`: the `CurveRows` encodings. The
    lookup (`forward`): multi-head attention from each turbine's normalised state over its table's
    row encodings only (keys and values linear in them, the padding masked), through an MLP and
    added to the state. *window* (``lookup_window``, Luong et al. 2015's local-p attention): per head, from the
    normalised state, a centre r_hat = 1 + 0.5 tanh(.) (speed over the free hub speed, 1 at initialisation)
    and a width s = softplus(.) (`WINDOW_WIDTH` at initialisation) of a Gaussian window on the rows' u / U_hub:
    the score of row k gets -(u_k / U_hub - r_hat)^2 / (2 s^2), the padding still masked. `window_reads`: the
    reads' (r_hat, s) ``(T, heads)`` of the current forward (detached; the scoring's diagnostics)."""

    def __init__(self, state: int, ratio: bool = False, self_attention: bool = True, window: bool = False,
                 heads: int = CURVE_HEADS, state_values: bool = False):
        super().__init__(ratio, self_attention, heads)
        self.heads = heads
        self.norm_state = nn.LayerNorm(state)
        self.lookup = nn.MultiheadAttention(state, heads, kdim=CURVE_HIDDEN, vdim=CURVE_HIDDEN, batch_first=True)
        self.out = mlp([state, CURVE_LOOKUP_HIDDEN, state])
        self.window = nn.Linear(state, 2 * heads) if window else None  # built last
        if window:
            with torch.no_grad():
                self.window.weight.zero_()
                self.window.bias[:heads] = 0.0
                self.window.bias[heads:] = math.log(math.expm1(WINDOW_WIDTH))  # softplus^-1
        self.window_reads: list[tuple[torch.Tensor, torch.Tensor]] = []
        # state_values (``lookup_values="state"``, 29 Oct): each row's value conditioned on the reading turbine's
        # state, phi(row, state) as `CurveConditional`'s, under the lookup's own attention weights (built last).
        self.value_condition = nn.Linear(state, CURVE_HIDDEN, bias=False) if state_values else None
        self.value_phi = nn.Linear(CURVE_HIDDEN, CURVE_HIDDEN) if state_values else None

    def _state_values(self, state: torch.Tensor, rows: torch.Tensor, padding: torch.Tensor,
                      table: torch.Tensor) -> torch.Tensor:
        """The read with state-conditioned values: the lookup's query and keys (its own projections), values
        `value_phi` (GELU (row + `value_condition` (normalised state))) through its value projection."""
        a, h = self.lookup, self.heads
        normed = self.norm_state(state)
        e = normed.shape[-1]
        d = e // h
        bq, bk, bv = a.in_proj_bias.split(e)
        if a._qkv_same_embed_dim:  # CURVE_HIDDEN == state: one packed projection
            wq, wk, wv = a.in_proj_weight.split(e)
        else:
            wq, wk, wv = a.q_proj_weight, a.k_proj_weight, a.v_proj_weight
        q = nn.functional.linear(normed, wq, bq).view(-1, h, d)  # (T, h, d)
        k = nn.functional.linear(rows, wk, bk)[table].view(len(table), rows.shape[1], h, d)
        cond = self.value_phi(nn.functional.gelu(rows[table] + self.value_condition(normed)[:, None]))
        v = nn.functional.linear(cond, wv, bv).view(len(table), rows.shape[1], h, d)
        score = torch.einsum("thd,tkhd->tkh", q, k) / math.sqrt(d)
        weight = torch.softmax(score.masked_fill(padding[table][..., None], float("-inf")), dim=1)
        read = a.out_proj(torch.einsum("tkh,tkhd->thd", weight, v).reshape(len(table), e))
        return state + self.out(read)

    def forward(self, state: torch.Tensor, rows: torch.Tensor, padding: torch.Tensor, table: torch.Tensor,
                slot: torch.Tensor, width: int, ratio: torch.Tensor | None = None) -> torch.Tensor:
        """*state* ``(T, state)`` after reading the tables: turbine t sits at (*table* [t], *slot* [t])
        of a ``(C, width)`` query grid, so each table's turbines attend over its rows only. *ratio*: the rows'
        u / U_hub ``(C, K)`` (the window's)."""
        if self.value_phi is not None:
            if torch.is_grad_enabled() and CHECKPOINT:
                return torch.utils.checkpoint.checkpoint(self._state_values, state, rows, padding, table,
                                                         use_reentrant=False)
            return self._state_values(state, rows, padding, table)
        normed = self.norm_state(state)
        query = torch.zeros(rows.shape[0], width, state.shape[-1], device=state.device, dtype=state.dtype)
        query = query.index_put((table, slot), normed)
        if self.window is None:
            read = self.lookup(query, rows, rows, key_padding_mask=padding, need_weights=False)[0]
            return state + self.out(read[table, slot])
        centre, spread = self.window(normed).split(self.heads, dim=-1)
        centre, spread = 1.0 + 0.5 * torch.tanh(centre), nn.functional.softplus(spread)  # (T, heads)
        self.window_reads.append((centre.detach(), spread.detach()))
        grid = torch.ones(rows.shape[0], width, 2, self.heads, device=state.device, dtype=state.dtype)
        grid = grid.index_put((table, slot), torch.stack([centre, spread], dim=1))  # empty slots: r_hat = s = 1
        r_hat, s = grid[:, :, 0, :, None], grid[:, :, 1, :, None]  # (C, width, heads, 1)
        bias = -(ratio[:, None, None, :] - r_hat) ** 2 / (2.0 * s * s)  # (C, width, heads, K)
        bias = bias.masked_fill(padding[:, None, None, :], float("-inf"))
        mask = bias.transpose(1, 2).reshape(-1, width, rows.shape[1])  # (C heads, width, K), as MultiheadAttention's
        read = self.lookup(query, rows, rows, attn_mask=mask, need_weights=False)[0]
        return state + self.out(read[table, slot])


class CurvePool(CurveRows):
    """``curves="settf"`` (a Set Transformer read once): the `CurveRows` encodings pooled by
    multi-head attention with one learned query (PMA, Lee et al. 2019; CURVE_HEADS heads, the
    padding masked) to CURVE_HIDDEN numbers per table, then an MLP to CURVE_SUMMARY (`forward`)."""

    def __init__(self):
        super().__init__()
        self.query = nn.Parameter(torch.empty(1, 1, CURVE_HIDDEN))
        nn.init.xavier_uniform_(self.query)
        self.pool = nn.MultiheadAttention(CURVE_HIDDEN, CURVE_HEADS, batch_first=True)
        self.out = mlp([CURVE_HIDDEN, CURVE_HIDDEN, CURVE_SUMMARY])

    def forward(self, ws: torch.Tensor, ct: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        """``(C, CURVE_SUMMARY)`` for the tables *ws*, *ct* ``(C, K)`` of *count* rows each."""
        rows, padding = self.rows(ws, ct, count)
        pooled = self.pool(self.query.expand(len(rows), -1, -1), rows, rows, key_padding_mask=padding,
                           need_weights=False)[0]
        return self.out(pooled[:, 0])


class CurveConditional(nn.Module):
    """``curve_conditional`` (with ``curves="set"``): a conditional Deep Set, read as the lookup reads.
    phi(row, state) = Linear(GELU(`embed` (row) + `condition` (normalised state))), the row's part computed
    once per forward (`reader`), the mean and the max of phi over the turbine's own table's valid rows,
    through an MLP (`CURVE_LOOKUP_HIDDEN` wide) added to the state. With `CHECKPOINT` each read is
    recomputed in the backward pass (the turbines x rows x *hidden* activations are not kept)."""

    def __init__(self, state: int, row_inputs: int, hidden: int):
        super().__init__()
        self.embed = nn.Linear(row_inputs, hidden)
        self.norm_state = nn.LayerNorm(state)
        self.condition = nn.Linear(state, hidden, bias=False)
        self.phi = nn.Linear(hidden, hidden)
        self.out = mlp([2 * hidden, CURVE_LOOKUP_HIDDEN, state])

    def _read(self, state: torch.Tensor, rows: torch.Tensor, valid: torch.Tensor, count: torch.Tensor,
              table: torch.Tensor) -> torch.Tensor:
        h = self.phi(nn.functional.gelu(rows[table] + self.condition(self.norm_state(state))[:, None]))  # (T, K, H)
        v = valid[table]
        peak = h.masked_fill(~v, float("-inf")).amax(1)
        mean = (h * v).sum(1) / count[table][:, None].to(h.dtype)
        return state + self.out(torch.cat([mean, peak], dim=-1))

    def reader(self, features: torch.Tensor, valid: torch.Tensor, count: torch.Tensor, table: torch.Tensor):
        """state -> state, each turbine's read of its table (*table* ``(T,)``) from the row features
        ``(C, K, F)`` and their validity ``(C, K, 1)`` (rows beyond the longest table dropped)."""
        width = int(count.max())
        rows, valid = self.embed(features[:, :width]), valid[:, :width]

        def read(state: torch.Tensor) -> torch.Tensor:
            if torch.is_grad_enabled() and CHECKPOINT:
                return torch.utils.checkpoint.checkpoint(self._read, state, rows, valid, count, table,
                                                         use_reentrant=False)
            return self._read(state, rows, valid, count, table)
        return read


def pchip_slopes(ws: torch.Tensor, ct: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """``(C, K)``: the derivatives at the knots of scipy's PchipInterpolator (PyWake's method='pchip') of the
    tables *ws*, *ct* ``(C, K)`` of *count* ``(C,)`` strictly increasing knots each (0 beyond): the weighted
    harmonic mean of the neighbouring secants inside (0 where they differ in sign or one is 0), scipy's
    three-point `_edge_case` at both ends, the one secant with two knots, 0 with one."""
    k = ws.shape[1]
    at = torch.arange(k, device=ws.device)[None, :]
    h = ws[:, 1:] - ws[:, :-1]
    inside = at[:, :-1] < (count - 1)[:, None]  # valid intervals
    h_safe = torch.where(inside, h, torch.ones_like(h))
    m = torch.where(inside, (ct[:, 1:] - ct[:, :-1]) / h_safe, torch.zeros_like(h))
    d = torch.zeros_like(ws)
    if k > 2:  # interior knots 1 .. count - 2
        h0, h1, m0, m1 = h_safe[:, :-1], h_safe[:, 1:], m[:, :-1], m[:, 1:]
        w1, w2 = 2 * h1 + h0, h1 + 2 * h0
        flat = (torch.sign(m1) != torch.sign(m0)) | (m1 == 0) | (m0 == 0)
        mean = (w1 / torch.where(flat, torch.ones_like(m0), m0) + w2 / torch.where(flat, torch.ones_like(m1), m1)) \
            / (w1 + w2)
        interior = torch.where(flat, torch.zeros_like(m0), 1.0 / mean)
        d[:, 1:-1] = torch.where(at[:, 1:-1] < (count - 1)[:, None], interior, torch.zeros_like(interior))

    def edge(h0, h1, m0, m1):
        e = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        e = torch.where(torch.sign(e) != torch.sign(m0), torch.zeros_like(e), e)
        return torch.where((torch.sign(m0) != torch.sign(m1)) & (e.abs() > 3 * m0.abs()), 3 * m0, e)

    rows = torch.arange(len(ws), device=ws.device)
    last = (count - 2).clamp(min=0)  # the last interval
    before = (count - 3).clamp(min=0)
    three = count >= 3
    first = torch.where(three, edge(h_safe[:, 0], h_safe[:, min(1, k - 2)], m[:, 0], m[:, min(1, k - 2)]), m[:, 0])
    end = torch.where(three, edge(h_safe[rows, last], h_safe[rows, before], m[rows, last], m[rows, before]),
                      m[rows, last])
    d[:, 0] = torch.where(count >= 2, first, torch.zeros_like(first))
    d[rows, count - 1] = torch.where(count >= 2, end, torch.zeros_like(end))
    return d


def table_interp(ws: torch.Tensor, ct: torch.Tensor, count: torch.Tensor, u: torch.Tensor, method: str,
                 slopes: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """C_T at speeds *u* ``(N, Q)`` from the tables *ws*, *ct* ``(N, K)`` of *count* ``(N,)`` increasing knots
    each (0 beyond), as PyWake's PowerCtTabular interpolates them, and the slope of the knot interval
    (secant, 1 / (m/s)) each speed falls in. *method* "linear": np.interp (the end values held outside the
    knots, slope 0 there); "pchip": the cubic Hermite pieces of scipy's PchipInterpolator with the knot
    derivatives *slopes* (`pchip_slopes`), extrapolated by the end pieces outside (slope: the end interval's).
    Differentiable in *u*. "pchip" is evaluated in float64 (its cubic pieces over knots as close as 2e-4 m/s
    lose up to 6e-4 of C_T in float32; float64: 2e-13 from PyWake), the result in *u*'s dtype."""
    if method == "pchip" and u.dtype != torch.float64:
        value, secant = table_interp(ws.double(), ct.double(), count, u.double(), method, slopes.double())
        return value.to(u.dtype), secant.to(u.dtype)
    valid = torch.arange(ws.shape[1], device=ws.device)[None, :] < count[:, None]
    knots = ws.masked_fill(~valid, float("inf"))
    below = torch.searchsorted(knots, u.contiguous(), right=True)  # knots <= u
    i = torch.minimum((below - 1).clamp(min=0), (count - 2).clamp(min=0)[:, None])  # the interval's first knot
    j = torch.minimum(i + 1, (count - 1)[:, None])
    x0, x1, y0, y1 = ws.gather(1, i), ws.gather(1, j), ct.gather(1, i), ct.gather(1, j)
    h = x1 - x0
    wide = h > 0
    h_safe = torch.where(wide, h, torch.ones_like(h))
    secant = torch.where(wide, (y1 - y0) / h_safe, torch.zeros_like(h))
    dx = u - x0
    if method == "linear":
        value = secant * dx + y0  # np.interp's form
        first, last = ws[:, :1], ws.gather(1, (count - 1)[:, None])
        value = torch.where(u < first, ct[:, :1], torch.where(u >= last, ct.gather(1, (count - 1)[:, None]), value))
        return value, torch.where((u < first) | (u >= last), torch.zeros_like(secant), secant)
    d0, d1 = slopes.gather(1, i), slopes.gather(1, j)
    t = (d0 + d1 - 2 * secant) / h_safe  # scipy CubicHermiteSpline's coefficients
    c3, c2 = t / h_safe, (secant - d0) / h_safe - t
    value = torch.where(wide, ((c3 * dx + c2) * dx + d0) * dx + y0, y0)
    return value, secant


def free_hub_ratio(hub: torch.Tensor, ti: torch.Tensor | None, hub_z0_ti: bool) -> torch.Tensor:
    """The log profile's free speed at height *hub* (m) over that at `REFERENCE_HEIGHT`, ln(hub / z0) / ln(100 / z0).
    Default (``hub_z0_ti`` False) z0 = `Z0`, the field data's fixed roughness. With ``hub_z0_ti`` (model setting, 30 Nov,
    RANS-AWF's inflow) z0 = 100 m exp(-1 / TI) per sample, *ti* the sample's ambient TI (``batch["ti"]``) for each
    entry of *hub* (tensors of one shape). Used by the model's free hub speed and by train.py's RANS speed label and
    rans_v4_scores.py, so labels and model agree."""
    if not hub_z0_ti:
        return torch.log(hub / Z0) / math.log(REFERENCE_HEIGHT / Z0)
    z0 = REFERENCE_HEIGHT * torch.exp(-1.0 / ti)
    return torch.log(hub / z0) / torch.log(REFERENCE_HEIGHT / z0)


def hub_speed(batch: dict, index: torch.Tensor, hub: torch.Tensor, hub_z0_ti: bool) -> torch.Tensor:
    """The free wind speed at *hub* (m) of the batch's samples *index* (the sample's ``ws`` at `REFERENCE_HEIGHT` times
    `free_hub_ratio`); off, the same expression as before the option, so bit-identical."""
    if not hub_z0_ti:
        return batch["ws"][index] * torch.log(hub / Z0) / math.log(REFERENCE_HEIGHT / Z0)
    return batch["ws"][index] * free_hub_ratio(hub, batch["ti"][index], True)


class CurveInterp(nn.Module):
    """``curves="interp"``: each turbine reads C_T from its own table by PyWake's interpolation
    (`table_interp`, *method*) at its speed estimate u = U_hub r, r = 2 sigmoid(`speed` (normalised state))
    (r = 1, the free hub speed, at initialisation: `speed`'s last layer starts at 0), and at u (1 -+
    *step*, default `INTERP_STEP`; 0: no neighbour reads); C_T(u), asinh of the interval's slope, the two neighbours
    (with *step*) and r through `out`, added to
    the state. `speed_ratio`: the last read's r (detached; the scoring's diagnostics). `reads`: None, or a list
    to which every read made with gradients appends its r (the trainer's WF_SPEED_LOSS and WF_FIXPOINT_WEIGHT set and
    clear it; the reads ``round_grad_last`` makes without gradients are left out, the others are all of them)."""

    def __init__(self, state: int, method: str, step: float = INTERP_STEP, hub_z0_ti: bool = False):
        super().__init__()
        self.method, self.step, self.hub_z0_ti = method, step, hub_z0_ti
        self.norm_state = nn.LayerNorm(state)
        self.speed = mlp([state, CURVE_LOOKUP_HIDDEN, 1])
        with torch.no_grad():
            self.speed[-1].weight.zero_()
            self.speed[-1].bias.zero_()
        self.out = mlp([INTERP_FEATURES if step else INTERP_FEATURES - 2, CURVE_LOOKUP_HIDDEN, state])
        self.speed_ratio: torch.Tensor | None = None
        self.thrust: torch.Tensor | None = None  # the last read's C_T(u) (with its gradient; model ``trunk_condition``)
        self.reads: list | None = None

    def reader(self, batch: dict, ratio: torch.Tensor | None = None):
        """state -> state for the batch's turbines (tables gathered and, for pchip, knot slopes computed once). *ratio*
        (``oracle_state``): r given per turbine (PyWake's), the speed head not used and nothing appended to `reads`."""
        width = int(batch["curve_count"].max())
        ws, ct, count = batch["curve_ws"][:, :width], batch["curve_ct"][:, :width], batch["curve_count"]
        slopes = pchip_slopes(ws.double(), ct.double(), count) if self.method == "pchip" else None  # float64
        table = batch["turbine_curve"]
        ws, ct, count = ws[table], ct[table], count[table]
        slopes = slopes[table] if slopes is not None else None
        u_hub = hub_speed(batch, batch["turbine_sample"], batch["hub"], self.hub_z0_ti)
        steps = torch.tensor([1.0, 1.0 - self.step, 1.0 + self.step] if self.step else [1.0], device=ws.device,
                             dtype=ws.dtype)

        def read(state: torch.Tensor) -> torch.Tensor:
            r = 2.0 * torch.sigmoid(self.speed(self.norm_state(state))[:, 0]) if ratio is None else ratio
            self.speed_ratio = r.detach()
            if self.reads is not None and ratio is None and torch.is_grad_enabled():
                self.reads.append(r)
            value, slope = table_interp(ws, ct, count, (u_hub * r)[:, None] * steps, self.method, slopes)
            self.thrust = value[:, 0]
            neighbours = [value[:, 1], value[:, 2]] if self.step else []
            features = torch.stack([value[:, 0], torch.asinh(slope[:, 0]), *neighbours, r], dim=-1)
            return state + self.out(features)
        return read


class FactoredScorer(nn.Module):
    """``factored``: the cheap attention logit of a pair (receiver i, source j),
    l_ij = q_i . k_j / sqrt(FACTORED_RANK) + g(`factored_geometry`_ij) - FACTORED_DISTANCE_PRIOR asinh(distance_ij),
    q = `query` of the receivers' features, k = `key` of the sources' (the encoder: both turbines' states; the
    decoder's points could bring their own), g the small MLP `bias`. The geometric part is the same in every round,
    so `candidate_geometric` scores all candidates once per forward and `candidate_logits` adds a round's queries and
    keys, both without gradients and in blocks of `SCORE_CHUNK` (the selection); the kept pairs' logits are computed
    again with their gradients in the message blocks (`geometric`, `pair_logit`)."""

    def __init__(self, receiver_features: int, source_features: int, levels: int = FACTORED_LEVELS):
        super().__init__()
        self.levels = levels
        self.query = nn.Linear(receiver_features, FACTORED_RANK)
        self.key = nn.Linear(source_features, FACTORED_RANK)
        self.bias = mlp([FACTORED_GEOMETRY + 2 * 3 * levels, FACTORED_HIDDEN, FACTORED_HIDDEN, 1])
        with torch.no_grad():
            self.bias[-1].weight.mul_(FACTORED_INIT)
            self.bias[-1].bias.zero_()

    def geometric(self, receiver: torch.Tensor, source_xy: torch.Tensor, diameter: torch.Tensor,
                  hub: torch.Tensor) -> torch.Tensor:
        """``(N,)`` g plus the distance prior of pairs given per pair (receiver ``(N, 3)``, the source's xy, diameter,
        hub)."""
        features = factored_geometry(receiver, source_xy, diameter, hub, self.levels)
        return self.bias(features).squeeze(-1) - FACTORED_DISTANCE_PRIOR * features[:, FACTORED_GEOMETRY - 1]

    @staticmethod
    def pair_logit(q: torch.Tensor, k: torch.Tensor, r: torch.Tensor, s: torch.Tensor,
                   geometric: torch.Tensor) -> torch.Tensor:
        return (q[r] * k[s]).sum(-1) / math.sqrt(FACTORED_RANK) + geometric

    @torch.no_grad()
    def candidate_geometric(self, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, source_xy: torch.Tensor,
                            diameter: torch.Tensor, hub: torch.Tensor) -> torch.Tensor:
        out = torch.empty(len(r), device=receiver.device, dtype=receiver.dtype)
        for a in range(0, len(r), SCORE_CHUNK):
            rb, sb = r[a:a + SCORE_CHUNK], s[a:a + SCORE_CHUNK]
            out[a:a + SCORE_CHUNK] = self.geometric(receiver[rb], source_xy[sb], diameter[sb], hub[sb])
        return out

    @torch.no_grad()
    def candidate_logits(self, q: torch.Tensor, k: torch.Tensor, r: torch.Tensor, s: torch.Tensor,
                         geometric: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(geometric)
        for a in range(0, len(r), SCORE_CHUNK):
            out[a:a + SCORE_CHUNK] = self.pair_logit(q, k, r[a:a + SCORE_CHUNK], s[a:a + SCORE_CHUNK],
                                                     geometric[a:a + SCORE_CHUNK])
        return out


class WakeField3D(nn.Module):
    def __init__(self, type_columns: int = 8, dim: int = 128, state: int = 64, rounds: int = 2,
                 aggregation: str = "sum", reach: str = "cone", positions: str = "relative",
                 encoder: str = "rounds", pair_fourier: int = 0, soft_cone: float = 0.0,
                 rotor_step: bool = False, upstream_d: float = UPSTREAM_D, lateral_d: float = LATERAL_D,
                 encoder_upstream_d: float = UPSTREAM_D, encoder_lateral_d: float = LATERAL_D,
                 geometry: str = "engineered", pair_hash: int = 0, curves: str = "", curve_ratio: bool = True,
                 curve_pool: str = "mean_max", lookup_ratio: bool = False, pair_tiers: bool = False,
                 curve_summary_size: int = CURVE_SUMMARY, curve_hidden: int = CURVE_HIDDEN,
                 curve_every_round: bool = False, curve_conditional: bool = False, lookup_self: bool = True,
                 lookup_once: bool = False, curve_interp: str = CURVE_INTERP, ratio_step: float = RATIO_GRID_STEP,
                 lookup_window: bool = False, curve_heads: int = CURVE_HEADS, lookup_values: str = "row",
                 learned_cone: dict | None = None, factored: dict | None = None, round_damping: float = 1.0,
                 encoder_gate: str = "", oracle_state: bool = False, decoder_pair: bool = False,
                 decoder_select: dict | None = None, decoder_form: str = "", decoder_rank: int = DECODER_RANK,
                 trunk_hidden: int = TRUNK_HIDDEN, trunk_fourier: int = TRUNK_FOURIER, point_region: dict | None = None,
                 encoder_form: str = "", trunk_stretch: bool = False, trunk_condition: str = "",
                 branch_bound: float = 0.0, source_norm: bool = False, score_form: str = "", trunk_film: bool = False,
                 decoder_gate: dict | None = None, decoder_region: dict | None = None, decoder_film: int = 0,
                 decoder_width: int = 0, interp_step: float = INTERP_STEP, round_upstream: float = 0.0,
                 encoder_round_upstream: float = 0.0, round_fade: float = 0.0, no_pair_offset: bool = False,
                 sources: int = 0, fast_decoder: dict | None = None, farm_tokens: bool = False,
                 hybrid_gauss: dict | None = None, tree_theta: float = 0.0, tree_wake: float = 0.0,
                 fast_tree: float = 0.0, hub_z0_ti: bool = False, tree_dual: bool = False):
        super().__init__()
        # hub_z0_ti (30 Nov, RANS-AWF's inflow; default False: z0 = Z0): every free hub speed of the log profile
        # (`free_hub_ratio`, `hub_speed`) with z0 = 100 m exp(-1 / TI) per sample. Parameter-free.
        self.hub_z0_ti = bool(hub_z0_ti)
        if curves not in ("", "set", "lookup", "settf", "interp", "ratio_grid"):
            raise ValueError(f"unknown option: curves={curves}")
        if no_pair_offset:
            raise ValueError("no_pair_offset (the output forced to 0 outside every cone, report/cone_fix.md's arm A, not "
                             "adopted) was removed on 30 Nov: this checkpoint (wf_conefix_A*/AB*) no longer loads")
        if (round_upstream or encoder_round_upstream) and (
                soft_cone <= 0 or reach != "cone" or encoder not in ("rounds", "rounds_global") or pair_tiers
                or learned_cone is not None or factored is not None or decoder_select is not None or decoder_form
                or encoder_form or decoder_gate is not None or decoder_region is not None or point_region is not None
                or not decoder_pair):
            raise ValueError("round_upstream and encoder_round_upstream need soft_cone > 0, "
                             "reach='cone', the cone rounds, decoder_pair and the plain cones (no pair_tiers, "
                             "learned_cone, factored, decoder_select, decoder_form, encoder_form, decoder_gate, "
                             "decoder_region or point_region)")
        if min(round_upstream, encoder_round_upstream, round_fade) < 0:
            raise ValueError("round_upstream and encoder_round_upstream are radii in D (0: the box), round_fade in D")
        if round_fade and not (round_upstream or encoder_round_upstream):
            raise ValueError("round_fade belongs to round_upstream or encoder_round_upstream")
        if farm_tokens and (soft_cone <= 0 or reach != "cone" or encoder not in ("rounds", "rounds_global")
                            or geometry != "relative" or pair_tiers or learned_cone is not None or factored is not None
                            or decoder_select is not None or decoder_form or decoder_gate is not None
                            or decoder_region is not None or point_region is not None or fast_decoder is not None
                            or not decoder_pair):
            raise ValueError("farm_tokens needs soft_cone > 0, reach='cone', the cone rounds, geometry='relative', "
                             "decoder_pair and the plain decoder (no pair_tiers, learned_cone, factored, decoder_select, "
                             "decoder_form, decoder_gate, decoder_region, point_region or fast_decoder)")
        if tree_theta and (tree_theta < 0 or soft_cone <= 0 or reach != "cone" or aggregation != "softmax"
                           or pair_tiers or learned_cone is not None or factored is not None
                           or decoder_select is not None or decoder_form or decoder_gate is not None
                           or decoder_region is not None or point_region is not None or fast_decoder is not None
                           or farm_tokens or hybrid_gauss is not None or not decoder_pair):
            raise ValueError("tree_theta > 0 needs soft_cone > 0, reach='cone', the softmax, decoder_pair and the plain "
                             "decoder (no pair_tiers, learned_cone, factored, decoder_select, decoder_form, decoder_gate, "
                             "decoder_region, point_region, fast_decoder, farm_tokens or hybrid_gauss)")
        # tree_wake (29 Nov, report/tree_attention.md Section 10; default 0: off): the opening bound tree_theta along the
        # wake lines and tree_wake x tree_theta elsewhere (`tree_pairs` *wake*)
        if tree_wake and (not tree_theta or tree_wake < 1.0):
            raise ValueError("tree_wake (at least 1) scales tree_theta's bound away from the wakes: needs tree_theta")
        if tree_dual and not (tree_theta or fast_tree):
            raise ValueError("tree_dual walks the decoder's tree for groups of points: needs tree_theta or fast_tree")
        # fast_tree (29 Nov, report/fast_model.md Addendum 11; default 0: off): the constants' comment
        gauss = fast_decoder is not None and fast_decoder.get("form") == "gauss" and not decoder_form \
            and not fast_decoder.get("combine") and not fast_decoder.get("extended") \
            and not fast_decoder.get("shape") and not fast_decoder.get("blockage") and not fast_decoder.get("merge")
        separable = decoder_form == "separable" and fast_decoder is None and hybrid_gauss is None \
            and not trunk_stretch and not trunk_condition
        if fast_tree and (fast_tree < 0 or tree_theta or soft_cone <= 0 or reach != "cone" or pair_tiers
                          or point_region is not None or decoder_region is not None or farm_tokens
                          or not (gauss or separable)):
            raise ValueError("fast_tree > 0 needs soft_cone > 0, reach='cone' and either decoder_form='separable' "
                             "(no hybrid_gauss, trunk_stretch or trunk_condition) or fast_decoder 'gauss' without "
                             "combine and extended; no tree_theta, pair_tiers, point_region, decoder_region or "
                             "farm_tokens")
        if curve_interp not in ("linear", "pchip"):
            raise ValueError(f"curve_interp is 'linear' or 'pchip', got {curve_interp!r}")
        if ratio_step != RATIO_GRID_STEP and curves != "ratio_grid":
            raise ValueError("ratio_step belongs to curves='ratio_grid'")
        if interp_step != INTERP_STEP and curves != "interp":
            raise ValueError("interp_step belongs to curves='interp'")
        if not curve_ratio and curves != "set":
            raise ValueError("curve_ratio=False belongs to curves='set'")
        # curve_pool (28 Oct): the set encoder's pooling over a table's rows, "mean_max" (every run so far)
        # or "max" (the max alone, independent of how densely the table samples its curve).
        if curve_pool not in ("mean_max", "max") or (curve_pool != "mean_max" and curves != "set"):
            raise ValueError(f"curve_pool={curve_pool} belongs to curves='set' (mean_max or max)")
        # lookup_ratio (28 Oct): the lookup's rows with u / U_hub and its Fourier features too (the default
        # lookup, every run so far, has (u, C_T) only).
        if lookup_ratio and curves != "lookup":
            raise ValueError("lookup_ratio belongs to curves='lookup'")
        if aggregation not in ("sum", "softmax", "sum_softmax") or reach not in ("cone", "all") or \
                positions not in ("relative", "absolute") or \
                encoder not in ("rounds", "transformer", "gps", "transformer_rel", "rounds_global") or \
                geometry not in ("engineered", "relative"):
            raise ValueError(f"unknown option: {aggregation}, {reach}, {positions}, {encoder}, {geometry}")
        if geometry == "relative" and rotor_step:
            raise ValueError("rotor_step belongs to the engineered geometry")
        # C_T encoder ablations (29 Oct, see the module's docstring).
        if (curve_summary_size != CURVE_SUMMARY or curve_hidden != CURVE_HIDDEN or curve_every_round
                or curve_conditional) and curves != "set":
            raise ValueError("curve_summary_size, curve_hidden, curve_every_round and curve_conditional belong to "
                             "curves='set'")
        if curve_conditional and (curve_every_round or curve_summary_size != CURVE_SUMMARY or curve_pool != "mean_max"):
            raise ValueError("curve_conditional has no summary (no curve_every_round, curve_summary_size, curve_pool)")
        if (not lookup_self or lookup_once) and curves != "lookup":
            raise ValueError("lookup_self=False and lookup_once belong to curves='lookup'")
        if lookup_window and not (curves == "lookup" and lookup_ratio):
            raise ValueError("lookup_window needs curves='lookup' and lookup_ratio (its window is on u / U_hub)")
        if curve_heads != CURVE_HEADS and curves != "lookup":
            raise ValueError("curve_heads belongs to curves='lookup' (its rows' self-attention and the lookup)")
        if lookup_values not in ("row", "state"):
            raise ValueError(f"lookup_values is 'row' or 'state', got {lookup_values!r}")
        if lookup_values == "state" and (curves != "lookup" or lookup_window):
            raise ValueError("lookup_values='state' belongs to curves='lookup' without the window")
        # pair_tiers (29 Oct, scheme c of the pair-speed note): near pairs plus farm tokens, see `tier_pairs`.
        if pair_tiers and (soft_cone <= 0 or geometry != "relative" or reach != "cone" or encoder != "rounds"
                           or positions != "relative" or pair_hash):
            raise ValueError("pair_tiers needs soft_cone > 0, geometry='relative', reach='cone', encoder='rounds', "
                             "relative positions and no pair_hash")
        if (encoder_upstream_d, encoder_lateral_d) != (UPSTREAM_D, LATERAL_D) and encoder not in ("rounds",
                                                                                                  "rounds_global"):
            raise ValueError("encoder_upstream_d and encoder_lateral_d belong to the cone rounds (encoder 'rounds' or "
                             "'rounds_global')")
        if learned_cone is not None:
            init = learned_cone["init"]
            if (soft_cone <= 0 or encoder not in ("rounds", "rounds_global") or pair_tiers
                    or (encoder_upstream_d, encoder_lateral_d) != (UPSTREAM_D, LATERAL_D)):
                raise ValueError("learned_cone needs soft_cone > 0, the cone rounds (encoder 'rounds' or "
                                 "'rounds_global'), no pair_tiers and no encoder_upstream_d / encoder_lateral_d")
            if set(init) - {"upstream", "lateral", "spread", "lateral_up", "fade"} or \
                    not {"upstream", "lateral", "spread"} <= set(init):
                raise ValueError(f"learned_cone init has upstream, lateral, spread (lateral_up, fade), got {init}")
        if factored is not None:
            if (encoder != "rounds" or aggregation != "softmax" or pair_tiers or learned_cone is not None
                    or not {"candidates", "max", "threshold", "topk"} <= set(factored) <= {"candidates", "max",
                                                                                          "threshold", "topk", "mass"}
                    or factored["candidates"] not in ("all", "cone") or factored["max"] not in ("kept", "none")):
                raise ValueError("factored needs encoder='rounds', aggregation='softmax', no pair_tiers or learned_cone, "
                                 f"and candidates 'all' / 'cone', max 'kept' / 'none', threshold, topk (mass); got "
                                 f"{factored}")
            if factored["candidates"] == "all" and (encoder_upstream_d, encoder_lateral_d) != (UPSTREAM_D, LATERAL_D):
                raise ValueError("factored candidates='all' has no encoder cone (encoder_upstream_d / encoder_lateral_d)")
        # encoder_gate (6 Nov, see the module's docstring): the factored candidates' gated sum instead of the softmax
        if encoder_gate not in ("", "sigmoid"):
            raise ValueError(f"encoder_gate is '' or 'sigmoid', got {encoder_gate!r}")
        if encoder_gate and (factored is None or factored["threshold"]):
            raise ValueError("encoder_gate needs factored with no threshold rule (threshold 0; its selection is the gate "
                             "mass and topk, or none)")
        # oracle_state (9 Nov, see the module's docstring): PyWake's operating speed instead of the encoder rounds
        if oracle_state and (curves != "interp" or encoder != "rounds" or learned_cone is not None
                             or factored is not None):
            raise ValueError("oracle_state needs curves='interp' and encoder='rounds' without learned_cone or factored")
        # cheaper decoders (9 Nov, see the module's docstring): the final's decoder form (soft cone, softmax, relative
        # geometry and positions, the point cone, no hash or tiers) with its own pair network, a selector or a
        # separable pair network
        if decoder_form not in ("", "separable", "separable_sum"):
            raise ValueError(f"decoder_form is '', 'separable' or 'separable_sum', got {decoder_form!r}")
        if (decoder_pair or decoder_select is not None or decoder_form or point_region is not None
                or decoder_gate is not None or decoder_region is not None) and (
                soft_cone <= 0 or aggregation != "softmax" or geometry != "relative" or positions != "relative"
                or reach != "cone" or pair_hash or pair_tiers):
            raise ValueError("decoder_pair, decoder_select, decoder_form, point_region, decoder_gate and decoder_region "
                             "need soft_cone > 0, aggregation='softmax', geometry='relative', relative positions, "
                             "reach='cone', no pair_hash and no pair_tiers")
        if point_region is not None and set(point_region) != {"upstream", "lateral", "spread"}:
            raise ValueError(f"point_region is a dict of upstream, lateral and spread, got {point_region}")
        if decoder_select is not None and (decoder_form or set(decoder_select) != {"eps", "rank", "hidden", "levels"}):
            raise ValueError(f"decoder_select is a dict of eps, rank, hidden and levels, without decoder_form; got "
                             f"{decoder_select}")
        if decoder_form and decoder_pair:
            raise ValueError("decoder_form has its own separable pair network (no decoder_pair)")
        if not decoder_form and (decoder_rank, trunk_hidden, trunk_fourier) != (DECODER_RANK, TRUNK_HIDDEN, TRUNK_FOURIER):
            raise ValueError("decoder_rank, trunk_hidden and trunk_fourier belong to decoder_form")
        if encoder_form not in ("", "separable"):
            raise ValueError(f"encoder_form is '' or 'separable', got {encoder_form!r}")
        fast_form = (fast_decoder or {}).get("form")
        if encoder_form and ((decoder_form != "separable" and fast_form not in ("embed", "gauss")
                              and not (fast_form == "mesh" and decoder_pair))
                             or encoder != "rounds" or learned_cone is not None or factored is not None):
            raise ValueError("encoder_form='separable' needs decoder_form='separable' (its K, trunk width and Fourier "
                             "levels), fast_decoder embed or gauss, or fast_decoder mesh with decoder_pair (the mesh "
                             "nodes' pair network), encoder='rounds', no learned_cone and no factored")
        if trunk_condition not in ("", "ct_ti"):
            raise ValueError(f"trunk_condition is '' or 'ct_ti', got {trunk_condition!r}")
        if (trunk_stretch or trunk_condition) and decoder_form != "separable":
            raise ValueError("trunk_stretch and trunk_condition belong to decoder_form='separable'")
        if trunk_condition and curves != "interp":
            raise ValueError("trunk_condition='ct_ti' reads the sources' C_T from curves='interp'")
        if branch_bound and decoder_form != "separable":
            raise ValueError("branch_bound belongs to decoder_form='separable'")
        if score_form not in ("", "qk"):
            raise ValueError(f"score_form is '' or 'qk', got {score_form!r}")
        if (source_norm or score_form) and decoder_form != "separable":
            raise ValueError("source_norm and score_form belong to decoder_form='separable'")
        if score_form and not source_norm:
            raise ValueError("score_form='qk' reads its keys from the normalised state: it needs source_norm")
        if trunk_film and not (decoder_form == "separable" and source_norm):
            raise ValueError("trunk_film modulates the separable trunk from the normalised state: it needs "
                             "decoder_form='separable' and source_norm")
        form = (fast_decoder or {}).get("form")
        if fast_decoder is not None and form not in ("embed", "gauss", "mesh"):
            raise ValueError(f"fast_decoder's form is embed, gauss or mesh, got {fast_decoder}")
        if form in ("embed", "gauss") and (decoder_pair or decoder_select is not None or decoder_form or pair_tiers
                                           or decoder_gate is not None or decoder_region is not None
                                           or reach != "cone" or not soft_cone or geometry != "relative"):
            raise ValueError("fast_decoder embed and gauss are the decoder's own pair forms: no decoder_pair, "
                             "decoder_select, decoder_form, pair_tiers, decoder_gate or decoder_region; "
                             "the soft cone and relative geometry")
        if form == "mesh" and (decoder_gate is not None or sources):
            raise ValueError("fast_decoder mesh reads the decoder's aggregate at its nodes: no decoder_gate or sources")
        if (fast_decoder or {}).get("combine", "") not in ("", "bands", "channels", "softmax") or (
                (fast_decoder or {}).get("combine") and form != "gauss"):
            raise ValueError(f"fast_decoder's combine is '', bands, channels or softmax, with form gauss; got "
                             f"{fast_decoder}")
        if (fast_decoder or {}).get("farm") and (form != "gauss" or fast_decoder["farm"] is not True):
            raise ValueError(f"fast_decoder's farm (True) goes with form gauss; got {fast_decoder}")
        physics = {k: (fast_decoder or {}).get(k, "") for k in ("shape", "blockage", "merge")}
        if any(physics.values()) and (form != "gauss" or physics["shape"] not in ("", "super")
                                      or physics["blockage"] not in ("", "selfsim")
                                      or physics["merge"] not in ("", "momentum")
                                      or fast_decoder.get("extended") or fast_decoder.get("combine")):
            raise ValueError(f"fast_decoder's shape (super), blockage (selfsim) and merge (momentum) go with form "
                             f"gauss, without extended or combine; got {fast_decoder}")
        if hybrid_gauss is not None and (decoder_form != "separable" or fast_decoder is not None
                                         or set(hybrid_gauss) != {"near", "upstream"}
                                         or hybrid_gauss["upstream"] not in ("gauss", "film")):
            raise ValueError("hybrid_gauss is a dict of near (D) and upstream (gauss or film) and splits "
                             "decoder_form='separable''s pairs with gauss's closed form: it needs "
                             "decoder_form='separable' and no fast_decoder")
        if decoder_film and (not decoder_pair or decoder_select is not None):
            raise ValueError("decoder_film is the decoder's own pair network's form: it needs decoder_pair and no "
                             "decoder_select")
        if decoder_width and (not decoder_pair or decoder_film):
            raise ValueError("decoder_width is the width of the decoder's own pair network: it needs decoder_pair and "
                             "no decoder_film (which has its own width)")
        # decoder_gate (10 Nov, see the module's docstring): the gated-sum decoder, its own pair network
        if decoder_gate is not None and (set(decoder_gate) != {"code", "hidden", "levels"} or decoder_pair
                                         or decoder_select is not None or decoder_form):
            raise ValueError(f"decoder_gate is a dict of code, hidden and levels, without decoder_pair, decoder_select "
                             f"and decoder_form; got {decoder_gate}")
        # decoder_region (11 Nov, see the module's docstring): the trained region of the point pairs, the final's decoder
        if decoder_region is not None:
            init = decoder_region.get("init", {})
            if (not {"init", "state"} <= set(decoder_region) <= {"init", "state", "shape"}
                    or set(init) != set(REGION_KEYS)):
                raise ValueError(f"decoder_region is a dict of init (of {REGION_KEYS}) and state (and the saved shape), "
                                 f"got {decoder_region}")
            if decoder_select is not None or decoder_form or point_region is not None or decoder_gate is not None:
                raise ValueError("decoder_region replaces the point cone: no decoder_select, decoder_form, point_region "
                                 "or decoder_gate")
            if decoder_region["state"] and curves != "interp":
                raise ValueError("decoder_region with state reads the sources' C_T from curves='interp'")
        self.settings = {"type_columns": type_columns, "dim": dim, "state": state, "rounds": rounds,
                         "aggregation": aggregation, "reach": reach, "positions": positions, "encoder": encoder,
                         "pair_fourier": pair_fourier, "soft_cone": soft_cone, "rotor_step": rotor_step,
                         "upstream_d": upstream_d, "lateral_d": lateral_d,
                         **({"encoder_upstream_d": encoder_upstream_d} if encoder_upstream_d != UPSTREAM_D else {}),
                         **({"encoder_lateral_d": encoder_lateral_d} if encoder_lateral_d != LATERAL_D else {}),
                         **({"geometry": geometry} if geometry != "engineered" else {}),
                         **({"pair_hash": pair_hash} if pair_hash else {}),
                         **({"curves": curves} if curves else {}),
                         **({"curve_ratio": False} if not curve_ratio else {}),
                         **({"curve_pool": curve_pool} if curve_pool != "mean_max" else {}),
                         **({"lookup_ratio": True} if lookup_ratio else {}),
                         **({"pair_tiers": True} if pair_tiers else {}),
                         **({"curve_summary_size": curve_summary_size} if curve_summary_size != CURVE_SUMMARY else {}),
                         **({"curve_hidden": curve_hidden} if curve_hidden != CURVE_HIDDEN else {}),
                         **({"curve_every_round": True} if curve_every_round else {}),
                         **({"curve_conditional": True} if curve_conditional else {}),
                         **({"lookup_self": False} if not lookup_self else {}),
                         **({"lookup_once": True} if lookup_once else {}),
                         **({"curve_interp": curve_interp} if curves in ("interp", "ratio_grid") else {}),
                         **({"interp_step": interp_step} if interp_step != INTERP_STEP else {}),
                         **({"ratio_step": ratio_step} if curves == "ratio_grid" else {}),
                         **({"lookup_window": True} if lookup_window else {}),
                         **({"curve_heads": curve_heads} if curve_heads != CURVE_HEADS else {}),
                         **({"lookup_values": lookup_values} if lookup_values != "row" else {}),
                         **({"learned_cone": learned_cone} if learned_cone is not None else {}),
                         **({"factored": factored} if factored is not None else {}),
                         **({"round_damping": round_damping} if round_damping != 1.0 else {}),
                         **({"encoder_gate": encoder_gate} if encoder_gate else {}),
                         **({"oracle_state": True} if oracle_state else {}),
                         **({"decoder_pair": True} if decoder_pair else {}),
                         **({"decoder_select": decoder_select} if decoder_select is not None else {}),
                         **({"decoder_form": decoder_form, "decoder_rank": decoder_rank, "trunk_hidden": trunk_hidden,
                             "trunk_fourier": trunk_fourier} if decoder_form else {}),
                         **({"point_region": point_region} if point_region is not None else {}),
                         **({"encoder_form": encoder_form} if encoder_form else {}),
                         **({"trunk_stretch": True} if trunk_stretch else {}),
                         **({"trunk_condition": trunk_condition} if trunk_condition else {}),
                         **({"branch_bound": branch_bound} if branch_bound else {}),
                         **({"source_norm": True} if source_norm else {}),
                         **({"score_form": score_form} if score_form else {}),
                         **({"trunk_film": True} if trunk_film else {}),
                         **({"decoder_film": decoder_film} if decoder_film else {}),
                         **({"decoder_width": decoder_width} if decoder_width else {}),
                         **({"decoder_gate": decoder_gate} if decoder_gate is not None else {}),
                         **({"decoder_region": decoder_region} if decoder_region is not None else {}),
                         **({"round_upstream": round_upstream} if round_upstream else {}),
                         **({"encoder_round_upstream": encoder_round_upstream} if encoder_round_upstream else {}),
                         **({"round_fade": round_fade} if round_fade else {}),
                         **({"sources": sources} if sources else {}),
                         **({"fast_decoder": fast_decoder} if fast_decoder is not None else {}),
                         **({"farm_tokens": True} if farm_tokens else {}),
                         **({"hybrid_gauss": hybrid_gauss} if hybrid_gauss is not None else {}),
                         **({"tree_theta": tree_theta} if tree_theta else {}),
                         **({"tree_wake": tree_wake} if tree_wake else {}),
                         **({"fast_tree": fast_tree} if fast_tree else {}),
                         **({"hub_z0_ti": True} if hub_z0_ti else {}),
                         **({"tree_dual": True} if tree_dual else {})}
        self.soft_cone = soft_cone
        self.pair_fourier = pair_fourier
        self.rotor_step = rotor_step
        self.geometry = geometry
        self.hash = HashGrid(pair_hash) if pair_hash else None
        self.upstream_d, self.lateral_d = upstream_d, lateral_d
        # point_region (route 4): the point pairs' region (upstream, lateral, spread) in place of the point cone's
        # (upstream_d, lateral_d, SPREAD), faded over soft_cone at its edges as the cone
        self.point_region = point_region
        self.point_cone = (float(point_region["upstream"]), float(point_region["lateral"]),
                           float(point_region["spread"])) if point_region is not None else (upstream_d, lateral_d, SPREAD)
        self.encoder_cone = (encoder_upstream_d, encoder_lateral_d)
        self.round_upstream, self.encoder_round_upstream = float(round_upstream), float(encoder_round_upstream)
        self.round_fade = float(round_fade)
        # `pairs`' round_up per cone (None: the box); the fades lie inside the region, so soft_cone's is the seam's
        self.round_pairs = (self.round_upstream, soft_cone) if round_upstream else None
        self.encoder_round_pairs = (self.encoder_round_upstream, soft_cone) if encoder_round_upstream else None
        self.aggregation, self.reach, self.positions, self.rounds = aggregation, reach, positions, rounds
        self.encoder = encoder
        absolute = 2 * 2 * 2 * ABS_LEVELS if positions == "absolute" else 0
        # Initial state: type (with ``curves="set"`` or ``"settf"`` and its C_T curve's summary, none with
        # ``curve_conditional``; with ``"ratio_grid"`` the C_T values on the grid), flow (scaled), free inflow at
        # the hub over ws at 100 m.
        grid = int(round((RATIO_GRID_MAX - RATIO_GRID_MIN) / ratio_step)) + 1
        self.ratio_grid = [RATIO_GRID_MIN + k * ratio_step for k in range(grid)] if curves == "ratio_grid" else None
        self.curve_interp_method = curve_interp
        summary = curve_summary_size if curves == "set" and not curve_conditional else \
            CURVE_SUMMARY if curves == "settf" else grid if curves == "ratio_grid" else 0
        self.initial = mlp([type_columns + summary + 2 + 1 + (1 if oracle_state else 0), state, state])
        # encoder="transformer": `rounds` self-attention layers over the scene's turbines
        # (GPSencoder's global part); "gps": `rounds` GraphGPS layers (GATv2 along Delaunay
        # edges + global attention, GPSencoder's encoder). Both with absolute Fourier positions
        # centred on the scene, instead of the superposition rounds.
        attention = encoder in ("transformer", "gps")
        self.position_embed = mlp([2 * 2 * ABS_LEVELS, state, state]) if attention else None
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(state, TRANSFORMER_HEADS, 4 * state, dropout=0.0, batch_first=True,
                                       norm_first=True), max(rounds, 1), enable_nested_tensor=False) \
            if encoder == "transformer" else None
        self.edge_embed = mlp([2 + 2 * 2 * ABS_LEVELS, state, state]) if encoder == "gps" else None
        self.gps = nn.ModuleList([GPSLayer(state, TRANSFORMER_HEADS) for _ in range(max(rounds, 1))]) \
            if encoder == "gps" else None
        geometry_features = RELATIVE_GEOMETRY if geometry == "relative" else GEOMETRY + (
            ROTOR_STEP_FEATURES if rotor_step else 0)
        hash_features = pair_hash * HASH_FEATURES
        self.pair = mlp([geometry_features + 2 * 3 * pair_fourier + hash_features + absolute + state, dim, dim, dim])
        with torch.no_grad():
            self.pair[-1].weight.mul_(PAIR_INIT)
            self.pair[-1].bias.zero_()
        self.score = nn.Linear(dim, 1) if aggregation in ("softmax", "sum_softmax") else None
        self.summed = self.score is None  # the blocks' contributions add up (no softmax)
        self.sum_branch = aggregation == "sum_softmax"  # the plain sum next to the softmax average
        messages = (3 if self.sum_branch else 2) * dim
        # factored with max="none": the encoder's update reads the softmax average only
        encoder_messages = dim if factored is not None and factored["max"] == "none" else messages
        self.update = mlp([state + encoder_messages, dim, state])
        self.readout = mlp([messages + 2 + 1, dim, dim, 2])
        # encoder="transformer_rel": `rounds` `RelativeAttentionLayer`s over all turbines of a scene
        # instead of the cone rounds; "rounds_global": the cone rounds, then one such layer. Built
        # last, so every module above starts from the same random weights as with "rounds".
        layers = {"transformer_rel": max(rounds, 1), "rounds_global": 1}.get(encoder, 0)
        self.relative_layers = nn.ModuleList([
            RelativeAttentionLayer(state, RELATIVE_GEOMETRY + 2 * 3 * pair_fourier, RELATIVE_HIDDEN,
                                   TRANSFORMER_HEADS) for _ in range(layers)]) if layers else None
        # curves="set": the set encoder of the C_T tables (`curve_summary`); its rows with u / U_hub and
        # that ratio's Fourier features unless ``curve_ratio=False``. Not with ``curve_conditional``.
        self.curve_ratio, self.curve_pool_kind = curve_ratio, curve_pool
        row_inputs = 3 + 2 * 2 * CURVE_LEVELS if curve_ratio else 2 + 2 * CURVE_LEVELS
        deep_set = curves == "set" and not curve_conditional
        self.curve_rows = mlp([row_inputs, curve_hidden, curve_hidden]) if deep_set else None
        pooled = curve_hidden if curve_pool == "max" else 2 * curve_hidden
        self.curve_out = mlp([pooled, curve_hidden, curve_summary_size]) if deep_set else None
        # curves="lookup": the row encoder and the turbines' lookup (`CurveLookup`), built last.
        self.curve_lookup = CurveLookup(state, ratio=lookup_ratio, self_attention=lookup_self, window=lookup_window,
                                        heads=curve_heads, state_values=lookup_values == "state") \
            if curves == "lookup" else None
        self.lookup_once = lookup_once
        # curves="settf": the row encoder and the pooling (`CurvePool`), built last.
        self.curve_pool = CurvePool() if curves == "settf" else None
        # pair_tiers: the farm tokens' pooling of their turbines' states (mean and max, per round) and their
        # network into the pair network's aggregation, built last.
        self.pair_tiers = pair_tiers
        self.farm_pool = mlp([2 * state, state, state]) if pair_tiers else None
        self.token_pair = mlp([RELATIVE_GEOMETRY + 2 * 3 * pair_fourier + FARM_FEATURES + state, dim, dim, dim]) \
            if pair_tiers else None
        if pair_tiers:
            with torch.no_grad():
                self.token_pair[-1].weight.mul_(PAIR_INIT)
                self.token_pair[-1].bias.zero_()
        # curve_every_round: the summary's read of every round (normalised state and summary, an MLP added to
        # the state); curve_conditional: the conditional Deep Set. Built last.
        self.curve_again_norm = nn.LayerNorm(state) if curve_every_round else None
        self.curve_again = mlp([state + curve_summary_size, CURVE_LOOKUP_HIDDEN, state]) if curve_every_round else None
        self.curve_conditional = CurveConditional(state, row_inputs, curve_hidden) if curve_conditional else None
        # curves="interp": the speed head and the read's MLP (`CurveInterp`), built last.
        self.curve_interp = CurveInterp(state, curve_interp, interp_step, self.hub_z0_ti) if curves == "interp" else None
        # Encoder round control (5 Nov; not settings, set by the trainer per forward, defaults: `rounds` fixed rounds,
        # as before). ``round_count``: rounds of the next forwards (None: ``rounds``). ``round_tol`` > 0 (with
        # ``curves="interp"``): rounds until every scene's largest |r_k - r_(k-1)| over its turbines is below it, at
        # most ``round_count`` (or ``rounds``), a converged scene's states held while the rest of the batch goes on
        # (so a scene's result does not depend on its batch); ``rounds_used`` (S,) then each scene's count and
        # ``batch_rounds`` the batch's. ``round_trace``: None, or a list that receives per state x_k (k = 0, the
        # rounds' base, to the last round's) a dict of per-turbine tensors (detached): ``r`` (the read's speed
        # ratio, None without ``curves="interp"``), ``change`` (the rms over the state's components of
        # x_k - x_(k-1), None for k = 0) and ``size`` (that of x_k). Cone rounds only (``encoder="rounds"``, and the
        # rounds of ``"rounds_global"`` for ``round_count``).
        self.round_count: int | None = None
        self.round_tol = 0.0
        self.round_trace: list | None = None
        self.rounds_used: torch.Tensor | None = None
        self.batch_rounds: int | None = None
        self.rounds_converged: torch.Tensor | None = None  # with ``round_tol``: (S,) each scene converged by the cap
        self.round_last_change: torch.Tensor | None = None  # with ``round_tol``: (T,) |r_k - r_(k-1)| of its last round
        # ``round_damping`` beta (6 Nov, a setting, default 1: none): under-relaxed rounds, the state after round k
        # x_k = (1 - beta) x_(k-1) + beta (x_0 + update(x_0, aggregate(read(x_(k-1))))): the C_T read and the
        # messages of round k + 1 come from the damped x_k, and the decoder gets read(x_K) (`encode`).
        # ``round_grad_last`` (not a setting, set by the trainer): None, or k >= 1: in training only the last k rounds
        # (and the read after them) carry gradients, the earlier ones run under no_grad (truncated backpropagation, as
        # the Jacobian-free training of deep equilibrium models); x_0 keeps its gradient through those k rounds.
        if not 0.0 < round_damping <= 1.0:
            raise ValueError(f"round_damping is in (0, 1], got {round_damping}")
        if round_damping != 1.0 and encoder not in ("rounds", "rounds_global"):
            raise ValueError("round_damping belongs to the cone rounds (encoder 'rounds' or 'rounds_global')")
        self.round_damping = round_damping
        self.round_grad_last: int | None = None
        # learned_cone: the shape's raw parameters (`cone_shape`), built last (no random draw, so every other weight
        # starts as without it). Not settings: ``cone_prune`` (False: every superset pair evaluated with its weight,
        # the reference the pruned evaluation equals), ``cone_stats`` (the last forward's soft pair count ``soft``,
        # with its gradient, the evaluated pairs ``pairs`` and, when training or tallying, the pairs of the default
        # 20 / 10 D cone ``control``) and ``cone_tally`` (None, or a dict the forwards add their counts to).
        self.learned_cone = learned_cone
        self.cone_keys = [k for k in CONE_KEYS if k in learned_cone["init"]] if learned_cone is not None else []
        if learned_cone is not None:
            start = learned_cone.get("shape") or learned_cone["init"]
            self.cone_raw = nn.Parameter(torch.tensor([self._cone_raw_value(k, float(start[k])) for k in self.cone_keys]))
        self.cone_prune = True
        self.cone_stats: dict | None = None
        self.cone_tally: dict | None = None
        # factored: the cheap scorer (`FactoredScorer`, queries and keys of the turbines' states), built last. Not
        # settings: ``prune`` (False: every candidate kept), ``prune_threshold`` / ``prune_topk`` / ``prune_mass`` (the
        # selection, `select_pairs`, from the settings, the mass rule only when set; a rescore may change them),
        # ``factored_stats`` (the last forward's ``candidates``, ``kept`` per
        # round, ``scorer_seconds``, ``message_seconds`` and, when training or tallying, the 20 / 10 D cone's
        # ``control`` pairs) and ``factored_tally`` (None, or a dict the forwards add these to). Training only (6 Nov,
        # each off by default and never in evaluation mode): ``prune_ramp`` (1.0; r < 1: the mass rule drops at most
        # r (1 - mass) of a receiver's mass, the phased start of WF_PRUNE_RAMP_EPOCHS), ``prune_explore`` (0; k > 0:
        # about k of each receiver's dropped candidates added per round, `explore_pairs`, with their weights / pi, and
        # ``factored_stats`` ``explored`` per round) and ``prune_explore_sampling`` ("uniform" or "geometry": in
        # proportion to exp(-asinh(distance in D)), the scorer's fixed distance prior).
        self.factored = factored
        self.scorer = FactoredScorer(state, state) if factored is not None else None
        self.prune = True
        self.prune_threshold = float(factored["threshold"]) if factored is not None else 0.0
        self.prune_topk = int(factored["topk"]) if factored is not None else 0
        self.prune_mass = float(factored.get("mass", 0.0)) if factored is not None else 0.0
        self.prune_ramp = 1.0
        self.prune_explore = 0
        self.prune_explore_sampling = "uniform"
        self.factored_stats: dict | None = None
        self.factored_tally: dict | None = None
        # encoder_gate: the gate's start (`GATE_BIAS` in the scorer's geometric network's last bias; no random draw)
        self.encoder_gate = encoder_gate
        if encoder_gate:
            with torch.no_grad():
                self.scorer.bias[-1].bias.fill_(GATE_BIAS)
        # oracle_state: the modules it never uses removed after every draw above (the rest as built)
        self.oracle_state = oracle_state
        if oracle_state:
            self.update = None
            self.curve_interp.speed = self.curve_interp.norm_state = None
        # Cheaper decoders (9 Nov, the module's docstring), built last so every module above starts as without them.
        # decoder_pair: the decoder's own pair network and score (the encoder keeps ``pair`` and ``score``).
        self.decoder_select, self.decoder_form = decoder_select, decoder_form
        self.decoder_rank, self.trunk_fourier = decoder_rank, trunk_fourier
        # decoder_film: of the geometry alone (no state columns), decoder_film wide; decoder_width: decoder_width wide
        pair_width = decoder_film or decoder_width or dim
        self.decoder_pair = mlp([self.pair[0].in_features - (state if decoder_film else 0), pair_width, pair_width,
                                 pair_width]) if decoder_pair else None
        if decoder_pair:
            with torch.no_grad():
                self.decoder_pair[-1].weight.mul_(PAIR_INIT)
                self.decoder_pair[-1].bias.zero_()
        self.decoder_score = nn.Linear(pair_width, 1) if decoder_pair else None
        # decoder_select (route 1): the selector logit u(g) . v(s) + log w of every cone pair, u a small network of the
        # relative geometry and its Fourier features, v linear in the source's state.
        select = decoder_select or {}
        self.selector = mlp([RELATIVE_GEOMETRY + 2 * 3 * select["levels"], select["hidden"], select["rank"]]) \
            if decoder_select is not None else None
        self.selector_state = nn.Linear(state, select["rank"]) if decoder_select is not None else None
        # decoder_form (routes 2 and 3): the trunk t(g) (K channels; "separable_sum": 2K + 1, the average's values, the
        # plain sum's and the log-weight), the branch b(s) (as many, once per turbine), "separable": the score's a . h
        # (h = t * b), and the expansion of the 2K aggregated numbers into the readout's inputs.
        channels = decoder_rank if decoder_form == "separable" else 2 * decoder_rank + 1
        conditions = 2 if trunk_condition else 0  # trunk_condition: the trunk's extra inputs
        query = SCORE_RANK if score_form else 0  # score_form="qk": the trunk's query channels after its K
        self.trunk = mlp([RELATIVE_GEOMETRY + 2 * 3 * trunk_fourier + conditions, trunk_hidden, channels + query]) \
            if decoder_form else None
        self.branch = mlp([state, trunk_hidden, channels]) if decoder_form else None
        self.separable_score = nn.Linear(decoder_rank, 1) if decoder_form == "separable" and not score_form else None
        self.expand = nn.Linear(2 * decoder_rank, messages) if decoder_form else None
        # encoder_form="separable": the encoder's own separable pair form (trunk, branch, score, expansion into the
        # update's message inputs, fused.py `SeparableEncoder`'s sizes); the pair network and its score then unused.
        self.encoder_form = encoder_form
        separable_encoder = encoder_form == "separable"
        self.encoder_trunk = mlp([RELATIVE_GEOMETRY + 2 * 3 * trunk_fourier + conditions, trunk_hidden,
                                  decoder_rank + query]) if separable_encoder else None
        self.encoder_branch = mlp([state, trunk_hidden, decoder_rank]) if separable_encoder else None
        self.encoder_score = nn.Linear(decoder_rank, 1) if separable_encoder and not score_form else None
        self.encoder_expand = nn.Linear(2 * decoder_rank, encoder_messages) if separable_encoder else None
        if separable_encoder:
            self.pair = self.score = None
        # trunk_stretch: the scales' heads (the decoder's, and the encoder's with encoder_form), last layers 0 so every
        # scale starts at 1; built after every other module, so those start as without the option.
        self.trunk_stretch, self.trunk_condition = trunk_stretch, trunk_condition
        # branch_bound: the separable branches (the decoder's and with encoder_form the encoder's) end in `SoftBound`, so
        # every h = t * b and score are bounded functions of the state (no parameters, no draws)
        if branch_bound:
            self.branch = nn.Sequential(*self.branch, SoftBound(branch_bound))
            if separable_encoder:
                self.encoder_branch = nn.Sequential(*self.encoder_branch, SoftBound(branch_bound))
        self.stretch = mlp([state, trunk_hidden, 3]) if trunk_stretch else None
        self.encoder_stretch = mlp([state, trunk_hidden, 3]) if trunk_stretch and separable_encoder else None
        for head in (self.stretch, self.encoder_stretch):
            if head is not None:
                with torch.no_grad():
                    head[-1].weight.zero_()
                    head[-1].bias.zero_()
        # source_norm: each per-source head's LayerNorm (decoder, encoder); score_form="qk": the keys k (SCORE_RANK) of
        # the normalised state, the queries the trunks' last SCORE_RANK channels. Built last, none without the options.
        self.score_form = score_form
        self.source_norm = nn.LayerNorm(state) if source_norm else None
        self.encoder_source_norm = nn.LayerNorm(state) if source_norm and separable_encoder else None
        self.key = nn.Linear(state, SCORE_RANK) if score_form else None
        self.encoder_key = nn.Linear(state, SCORE_RANK) if score_form and separable_encoder else None
        # decoder_gate: the decoder's own pair network (as built, no `PAIR_INIT`: its messages are scaled to unit size),
        # the sources' code, the gate network (its last bias `DECODER_GATE_BIAS`) and the readout of the compressed
        # gated sum (``dim`` numbers, in place of the readout built above), built last.
        self.decoder_gate = decoder_gate
        gate = decoder_gate or {}
        self.gate_pair = mlp([self.pair[0].in_features, dim, dim, dim]) if decoder_gate is not None else None
        self.gate_code = nn.Linear(state, gate["code"]) if decoder_gate is not None else None
        self.gate = mlp([RELATIVE_GEOMETRY + 2 * 3 * gate["levels"] + gate["code"], gate["hidden"], 1]) \
            if decoder_gate is not None else None
        if decoder_gate is not None:
            self.readout = mlp([dim + 2 + 1, dim, dim, 2])
            with torch.no_grad():
                self.gate[-1].bias.fill_(DECODER_GATE_BIAS)
        # Not settings. decoder_select: ``select_active`` (False: every cone pair kept, the selector's fitting epoch),
        # ``select_fit`` (training: the selector's fit term ``select_loss`` set by every forward), ``select_stats``
        # (the last forward's cone pairs and kept pairs) and ``select_tally`` (None, or a dict the forwards add them
        # to). decoder_form: ``trunk_table`` (0, or in evaluation the trunk read from tables of that many nodes per
        # axis, `_table_trunk`; ``trunk_cache`` the single-height tables) and with "separable_sum" ``conv_mesh`` (None, or
        # in evaluation the P3M form, `_mesh_chunk`).
        self.select_active, self.select_fit = True, False
        self.select_loss: torch.Tensor | None = None
        self.select_stats: dict | None = None
        self.select_tally: dict | None = None
        self.trunk_table = 0
        # trunk_table's inference forms (10 Nov, `_table_trunk_nd`): ``table_scale`` c, the table's axes asinh(d / c)
        # (nodes c times closer near the rotor), and ``table_exact`` (D), the pairs within that box (|dx|, |dy|, |dz|)
        # from the trunk itself; 1.0 and 0.0: `_table_trunk`'s form.
        self.table_scale, self.table_exact = 1.0, 0.0
        self.trunk_cache: dict = {}
        self.conv_mesh: dict | None = None
        # Not settings. decoder_gate: ``gate_mass`` q (1: every cone pair through the pair network; below 1 the mass
        # rule `gate_select`, in training and evaluation alike), ``gate_topk`` (its cap, 0: none), ``gate_stats`` (the
        # last decode's cone pairs and kept pairs) and ``gate_tally`` (None, or a dict the decodes add to,
        # `_gate_record`).
        self.gate_mass, self.gate_topk = 1.0, 0
        self.gate_stats: dict | None = None
        self.gate_tally: dict | None = None
        # decoder_region: the region's raw numbers (`region_shape`, from the saved ``shape`` if there is one, else
        # ``init``) and with ``state`` its head (last layer 0), built last so every module above starts as without it.
        self.decoder_region = decoder_region
        if decoder_region is not None:
            start = decoder_region.get("shape") or decoder_region["init"]
            self.region_raw = nn.Parameter(torch.tensor([self._region_raw_value(k, float(start[k])) for k in REGION_KEYS]))
        self.region_head = mlp([3, REGION_HIDDEN, len(REGION_KEYS)]) \
            if decoder_region is not None and decoder_region["state"] else None
        if self.region_head is not None:
            with torch.no_grad():
                self.region_head[-1].weight.zero_()
                self.region_head[-1].bias.zero_()
        self.region_stats: dict | None = None
        self.region_tally: dict | None = None
        # trunk_film: the modulation heads (the decoder's, and the encoder's with encoder_form) of the normalised state,
        # 2 x width numbers per hidden layer of the trunk, last layers 0 so every trunk starts as without the option;
        # built last, so every module above starts as without it.
        self.trunk_film = trunk_film
        film = 2 * trunk_hidden * ((len(self.trunk) - 1) // 2) if trunk_film else 0
        self.film = mlp([state, trunk_hidden, film]) if trunk_film else None
        self.encoder_film = mlp([state, trunk_hidden, film]) if trunk_film and separable_encoder else None
        for head in (self.film, self.encoder_film):
            if head is not None:
                with torch.no_grad():
                    head[-1].weight.zero_()
                    head[-1].bias.zero_()
        # decoder_film: the decoder pair network's FiLM head of LN(state), (gamma, beta) per hidden layer, last layer 0 so
        # the network starts as a function of the geometry alone; the readout of 2 x its width when that is not dim.
        self.decoder_film_norm = nn.LayerNorm(state) if decoder_film else None
        self.decoder_film = mlp([state, decoder_film, 4 * decoder_film]) if decoder_film else None
        if decoder_film:
            with torch.no_grad():
                self.decoder_film[-1].weight.zero_()
                self.decoder_film[-1].bias.zero_()
        if decoder_film and decoder_film != dim:
            self.readout = mlp([2 * decoder_film + 2 + 1, dim, dim, 2])
        # decoder_width: the readout of 2 x its width when that is not dim, built last as for decoder_film
        if decoder_width and decoder_width != dim:
            self.readout = mlp([2 * decoder_width + 2 + 1, dim, dim, 2])
        # fast_decoder (26 Nov, report/fast_model.md, the constants' comment): its modules and readout, built last but
        # for ``sources``, so every module above starts as without it.
        self.fast_decoder = fast_decoder
        if form == "embed":
            hidden, out = int(fast_decoder.get("hidden", EMBED_HIDDEN)), int(fast_decoder.get("out", EMBED_OUT))
            levels = int(fast_decoder.get("levels", EMBED_LEVELS))
            self.embed_net = mlp([RELATIVE_GEOMETRY + 2 * 3 * levels, dim, hidden])
            self.embed_out = nn.Linear(hidden, out)
            self.embed_score = nn.Linear(out, 1)
            self.embed_norm = nn.LayerNorm(state)
            self.embed_film = mlp([state, hidden, 2 * hidden])
            with torch.no_grad():
                self.embed_out.weight.mul_(PAIR_INIT)
                self.embed_out.bias.zero_()
                self.embed_film[-1].weight.zero_()
                self.embed_film[-1].bias.zero_()
            self.readout = mlp([2 * out + 2 + 1, dim, dim, 2])
        elif form == "gauss":
            g = self._build_gauss(state, fast_decoder)
            farm = FARM_TERMS * 3 if fast_decoder.get("farm") else 0
            merge = 1 if fast_decoder.get("merge") else 0
            self.readout = mlp([3 * (2 * g + 1) + self._gauss_combine_width(g) + farm + merge + 2 + 1, GAUSS_READOUT,
                                GAUSS_READOUT, 2])
            if farm:  # "farm": the farm-scale terms' pool, head (last layer 0, its bias the starts)
                self.farm_pool = mlp([2 * state, state, state])
                self.farm_norm = nn.LayerNorm(state)
                self.farm_head = mlp([state, GAUSS_HIDDEN, FARM_PARAMS])
                with torch.no_grad():
                    self.farm_head[-1].weight.zero_()
                    self.farm_head[-1].bias.zero_()
                    self.farm_head[-1].bias[[0, 1, 6]] = torch.tensor(FARM_START)
        elif form == "mesh":
            self.mesh_code = mlp([self.readout[0].in_features, dim, MESH_CODE])
            self.mesh_point = mlp([MESH_CODE + 4, MESH_HIDDEN, MESH_CODE + 1])
            g = int(fast_decoder.get("components", GAUSS_COMPONENTS))
            local = 3 * (2 * g + 1) if fast_decoder.get("local") == "gauss" else 0
            self.readout = mlp([2 * MESH_CODE + local + 2 + 1, dim, dim, 2])
            if local:  # "local": "gauss": each point also reads its own cone pairs in gauss's closed form
                self._build_gauss(state, fast_decoder)
        # hybrid_gauss (28 Nov, the constants' comment): gauss's head for the far pairs and a readout of both parts,
        # built last but for ``sources``, so every module above starts as without it
        self.hybrid_gauss = hybrid_gauss
        if hybrid_gauss is not None:
            g = self._build_gauss(state, {"form": "gauss"})
            self.readout = mlp([self.readout[0].in_features + 3 * (2 * g + 1), dim, dim, 2])
        # sources (25 Nov, report/rans_finetune_plan.md wave 2; default 0: none): one learned vector per data source (the
        # folders of a joined WF_DATA, `data.load` ``source``) added to the readout's input, zero at the start, so a
        # model started from another run reads every source as that run did until training separates them. A batch
        # without ``source`` reads as source `default_source` (0: the first folder). Built last: off, nothing changes.
        self.sources, self.default_source = sources, 0
        self.source_bias = nn.Embedding(sources, self.readout[0].in_features) if sources else None
        if self.source_bias is not None:
            with torch.no_grad():
                self.source_bias.weight.zero_()
        # farm_tokens (28 Nov, report/field_tests.md Section 11; default off): every point also reads one token per farm
        # of its sample, the farm's pooled state (`farm_pool` of its turbines' mean and max, as pair_tiers' tokens) at its
        # centroid with its extent (`token_inputs`), through `token_pair` into the decoder's softmax and max, weighted by
        # the share of the farm's turbines the point does not already read in its cone (1 minus the mean of their cone
        # weights, `_farm_token_blocks`). Built last: off, nothing changes.
        self.farm_tokens = farm_tokens
        if farm_tokens:
            width = self.decoder_pair[-1].out_features
            self.farm_pool = mlp([2 * state, state, state])
            self.token_pair = mlp([RELATIVE_GEOMETRY + 2 * 3 * pair_fourier + FARM_FEATURES + state, width, width, width])
            with torch.no_grad():
                self.token_pair[-1].weight.mul_(PAIR_INIT)
                self.token_pair[-1].bias.zero_()
        # tree_theta (28 Nov, the constants' comment; default 0: off): the extent features' weights into the decoder pair
        # network's first layer, zero at the start (no random draw). Built last: off, nothing changes.
        self.tree_theta = float(tree_theta)
        self.tree_extent = nn.Parameter(torch.zeros(TREE_FEATURES, self.decoder_pair[0].out_features)) \
            if tree_theta else None
        self.tree_wake = float(tree_wake)
        self.tree_dual = bool(tree_dual)  # the same pairs from `tree_pairs_dual` (looked up per call, as tree_pairs)
        # fast_tree (29 Nov, the constants' comment; default 0: off): the extent features' weights into the separable
        # trunk's first layer, zero at the start (no random draw), gauss has none. Built last: off, nothing changes.
        self.fast_tree = float(fast_tree)
        self.fast_tree_extent = nn.Parameter(torch.zeros(TREE_FEATURES, self.trunk[0].out_features)) \
            if fast_tree and decoder_form else None

    def _build_gauss(self, state: int, fast_decoder: dict) -> int:
        """``fast_decoder`` "gauss" (and "mesh" with ``local`` "gauss"): the wake parameters' head of LN(state), its
        last layer 0 and its bias the parameters' starts; returns the number of components G."""
        g = int(fast_decoder.get("components", GAUSS_COMPONENTS))
        self.gauss_norm = nn.LayerNorm(state)
        super_shape = fast_decoder.get("shape") == "super"
        self.gauss_head = mlp([state, GAUSS_HIDDEN, 5 * g + 2 + (3 * g if fast_decoder.get("extended") else 0)
                               + (2 * g if super_shape else 0)])
        with torch.no_grad():  # per component (a, t, width, growth, TI width), then (beta, core)
            self.gauss_head[-1].weight.zero_()
            start = torch.zeros(self.gauss_head[-1].out_features)  # the extended columns start at 0
            start[0:5 * g:5], start[1:5 * g:5], start[5 * g] = GAUSS_START[0], GAUSS_START[1], GAUSS_START[2]
            if super_shape:  # n0's raw start (logit of its share of the range), L_n's raw start 0
                share = (GAUSS_SUPER_N0 - 2.0) / GAUSS_SUPER_RANGE
                start[5 * g + 2:6 * g + 2] = math.log(share / (1.0 - share))
            self.gauss_head[-1].bias.copy_(start)
        combine, features = fast_decoder.get("combine", ""), g + 2
        if combine == "channels":  # the terms' mixes (random start) and their gates (`_gauss_features`)
            self.gauss_mix = nn.Linear(2 * g + 1, GAUSS_CHANNELS, bias=False)
            self.gauss_gate = nn.Linear(features, GAUSS_CHANNELS)
        elif combine == "softmax":  # the heads' scores, 0 at the start (every pair weighted by its cone weight)
            self.gauss_score_terms = nn.Linear(2 * g + 1, GAUSS_HEADS, bias=False)
            self.gauss_score_features = nn.Linear(features, GAUSS_HEADS)
            with torch.no_grad():
                for layer in (self.gauss_score_terms, self.gauss_score_features):
                    layer.weight.zero_()
                self.gauss_score_features.bias.zero_()
        return g

    def _gauss_combine_width(self, g: int) -> int:
        """gauss ``combine``'s pooled numbers per point beyond the 3 (2 G + 1) of the sum, root and max."""
        return {"": 0, "bands": len(GAUSS_KNOTS) * (2 * g + 2), "channels": 2 * GAUSS_CHANNELS,
                "softmax": GAUSS_HEADS * (2 * g + 2)}[self._gauss_setting().get("combine", "")]

    def _farm_parameters(self, state: torch.Tensor, farms: dict) -> torch.Tensor:
        """gauss ``farm``: ``(G, FARM_PARAMS)`` per farm: the deficit and TI amplitudes, sigma_0, k, L, H (D), the
        blockage strength and its core's scale (the constants' comment), the scales within e^(+-`GAUSS_LOG_RANGE`) of
        `FARM_SCALE0`."""
        raw = self.farm_head(self.farm_norm(self._farm_states(state, farms))).float()
        scale = torch.tensor(FARM_SCALE0, device=raw.device) * torch.exp(
            GAUSS_LOG_RANGE * torch.tanh(raw[:, [2, 3, 4, 5, 7]] / GAUSS_LOG_RANGE))
        return torch.cat([raw[:, :2], scale[:, :4], raw[:, 6:7], scale[:, 4:5]], dim=-1)

    def _farm_aggregate(self, points: torch.Tensor, point_sample: torch.Tensor, batch: dict,
                        state: torch.Tensor) -> torch.Tensor:
        """gauss ``farm``: per point the farm terms' (deficit, added TI, blockage) sum, root of squares and max over
        the farms of its sample, each as asinh(v / `GAUSS_SCALE`), ``(P, 3 FARM_TERMS)``."""
        farms = farm_summary(batch)
        q = self._farm_parameters(state, farms)
        i, g = torch.nonzero(point_sample[:, None] == farms["sample"][None, :], as_tuple=True)
        p, d, lo, hi, q = points.float()[i], farms["diameter"][g].float(), farms["lo"][g].float(), \
            farms["hi"][g].float(), q[g]
        behind = (p[:, 0] - hi[:, 0]) / d  # D behind the rear edge
        front = (p[:, 0] - lo[:, 0]) / d
        y = (p[:, 1] - 0.5 * (lo[:, 1] + hi[:, 1])) / d
        half = 0.5 * (hi[:, 1] - lo[:, 1]) / d + 0.5
        dz = (p[:, 2] - farms["hub"][g].float()) / d
        reach = nn.functional.softplus(behind)
        sigma = (q[:, 2] + q[:, 3] * reach) * math.sqrt(2.0)
        across = 0.5 * (torch.erf((y + half) / sigma) - torch.erf((y - half) / sigma))
        shape = across * torch.exp(-0.5 * (dz / q[:, 5]) ** 2) * torch.sigmoid(front) / (1.0 + reach / q[:, 4])
        xc = (p[:, 0] - 0.5 * (lo[:, 0] + hi[:, 0])) / d
        core = q[:, 7] * (0.5 * torch.hypot(hi[:, 0] - lo[:, 0], hi[:, 1] - lo[:, 1]) / d + 1.0)
        blockage = q[:, 6] * core ** 3 * (-xc) / (xc * xc + y * y + dz * dz + core * core) ** 1.5
        terms = torch.stack([q[:, 0] * shape, q[:, 1] * shape, blockage], dim=-1)
        n, c = len(points), terms.shape[-1]
        total = torch.zeros(n, c, device=terms.device).index_add_(0, i, terms)
        square = torch.zeros(n, c, device=terms.device).index_add_(0, i, terms * terms)
        peak = torch.zeros(n, c, device=terms.device).scatter_reduce(0, i[:, None].expand(-1, c), terms, "amax",
                                                                     include_self=True)
        tiny = (1e-3 * GAUSS_SCALE) ** 2
        return torch.asinh(torch.cat([total, torch.sqrt(square + tiny) - math.sqrt(tiny), peak], dim=-1) / GAUSS_SCALE)

    def _gauss_setting(self) -> dict:
        """gauss's settings: ``fast_decoder`` (gauss, or mesh with local gauss terms), or plain gauss for
        ``hybrid_gauss``."""
        return self.fast_decoder if self.fast_decoder is not None else {"form": "gauss"}

    def _hybrid_near(self, receiver_xy: torch.Tensor, source_xy: torch.Tensor, diameter: torch.Tensor) -> torch.Tensor:
        """``hybrid_gauss``: each pair's share of the separable pair message (the constants' comment), dx in D."""
        dx = (receiver_xy[:, 0] - source_xy[:, 0]).float() / diameter.float()
        near = 1.0 - torch.sigmoid((dx - float(self.hybrid_gauss["near"])) / HYBRID_FADE)
        return near if self.hybrid_gauss["upstream"] == "film" else near * torch.sigmoid(dx / HYBRID_FADE)

    def _cone_bound(self, key: str) -> float:
        """``learned_cone``: the superset's bound of parameter *key* (the half-widths both the superset's)."""
        upstream, lateral, spread = self.learned_cone["superset"]
        return {"upstream": upstream, "lateral": lateral, "lateral_up": lateral, "spread": spread}[key]

    def _cone_raw_value(self, key: str, value: float) -> float:
        """The raw parameter of *key* at *value*: the inverse of `cone_shape`'s map."""
        if key == "fade":
            if value <= CONE_FADE_MIN:
                raise ValueError(f"learned_cone fade {value} is not above CONE_FADE_MIN {CONE_FADE_MIN}")
            return math.log(math.expm1(value - CONE_FADE_MIN))
        u = value / self._cone_bound(key)
        if not 0.0 < u < 1.0:
            raise ValueError(f"learned_cone {key} {value} is not inside (0, {self._cone_bound(key)}) (the superset)")
        return math.log(u / (1.0 - u))

    def cone_shape(self, raw: torch.Tensor | None = None) -> dict:
        """``learned_cone``: the shape (D, spread per D) from *raw* (default the parameters ``cone_raw``), tensors with
        their gradients: each superset bound x sigmoid(raw), the fade `CONE_FADE_MIN` + softplus(raw) (or
        ``soft_cone``, a float, when not learned)."""
        raw = self.cone_raw if raw is None else raw
        shape = {k: CONE_FADE_MIN + nn.functional.softplus(x) if k == "fade" else self._cone_bound(k) * torch.sigmoid(x)
                 for k, x in zip(self.cone_keys, raw)}
        shape.setdefault("fade", self.soft_cone)
        return shape

    def cone_values(self, raw: torch.Tensor | None = None) -> dict:
        """`cone_shape` as floats (logs, the settings' ``shape``)."""
        with torch.no_grad():
            return {k: float(v) for k, v in self.cone_shape(raw).items()}

    def saved_settings(self, state: dict | None = None) -> dict:
        """The settings to save: ``settings``, with ``learned_cone`` and ``decoder_region`` their ``shape`` from *state*
        (a state dict, default the live parameters)."""
        settings = self.settings
        if self.learned_cone is not None:
            raw = self.cone_raw if state is None else state["cone_raw"]
            settings = {**settings, "learned_cone": {**self.learned_cone, "shape": self.cone_values(raw)}}
        if self.decoder_region is not None:
            raw = self.region_raw if state is None else state["region_raw"]
            settings = {**settings, "decoder_region": {**self.decoder_region, "shape": self.region_values(raw)}}
        return settings

    def _region_raw_value(self, key: str, value: float) -> float:
        """``decoder_region``: the raw number of *key* at *value* (D, or per D), the inverse of `region_shape`'s map."""
        floor = self.soft_cone if key in ("upstream", "lateral_up", "lateral") else 0.0
        if value <= floor:
            raise ValueError(f"decoder_region {key} {value} is not above {floor} (the reach and half-widths: the fade)")
        return math.log(value - floor)

    def region_shape(self, raw: torch.Tensor) -> dict:
        """``decoder_region``: the dimensions of raw numbers *raw* ``(..., 5)`` (`REGION_KEYS`' order), tensors with
        their gradients: the reach and the half-widths ``soft_cone`` + exp(raw), the spread and the length exp(raw)."""
        value = torch.exp(raw)
        return {k: value[..., i] + (self.soft_cone if k in ("upstream", "lateral_up", "lateral") else 0.0)
                for i, k in enumerate(REGION_KEYS)}

    def region_values(self, raw: torch.Tensor | None = None) -> dict:
        """The global region, `region_shape` of ``region_raw`` (or *raw*), as floats (logs, the settings' ``shape``)."""
        with torch.no_grad():
            return {k: float(v) for k, v in self.region_shape(self.region_raw if raw is None else raw).items()}

    def _region_sources(self, batch: dict) -> tuple:
        """``decoder_region``: every turbine's raw numbers ``(T, 5)``, ``region_raw`` plus with ``state`` the head's
        output, and the head's inputs ``(T, 3)`` (None without ``state``): C_T at the last read,
        `CONDITION_TI_SCALE` sqrt(ambient TI) and log(D / `REGION_D_REF`), without gradients."""
        if self.region_head is None:
            return self.region_raw.expand(len(batch["diameter"]), -1), None
        ti = batch["ti"][batch["turbine_sample"]]
        features = torch.stack([self.curve_interp.thrust, CONDITION_TI_SCALE * torch.sqrt(ti),
                                torch.log(batch["diameter"] / REGION_D_REF)], dim=-1).detach()
        return self.region_raw + self.region_head(features), features

    def _region_pairs(self, points: torch.Tensor, point_sample: torch.Tensor, batch: dict) -> tuple:
        """``decoder_region``: the decoder's pairs ``(r, s)`` of *points* inside their sources' current regions and
        their weights `region_weight` (with the gradients of the regions' numbers), those of weight above 0, drawn from
        each source's bounding region (`region_pairs`, its numbers + `CONE_BOX_MARGIN`). Sets ``region_stats`` (and
        adds to ``region_tally``: decodes, points, pairs, their soft count, the cone's pairs and with ``state`` every
        `REGION_ROW_STRIDE`-th source's head inputs and dimensions, at most `REGION_TALLY_ROWS`)."""
        xy, diameter, sample = batch["turbine_xy"], batch["diameter"], batch["turbine_sample"]
        raw, features = self._region_sources(batch)
        shape = self.region_shape(raw)  # (T,) each
        with torch.no_grad():
            box = [v + CONE_BOX_MARGIN for v in (shape["upstream"], torch.maximum(shape["lateral"], shape["lateral_up"]),
                                                 shape["spread"], shape["length"])]
        r, s = region_pairs(points[:, :2], point_sample, xy, sample, diameter, *box)
        d = diameter[s]
        w = region_weight((points[r, 0] - xy[s, 0]) / d, (points[r, 1] - xy[s, 1]) / d, self.soft_cone,
                          {k: v[s] for k, v in shape.items()})
        above = w > 0
        r, s, w = r[above], s[above], w[above]
        self.region_stats = {"soft": w.sum(), "pairs": len(r)}
        tally = self.region_tally
        if torch.is_grad_enabled() or tally is not None:
            self.region_stats["control"] = len(pairs(points[:, :2], point_sample, xy, sample, diameter, "cone",
                                                     upstream=self.upstream_d, lateral=self.lateral_d)[0])
            if features is not None:
                self.region_stats["rows"] = torch.cat(
                    [features, torch.stack([shape[k] for k in REGION_KEYS], dim=-1).detach()], dim=-1)[::REGION_ROW_STRIDE]
        if tally is not None:
            for key, value in (("decodes", 1), ("points", len(points)), ("pairs", len(r)),
                               ("soft", float(self.region_stats["soft"])), ("control", self.region_stats["control"])):
                tally[key] = tally.get(key, 0) + value
            rows = tally.setdefault("rows", [])
            if features is not None and sum(len(x) for x in rows) < REGION_TALLY_ROWS:
                rows.append(self.region_stats["rows"].cpu())
        return r, s, w

    def _learned_pairs(self, xy: torch.Tensor, sample: torch.Tensor, diameter: torch.Tensor) -> tuple:
        """``learned_cone``: the encoder's pairs ``(r, s)`` and their weights `cone_weight` of `cone_shape`. With
        ``cone_prune`` the pairs come from the shape's bounding cone (its upstream reach, wider half-width and spread,
        each + `CONE_BOX_MARGIN`) and only those with weight above ``eps`` stay; without it every pair of the superset
        cone, weight 0 included. Sets ``cone_stats`` (and adds to ``cone_tally``)."""
        shape = self.cone_shape()
        if self.cone_prune:
            v = self.cone_values()
            box = (v["upstream"] + CONE_BOX_MARGIN, max(v["lateral"], v.get("lateral_up", 0.0)) + CONE_BOX_MARGIN,
                   v["spread"] + CONE_BOX_MARGIN)
        else:
            box = tuple(self.learned_cone["superset"])
        r, s = pairs(xy, sample, xy, sample, diameter, "cone", exclude_self=True, upstream=box[0], lateral=box[1],
                     spread=box[2])
        w = cone_weight(xy[r], xy[s], diameter[s], shape["fade"], shape["upstream"], shape["lateral"], shape["spread"],
                        shape.get("lateral_up"))
        above = w > self.learned_cone["eps"]
        if self.cone_prune:
            r, s, w = r[above], s[above], w[above]
        self.cone_stats = {"soft": w.sum(), "pairs": int(above.sum())}
        if torch.is_grad_enabled() or self.cone_tally is not None:
            self.cone_stats["control"] = len(pairs(xy, sample, xy, sample, diameter, "cone", exclude_self=True)[0])
        if self.cone_tally is not None:
            superset = len(r) if not self.cone_prune else len(pairs(xy, sample, xy, sample, diameter, "cone", True,
                                                                    *self.learned_cone["superset"])[0])
            for key, value in (("forwards", 1), ("scenes", int(sample.max()) + 1), ("pairs", self.cone_stats["pairs"]),
                               ("control", self.cone_stats["control"]), ("superset", superset)):
                self.cone_tally[key] = self.cone_tally.get(key, 0) + value
        return r, s, w

    def _pair_inputs(self, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, source_xy: torch.Tensor,
                     diameter: torch.Tensor, hub: torch.Tensor) -> list[torch.Tensor]:
        """The pair network's inputs other than the source's state, in its order: the geometry, then
        the absolute positions, the Fourier and the hash features where switched on."""
        if self.geometry == "relative":
            geometry = relative_geometry(receiver[r], source_xy[s], diameter[s], hub[s])
            offset = geometry[:, :3]  # asinh of the offset in rotor diameters
        else:
            geometry = pair_geometry(receiver[r], source_xy[s], diameter[s], hub[s], self.rotor_step)
            offset = torch.stack([geometry[:, 0], geometry[:, 2], torch.asinh(geometry[:, 3])], dim=-1)
        features = [geometry]
        if self.hash is not None:
            features.insert(1, self.hash(offset))
        if self.pair_fourier:
            features.insert(1, fourier(offset / PAIR_FOURIER_SCALE, self.pair_fourier))
        if self.positions == "absolute":
            features.insert(1, torch.cat([fourier(receiver[r, :2] / ABS_SCALE, ABS_LEVELS),
                                          fourier(source_xy[s] / ABS_SCALE, ABS_LEVELS)], dim=-1))
        return features

    def _contributions(self, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, source_xy: torch.Tensor,
                       diameter: torch.Tensor, hub: torch.Tensor, state: torch.Tensor,
                       decoder: bool = False) -> torch.Tensor:
        """The pair network's contributions h; *decoder*: the decoder's own (``decoder_pair``), with ``decoder_film``
        *state* its FiLM rows (`_decoder_sources`)."""
        network = self.decoder_pair if decoder else self.pair
        features = self._pair_inputs(receiver, r, s, source_xy, diameter, hub)
        if decoder and self.decoder_film is not None:
            return film_layers(network, torch.cat(features, dim=-1), state[s])
        return network(torch.cat(features + [state[s]], dim=-1))

    def _decoder_sources(self, state: torch.Tensor) -> torch.Tensor:
        """What the decoder's pair network reads per source turbine: *state*, or with ``decoder_film`` its FiLM rows
        ``(T, 4 decoder_film)``, once per turbine."""
        return state if self.decoder_film is None else self.decoder_film(self.decoder_film_norm(state))

    def _chunk(self, n_receivers: int, receiver, r, s, source_xy, diameter, hub, state, soft, decoder: bool = False):
        """One block of pairs reduced per receiver (`_reduce`). *soft*: None, the cone
        ``(upstream, lateral)`` D whose `cone_weight` weighs the pairs, or (``learned_cone``) the block's weights,
        where a weight of 0 leaves the pair out of the softmax as well (its log -inf, not the floor's), so the
        superset's pairs outside the learned cone count for nothing, as the pruned evaluation leaves them out.
        *decoder*: the decoder's own pair network and score (``decoder_pair``), and the points' round upstream
        (``round_upstream``) in place of the encoder's (``encoder_round_upstream``)."""
        h = self._contributions(receiver, r, s, source_xy, diameter, hub, state, decoder)
        score_net = self.decoder_score if decoder else None
        if torch.is_tensor(soft):
            log_w = torch.where(soft > 0, torch.log(soft.clamp_min(CONE_WEIGHT_FLOOR)), -math.inf)
            return self._reduce(n_receivers, r, h, soft, log_w, score_net=score_net)
        w = cone_weight(receiver[r, :2], source_xy[s], diameter[s], self.soft_cone, *soft,
                        round_up=self.round_upstream if decoder else self.encoder_round_upstream,
                        round_fade=self.round_fade) if soft else None
        return self._reduce(n_receivers, r, h, w, score_net=score_net)

    def _factored_chunk(self, n_receivers: int, receiver, r, s, source_xy, diameter, hub, state, q, k, w, inverse=None):
        """``factored``: one block of kept pairs, its contributions from the pair network and its logits from the
        scorer (`FactoredScorer.pair_logit` of the round's queries *q* and keys *k*, plus log *w* of a candidate cone's
        weights, None for all pairs), reduced per receiver with the sink (`_reduce`). With ``encoder_gate``: the gates
        sigmoid(logit) (times *w*) as the pairs' weights of a sum and a max with a floor of 0, no sink. *inverse*
        (``prune_explore``): None, or per pair 0 (kept) or 1 / pi (explored, `explore_pairs`): an explored pair's gate
        x 1 / pi in the sum (its softmax weight x 1 / pi: log(1 / pi) added to its logit), and it stays out of the max."""
        h = self._contributions(receiver, r, s, source_xy, diameter, hub, state)
        logit = self.scorer.pair_logit(q, k, r, s, self.scorer.geometric(receiver[r], source_xy[s], diameter[s], hub[s]))
        kept = scale = None
        if inverse is not None:
            kept = inverse == 0
            scale = torch.where(kept, torch.ones_like(inverse), inverse)
        if self.encoder_gate:
            gate = torch.sigmoid(logit)
            return self._reduce(n_receivers, r, h, gate if w is None else gate * w, gated=True, scale=scale,
                                in_max=kept)
        if w is not None:
            logit = logit + torch.log(w.clamp_min(CONE_WEIGHT_FLOOR))
        if scale is not None:
            logit = logit + torch.log(scale)
        return self._reduce(n_receivers, r, h, w, logit=logit, sink=True, in_max=kept)

    def _cached_chunk(self, token: bool, n_receivers: int, r, index, inputs, w, log_w, sources, score_net=None):
        """`_chunk` from inputs computed beforehand (`_tier_cache`, `_farm_token_blocks`): the pair network
        (*token*: the farm tokens' `token_pair`) of *inputs* and the sources' states ``sources[index]``,
        weighed by *w* (None: hard cut-off) with its log *log_w* in the softmax score; *score_net*: `_reduce`'s."""
        network = self.token_pair if token else self.pair
        return self._reduce(n_receivers, r, network(torch.cat([inputs, sources[index]], dim=-1)), w, log_w,
                            score_net=score_net)

    def _reduce(self, n_receivers: int, r, h, w, log_w=None, logit=None, sink: bool = False, gated: bool = False,
                scale=None, in_max=None, score_net=None):
        """A block's contributions *h* reduced per receiver *r*: ``(sum or softmax numerator, max, peak,
        total, sum)`` (peak and total only for softmax, the last only with `sum_branch`, else None).
        *w*: None, or the pairs' soft cone weights; the max then has a floor of 0 and the softmax's
        peak starts at the sink's score 0 (*log_w*: log w clamped, computed here if None). *logit* (``factored``): the
        pairs' scores given (log w included), not `score` of *h*; *sink*: the peak starts at the sink's 0 without *w*.
        *gated* (``encoder_gate``): the sum of w h and the max with its floor, whatever the aggregation (*w* the gates).
        ``prune_explore`` (`_factored_chunk`): *scale*, the gated sum's extra factor per pair, and *in_max*, the pairs
        the max is over (None: all). *score_net*: None (`score`), or the network of the softmax scores
        (``decoder_pair``'s ``decoder_score``)."""
        soft = w is not None
        dim = h.shape[-1]
        h_w = h * w[:, None].to(h.dtype) if soft else h
        floor = 0.0 if soft else -1e4
        h_max = h_w if in_max is None else torch.where(in_max[:, None], h_w, floor)
        if h_max.dtype in (torch.float16, torch.bfloat16):  # the max scattered in fp32 under autocast: the half
            h_max = h_max.float()  # atomics of scatter_reduce and its backward took half a step (report/speed_120cone.md)
        peak_h = receiver_amax(h_max, r, n_receivers, floor)
        if self.summed or gated:
            h_sum = h_w if scale is None else h_w * scale[:, None].to(h.dtype)
            first = torch.zeros(n_receivers, dim, device=h.device, dtype=h.dtype).index_add_(0, r, h_sum)
            return first, peak_h, peak_h[:, :1], peak_h[:, :1], None
        score = (self.score if score_net is None else score_net)(h).squeeze(-1) if logit is None else logit
        if soft and logit is None:
            score = score + (torch.log(w.clamp_min(CONE_WEIGHT_FLOOR)) if log_w is None else log_w)
        start = 0.0 if soft or sink else torch.finfo(score.dtype).min
        peak = receiver_amax(score, r, n_receivers, start)
        weight = torch.exp(score - peak[r])  # fp32 under autocast, whatever h is
        weighted = h * weight[:, None]
        total = torch.zeros(n_receivers, device=h.device, dtype=weight.dtype).index_add_(0, r, weight)
        first = torch.zeros(n_receivers, dim, device=h.device, dtype=weighted.dtype).index_add_(0, r, weighted)
        plain = torch.zeros(n_receivers, dim, device=h.device, dtype=h.dtype).index_add_(0, r, h_w) \
            if self.sum_branch else None
        return first, peak_h, peak[:, None], total[:, None], plain

    def _tier_cache(self, receiver: torch.Tensor, receiver_sample: torch.Tensor, batch: dict, farms: dict,
                    cone, exclude_self: bool = False) -> tuple[list, list]:
        """``pair_tiers``: the near pairs' blocks ``(r, s, inputs, w, log w)`` (`_pair_inputs` concatenated,
        the weights `tier_pairs`'s) and the farm tokens' blocks ``(r, farm, inputs, w, log w)``
        (`token_inputs`), once per forward."""
        xy, diameter, hub = batch["turbine_xy"], batch["diameter"], batch["hub"]
        (r, s, w), (tr, tg, tw) = tier_pairs(receiver[:, :2], receiver_sample, xy, batch["turbine_sample"], diameter,
                                             farms["group"], farms["sample"], self.soft_cone, *cone, exclude_self)
        near, tokens = [], []
        for a in range(0, len(r), PAIR_CHUNK):
            rb, sb, wb = r[a:a + PAIR_CHUNK], s[a:a + PAIR_CHUNK], w[a:a + PAIR_CHUNK]
            near.append((rb, sb, torch.cat(self._pair_inputs(receiver, rb, sb, xy, diameter, hub), dim=-1), wb,
                         torch.log(wb.clamp_min(CONE_WEIGHT_FLOOR))))
        for a in range(0, len(tr), PAIR_CHUNK):
            rb, gb, wb = tr[a:a + PAIR_CHUNK], tg[a:a + PAIR_CHUNK], tw[a:a + PAIR_CHUNK]
            tokens.append((rb, gb, token_inputs(receiver, farms, rb, gb, self.pair_fourier), wb,
                           torch.log(wb.clamp_min(CONE_WEIGHT_FLOOR))))
        return near, tokens

    def _farm_states(self, state: torch.Tensor, farms: dict) -> torch.Tensor:
        """``pair_tiers``: ``(G, state)`` each farm's token state, `farm_pool` of the mean and the max of
        its turbines' states."""
        group, n = farms["group"], len(farms["count"])
        mean = torch.zeros(n, state.shape[-1], device=state.device, dtype=state.dtype).index_add_(0, group, state) \
            / farms["count"][:, None].to(state.dtype)
        peak = torch.full((n, state.shape[-1]), -math.inf, device=state.device, dtype=state.dtype).scatter_reduce(
            0, group[:, None].expand(-1, state.shape[-1]), state, "amax", include_self=True)
        return self.farm_pool(torch.cat([mean, peak], dim=-1))

    def _farm_token_blocks(self, points: torch.Tensor, point_sample: torch.Tensor, r: torch.Tensor, s: torch.Tensor,
                           batch: dict, farms: dict) -> list:
        """``farm_tokens``: blocks ``(r, farm, inputs, w, log w)`` of one token per point and farm of its sample, w = 1
        minus the mean over the farm's turbines of the point pairs' `cone_weight` (*r*, *s* the point cone's pairs; a
        turbine outside the cone counts 0), so a farm the point reads whole in its cone gives no token (w = 0, left
        out) and a farm beyond every cone a full one. Geometry only: w carries no gradient."""
        xy, diameter = batch["turbine_xy"], batch["diameter"]
        n_points, n_farms = len(points), len(farms["count"])
        with torch.no_grad():
            w = cone_weight(points[r, :2], xy[s], diameter[s], self.soft_cone, *self.point_cone,
                            round_up=self.round_upstream, round_fade=self.round_fade)
            covered = torch.zeros(n_points * n_farms, device=points.device, dtype=torch.float32).index_add_(
                0, r * n_farms + farms["group"][s], w.float()).view(n_points, n_farms) / farms["count"][None, :]
            weight = (1.0 - covered).clamp(0.0, 1.0) * (point_sample[:, None] == farms["sample"][None, :])
            tr, tg = torch.nonzero(weight > 0, as_tuple=True)
            tw = weight[tr, tg]
        return [(tr[a:a + PAIR_CHUNK], tg[a:a + PAIR_CHUNK],
                 token_inputs(points, farms, tr[a:a + PAIR_CHUNK], tg[a:a + PAIR_CHUNK], self.pair_fourier),
                 tw[a:a + PAIR_CHUNK], torch.log(tw[a:a + PAIR_CHUNK].clamp_min(CONE_WEIGHT_FLOOR)))
                for a in range(0, len(tr), PAIR_CHUNK)]

    def _tree_chunk(self, n_receivers: int, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, tree: dict,
                    rows: torch.Tensor):
        """``tree_theta``: one block of (point, node) pairs of `tree_pairs` reduced per receiver as `_chunk` reduces
        the decoder's (point, turbine) pairs, the node in the turbine's place (`turbine_tree`'s centre, mean diameter
        and hub, *rows* its pooled FiLM rows or state), the extent features through `tree_extent` into the first layer,
        and log(count) added to log w in the softmax score. Every input is a single turbine's for a single turbine."""
        xy, diameter, extent = tree["centre"], tree["diameter"], tree["extent"][s]
        inputs = torch.cat(self._pair_inputs(receiver, r, s, xy, diameter, tree["hub"]), dim=-1)
        p, d = receiver[r], diameter[s]
        shift = torch.cat([extent, tree_span(p[:, :2], tree["lo"][s], tree["hi"][s], d)], dim=-1) @ self.tree_extent
        if self.decoder_film is not None:
            h = film_layers(self.decoder_pair, inputs, rows[s], shift)
        else:
            h = self.decoder_pair[1:](self.decoder_pair[0](torch.cat([inputs, rows[s]], dim=-1)) + shift)
        w = cone_weight(p[:, :2], xy[s], d, self.soft_cone, *self.point_cone, round_up=self.round_upstream,
                        round_fade=self.round_fade)
        log_w = torch.log(w.clamp_min(CONE_WEIGHT_FLOOR)) + extent[:, 2]
        return self._reduce(n_receivers, r, h, w, log_w, score_net=self.decoder_score)

    def _tree_aggregate(self, points: torch.Tensor, point_sample: torch.Tensor, batch: dict,
                        state: torch.Tensor, own: torch.Tensor | None = None) -> torch.Tensor:
        """``tree_theta``: the decoder's aggregate at *points* over every turbine of their samples, the k-d tree's nodes
        (`turbine_tree`, once per call) read as `tree_pairs` opens them (`_tree_chunk`); *own* as `decode`'s."""
        tree = turbine_tree(batch)
        walk = tree_pairs_dual if self.tree_dual else tree_pairs
        r, s = walk(points[:, :2], point_sample, tree, self.tree_theta, self.tree_wake)
        if own is not None:
            r, s = drop_own_pairs(r, s, own, tree)
        rows = tree_pool(self._decoder_sources(state), tree)
        jobs = [(self._tree_chunk, (len(points), points, r[a:a + PAIR_CHUNK], s[a:a + PAIR_CHUNK], tree, rows))
                for a in range(0, len(r), PAIR_CHUNK)]
        return self._aggregate(points, len(points), r, s, tree["centre"], batch, rows, self.point_cone, decoder=True,
                               jobs=jobs)

    def _aggregate(self, receiver: torch.Tensor, n_receivers: int, r: torch.Tensor, s: torch.Tensor,
                   source_xy: torch.Tensor, batch: dict, state: torch.Tensor, cone, cached: list | None = None,
                   tokens: tuple | None = None, factored: tuple | None = None,
                   inverse: torch.Tensor | None = None, decoder: bool = False, jobs: list | None = None,
                   width: int | None = None) -> torch.Tensor:
        """``(n_receivers, 2 dim)``: the sources' contributions (sum or softmax, and max; with
        ``aggregation="sum_softmax"`` ``(n_receivers, 3 dim)``: sum, softmax and max).
        Pairs are processed in blocks of `PAIR_CHUNK`, each recomputed in the backward pass
        (checkpointing): only the per-receiver results are stored, not the pair network's
        activations (a batch of large scenes holds millions of pairs). *cone*: None (all pairs),
        the ``(upstream, lateral)`` D of the cone the pairs come from (faded out at its edges
        with ``soft_cone``) or (``learned_cone``) the pairs' weights ``(N,)``. *cached*: the pairs' blocks from
        `_tier_cache` (then *r* and *s* unused); *tokens*: ``(blocks, farm states)`` of the farm tokens
        (``pair_tiers``), aggregated with the pairs. *factored*: the round's ``(queries, keys)`` (`_factored_chunk`,
        *cone* then None or the kept pairs' cone weights), with the sink; with ``encoder_gate`` the gated sum and max,
        no sink; *inverse*: None, or the pairs' 0 (kept) or 1 / pi (explored, ``prune_explore``). *decoder*: the
        decoder's own pair network and score (``decoder_pair``). *jobs*: None, or the blocks given as (function,
        arguments), each returning `_reduce`'s tuple *width* wide (``decoder_form="separable"``, `_separable_chunk`)."""
        soft = cone if cone is not None and self.soft_cone > 0 else None
        summed = self.summed or factored is not None and bool(self.encoder_gate)  # blocks add up, no softmax
        if jobs is not None:  # the blocks given
            pass
        elif factored is not None:
            jobs = [(self._factored_chunk, (n_receivers, receiver, r[a:a + PAIR_CHUNK], s[a:a + PAIR_CHUNK], source_xy,
                                            batch["diameter"], batch["hub"], state, *factored,
                                            soft[a:a + PAIR_CHUNK] if soft is not None else None)
                     + ((inverse[a:a + PAIR_CHUNK],) if inverse is not None else ()))
                    for a in range(0, len(r), PAIR_CHUNK)]
        elif cached is None:
            jobs = [(self._chunk, (n_receivers, receiver, r[a:a + PAIR_CHUNK], s[a:a + PAIR_CHUNK], source_xy,
                                   batch["diameter"], batch["hub"], state,
                                   soft[a:a + PAIR_CHUNK] if torch.is_tensor(soft) else soft)
                     + ((True,) if decoder else ()))
                    for a in range(0, len(r), PAIR_CHUNK)]
        else:
            jobs = [(self._cached_chunk, (False, n_receivers, *block, state)) for block in cached]
        if tokens is not None:
            score_net = (self.decoder_score,) if decoder else ()  # farm_tokens: the decoder's score, as its pairs'
            jobs += [(self._cached_chunk, (True, n_receivers, *block, tokens[1]) + score_net) for block in tokens[0]]
        first = peak_h = peak = total = plain = None
        for chunk, args in jobs:
            if torch.is_grad_enabled() and CHECKPOINT:
                part = torch.utils.checkpoint.checkpoint(chunk, *args, use_reentrant=False)
            else:
                part = chunk(*args)
            if first is None:
                first, peak_h, peak, total, plain = part
                continue
            f2, m2, p2, t2, s2 = part
            peak_h = torch.maximum(peak_h, m2)
            if summed:
                first = first + f2
            else:  # merge softmax blocks: rescale both to the common peak
                new = torch.maximum(peak, p2)
                a1, a2 = torch.exp(peak - new), torch.exp(p2 - new)
                first, total, peak = first * a1 + f2 * a2, total * a1 + t2 * a2, new
                if self.sum_branch:
                    plain = plain + s2
        if first is None:  # no pairs at all
            dim = width or (self.decoder_pair if decoder else self.pair)[-1].out_features
            return torch.zeros(n_receivers, (3 if self.sum_branch else 2) * dim, device=receiver.device,
                               dtype=receiver.dtype)
        if not summed:
            if soft is not None or factored is not None:  # the sink: score 0 (each block's peak is at least 0), value 0
                total = total + torch.exp(-peak)
            first = first / total.clamp_min(1e-30)
        peak_h = torch.where(peak_h <= -1e4, torch.zeros_like(peak_h), peak_h)  # receivers with no source
        return torch.cat([first, peak_h] if plain is None else [plain, first, peak_h], dim=-1)

    def curve_summary(self, batch: dict) -> torch.Tensor:
        """``(C, curve_summary_size)``: the set encoder of the batch's C_T tables (``curves="set"``):
        each row (u, u / U_hub, C_T) and Fourier features of the first two through `curve_rows`,
        the mean and the max over the table's ``curve_count`` rows (the padding masked), and
        `curve_out`. U_hub: the sample's ws at 100 m times the log profile's factor at the hub.
        With ``curve_ratio=False`` the rows are (u, C_T) and Fourier features of u. ``curves="settf"``:
        `CurvePool`. ``curves="ratio_grid"``: C_T at r U_hub for r on `ratio_grid` (`table_interp`), U_hub as above.
        """
        if self.ratio_grid is not None:
            count = batch["curve_count"]
            width = int(count.max())
            ws, ct = batch["curve_ws"][:, :width], batch["curve_ct"][:, :width]
            u_hub = hub_speed(batch, batch["curve_sample"], batch["curve_hub"], self.hub_z0_ti)
            grid = torch.tensor(self.ratio_grid, device=ws.device, dtype=ws.dtype)
            slopes = pchip_slopes(ws.double(), ct.double(), count) if self.curve_interp_method == "pchip" else None
            return table_interp(ws, ct, count, u_hub[:, None] * grid, self.curve_interp_method, slopes)[0]
        if self.curve_pool is not None:
            return self.curve_pool(batch["curve_ws"], batch["curve_ct"], batch["curve_count"])
        features, valid = self._curve_row_features(batch)
        h = self.curve_rows(features)
        peak = h.masked_fill(~valid, float("-inf")).amax(1)
        if self.curve_pool_kind == "max":
            return self.curve_out(peak)
        mean = (h * valid).sum(1) / batch["curve_count"][:, None].to(h.dtype)
        return self.curve_out(torch.cat([mean, peak], dim=-1))

    def _curve_row_features(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """``curves="set"``: the C_T tables' row features ``(C, K, F)`` (u, u / U_hub, C_T and Fourier features of
        the first two; without u / U_hub with ``curve_ratio=False``) and their validity ``(C, K, 1)``."""
        ws, count = batch["curve_ws"], batch["curve_count"]
        if self.curve_ratio:
            hub = batch["curve_hub"]
            u_hub = hub_speed(batch, batch["curve_sample"], hub, self.hub_z0_ti)
            speeds = torch.stack([ws / CURVE_SPEED_SCALE, ws / u_hub[:, None] / CURVE_RATIO_SCALE], dim=-1)  # (C, K, 2)
        else:
            speeds = (ws / CURVE_SPEED_SCALE)[..., None]  # (C, K, 1)
        features = torch.cat([speeds, batch["curve_ct"][..., None], fourier(speeds, CURVE_LEVELS)], dim=-1)
        valid = (torch.arange(ws.shape[1], device=ws.device)[None, :] < count[:, None])[..., None]
        return features, valid

    def _curve_reader(self, batch: dict, summary: torch.Tensor | None = None):
        """The C_T tables read during the rounds (and after the last): returns state -> state, None without such a read.
        ``curves="lookup"``: the batch's row encodings, computed once, and each turbine's `CurveLookup` of its
        own table. ``curve_every_round``: the normalised state and the table's *summary* ``(C, summary)``
        through `curve_again`, added to the state. ``curve_conditional``: `CurveConditional`. ``curves="interp"``:
        `CurveInterp`."""
        if self.curve_again is not None:
            own = summary[batch["turbine_curve"]]
            return lambda state: state + self.curve_again(torch.cat([self.curve_again_norm(state), own], dim=-1))
        if self.curve_conditional is not None:
            return self.curve_conditional.reader(*self._curve_row_features(batch), batch["curve_count"],
                                                 batch["turbine_curve"])
        if self.curve_interp is not None:
            return self.curve_interp.reader(batch)
        if self.curve_lookup is None:
            return None
        u_hub = None
        if self.curve_lookup.ratio:
            u_hub = hub_speed(batch, batch["curve_sample"], batch["curve_hub"], self.hub_z0_ti)
        rows, padding = self.curve_lookup.rows(batch["curve_ws"], batch["curve_ct"], batch["curve_count"], u_hub)
        table = batch["turbine_curve"]
        counts = torch.bincount(table, minlength=rows.shape[0])
        order = torch.argsort(table, stable=True)
        slot = torch.empty_like(table)
        slot[order] = torch.arange(len(table), device=table.device) - torch.repeat_interleave(
            torch.cumsum(counts, 0) - counts, counts)
        width = int(counts.max())
        if self.curve_lookup.window is None:
            return lambda state: self.curve_lookup(state, rows, padding, table, slot, width)
        self.curve_lookup.window_reads = []  # this forward's reads
        ratio = batch["curve_ws"] / u_hub[:, None]
        return lambda state: self.curve_lookup(state, rows, padding, table, slot, width, ratio)

    def encode(self, batch: dict) -> torch.Tensor:
        """Turbine states ``(T, state)``. With ``curves="lookup"`` (or ``curve_every_round``,
        ``curve_conditional``) each turbine reads its C_T table at the start of every encoder round and
        once after the last; with ``lookup_once`` once, before the rounds. The round count, the tolerance stop and
        the trace: ``round_count``, ``round_tol``, ``round_trace`` (`__init__`)."""
        sample = batch["turbine_sample"]
        hub = batch["hub"]
        ti = batch["ti"][sample] if self.hub_z0_ti else None
        free = free_hub_ratio(hub, ti, self.hub_z0_ti)  # log profile at the hub over 100 m
        types, summary = batch["types"], None
        if self.curve_rows is not None or self.curve_pool is not None or self.ratio_grid is not None:
            summary = self.curve_summary(batch)
            types = torch.cat([types, summary[batch["turbine_curve"]]], dim=-1)
        inputs = [types, batch["flow"][sample], free[:, None]]
        if self.oracle_state:  # no rounds: the state network with PyWake's ratio, the C_T read at PyWake's speed
            ratio = batch["turbine_speed_ratio"]
            state = self.initial(torch.cat(inputs + [((ratio - 1.0) / ORACLE_RATIO_SCALE)[:, None]], dim=-1))
            return self.curve_interp.reader(batch, ratio)(state)
        state = self.initial(torch.cat(inputs, dim=-1))
        read = self._curve_reader(batch, summary)
        if self.lookup_once:  # the read state is the rounds' base
            state, read = read(state), None
        rounds = self.rounds if self.round_count is None else self.round_count
        tol, trace = self.round_tol, self.round_trace
        if (self.round_count is not None or tol > 0 or trace is not None) and self.encoder not in ("rounds",
                                                                                                  "rounds_global"):
            raise ValueError("round_count, round_tol and round_trace belong to the cone rounds")
        if (tol > 0 or trace is not None) and self.encoder != "rounds":
            raise ValueError("round_tol and round_trace need encoder='rounds'")
        if tol > 0 and self.curve_interp is None:
            raise ValueError("round_tol needs curves='interp' (its criterion is the speed ratio r)")
        if not rounds:
            return state if read is None else read(state)
        if self.encoder in ("transformer", "gps"):
            state = self._attention(batch, state, read)
            return state if read is None else read(state)
        if self.encoder == "transformer_rel":
            state = self._relative_attention(batch, state, read)
            return state if read is None else read(state)
        xy = batch["turbine_xy"]
        receiver = torch.cat([xy, hub[:, None]], dim=-1)
        cone = self.encoder_cone
        r = s = cached = tokens = farms = None
        if self.pair_tiers:
            farms = farm_summary(batch)
            cached, tokens = self._tier_cache(receiver, sample, batch, farms, cone, exclude_self=True)
        elif self.learned_cone is not None:  # cone: the pairs' weights
            r, s, cone = self._learned_pairs(xy, sample, batch["diameter"])
        elif self.factored is not None:  # the candidates and their geometric logits, once per forward
            candidates = self._factored_candidates(receiver, sample, batch)
        else:
            r, s = pairs(xy, sample, xy, sample, batch["diameter"], "cone", exclude_self=True, upstream=cone[0],
                         lateral=cone[1], round_up=self.encoder_round_pairs)
        base = x = y = state
        x_last = r_last = done = self.rounds_used = self.rounds_converged = self.round_last_change = None
        if tol > 0:
            scenes = len(batch["ws"])
            done = torch.zeros(scenes, dtype=torch.bool, device=x.device)
            self.rounds_used = torch.full((scenes,), rounds, dtype=torch.long, device=x.device)
        self.batch_rounds = rounds
        # round_grad_last: iterations k < rounds - cut (the reads of x_0 .. x_(rounds - cut - 1) and the rounds making
        # x_1 .. x_(rounds - cut)) without gradients, x_(rounds - cut) a constant; nothing of this when off or in eval
        cut = self.round_grad_last if self.round_grad_last and torch.is_grad_enabled() else None
        for k in range(rounds + 1):  # x = x_k, the state after k rounds
            with torch.set_grad_enabled(k >= rounds - cut) if cut else contextlib.nullcontext():
                if k == rounds and self.encoder == "rounds_global":
                    break
                # the sources' states (their wakes) after reading C_T
                y = x if read is None else read(x)
                r_now = None if self.curve_interp is None or tol <= 0 and trace is None else \
                    self.curve_interp.speed_ratio
                if trace is not None:
                    trace.append({"r": r_now, "size": x.detach().pow(2).mean(1).sqrt(),
                                  "change": None if x_last is None else (x - x_last).detach().pow(2).mean(1).sqrt()})
                if tol > 0 and k:
                    self.round_last_change = (r_now - r_last).abs()
                    largest = torch.zeros_like(done, dtype=r_now.dtype).scatter_reduce(
                        0, sample, self.round_last_change, "amax")
                    self.rounds_used[(largest < tol) & ~done] = k
                    done = done | (largest < tol)
                    if bool(done.all()):
                        self.batch_rounds = k
                        break
                if k == rounds:
                    break
                farm_tokens = (tokens, self._farm_states(y, farms)) if self.pair_tiers else None
                if self.factored is not None:
                    x_new = base + self.update(torch.cat([base, self._factored_round(receiver, batch, y, candidates)],
                                                         dim=-1))
                elif self.encoder_form:
                    x_new = base + self.update(torch.cat([base, self._encoder_aggregate(receiver, r, s, batch, y)],
                                                         dim=-1))
                else:
                    x_new = base + self.update(torch.cat([base, self._aggregate(receiver, len(xy), r, s, xy, batch, y,
                                                                                cone, cached, farm_tokens)], dim=-1))
                if self.round_damping != 1.0:  # (1 - beta) x_k + beta x_new
                    x_new = torch.lerp(x, x_new, self.round_damping)
                if done is not None:  # converged scenes held
                    x_new = torch.where(done[sample, None], x, x_new)
                x_last, x, r_last = x, x_new, r_now
        self.rounds_converged = done
        if self.encoder == "rounds_global":
            x = self._relative_attention(batch, x, read)
            return x if read is None else read(x)
        if self.factored is not None:
            self._factored_record(len(batch["ws"]))
        return y

    def _factored_candidates(self, receiver: torch.Tensor, sample: torch.Tensor, batch: dict) -> tuple:
        """``factored``: the encoder's candidate pairs ``(r, s)`` (every pair of a scene's turbines, self pairs
        excluded; ``candidates="cone"``: the encoder cone's, faded with ``soft_cone``), their cone weights (None for all
        pairs), geometric logits (`FactoredScorer.candidate_geometric`, log w added) and, when training with
        ``prune_explore_sampling="geometry"``, the exploration's sampling weights exp(-FACTORED_DISTANCE_PRIOR
        asinh(distance in D)) (x w; else None). Starts ``factored_stats``."""
        began = _clock(receiver.device)
        xy, diameter = batch["turbine_xy"], batch["diameter"]
        w = None
        if self.factored["candidates"] == "all":
            r, s = pairs(xy, sample, xy, sample, diameter, "all", exclude_self=True)
        else:
            r, s = pairs(xy, sample, xy, sample, diameter, "cone", exclude_self=True, upstream=self.encoder_cone[0],
                         lateral=self.encoder_cone[1])
            if self.soft_cone > 0:
                w = cone_weight(xy[r], xy[s], diameter[s], self.soft_cone, *self.encoder_cone)
        geometric = self.scorer.candidate_geometric(receiver, r, s, xy, diameter, batch["hub"])
        if w is not None:
            geometric += torch.log(w.clamp_min(CONE_WEIGHT_FLOOR))
        prior = None
        if self.training and self.prune_explore > 0 and self.prune_explore_sampling == "geometry":
            distance = ((xy[r] - xy[s]) / diameter[s, None]).norm(dim=-1)
            prior = torch.exp(-FACTORED_DISTANCE_PRIOR * torch.asinh(distance))
            if w is not None:
                prior = prior * w
        self.factored_stats = {"candidates": len(r), "kept": [], "scorer_seconds": _clock(receiver.device) - began,
                               "message_seconds": 0.0}
        if torch.is_grad_enabled() or self.factored_tally is not None:
            self.factored_stats["control"] = len(pairs(xy, sample, xy, sample, diameter, "cone", exclude_self=True)[0])
        return r, s, w, geometric, prior

    def _factored_round(self, receiver: torch.Tensor, batch: dict, state: torch.Tensor, candidates: tuple):
        """``factored``: one encoder round's messages ``(T, 2 dim)`` (``max="none"``: ``(T, dim)``, the softmax average
        alone) of the sources' *state*: its queries and keys, every candidate's logit, the kept pairs (`select_pairs`;
        every candidate without ``prune``; in training the mass rule eased by ``prune_ramp`` and the explored dropped
        pairs added, ``prune_explore``) through `_aggregate`. Adds the kept (and explored) pairs and the seconds to
        ``factored_stats``."""
        r, s, w, geometric, prior = candidates
        stats, n = self.factored_stats, len(state)
        began = _clock(state.device)
        q, k = self.scorer.query(state), self.scorer.key(state)
        inverse = None
        if self.prune and (self.prune_threshold > 0 or self.prune_topk > 0 or self.prune_mass > 0):
            mass = self.prune_mass
            if self.training and self.prune_ramp < 1.0 and mass > 0:  # the phased start: less mass dropped
                mass = 1.0 - (1.0 - mass) * self.prune_ramp
            keep = select_pairs(r, self.scorer.candidate_logits(q, k, r, s, geometric), n, self.prune_threshold,
                                self.prune_topk, mass, gated=bool(self.encoder_gate))
            if self.training and self.prune_explore > 0:  # some dropped pairs, weighted by 1 / pi
                dropped = ~keep
                drawn, inv = explore_pairs(r[dropped], prior[dropped] if prior is not None else None, n,
                                           self.prune_explore)
                extra = dropped.nonzero().squeeze(1)[drawn]
                kept = int(keep.sum())
                stats.setdefault("explored", []).append(len(extra))
                inverse = torch.cat([torch.zeros(kept, device=r.device, dtype=geometric.dtype),
                                     inv.to(geometric.dtype)])  # 0: kept, else 1 / pi >= 1
                r, s, w = (torch.cat([r[keep], r[extra]]), torch.cat([s[keep], s[extra]]),
                           torch.cat([w[keep], w[extra]]) if w is not None else None)
            else:
                r, s, w = r[keep], s[keep], w[keep] if w is not None else None
        stats["kept"].append(len(r) if inverse is None else kept)
        middle = _clock(state.device)
        messages = self._aggregate(receiver, n, r, s, batch["turbine_xy"], batch, state, w, factored=(q, k),
                                   inverse=inverse)
        stats["scorer_seconds"] += middle - began
        stats["message_seconds"] += _clock(state.device) - middle
        return messages[:, :self.pair[-1].out_features] if self.factored["max"] == "none" else messages

    def _factored_record(self, scenes: int) -> None:
        """``factored``: the last forward's ``factored_stats`` added to ``factored_tally`` (if set): forwards, scenes,
        rounds and pair-rounds (candidates, kept, the 20 / 10 D cone's) and the seconds."""
        if self.factored_tally is None:
            return
        stats, rounds = self.factored_stats, len(self.factored_stats["kept"])
        for key, value in (("forwards", 1), ("scenes", scenes), ("rounds", rounds),
                           ("candidates", stats["candidates"] * rounds), ("kept", sum(stats["kept"])),
                           ("control", stats["control"] * rounds), ("scorer_seconds", stats["scorer_seconds"]),
                           ("message_seconds", stats["message_seconds"])):
            self.factored_tally[key] = self.factored_tally.get(key, 0) + value

    def _relative_attention(self, batch: dict, state: torch.Tensor, read=None) -> torch.Tensor:
        """The `RelativeAttentionLayer`s over every pair of turbines of each sample (all pairs, no
        cone). Pair features of receiver i relative to source j: `relative_geometry` of i's hub
        from j and, with ``pair_fourier``, Fourier features of its asinh offset (the pair network's
        inputs with ``geometry="relative"``, whatever the decoder's geometry). *read*: None, or the
        C_T lookup before each layer (``curves="lookup"``)."""
        sample, xy, diameter, hub = batch["turbine_sample"], batch["turbine_xy"], batch["diameter"], batch["hub"]
        if bool((sample[1:] < sample[:-1]).any()):
            raise ValueError("the relative attention needs each sample's turbines contiguous (as `Samples.batch`)")
        receiver = torch.cat([xy, hub[:, None]], dim=-1)
        ends = torch.cumsum(torch.bincount(sample), 0).tolist()
        scenes = [(lo, hi) for lo, hi in zip([0] + ends[:-1], ends) if hi > lo]

        def features(a: int, b: int, lo: int, hi: int) -> torch.Tensor:
            m, n = b - a, hi - lo
            geometry = relative_geometry(receiver[a:b, None].expand(m, n, 3).reshape(-1, 3),
                                         xy[None, lo:hi].expand(m, n, 2).reshape(-1, 2),
                                         diameter[lo:hi].repeat(m), hub[lo:hi].repeat(m))
            if not self.pair_fourier:
                return geometry
            return torch.cat([geometry, fourier(geometry[:, :3] / PAIR_FOURIER_SCALE, self.pair_fourier)], dim=-1)

        for layer in self.relative_layers:
            if read is not None:
                state = read(state)
            state = layer(state, scenes, features)
        return state

    def _attention(self, batch: dict, state: torch.Tensor, read=None) -> torch.Tensor:
        """The transformer or GPS encoder over each sample's turbines (padded per sample). *read*:
        None, or the C_T lookup before each layer (``curves="lookup"``)."""
        sample, xy = batch["turbine_sample"], batch["turbine_xy"]
        n = int(sample.max()) + 1
        counts = torch.bincount(sample, minlength=n)
        centre = torch.zeros(n, 2, device=xy.device).index_add_(0, sample, xy) / counts[:, None]
        x = state + self.position_embed(fourier((xy - centre[sample]) / ABS_SCALE, ABS_LEVELS))
        order = torch.argsort(sample, stable=True)
        slot = torch.arange(len(sample), device=xy.device) - torch.repeat_interleave(
            torch.cumsum(counts, 0) - counts, counts)
        mask = torch.arange(int(counts.max()), device=x.device)[None, :] < counts[:, None]

        def dense_of(values: torch.Tensor):
            dense = torch.zeros(n, mask.shape[1], values.shape[-1], device=values.device, dtype=values.dtype)
            dense[sample[order], slot] = values[order]
            return dense, mask

        def back(dense: torch.Tensor) -> torch.Tensor:
            result = torch.empty(len(sample), dense.shape[-1], device=dense.device, dtype=dense.dtype)
            result[order] = dense[sample[order], slot]
            return result

        if self.transformer is not None:
            if read is None:
                return back(self.transformer(dense_of(x)[0], src_key_padding_mask=~mask))
            for layer in self.transformer.layers:  # no final norm: as the stack's own forward
                x = back(layer(dense_of(read(x))[0], src_key_padding_mask=~mask))
            return x
        edges = delaunay(xy, sample)
        offset = (xy[edges[1]] - xy[edges[0]]) / batch["diameter"][edges[0], None]
        edge_attr = self.edge_embed(torch.cat([torch.asinh(offset),
                                               fourier((xy[edges[1]] - xy[edges[0]]) / EDGE_SCALE, ABS_LEVELS)], -1))
        for layer in self.gps:
            if read is not None:
                x = read(x)
            x = layer(x, edges, edge_attr, dense_of, back)
        return x

    # cheaper decoders (9 Nov, the module's docstring) ----------------------------------------------------------------
    def _features_at(self, receiver: torch.Tensor, source_xy: torch.Tensor, diameter: torch.Tensor, hub: torch.Tensor,
                     levels: int) -> torch.Tensor:
        """``(N, RELATIVE_GEOMETRY + 6 levels)``: `relative_geometry` of the receivers ``(N, 3)`` from the sources (each
        row its own) and the Fourier features of its asinh offsets at *levels* levels (the selector's, the trunk's)."""
        geometry = relative_geometry(receiver, source_xy, diameter, hub)
        return torch.cat([geometry, fourier(geometry[:, :3] / PAIR_FOURIER_SCALE, levels)], dim=-1)

    def _point_cone(self, receiver_xy: torch.Tensor, source_xy: torch.Tensor, diameter: torch.Tensor) -> torch.Tensor:
        """The point pairs' `cone_weight` (``point_cone``: the cone or ``point_region``, faded over ``soft_cone``)."""
        return cone_weight(receiver_xy, source_xy, diameter, self.soft_cone, *self.point_cone)

    def _select_logit(self, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, batch: dict,
                      v: torch.Tensor) -> torch.Tensor:
        """``decoder_select``: the selector logits ``(N,)`` of the pairs, u(g) . v(s) + log w (*v*: `selector_state` of
        the turbines' states)."""
        xy, diameter, hub = batch["turbine_xy"], batch["diameter"], batch["hub"]
        u = self.selector(self._features_at(receiver[r], xy[s], diameter[s], hub[s], self.decoder_select["levels"]))
        w = self._point_cone(receiver[r, :2], xy[s], diameter[s])
        return (u * v[s]).sum(-1) + torch.log(w.clamp_min(CONE_WEIGHT_FLOOR))

    def _select(self, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, batch: dict,
                state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``decoder_select`` (route 1): the kept pairs ``(r, s)`` of the cone pairs *r*, *s*, those whose selector logit
        (`_select_logit`) is at least ln eps (every pair while not ``select_active``). The sink's score is 0, so a pair's
        softmax weight is below e^(its logit): the rule bounds the weight of every dropped pair the selector predicts
        right, with no pass per receiver and no sort. In training with ``select_fit`` also ``select_loss``: on
        `SELECT_FIT_PAIRS` cone pairs drawn at random, the squared error to the decoder's own logit (its softmax score
        plus log w, no gradient) where that is at least ln `SELECT_FIT_FLOOR`, else relu(selector - ln floor)^2. Sets
        ``select_stats`` (and adds to ``select_tally``)."""
        xy, diameter, hub = batch["turbine_xy"], batch["diameter"], batch["hub"]
        v = self.selector_state(state)
        self.select_loss = None
        if self.training and self.select_fit and len(r):
            pick = torch.randint(len(r), (min(SELECT_FIT_PAIRS, len(r)),), device=r.device)
            rf, sf = r[pick], s[pick]
            predicted = self._select_logit(receiver, rf, sf, batch, v)
            with torch.no_grad():
                own = self.decoder_pair is not None
                h = self._contributions(receiver, rf, sf, xy, diameter, hub, state, own)
                w = self._point_cone(receiver[rf, :2], xy[sf], diameter[sf])
                target = (self.decoder_score if own else self.score)(h).squeeze(-1) + \
                    torch.log(w.clamp_min(CONE_WEIGHT_FLOOR))
            floor = math.log(SELECT_FIT_FLOOR)
            self.select_loss = torch.where(target >= floor, (predicted - target) ** 2,
                                           torch.relu(predicted - floor) ** 2).mean()
        if self.select_active and len(r):
            with torch.no_grad():
                keep = torch.cat([self._select_logit(receiver, r[a:a + SCORE_CHUNK], s[a:a + SCORE_CHUNK], batch, v)
                                  >= math.log(self.decoder_select["eps"]) for a in range(0, len(r), SCORE_CHUNK)])
            kept_r, kept_s = r[keep], s[keep]
        else:
            kept_r, kept_s = r, s
        self.select_stats = {"pairs": len(r), "kept": len(kept_r)}
        if self.select_tally is not None:
            for key, value in (("forwards", 1), ("pairs", len(r)), ("kept", len(kept_r))):
                self.select_tally[key] = self.select_tally.get(key, 0) + value
        return kept_r, kept_s

    def _build_table(self, diameter: float, hub: float, xs: tuple, ys: tuple, zs: tuple, nodes: int) -> torch.Tensor:
        """``trunk_table``: the trunk of a source of *diameter* and *hub* height at the origin, on the grid of *nodes*
        uniform nodes per axis over (asinh dx, asinh dy) in *xs*, *ys* and *nodes* over asinh dz in *zs* (one node if
        the range is empty): ``(1, channels, z, y, x)``."""
        device = self.trunk[0].weight.device
        nz = 1 if zs[1] - zs[0] < 1e-6 else nodes
        gz, gy, gx = torch.meshgrid(torch.linspace(*zs, nz, device=device), torch.linspace(*ys, nodes, device=device),
                                    torch.linspace(*xs, nodes, device=device), indexing="ij")
        points = torch.stack([torch.sinh(gx) * diameter, torch.sinh(gy) * diameter, hub + torch.sinh(gz) * diameter],
                             dim=-1).reshape(-1, 3)
        table = torch.empty(self.trunk[-1].out_features, len(points), device=device)
        for a in range(0, len(points), TABLE_CHUNK):
            p = points[a:a + TABLE_CHUNK]
            table[:, a:a + len(p)] = self.trunk(self._features_at(
                p, torch.zeros(len(p), 2, device=device), torch.full((len(p),), diameter, device=device),
                torch.full((len(p),), hub, device=device), self.trunk_fourier)).t()
        return table.reshape(1, -1, nz, nodes, nodes)

    @staticmethod
    def _read_table(table: torch.Tensor, offset: torch.Tensor, xs: tuple, ys: tuple, zs: tuple) -> torch.Tensor:
        """Trilinear reads ``(N, channels)`` of a `_build_table` table at the asinh offsets *offset* ``(N, 3)``."""
        def unit(v, lo, hi):  # grid_sample's [-1, 1] (align_corners: the end nodes at -1 and 1)
            return 2.0 * (v - lo) / (hi - lo) - 1.0 if hi - lo >= 1e-6 else torch.zeros_like(v)
        grid = torch.stack([unit(offset[:, 0], *xs), unit(offset[:, 1], *ys), unit(offset[:, 2], *zs)], dim=-1)
        return nn.functional.grid_sample(table, grid[None, None, None], mode="bilinear", padding_mode="border",
                                         align_corners=True)[0, :, 0, 0].t()

    def _table_trunk(self, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, batch: dict) -> torch.Tensor:
        """``trunk_table`` (evaluation): the pairs' trunk ``(N, channels)`` read from one table per farm type (diameter
        and hub height, `_build_table`, trilinear `_read_table`): ``trunk_table`` nodes along asinh dx (from
        -``point_cone``'s upstream to `TABLE_DX_MAX_D` D) and asinh dy (to its half-width at `TABLE_DX_MAX_D`), offsets
        beyond read the nearest face, and along asinh dz over the type's pairs of the call. With every receiver of the
        call at one height the table has one dz node there (a map's or a box level's slice) and is kept in
        ``trunk_cache`` for the next calls."""
        nodes = self.trunk_table
        xy, diameter, hub = batch["turbine_xy"], batch["diameter"], batch["hub"]
        types, kind = torch.unique(torch.stack([diameter, hub], dim=-1), dim=0, return_inverse=True)
        d = diameter[s]
        offset = torch.asinh(torch.stack([(receiver[r, 0] - xy[s, 0]) / d, (receiver[r, 1] - xy[s, 1]) / d,
                                          (receiver[r, 2] - hub[s]) / d], dim=-1))
        upstream, lateral, spread = self.point_cone
        xs = (-math.asinh(upstream), math.asinh(TABLE_DX_MAX_D))
        ys = (-math.asinh(lateral + spread * TABLE_DX_MAX_D), math.asinh(lateral + spread * TABLE_DX_MAX_D))
        height = float(receiver[0, 2]) if len(receiver) and bool((receiver[:, 2] == receiver[0, 2]).all()) else None
        out = torch.empty(len(r), self.trunk[-1].out_features, device=receiver.device)
        kind = kind[s]
        for k, (dk, hk) in enumerate(types.tolist()):
            m = (kind == k).nonzero().squeeze(1)
            if not len(m):
                continue
            if height is not None:
                zs = (math.asinh((height - hk) / dk),) * 2
                key = (dk, hk, height, nodes)
                table = self.trunk_cache.get(key)
                if table is None:
                    table = self.trunk_cache[key] = self._build_table(dk, hk, xs, ys, zs, nodes)
            else:
                zs = (float(offset[m, 2].min()), float(offset[m, 2].max()))
                table = self._build_table(dk, hk, xs, ys, zs, nodes)
            out[m] = self._read_table(table, offset[m], xs, ys, zs)
        return out

    def _source_extra(self, head, state: torch.Tensor, batch: dict) -> torch.Tensor | None:
        """``trunk_stretch`` / ``trunk_condition``: per turbine ``(T, 3 + 2)`` its scales (s_x, s_y, s_z) =
        `STRETCH_MIN` + softplus(*head* (*state*) + `STRETCH_OFFSET`) and its conditions (C_T of the last read,
        `CONDITION_TI_SCALE` sqrt(ambient TI)), whichever are on; None with neither."""
        parts = []
        if self.trunk_stretch:
            parts.append(STRETCH_MIN + nn.functional.softplus(head(state) + STRETCH_OFFSET))
        if self.trunk_condition:
            ti = batch["ti"][batch["turbine_sample"]]
            parts.append(torch.stack([self.curve_interp.thrust, CONDITION_TI_SCALE * torch.sqrt(ti)], dim=-1))
        return torch.cat(parts, dim=-1) if parts else None

    def _offset_features(self, d: torch.Tensor, hub_d: torch.Tensor) -> torch.Tensor:
        """``trunk_stretch``: the trunk's geometry inputs of offsets *d* ``(N, 3)`` (D, stretched) from sources at hub
        height *hub_d* ``(N,)`` (D): `relative_geometry`'s columns with the receiver's height hub / D + dz, and the Fourier
        features of `_features_at`."""
        geometry = torch.cat([torch.asinh(d), d / 100.0, (hub_d + d[:, 2])[:, None], hub_d[:, None]], dim=-1)
        return torch.cat([geometry, fourier(geometry[:, :3] / PAIR_FOURIER_SCALE, self.trunk_fourier)], dim=-1)

    def _trunk_input(self, receiver: torch.Tensor, source_xy: torch.Tensor, diameter: torch.Tensor, hub: torch.Tensor,
                     extra: torch.Tensor | None) -> torch.Tensor:
        """The trunk's inputs of pairs (each row its own source): `_features_at`; with *extra* (the rows' sources'
        `_source_extra`) and ``trunk_stretch`` `_offset_features` of the offsets / (s_x, s_y, s_z), with
        ``trunk_condition`` the conditions appended."""
        if extra is None or not self.trunk_stretch:
            features = self._features_at(receiver, source_xy, diameter, hub, self.trunk_fourier)
        else:
            d = torch.stack([receiver[:, 0] - source_xy[:, 0], receiver[:, 1] - source_xy[:, 1], receiver[:, 2] - hub],
                            dim=-1) / diameter[:, None]
            features = self._offset_features(d / extra[:, :3], hub / diameter)
        return torch.cat([features, extra[:, -2:]], dim=-1) if extra is not None and self.trunk_condition else features

    def _build_table_nd(self, diameter: float, hub: float, xs: tuple, ys: tuple, zs: tuple, nodes: int,
                        nz: int, scale: float = 1.0) -> torch.Tensor:
        """``trunk_table`` with ``trunk_stretch`` / ``trunk_condition``: `_build_table`'s grid (*nz* nodes over asinh
        dz) in the source's stretched units (`_offset_features`) and with ``trunk_condition`` at every pair of condition
        nodes (`TABLE_CONDITION_NODES` each over `CONDITION_RANGES`, the first condition major): ``(C, channels, z, y,
        x)``, C the condition pairs (1 without)."""
        device = self.trunk[0].weight.device
        gz, gy, gx = torch.meshgrid(torch.linspace(*zs, nz, device=device), torch.linspace(*ys, nodes, device=device),
                                    torch.linspace(*xs, nodes, device=device), indexing="ij")
        offsets = scale * torch.stack([torch.sinh(gx), torch.sinh(gy), torch.sinh(gz)], dim=-1).reshape(-1, 3)
        combos = torch.cartesian_prod(*[torch.linspace(lo, hi, TABLE_CONDITION_NODES, device=device)
                                        for lo, hi in CONDITION_RANGES]) if self.trunk_condition else None
        table = torch.empty(1 if combos is None else len(combos), self.trunk[-1].out_features, len(offsets),
                            device=device)
        for a in range(0, len(offsets), TABLE_CHUNK):
            o = offsets[a:a + TABLE_CHUNK]
            if self.trunk_stretch:
                base = self._offset_features(o, torch.full((len(o),), hub / diameter, device=device))
            else:
                point = o * diameter + torch.tensor([0.0, 0.0, hub], device=device)
                base = self._features_at(point, torch.zeros(len(o), 2, device=device),
                                         torch.full((len(o),), diameter, device=device),
                                         torch.full((len(o),), hub, device=device), self.trunk_fourier)
            if combos is None:
                table[0, :, a:a + len(o)] = self.trunk(base).t()
                continue
            for c, value in enumerate(combos):
                table[c, :, a:a + len(o)] = self.trunk(torch.cat([base, value.expand(len(o), 2)], dim=-1)).t()
        return table.reshape(len(table), -1, nz, nodes, nodes)

    def _read_table_nd(self, table: torch.Tensor, offset: torch.Tensor, xs: tuple, ys: tuple, zs: tuple,
                       condition: torch.Tensor | None) -> torch.Tensor:
        """Reads ``(N, channels)`` of a `_build_table_nd` table at the asinh offsets *offset*: trilinear in each
        condition pair's table (`_read_table`) and with *condition* ``(N, 2)`` bilinear between the four condition pairs
        around it (clamped to `CONDITION_RANGES`)."""
        if condition is None:
            return self._read_table(table, offset, xs, ys, zs)
        n = TABLE_CONDITION_NODES
        lower, frac = [], []
        for j, (lo, hi) in enumerate(CONDITION_RANGES):
            f = ((condition[:, j] - lo) / (hi - lo) * (n - 1)).clamp(0.0, n - 1.0)
            i0 = f.floor().clamp(max=n - 2)
            lower.append(i0.long())
            frac.append(f - i0)
        key = lower[0] * n + lower[1]
        out = torch.zeros(len(offset), table.shape[1], device=offset.device)
        for k in torch.unique(key).tolist():
            m = (key == k).nonzero().squeeze(1)
            i, j = divmod(k, n)
            for di in (0, 1):
                for dj in (0, 1):
                    w = (frac[0][m] if di else 1.0 - frac[0][m]) * (frac[1][m] if dj else 1.0 - frac[1][m])
                    out[m] += w[:, None] * self._read_table(table[(i + di) * n + j + dj][None], offset[m], xs, ys, zs)
        return out

    def _table_trunk_nd(self, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, batch: dict,
                        extra: torch.Tensor | None) -> torch.Tensor:
        """`_table_trunk` with ``trunk_stretch`` / ``trunk_condition`` (*extra*: every turbine's `_source_extra`, None
        without) or the inference forms ``table_scale`` / ``table_exact``: the tables of `_build_table_nd` (the same
        ranges, asinh dz over the type's pairs of the call in `trunk_table` nodes, `TABLE_CONDITION_Z` with
        ``trunk_condition``, one at a single height; every axis asinh(d / ``table_scale``)), read at the pairs' offsets
        / their source's scales and at its conditions (`_read_table_nd`), and the pairs inside the ``table_exact`` box
        from the trunk. Built per call, no cache."""
        nodes = self.trunk_table
        xy, diameter, hub = batch["turbine_xy"], batch["diameter"], batch["hub"]
        types, kind = torch.unique(torch.stack([diameter, hub], dim=-1), dim=0, return_inverse=True)
        d = diameter[s]
        rel = torch.stack([(receiver[r, 0] - xy[s, 0]) / d, (receiver[r, 1] - xy[s, 1]) / d,
                           (receiver[r, 2] - hub[s]) / d], dim=-1)
        c = self.table_scale
        offset = torch.asinh((rel / extra[s, :3] if self.trunk_stretch else rel) / c)
        condition = extra[s, -2:] if self.trunk_condition else None
        upstream, lateral, spread = self.point_cone
        far = lateral + spread * TABLE_DX_MAX_D
        xs = (-math.asinh(upstream / c), math.asinh(TABLE_DX_MAX_D / c))
        ys = (-math.asinh(far / c), math.asinh(far / c))
        out = torch.empty(len(r), self.trunk[-1].out_features, device=receiver.device)
        kind = kind[s]
        for k, (dk, hk) in enumerate(types.tolist()):
            m = (kind == k).nonzero().squeeze(1)
            if not len(m):
                continue
            zs = (float(offset[m, 2].min()), float(offset[m, 2].max()))
            nz = 1 if zs[1] - zs[0] < 1e-6 else TABLE_CONDITION_Z if self.trunk_condition else nodes
            table = self._build_table_nd(dk, hk, xs, ys, zs, nodes, nz, c)
            out[m] = self._read_table_nd(table, offset[m], xs, ys, zs, None if condition is None else condition[m])
            del table
        if self.table_exact > 0:  # the near pairs from the trunk itself
            near = (rel.abs() <= self.table_exact).all(1).nonzero().squeeze(1)
            for a in range(0, len(near), SCORE_CHUNK):
                j = near[a:a + SCORE_CHUNK]
                out[j] = self.trunk(self._trunk_input(receiver[r[j]], xy[s[j]], diameter[s[j]], hub[s[j]],
                                                      None if extra is None else extra[s[j]]))
        return out

    def _source_rows(self, norm, branch, key, state: torch.Tensor, film=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Per turbine the separable form's source rows and the state its per-source heads read: with ``source_norm``
        that state is *norm* (*state*), else *state*; the rows are *branch* of it (K), with ``score_form="qk"`` *key*
        of it (`SCORE_RANK`) after them and with ``trunk_film`` *film* of it (the trunk's modulation) last."""
        source = state if norm is None else norm(state)
        rows = branch(source)
        rows = rows if key is None else torch.cat([rows, key(source)], dim=-1)
        return (rows if film is None else torch.cat([rows, film(source)], dim=-1)), source

    def _trunk_rows(self, trunk: nn.Sequential, x: torch.Tensor, rows: torch.Tensor) -> tuple:
        """The pairs' trunk rows of inputs *x* and their source rows *rows* (gathered per pair) without ``trunk_film``'s
        part: *trunk* (*x*) and *rows*, or with ``trunk_film`` each hidden layer's pre-activation z (1 + gamma) + beta,
        (gamma, beta) per hidden layer in the rows' last numbers."""
        if not self.trunk_film:
            return trunk(x), rows
        n = 2 * trunk[0].out_features * ((len(trunk) - 1) // 2)
        return film_layers(trunk, x, rows[:, -n:]), rows[:, :-n]

    def _pair_terms_scored(self, trunk: torch.Tensor, rows: torch.Tensor, w: torch.Tensor, score) -> tuple:
        """``decoder_form="separable"``: the pairs' h = t * b and score + log w from their trunk rows *trunk* and source
        rows *rows*: a . h (*score*), or with ``score_form="qk"`` q . k / sqrt(`SCORE_RANK`) (q and k the rows' last
        `SCORE_RANK` channels)."""
        k = self.decoder_rank
        if self.score_form == "qk":
            h = trunk[:, :k] * rows[:, :k]
            logit = (trunk[:, k:] * rows[:, k:]).sum(-1) / math.sqrt(SCORE_RANK)
        else:
            h = trunk * rows
            logit = score(h).squeeze(-1)
        return h, logit + torch.log(w.clamp_min(CONE_WEIGHT_FLOOR))

    def _separable_chunk(self, n_receivers: int, receiver, r, s, source_xy, diameter, hub, branch, trunk=None,
                         extra=None):
        """``decoder_form="separable"``: one block, h = t(g) * b(s) (*branch*: every turbine's source rows,
        `_source_rows`; *trunk*: None, or the block's t given, `_table_trunk`; *extra*: None, or every turbine's
        `_source_extra`), the score (`_pair_terms_scored`), reduced per receiver with the sink (`_reduce`)."""
        rows = branch[s]
        if trunk is None:
            trunk, rows = self._trunk_rows(self.trunk, self._trunk_input(receiver[r], source_xy[s], diameter[s], hub[s],
                                                                       None if extra is None else extra[s]), rows)
        w = self._point_cone(receiver[r, :2], source_xy[s], diameter[s])
        if self.hybrid_gauss is not None:  # the near share (`_hybrid_near`)
            w = w * self._hybrid_near(receiver[r, :2], source_xy[s], diameter[s]).to(w.dtype)
        h, logit = self._pair_terms_scored(trunk, rows, w, self.separable_score)
        return self._reduce(n_receivers, r, h, w, logit=logit, sink=True)

    def _encoder_chunk(self, n_receivers: int, receiver, r, s, source_xy, diameter, hub, branch, extra=None):
        """``encoder_form="separable"``: one block of encoder pairs, h = t_enc(g) * b_enc(s) (*branch*: every turbine's
        encoder source rows; *extra* as `_separable_chunk`'s), the score (`_pair_terms_scored`) with w the encoder
        cone's, reduced per receiver with the sink (`_reduce`)."""
        trunk, rows = self._trunk_rows(self.encoder_trunk, self._trunk_input(
            receiver[r], source_xy[s], diameter[s], hub[s], None if extra is None else extra[s]), branch[s])
        w = cone_weight(receiver[r, :2], source_xy[s], diameter[s], self.soft_cone, *self.encoder_cone)
        h, logit = self._pair_terms_scored(trunk, rows, w, self.encoder_score)
        return self._reduce(n_receivers, r, h, w, logit=logit, sink=True)

    def _encoder_aggregate(self, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, batch: dict,
                           state: torch.Tensor) -> torch.Tensor:
        """``encoder_form="separable"``: one round's messages ``(T, update inputs - state)``, `encoder_expand` of the
        softmax average (with the sink) and the max of h over the encoder cone's pairs (`_encoder_chunk`)."""
        xy, diameter, hub = batch["turbine_xy"], batch["diameter"], batch["hub"]
        branch, source = self._source_rows(self.encoder_source_norm, self.encoder_branch, self.encoder_key, state,
                                           self.encoder_film)
        n = len(receiver)
        extra = self._source_extra(self.encoder_stretch, source, batch)
        jobs = [(self._encoder_chunk, (n, receiver, r[a:a + PAIR_CHUNK], s[a:a + PAIR_CHUNK], xy, diameter, hub, branch)
                 + ((extra,) if extra is not None else ())) for a in range(0, len(r), PAIR_CHUNK)]
        return self.encoder_expand(self._aggregate(receiver, n, r, s, xy, batch, state, self.encoder_cone, jobs=jobs,
                                                   width=self.decoder_rank))

    def _pair_terms(self, trunk, branch, w) -> torch.Tensor:
        """``decoder_form="separable_sum"``: the pair terms ``(N, 2K + 1)`` (*trunk*, *branch* ``(N, 2K + 1)`` the
        pairs' t and b, *w* their weights): [a t_avg b_avg (K), a (1), w t_sum b_sum (K)] with
        a = w exp(bound(t_tau) + bound(b_beta)) (`soft_bound`), the channels' order of the convolution form."""
        k = self.decoder_rank
        a = w * torch.exp(soft_bound(trunk[:, 2 * k]) + soft_bound(branch[:, 2 * k]))
        return torch.cat([a[:, None] * trunk[:, :k] * branch[:, :k], a[:, None],
                          w[:, None] * trunk[:, k:2 * k] * branch[:, k:2 * k]], dim=-1)

    def _sum_terms(self, n_receivers: int, r, trunk, branch, w) -> tuple:
        """``decoder_form="separable_sum"``: a block's sums per receiver *r* of its `_pair_terms`: N = sum a t_avg b_avg
        ``(n, K)``, D = sum a ``(n, 1)`` and S = sum w t_sum b_sum ``(n, K)``."""
        k = self.decoder_rank
        total = torch.zeros(n_receivers, 2 * k + 1, device=w.device, dtype=trunk.dtype).index_add_(
            0, r, self._pair_terms(trunk, branch, w))
        return total[:, :k], total[:, k:k + 1], total[:, k + 1:]

    def _sum_chunk(self, n_receivers: int, receiver, r, s, source_xy, diameter, hub, branch, trunk=None):
        """``decoder_form="separable_sum"``: one block's `_sum_terms` (*trunk* as `_separable_chunk`'s), w the cone's."""
        if trunk is None:
            trunk = self.trunk(self._features_at(receiver[r], source_xy[s], diameter[s], hub[s], self.trunk_fourier))
        return self._sum_terms(n_receivers, r, trunk, branch[s], self._point_cone(receiver[r, :2], source_xy[s],
                                                                                diameter[s]))

    def _mesh_chunk(self, n_receivers: int, receiver, r, s, source_xy, diameter, hub, branch):
        """``conv_mesh`` (evaluation, "separable_sum"): one block in the P3M form that the convolution on a mesh computes
        (``conv_mesh``: ``origin`` and ``spacing``, (x, y) m, and ``near``, the box of `near_window`, default
        `NEAR_BOX`): each pair's term x phi exactly (the near pairs), plus its term x (1 - phi) with the source spread
        onto the four mesh nodes around it (bilinear weights), each read at the receiver's offset from its node (the
        far part, which the FFT form sums at gridded receivers). The terms use `_sum_terms` with the weights so
        scaled."""
        mesh, k = self.conv_mesh, self.trunk_fourier
        box = tuple(mesh.get("near", NEAR_BOX))
        p, d, h, b = receiver[r], diameter[s], hub[s], branch[s]
        phi = near_window((p[:, 0] - source_xy[s, 0]) / d, (p[:, 1] - source_xy[s, 1]) / d, box)
        near = (phi > 0).nonzero().squeeze(1)
        parts = self._sum_terms(n_receivers, r[near], self.trunk(self._features_at(
            p[near], source_xy[s[near]], d[near], h[near], k)), b[near],
            self._point_cone(p[near, :2], source_xy[s[near]], d[near]) * phi[near])
        origin = torch.tensor(mesh["origin"], device=p.device, dtype=p.dtype)
        spacing = torch.tensor(mesh["spacing"], device=p.device, dtype=p.dtype)
        u = (source_xy[s] - origin) / spacing
        base = u.floor()
        frac = u - base
        for cx in (0, 1):
            for cy in (0, 1):
                omega = (frac[:, 0] if cx else 1.0 - frac[:, 0]) * (frac[:, 1] if cy else 1.0 - frac[:, 1])
                node = origin + (base + torch.tensor([cx, cy], device=p.device, dtype=p.dtype)) * spacing
                far = 1.0 - near_window((p[:, 0] - node[:, 0]) / d, (p[:, 1] - node[:, 1]) / d, box)
                w = self._point_cone(p[:, :2], node, d) * far * omega
                terms = self._sum_terms(n_receivers, r, self.trunk(self._features_at(p, node, d, h, k)), b, w)
                parts = tuple(x + y for x, y in zip(parts, terms))
        return parts

    def _separable_aggregate(self, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, batch: dict,
                             state: torch.Tensor) -> torch.Tensor:
        """``decoder_form``: the readout's inputs ``(n, 2 dim)``, `expand` of the 2K aggregated numbers. "separable":
        the softmax average (with the sink) and the max of h over the pairs (`_separable_chunk` through `_aggregate`);
        "separable_sum": N / (1 + D) and asinh(S) (`_sum_terms`; ``conv_mesh``: `_mesh_chunk`). In evaluation with
        ``trunk_table`` the trunk read from tables (`_table_trunk`, `_table_trunk_nd` with ``trunk_stretch`` /
        ``trunk_condition``; not with ``conv_mesh``)."""
        xy, diameter, hub = batch["turbine_xy"], batch["diameter"], batch["hub"]
        n, k = len(receiver), self.decoder_rank
        branch, source = self._source_rows(self.source_norm, self.branch, self.key, state, self.film)
        extra = self._source_extra(self.stretch, source, batch)
        evaluating = not torch.is_grad_enabled()
        if evaluating and self.trunk_table and self.trunk_film:
            raise NotImplementedError("trunk_film: the trunk depends on the source, so it has no tables")
        mesh = evaluating and self.conv_mesh is not None and self.decoder_form == "separable_sum"
        plain = extra is None and self.table_scale == 1.0 and not self.table_exact  # `_table_trunk`'s form
        trunk = (self._table_trunk(receiver, r, s, batch) if plain else
                 self._table_trunk_nd(receiver, r, s, batch, extra)) if evaluating and self.trunk_table and not mesh \
            else None
        chunk = self._separable_chunk if self.decoder_form == "separable" else self._mesh_chunk if mesh else \
            self._sum_chunk
        jobs = [(chunk, (n, receiver, r[a:a + PAIR_CHUNK], s[a:a + PAIR_CHUNK], xy, diameter, hub, branch)
                 + ((trunk[a:a + PAIR_CHUNK],) if trunk is not None else ())
                 + (((None,) if trunk is None else ()) + (extra,) if extra is not None else ()))
                for a in range(0, len(r), PAIR_CHUNK)]
        if self.decoder_form == "separable":
            return self.expand(self._aggregate(receiver, n, r, s, xy, batch, state, self.point_cone, jobs=jobs,
                                               width=k))
        num = torch.zeros(n, k, device=receiver.device)
        den, plain = torch.zeros(n, 1, device=receiver.device), torch.zeros(n, k, device=receiver.device)
        for function, args in jobs:
            if torch.is_grad_enabled() and CHECKPOINT:
                part = torch.utils.checkpoint.checkpoint(function, *args, use_reentrant=False)
            else:
                part = function(*args)
            num, den, plain = num + part[0], den + part[1], plain + part[2]
        return self.expand(torch.cat([num / (1.0 + den), torch.asinh(plain)], dim=-1))

    # the gated decoder (10 Nov, the module's docstring) ----------------------------------------------------------------
    def _gate_logit(self, receiver: torch.Tensor, source_xy: torch.Tensor, diameter: torch.Tensor, hub: torch.Tensor,
                    code: torch.Tensor) -> torch.Tensor:
        """``decoder_gate``: the gate logits ``(N,)`` of pairs, each row its receiver ``(N, 3)``, its source and the
        source's code ``(N, code)``: the gate network of `_features_at` and the code, minus `GATE_DISTANCE_PRIOR` x
        asinh of the horizontal distance in D."""
        features = self._features_at(receiver, source_xy, diameter, hub, self.decoder_gate["levels"])
        d = features[:, 3:5] * 100.0  # dx, dy in D
        distance = torch.sqrt((d * d).sum(-1))
        return self.gate(torch.cat([features, code], dim=-1)).squeeze(-1) - GATE_DISTANCE_PRIOR * torch.asinh(distance)

    def _gates(self, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, source_xy: torch.Tensor,
               diameter: torch.Tensor, hub: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
        """``decoder_gate``: the pairs' gates ``(N,)``, sigmoid(`_gate_logit`) x the point cone's fade weight (*code*:
        every turbine's)."""
        logit = self._gate_logit(receiver[r], source_xy[s], diameter[s], hub[s], code[s])
        return torch.sigmoid(logit) * self._point_cone(receiver[r, :2], source_xy[s], diameter[s])

    def _gate_chunk(self, n_receivers: int, receiver, r, s, source_xy, diameter, hub, state, code, gate=None):
        """``decoder_gate``: one block's gated sum per receiver ``(n, dim)``, the pairs' gates x the decoder's pair
        network's messages scaled to unit root mean square (*gate*: the block's gates given, else `_gates` here, with
        their gradients)."""
        if gate is None:
            gate = self._gates(receiver, r, s, source_xy, diameter, hub, code)
        h = self.gate_pair(torch.cat(self._pair_inputs(receiver, r, s, source_xy, diameter, hub) + [state[s]], dim=-1))
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + GATE_NORM_EPS)
        return torch.zeros(n_receivers, h.shape[-1], device=h.device, dtype=h.dtype).index_add_(
            0, r, h * gate[:, None].to(h.dtype))

    def _gate_record(self, n_receivers: int, r: torch.Tensor, kept_r: torch.Tensor, dropped) -> None:
        """``decoder_gate``: ``gate_stats`` of a decode with cone pairs' receivers *r* and kept pairs' *kept_r*, and
        with ``gate_tally`` its sums: decodes, cone pairs, kept pairs, points with cone pairs, their kept shares' sum
        and histogram (`GATE_SHARE_BINS` bins over 0 to 1), the largest kept and cone pairs of a point, the largest
        dropped share of a point's gate sum (*dropped*: `gate_select`'s, None without a selection) and with
        ``gate_topk`` the points at the cap."""
        self.gate_stats = {"pairs": len(r), "kept": len(kept_r)}
        tally = self.gate_tally
        if tally is None:
            return
        cone, kept = torch.bincount(r, minlength=n_receivers), torch.bincount(kept_r, minlength=n_receivers)
        has = cone > 0
        share = kept[has].double() / cone[has]
        histogram = torch.histc(share, bins=GATE_SHARE_BINS, min=0.0, max=1.0).cpu()
        for key, value in (("decodes", 1), ("pairs", len(r)), ("kept", len(kept_r)), ("points", int(has.sum())),
                           ("share_sum", float(share.sum())), ("histogram", histogram),
                           ("capped", int((kept >= self.gate_topk).sum()) if self.gate_topk else 0)):
            tally[key] = tally.get(key, 0) + value
        for key, value in (("kept_max", int(kept.max()) if n_receivers else 0),
                           ("cone_max", int(cone.max()) if n_receivers else 0),
                           ("dropped_max", float(dropped.max()) if dropped is not None and len(dropped) else 0.0)):
            tally[key] = max(tally.get(key, 0), value)

    def _gated_aggregate(self, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, batch: dict,
                         state: torch.Tensor) -> torch.Tensor:
        """``decoder_gate``: the readout's inputs ``(n, dim)``, asinh of the gated sum of the messages over the cone
        pairs *r*, *s* (`_gate_chunk`, checkpointed blocks as `_aggregate`'s). With ``gate_mass`` below 1 (or the cap
        ``gate_topk``) the gates of every cone pair first, without gradients, then only the kept pairs (`gate_select`)
        through the pair network: in evaluation with those gates, with gradients their gates computed again in the
        blocks."""
        xy, diameter, hub = batch["turbine_xy"], batch["diameter"], batch["hub"]
        n = len(receiver)
        code = self.gate_code(state)
        gate = dropped = None
        cone_r = r
        if (self.gate_mass < 1.0 or self.gate_topk > 0) and len(r):
            with torch.no_grad():
                gate = torch.cat([self._gates(receiver, r[a:a + SCORE_CHUNK], s[a:a + SCORE_CHUNK], xy, diameter, hub,
                                              code) for a in range(0, len(r), SCORE_CHUNK)])
                keep, dropped = gate_select(r, gate, n, self.gate_mass, self.gate_topk)
            r, s = r[keep], s[keep]
            gate = gate[keep] if not torch.is_grad_enabled() else None
        self._gate_record(n, cone_r, r, dropped)
        total = None
        for a in range(0, len(r), PAIR_CHUNK):
            args = (n, receiver, r[a:a + PAIR_CHUNK], s[a:a + PAIR_CHUNK], xy, diameter, hub, state, code) + (
                (gate[a:a + PAIR_CHUNK],) if gate is not None else ())
            if torch.is_grad_enabled() and CHECKPOINT:
                part = torch.utils.checkpoint.checkpoint(self._gate_chunk, *args, use_reentrant=False)
            else:
                part = self._gate_chunk(*args)
            total = part if total is None else total + part
        if total is None:  # no pairs at all
            return torch.zeros(n, self.gate_pair[-1].out_features, device=receiver.device, dtype=receiver.dtype)
        return torch.asinh(total)

    def _point_aggregate(self, batch: dict, state: torch.Tensor, points: torch.Tensor,
                         point_sample: torch.Tensor, own: torch.Tensor | None = None) -> torch.Tensor:
        """The readout's inputs from the sources at *points* ``(P, 3)`` (the aggregate, without the flow and height);
        *own* as `decode`'s."""
        if own is not None and (self.pair_tiers or self.decoder_region is not None or self.farm_tokens
                                or self.conv_mesh is not None
                                or (self.fast_decoder is not None and self.fast_decoder.get("farm"))):
            raise NotImplementedError("decode own: the pairs alone carry each turbine here (no pair_tiers, "
                                      "decoder_region, farm_tokens, conv_mesh or gauss's farm terms)")
        if self.tree_theta:  # every turbine through the k-d tree's groups
            return self._tree_aggregate(points, point_sample, batch, state, own)
        if self.fast_tree:  # the fast decoders, every turbine through the k-d tree's groups
            return self._fast_tree_aggregate(points, point_sample, batch, state, own)
        cone = (self.point_cone if self.point_region is not None else (self.upstream_d, self.lateral_d)) \
            if self.reach == "cone" else None
        r = s = cached = farm_tokens = None
        if self.pair_tiers:
            farms = farm_summary(batch)
            cached, tokens = self._tier_cache(points, point_sample, batch, farms, cone)
            farm_tokens = (tokens, self._farm_states(state, farms))
        elif self.decoder_region is not None:  # the trained regions' pairs and their weights (`_region_pairs`)
            r, s, cone = self._region_pairs(points, point_sample, batch)
        else:
            upstream, lateral, spread = self.point_cone
            if self.conv_mesh is not None and self.decoder_form == "separable_sum" and not torch.is_grad_enabled():
                # the P3M form: also the pairs whose source's mesh nodes reach the receiver (`_mesh_chunk`)
                margin = math.hypot(*self.conv_mesh["spacing"]) / float(batch["diameter"].min())
                upstream, lateral = upstream + margin, lateral + margin
            r, s = pairs(points[:, :2], point_sample, batch["turbine_xy"], batch["turbine_sample"], batch["diameter"],
                         self.reach, upstream=upstream, lateral=lateral, spread=spread, round_up=self.round_pairs)
            if own is not None:
                r, s = drop_own_pairs(r, s, own)
            if self.farm_tokens:
                farms = farm_summary(batch)
                farm_tokens = (self._farm_token_blocks(points, point_sample, r, s, batch, farms),
                               self._farm_states(state, farms))
        if self.fast_decoder is not None and self.fast_decoder["form"] == "embed":
            aggregated = self._embed_aggregate(points, r, s, batch, state, cone)
        elif self.fast_decoder is not None and self.fast_decoder["form"] == "gauss":
            aggregated = self._gauss_aggregate(points, r, s, batch, state, cone)
            if self.fast_decoder.get("farm"):  # the farm-scale terms beside the turbines'
                aggregated = torch.cat([aggregated, self._farm_aggregate(points, point_sample, batch, state)], dim=-1)
        elif self.decoder_gate is not None:
            aggregated = self._gated_aggregate(points, r, s, batch, state)
        elif self.decoder_form and self.hybrid_gauss is not None:  # near: the separable message, far: gauss's terms
            near_share = self._hybrid_near(points[r, :2], batch["turbine_xy"][s], batch["diameter"][s])
            near, distant = near_share > HYBRID_SKIP, near_share < 1.0 - HYBRID_SKIP
            aggregated = torch.cat([self._separable_aggregate(points, r[near], s[near], batch, state).float(),
                                    self._gauss_aggregate(points, r[distant], s[distant], batch, state, cone,
                                                          weight=1.0 - near_share[distant])], dim=-1)
        elif self.decoder_form:
            aggregated = self._separable_aggregate(points, r, s, batch, state)
        else:
            if self.decoder_select is not None:
                r, s = self._select(points, r, s, batch, state)
            aggregated = self._aggregate(points, len(points), r, s, batch["turbine_xy"], batch,
                                         self._decoder_sources(state), cone, cached, farm_tokens,
                                         decoder=self.decoder_pair is not None)
        return aggregated

    def _fast_tree_aggregate(self, points: torch.Tensor, point_sample: torch.Tensor, batch: dict,
                             state: torch.Tensor, own: torch.Tensor | None = None) -> torch.Tensor:
        """``fast_tree``: the fast decoder's aggregate at *points* over every turbine of their samples, `turbine_tree`'s
        nodes read as `tree_pairs` opens them: gauss's terms of the groups (`_gauss_aggregate` with *tree*, then the farm
        terms if on) or the separable form's (`_separable_tree_chunk`); *own* as `decode`'s."""
        tree = turbine_tree(batch)
        walk = tree_pairs_dual if self.tree_dual else tree_pairs
        r, s = walk(points[:, :2], point_sample, tree, self.fast_tree)
        if own is not None:
            r, s = drop_own_pairs(r, s, own, tree)
        n = len(points)
        if self.fast_decoder is not None:
            aggregated = self._gauss_aggregate(points, r, s, batch, state, (self.upstream_d, self.lateral_d), tree=tree)
            if self.fast_decoder.get("farm"):
                aggregated = torch.cat([aggregated, self._farm_aggregate(points, point_sample, batch, state)], dim=-1)
            return aggregated
        branch, _ = self._source_rows(self.source_norm, self.branch, self.key, state, self.film)
        rows = tree_pool(branch, tree)
        jobs = [(self._separable_tree_chunk, (n, points, r[a:a + PAIR_CHUNK], s[a:a + PAIR_CHUNK], tree, rows))
                for a in range(0, len(r), PAIR_CHUNK)]
        return self.expand(self._aggregate(points, n, r, s, tree["centre"], batch, state, self.point_cone, jobs=jobs,
                                           width=self.decoder_rank))

    def _separable_tree_chunk(self, n_receivers: int, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor,
                              tree: dict, rows: torch.Tensor):
        """``fast_tree``, decoder_form="separable": one block of (point, node) pairs as `_separable_chunk`'s (point,
        turbine) pairs, the node in the turbine's place (centroid, mean D and hub, *rows* its pooled source rows), the
        extent features through `fast_tree_extent` into the trunk's first layer and log(count) added to the score."""
        xy, diameter, hub, extent = tree["centre"], tree["diameter"], tree["hub"], tree["extent"][s]
        p, d = receiver[r], diameter[s]
        x = self._trunk_input(p, xy[s], d, hub[s], None)
        shift = torch.cat([extent, tree_span(p[:, :2], tree["lo"][s], tree["hi"][s], d)], dim=-1) \
            @ self.fast_tree_extent
        if self.trunk_film:
            k = 2 * self.trunk[0].out_features * ((len(self.trunk) - 1) // 2)
            trunk, own = film_layers(self.trunk, x, rows[s, -k:], shift), rows[s, :-k]
        else:
            trunk, own = self.trunk[1:](self.trunk[0](x) + shift), rows[s]
        w = self._point_cone(p[:, :2], xy[s], d)
        h, logit = self._pair_terms_scored(trunk, own, w, self.separable_score)
        return self._reduce(n_receivers, r, h, w, logit=logit + extent[:, 2].to(logit.dtype), sink=True)

    def _embed_chunk(self, n_receivers: int, receiver, r, s, source_xy, diameter, hub, rows, cone):
        """``fast_decoder`` "embed": one block of pairs, h = W GELU(z(g) (1 + gamma_j) + beta_j) with z the geometry's
        network (`embed_net`) and the source's FiLM *rows*, reduced with the softmax (its sink) and the max."""
        g = relative_geometry(receiver[r], source_xy[s], diameter[s], hub[s])
        z = self.embed_net(torch.cat([g, fourier(g[:, :3] / PAIR_FOURIER_SCALE, self._embed_levels)], dim=-1))
        width = z.shape[-1]
        h = self.embed_out(nn.functional.gelu(z * (1.0 + rows[s, :width]) + rows[s, width:]))
        w = cone_weight(receiver[r, :2], source_xy[s], diameter[s], self.soft_cone, *cone,
                        round_up=self.round_upstream, round_fade=self.round_fade)
        return self._reduce(n_receivers, r, h, w, score_net=self.embed_score)

    @property
    def _embed_levels(self) -> int:
        return int(self.fast_decoder.get("levels", EMBED_LEVELS))

    def _embed_aggregate(self, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, batch: dict,
                         state: torch.Tensor, cone) -> torch.Tensor:
        """``fast_decoder`` "embed": the softmax average and the max of the pairs' h (`_embed_chunk`), ``(P, 2K)``."""
        rows = self.embed_film(self.embed_norm(state))
        xy, diameter, hub = batch["turbine_xy"], batch["diameter"], batch["hub"]
        jobs = [(self._embed_chunk, (len(receiver), receiver, r[a:a + PAIR_CHUNK], s[a:a + PAIR_CHUNK], xy, diameter,
                                     hub, rows, cone)) for a in range(0, len(r), PAIR_CHUNK)]
        return self._aggregate(receiver, len(receiver), r, s, xy, batch, state, cone, jobs=jobs,
                               width=self.embed_out.out_features)

    def _gauss_parameters(self, state: torch.Tensor) -> torch.Tensor:
        """``fast_decoder`` "gauss": per turbine ``(T, 5 G + 2)``: per component the deficit and TI amplitudes, the
        width at the rotor (D), its growth (D per D) and the TI's width over the deficit's, then the blockage strength
        and core (D); widths, growths and the core within e^(+-`GAUSS_LOG_RANGE`) of their starts. With ``extended``
        ``(T, 8 G + 2)``: then per component the wake centre's lateral and vertical drift (`GAUSS_DRIFT` x raw, D per D
        of softplus(dx)) and the amplitude's decay exponent (2 + `GAUSS_POWER` tanh(raw / `GAUSS_POWER`)). With
        ``shape`` "super" ``(T, 7 G + 2)``: then per component the order at the rotor n0 and its decay length L_n (D),
        the constants' comment. With ``blockage`` "selfsim" the core column is the half width's scale s."""
        raw = self.gauss_head(self.gauss_norm(state)).float()
        g = int(self._gauss_setting().get("components", GAUSS_COMPONENTS))
        base, extra = raw[:, :5 * g + 2], raw[:, 5 * g + 2:]
        bound = GAUSS_LOG_RANGE * torch.tanh(base / GAUSS_LOG_RANGE)
        scale = torch.ones_like(base[0])
        scale[2:5 * g:5] = GAUSS_EPS0 * 2.0 ** torch.arange(g, device=raw.device, dtype=raw.dtype)
        scale[3:5 * g:5] = GAUSS_GROWTH0 * (1.0 + torch.arange(g, device=raw.device, dtype=raw.dtype))
        scale[-1] = GAUSS_RHO0
        positive = torch.zeros_like(scale, dtype=torch.bool)
        positive[2:5 * g:5] = positive[3:5 * g:5] = positive[4:5 * g:5] = True
        positive[-1] = True
        out = torch.where(positive, scale * torch.exp(bound), base)
        if not extra.shape[-1]:
            return out
        if self._gauss_setting().get("shape") == "super":
            return torch.cat([out, 2.0 + GAUSS_SUPER_RANGE * torch.sigmoid(extra[:, :g]),
                              GAUSS_SUPER_LENGTH0 * torch.exp(GAUSS_LOG_RANGE * torch.tanh(extra[:, g:] / GAUSS_LOG_RANGE))],
                             dim=-1)
        return torch.cat([out, GAUSS_DRIFT * extra[:, :2 * g],
                          2.0 + GAUSS_POWER * torch.tanh(extra[:, 2 * g:] / GAUSS_POWER)], dim=-1)

    def _gauss_aggregate(self, receiver: torch.Tensor, r: torch.Tensor, s: torch.Tensor, batch: dict,
                         state: torch.Tensor, cone, weight: torch.Tensor | None = None,
                         tree: dict | None = None) -> torch.Tensor:
        """``fast_decoder`` "gauss": per pair the closed-form terms (G deficit, G added-TI wakes and the blockage
        dipole, each times the soft cone weight, and *weight* if given: ``hybrid_gauss``'s gauss share), per receiver
        their sum, root of the sum of squares and max (floor 0), each as asinh(v / `GAUSS_SCALE`), ``(P, 3 (2 G + 1))``,
        then ``combine``'s numbers (`_gauss_combine`). *tree* (``fast_tree``): *s* indexes `turbine_tree`'s nodes, each
        a group's terms as the constants' comment says."""
        if tree is None:
            xy, diameter, hub = batch["turbine_xy"].float(), batch["diameter"].float(), batch["hub"].float()
            p = self._gauss_parameters(state)[s]
        else:
            xy, diameter, hub = tree["centre"].float(), tree["diameter"].float(), tree["hub"].float()
            p = tree_pool(self._gauss_parameters(state), tree)[s]
        setting = self._gauss_setting()
        g = int(setting.get("components", GAUSS_COMPONENTS))
        point = receiver.float()[r]
        d = diameter[s]
        dx, dy, dz = (point[:, 0] - xy[s, 0]) / d, (point[:, 1] - xy[s, 1]) / d, (point[:, 2] - hub[s]) / d
        w = cone_weight(point[:, :2], xy[s], d, self.soft_cone, *cone, round_up=self.round_upstream,
                        round_fade=self.round_fade)
        if weight is not None:
            w = w * weight
        onset = torch.sigmoid(GAUSS_ONSET * dx)
        radius2 = (dy * dy + dz * dz)[:, None]
        reach = nn.functional.softplus(dx)[:, None]
        width = p[:, 2:5 * g:5] + p[:, 3:5 * g:5] * reach  # (N, G)
        ratio = p[:, 2:5 * g:5] / width
        if self._gauss_setting().get("extended"):  # drifting centres, own decay, the ground's image
            e = 5 * g + 2
            y = dy[:, None] - p[:, e:e + g] * reach
            z = dz[:, None] - p[:, e + g:e + 2 * g] * reach
            image = (point[:, 2] + hub[s])[:, None] / d[:, None] + p[:, e + g:e + 2 * g] * reach
            shape = torch.exp(-(y * y + z * z) / (2.0 * width * width))
            shape = shape + torch.exp(-(y * y + image * image) / (2.0 * width * width))
            q_ti = (y * y + z * z) / (2.0 * width * width)
            deficit = p[:, 0:5 * g:5] * ratio ** p[:, e + 2 * g:e + 3 * g] * shape * onset[:, None]
        elif tree is not None:  # a group: the wakes widened laterally by its turbines' spread (the constants' comment)
            wide2 = width * width + (torch.sinh(tree["extent"][s, 1].float()) ** 2)[:, None]
            narrow = width / torch.sqrt(wide2)
            q_ti = (dy * dy)[:, None] / (2.0 * wide2) + (dz * dz)[:, None] / (2.0 * width * width)
            deficit = p[:, 0:5 * g:5] * ratio * ratio * narrow * torch.exp(-q_ti) * onset[:, None]
        else:
            q_ti = radius2 / (2.0 * width * width)
            if setting.get("shape") == "super":  # the super-Gaussian of order n(x) (the constants' comment)
                e = 5 * g + 2
                order = 2.0 + (p[:, e:e + g] - 2.0) * torch.exp(-reach / p[:, e + g:e + 2 * g])
                q_ti = 0.5 * (2.0 * q_ti + GAUSS_SUPER_TINY) ** (0.5 * order)
            deficit = p[:, 0:5 * g:5] * ratio * ratio * torch.exp(-q_ti) * onset[:, None]
        if setting.get("shape") == "super":  # the added TI: the same order in its own width (tw sigma)
            q_added = 0.5 * (radius2 / (width * width * p[:, 4:5 * g:5] ** 2) + GAUSS_SUPER_TINY) ** (0.5 * order)
        else:
            q_added = q_ti / p[:, 4:5 * g:5] ** 2
        added = p[:, 1:5 * g:5] * ratio * torch.exp(-q_added) * onset[:, None]
        if tree is not None:
            added = added * narrow
        core = p[:, 5 * g + 1]
        if setting.get("blockage") == "selfsim":  # the disc's self-similar induction (the constants' comment)
            eps = 2.0 * dx  # GAUSS_SUPER_TINY under the root: the radius's gradient on the axis stays finite
            rr = 2.0 * torch.sqrt(radius2[:, 0] + GAUSS_SUPER_TINY)
            half = core * torch.sqrt(SELFSIM_LAMBDA * (SELFSIM_ETA + eps * eps))
            axial = (1.0 - eps.abs() / torch.sqrt(1.0 + eps * eps)) * (1.0 - 2.0 * onset)
            arg = (SELFSIM_ALPHA * rr / half).abs()  # sech^beta as exp(-beta log cosh): cosh overflows far off the axis
            logcosh = arg + nn.functional.softplus(-2.0 * arg) - math.log(2.0)
            blockage = p[:, 5 * g] * axial * torch.exp(-SELFSIM_BETA * logcosh)
        else:
            blockage = p[:, 5 * g] * core ** 3 * (-dx) / (dx * dx + radius2[:, 0] + core * core) ** 1.5
        terms = torch.cat([deficit, added, blockage[:, None]], dim=-1) * w[:, None]
        n, c = len(receiver), terms.shape[-1]
        counted = terms if tree is None else terms * tree["count"][s].float()[:, None]  # a group's n members
        total = torch.zeros(n, c, device=terms.device).index_add_(0, r, counted)
        square = torch.zeros(n, c, device=terms.device).index_add_(0, r, counted * terms)
        peak = torch.zeros(n, c, device=terms.device).scatter_reduce(0, r[:, None].expand(-1, c), terms, "amax",
                                                                     include_self=True)
        tiny = (1e-3 * GAUSS_SCALE) ** 2
        pooled = torch.cat([total, torch.sqrt(square + tiny) - math.sqrt(tiny), peak], dim=-1)
        out = torch.asinh(pooled / GAUSS_SCALE)
        if setting.get("merge") == "momentum":  # the convection-weighted sum (the constants' comment)
            each = terms[:, :g].sum(-1)  # the pair's deficit terms
            centre = (p[:, 0:5 * g:5] * ratio * ratio * onset[:, None]).sum(-1) * w  # its wake's centreline deficit
            weighted = torch.zeros(n, device=terms.device).index_add_(0, r, each / (1.0 + 0.5 * centre))
            plain = torch.zeros(n, device=terms.device).index_add_(0, r, each)
            out = torch.cat([out, torch.asinh(weighted * (1.0 + 0.5 * plain) / GAUSS_SCALE)[:, None]], dim=-1)
        combine = setting.get("combine", "")
        if not combine:
            return out
        return torch.cat([out, self._gauss_combine(combine, terms, w, dx, dz, q_ti, r, n)], dim=-1)

    def _gauss_combine(self, combine: str, terms: torch.Tensor, w: torch.Tensor, dx: torch.Tensor, dz: torch.Tensor,
                       q: torch.Tensor, r: torch.Tensor, n: int) -> torch.Tensor:
        """gauss ``combine``'s pooled numbers ``(P, _gauss_combine_width)`` from the pairs' *terms* ``(N, 2 G + 1)``
        (the cone weight in), cone weights *w*, offsets *dx*, *dz* (D), the wakes' squared radii over twice their
        squared widths *q* ``(N, G)`` and receivers *r* of *n*; every number as asinh(v / `GAUSS_SCALE`) but the
        softmax's log normaliser. wakefield3d/fused_fast.py's kernel computes the same per pair."""
        c, device = terms.shape[-1], terms.device
        if combine == "bands":  # hat functions on GAUSS_KNOTS (dx clamped to them): a partition of unity
            k = torch.tensor(GAUSS_KNOTS, device=device)
            x = dx.float().clamp(k[0], k[-1])[:, None]
            span = (k[1:] - k[:-1])[None]
            left = torch.cat([torch.ones_like(x), (x - k[None, :-1]) / span], dim=-1)
            right = torch.cat([(k[None, 1:] - x) / span, torch.ones_like(x)], dim=-1)
            hat = torch.minimum(left, right).clamp(0.0, 1.0)  # (N, B)
            band = (hat[:, :, None] * torch.cat([terms, w[:, None].float()], dim=-1)[:, None, :]).reshape(len(dx), -1)
            total = torch.zeros(n, band.shape[-1], device=device).index_add_(0, r, band)
            return torch.asinh(total / GAUSS_SCALE)
        features = torch.cat([(dx / (dx.abs() + 10.0))[:, None], torch.exp(-q), (dz / (dz.abs() + 1.0))[:, None]],
                             dim=-1).float()
        if combine == "channels":
            value = (self.gauss_mix(terms).float() * torch.sigmoid(self.gauss_gate(features).float()))  # (N, M)
            m = value.shape[-1]
            total = torch.zeros(n, m, device=device).index_add_(0, r, value)
            peak = torch.zeros(n, m, device=device).scatter_reduce(0, r[:, None].expand(-1, m), value, "amax",
                                                                   include_self=True)
            return torch.asinh(torch.cat([total, peak], dim=-1) / GAUSS_SCALE)
        # softmax: per head the score of every pair, weight w exp(score), a sink of score 0 and value 0
        score = (self.gauss_score_terms(terms / GAUSS_SCALE).float()
                 + self.gauss_score_features(features).float())  # (N, H)
        h = score.shape[-1]
        top = torch.zeros(n, h, device=device).scatter_reduce(0, r[:, None].expand(-1, h), score.detach(), "amax",
                                                              include_self=True)  # the sink's 0 included
        weight = w[:, None].float() * torch.exp(score - top[r])
        normaliser = torch.exp(-top).index_add_(0, r, weight)  # (P, H)
        average = torch.zeros(n, h, c, device=device).index_add_(0, r, weight[:, :, None] * terms[:, None, :])
        average = average / normaliser[:, :, None]
        return torch.cat([torch.asinh(average.reshape(n, h * c) / GAUSS_SCALE), top + torch.log(normaliser)], dim=-1)

    def _mesh_decode(self, batch: dict, state: torch.Tensor, points: torch.Tensor, point_sample: torch.Tensor,
                     local_rows: torch.Tensor | None = None):
        """``fast_decoder`` "mesh": the decoder's aggregate at the lattice nodes of the points' cells (spacing
        ``spacing`` m across, ``dz`` m up, nodes at the multiples), compressed per node (`mesh_code`); each point reads
        its cell's 8 nodes through `mesh_point` (the node's code, the offset in cells, the log trilinear weight -> a
        value and a logit), softmax over the 8 with the log trilinear weight added (continuous across the cell faces),
        and the readout of that average, the trilinear average of the codes, the flow and the height. *local_rows*
        (with ``local`` "gauss"): the points' local terms computed elsewhere (wakefield3d/fused_fast.py's gauss kernel,
        scripts/fast_model_fused.py), in place of the pairs and `_gauss_aggregate`."""
        step = points.new_tensor([float(self.fast_decoder.get("spacing", MESH_SPACING))] * 2
                                 + [float(self.fast_decoder.get("dz", MESH_DZ))])
        unit = points.float() / step
        cell = torch.floor(unit)
        frac = unit - cell
        corners = torch.tensor(MESH_CORNERS, device=points.device)
        at = cell.long()[:, None, :] + corners[None]  # (P, 8, 3)
        keys = torch.cat([point_sample[:, None, None].expand(-1, 8, 1), at], dim=-1).reshape(-1, 4)
        nodes, inverse = torch.unique(keys, dim=0, return_inverse=True)
        node_xyz = nodes[:, 1:].to(points.dtype) * step
        node_sample = nodes[:, 0]
        aggregated = self._point_aggregate(batch, state, node_xyz, node_sample)
        node_extra = torch.cat([batch["flow"][node_sample], node_xyz[:, 2:3] / 100.0], dim=-1)
        code = self.mesh_code(torch.cat([aggregated, node_extra.to(aggregated.dtype)], dim=-1))
        w3 = torch.where(corners[None].bool(), frac[:, None, :], 1.0 - frac[:, None, :])  # (P, 8, 3)
        trilinear = w3[..., 0] * w3[..., 1] * w3[..., 2]  # (P, 8); no prod: it fails on the V100s (`HashGrid`)
        inverse = inverse.reshape(-1, 8)
        offset = unit[:, None, :] - (cell[:, None, :] + corners[None])
        log_w = torch.log(trilinear.clamp_min(1e-12))
        node_code = code[inverse]  # (P, 8, CODE)
        out = self.mesh_point(torch.cat([node_code, offset.to(code.dtype), log_w[..., None].to(code.dtype)], dim=-1))
        weight = torch.softmax(out[..., -1].float() + log_w, dim=-1)
        pooled = (weight[..., None] * out[..., :-1].float()).sum(1)
        smooth = (trilinear[..., None] * node_code.float()).sum(1)
        extra = torch.cat([batch["flow"][point_sample], points[:, 2:3] / 100.0], dim=-1)
        local = [] if local_rows is None else [local_rows]
        if local_rows is None and self.fast_decoder.get("local") == "gauss":  # the point's own cone pairs, closed form
            upstream, lateral, spread = self.point_cone
            r, s = pairs(points[:, :2], point_sample, batch["turbine_xy"], batch["turbine_sample"], batch["diameter"],
                         self.reach, upstream=upstream, lateral=lateral, spread=spread, round_up=self.round_pairs)
            cone = self.point_cone if self.point_region is not None else (self.upstream_d, self.lateral_d)
            local = [self._gauss_aggregate(points, r, s, batch, state, cone)]
        out = OUTPUT_SCALE * self.readout(torch.cat([pooled, smooth, *local, extra.float()], dim=-1))
        return out[:, 0], out[:, 1]

    def decode(self, batch: dict, state: torch.Tensor, points: torch.Tensor, point_sample: torch.Tensor,
               own: torch.Tensor | None = None):
        """``(deficit, added TI)`` at *points* ``(P, 3)`` of the batch's samples. *own* ``(P,)`` (default None: every
        pair): each point's own turbine (-1: none), whose pair is left out (`drop_own_pairs`); at the hubs this is the
        flow a turbine meets from all the others (scripts/paper/fig_neighbour.py `hub_deficit`, the farm power), in the
        cone, tree and fast decoders alike."""
        if self.fast_decoder is not None and self.fast_decoder["form"] == "mesh":
            if own is not None:
                raise NotImplementedError("decode own: the mesh decoder reads lattice nodes, not each point's pairs")
            return self._mesh_decode(batch, state, points, point_sample)
        aggregated = self._point_aggregate(batch, state, points, point_sample, own)
        extra = torch.cat([batch["flow"][point_sample], points[:, 2:3] / 100.0], dim=-1)
        inputs = torch.cat([aggregated, extra], dim=-1)
        if self.source_bias is not None:  # ``sources``: the source's vector on the readout's input
            source = (batch["source"][point_sample] if "source" in batch
                      else torch.full_like(point_sample, self.default_source))
            inputs = inputs + self.source_bias(source).to(inputs.dtype)
        out = OUTPUT_SCALE * self.readout(inputs)
        return out[:, 0], out[:, 1]

    def forward(self, batch: dict):
        return self.decode(batch, self.encode(batch), batch["points"], batch["point_sample"])
