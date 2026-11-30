"""PyWake/TurbOPark teacher: produces the label for a complete scene.

The label is the target farm's effective wind-speed ratio::

               mean WS_eff over the target turbines, FULL scene
    r_U =  ------------------------------------------------------------
           mean WS_eff over the SAME turbines, target simulated ALONE

Two rules make this module a valid teacher for a surrogate that may later be
retrained on RANS labels:

1. **One simulation per scene.** The whole scene -- target plus every
   neighbouring farm -- goes into a single PyWake call. We never compute a
   per-source deficit and we never superimpose anything ourselves. Whatever
   superposition TurbOPark uses internally is its own business and is not
   reproduced, assumed or exposed anywhere in our code.
2. **Identical target turbines in both runs.** The isolated run is given the
   very same coordinate array, sliced from the very same object, so the ratio
   divides out the target farm's own internal wake and isolates the effect of
   the neighbours.

The target is always concatenated **first**, so the target turbines are exactly
indices ``0 .. n_target-1`` of the full-scene result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as _cfg

__all__ = ["TeacherLabel", "Teacher", "wind_farm_model"]

def _wrap_wd(wd):
    """Wrap wind direction into ``[0, 360)``.

    PyWake interpolates its site over a 0-360 grid and raises for anything
    outside it, while the surrogate is periodic in ``wd`` by construction
    (``wind_basis`` uses sin/cos). Wrapping here, at the one place the
    constraint actually comes from, keeps every caller free to add or subtract
    angles without thinking about it.
    """
    return np.mod(np.asarray(wd, dtype=float), 360.0)




@dataclass(frozen=True)
class TeacherLabel:
    """The label for one scene, with its raw ingredients kept for debugging.

    Attributes
    ----------
    u_target_full
        Arithmetic mean of ``WS_eff`` over the target turbines in the complete
        simulation, m/s.
    u_target_isolated
        Arithmetic mean of ``WS_eff`` over the same turbines with the target
        simulated alone, m/s.
    r_u
        ``u_target_full / u_target_isolated``. Exactly 1.0 for a scene with no
        neighbouring farms.
    ws, wd, ti
        The flow conditions used.
    n_sources
        Number of neighbouring farms in the scene.
    n_turbines_total
        Total turbines in the full simulation, a cost diagnostic.
    """

    u_target_full: float
    u_target_isolated: float
    r_u: float
    ws: float
    wd: float
    ti: float
    n_sources: int
    n_turbines_total: int

    @property
    def deficit(self) -> float:
        """``1 - r_U``, the farm-average wake deficit fraction."""
        return 1.0 - self.r_u


def _bounded_solver():
    """PyWake's fixed-point solver with a damped step and an iteration cap.

    PyWake allows ``max(20, number of turbines)`` iterations. On real v6 scenes
    the solver converges in ~10, but a scene that cycles instead runs to that
    limit -- ~1500 iterations of 14 s for a 1500-turbine scene, which is how the
    first v6 pilot ran past its 4-hour limit. The cap bounds that; a capped run
    ends inside the cycle (changes of ~1e-3 m/s) and is counted in
    ``converged`` so the teacher can report it.
    """
    from py_wake.utils.gradients import cabs
    from py_wake.wind_farm_models.all2alliterative import AdaptiveStep, FixedPointSolver

    class BoundedSolver(FixedPointSolver):
        converged = True

        def _solve(self, get_new_WS_eff, WS_eff_ilk, TI_eff_ilk, max_iter):
            out = super()._solve(get_new_WS_eff, WS_eff_ilk, TI_eff_ilk,
                                 min(max_iter, _cfg.BLOCKAGE_SOLVER_MAX_ITERATIONS))
            self.converged = bool(cabs(self.diff[-1]) < self.tolerance)
            return out

    return BoundedSolver(tolerance=_cfg.BLOCKAGE_SOLVER_TOLERANCE, step_func=AdaptiveStep(),
                         no_convergence="ignore")


# Bastankhah & Porte-Agel (2014) has one fixed wake-expansion rate; PyWake's default.
BASTANKHAH_K = 0.0324555


def _blondel_2023(site, wind_turbines):
    """Blondel & Cathelain's super-Gaussian deficit with Blondel's 2023 calibration, linear
    superposition, local TI from Crespo-Hernandez added turbulence (PyWake has no literature
    wrapper for it). Deficits scale with the wind each turbine sees, as in PyWake's Niayifar
    and Zong wrappers; the raw class defaults to the free-stream wind."""
    from py_wake.deficit_models.gaussian import BlondelSuperGaussianDeficit2023
    from py_wake.superposition_models import LinearSum
    from py_wake.turbulence_models import CrespoHernandez
    from py_wake.wind_farm_models import PropagateDownwind

    return PropagateDownwind(site, wind_turbines,
                             wake_deficitModel=BlondelSuperGaussianDeficit2023(use_effective_ws=True),
                             superpositionModel=LinearSum(), turbulenceModel=CrespoHernandez())


# Schøler et al. 2026 (WES 11, 2845), wake parameters recalibrated to single-wake
# PyWakeEllipSys RANS; values and set-up from get_awaken_model / get_turbopark_model in
# gitlab.windenergy.dtu.dk/surrogate-validation-study/pywake-runs (main.py).
SCHOLER_SG = dict(a_s=0.3332180458543248, b_s=0.004792061230710107, c_s=0.16247549649409168,
                  b_f=-0.42419480960916855, c_f=2.903384386524532)
SCHOLER_TP = dict(A=0.28169340293751577, cTI=[1.2015732556452348, 3.148364906110177],
                  ceps=0.1420674010683264, ctlim=0.7750556898490065)


def _scholer_sg(site, wind_turbines):
    """Schøler et al.'s super-Gaussian: Blondel & Cathelain 2020 deficit, RANS-recalibrated,
    scaled by the turbine's own wind, local TI from Crespo-Hernandez, linear superposition."""
    from py_wake.deficit_models.gaussian import BlondelSuperGaussianDeficit2020
    from py_wake.superposition_models import LinearSum
    from py_wake.turbulence_models import CrespoHernandez
    from py_wake.wind_farm_models import PropagateDownwind

    return PropagateDownwind(site, wind_turbines,
                             wake_deficitModel=BlondelSuperGaussianDeficit2020(**SCHOLER_SG, use_effective_ws=True),
                             superpositionModel=LinearSum(), turbulenceModel=CrespoHernandez())


def _scholer_tp(site, wind_turbines):
    """Schøler et al.'s TurbOPark-based model: TurbOPark Gaussian deficit, RANS-recalibrated,
    Gaussian-overlap rotor average, scaled by the free-stream speed at the downstream point
    (Orsted's `WS_jlk`), ambient TI, linear superposition."""
    from py_wake.deficit_models.gaussian import TurboGaussianDeficit
    from py_wake.deficit_models.utils import ct2a_mom1d
    from py_wake.rotor_avg_models import GaussianOverlapAvgModel
    from py_wake.superposition_models import LinearSum
    from py_wake.turbulence_models import CrespoHernandez
    from py_wake.wind_farm_models import PropagateDownwind

    deficit = TurboGaussianDeficit(**SCHOLER_TP, ct2a=ct2a_mom1d, rotorAvgModel=GaussianOverlapAvgModel(),
                                   use_effective_ws=True)
    deficit.WS_key = "WS_jlk"
    return PropagateDownwind(site, wind_turbines, wake_deficitModel=deficit, superpositionModel=LinearSum(),
                             turbulenceModel=CrespoHernandez())



def _reference_model(site, wind_turbines, wake_model: str):
    from py_wake.literature import (Bastankhah_PorteAgel_2014, Niayifar_PorteAgel_2016, Nygaard_2022,
                                    Zong_PorteAgel_2020)

    models = {"turbopark": Nygaard_2022, "niayifar": Niayifar_PorteAgel_2016, "zong": Zong_PorteAgel_2020,
              "bastankhah": lambda site, turbines: Bastankhah_PorteAgel_2014(site, turbines, k=BASTANKHAH_K),
              "blondel2023": _blondel_2023, "scholer_sg": _scholer_sg, "scholer_tp": _scholer_tp}
    if wake_model not in models:
        raise ValueError(f"wake_model must be one of {sorted(models)}, got {wake_model!r}")
    return models[wake_model](site, wind_turbines)


class BellWeight:
    """Frandsen's lateral weight of the added TI (PyWake's `FrandsenWeight`, Eq. 3.16 of his
    thesis), exp(-(theta / theta_w)^2) of the view angle theta from the source, without
    PyWake's cut to zero at theta = theta_w (a step of e^-1 of the peak there).

    *fade_d* > 0 (rotor diameters, `config.TEACHER_TI_FADE_D`): the weight is also multiplied by
    smoothstep(dw / (fade_d D)), 0 at the rotor plane to 1 at fade_d D behind it. Without it the
    bell is exp(-(90/50)^2) = 0.039 at dw = 0+ at any lateral distance, so the added TI steps
    at every rotor plane as far to the side as STF2017 reaches (WakeField3D report/edge_study.md)."""

    def __init__(self, fade_d: float = 0.0):
        self.fade_d = float(fade_d)

    def apply_weight(self, dw_ijlk, cw_ijlk, D_src_il, TI_ilk, TI_add_ijlk):
        from numpy import newaxis as na
        from py_wake.utils.gradients import hypot

        dw_ijlk = np.where(dw_ijlk == 0, 1e-20, dw_ijlk)
        s_ijlk = dw_ijlk / D_src_il[:, na, :, na]
        theta_w = (180.0 / np.pi * np.arctan(1 / s_ijlk) + 10) / 2
        theta = np.where(dw_ijlk > 0, np.arctan(cw_ijlk / dw_ijlk) * 180.0 / np.pi, 0)
        weight = np.exp(-(theta / theta_w) ** 2) * (dw_ijlk > 1e-10)
        if self.fade_d > 0:
            t = np.clip(s_ijlk / self.fade_d, 0.0, 1.0)
            weight = weight * t * t * (3.0 - 2.0 * t)
        return weight * (hypot(TI_add_ijlk, TI_ilk[:, na]) - TI_ilk[:, na])


def _smooth_turbulence(ti_fade_d: float = 0.0):
    from py_wake.turbulence_models import STF2017TurbulenceModel

    return STF2017TurbulenceModel(weight_function=BellWeight(ti_fade_d))


def wind_farm_model(site, wind_turbines, blockage: bool | None = None, wake_model: str | None = None,
                    smooth: bool | None = None, ti_fade_d: float | None = None, stock: bool | None = None):
    """PyWake's TurbOPark (`Nygaard_2022`), optionally with blockage.

    *wake_model* (default `config.TEACHER_WAKE_MODEL`) swaps the wake deficit:
    "niayifar" is `Niayifar_PorteAgel_2016` (Gaussian, linear superposition,
    Crespo-Hernandez added turbulence), the stand-in teacher; "zong"
    (`Zong_PorteAgel_2020`), "bastankhah" (`Bastankhah_PorteAgel_2014`,
    k = `BASTANKHAH_K`), "blondel2023" (`_blondel_2023`) and Schøler et al.'s
    RANS-recalibrated "scholer_sg" and "scholer_tp" are compared as teachers in
    `rans_layout_variance.py` and `rans_hybrid_ti_test.py`. The blockage set-up is
    the same for all. *smooth* (default `config.TEACHER_SMOOTH`): the blockage upstream
    of the rotor only and a smooth added TI (`BellWeight`), see the config. *ti_fade_d*
    (default `config.TEACHER_TI_FADE_D`, smooth set-up only): `BellWeight`'s fade-in behind
    the rotor, rotor diameters (0: none). *stock* (default `config.TEACHER_STOCK`, excludes
    *smooth* and a fade): PyWake's own blockage and added TI, `SelfSimilarityDeficit2020()` and
    `STF2017TurbulenceModel()` with all their defaults (Frandsen's weight with its cut, the
    induction behind the rotor too, the blockage superposition PyWake's choice), see the config.

    Blockage needs `All2AllIterative`. `PropagateUpDownIterative` (alternating
    wake and blockage sweeps) would be cheaper but requires deficits that
    scale with the effective inflow, while TurbOPark as calibrated by Orsted
    scales with the free-stream speed at the downstream turbine
    (`WS_key = 'WS_jlk'`): it would mean a different wake model, not just a
    different solver.

    Without blockage this is `Nygaard_2022` itself, a single downwind sweep,
    in which a farm behind the target has exactly no effect. With blockage
    (`config.TEACHER_BLOCKAGE`) the same TurbOPark wake deficit is solved with
    `All2AllIterative` and PyWake's `SelfSimilarityDeficit2020` induction
    model, superposed linearly (PyWake's default for blockage), so every
    turbine slows the flow ahead of it too -- the effect RANS-AWF resolves.
    """
    blockage = _cfg.TEACHER_BLOCKAGE if blockage is None else bool(blockage)
    wake_model = _cfg.TEACHER_WAKE_MODEL if wake_model is None else str(wake_model)
    smooth = _cfg.TEACHER_SMOOTH if smooth is None else bool(smooth)
    ti_fade_d = _cfg.TEACHER_TI_FADE_D if ti_fade_d is None else float(ti_fade_d)
    stock = _cfg.TEACHER_STOCK if stock is None else bool(stock)
    if stock and (smooth or ti_fade_d):
        raise ValueError("stock is PyWake's own blockage and added TI: no smooth set-up or TI fade with it")
    reference = _reference_model(site, wind_turbines, wake_model)
    if stock:
        from py_wake.turbulence_models import STF2017TurbulenceModel

        turbulence = STF2017TurbulenceModel()
    else:
        turbulence = _smooth_turbulence(ti_fade_d) if smooth else reference.turbulenceModel
    from py_wake.deficit_models import SelfSimilarityDeficit2020
    from py_wake.superposition_models import LinearSum
    from py_wake.wind_farm_models import All2AllIterative, PropagateDownwind

    if not blockage:
        if not smooth and not stock:
            return reference
        return PropagateDownwind(site, wind_turbines, wake_deficitModel=reference.wake_deficitModel,
                                 superpositionModel=reference.superpositionModel, turbulenceModel=turbulence)

    if stock:  # PyWake's defaults, the superposition included (here the wake's, LinearSum)
        blockage_model = SelfSimilarityDeficit2020()
    else:
        # Linear, set explicitly: induction includes speed-ups beside the rotor,
        # and left unset PyWake hands the blockage model TurbOPark's squared sum,
        # which rejects them.
        blockage_model = SelfSimilarityDeficit2020(upstream_only=smooth)
        blockage_model.superpositionModel = LinearSum()
    # PyWake's default solver (plain fixed point, tolerance 1e-6 m/s, at most
    # one iteration per turbine) never converges on these scenes: after ~25
    # iterations it cycles between changes of 3e-3 and 2e-4 m/s and runs to
    # its limit, so the cost grows with N^3 (250 turbines 37 s, 1000 turbines
    # 85 min). A damped (adaptive) step converges: at 1e-3 m/s, 250 turbines
    # take 36 iterations and 5.7 s, and the target's mean speed differs from
    # the fully iterated default by 0.0006 % of r_U.
    return All2AllIterative(
        site, wind_turbines,
        wake_deficitModel=reference.wake_deficitModel,
        superpositionModel=reference.superpositionModel,
        blockage_deficitModel=blockage_model,
        turbulenceModel=turbulence,
        solver=_bounded_solver(),
    )


class Teacher:
    """A configured PyWake/TurbOPark wind-farm model.

    Construction is the expensive part (PyWake loads a rotor-averaging table
    from disk on the first deficit evaluation), so build one and reuse it.

    Uses ``py_wake.literature.Nygaard_2022``, PyWake's TurbOPark
    implementation, on a ``UniformSite``. Flow conditions are passed per call
    rather than baked into the site, so WS/TI/WD are already per-sample
    quantities and can become model inputs later without touching this class.
    """

    def __init__(
        self, ti: float | None = None, roughness_length: float | None = None,
        blockage: bool | None = None, wake_model: str | None = None, smooth: bool | None = None,
        ti_fade_d: float | None = None, stock: bool | None = None,
    ) -> None:
        # Imported lazily: PyWake is slow to import and the geometry modules
        # must stay usable without it.
        from py_wake.site import UniformSite

        from .turbines import turbine_index, wind_turbines

        self.ti = _cfg.TI if ti is None else float(ti)
        # Every registered turbine type is loaded, so one Teacher can simulate
        # a mixed-type scene. `type=` selects per turbine. The default type is
        # the single one the Part I datasets used, so callers that pass no
        # types behave exactly as before.
        self.wind_turbine = wind_turbines()
        self.default_type = turbine_index(_cfg.TURBINE)
        # A logarithmic shear profile, so a farm's hub height decides the wind
        # it actually sees. Without it a 30 m and a 274 m machine -- both
        # present in this dataset -- are given identical inflow, which is wrong
        # by 8-12 % offshore. `WS` then means the speed at
        # `SHEAR_REFERENCE_HEIGHT`, not at every hub.
        self.roughness_length = (
            float(roughness_length) if roughness_length is not None else None
        )
        shear = None
        if self.roughness_length is not None:
            from py_wake.site.shear import LogShear

            shear = LogShear(
                h_ref=_cfg.SHEAR_REFERENCE_HEIGHT, z0=self.roughness_length
            )
        self.site = UniformSite(p_wd=[1.0], ti=self.ti, shear=shear)
        self.blockage = _cfg.TEACHER_BLOCKAGE if blockage is None else bool(blockage)
        self.wake_model = _cfg.TEACHER_WAKE_MODEL if wake_model is None else str(wake_model)
        self.smooth = _cfg.TEACHER_SMOOTH if smooth is None else bool(smooth)
        self.ti_fade_d = _cfg.TEACHER_TI_FADE_D if ti_fade_d is None else float(ti_fade_d)
        self.stock = _cfg.TEACHER_STOCK if stock is None else bool(stock)
        self.wfm = wind_farm_model(self.site, self.wind_turbine, self.blockage, self.wake_model, self.smooth,
                                   self.ti_fade_d, self.stock)
        self.n_calls = 0
        # Blockage runs that hit the solver's iteration cap (see `_bounded_solver`).
        self.n_unconverged = 0
        # A scene whose farms each have their OWN turbine cannot use the
        # registry, so its turbine set is assembled per scene. One entry is
        # enough: a scene is labelled at every condition and layout before the
        # next one starts, so this is hit ~8 times per build.
        self._local_key: tuple | None = None
        self._local_wfm = None
        self.n_local_builds = 0

    def _model(self, turbines):
        """The wind-farm model to use, and the turbine set ``types`` index into.

        *turbines* is one :class:`~.turbines.TurbineType` per farm. When it is
        ``None`` the cached registry model is used and ``types`` are registry
        indices, which is what the fixed-type datasets do.
        """
        if turbines is None:
            return self.wfm
        from py_wake.wind_turbines import WindTurbines

        key = tuple(turbines)
        if key != self._local_key:
            combined = WindTurbines.from_WindTurbine_lst([t.build() for t in key])
            self._local_wfm = wind_farm_model(self.site, combined, self.blockage, self.wake_model, self.smooth,
                                              self.ti_fade_d, self.stock)
            self._local_key = key
            self.n_local_builds += 1
        return self._local_wfm

    def _types(self, positions: np.ndarray, types) -> np.ndarray:
        """Per-turbine type indices, defaulting to the configured turbine."""
        if types is None:
            return np.full(len(positions), self.default_type, dtype=int)
        types = np.asarray(types, dtype=int).ravel()
        if len(types) == 1:
            return np.full(len(positions), int(types[0]), dtype=int)
        if len(types) != len(positions):
            raise ValueError(
                f"types must have one entry per turbine or be scalar, got "
                f"{len(types)} for {len(positions)} turbines"
            )
        return types

    @property
    def diameter(self) -> float:
        """Rotor diameter of the default turbine type, metres."""
        return float(self.wind_turbine.diameter(self.default_type))

    @property
    def hub_height(self) -> float:
        """Hub height of the default turbine type, metres."""
        return float(self.wind_turbine.hub_height(self.default_type))

    def diameter_of(self, turbine_type) -> float:
        return float(self.wind_turbine.diameter(int(turbine_type)))

    def ws_eff(
        self,
        positions: np.ndarray,
        ws: float | None = None,
        wd: float | None = None,
        ti: float | None = None,
        types=None,
        turbines=None,
    ) -> np.ndarray:
        """Effective wind speed at every turbine of one simulation.

        Parameters
        ----------
        positions
            ``(N, 2)`` turbine coordinates in world metres.

        Returns
        -------
        ``(N,)`` array of ``WS_eff`` in m/s, in the order of *positions*.
        """
        positions = np.asarray(positions, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError(f"positions must be (N, 2), got {positions.shape}")
        if len(positions) == 0:
            raise ValueError("cannot simulate an empty turbine set")
        ws = _cfg.WS if ws is None else float(ws)
        wd = float(_wrap_wd(_cfg.WD if wd is None else wd))
        ti = self.ti if ti is None else float(ti)

        result = self._model(turbines)(
            positions[:, 0], positions[:, 1], type=self._types(positions, types),
            ws=[ws], wd=[wd], TI=ti,
        )
        self.n_calls += 1
        # dims are ('wt', 'wd', 'ws') with one wd and one ws
        return np.asarray(result.WS_eff.values, dtype=float).reshape(len(positions))

    def ws_eff_conditions(
        self,
        positions: np.ndarray,
        ws: np.ndarray,
        wd: np.ndarray,
        ti: np.ndarray,
        types=None,
        turbines=None,
        with_power: bool = False,
        turbine_state: dict | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """``WS_eff`` for one geometry at many **paired** flow conditions.

        Uses PyWake's ``time=True`` mode, which treats ``wd``/``ws``/``TI`` as
        aligned triples rather than as a grid. That matters for cost: a single
        condition costs ~98 ms for a 180-turbine scene, but twelve conditions
        in one call cost ~114 ms total. Since OOWL layout generation is the
        real bottleneck (~61 ms per farm), varying the flow conditions of an
        already-realised scene is nearly free, and that is what makes a
        flow-dependent dataset affordable.

        Verified equal to individual calls to ~1e-15.

        Returns
        -------
        ``(n_conditions, n_turbines)`` array of ``WS_eff`` in m/s, and with
        *with_power* the same simulation's turbine power in W (PyWake's
        ``Power``) as a second array of that shape. A dict *turbine_state* is
        filled with that same solve's turbines, each ``(n_conditions,
        n_turbines)``: ``ws_eff`` and ``ws`` (the free speed at hub) m/s, ``ct``
        (the C_T PyWake applied) and ``power`` W; the returned values unchanged.
        """
        positions = np.asarray(positions, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError(f"positions must be (N, 2), got {positions.shape}")
        if len(positions) == 0:
            raise ValueError("cannot simulate an empty turbine set")
        ws = np.atleast_1d(np.asarray(ws, dtype=float))
        wd = np.atleast_1d(_wrap_wd(wd))
        ti = np.atleast_1d(np.asarray(ti, dtype=float))
        if not (len(ws) == len(wd) == len(ti)):
            raise ValueError(
                f"ws, wd and ti must be the same length, got {len(ws)}, {len(wd)}, {len(ti)}"
            )

        model = self._model(turbines)
        result = model(
            positions[:, 0], positions[:, 1], type=self._types(positions, types),
            ws=ws, wd=wd, TI=ti, time=True,
        )
        self.n_calls += 1
        if not getattr(getattr(model, "solver", None), "converged", True):
            self.n_unconverged += 1
        # dims are ('wt', 'time')
        values = np.asarray(result.WS_eff.values, dtype=float)
        n, c = len(positions), len(ws)
        if turbine_state is not None:
            turbine_state.update(
                ws_eff=values.reshape(n, c).T.copy(),
                ws=np.broadcast_to(np.asarray(result.WS_ilk, dtype=float), (n, c, 1)).reshape(n, c).T.copy(),
                ct=np.asarray(result.CT.values, dtype=float).reshape(n, c).T.copy(),
                power=np.asarray(result.Power.values, dtype=float).reshape(n, c).T.copy())
        if with_power:
            power = np.asarray(result.Power.values, dtype=float)
            return values.reshape(n, c).T, power.reshape(n, c).T
        return values.reshape(n, c).T

    def flow_at_points(
        self,
        positions: np.ndarray,
        points: np.ndarray,
        ws: float,
        wd: float,
        ti: float,
        types=None,
        turbines=None,
        chunk: int = 2000,
        with_ti: bool = False,
        turbine_state: dict | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Wind speed (m/s) at 3D *points* ``(P, 3)`` around the turbines at
        *positions*, for one flow condition; with *with_ti* also the local
        turbulence intensity (PyWake's ``TI_eff``, ambient plus the wake model's
        added turbulence; ambient only for models without a turbulence model).

        The farm is solved once; the flow is then evaluated in chunks of
        *chunk* points, since PyWake's arrays grow with points x turbines.
        Order follows *points*. A dict *turbine_state* is filled with that same
        solve's turbines (order of *positions*): ``ws_eff`` and ``ws`` (the free
        speed at hub) m/s, ``ct`` (the C_T PyWake applied) and ``power`` W.
        """
        from py_wake.flow_map import Points

        positions = np.asarray(positions, dtype=float)
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must be (P, 3), got {points.shape}")
        model = self._model(turbines)
        result = model(
            positions[:, 0], positions[:, 1], type=self._types(positions, types),
            ws=[float(ws)], wd=[float(_wrap_wd(wd))], TI=float(ti),
        )
        # counted as `ws_eff_conditions` does (29 Nov): before, the field labels' solves were never counted
        if not getattr(getattr(model, "solver", None), "converged", True):
            self.n_unconverged += 1
        self.n_calls += 1
        if turbine_state is not None:
            n = len(positions)
            turbine_state.update(
                ws_eff=np.asarray(result.WS_eff.values, dtype=float).reshape(n),
                ws=np.broadcast_to(np.asarray(result.WS_ilk, dtype=float), (n, 1, 1)).reshape(n),
                ct=np.asarray(result.CT.values, dtype=float).reshape(n),
                power=np.asarray(result.Power.values, dtype=float).reshape(n))
        out = np.empty(len(points))
        local_ti = np.empty(len(points))
        for start in range(0, len(points), chunk):
            block = points[start:start + chunk]
            flow = result.flow_map(Points(block[:, 0], block[:, 1], block[:, 2]))
            out[start:start + len(block)] = np.asarray(flow.WS_eff.values, dtype=float).reshape(len(block))
            if with_ti:
                local_ti[start:start + len(block)] = np.asarray(flow.TI_eff.values, dtype=float).reshape(len(block))
        return (out, local_ti) if with_ti else out

    def label_conditions(
        self,
        target_positions: np.ndarray,
        source_positions: list[np.ndarray] | tuple[np.ndarray, ...] = (),
        ws: np.ndarray | None = None,
        wd: np.ndarray | None = None,
        ti: np.ndarray | None = None,
        target_type=None,
        source_types=None,
        turbines=None,
        farm_ct: bool = False,
    ) -> dict[str, np.ndarray]:
        """Label one scene geometry at many flow conditions at once.

        Exactly two PyWake calls regardless of how many conditions are asked
        for: the full scene and the isolated target. The target is again placed
        first, so its turbines are indices ``0 .. n_target-1``.

        Returns
        -------
        dict of ``(n_conditions,)`` arrays: ``u_target_full``,
        ``u_target_isolated``, ``r_u``, plus the ``ws``/``wd``/``ti`` used.
        """
        target_positions = np.asarray(target_positions, dtype=float)
        if target_positions.ndim != 2 or target_positions.shape[1] != 2:
            raise ValueError(f"target_positions must be (N, 2), got {target_positions.shape}")
        n_target = len(target_positions)
        if n_target == 0:
            raise ValueError("target farm has no turbines")

        ws = np.atleast_1d(_cfg.WS if ws is None else ws).astype(float)
        wd = np.atleast_1d(_wrap_wd(_cfg.WD if wd is None else wd))
        ti = np.atleast_1d(self.ti if ti is None else ti).astype(float)

        sources = [np.asarray(p, dtype=float) for p in source_positions]
        for i, source in enumerate(sources):
            if source.ndim != 2 or source.shape[1] != 2:
                raise ValueError(f"source {i} positions must be (N, 2), got {source.shape}")

        target_types = self._types(target_positions, target_type)
        isolated_field = self.ws_eff_conditions(
            target_positions, ws, wd, ti, types=target_types, turbines=turbines
        )
        isolated = isolated_field.mean(axis=1)
        full_field = None
        if sources:
            full_positions = np.vstack([target_positions, *sources])
            full_types = np.concatenate(
                [target_types]
                + [
                    self._types(source, None if source_types is None else source_types[i])
                    for i, source in enumerate(sources)
                ]
            )
            full_field = self.ws_eff_conditions(
                full_positions, ws, wd, ti, types=full_types, turbines=turbines
            )
            full = full_field[:, :n_target].mean(axis=1)
        else:
            # Identical simulation, so r_U is exactly 1 by construction.
            full = isolated
            full_field = isolated_field

        if np.any(isolated <= 0):
            raise ValueError("isolated target wind speed is non-positive; cannot form a ratio")
        result = {
            "u_target_full": full,
            "u_target_isolated": isolated,
            "r_u": full / isolated,
            "ws": ws,
            "wd": wd,
            "ti": ti,
        }
        if farm_ct and turbines is not None:
            result["farm_ct"] = self._farm_ct(
                full_field, [n_target] + [len(s) for s in sources], turbines
            )
        return result

    @staticmethod
    def _farm_ct(field: np.ndarray, counts: list[int], turbines) -> np.ndarray:
        """Mean CT actually applied per farm, ``(n_conditions, n_farms)``.

        A **diagnostic**, never a model feature. The surrogate is told each
        farm's CT at the *free stream*, whereas the teacher evaluates CT at
        every turbine's own ``WS_eff``. This returns the latter, so the cost of
        that approximation can be measured with an oracle instead of assumed.
        """
        out = np.empty((field.shape[0], len(counts)), dtype=float)
        start = 0
        for index, count in enumerate(counts):
            block = field[:, start : start + count]
            out[:, index] = np.asarray(
                turbines[index].ct_at(block), dtype=float
            ).mean(axis=1)
            start += count
        return out

    def ct(self, ws: np.ndarray, turbine_type=None) -> np.ndarray:
        """Thrust coefficient of the fixed turbine at free-stream *ws*.

        Exposed because once WS varies, ``CT`` is the quantity that actually
        drives wake strength, and it is *not* monotonic in WS (0.814 at 10 m/s,
        0.920 at 4.9 m/s, 0.211 at 16 m/s). Handing it to the surrogate saves
        the network from having to learn the curve's knee from WS alone.
        """
        from .turbines import ct_of

        return ct_of(
            self.default_type if turbine_type is None else turbine_type, ws
        )

    def label(
        self,
        target_positions: np.ndarray,
        source_positions: list[np.ndarray] | tuple[np.ndarray, ...] = (),
        ws: float | None = None,
        wd: float | None = None,
        ti: float | None = None,
        target_type=None,
        source_types=None,
        turbines=None,
    ) -> TeacherLabel:
        """Label one complete scene.

        Parameters
        ----------
        target_positions
            ``(N_t, 2)`` hidden turbine coordinates of the target farm.
        source_positions
            One ``(N_i, 2)`` array per neighbouring farm. May be empty, which
            must give ``r_U == 1`` exactly.

        Notes
        -----
        Runs exactly two simulations: the full scene and the isolated target.
        With no sources the two are the same array, so a single simulation is
        reused and the ratio is 1.0 by construction rather than by luck.
        """
        target_positions = np.asarray(target_positions, dtype=float)
        if target_positions.ndim != 2 or target_positions.shape[1] != 2:
            raise ValueError(f"target_positions must be (N, 2), got {target_positions.shape}")
        n_target = len(target_positions)
        if n_target == 0:
            raise ValueError("target farm has no turbines")

        ws = _cfg.WS if ws is None else float(ws)
        wd = float(_wrap_wd(_cfg.WD if wd is None else wd))
        ti = self.ti if ti is None else float(ti)

        sources = [np.asarray(p, dtype=float) for p in source_positions]
        for i, s in enumerate(sources):
            if s.ndim != 2 or s.shape[1] != 2:
                raise ValueError(f"source {i} positions must be (N, 2), got {s.shape}")

        target_types = self._types(target_positions, target_type)
        isolated = self.ws_eff(
            target_positions, ws=ws, wd=wd, ti=ti, types=target_types, turbines=turbines
        )
        u_isolated = float(isolated.mean())

        if not sources:
            # Identical simulation; r_U is exactly 1 by construction.
            u_full = u_isolated
            n_total = n_target
        else:
            # Target FIRST, so target turbines are indices 0 .. n_target-1.
            full_positions = np.vstack([target_positions, *sources])
            n_total = len(full_positions)
            full_types = np.concatenate(
                [target_types]
                + [
                    self._types(source, None if source_types is None else source_types[i])
                    for i, source in enumerate(sources)
                ]
            )
            full = self.ws_eff(
                full_positions, ws=ws, wd=wd, ti=ti, types=full_types, turbines=turbines
            )
            u_full = float(full[:n_target].mean())

        if u_isolated <= 0:
            raise ValueError(f"isolated target wind speed is {u_isolated}, cannot form a ratio")

        return TeacherLabel(
            u_target_full=u_full,
            u_target_isolated=u_isolated,
            r_u=u_full / u_isolated,
            ws=ws,
            wd=wd,
            ti=ti,
            n_sources=len(sources),
            n_turbines_total=n_total,
        )
