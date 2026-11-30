"""Flow-condition sampling, with turbulence derived from wind speed by OOWL.

Two changes from the fixed-condition prototype, both requested after review.

**Below cut-in to beyond cut-out.** Wind speed spans ``config.WS_RANGE``
(3-30 m/s since `v6`): turbines cut in from 2.5 m/s and ride through to 30 m/s,
and a stopped farm's idle or parked thrust still shapes the flow.

**Weibull, from OOWL.** Wind speed is drawn by OOWL's own site sampler
(``WindResource.sample``) from a truncated Weibull, one
site per call: mean wind speed uniform over
``config.WEIBULL_MEAN_WIND_SPEED_RANGE`` with shape ``config.WEIBULL_K``. So the
data follow what CorRES will actually be asked, and the tails are still
covered because the site varies. A uniform draw over 3-30 m/s had put 29 % of
cases above 22 m/s.

**TI is sampled from WS, not independently.** Turbulence and wind speed are not
independent in the field, and OOWL already encodes the relationship as
Dimitrov-style bounds on the standard deviation:

    sigma_min(U) = 0.025 * U
    sigma_max(U) = 0.18 * (6.8 + 0.75 * U + 3 * (10 / U) ** 2)

``oowl.resources.Turbulence`` is used directly rather than reimplemented,
and a quantile in ``[0, 1]`` places the case inside those bounds, so the whole
plausible turbulence range stays covered at every wind speed. The resulting
``TI = sigma_u / U`` is then strongly WS dependent, which an independent
``TI ~ U(0.04, 0.12)`` could not represent.

One correction is needed. Dimitrov's upper bound is a **load-extrapolation
envelope**, not an operating turbulence: at 4 m/s it gives sigma_u = 5.1 m/s,
i.e. TI = 128 %. Sampling it raw produces physically absurd cases. So the upper
bound is capped at ``config.TI_MAX`` *before* sampling -- clipping afterwards
would pile cases up on the cap and distort the distribution. The cap binds only
below ~13 m/s; above that Dimitrov's own bound is already tighter:

    WS [m/s]      4      6     10     15     20     25
    TI upper   0.25   0.25   0.25  0.233  0.203  0.187

Wind direction is **not** sampled. Because the surrogate works in the wind
frame, rotating a scene by theta and increasing WD by theta give a bit-identical
model input (verified to 1e-15 for the geometry and 8e-16 through PyWake's own
``r_U``). Angular diversity therefore belongs in the scene sampler's
source-placement angle at a fixed WD, which is both independent across scenes
and free of the "wind rotated away from where the farms were placed" failure
that a WD jitter caused.
"""

from __future__ import annotations

import numpy as np

from . import config as _cfg

__all__ = ["sigma_u_bounds", "sample_flow", "ti_range_at", "hub_wind_speed"]


def sigma_u_bounds(wind_speed: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """OOWL's Dimitrov-style ``(sigma_u_min, sigma_u_max)`` for given speeds.

    `oowl.resources.Turbulence` at its published defaults (0.025, I_ref 0.18),
    the same class in OOWL 01da2fb (also `oowl.coverage`) and 0.1.0.
    """
    from oowl.resources import Turbulence

    return Turbulence().bounds(wind_speed)


def hub_wind_speed(ws: np.ndarray | float, hub_height: np.ndarray | float) -> np.ndarray:
    """Free-stream speed at *hub_height* for speed *ws* at the reference height.

    The teacher's logarithmic profile (PyWake `LogShear`, fixed
    ``ROUGHNESS_LENGTH``): ``U(z) = U_ref ln(z / z0) / ln(h_ref / z0)``.
    """
    z0, h_ref = _cfg.ROUGHNESS_LENGTH, _cfg.SHEAR_REFERENCE_HEIGHT
    return np.asarray(ws, dtype=float) * np.log(np.asarray(hub_height, dtype=float) / z0) / np.log(h_ref / z0)


def _sigma_u_range(ws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(sigma_min, sigma_max)`` actually sampled at *ws*: OOWL's Dimitrov
    bounds with the upper one capped at ``config.TI_MAX``.

    Capped before sampling, not after: Dimitrov's upper bound is a load
    envelope (TI = 128 % at 4 m/s), and clipping afterwards would pile cases
    onto the cap instead of spreading them over the plausible band.
    """
    sigma_min, sigma_max = sigma_u_bounds(ws)
    sigma_max = np.minimum(sigma_max, _cfg.TI_MAX * ws)
    return np.minimum(sigma_min, sigma_max), sigma_max


def ti_range_at(wind_speed: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """The turbulence-intensity range actually sampled at *wind_speed*."""
    ws = np.asarray(wind_speed, dtype=float)
    lower, upper = _sigma_u_range(ws)
    return lower / ws, upper / ws


def sample_flow(
    rng: np.random.Generator, n: int, wd: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample ``n`` ``(ws, wd, ti)`` flow conditions.

    Wind speed from OOWL's truncated-Weibull site sampler for one site whose
    mean wind speed is drawn from ``config.WEIBULL_MEAN_WIND_SPEED_RANGE``.

    Turbulence is drawn as a quantile inside OOWL's Dimitrov bounds at that
    wind speed, capped at ``config.TI_MAX`` (OOWL's own sampler leaves them
    uncapped, which at 3 m/s allows TI above 200 %), so every case is a
    physically plausible (U, TI) pair.

    Wind direction is constant -- see the module docstring.
    """
    from oowl.resources import WindResource

    site = WindResource(
        n_sectors=1, mean_wind_speed=float(rng.uniform(*_cfg.WEIBULL_MEAN_WIND_SPEED_RANGE)),
        weibull_k=_cfg.WEIBULL_K,
    )
    ws = np.asarray(site.sample(
        int(n), u_min=_cfg.WS_RANGE[0], u_max=_cfg.WS_RANGE[1],
        seed=int(rng.integers(0, 2**31 - 1)),
    ).wind_speed, dtype=float)
    quantile = rng.uniform(*_cfg.TI_QUANTILE_RANGE, size=n)
    sigma_min, sigma_max = _sigma_u_range(ws)
    ti = (sigma_min + quantile * (sigma_max - sigma_min)) / ws
    direction = np.full(n, _cfg.WD if wd is None else float(wd))
    return ws, direction, ti
