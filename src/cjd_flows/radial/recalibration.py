"""Latent calibration error and radial latent recalibration.

Implements the *latent calibration* of

    V. Dheur, S. Ben Taieb, "Multivariate Latent Recalibration for Conditional
    Normalizing Flows", NeurIPS 2025 (arXiv:2505.16636).

For a flow ``z = f(x)`` with a radial base, let ``L = ||f(x) - loc||_p`` be the
latent norm and ``U = F_R(L)`` its probability integral transform (PIT) under
the norm law ``R`` of the base (Definition 1, Eq. 6 of the paper). The flow is
*latent calibrated* if ``U ~ Uniform(0, 1)``; the latent calibration error is
``L-ECE = ∫_0^1 |F_U(α) - α| dα`` (Eq. 7), see :func:`latent_pit` and
:func:`latent_ece`.

*Latent recalibration* (Eqs. 8, 9) replaces the latent ``z`` by ``R(z)`` with the
radial map ``R(z) = r(||z||)/||z|| · z`` and ``r = F_L^{-1} ∘ F_R``, where
``F_L`` is the CDF of the latent norms on a calibration set. Only the norm
changes, the direction is kept (so errors in the *direction* of the latents
cannot be repaired, as stated in the paper). The recalibrated model is
``f_new = R ∘ f``; since ``R`` maps the base law onto a radial law whose norm
law is exactly ``F_L`` (Proposition 1), it is implemented here as a **new radial
base**: :func:`fit_latent_recalibration` returns a :class:`RadialBase` whose norm
law is a :class:`TabulatedNorm` fitted to the calibration norms, and
:func:`recalibrate_flow` combines it with the *unchanged* bijection.

Why the constant determinant matters (not a claim of the paper). The bijection
is never touched, so ``log_abs_det()`` is the same constant before and after,
and the recalibrated density is ``log p_new(x) = log h_new(||f(x) - loc||) +
log_abs_det()``. If, in addition, the recalibrated radial profile ``h_new`` is
**strictly decreasing** (``project=True``), upper density level sets of the
recalibrated model are exactly the pre-images of norm balls, the density rank of
``x`` is the rank of ``||f(x) - loc||`` and latent calibration coincides with
calibration of the highest-density regions (HDR). For a profile that is not
strictly decreasing the two notions differ (the paper has to introduce a
separate HDR baseline for this reason, and notes that HDR calibration is only a
side effect of latent recalibration, Appendix H).

Finite-sample statement (Eqs. 15, 16 of the paper). If the estimated map sends
the ``i``-th order statistic of the ``n`` calibration norms into
``[(i - λ)/(n + 1), (i + λ)/(n + 1)]``, then ``P(F_L(L) ≤ α)`` lies within
``ε = (1 + λ)/(n + 1)`` of ``α``. The probability is *marginal* over data,
context and calibration set (not conditional on the context) and requires a
calibration set that was not used to train the flow. The smoothed
:class:`TabulatedNorm` fitted here does not satisfy the assumption with a known
``λ``; the statement holds for the empirical CDF (Eqs. 17, 18: the resulting
latent balls coincide with the conformal balls of
:func:`cjd_flows.conformal.conformal_radius`), and the smoothed law approaches
it as ``n`` grows.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Tuple

import torch
from torch import Tensor

from cjd_flows.core import Flow, StandardNormal, check_likelihood_fitted

from ._numerics import safe_log
from .base import RadialBase
from .norms import NormDistribution, _tensor

__all__ = [
    "TabulatedNorm",
    "RecalibrationReport",
    "latent_norms",
    "latent_pit",
    "latent_ece",
    "fit_latent_recalibration",
    "recalibrate_flow",
    "recalibration_report",
]

_MASS_FLOOR = 1e-300
_TABLES = ("log_knots", "masses", "cum", "log_q_end", "log_c", "tilt_", "tail_scale_")
_SQRT2 = math.sqrt(2.0)
#: ``log`` of the phantom mass of the tie-breaking surrogate tail of ``TabulatedNorm.log_sf``
#: without a tail (``e^{-700} ≈ 1e-304``, below ``_MASS_FLOOR``, so it changes no real survival value)
_SURROGATE_LOG_MASS = -700.0


# =========================================================================
# Tabulated norm law
# =========================================================================
class TabulatedNorm(NormDistribution):
    """Norm law with a piecewise power-law CDF (a tabulated radial profile).

    The law is given by knots ``0 < r_0 < ... < r_{M-1}`` and the probability
    masses ``m_j`` of the segments ``(r_{j-1}, r_j]`` (``r_{-1} = 0``). Inside a
    segment the CDF is linear in ``t = r^κ`` with ``κ = d - tilt``, i.e. the
    radial profile is ``h(r) = c_j r^{-tilt}``: constant for ``tilt = 0``
    (uniform on the Lp-ball shells in volume), strictly decreasing inside the
    segment for ``tilt > 0``. All segment computations are done with local
    exponents in the log domain (``exp(κ (s - s_j))`` with ``s = log r``, never
    ``r^d``), so any grid is representable, also for ``d`` in the hundreds.

    Optionally a Gaussian tail in ``log r`` with scale ``tail_scale`` is attached
    above the last knot, continuing the density of the last segment; its mass is
    part of the (exactly normalized) law. Without a tail the support ends at the
    last knot (``log_prob = -inf`` beyond).

    ``cdf``, ``icdf`` and ``log_prob`` are exact for this definition and
    ``rsample`` inverts the CDF. The tables are buffers: there are no learnable
    parameters and no gradients (a post-hoc, calibration-set law). The tables
    always stay in float64 (``.to`` moves them to another device but keeps
    their dtype; float32 could merge neighbouring knots and break the CDF);
    the computations run in float64 and the results have the module's dtype.

    Strict monotonicity. :meth:`profile_is_monotone` returns ``True`` only if the
    profile is *strictly* decreasing (``tilt > 0`` and strictly decreasing
    segment constants, positive mass on a prefix of the segments). A profile with
    plateaus (``tilt = 0``) reports ``False`` so that
    :func:`~cjd_flows.radial.levelsets.hdr_pvalue` uses its general path, which
    counts tied density values correctly (e.g. the uniform disk: every radius
    inside has density rank mass 1).

    Args:
        d: dimension.
        p: norm exponent.
        knots: increasing radii ``(M,)``, all ``> 0``.
        cdf: CDF values at the knots ``(M,)`` (non-decreasing, last value 1).
            ``cdf[0]`` is the mass of ``(0, r_0]``. Exactly one of ``cdf`` and
            ``masses`` must be given.
        masses: non-negative segment masses ``(M,)``, normalized to sum 1.
        tilt: tie-breaking exponent, ``0 <= tilt < d`` (profile ``∝ r^{-tilt}``
            inside a segment).
        tail_scale: scale (in ``log r``) of the Gaussian tail above the last
            knot; ``0`` for no tail.

    Attributes:
        projection_error: sup distance between the CDF before and after the
            projection of :meth:`from_radii` (``0`` otherwise).
    """

    def __init__(
        self,
        d: int,
        p: float = 2.0,
        knots: Optional[Tensor] = None,
        cdf: Optional[Tensor] = None,
        masses: Optional[Tensor] = None,
        tilt: float = 0.0,
        tail_scale: float = 0.0,
    ):
        super().__init__(d, p)
        tilt, tail_scale = float(tilt), float(tail_scale)
        if not (math.isfinite(tilt) and 0.0 <= tilt < self.d):
            raise ValueError(f"tilt must satisfy 0 <= tilt < d={self.d}, got {tilt}")
        if not (math.isfinite(tail_scale) and tail_scale >= 0.0):
            raise ValueError(f"tail_scale must be finite and >= 0, got {tail_scale}")
        if knots is None:
            raise ValueError("knots must be given")
        if (cdf is None) == (masses is None):
            raise ValueError("exactly one of cdf and masses must be given")
        r = torch.as_tensor(knots).detach().to(device="cpu", dtype=torch.float64)
        if r.dim() != 1 or r.numel() < 1:
            raise ValueError(f"knots must be a non-empty 1-D tensor, got shape {tuple(r.shape)}")
        if not bool(torch.isfinite(r).all()) or not bool((r > 0).all()):
            raise ValueError("knots must be finite and positive")
        if r.numel() > 1 and not bool((r[1:] > r[:-1]).all()):
            raise ValueError("knots must be strictly increasing")
        m = self._masses_from(r.numel(), cdf, masses)
        f64 = dict(dtype=torch.float64)
        # tilt and tail scale are buffers too, so a loaded state dict carries them
        self.register_buffer("tilt_", torch.tensor(tilt, **f64))
        self.register_buffer("tail_scale_", torch.tensor(tail_scale, **f64))
        self._set_tables(r.log(), m)
        self.projection_error = 0.0
        self.to(torch.float64)
        # load_state_dict replaces the buffers; the derived values must follow them
        self.register_load_state_dict_post_hook(lambda module, _keys: module._refresh())

    @property
    def tilt(self) -> float:
        return float(self.tilt_)

    @property
    def tail_scale(self) -> float:
        return float(self.tail_scale_)

    def _refresh(self) -> None:
        """Recomputes every derived table and value from ``log_knots``, ``masses``, tilt and tail scale."""
        tilt = self.tilt
        if not (math.isfinite(tilt) and 0.0 <= tilt < self.d):
            raise ValueError(f"loaded tilt {tilt} is invalid for d={self.d}")
        dev = self.log_knots.device
        s = self.log_knots.detach().to(device="cpu", dtype=torch.float64)
        m = self.masses.detach().to(device="cpu", dtype=torch.float64)
        self._set_tables(s, m)
        for k in _TABLES:
            self._buffers[k] = self._buffers[k].to(device=dev)

    def _set_tables(self, s: Tensor, m: Tensor) -> None:
        tilt, tail_scale = self.tilt, self.tail_scale
        kappa = float(self.d) - tilt
        delta = torch.cat([torch.full((1,), math.inf, dtype=torch.float64), s[1:] - s[:-1]])
        log_den = torch.log(-torch.expm1(-kappa * delta))  # 0 for the first segment (delta = inf)
        big_a = m.log() + math.log(kappa) - log_den  # log q at the right end of each segment
        big_c = big_a - kappa * s  # log q(s) = C_j + κ s, log h = C_j - tilt s - log dV
        n_pos = int((m > 0).sum())
        strict = False
        if tilt > 0.0 and bool((m[:n_pos] > 0).all()):
            strict = bool((big_c[1:n_pos] < big_c[: n_pos - 1]).all())

        tau = 0.0
        if tail_scale > 0.0 and math.isfinite(float(big_a[-1])):
            tau = math.exp(float(big_a[-1])) * tail_scale * math.sqrt(math.pi / 2.0)
        lo, hi = self._bounds(s, m, kappa, tail_scale if tau > 0 else 0.0)

        self.register_buffer("log_knots", s)
        self.register_buffer("masses", m)
        self.register_buffer("cum", torch.cumsum(m, 0))
        self.register_buffer("log_q_end", big_a)
        self.register_buffer("log_c", big_c)
        self._kappa = kappa
        self._tau = tau
        self._log_z = math.log1p(tau)
        self._strict = strict
        self._lo, self._hi = lo, hi

    @staticmethod
    def _masses_from(n: int, cdf: Optional[Tensor], masses: Optional[Tensor]) -> Tensor:
        if cdf is not None:
            c = torch.as_tensor(cdf).detach().to(device="cpu", dtype=torch.float64)
            if c.shape != (n,):
                raise ValueError(f"cdf must have shape ({n},), got {tuple(c.shape)}")
            if not bool(torch.isfinite(c).all()) or bool((c < 0).any()) or bool((c > 1 + 1e-6).any()):
                raise ValueError("cdf values must be finite and in [0, 1]")
            if n > 1 and bool((c[1:] < c[:-1]).any()):
                raise ValueError("cdf must be non-decreasing")
            if abs(float(c[-1]) - 1.0) > 1e-6:
                raise ValueError(f"the last cdf value must be 1, got {float(c[-1])}")
            m = torch.cat([c[:1], c[1:] - c[:-1]]).clamp_min(0.0)
        else:
            m = torch.as_tensor(masses).detach().to(device="cpu", dtype=torch.float64)
            if m.shape != (n,):
                raise ValueError(f"masses must have shape ({n},), got {tuple(m.shape)}")
            if not bool(torch.isfinite(m).all()) or bool((m < 0).any()):
                raise ValueError("masses must be finite and non-negative")
        total = float(m.sum())
        if not total > 0:
            raise ValueError("the total mass must be positive")
        return m / total

    @staticmethod
    def _bounds(s: Tensor, m: Tensor, kappa: float, tail: float) -> Tuple[float, float]:
        """``log r`` interval holding all but ~1e-12 of the mass."""
        j0 = int(torch.nonzero(m > 0)[0])
        if j0 == 0:
            lo = float(s[0]) + min(0.0, math.log(1e-12 / float(m[0])) / kappa)
        else:
            lo = float(s[j0 - 1])
        return lo, float(s[-1]) + 8.0 * tail

    # ----------------------------------------------------------- constructors
    @classmethod
    def from_radii(
        cls,
        radii: Tensor,
        d: int,
        p: float = 2.0,
        bandwidth: Optional[float] = None,
        n_knots: int = 2048,
        project: bool = False,
        tilt: Optional[float] = None,
        tail: bool = True,
    ) -> TabulatedNorm:
        """Smooth CDF of observed radii: a Gaussian KDE of ``log r``.

        The CDF of the KDE is tabulated at ``n_knots`` knots spanning the data
        range extended by 8 bandwidths on both sides (the mass outside is ``< 1e-15``;
        with ``tail=True`` a Gaussian tail of the KDE bandwidth is attached above).
        The fit is a CPU routine in float64 (the radii are moved to the CPU).

        With ``project=True`` the CDF is replaced by its least concave majorant in
        the volume coordinate ``t = r^κ``, i.e. the law is projected onto
        non-increasing radial profiles (upper density level sets become balls);
        with ``tilt > 0`` (default ``1e-3`` when projecting) the profile is
        strictly decreasing, ties being broken towards smaller radii. The
        distortion is reported in ``projection_error``: for latent norms that
        concentrate on a thin shell (typical for a well-fitted Gaussian base in
        high dimension) the projection moves a lot of mass and this option is
        only appropriate if the calibration norms really have a decreasing
        profile.

        Args:
            radii: observed radii, any shape (flattened), ``> 0``.
            d: dimension of the latent space.
            p: norm exponent.
            bandwidth: KDE bandwidth in ``log r`` (default: Silverman's rule on
                ``log r``).
            n_knots: number of knots (at least 8).
            project: project onto non-increasing profiles.
            tilt: tie-breaking exponent (default ``1e-3`` if ``project`` else ``0``).
            tail: attach the Gaussian tail.

        Returns:
            A :class:`TabulatedNorm` (float64, CPU).
        """
        r = torch.as_tensor(radii).detach().reshape(-1).to(device="cpu", dtype=torch.float64)
        n = r.numel()
        if n < 1:
            raise ValueError("radii must not be empty")
        if not bool(torch.isfinite(r).all()):
            raise ValueError("radii must be finite (the flow produced non-finite latents?)")
        if not bool((r > 0).all()):
            raise ValueError("radii must be positive")
        if int(n_knots) < 8:
            raise ValueError("n_knots must be at least 8")
        s = r.log()
        if bandwidth is None:
            if n < 2:
                raise ValueError("a bandwidth must be given for a single radius")
            sd = float(s.std())
            iqr = float(torch.quantile(s, 0.75) - torch.quantile(s, 0.25)) / 1.34
            sig = min(sd, iqr) if iqr > 0 else sd
            bandwidth = 0.9 * sig * n ** (-0.2)
        bw = float(bandwidth)
        if not (math.isfinite(bw) and bw > 0):
            raise ValueError("bandwidth must be positive (the radii may all be identical: pass bandwidth)")
        grid = torch.linspace(float(s.min()) - 8 * bw, float(s.max()) + 8 * bw, int(n_knots), dtype=torch.float64)
        cdf = torch.empty_like(grid)
        sf = torch.empty_like(grid)
        chunk = max(1, 4_000_000 // n)
        for i in range(0, grid.numel(), chunk):
            z = (grid[i : i + chunk, None] - s[None, :]) / bw
            cdf[i : i + chunk] = torch.special.ndtr(z).mean(1)
            sf[i : i + chunk] = torch.special.ndtr(-z).mean(1)
        # segment masses; the upper half is differenced on the survival function (no cancellation near 1)
        m = torch.empty_like(grid)
        m[0] = cdf[0]
        m[1:] = torch.where(cdf[1:] <= 0.5, cdf[1:] - cdf[:-1], sf[:-1] - sf[1:])
        m = m.clamp_min(_MASS_FLOOR)
        tilt_ = (1e-3 if project else 0.0) if tilt is None else float(tilt)
        scale = bw if tail else 0.0
        knots = grid.exp()
        raw = cls(d, p, knots, masses=m, tilt=tilt_, tail_scale=scale)
        if not project:
            return raw
        keep, m_proj = _concave_majorant(grid, m, float(d) - tilt_)
        out = cls(d, p, knots[keep], masses=m_proj, tilt=tilt_, tail_scale=scale)
        out.projection_error = float((out.cdf(knots) - raw.cdf(knots)).abs().max())
        return out

    # ------------------------------------------------------------- internals
    def _apply(self, fn, recurse=True):
        # The tables follow the device but stay float64 (see the class docstring).
        tables = {k: self._buffers[k] for k in _TABLES if k in self._buffers}
        super()._apply(fn, recurse)
        for k, t in tables.items():
            self._buffers[k] = t.to(device=self._ref.device)
        return self

    def _in(self, x: Tensor) -> Tensor:
        """Input on the module's device, in float64 (keeps a float64 input exact)."""
        x = torch.as_tensor(x)
        if not x.is_floating_point():
            x = x.to(self._ref.dtype)
        return x.to(device=self._ref.device, dtype=torch.float64)

    @property
    def n_knots(self) -> int:
        return int(self.log_knots.numel())

    def _locate(self, flat: Tensor) -> Tensor:
        """Index of the first knot ``>= s`` (``M`` above the last knot)."""
        return torch.searchsorted(self.log_knots, flat.detach().contiguous())

    def _tail_log_q(self, flat: Tensor) -> Tensor:
        if self._tau <= 0.0:
            return torch.full_like(flat, -math.inf)
        z = (flat - self.log_knots[-1]) / self.tail_scale
        return self.log_q_end[-1] - 0.5 * z * z

    # ---------------------------------------------------------------- density
    def log_prob_log_radius(self, s: Tensor) -> Tensor:
        s = _tensor(s, self._ref)
        return self._log_prob_s64(self._in(s).reshape(-1)).reshape(s.shape).to(s.dtype)

    def _log_prob_s64(self, flat: Tensor) -> Tensor:
        """Log-density of ``log R`` for a flat float64 tensor (float64 result)."""
        j = self._locate(flat)
        jc = j.clamp(max=self.n_knots - 1)
        inside = self.log_c[jc] + self._kappa * flat
        return torch.where(j < self.n_knots, inside, self._tail_log_q(flat)) - self._log_z

    def log_profile_log_radius(self, s: Tensor, d: Optional[int] = None) -> Tensor:
        if d is not None and d != self.d:
            return super().log_profile_log_radius(s, d)
        # constant per segment for tilt = 0 *exactly* (no rounding noise from r-dependent terms)
        s = _tensor(s, self._ref)
        return self._log_profile_s64(self._in(s).reshape(-1)).reshape(s.shape).to(s.dtype)

    def _log_profile_s64(self, flat: Tensor) -> Tensor:
        """``log h(e^s)`` for a flat float64 tensor (float64 result)."""
        j = self._locate(flat)
        jc = j.clamp(max=self.n_knots - 1)
        inside = self.log_c[jc] - self.tilt * flat
        tail = self._tail_log_q(flat) - self.d * flat
        return torch.where(j < self.n_knots, inside, tail) - self._log_z - self.log_dV

    def log_prob(self, r: Tensor) -> Tensor:
        # log r in float64: a float32 log could put a radius into the wrong segment
        r = _tensor(r, self._ref)
        flat = safe_log(self._in(r)).reshape(-1)
        return (self._log_prob_s64(flat) - flat).reshape(r.shape).to(r.dtype)

    def log_profile(self, r: Tensor) -> Tensor:
        r = _tensor(r, self._ref)
        flat = safe_log(self._in(r)).reshape(-1)
        return self._log_profile_s64(flat).reshape(r.shape).to(r.dtype)

    def cdf(self, r: Tensor) -> Tensor:
        r = _tensor(r, self._ref)
        r64 = self._in(r)
        out = self._cdf_s64(safe_log(r64).reshape(-1))
        # safe_log maps r <= 0 to a tiny positive radius; the CDF there is exactly 0
        out = torch.where(r64.reshape(-1) > 0, out, torch.zeros_like(out))
        return out.clamp(0.0, 1.0).reshape(r.shape).to(r.dtype)

    def _cdf_s64(self, flat: Tensor) -> Tensor:
        """CDF of ``log R`` at a flat float64 ``s`` from the prefix sums (float64, unclamped)."""
        m_knots, kappa = self.n_knots, self._kappa
        j = self._locate(flat)
        jc = j.clamp(max=m_knots - 1)
        prev = (jc - 1).clamp(min=0)
        s_j, s_p = self.log_knots[jc], self.log_knots[prev]
        first = jc == 0
        f_first = self.masses[0] * torch.exp(kappa * (flat - s_j))
        width = torch.where(first, torch.ones_like(s_j), kappa * (s_j - s_p))
        x = kappa * (flat - s_p)
        u = torch.exp(-kappa * (s_j - flat)) * (-torch.expm1(-x)) / (-torch.expm1(-width))
        f_seg = torch.where(first, f_first, self.cum[prev] + self.masses[jc] * u)
        if self._tau > 0.0:
            f_up = 1.0 + self._tau * torch.erf((flat - self.log_knots[-1]) / (self.tail_scale * _SQRT2))
        else:
            f_up = torch.ones_like(flat)
        return torch.where(j < m_knots, f_seg, f_up) / math.exp(self._log_z)

    def log_sf_log_radius(self, s: Tensor) -> Tensor:
        """``log P(log R >= s)`` from survival sums of the segment masses (float64).

        Inside segment ``j`` the survival mass is
        ``Σ_{i > j} m_i + m_j (1 - u) + τ`` (``u`` the fraction of the segment
        below ``s``, ``τ`` the tail mass), a sum of non-negative terms without
        ``1 - cdf`` cancellation. Above the last knot it is the Gaussian tail
        ``τ erfc(z / √2)`` with ``log erfc(z/√2) = log 2 + log_ndtr(-z)``, finite
        and strictly decreasing for every radius.

        Without a tail (``tail_scale = 0``) the law has no mass beyond the last
        knot ``r_last``, so the exact value there is ``-inf`` and every radius
        beyond would tie. Instead a **surrogate tail** is returned, a
        tie-breaker and not a probability: a phantom mass
        ``τ0 = e^{-700} ≈ 1e-304`` (below every segment mass of
        :meth:`from_radii`) decaying like ``(r / r_last)^{-κ}``, i.e.
        ``log_sf = -700 - κ (log r - log r_last)`` beyond the last knot and
        ``log(S(r) + τ0)`` inside. The result is finite and strictly decreasing
        for every finite radius beyond the table, continuous at ``r_last``,
        and equal to the exact value wherever ``S(r) ≫ 1e-304``.

        Lower tail. Where the CDF is below ``1/2`` the result is ``log1p(-F)``
        with ``F`` from the prefix sums (:meth:`cdf`), which resolves small
        CDF values; a survival sum near the total would round to the same
        value for every ``F ≲ 1e-16``. ``s = +inf`` gives ``-inf``.
        """
        s = s.to(device=self._ref.device, dtype=torch.float64)
        shape, flat = s.shape, s.reshape(-1)
        m_knots, kappa = self.n_knots, self._kappa
        m = self.masses
        after = torch.cat([torch.flip(torch.cumsum(torch.flip(m[1:], [0]), 0), [0]), m.new_zeros(1)])
        j = self._locate(flat)
        jc = j.clamp(max=m_knots - 1)
        prev = (jc - 1).clamp(min=0)
        s_j, s_p = self.log_knots[jc], self.log_knots[prev]
        first = jc == 0
        x = (kappa * (flat - s_j)).clamp(max=0.0)
        width = torch.where(first, torch.ones_like(s_j), kappa * (s_j - s_p))
        one_m_u = torch.where(first, -torch.expm1(x), -torch.expm1(x) / -torch.expm1(-width))
        extra = self._tau if self._tau > 0.0 else math.exp(_SURROGATE_LOG_MASS)
        # clamp: the survival mass is <= 1 + τ, the clamp only removes rounding (log of 1 + 1e-15)
        inside = (torch.log(after[jc] + m[jc] * one_m_u + extra) - self._log_z).clamp(max=0.0)
        if self._tau > 0.0:
            z = (flat - self.log_knots[-1]) / self.tail_scale
            upper = math.log(self._tau) + math.log(2.0) + torch.special.log_ndtr(-z) - self._log_z
        else:
            upper = _SURROGATE_LOG_MASS - kappa * (flat - self.log_knots[-1])
        out = torch.where(j < m_knots, inside, upper)
        cdf = self._cdf_s64(flat)
        low = cdf < 0.5
        out = torch.where(low, torch.log1p(-cdf.clamp(0.0, 0.5)), out)
        out = torch.where(torch.isposinf(flat), torch.full_like(out, -math.inf), out)
        return out.reshape(shape)

    def icdf(self, q: Tensor) -> Tensor:
        q = _tensor(q, self._ref)
        flat = self._in(q).reshape(-1).clamp(0.0, 1.0)
        m_knots, kappa = self.n_knots, self._kappa
        qz = flat * math.exp(self._log_z)
        j = torch.searchsorted(self.cum, qz.contiguous(), right=True).clamp(max=m_knots - 1)
        prev = (j - 1).clamp(min=0)
        m_j = self.masses[j]
        safe_m = torch.where(m_j > 0, m_j, torch.ones_like(m_j))
        base = torch.where(j > 0, self.cum[prev], torch.zeros_like(qz))
        u = ((qz - base) / safe_m).clamp(0.0, 1.0)
        s_j, s_p = self.log_knots[j], self.log_knots[prev]
        width = kappa * (s_j - s_p)
        x = torch.logaddexp(torch.log(u) + width, torch.log1p(-u))  # log(1 + u expm1(width)), no overflow
        s_seg = torch.where(j == 0, self.log_knots[0] + torch.log(u) / kappa, s_p + x / kappa)
        s_seg = torch.minimum(s_seg, s_j)
        if self._tau > 0.0:
            top = 1.0 - 2.0**-53
            pt = ((qz - 1.0) / self._tau).clamp(0.0, top)
            s_tail = self.log_knots[-1] + self.tail_scale * _SQRT2 * torch.erfinv(pt)
            s_seg = torch.where(qz <= 1.0, s_seg, s_tail)
        return torch.exp(s_seg).reshape(q.shape).to(q.dtype)

    def rsample(self, sample_shape=()) -> Tensor:
        """Samples by CDF inversion (no gradient: the tables are fixed)."""
        from cjd_flows.core import as_shape

        shape = as_shape(sample_shape)
        q = torch.rand(shape, dtype=self._dtype, device=self._device)
        return self.icdf(q.clamp_min(torch.finfo(self._dtype).tiny))

    def log_radius_bounds(self) -> Tuple[float, float]:
        return self._lo, self._hi

    def profile_is_monotone(self, d: Optional[int] = None) -> bool:
        """``True`` iff the profile is strictly decreasing (see the class docstring)."""
        if d is None or d == self.d:
            return self._strict
        return self._numeric_profile_monotone(d)

    def extra_repr(self) -> str:
        return f"d={self.d}, p={self.p}, n_knots={self.n_knots}, tilt={self.tilt}, tail_scale={self.tail_scale}"


def _concave_majorant(log_knots: Tensor, masses: Tensor, kappa: float) -> Tuple[List[int], Tensor]:
    """Least concave majorant of the CDF in the coordinate ``t = exp(κ s)``.

    Slopes are compared in the log domain, so ``t`` is never formed.

    Returns:
        The indices of the retained knots and the masses of the merged segments.
    """
    s = log_knots.tolist()
    mass = (masses / masses.sum()).to(torch.float64)
    cum = torch.cumsum(mass, 0).tolist()
    # survival sums sf[k] = sum(mass[k:]); masses of segments near the top are
    # differenced on them (no cancellation of small upper-tail masses near 1)
    sf = (torch.flip(torch.cumsum(torch.flip(mass, [0]), 0), [0]).tolist()) + [0.0]
    n = len(s)

    def seg_mass(i: int, j: int) -> float:
        """Mass of the knots ``i+1 .. j`` (``i = -1``: from the start)."""
        lo = cum[i] if i >= 0 else 0.0
        if lo <= 0.5:
            return cum[j] - lo
        return sf[i + 1] - sf[j + 1]

    def log_slope(i: int, j: int) -> float:
        df = seg_mass(i, j)
        if df <= 0.0:
            return -math.inf
        out = math.log(df) - kappa * s[j]
        if i >= 0:
            out -= math.log(-math.expm1(-kappa * (s[j] - s[i])))
        return out

    stack = [-1]
    for j in range(n):
        while len(stack) >= 2 and log_slope(stack[-2], stack[-1]) <= log_slope(stack[-1], j):
            stack.pop()
        stack.append(j)
    keep = stack[1:]
    m = torch.tensor(
        [seg_mass(keep[k - 1] if k > 0 else -1, keep[k]) for k in range(len(keep))], dtype=torch.float64
    ).clamp_min(0.0)
    if not float(m.sum()) > 0:
        raise ValueError("projection produced an empty law")
    return keep, m


# =========================================================================
# Latent norms, PIT and calibration error
# =========================================================================
def _check_flow(flow: Flow) -> RadialBase | StandardNormal:
    if not isinstance(flow, Flow):
        raise TypeError(f"flow must be a cjd_flows.Flow, got {type(flow)}")
    base = flow.base
    if not isinstance(base, (RadialBase, StandardNormal)):
        raise TypeError(
            f"latent calibration needs a RadialBase or StandardNormal base, got {type(base).__name__}"
        )
    return base


def _check_data(flow: Flow, x: Tensor) -> Tensor:
    x = torch.as_tensor(x)
    if x.dim() != len(flow.event_shape) + 1 or tuple(x.shape[1:]) != tuple(flow.event_shape):
        raise ValueError(f"x must have shape (N, *{tuple(flow.event_shape)}), got {tuple(x.shape)}")
    if x.shape[0] < 1:
        raise ValueError("x must contain at least one point")
    return x


def _expand_context(flow: Flow, context: Optional[Tensor], n: int, ref: Tensor) -> Optional[Tensor]:
    """Context of shape ``(n, context_dim)`` for the whole data set (shared contexts are broadcast).

    Accepts what :class:`~cjd_flows.core.Flow` accepts: ``(n, c)``, a shared ``(1, c)`` or ``(c,)``
    (or ``(n,)`` for ``context_dim == 1``). Done before slicing into batches.
    """
    if context is None:
        return None
    if flow.context_dim == 0:
        raise ValueError("context was given, but the flow has context_dim=0")
    c = torch.as_tensor(context).detach()  # stays on its device; batches are moved one at a time
    if c.dim() == 0:
        c = c.reshape(1)
    if c.dim() == 1:
        c = c.unsqueeze(-1) if flow.context_dim == 1 else c.unsqueeze(0)
    if c.dim() != 2 or c.shape[-1] != flow.context_dim:
        raise ValueError(f"context must have {flow.context_dim} features, got shape {tuple(context.shape)}")
    if c.shape[0] == 1 and n > 1:
        c = c.expand(n, -1)
    if c.shape[0] != n:
        raise ValueError(f"context has {c.shape[0]} rows for {n} data points")
    return c


@contextmanager
def _inference(flow: Flow) -> Iterator[None]:
    """Eval mode without gradients; the previous mode of *every* submodule is restored."""
    saved = [(m, m.training) for m in flow.modules()]
    flow.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for m, mode in saved:
            m.training = mode


def _batches(
    flow: Flow, x: Tensor, context: Optional[Tensor], batch_size: int
) -> Iterator[Tuple[Tensor, Optional[Tensor]]]:
    if int(batch_size) < 1:
        raise ValueError("batch_size must be >= 1")
    ref = flow._ref()
    x = _check_data(flow, x).detach()  # not moved as a whole: only one batch at a time is on the device
    ctx = _expand_context(flow, context, x.shape[0], ref)
    kw = dict(device=ref.device, dtype=ref.dtype)
    for i in range(0, x.shape[0], int(batch_size)):
        yield x[i : i + batch_size].to(**kw), None if ctx is None else ctx[i : i + batch_size].to(**kw)


def _norm_cdf_fn(base: RadialBase | StandardNormal) -> Callable[[Tensor], Tensor]:
    if isinstance(base, RadialBase):
        return base.norm.cdf
    from cjd_flows.scores import _chi_cdf

    d = base.dim
    return lambda r: _chi_cdf(r, d)


def latent_norms(flow: Flow, x: Tensor, context: Optional[Tensor] = None, batch_size: int = 1024) -> Tensor:
    """Latent norms ``||f(x) - loc||_p`` of the data ``x`` (eval mode, no gradient).

    Args:
        flow: a :class:`~cjd_flows.core.Flow` with a :class:`RadialBase` or
            :class:`~cjd_flows.core.StandardNormal` base.
        x: data ``(N, *event_shape)``; moved to the device and dtype of the flow.
        context: optional context ``(N, c)``; a shared context ``(1, c)`` or
            ``(c,)`` is broadcast to all points.
        batch_size: evaluation batch size.

    Returns:
        Tensor ``(N,)`` of norms, on the device and with the dtype of the flow.
    """
    from cjd_flows.scores import latent_norm

    base = _check_flow(flow)
    with _inference(flow):
        out = [latent_norm(base, flow.transform(xb, cb)) for xb, cb in _batches(flow, x, context, batch_size)]
    return torch.cat(out)


def latent_pit(flow: Flow, x: Tensor, context: Optional[Tensor] = None, batch_size: int = 1024) -> Tensor:
    """PIT of the latent norms, ``U = F_R(||f(x) - loc||_p)`` (Eq. 6 of Dheur & Ben Taieb, 2025).

    ``F_R`` is the CDF of the norm law of the base (``chi(d)`` for a standard
    normal base). The flow is latent calibrated if ``U`` is uniform.

    Args:
        flow, x, context, batch_size: as in :func:`latent_norms`.

    Returns:
        Tensor ``(N,)`` in ``[0, 1]`` with the dtype of the latent norms.
    """
    base = _check_flow(flow)
    r = latent_norms(flow, x, context, batch_size)
    with torch.no_grad():
        return _norm_cdf_fn(base)(r).to(r.dtype).clamp(0.0, 1.0)


def _sorted_pit(pit: Tensor) -> Tensor:
    u = torch.as_tensor(pit).detach().reshape(-1).to(torch.float64)
    if u.numel() == 0:
        raise ValueError("pit must not be empty")
    if not bool(torch.isfinite(u).all()) or bool((u < 0).any()) or bool((u > 1).any()):
        raise ValueError("pit values must be finite and lie in [0, 1]")
    return torch.sort(u).values


def latent_ece(pit: Tensor) -> float:
    """Latent calibration error ``∫_0^1 |F_U(α) - α| dα`` (L-ECE, Eq. 7 of Dheur & Ben Taieb, 2025).

    ``F_U`` is the empirical CDF of the PIT values; the integral of the
    piecewise-linear integrand is computed exactly from the sorted values. It
    is ``0`` for a perfectly calibrated model and at most ``1/2``.

    Args:
        pit: PIT values in ``[0, 1]`` (any shape), e.g. from :func:`latent_pit`.

    Returns:
        The L-ECE as a Python float (computed in float64).
    """
    u = _sorted_pit(pit)
    n = u.numel()
    edges = torch.cat([u.new_zeros(1), u, u.new_ones(1)])
    a, b = edges[:-1], edges[1:]
    c = torch.arange(n + 1, device=u.device, dtype=u.dtype) / n  # F_U on [u_(i), u_(i+1))
    mid, w = 0.5 * (a + b), b - a
    inside = 0.5 * ((c - a) ** 2 + (b - c) ** 2)
    val = torch.where(c <= a, w * (mid - c), torch.where(c >= b, w * (c - mid), inside))
    return float(val.sum())


def _ks_uniform(pit: Tensor) -> float:
    """Kolmogorov-Smirnov distance of the PIT values to ``Uniform(0, 1)``."""
    u = _sorted_pit(pit)
    n = u.numel()
    i = torch.arange(1, n + 1, device=u.device, dtype=u.dtype)
    return float(torch.maximum((i / n - u).max(), (u - (i - 1) / n).max()).clamp_min(0.0))


# =========================================================================
# Recalibration
# =========================================================================
def fit_latent_recalibration(
    flow: Flow,
    x_cal: Tensor,
    context: Optional[Tensor] = None,
    *,
    bandwidth: Optional[float] = None,
    n_knots: int = 2048,
    project: bool = False,
    tilt: Optional[float] = None,
    batch_size: int = 1024,
) -> RadialBase:
    """Radial latent recalibration (Dheur & Ben Taieb, NeurIPS 2025, Eqs. 8, 9, Prop. 1).

    Fits the norm law of the latent norms on a calibration set and returns a new
    :class:`RadialBase` (same ``p`` and centre) whose norm law is a
    :class:`TabulatedNorm`. ``Flow(flow.bijection, new_base)`` is the
    recalibrated model (:func:`recalibrate_flow`); the bijection and its
    constant log-determinant are untouched and ``flow`` is not modified.

    For a conditional flow the contexts of the calibration points are passed to
    the flow, the radial map is the same for every context (the paper's setting),
    and the guarantee is marginal over the context.

    Use a calibration set that was not used to train the flow, otherwise the
    norms are too small and the finite-sample statement of the paper does not
    apply. Latent recalibration only changes the norm: it cannot repair errors in
    the direction of the latents.

    Args:
        flow: the flow (base: :class:`RadialBase` or ``StandardNormal``).
        x_cal: calibration data ``(N, *event_shape)``.
        context: optional context, see :func:`latent_norms`.
        bandwidth: KDE bandwidth in ``log r`` (see :meth:`TabulatedNorm.from_radii`).
        n_knots: number of tabulation knots.
        project: project the law onto strictly decreasing radial profiles, so
            that upper level sets are balls and latent calibration coincides with
            HDR calibration; see :meth:`TabulatedNorm.from_radii` for the
            distortion (``base.norm.projection_error``).
        tilt: tie-breaking exponent, see :meth:`TabulatedNorm.from_radii`.
        batch_size: evaluation batch size.

    Returns:
        The recalibrated base, on the device and with the dtype of the flow's
        base; a fixed (non-learnable) centre equal to the original one.
    """
    base = _check_flow(flow)
    radii = latent_norms(flow, x_cal, context, batch_size)
    p = base.p if isinstance(base, RadialBase) else 2.0
    norm = TabulatedNorm.from_radii(
        radii, base.dim, p, bandwidth=bandwidth, n_knots=n_knots, project=project, tilt=tilt
    )
    new = RadialBase(base.event_shape, p, norm)
    ref = base.loc if isinstance(base, RadialBase) else flow._ref()
    new = new.to(device=ref.device, dtype=ref.dtype)
    if isinstance(base, RadialBase):
        with torch.no_grad():  # copy into the already converted buffer: keeps a float64 centre exact
            new.loc.copy_(base.loc.detach())
    new.train(base.training)
    return new


def recalibrate_flow(flow: Flow, x_cal: Tensor, context: Optional[Tensor] = None, **kwargs) -> Flow:
    """A recalibrated copy of ``flow``: the same bijection with the base of :func:`fit_latent_recalibration`.

    The bijection module is *shared* with ``flow`` (not copied) and not modified,
    so ``log_abs_det()`` is the same constant; the new flow has the same
    ``context_dim``, ``default_context``, ``event_shape`` and training mode.

    Args:
        flow: the flow to recalibrate.
        x_cal: calibration data.
        context: optional calibration context.
        **kwargs: forwarded to :func:`fit_latent_recalibration`.

    Returns:
        The recalibrated :class:`~cjd_flows.core.Flow`.
    """
    base = fit_latent_recalibration(flow, x_cal, context, **kwargs)
    new = Flow(
        flow.bijection,
        base,
        context_dim=flow.context_dim,
        default_context=flow.default_context,
        event_shape=flow.event_shape,
    )
    # Only the wrapper's own flag: train() would recurse into the bijection,
    # which is shared with ``flow`` and may have deliberately mixed modes.
    new.training = flow.training
    # the map f is unchanged, so is the objective it was trained with
    new.objective = getattr(flow, "objective", new.objective)
    return new


@dataclass(frozen=True)
class RecalibrationReport:
    """Before/after diagnostics of a recalibration, see :func:`recalibration_report`.

    Attributes:
        n: number of evaluation points.
        ece_before, ece_after: L-ECE of the original / recalibrated flow.
        ks_before, ks_after: KS distance of the latent-norm PIT to uniform.
        nll_before, nll_after: mean negative log-likelihood. The gain
            ``nll_before - nll_after`` is the part of the misfit that is *radial*;
            what remains after recalibration is directional (or noise).
    """

    n: int
    ece_before: float
    ece_after: float
    ks_before: float
    ks_after: float
    nll_before: float
    nll_after: float


def _mean_nll(flow: Flow, x: Tensor, context: Optional[Tensor], batch_size: int) -> float:
    total, n = 0.0, 0
    with _inference(flow):
        for xb, cb in _batches(flow, x, context, batch_size):
            total += float((-flow.log_prob(xb, cb)).double().sum())
            n += xb.shape[0]
    return total / n


def recalibration_report(
    flow: Flow,
    recalibrated: Flow,
    x: Tensor,
    context: Optional[Tensor] = None,
    batch_size: int = 1024,
    allow_unfitted_likelihood: bool = False,
) -> RecalibrationReport:
    """L-ECE, KS distance of the PIT and mean NLL of a flow before and after recalibration.

    Evaluate on data that was not used to fit the recalibration (held-out data);
    on the calibration set itself the recalibrated PIT is uniform by construction.

    Args:
        flow: the original flow.
        recalibrated: the recalibrated flow, e.g. from :func:`recalibrate_flow`.
        x: evaluation data ``(N, *event_shape)``.
        context: optional context.
        batch_size: evaluation batch size.
        allow_unfitted_likelihood: report the NLL also for flows whose
            likelihood was not fitted (see below).

    Returns:
        A :class:`RecalibrationReport`.

    Raises:
        ValueError: if either flow was trained with an objective other than
            maximum likelihood (e.g. :func:`cjd_flows.oneclass.fit_minimal_volume`)
            without :func:`cjd_flows.oneclass.refit_base`, unless
            ``allow_unfitted_likelihood=True``. :func:`recalibrate_flow` keeps
            the objective of the original flow.
    """
    check_likelihood_fitted(flow, "recalibration_report", allow_unfitted_likelihood)
    check_likelihood_fitted(recalibrated, "recalibration_report", allow_unfitted_likelihood)
    pit0 = latent_pit(flow, x, context, batch_size)
    pit1 = latent_pit(recalibrated, x, context, batch_size)
    return RecalibrationReport(
        n=int(pit0.numel()),
        ece_before=latent_ece(pit0),
        ece_after=latent_ece(pit1),
        ks_before=_ks_uniform(pit0),
        ks_after=_ks_uniform(pit1),
        nll_before=_mean_nll(flow, x, context, batch_size),
        nll_after=_mean_nll(recalibrated, x, context, batch_size),
    )
