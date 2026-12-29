"""Private numerical helpers for 1-D densities on the log-radius axis.

All quadratures in this package integrate densities that are represented by
their logarithm ``ell(s)`` on a grid of nodes ``s``. Between two nodes the
log-density is interpolated *linearly*, so every panel integral
``∫ exp(ell)`` has a closed form ("exponential-linear trapezoid rule"). This
rule is exact for densities whose logarithm is piecewise linear (in
particular for exponential kernels such as ``exp(-d (σ - s))``) and does not
underflow because everything is computed with ``logsumexp``.
"""

from __future__ import annotations

import functools
import math
import warnings
from typing import Callable, NamedTuple, Tuple, Union

import torch
from torch import Tensor

#: Lower clamp for log-densities, avoids ``-inf - (-inf)`` in differences.
LOG_FLOOR = -1e30


def safe_log(x: Tensor) -> Tensor:
    """``log(x)`` with ``x`` clamped to the smallest positive normal number."""
    return torch.log(x.clamp_min(torch.finfo(x.dtype).tiny))


def _exporting() -> bool:
    return torch.onnx.is_in_onnx_export()


# Lanczos approximation (g = 7, n = 9); relative error ~1e-15 for arguments >= 1.
_LANCZOS_G = 7.0
_LANCZOS_COEF = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)


def _lgamma_lanczos(x: Tensor) -> Tensor:
    """``log Γ(x)`` for ``x > 0`` from elementary ops only (ONNX exportable).

    Uses ``log Γ(x) = log Γ(x + 1) - log x`` so that the Lanczos series is
    always evaluated at arguments ``>= 1``.
    """
    z = x  # Lanczos form for Γ(z + 1)
    a = torch.full_like(z, _LANCZOS_COEF[0])
    for i, c in enumerate(_LANCZOS_COEF[1:], start=1):
        a = a + c / (z + i)
    t = z + (_LANCZOS_G + 0.5)
    lg_zp1 = 0.5 * math.log(2 * math.pi) + (z + 0.5) * torch.log(t) - t + torch.log(a)
    return lg_zp1 - torch.log(x)


def lgamma(x: Tensor) -> Tensor:
    """``torch.lgamma`` (for positive arguments), replaced by an elementary-op
    approximation while exporting to ONNX (which has no ``lgamma`` operator)."""
    return _lgamma_lanczos(x) if _exporting() else torch.lgamma(x)


def logcumsumexp(x: Tensor, dim: int = -1) -> Tensor:
    """``torch.logcumsumexp``; while exporting to ONNX (no such operator) it is
    computed as ``m + log(cumsum(exp(x - m)))`` with ``m = max(x)``, so
    prefix sums smaller than ``exp(m)`` times the dtype's underflow
    threshold become ``-inf``."""
    if _exporting():
        m = x.detach().amax(dim=dim, keepdim=True).clamp_min(LOG_FLOOR)
        return torch.log(torch.cumsum(torch.exp(x - m), dim=dim)) + m
    return torch.logcumsumexp(x, dim=dim)


def searchsorted_right(sorted_seq: Tensor, values: Tensor) -> Tensor:
    """``torch.searchsorted(sorted_seq, values, right=True)`` for a 1-D ``sorted_seq``.

    While exporting to ONNX (no ``searchsorted`` operator) the index is
    computed as the number of entries ``<= value`` by broadcasting.
    """
    if _exporting():
        return (sorted_seq <= values.unsqueeze(-1)).sum(-1)
    return torch.searchsorted(sorted_seq.contiguous(), values.contiguous(), right=True)


def log1mexp(x: Tensor) -> Tensor:
    """``log(1 - e^x)`` for ``x <= 0``, accurate at both ends (Mächler, 2012).

    ``log(-expm1(x))`` for ``x > -log 2`` and ``log1p(-exp(x))`` below; ``0`` at
    ``x = -inf`` and ``-inf`` at ``x = 0``.
    """
    near0 = x > -math.log(2.0)
    a = torch.log(-torch.expm1(torch.where(near0, x, torch.full_like(x, -1.0))))
    b = torch.log1p(-torch.exp(torch.where(near0, torch.full_like(x, -1.0), x)))
    return torch.where(near0, a, b)


def log_expm1_ratio(x: Tensor) -> Tensor:
    """Numerically stable ``log((exp(x) - 1) / x)`` (with value ``0`` at ``x = 0``)."""
    if _exporting():
        # ONNX has no expm1: use 1 - exp(-|x|), accurate enough for |x| >= 1e-2,
        # and the series (error < 1e-11) below that
        small = x.abs() < 1e-2
        xs = torch.where(small, torch.ones_like(x), x)
        ax = xs.abs()
        big = torch.relu(xs) + torch.log(1 - torch.exp(-ax)) - torch.log(ax)
        return torch.where(small, x / 2 + x * x / 24, big)
    small = x.abs() < 1e-4
    xs = torch.where(small, torch.ones_like(x), x)
    ax = xs.abs()
    big = torch.relu(xs) + torch.log(-torch.expm1(-ax)) - torch.log(ax)
    series = x / 2 + x * x / 24
    return torch.where(small, series, big)


def log_panel_integrals(s: Tensor, ell: Tensor) -> Tensor:
    """Log-integrals of ``exp(ell)`` over consecutive panels ``[s_i, s_{i+1}]``.

    ``ell`` is interpolated linearly between nodes. Zero-width panels give
    ``-inf``.

    Args:
        s: nodes, non-decreasing along the last dim, shape ``(..., n)``.
        ell: log-integrand at the nodes, shape ``(..., n)``.

    Returns:
        Tensor of shape ``(..., n - 1)``.
    """
    delta = s[..., 1:] - s[..., :-1]
    pos = delta > 0
    safe_delta = torch.where(pos, delta, torch.ones_like(delta))
    ell = ell.clamp_min(LOG_FLOOR)
    val = ell[..., :-1] + torch.log(safe_delta) + log_expm1_ratio(ell[..., 1:] - ell[..., :-1])
    return torch.where(pos, val, torch.full_like(val, -float("inf")))


class GridTable(NamedTuple):
    """Tabulated density of ``S = log R`` on a uniform grid.

    Attributes:
        s: grid nodes ``(n,)`` (no gradient).
        ell: log-density at the nodes ``(n,)`` (may carry gradients).
        log_cdf: normalized log-CDF at the nodes ``(n,)`` (``-inf`` at node 0).
        log_total: log of the (unnormalized) integral over the grid.
    """

    s: Tensor
    ell: Tensor
    log_cdf: Tensor
    log_total: Tensor


def make_table(s: Tensor, ell: Tensor) -> GridTable:
    """Builds a :class:`GridTable` from nodes and log-density values."""
    panels = log_panel_integrals(s, ell)
    cum = logcumsumexp(panels, dim=-1)
    log_total = cum[-1]
    log_cdf = torch.cat([cum.new_full((1,), -float("inf")), cum - log_total])
    return GridTable(s, ell, log_cdf, log_total)


def _locate(s_grid: Tensor, s_query: Tensor) -> Tuple[Tensor, Tensor]:
    n = s_grid.shape[0]
    idx = torch.searchsorted(s_grid.contiguous(), s_query.detach().contiguous(), right=True) - 1
    idx = idx.clamp(0, n - 2)
    return idx, s_grid[idx]


def table_cdf(table: GridTable, s_query: Tensor) -> Tensor:
    """CDF of ``S`` at ``s_query`` (any shape) from a :class:`GridTable`."""
    s, ell = table.s, table.ell.clamp_min(LOG_FLOOR)
    flat = s_query.reshape(-1)
    idx, s0 = _locate(s, flat)
    delta = s[idx + 1] - s0
    t = ((flat - s0) / delta).clamp(0.0, 1.0)
    width = (t * delta).clamp_min(torch.finfo(s.dtype).tiny)
    partial = ell[idx] + torch.log(width) + log_expm1_ratio(t * (ell[idx + 1] - ell[idx])) - table.log_total
    partial = torch.where(t > 0, partial, torch.full_like(partial, -float("inf")))
    out = torch.logaddexp(table.log_cdf[idx], partial).exp().clamp(0.0, 1.0)
    out = torch.where(flat < s[0], torch.zeros_like(out), out)
    out = torch.where(flat > s[-1], torch.ones_like(out), out)
    return out.reshape(s_query.shape)


def table_icdf(table: GridTable, q: Tensor) -> Tensor:
    """Inverse CDF (on the ``S = log R`` axis) from a :class:`GridTable`.

    Inverts the exponential-linear interpolant exactly, so the result is
    differentiable w.r.t. the tabulated log-density (implicit
    reparameterization).
    """
    s, ell = table.s, table.ell.clamp_min(LOG_FLOOR)
    n = s.shape[0]
    flat = q.reshape(-1).to(s.dtype)
    cdf_nodes = table.log_cdf.exp()
    idx = torch.searchsorted(cdf_nodes.detach().contiguous(), flat.detach().contiguous(), right=True) - 1
    idx = idx.clamp(0, n - 2)
    delta = s[idx + 1] - s[idx]
    dq = (flat - cdf_nodes[idx]).clamp_min(0.0)
    l0 = ell[idx] - table.log_total  # normalized log-density at left node
    k = (ell[idx + 1] - ell[idx]) / delta
    small = (k * delta).abs() < 1e-6
    k_safe = torch.where(small, torch.ones_like(k), k)
    arg = (k_safe * dq * torch.exp(-l0)).clamp_min(-1.0 + 1e-12)
    x_big = torch.log1p(arg) / k_safe
    x_small = dq * torch.exp(-l0)
    x = torch.where(small, x_small, x_big)
    x = torch.minimum(x.clamp_min(0.0), delta)
    return (s[idx] + x).reshape(q.shape)


def bisect_increasing(
    fn: Callable[[Tensor], Tensor], target: Tensor, lo: float, hi: float, n_iter: int = 80
) -> Tensor:
    """Vectorized bisection for ``fn(x) = target`` with ``fn`` non-decreasing.

    Returns the midpoint of the final bracket (values outside ``fn([lo, hi])``
    are clamped to the bracket ends). Runs without gradient.
    """
    with torch.no_grad():
        a = torch.full_like(target, lo)
        b = torch.full_like(target, hi)
        for _ in range(n_iter):
            m = 0.5 * (a + b)
            below = fn(m) < target
            a = torch.where(below, m, a)
            b = torch.where(below, b, m)
        return 0.5 * (a + b)


# ------------------------------------------------------------------ upper tails
# Survival functions in log space, used by ``NormDistribution.log_sf`` and the
# ``hdr_tail`` anomaly score (issue #107). Everything runs in float64.

_CF_TINY = 1e-300  # guard of the modified Lentz algorithm (Numerical Recipes, Sec. 5.2)
_CF_EPS = 1e-15
_CF_MAX_ITER = 20000
#: Below this value ``torch.special.gammaincc`` is replaced by the continued fraction
#: (it underflows to 0 at about 1e-308; the margin keeps its relative accuracy).
_GAMMAINCC_SWITCH = 1e-250


def _cf_guard(x: Tensor) -> Tensor:
    return torch.where(x.abs() < _CF_TINY, torch.full_like(x, _CF_TINY), x)


def _log_cf_gamma(a: Tensor, x: Tensor) -> Tensor:
    """``log`` of the continued fraction of ``Γ(a, x) e^x x^{-a}`` (``x > a`` recommended).

    Even contraction of DLMF 8.9.2 (Legendre's continued fraction)::

        Γ(a, x) = e^{-x} x^a / (x + 1 - a - 1 (1 - a) / (x + 3 - a - 2 (2 - a) / (x + 5 - a - ...))),

    evaluated with the modified Lentz algorithm, vectorized; converged entries
    are frozen. Converges quickly for ``x > a + 1``.
    """
    b = x + 1.0 - a
    c = torch.full_like(x, 1.0 / _CF_TINY)
    d = 1.0 / _cf_guard(b)
    h = d
    done = torch.zeros_like(x, dtype=torch.bool)
    for i in range(1, _CF_MAX_ITER + 1):
        an = -i * (i - a)
        b = b + 2.0
        d = 1.0 / _cf_guard(an * d + b)
        c = _cf_guard(b + an / c)
        delta = d * c
        h = torch.where(done, h, h * delta)
        done = done | ((delta - 1.0).abs() < _CF_EPS)
        if i % 8 == 0 and bool(done.all()):
            break
    return torch.log(h)


#: Number of terms of the Maclaurin series of ``log Γ(1 + a)`` used for ``a < 0.2``.
_LGAMMA1P_TERMS = 30


@functools.lru_cache(maxsize=4)
def _zeta_coefs(device: str) -> Tensor:
    k = torch.arange(2, _LGAMMA1P_TERMS + 2, dtype=torch.float64)
    sign = torch.where(k % 2 == 0, 1.0, -1.0).to(torch.float64)
    return (sign * torch.special.zeta(k, torch.ones_like(k)) / k).to(device)


def _lgamma1p(a: Tensor) -> Tensor:
    """``log Γ(1 + a)`` for ``0 <= a``, accurate also for tiny ``a``.

    ``torch.lgamma(1 + a)`` rounds ``1 + a`` to ``1`` for ``a < 1e-16`` and
    returns ``0``; below ``a = 0.2`` the series
    ``-γ a + Σ_{k>=2} (-1)^k ζ(k) a^k / k`` (DLMF 5.7.3) is used instead.
    """
    coefs = _zeta_coefs(str(a.device))
    small = a < 0.2
    a_s = torch.where(small, a, torch.zeros_like(a))
    powers = a_s.unsqueeze(-1) ** torch.arange(2, _LGAMMA1P_TERMS + 2, dtype=torch.float64, device=a.device)
    series = -0.5772156649015329 * a_s + (powers * coefs).sum(-1)
    return torch.where(small, series, torch.lgamma(1.0 + a))


#: Upper end of the series range of :func:`_log_gammaincc_small_a`. ``torch.special.gammaincc``
#: (the Cephes/scipy algorithm) uses ``1 - P`` up to ``x = 1.1`` and so cancels for tiny
#: shapes there; at ``x = 1.5`` the 24-term series is truncated at ``1.5^25/25! ≈ 2e-21``.
_SMALL_A_X_MAX = 1.5


def _log_gammaincc_small_a(a: Tensor, x: Tensor) -> Tensor:
    """``log Q(a, x)`` for ``0 < a < 1`` and ``0 < x <= 1.5``, accurate also for tiny ``a``.

    From DLMF 8.7.1, ``γ(a, x) = x^a Σ_{n>=0} (-x)^n / (n! (a + n))``, so with
    ``L = a log x - log Γ(1 + a)``::

        Q(a, x) = -expm1(L) - a e^L Σ_{n>=1} (-x)^n / (n! (a + n)).

    Both terms are ``O(a)`` and the cancellation between them is mild for
    ``x <= 1.5`` (at most a factor of about 20 at ``x = 1.5``), so ``Q ≈ a E_1(x)`` keeps its relative accuracy where
    ``1 - P(a, x)`` (and ``torch.special.gammaincc``) round it away. Where
    ``P = e^L (1 + a Σ ...) < 1/2``, ``log1p(-P)`` is returned instead, which
    keeps the relative accuracy of ``log Q`` near ``0``.
    """
    lead = a * torch.log(x) - _lgamma1p(a)
    s = torch.zeros_like(x)
    term = torch.ones_like(x)
    for n in range(1, 25):
        term = term * (-x) / n
        s = s + term / (a + n)
    p = torch.exp(lead) * (1.0 + a * s)
    q = -torch.expm1(lead) - a * torch.exp(lead) * s
    # where Q is close to 1, its log is taken from the small P instead
    return torch.where(p < 0.5, torch.log1p(-p), torch.log(q))


def log_gammaincc(a: Tensor, x: Tensor) -> Tensor:
    """``log Q(a, x)``, the log of the regularized upper incomplete gamma function, in float64.

    ``Q(a, x) = Γ(a, x) / Γ(a)`` is the survival function of ``Gamma(a, 1)``.
    For small shapes ``a < 1`` and ``0 < x <= 1.5``, ``Q`` can be tiny although
    ``x`` is small (``Q ≈ a E_1(x)``), so it is computed from the series of
    :func:`_log_gammaincc_small_a` (``torch.special.gammaincc`` takes ``1 - P``
    up to ``x = 1.1`` and loses it there). Otherwise, for ``x <= a`` it is
    ``log1p(-P(a, x))`` (``Q > 1/3`` there when ``a >= 1``); for ``x > a``
    it is ``log(torch.special.gammaincc(a, x))`` while that is above
    ``1e-250`` and the continued fraction of DLMF 8.9.2 (see
    :func:`_log_cf_gamma`) beyond, ``-x + a log x - log Γ(a) + log CF``, which
    stays finite and accurate far beyond the float64 underflow of ``Q``.

    Args:
        a: shape parameter ``> 0`` (broadcast with ``x``).
        x: argument ``>= 0``.

    Returns:
        ``log Q(a, x)`` (float64, broadcast shape): ``0`` at ``x = 0`` and
        ``-inf`` at ``x = inf``.
    """
    a = torch.as_tensor(a, dtype=torch.float64, device=x.device)
    a, x = torch.broadcast_tensors(a, x.to(torch.float64))
    lower = x <= a
    q = torch.special.gammaincc(a, x)
    out = torch.where(lower, torch.log1p(-torch.special.gammainc(a, x)), torch.log(q))
    need = ~lower & (q < _GAMMAINCC_SWITCH) & torch.isfinite(x)
    if bool(need.any()):
        aa, xx = a[need], x[need]
        cf = -xx + aa * torch.log(xx) - torch.lgamma(aa) + _log_cf_gamma(aa, xx)
        out = out.masked_scatter(need, cf)
    small = (a < 1.0) & (x > 0) & (x <= _SMALL_A_X_MAX)
    if bool(small.any()):
        out = out.masked_scatter(small, _log_gammaincc_small_a(a[small], x[small]))
    return torch.where(torch.isinf(x), torch.full_like(out, -math.inf), out)


def _log_cf_beta(a: Tensor, b: Tensor, x: Tensor) -> Tensor:
    """``log`` of the continued fraction of DLMF 8.17.22 for ``I_x(a, b)``.

    ``I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) · 1 / (1 + d_1 / (1 + d_2 / (1 + ...)))``
    with ``d_{2m} = m (b - m) x / ((a + 2m - 1)(a + 2m))`` and
    ``d_{2m+1} = -(a + m)(a + b + m) x / ((a + 2m)(a + 2m + 1))`` (DLMF 8.17.23),
    evaluated with the modified Lentz algorithm. Converges rapidly for
    ``x < (a + 1) / (a + b + 2)``.
    """
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = torch.ones_like(x)
    d = 1.0 / _cf_guard(1.0 - qab * x / qap)
    h = d
    done = torch.zeros_like(x, dtype=torch.bool)
    for m in range(1, _CF_MAX_ITER + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 / _cf_guard(1.0 + aa * d)
        c = _cf_guard(1.0 + aa / c)
        h = torch.where(done, h, h * d * c)
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 / _cf_guard(1.0 + aa * d)
        c = _cf_guard(1.0 + aa / c)
        delta = d * c
        h = torch.where(done, h, h * delta)
        done = done | ((delta - 1.0).abs() < _CF_EPS)
        if m % 8 == 0 and bool(done.all()):
            break
    return torch.log(h)


def log_betainc(a: Tensor, b: Tensor, log_x: Tensor, log_1mx: Tensor) -> Tensor:
    """``log I_x(a, b)``, the log of the regularized incomplete beta function, in float64.

    ``x`` is passed as ``log x`` and ``log(1 - x)`` so that neither ``x`` nor
    ``1 - x`` is rounded to ``0`` or ``1``. For ``x < (a + 1) / (a + b + 2)``
    the continued fraction of DLMF 8.17.22 is used directly (no cancellation,
    finite for tiny ``x``); otherwise ``log1p(-I_{1-x}(b, a))`` (DLMF 8.17.4),
    where ``I_x(a, b)`` is not small.

    Args:
        a, b: parameters ``> 0`` (broadcast with ``log_x``).
        log_x: ``log x`` with ``0 <= x <= 1``.
        log_1mx: ``log(1 - x)``.

    Returns:
        ``log I_x(a, b)`` (float64, broadcast shape).
    """
    dev = log_x.device
    a = torch.as_tensor(a, dtype=torch.float64, device=dev)
    b = torch.as_tensor(b, dtype=torch.float64, device=dev)
    a, b, lx, l1x = torch.broadcast_tensors(a, b, log_x.to(torch.float64), log_1mx.to(torch.float64))
    x, x1 = torch.exp(lx), torch.exp(l1x)
    lbeta = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
    direct = x < (a + 1.0) / (a + b + 2.0)
    out = torch.zeros_like(x)
    if bool(direct.any()):
        a_, b_, m = a[direct], b[direct], direct
        val = a_ * lx[m] + b_ * l1x[m] - torch.log(a_) - lbeta[m] + _log_cf_beta(a_, b_, x[m])
        out = out.masked_scatter(m, val)
    flip = ~direct
    if bool(flip.any()):
        a_, b_, m = a[flip], b[flip], flip
        log_j = b_ * l1x[m] + a_ * lx[m] - torch.log(b_) - lbeta[m] + _log_cf_beta(b_, a_, x1[m])
        out = out.masked_scatter(m, torch.log1p(-torch.exp(log_j).clamp(max=1.0)))
    return out


@functools.lru_cache(maxsize=8)
def _laguerre_nodes(n: int) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    import numpy as np

    u, w = np.polynomial.laguerre.laggauss(n)
    keep = w > 0
    return tuple(u[keep].tolist()), tuple(np.log(w[keep]).tolist())


def log_exp_tail_integral(
    log_g: Callable[[Tensor], Tensor], s: Tensor, rate: Tensor, n_nodes: int = 64
) -> Tensor:
    """``log ∫_0^∞ exp(log_g(s, t)) dt`` by exponentially tilted Gauss–Laguerre quadrature.

    With any ``rate λ > 0`` the substitution ``t = u / λ`` gives
    ``∫_0^∞ g(t) dt = λ^{-1} ∫_0^∞ e^{-u} [e^{u} g(u / λ)] du``; choosing ``λ``
    as the local decay rate of ``g`` at ``t = 0`` makes the bracket slowly
    varying, so ``n_nodes`` Gauss–Laguerre nodes integrate it accurately also
    when ``g`` decays very fast (far tails).

    Args:
        log_g: ``(s, t) -> log g`` for float64 ``s`` and ``t`` of shape ``(B, n)``.
        s: float64 query points ``(B,)``.
        rate: tilt ``λ > 0`` per query ``(B,)``.
        n_nodes: number of Gauss–Laguerre nodes.

    Returns:
        ``(B,)`` float64.
    """
    u_t, lw_t = _laguerre_nodes(int(n_nodes))
    u = torch.tensor(u_t, dtype=torch.float64, device=s.device)
    lw = torch.tensor(lw_t, dtype=torch.float64, device=s.device)
    lam = rate.to(torch.float64).unsqueeze(-1)
    t = u / lam
    vals = log_g(s.unsqueeze(-1).expand_as(t), t)
    return torch.logsumexp(lw + u + vals, dim=-1) - torch.log(lam.squeeze(-1))


@functools.lru_cache(maxsize=8)
def _clenshaw_curtis(n: int) -> Tuple[Tuple[float, ...], Tuple[float, ...], Tuple[float, ...]]:
    """Nested Clenshaw–Curtis rules on ``[0, 1]`` with ``n + 1`` and ``n/2 + 1`` points.

    Returns the ``n + 1`` nodes (including both endpoints), the log-weights of
    the full rule and the log-weights of the half rule on every other node
    (``-inf`` on the others). ``n`` must be even.
    """
    import numpy as np

    def weights(m: int) -> np.ndarray:
        k = np.arange(m + 1)
        w = np.ones(m + 1)
        for j in range(1, m // 2 + 1):
            b = 1.0 if 2 * j == m else 2.0
            w -= b / (4 * j * j - 1) * np.cos(2 * j * k * np.pi / m)
        c = np.where((k == 0) | (k == m), 1.0, 2.0)
        return 0.5 * c * w / m  # mapped from [-1, 1] to [0, 1]

    x = 0.5 * (1.0 - np.cos(np.arange(n + 1) * np.pi / n))
    w_half = np.zeros(n + 1)
    w_half[::2] = weights(n // 2)
    with np.errstate(divide="ignore"):
        return tuple(x.tolist()), tuple(np.log(weights(n)).tolist()), tuple(np.log(w_half).tolist())


def log_decreasing_tail_integral(
    log_sf: Callable[[Tensor], Tensor],
    s: Tensor,
    d: float,
    window: float = 4.0,
    rtol: float = 1e-14,
    max_iter: int = 4000,
    return_converged: bool = False,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    """``log ∫_0^∞ e^{-e} S(s + e/d) de`` for a non-increasing ``S`` given by ``log_sf``.

    Adaptive windowed quadrature with an error check, robust to plateaus and
    steps of ``S`` (e.g. separated mixture components). The integral is split
    into consecutive windows ``[e_k, e_k + E_k]``; on each the integrand is
    tilted by the local decay rate ``λ_k = 1 + h_k / d`` (``h_k`` the hazard
    ``-d log S / ds`` at ``s_k = s + e_k / d``, from a forward difference),
    ``E_k = window / λ_k``, and the substitution ``1 - t (1 - e^{-λ E}) = e^{-λ e}``
    turns ``∫ e^{-λ e} [e^{λ e} g(e)] de`` into an integral of a slowly
    varying function over ``t ∈ [0, 1]``, evaluated by the 33-point
    Clenshaw–Curtis rule. The nested 17-point rule serves as the error
    estimate: if they differ by more than ``rtol`` times (the window's own
    integral plus ``1e-3`` of the accumulated integral) plus the rounding
    noise of the window itself (``16 eps`` times the
    magnitude of its log values and times ``|d log S/ds| |s_k|``, the effect of
    rounding the nodes; capped at ``1e-3`` of the window), the window is halved
    and retried. Both rules contain the window
    ends, so a step of ``S`` close to an end is not hidden from the check (as
    it would be in the end gaps of Gauss rules). Since ``S`` is non-increasing, the remainder
    after ``e_k`` is at most ``e^{-e_k} S(s_k)``; the iteration stops when
    that bound is below ``1e-17`` times the accumulated integral, so a slowly
    decaying part of ``S`` far from ``s`` is never cut off.

    The error budget of a window is thus relative to its own mass, so the many
    small windows near a distant step of ``S`` (each of negligible mass) do
    not add up to errors of many times ``rtol``. The result is accurate to
    about ``rtol`` (relative), not exactly: on a plateau of ``S``, where the
    true integral varies between neighbouring ``s`` by less than that, the
    computed values are monotone in ``s`` only up to this tolerance (in the
    tests, up to the float64 rounding of the log value).

    At the minimal window size (``2^-40`` of the initial one) a window is
    accepted without passing the check, so that the iteration progresses;
    such queries, and those that ``max_iter`` windows do not finish, are
    reported as not converged: their values are unreliable (too small or too
    large). Exempt are windows whose log values exceed about ``3e11`` in
    magnitude (their own rounding then exceeds any relative check): there the
    result is as accurate as ``log S`` itself, relative in the log value.

    Args:
        log_sf: ``log S`` for a flat float64 tensor (float64 result).
        s: float64 query points ``(B,)``.
        d: scale of the step ``e / d`` (``> 0``).
        window: decay (in units of the tilt) covered by one window (``> 0``).
        rtol: relative tolerance of the per-window error check (``0 < rtol < 1``).
        max_iter: maximal number of windows (incl. retries) per query (``>= 1``).
        return_converged: also return the ``(B,)`` bool mask of converged queries.

    Returns:
        ``(B,)`` float64, without gradient (an evaluation quantity); ``-inf``
        for non-finite ``s``. Warns (``RuntimeWarning``) for queries that did
        not converge (see above). With ``return_converged`` a tuple
        ``(values, converged)`` and no warning (the caller decides).

    Raises:
        ValueError: for non-positive or non-finite ``d``, ``window``, ``rtol``,
            ``rtol >= 1`` or ``max_iter < 1``.
    """
    _check_quadrature_args(d, window, rtol, max_iter)
    with torch.no_grad():
        out, converged = _log_windowed_integral(
            log_sf, s.detach(), float(d), window, rtol, max_iter, warn=not return_converged
        )
    return (out, converged) if return_converged else out


def log_increasing_tail_integral(
    log_cdf: Callable[[Tensor], Tensor],
    s: Tensor,
    d: float,
    window: float = 4.0,
    rtol: float = 1e-14,
    max_iter: int = 4000,
    return_converged: bool = False,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    """``log ∫_0^∞ e^{-e} F(s + e/d) de`` for a non-decreasing ``F <= 1`` given by ``log_cdf``.

    The lower-tail counterpart of :func:`log_decreasing_tail_integral` (same
    windows, Clenshaw–Curtis rules and error check), e.g. ``P(log R < s)`` of
    a Khinchine law from the CDF ``F`` of ``log C``. Here the integrand may
    grow within a window (``F`` rising faster than ``e^{e}``): the tilt
    ``λ_k = 1 + h_k / d`` with the now negative ``h_k = -d log F / ds`` is
    then negative, and the window is integrated from its end, where the mass
    is. As ``F <= 1``, the remainder after ``e_k`` is at most ``e^{-e_k}``;
    the iteration stops when that bound is below ``1e-17`` times the
    accumulated integral. Accepted windows double in length (up to
    ``2^20``), so long stretches where ``F`` grows smoothly cost few windows.

    Args:
        log_cdf: ``log F`` (``<= 0``) for a flat float64 tensor (float64 result).
        s, d, window, rtol, max_iter, return_converged: as for
            :func:`log_decreasing_tail_integral`.

    Returns:
        ``(B,)`` float64, without gradient; ``-inf`` for non-finite ``s``.
        Warns (``RuntimeWarning``) for queries that did not converge. With
        ``return_converged``: ``(values, converged)`` and no warning.
    """
    _check_quadrature_args(d, window, rtol, max_iter)
    with torch.no_grad():
        out, converged = _log_windowed_integral(
            log_cdf, s.detach(), float(d), window, rtol, max_iter, increasing=True, warn=not return_converged
        )
    return (out, converged) if return_converged else out


_EPS64 = float(torch.finfo(torch.float64).eps)
#: Share of the accumulated integral that a window of negligible mass may err by (in units of rtol).
_LOG_SHARE = math.log(1e-3)


def _check_quadrature_args(d: float, window: float, rtol: float, max_iter: int) -> None:
    for name, v in (("d", d), ("window", window), ("rtol", rtol)):
        if not (math.isfinite(float(v)) and float(v) > 0):
            raise ValueError(f"{name} must be finite and positive, got {v}")
    if float(rtol) >= 1.0:
        raise ValueError(f"rtol must be < 1, got {rtol}")
    if int(max_iter) < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")


#: Probe points ``e`` (geometric) for the start of the increasing-tail quadrature.
_PROBE_E = (0.0,) + tuple(float(x) for x in torch.logspace(-12, 5, 681, dtype=torch.float64))


def _skip_negligible_start(
    log_f: Callable[[Tensor], Tensor], s: Tensor, d: float, active: Tensor, pref: Tensor, pos: Tensor
) -> None:
    """Moves the start of ``∫_0^∞ e^{-e} F(s + e/d) de`` (non-decreasing ``F``) past its negligible part.

    Any probe ``e'`` gives the lower bound ``I >= e^{-e'} F(s + e'/d)``, and
    ``∫_0^{e*} e^{-e} F(s + e/d) de <= e* F(s + e*/d)``. The start is moved to the
    largest probe ``e*`` at which that bound is below ``1e-17`` times the best
    lower bound (the same relative cut-off as the stopping rule), so the
    windows do not march through a lower tail of ``F`` that is many orders of
    magnitude below the result (``F`` tiny there; its log is large and noisy).
    Updates ``pref`` (``-e*``) and ``pos`` (``s + e*/d``) in place.
    """
    idx = active.nonzero().squeeze(-1)
    e = torch.tensor(_PROBE_E, dtype=torch.float64, device=s.device)
    sk = s[idx].unsqueeze(-1)
    lf = log_f((sk + e / d).reshape(-1)).reshape(idx.numel(), e.numel())
    lf = torch.nan_to_num(lf, nan=-math.inf)
    lower = (lf - e).amax(-1, keepdim=True)
    bound = torch.log(e) + lf  # log(e* F(s + e*/d)), non-decreasing in e*
    # the negligible probes form a prefix (bound is monotone; cumprod guards rounding noise)
    cut = lower.squeeze(-1) + math.log(1e-17)
    neglig = (bound < cut.unsqueeze(-1)).to(torch.int8).cumprod(-1).bool()
    n_neg = neglig.sum(-1)  # >= 1: the probe e = 0 has bound -inf
    lo = e[(n_neg - 1).clamp(min=0)]
    hi = e[n_neg.clamp(max=e.numel() - 1)]
    # refine between the last negligible and the first non-negligible probe (geometric step 6 %)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        b_mid = torch.log(mid) + log_f(s[idx] + mid / d).to(torch.float64)
        neg_mid = b_mid < cut
        lo, hi = torch.where(neg_mid, mid, lo), torch.where(neg_mid, hi, mid)
    e_star = torch.where(torch.isfinite(cut) & (n_neg < e.numel()), lo, torch.zeros_like(lo))
    pref[idx] = -e_star
    pos[idx] = s[idx] + e_star / d


def _log_windowed_integral(
    log_f: Callable[[Tensor], Tensor],
    s: Tensor,
    d: float,
    window: float,
    rtol: float,
    max_iter: int,
    increasing: bool = False,
    warn: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Returns ``(log integral, converged)``; ``converged`` is False where ``max_iter`` was
    reached or a window was accepted without passing the error check."""
    s = s.to(torch.float64)
    dev = s.device
    t_all, lw_full, lw_half = (torch.tensor(v, dtype=torch.float64, device=dev) for v in _clenshaw_curtis(32))
    neg_inf = torch.full_like(s, -math.inf)
    acc = neg_inf.clone()  # log of the integral accumulated so far
    pref = torch.zeros_like(s)  # -e_k
    pos = s.clone()  # s_k
    shrink = torch.ones_like(s)
    active = torch.isfinite(s)
    unchecked = torch.zeros_like(active)
    log_tol = math.log(rtol)
    max_shrink = 2.0**20 if increasing else 1.0
    if increasing and bool(active.any()):
        _skip_negligible_start(log_f, s, d, active, pref, pos)
    h = 1e-6
    for _ in range(max_iter):
        if not bool(active.any()):
            break
        idx = active.nonzero().squeeze(-1)
        sk, pk = pos[idx], pref[idx]
        two = log_f(torch.cat([sk, sk + h]))
        l0, l1 = two[: idx.numel()], two[idx.numel():]
        if increasing:
            # F <= 1: remainder after e_k at most e^{-e_k}
            finished = pk < acc[idx] + math.log(1e-17)
            # rising F: hazard <= 0; F(s_k) = 0 gives no tilt information (-inf -> 0)
            hazard = torch.nan_to_num((l0 - l1) / h, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1e300, 0.0)
        else:
            # remainder bound e^{-e_k} S(s_k) negligible (or S(s_k) = 0): done
            finished = (pk + l0 < acc[idx] + math.log(1e-17)) | torch.isneginf(l0)
            hazard = torch.nan_to_num((l0 - l1) / h, nan=0.0, posinf=1e300).clamp(0.0, 1e300)
        lam = 1.0 + hazard / d
        # |λ| small (integrand nearly flat): a moderate positive tilt; the error check copes
        lam = torch.where(lam.abs() < 0.5, torch.full_like(lam, 0.5), lam)
        mu = lam.abs()
        # at least a few ulps of progress in s_k
        e_min = d * 8.0 * torch.finfo(torch.float64).eps * sk.abs().clamp_min(1.0)
        e_len = torch.maximum(shrink[idx] * window / mu, e_min)
        c = mu * e_len
        log_a = torch.log(-torch.expm1(-c)) - torch.log(mu)
        # u(t) = -log(1 - t (1 - e^{-c})) / μ: decay e^{-μ u} from the window start (λ > 0)
        # or, mirrored (e = E - u), growth e^{μ e} towards the window end (λ < 0)
        u_nodes = -torch.log1p(-t_all * (-torch.expm1(-c)).unsqueeze(-1)) / mu.unsqueeze(-1)
        # t = 1 is the window end e_len (the formula gives inf once e^{-c} underflows)
        u_nodes = torch.minimum(u_nodes, e_len.unsqueeze(-1))
        e_nodes = torch.where((lam > 0).unsqueeze(-1), u_nodes, e_len.unsqueeze(-1) - u_nodes)
        vals = log_f((sk.unsqueeze(-1) + e_nodes / d).reshape(-1)).reshape(e_nodes.shape)
        integrand = vals - e_nodes + mu.unsqueeze(-1) * u_nodes  # log g(e) + μ u
        j_full = log_a + torch.logsumexp(lw_full + integrand, dim=-1)
        j_half = log_a + torch.logsumexp(lw_half + integrand, dim=-1)
        total = torch.logaddexp(acc[idx], pk + j_full)
        # log |e^{j_full} - e^{j_half}| (the error estimate of the window)
        gap = (j_full - j_half).abs()
        log_diff = torch.maximum(j_full, j_half) + torch.log(-torch.expm1(-gap))
        diff = pk + torch.where(j_full == j_half, neg_inf[idx], log_diff)
        # The tolerance is at least the rounding noise of log f at the nodes: s_k + e/d is rounded
        # to ~eps |s_k|, which changes log f by |d log f/ds| times that (steep components).
        # Likewise the rounding of the log values themselves (eps times their magnitude, which
        # is large in the far tail). Both act on this window only; capped at 1e-3 so that a
        # step of f inside the window is still detected.
        slope = torch.nan_to_num((l1 - l0).abs() / h, nan=0.0, posinf=0.0)
        mag = torch.nan_to_num(integrand.abs(), posinf=0.0).amax(-1)
        noise = 16.0 * _EPS64 * (slope * torch.maximum(sk.abs(), (sk + e_len / d).abs()) + mag)
        # |J_33 - J_17| <= rtol * total + noise * J_window (the noise only perturbs this window)
        bound = torch.logaddexp(
            torch.logaddexp(pk + j_full, total + _LOG_SHARE) + log_tol,
            pk + j_full + torch.log(noise.clamp(max=1e-3)),
        )
        ok = (diff <= bound) | (torch.isneginf(j_full) & torch.isneginf(j_half))
        # escape: at the minimal window size the window is accepted unchecked (the result is unreliable)
        forced = ~ok & (shrink[idx] < 2.0**-40) & ~finished
        # ... unless the log values themselves are too coarse for any relative check (|log f| > ~3e11,
        # far beyond the float64 range of f): then the window is as accurate as log f is
        coarse = 16.0 * _EPS64 * mag > 1e-3
        unchecked[idx] = unchecked[idx] | (forced & ~coarse)
        ok = (ok | forced) & ~finished
        # accepted windows: accumulate and advance; rejected: halve the window
        acc[idx] = torch.where(ok, total, acc[idx])
        pos[idx] = torch.where(ok, sk + e_len / d, sk)
        pref[idx] = torch.where(ok, pk - e_len, pk)
        shrink[idx] = torch.where(ok, (shrink[idx] * 2.0).clamp(max=max_shrink), shrink[idx] * 0.5)
        active[idx] = ~finished
    failed = active | unchecked
    n_left, n_unchecked = int(active.sum()), int(unchecked.sum())
    if warn and (n_left or n_unchecked):
        warnings.warn(
            f"windowed tail quadrature did not converge for {int(failed.sum())} of {s.numel()} queries "
            f"({n_left} not finished within max_iter={max_iter} windows, {n_unchecked} with windows accepted "
            "without passing the error check at the minimal window size); their values are unreliable "
            "(too small or too large)",
            RuntimeWarning,
            stacklevel=3,
        )
    return acc, ~failed


def inverse_trigamma(y: float, n_iter: int = 50) -> float:
    """Solves ``trigamma(k) = y`` for ``k > 0`` (Newton on ``1/k``)."""
    t = torch.tensor(y, dtype=torch.float64)
    k = 1.0 / t + 0.5
    for _ in range(n_iter):
        f = torch.special.polygamma(1, k) - t
        fp = torch.special.polygamma(2, k)
        k = (k - f / fp).clamp_min(k / 10)
    return float(k)
