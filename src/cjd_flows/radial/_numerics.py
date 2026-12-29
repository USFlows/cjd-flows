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
from typing import Callable, NamedTuple, Tuple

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


def log_gammaincc(a: Tensor, x: Tensor) -> Tensor:
    """``log Q(a, x)``, the log of the regularized upper incomplete gamma function, in float64.

    ``Q(a, x) = Γ(a, x) / Γ(a)`` is the survival function of ``Gamma(a, 1)``.
    For ``x <= a`` it is ``log1p(-P(a, x))`` (``Q`` is not small there); for
    ``x > a`` it is ``log(torch.special.gammaincc(a, x))`` while that is above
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


def inverse_trigamma(y: float, n_iter: int = 50) -> float:
    """Solves ``trigamma(k) = y`` for ``k > 0`` (Newton on ``1/k``)."""
    t = torch.tensor(y, dtype=torch.float64)
    k = 1.0 / t + 0.5
    for _ in range(n_iter):
        f = torch.special.polygamma(1, k) - t
        fp = torch.special.polygamma(2, k)
        k = (k - f / fp).clamp_min(k / 10)
    return float(k)
