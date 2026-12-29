"""Split-conformal prediction regions as pre-images of latent norm balls.

For a flow ``z = f(y; x)`` with a constant Jacobian determinant, the
nonconformity score ``s(y, x) = ||f(y; x) - c||_p`` (``c`` the base centre)
is a monotone function of the model's negative log-likelihood whenever the
base is radially decreasing. Calibrating the radius of the latent ball on
held-out data gives the prediction region

    ``C(x) = f^{-1}(B_p(c, q̂); x)``

which has the geometry of a flow-deformed Lp ball and, in contrast to the
model-based level sets of :mod:`cjd_flows.radial.levelsets`, a
distribution-free coverage guarantee.

Technique: CONTRA (Fang, Tan, Huang, "CONTRA: Conformal Prediction Region via
Normalizing Flow Transformation", arXiv:2605.08561; Proposition 2, Appendix
A.1), including its residual variant ResCONTRA (Section 3.4). The paper uses
the L2 norm, a standard Gaussian base and RealNVP flows; the generalization to
Lp norms and the closed-form volume and the PAC option are specific to this
library.

Guarantees
----------
Let the flow (and, for the residual variant, the predictor) be fixed, i.e.
trained on data disjoint from the calibration set, and evaluated in eval mode
so that the score of a point does not depend on the other points of a batch.

* **Marginal** (``delta=None``): assume the ``n`` calibration pairs and the
  test pair are exchangeable. With ``k = ceil((n + 1)(1 - alpha))`` and
  ``q̂`` the ``k``-th smallest calibration score (``q̂ = inf`` if ``k > n``),
  ``P(y ∈ C(x)) ≥ 1 - alpha``. The probability is over the calibration set
  *and* the test pair, so there is **no** guarantee conditional on ``x``. If
  the scores have no ties, additionally ``P(y ∈ C(x)) ≤ 1 - alpha + 1/(n+1)``;
  this upper bound does not hold with ties.
* **PAC / training-conditional** (``delta`` given): assume the calibration
  pairs and the test pair are i.i.d. from the target distribution;
  exchangeability alone is not enough here (an exchangeable sequence is a
  mixture of i.i.d. sequences, and the statement for a fixed calibration set
  does not survive the mixture). ``k`` is the smallest index
  with ``P(Binomial(n, 1 - alpha) ≥ k) ≤ delta``. For continuous scores the
  coverage of the region with threshold ``s_(k)`` is ``Beta(k, n + 1 - k)``
  (Vovk 2012, "Conditional validity of inductive conformal predictors"; Park et
  al., ICLR 2020, "PAC confidence sets for deep neural networks via calibrated
  prediction"), so with probability ``≥ 1 - delta`` over the calibration set
  the region covers at least ``1 - alpha`` of the distribution of ``(x, y)``.
* Nothing is guaranteed under distribution shift or if the calibration data
  were used for training.

Why the constant determinant helps: the region's log-volume is
``log V_p + d log q̂ - log|det J_f|`` and does not depend on ``x``;
the latent ball is the highest-density region of the model, and membership is
one norm computation.

Relation to existing code: :meth:`cjd_flows.flows.USFlow.calibrated_latent_radial_udl_profile`
(legacy) thresholds at an empirical calibration quantile without the
finite-sample correction and without a guarantee; it is unchanged. The
model-based radius ``cjd_flows.radial.levelsets.udl_radius`` is the radius
that would be correct if the model were exact.

Outlier testing with FDR control
--------------------------------
:func:`conformal_outlier_test` treats a batch of test points as hypotheses
"inlier" and applies Benjamini-Hochberg (:func:`bh_reject`, optionally with
Storey's correction) to marginal or calibration-conditional
(:func:`conformal_pvalue_ccv`, :func:`ccv_sequence`) conformal p-values.
Technique: Bates, Candès, Lei, Romano, Sesia, "Testing for outliers with
conformal p-values", Annals of Statistics 51(1), 149-178, 2023
(arXiv:2104.08279). For a US flow the rejection set is the complement of one
latent ball, i.e. of one density level set of the model.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterator, Optional, Tuple

import torch
from torch import Tensor, nn

from cjd_flows.core import StandardNormal
from cjd_flows.radial.geometry import log_unit_ball_volume, lp_norm, sample_unit_sphere

__all__ = [
    "latent_norm_score",
    "conformal_index",
    "conformal_radius",
    "conformal_pvalue",
    "ConformalRegion",
    "empirical_coverage",
    "bh_reject",
    "ccv_sequence",
    "conformal_pvalue_ccv",
    "OutlierTestResult",
    "conformal_outlier_test",
]

def _base_p(flow, p: Optional[float]) -> float:
    if p is not None:
        return float(p)
    if hasattr(flow.base, "p"):
        return float(flow.base.p)
    if isinstance(flow.base, StandardNormal):
        return 2.0
    raise ValueError(f"cannot infer the norm exponent of {type(flow.base).__name__}; pass `p` explicitly")


def _base_center(flow, center: Optional[Tensor], ref: Tensor) -> Tensor:
    if center is not None:
        return torch.as_tensor(center).to(ref).reshape(flow.latent_shape)
    base = flow.base
    if hasattr(base, "locs"):
        raise ValueError(
            f"{type(base).__name__} has several centres, so the latent ball has no canonical centre; "
            "pass `center` explicitly (coverage still holds, but the region is then not a density level set)"
        )
    loc = getattr(base, "loc", None)
    if isinstance(loc, Tensor):
        return loc.detach().to(ref)
    if isinstance(base, StandardNormal):
        return ref.new_zeros(flow.latent_shape)
    raise ValueError(f"cannot infer the centre of {type(base).__name__}; pass `center` explicitly")


def _context_rows(flow, context: Optional[Tensor]) -> Optional[Tensor]:
    """Brings a 1-D context into row form ``(1, c)`` or ``(B, 1)``, as :meth:`Flow._context` reads it.

    A shared context vector ``(c,)`` must not be sliced into batches as if it
    had one row per point.
    """
    if context is None or context.dim() != 1:
        return context
    if getattr(flow, "context_dim", 0) == 1:
        return context.unsqueeze(-1)  # (B,) with one scalar context per point
    return context.unsqueeze(0)


@torch.no_grad()
def latent_norm_score(
    flow,
    y: Tensor,
    context: Optional[Tensor] = None,
    p: Optional[float] = None,
    center: Optional[Tensor] = None,
) -> Tensor:
    """Nonconformity score ``||f(y; x) - c||_p`` of the flow's latent code.

    Args:
        flow: a :class:`~cjd_flows.core.Flow` (possibly conditional).
        y: data ``(B, *event_shape)``.
        context: optional context ``(B, context_dim)`` of a conditional flow.
        p: norm exponent. Default: ``flow.base.p`` if present, else ``2``.
        center: centre ``c`` of the latent ball. Default: ``flow.base.loc`` if
            present, else zero. Required for multi-centre bases.

    Returns:
        Scores of shape ``(B,)``.
    """
    z = flow.transform(y, context)
    c = _base_center(flow, center, z)
    return lp_norm(z - c, _base_p(flow, p), len(flow.latent_shape))


def _log_binom_tail(n: int, eps: float) -> Tensor:
    """``log P(Binomial(n, 1 - eps) >= k)`` for ``k = 0..n`` (float64, log space)."""
    j = torch.arange(n + 1, dtype=torch.float64)
    lg = torch.lgamma
    log_pmf = (
        lg(torch.tensor(n + 1.0, dtype=torch.float64))
        - lg(j + 1)
        - lg(n - j + 1)
        + j * math.log1p(-eps)
        + (n - j) * math.log(eps)
    )
    return torch.flip(torch.logcumsumexp(torch.flip(log_pmf, [0]), 0), [0])


def conformal_index(n: int, alpha: float, delta: Optional[float] = None) -> int:
    """1-based rank ``k`` of the calibration score used as threshold.

    Args:
        n: number of calibration scores.
        alpha: miscoverage level in ``(0, 1)``.
        delta: ``None`` for the marginal guarantee,
            ``k = ceil((n + 1)(1 - alpha))``. A float in ``(0, 1)`` for the
            PAC guarantee: the smallest ``k`` with
            ``P(Binomial(n, 1 - alpha) ≥ k) ≤ delta``.

    Returns:
        ``k``; ``k > n`` means that no finite threshold is valid (the region
        is everything).
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if delta is None:
        # exact rational arithmetic on the float alpha: no rounding error that a
        # tolerance would have to absorb, and never a rank below the rule
        return max(1, math.ceil((n + 1) * (1 - Fraction(alpha))))
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if n == 0:
        return 1
    tail = _log_binom_tail(n, alpha)  # tail[k] for k = 0..n, decreasing in k
    ok = tail <= math.log(delta)
    ok[0] = False
    if not bool(ok.any()):
        return n + 1
    return int(torch.nonzero(ok)[0])


def conformal_radius(scores: Tensor, alpha: float, delta: Optional[float] = None) -> Tensor:
    """Finite-sample-corrected conformal quantile of calibration ``scores``.

    Returns the ``k``-th smallest score with ``k = conformal_index(n, alpha, delta)``
    and ``inf`` if ``k > n`` (e.g. ``alpha < 1/(n + 1)``).

    Args:
        scores: calibration scores, any shape (flattened).
        alpha: miscoverage level in ``(0, 1)``.
        delta: optional PAC confidence parameter, see :func:`conformal_index`.

    Returns:
        0-dim tensor.
    """
    s = torch.as_tensor(scores).detach().flatten()
    k = conformal_index(s.numel(), alpha, delta)
    if k > s.numel():
        return torch.full((), math.inf, dtype=s.dtype if s.is_floating_point() else torch.float64, device=s.device)
    return torch.sort(s).values[k - 1]


def conformal_pvalue(scores_cal: Tensor, scores: Tensor) -> Tensor:
    """Conformal p-values ``(1 + #{i : s_i ≥ s}) / (n + 1)``.

    Large scores (atypical points) give small p-values. Under exchangeability
    of calibration and test data, ``P(p ≤ alpha) ≤ alpha``, i.e. flagging
    ``p ≤ alpha`` has a guaranteed false-alarm rate (marginally over the
    calibration set), in contrast to the model-based
    :func:`cjd_flows.radial.levelsets.hdr_pvalue`.

    Args:
        scores_cal: calibration scores ``(n,)``.
        scores: scores of the points to test, any shape.

    Returns:
        p-values with the shape of ``scores`` (float64).

    Raises:
        ValueError: if a calibration or test score is NaN (``+inf`` is allowed).
    """
    n_ge, n = _count_ge(scores_cal, scores)
    return (1.0 + n_ge.double()) / (n + 1.0)


def _count_ge(scores_cal: Tensor, scores: Tensor) -> Tuple[Tensor, int]:
    """``(#{i : s_i ≥ s}`` with the shape of ``scores``, ``n)``; exact integer counts.

    NaN scores raise ``ValueError``: they have no rank, and ``searchsorted``
    would silently order them above every finite score. ``+inf`` is a valid
    score (larger than every finite one).
    """
    cal = torch.as_tensor(scores_cal).detach().flatten()
    s = torch.as_tensor(scores).detach()
    if bool(torch.isnan(cal).any()):
        raise ValueError("calibration scores contain NaN")
    if bool(torch.isnan(s).any()):
        raise ValueError("test scores contain NaN")
    dtype = torch.promote_types(cal.dtype, s.dtype)  # never narrow (e.g. 2.5 -> 2)
    cal = torch.sort(cal.to(dtype))[0].contiguous()
    s = s.to(device=cal.device, dtype=dtype)
    n = cal.numel()
    n_ge = n - torch.searchsorted(cal, s.contiguous().reshape(-1), right=False)
    return n_ge.reshape(s.shape), n


class ConformalRegion:
    """Split-conformal prediction region ``C(x) = f^{-1}(B_p(c, q̂); x)``.

    The flow must be trained on data disjoint from the calibration data and
    is not modified. See the module docstring for the exact guarantees.

    Residual variant (ResCONTRA): pass a ``predictor`` ``x -> ŷ(x)``; the flow
    then models the residuals ``y - ŷ(x)``, and the region is
    ``ŷ(x) + f^{-1}(B)``. In that case the methods take the predictor input
    as ``x``; ``context`` is only for the flow's own context.

    Args:
        flow: a :class:`~cjd_flows.core.Flow`.
        alpha: miscoverage level in ``(0, 1)``.
        delta: ``None`` for marginal coverage, a float for PAC coverage.
        p: norm exponent (default: the base's ``p``, else 2).
        center: latent centre (default: the base's ``loc``, else 0).
        predictor: optional point predictor for the residual variant.

    Attributes:
        radius: calibrated latent radius ``q̂`` (0-dim tensor, ``inf`` if
            ``alpha`` is too small for the calibration set size) after
            :meth:`fit`.
        scores: sorted calibration scores after :meth:`fit`.
        k: rank of the threshold score.

    Example:
        >>> region = ConformalRegion(flow, alpha=0.1).fit(y_cal)
        >>> inside = region.contains(y_test)
        >>> region.log_volume()
    """

    def __init__(
        self,
        flow,
        alpha: float = 0.1,
        delta: Optional[float] = None,
        p: Optional[float] = None,
        center: Optional[Tensor] = None,
        predictor: Optional[Callable[[Tensor], Tensor]] = None,
    ):
        conformal_index(1, alpha, delta)  # validates alpha, delta
        self.flow = flow
        self.alpha = alpha
        self.delta = delta
        self.p = _base_p(flow, p)
        self.center = center
        self.predictor = predictor
        self.radius: Optional[Tensor] = None
        self.scores: Optional[Tensor] = None
        self.k: Optional[int] = None

    # ------------------------------------------------------------- helpers
    @contextlib.contextmanager
    def _eval_mode(self) -> Iterator[None]:
        """Puts the flow and a module predictor into eval mode, restoring their modes afterwards.

        Dropout or BatchNorm in training mode would make the score of a point
        random or dependent on the rest of the batch, which breaks the
        exchangeability argument behind the guarantees.
        """
        roots = [m for m in (self.flow, self.predictor) if isinstance(m, nn.Module)]
        # Remember every submodule's flag: restoring only the roots would, e.g.,
        # put a deliberately frozen BatchNorm child back into training mode.
        modes = [(m, m.training) for root in roots for m in root.modules()]
        for root in roots:
            root.eval()
        try:
            yield
        finally:
            for m, mode in modes:
                m.training = mode

    def _target(self, y: Tensor, x: Optional[Tensor]) -> Tensor:
        if self.predictor is None:
            return y
        with torch.no_grad():
            return y - self.predictor(x)

    def _score(self, y: Tensor, context: Optional[Tensor], x: Optional[Tensor], batch_size: int) -> Tensor:
        if self.predictor is not None and x is None:
            raise ValueError("the residual variant needs the predictor input `x`")
        n = y.shape[0]
        if n == 0:
            ref = self.flow._ref()
            return torch.empty(0, dtype=ref.dtype, device=ref.device)

        context = _context_rows(self.flow, context)

        def rows(t: Optional[Tensor], i: int) -> Optional[Tensor]:
            # a single row (context or predictor input) applies to every point
            if t is None or t.shape[0] == 1:
                return t
            return t[i : i + batch_size]

        out = []
        with self._eval_mode():
            for i in range(0, n, batch_size):
                # the predictor runs per batch too, so batch_size bounds its memory
                t = self._target(y[i : i + batch_size], rows(x, i))
                out.append(latent_norm_score(self.flow, t, rows(context, i), self.p, self.center))
        return torch.cat(out)

    def _check_fitted(self) -> Tensor:
        if self.radius is None:
            raise RuntimeError("ConformalRegion is not fitted; call fit() first")
        return self.radius

    # ----------------------------------------------------------------- API
    def fit(
        self,
        y_cal: Tensor,
        context_cal: Optional[Tensor] = None,
        x_cal: Optional[Tensor] = None,
        batch_size: int = 4096,
    ) -> ConformalRegion:
        """Calibrates the radius on held-out data (one forward pass).

        Args:
            y_cal: calibration targets ``(n, *event_shape)``.
            context_cal: flow context ``(n, context_dim)`` for conditional flows.
            x_cal: predictor inputs (residual variant only).
            batch_size: evaluation batch size.

        Returns:
            ``self``.
        """
        s = self._score(y_cal, context_cal, x_cal, batch_size)
        self.scores = torch.sort(s).values
        self.k = conformal_index(s.numel(), self.alpha, self.delta)
        self.radius = conformal_radius(s, self.alpha, self.delta)
        return self

    def score(
        self,
        y: Tensor,
        context: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        batch_size: int = 4096,
    ) -> Tensor:
        """Latent norm scores ``(B,)`` of ``y`` (anomaly score, higher = more anomalous)."""
        return self._score(y, context, x, batch_size)

    def contains(
        self,
        y: Tensor,
        context: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        batch_size: int = 4096,
    ) -> Tensor:
        """Boolean membership ``(B,)``: ``||f(y; x) - c||_p ≤ q̂``."""
        r = self._check_fitted()
        return self._score(y, context, x, batch_size) <= r

    def pvalue(
        self,
        y: Tensor,
        context: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        batch_size: int = 4096,
    ) -> Tensor:
        """Conformal p-values of ``y`` w.r.t. the calibration scores, see :func:`conformal_pvalue`."""
        self._check_fitted()
        return conformal_pvalue(self.scores, self._score(y, context, x, batch_size))

    def log_volume(self) -> Tensor:
        """Exact log-volume of the region, ``log V_p + d log q̂ - log|det J_f|``.

        Independent of ``x`` and ``y`` because ``log|det J_f|`` is constant.
        ``inf`` if the radius is infinite. The residual shift does not change
        the volume.
        """
        r = self._check_fitted()
        d = math.prod(self.flow.latent_shape)
        ld = self.flow.log_abs_det()
        return log_unit_ball_volume(d, self.p) + d * torch.log(r.to(ld)) - ld

    @torch.no_grad()
    def sample(
        self,
        n: int,
        context: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> Tensor:
        """Draws ``n`` points uniformly from the region.

        Uniform points of the latent Lp ball (``q̂ · U^{1/d} ·`` cone-measure
        sphere point, Schechtman-Zinn) are pushed through ``f^{-1}``. Because
        the Jacobian determinant is constant, the image is uniform in the
        region.

        Args:
            n: number of samples.
            context: flow context, one row or ``n`` rows.
            x: predictor input (residual variant), one row or ``n`` rows.

        Returns:
            Tensor ``(n, *event_shape)``.
        """
        r = self._check_fitted()
        if not torch.isfinite(r):
            raise ValueError("the region is unbounded (infinite radius); cannot sample uniformly")
        ref = self.flow._ref()
        shape = tuple(self.flow.latent_shape)
        d = math.prod(shape)
        u = sample_unit_sphere(n, shape, self.p, device=ref.device, dtype=ref.dtype)
        rad = r.to(ref) * torch.rand(n, device=ref.device, dtype=ref.dtype) ** (1.0 / d)
        z = _base_center(self.flow, self.center, ref) + rad.reshape(n, *([1] * len(shape))) * u
        if self.predictor is not None and x is None:
            raise ValueError("the residual variant needs the predictor input `x`")
        with self._eval_mode():  # the same maps as in calibration
            out = self.flow.generate(z, context)
            if self.predictor is not None:
                out = out + self.predictor(x)
        return out


def empirical_coverage(
    region: ConformalRegion,
    y: Tensor,
    context: Optional[Tensor] = None,
    x: Optional[Tensor] = None,
) -> float:
    """Fraction of ``y`` that lies in ``region``."""
    return float(region.contains(y, context, x).double().mean())


# ------------------------------------------------------------ outlier testing
# Bates, Candès, Lei, Romano, Sesia, "Testing for outliers with conformal
# p-values", Annals of Statistics 51(1), 2023 (arXiv:2104.08279).

_CCV_METHODS = ("simes", "dkwm")


def _check_alpha(alpha: float) -> float:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return float(alpha)


def _check_pvalues(pvalues: Tensor) -> Tensor:
    p = torch.as_tensor(pvalues).detach()
    p = p.to(torch.float64)
    if bool(torch.isnan(p).any()) or bool((p < 0).any()) or bool((p > 1).any()):
        raise ValueError("p-values must lie in [0, 1] (no NaN)")
    return p


def _bh_unit(m: int, alpha: float, n_above: Optional[int], lam: Optional[Fraction]) -> Fraction:
    """Exact BH step ``level / m``: ``alpha / m``, or with Storey ``alpha (1 - λ) / (1 + #{p > λ})``.

    ``alpha`` and ``λ`` are taken at their exact (float or rational) values,
    as :func:`conformal_index` does, so no rounding decides a tie.
    """
    if lam is None:
        return Fraction(alpha) / m
    # Storey's estimate π̂_0 = (1 + #{p > λ}) / (m (1 - λ)) (Bates et al., Section 2.3);
    # level / m = alpha / (π̂_0 m)
    return Fraction(alpha) * (1 - lam) / (1 + n_above)


# far above the subnormal range (< 2.3e-308), where float products lose relative precision
_EXACT_BELOW = 1e-290


def _bh_count(p_sorted: Tensor, unit: Fraction, exact: Callable[[float], Fraction]) -> int:
    """Number ``k`` of BH rejections: the largest ``k`` with ``p_(k) ≤ k * unit``, decided exactly.

    ``exact(v)`` is the rational value represented by the float p-value ``v``.
    The comparison is made in floats where it is clear by a wide margin and
    in rational arithmetic near the boundary, where conformal p-values on the
    grid ``j / (n + 1)`` tie with the BH thresholds (review of #141).
    """
    m = p_sorted.numel()
    if m == 0:
        return 0
    ranks = torch.arange(1, m + 1, dtype=torch.float64, device=p_sorted.device)
    thr = ranks * float(unit)
    # relative part: far above the rounding error of thr and of the float p-values;
    # absolute part: where float(unit) or thr is subnormal or underflows to 0, the
    # relative error is unbounded, so every comparison below _EXACT_BELOW is made
    # exactly (review of #141)
    tol = 1e-9 * thr + _EXACT_BELOW
    ok = p_sorted <= thr - tol
    maybe = (p_sorted > thr - tol) & (p_sorted <= thr + tol)
    if bool(maybe.any()):
        idx = torch.nonzero(maybe).flatten()
        vals, inv = torch.unique(p_sorted[idx], return_inverse=True)
        # exact(v) <= r * unit  <=>  r >= ceil(exact(v) / unit); ranks are <= m, so the
        # count is capped at m + 1 to fit int64 when unit is tiny (review of #141)
        need = torch.tensor(
            [min(math.ceil(exact(float(v)) / unit), m + 1) for v in vals.tolist()],
            dtype=torch.int64,
            device=idx.device,
        )
        ok[idx] = (idx + 1) >= need[inv]
    if not bool(ok.any()):
        return 0
    return int(torch.nonzero(ok)[-1]) + 1


def _floor_float(x: Fraction) -> float:
    """Largest float ``≤ x``."""
    t = float(x)  # correctly rounded
    return math.nextafter(t, -math.inf) if Fraction(t) > x else t


def bh_reject(pvalues: Tensor, alpha: float, storey_lambda: Optional[float] = None) -> Tensor:
    """Benjamini-Hochberg step-up procedure, optionally with Storey's correction.

    Rejects the ``k`` smallest p-values, ``k`` the largest index with
    ``p_(k) ≤ k * alpha / m``. With ``storey_lambda = λ`` the level is
    ``alpha / π̂_0``, ``π̂_0 = (1 + #{p_i > λ}) / (m (1 - λ))`` (not capped at 1).
    The comparison ``p_(k) ≤ k * level / m`` (equality included) is decided in
    exact rational arithmetic on the float values of the p-values, ``alpha``
    and ``λ``, so ties on the threshold are never lost to rounding.
    :func:`conformal_outlier_test` goes further and uses the exact grid values
    ``j / (n + 1)`` of marginal conformal p-values, which a float such as
    ``1/6`` only approximates; on such exact ties the two can differ.

    Guarantees for conformal p-values (Bates et al., Annals of Statistics
    2023, arXiv:2104.08279), assuming a continuously distributed score and
    test inliers that are independent of each other and of the calibration
    data:

    * marginal p-values (:func:`conformal_pvalue`) are PRDS on the inliers
      (Theorem 2), so BH controls ``FDR ≤ π_0 alpha ≤ alpha`` (Corollary 1,
      Eq. 7). The expectation is over the calibration set *and* the test
      points: it is not a guarantee for one fixed calibration set.
    * Storey's correction with ``λ = K / (n + 1)`` for an integer ``K``
      (``n`` calibration points) controls ``FDR ≤ alpha`` (Theorem 3, Eq. 8).
      Other ``λ`` have no guarantee for conformal p-values;
      :func:`conformal_outlier_test` enforces the grid.
    * calibration-conditional p-values (:func:`conformal_pvalue_ccv`) are
      independent given the calibration set, so with probability
      ``≥ 1 - delta`` over the calibration set BH controls the FDR
      conditionally on it (independence argument of Section 3; the paper gives
      no separate theorem for this combination).

    Args:
        pvalues: p-values in ``[0, 1]``, any shape.
        alpha: target FDR level in ``(0, 1)``.
        storey_lambda: optional Storey parameter in ``(0, 1)``.

    Returns:
        Boolean rejection mask with the shape of ``pvalues``.
    """
    alpha = _check_alpha(alpha)
    if storey_lambda is not None and not 0.0 < storey_lambda < 1.0:
        raise ValueError(f"storey_lambda must be in (0, 1), got {storey_lambda}")
    p = _check_pvalues(pvalues)
    m = p.numel()
    if m == 0:
        return torch.zeros(p.shape, dtype=torch.bool, device=p.device)
    n_above = int((p > storey_lambda).sum()) if storey_lambda is not None else None
    lam = Fraction(storey_lambda) if storey_lambda is not None else None
    unit = _bh_unit(m, alpha, n_above, lam)
    k = _bh_count(torch.sort(p.flatten()).values, unit, Fraction)
    if k == 0:
        return torch.zeros(p.shape, dtype=torch.bool, device=p.device)
    # for a float p: p <= largest float <= k * unit  <=>  p <= k * unit exactly
    return p <= _floor_float(k * unit)


def ccv_sequence(n: int, delta: float, method: str = "simes", k: Optional[int] = None) -> Tensor:
    """Bounds ``b_1 ≤ ... ≤ b_n`` with ``P(U_(i) ≤ b_i for all i) ≥ 1 - delta``.

    ``U_(1) ≤ ... ≤ U_(n)`` are the order statistics of ``n`` i.i.d. uniform
    variables (Eq. 10 of Bates et al., Annals of Statistics 2023,
    arXiv:2104.08279). By Theorem 4 they turn marginal conformal p-values into
    calibration-conditional ones, see :func:`conformal_pvalue_ccv`.

    * ``"simes"`` (generalized Simes, Proposition 2, Eq. 12):
      ``b_{n+1-i} = 1 - delta^{1/k} (i (i-1) ... (i-k+1) / (n (n-1) ... (n-k+1)))^{1/k}``
      for ``i = 1..n`` (``b = 1`` for ``i < k``); computed in log space. The
      paper recommends ``k = n/2``; the default here is ``ceil(n/2)``.
    * ``"dkwm"`` (Eq. 13, from the Dvoretzky-Kiefer-Wolfowitz-Massart
      inequality): ``b_i = min(i/n + sqrt(log(2/delta) / (2n)), 1)``.

    The asymptotic sequence of Eq. 15 is valid only as ``n → ∞`` and is not
    offered.

    Args:
        n: number of calibration points (``≥ 0``).
        delta: probability in ``(0, 1)`` that the bound may fail.
        method: ``"simes"`` or ``"dkwm"``.
        k: Simes parameter, an integer in ``1..n``; default ``ceil(n/2)``.
            Must be ``None`` for ``"dkwm"``.

    Returns:
        float64 tensor ``(n,)`` with ``b_1, ..., b_n``.
    """
    if isinstance(n, bool) or int(n) != n or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n}")
    n = int(n)
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if method not in _CCV_METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {_CCV_METHODS}")
    if method == "dkwm":
        if k is not None:
            raise ValueError("k is a parameter of the 'simes' method only")
        i = torch.arange(1, n + 1, dtype=torch.float64)
        return torch.clamp(i / n + math.sqrt(math.log(2.0 / delta) / (2.0 * n)), max=1.0) if n else i
    if n == 0:
        if k is not None:
            raise ValueError("k must be None for n = 0")
        return torch.empty(0, dtype=torch.float64)
    if k is None:
        k = (n + 1) // 2
    if isinstance(k, bool) or int(k) != k or not 1 <= k <= n:
        raise ValueError(f"k must be an integer in [1, n] = [1, {n}], got {k}")
    k = int(k)
    i = torch.arange(1, n + 1, dtype=torch.float64)  # b_{n+1-i} for i = 1..n
    lg = torch.lgamma
    big = i >= k
    ii = torch.where(big, i, torch.full_like(i, float(k)))  # avoid lgamma(<= 0) in the unused branch
    log_ratio = lg(ii + 1) - lg(ii - k + 1) - (math.lgamma(n + 1) - math.lgamma(n - k + 1))
    # 1 - exp(x) = -expm1(x): no cancellation for b close to 0
    b_rev = torch.where(big, -torch.expm1((math.log(delta) + log_ratio) / k), torch.ones_like(i))
    return torch.flip(b_rev, [0])  # b_1, ..., b_n


def conformal_pvalue_ccv(
    scores_cal: Tensor,
    scores: Tensor,
    delta: float,
    method: str = "simes",
    k: Optional[int] = None,
) -> Tensor:
    """Calibration-conditional conformal p-values ``h(p_marg)``, ``h(t) = b_{ceil((n+1) t)}``.

    Bates et al. (Annals of Statistics 2023, arXiv:2104.08279), Theorem 4 with
    the sequences of Proposition 2 (``"simes"``) or Eq. 13 (``"dkwm"``), see
    :func:`ccv_sequence`; ``b_{n+1} = 1``. For the marginal p-value
    ``(1 + #{i : s_i ≥ s}) / (n + 1)`` of :func:`conformal_pvalue`,
    ``ceil((n+1) p_marg) = 1 + #{i : s_i ≥ s}`` exactly, so the index is
    computed from integer counts.

    Guarantee (Eq. 4): if the calibration scores and the test score are i.i.d.
    from the inlier distribution, then with probability ``≥ 1 - delta`` over
    the calibration set, ``P(p ≤ t | calibration) ≤ t`` for **all**
    ``t ∈ (0, 1)`` simultaneously. Given the calibration set the p-values of
    independent test points are independent. The price is that the p-values
    are larger than the marginal ones.

    Args:
        scores_cal: calibration scores ``(n,)`` (higher = more anomalous).
        scores: scores of the points to test, any shape.
        delta: probability in ``(0, 1)`` that the calibration set is "bad".
        method: ``"simes"`` or ``"dkwm"``.
        k: Simes parameter, see :func:`ccv_sequence`.

    Returns:
        p-values with the shape of ``scores`` (float64).

    Raises:
        ValueError: if a calibration or test score is NaN (``+inf`` is allowed).
    """
    n_ge, n = _count_ge(scores_cal, scores)
    b = _extended_sequence(n, delta, method, k).to(n_ge.device)
    return b[n_ge]  # b_{1 + n_ge} in 1-based indexing


def _extended_sequence(n: int, delta: Optional[float], method: str, k: Optional[int]) -> Tensor:
    """``(b_1, ..., b_n, b_{n+1} = 1)``; for ``delta=None`` the marginal grid ``j / (n + 1)``."""
    if delta is None:
        # the same float operations as in conformal_pvalue, so values compare exactly
        return (1.0 + torch.arange(n + 1, dtype=torch.float64)) / (n + 1.0)
    b = ccv_sequence(n, delta, method, k)
    return torch.cat([b, b.new_ones(1)])


@dataclass
class OutlierTestResult:
    """Result of :func:`conformal_outlier_test`.

    Attributes:
        reject: boolean mask ``(m,)`` of the points flagged as outliers.
        pvalues: conformal p-values ``(m,)`` (float64), marginal or
            calibration-conditional.
        scores: latent norm scores ``(m,)`` of the test points, in the
            common (promoted) dtype of calibration and test scores, i.e. the
            dtype in which the ranks were computed.
        radius: latent radius ``r`` (0-dim tensor, dtype of ``scores``) with
            ``reject == (scores > r)``. The rejection region is the complement
            of the closed latent ball ``B_p(c, r)``. ``inf`` if nothing is
            rejected at the BH threshold, ``-inf`` if every point would be.
        threshold: largest attainable p-value (an entry ``b_J`` of the p-value
            grid) not above the BH threshold ``k * level / m``; a point is
            rejected iff its p-value is ``≤ threshold`` (``0.0`` if nothing is
            rejected). The BH comparison itself is exact, see
            :func:`bh_reject`.
        n_rejected: number of rejections.
    """

    reject: Tensor
    pvalues: Tensor
    scores: Tensor
    radius: Tensor
    threshold: float
    n_rejected: int


def conformal_outlier_test(
    flow,
    x_cal: Tensor,
    x_test: Tensor,
    alpha: float = 0.1,
    delta: Optional[float] = None,
    method: str = "simes",
    k: Optional[int] = None,
    storey_lambda: Optional[float] = None,
    context_cal: Optional[Tensor] = None,
    context_test: Optional[Tensor] = None,
    p: Optional[float] = None,
    center: Optional[Tensor] = None,
    batch_size: int = 4096,
) -> OutlierTestResult:
    """Batch outlier test with FDR control: latent norm scores, conformal p-values, BH.

    Each of the ``m`` test points is a hypothesis "``x`` is an inlier". The
    score is :func:`latent_norm_score` (the flow is evaluated in eval mode,
    without gradients, and not modified), the p-values are marginal
    (:func:`conformal_pvalue`, ``delta=None``) or calibration-conditional
    (:func:`conformal_pvalue_ccv`), and :func:`bh_reject` selects the
    outliers. Technique and guarantees: Bates, Candès, Lei, Romano, Sesia,
    "Testing for outliers with conformal p-values", Annals of Statistics
    51(1), 2023 (arXiv:2104.08279); see :func:`bh_reject` for the exact
    statements and assumptions. The flow must be trained on data disjoint from
    ``x_cal``.

    Why US flows: the log-determinant is constant, so with a radially
    decreasing base the latent norm ranks points exactly like the model
    density. Since the p-value is a non-increasing function of the score, the
    BH rejection set is ``{score > r}``: the complement of one latent ball,
    i.e. of one density level set of the model, with the radius ``r``
    returned here and directly comparable with
    :func:`cjd_flows.radial.levelsets.udl_radius`. The FDR guarantee itself
    does not use the constant determinant.

    Args:
        flow: a :class:`~cjd_flows.core.Flow`.
        x_cal: inlier calibration data ``(n, *event_shape)``.
        x_test: test data ``(m, *event_shape)``.
        alpha: target FDR level in ``(0, 1)``.
        delta: ``None`` for marginal p-values (FDR in expectation over
            calibration and test data); a float in ``(0, 1)`` for
            calibration-conditional p-values.
        method: ``"simes"`` or ``"dkwm"`` (only with ``delta``).
        k: Simes parameter (only with ``delta``), see :func:`ccv_sequence`.
        storey_lambda: Storey's ``λ``; must equal ``K / (n + 1)`` for an
            integer ``1 ≤ K ≤ n`` (Theorem 3), i.e. be exactly the float that
            Python's ``K / (n + 1)`` gives (no tolerance). Only with marginal
            p-values.
        context_cal: flow context for ``x_cal`` (``(c,)``, ``(1, c)`` or
            ``(n, c)``).
        context_test: flow context for ``x_test``.
        p: norm exponent (default: the base's ``p``, else 2).
        center: latent centre (default: the base's ``loc``, else 0).
        batch_size: evaluation batch size.

    Returns:
        :class:`OutlierTestResult`.

    Raises:
        ValueError: for invalid parameters, a ``storey_lambda`` off the grid
            (including ``inf``/NaN), or a NaN latent score of a calibration or
            test point (``+inf`` scores are allowed and rank above all others).
    """
    alpha = _check_alpha(alpha)
    region = ConformalRegion(flow, alpha=alpha, p=p, center=center)
    s_cal = region.score(x_cal, context_cal, batch_size=batch_size)
    s = region.score(x_test, context_test, batch_size=batch_size)
    n = s_cal.numel()
    if delta is None and (method != "simes" or k is not None):
        raise ValueError("method and k apply to calibration-conditional p-values only; pass delta")
    if storey_lambda is not None:
        if delta is not None:
            raise ValueError(
                "Storey's correction is only covered (Theorem 3) for marginal p-values; use delta=None"
            )
        msg = f"storey_lambda must be K / (n + 1) for an integer 1 <= K <= n = {n} (Theorem 3), got {storey_lambda}"
        lam_f = float(storey_lambda)
        if not (math.isfinite(lam_f) and 0.0 < lam_f < 1.0):  # before round(): inf/nan would not convert
            raise ValueError(msg)
        # on the grid means: the float equals the correctly rounded K / (n + 1)
        # (what ``K / (n + 1)`` gives in Python). No tolerance: an off-grid value
        # replaced by K / (n + 1) could move p-values across ``p > λ`` (review of #141).
        K0 = round(lam_f * (n + 1))
        K = next((c for c in (K0, K0 - 1, K0 + 1) if 1 <= c <= n and c / (n + 1) == lam_f), None)
        if K is None:
            raise ValueError(msg)
    b = _extended_sequence(n, delta, method, k)
    n_ge, _ = _count_ge(s_cal, s)
    b = b.to(n_ge.device)
    pv = b[n_ge]
    j = 1 + n_ge  # p-value index: pv == b_j (1-based)
    m = pv.numel()
    J = 0
    if m > 0:
        if delta is None:
            # marginal p-values are exactly j / (n + 1); decide BH on these rationals
            def exact(v: float) -> Fraction:
                return Fraction(round(v * (n + 1)), n + 1)
        else:
            exact = Fraction
        lam = Fraction(K, n + 1) if storey_lambda is not None else None
        n_above = int((j > K).sum()) if storey_lambda is not None else None
        unit = _bh_unit(m, alpha, n_above, lam)
        n_rej = _bh_count(torch.sort(pv.flatten()).values, unit, exact)
        if n_rej > 0:
            thr = n_rej * unit
            if delta is None:
                J = min(n + 1, math.floor(thr * (n + 1)))  # largest j with j / (n + 1) <= thr
            else:
                J = int((b <= _floor_float(thr)).sum())  # b is non-decreasing
    else:
        n_rej = 0
    # b is non-decreasing, so {1 + n_ge <= J} = {pv <= b_J}; integer comparison, no rounding
    reject = j <= J
    tau = float(b[J - 1]) if J > 0 else 0.0
    # the dtype in which _count_ge compared the scores; casting the radius down to a
    # narrower test dtype could round it onto a rejected score and break reject == (s > r)
    dtype = torch.promote_types(s_cal.dtype, s.dtype)
    if not dtype.is_floating_point:
        dtype = torch.float64
    s = s.to(dtype)
    if J == 0:
        radius = torch.full((), math.inf, dtype=dtype, device=s.device)
    elif J > n:
        radius = torch.full((), -math.inf, dtype=dtype, device=s.device)
    else:
        # n_ge(s) <= J - 1  <=>  s exceeds the J-th largest calibration score
        radius = torch.sort(s_cal.to(dtype)).values[n - J].to(s.device)
    return OutlierTestResult(reject=reject, pvalues=pv, scores=s, radius=radius, threshold=tau, n_rejected=n_rej)
