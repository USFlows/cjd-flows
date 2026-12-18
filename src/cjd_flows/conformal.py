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
"""

from __future__ import annotations

import contextlib
import math
from fractions import Fraction
from typing import Callable, Iterator, Optional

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
    """
    cal = torch.as_tensor(scores_cal).detach().flatten()
    s = torch.as_tensor(scores).detach()
    dtype = torch.promote_types(cal.dtype, s.dtype)  # never narrow (e.g. 2.5 -> 2)
    cal = torch.sort(cal.to(dtype))[0].contiguous()
    s = s.to(dtype)
    n = cal.numel()
    n_ge = n - torch.searchsorted(cal, s.contiguous().reshape(-1), right=False)
    return ((1.0 + n_ge.double()) / (n + 1.0)).reshape(s.shape)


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
