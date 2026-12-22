"""Context-dependent super-level-set regions on a constant-determinant flow.

For a conditional flow ``z = f(y; x)`` with a constant Jacobian determinant
(typically volume preserving, ``log|det J_f| = 0``), the region

    ``A(x) = {y : G(x, y) <= q(x)}``,
    ``G(x, y) = || L(x) (f(y; x) - mu(x)) ||_2^2``

is the pre-image of an ellipsoid with a context-dependent centre ``mu(x)``,
shape ``L(x)`` (lower triangular, positive diagonal) and squared radius
``q(x)``. Its volume is exact,

    ``log Vol(A(x)) = log V_2 + (d/2) log q(x) - log det L(x) - log|det J_f|``,

with ``V_2`` the volume of the Euclidean unit ball (the paper states
``Vol ∝ q^{d/2} / det L``).  ``L``, ``mu`` and ``q`` are trained to minimize
this volume subject to a conditional coverage level ``tau``; ``q`` is a
conditional quantile of ``G`` fitted with the pinball loss, and the frontier
minimizes the volume of the level sets whose level lies in a window around the
``tau``-quantile (alternating updates).

Technique: "Super-Level-Set Regression: Conditional Quantiles via Volume
Minimization" (arXiv:2605.06210): Eq. 8 (frontier), Eqs. 6-7 (windowed volume
objective), Section 3.1 and Algorithm 1 (alternating training), Section 4
(volume formula). Split-conformal calibration of the normalized score ``G / q``
reuses :func:`cjd_flows.conformal.conformal_radius`; the PAC option, the
Lp-ball constant and the Jacobian term are specific to this library. Not
implemented: the union of ``K`` regions (Section 4.1) and the shrinking window
schedule of Algorithm 1 (the window is fixed).

Guarantees
----------
Training gives **no** finite-sample guarantee: the paper proves convergence of
the surrogate objective only asymptotically and states that exact conditional
coverage is impossible without distributional assumptions. After training,
with the flow, frontier and quantile network fixed and calibration data
disjoint from the training data, :class:`SuperLevelSetRegion` has the
**marginal** (or PAC / training-conditional, with ``delta``) guarantee of
:mod:`cjd_flows.conformal` for the score ``G / q`` (exchangeability resp. i.i.d.
data); there is no guarantee conditional on the context.

Why the log-determinant is constant: the flow is a
:class:`~cjd_flows.core.Flow` of bijections with constant ``log_abs_det()``
(e.g. additive couplings: ``z1 = y1, z2 = y2 + t(y1, x)``, a block
unit-triangular Jacobian with determinant 1 for all ``y`` and ``x``).
``mu(x)``, ``L(x)`` and ``q(x)`` are *not* part of the bijection, they define
the region in latent space, so the bijection contract is untouched. Because
the map has a constant Jacobian, the image of a uniform sample in the latent
ellipsoid is uniform in ``A(x)``.

Only vector data ``(B, d)`` is supported.
"""

from __future__ import annotations

import contextlib
import math
from typing import Iterator, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from cjd_flows.conditioners import MLP
from cjd_flows.conformal import conformal_index, conformal_radius
from cjd_flows.radial.geometry import log_unit_ball_volume, sample_unit_sphere

__all__ = [
    "MahalanobisFrontier",
    "QuantileNet",
    "frontier_log_volume",
    "fit_super_level_set",
    "SuperLevelSetRegion",
]

_SOFTPLUS_INV_ONE = math.log(math.e - 1.0)  # softplus(_SOFTPLUS_INV_ONE) == 1


# --------------------------------------------------------------------- helpers
def _context_rows(context: Optional[Tensor], n: int, context_dim: int, ref: Tensor) -> Tensor:
    """Context as ``(n, context_dim)`` on the device/dtype of ``ref``.

    Accepts ``(n, c)``, a shared row ``(1, c)`` or ``(c,)`` (as
    :class:`~cjd_flows.core.Flow` does; for ``context_dim == 1`` a 1-D tensor
    is a column of ``n`` scalars when its length is ``n``).
    """
    if context is None:
        raise ValueError("a context is required")
    context = torch.as_tensor(context)
    if context.dim() == 1:
        if context_dim == 1 and context.shape[0] == n and n != 1:
            context = context.unsqueeze(-1)
        else:
            context = context.unsqueeze(0)
    if context.dim() != 2 or context.shape[1] != context_dim:
        raise ValueError(
            f"context must have shape (n, {context_dim}) or ({context_dim},), got {tuple(context.shape)}"
        )
    if context.shape[0] not in (1, n):
        raise ValueError(
            f"context has {context.shape[0]} rows for {n} data points (expected 1 or {n})"
        )
    context = context.to(device=ref.device, dtype=ref.dtype)
    return context.expand(n, -1) if context.shape[0] != n else context


def _n_rows(context: Tensor, context_dim: int) -> int:
    """Number of context rows (1 for a shared row; a 1-D tensor is a column iff ``context_dim == 1``)."""
    c = torch.as_tensor(context)
    if c.dim() == 2:
        return c.shape[0]
    return c.shape[0] if (c.dim() == 1 and context_dim == 1) else 1


def _flow_context(flow, context: Tensor) -> Optional[Tensor]:
    """The context for the flow (``None`` if the flow is unconditional)."""
    if flow.context_dim == 0:
        return None
    if flow.context_dim != context.shape[1]:
        raise ValueError(
            f"flow.context_dim={flow.context_dim} differs from the context size {context.shape[1]}"
        )
    return context


def _flow_dim(flow) -> int:
    """Latent dimension of a vector-data flow; raises for other layouts."""
    if len(flow.latent_shape) != 1 or len(flow.event_shape) != 1:
        raise ValueError(
            f"only vector data (B, d) is supported, got event_shape {tuple(flow.event_shape)} "
            f"and latent_shape {tuple(flow.latent_shape)}"
        )
    return int(flow.latent_shape[0])


def _check_frontier_dim(flow, frontier: MahalanobisFrontier) -> int:
    d = _flow_dim(flow)
    if frontier.dim != d:
        raise ValueError(
            f"frontier.dim={frontier.dim} differs from the flow's latent dimension {d}"
        )
    return d


def _check_tau(tau: float, window: float) -> None:
    if not 0.0 < window:
        raise ValueError(f"window must be positive, got {window}")
    if not (0.0 < tau - window and tau + window < 1.0):
        raise ValueError(
            f"tau - window and tau + window must lie in (0, 1), got tau={tau}, window={window}"
        )


@contextlib.contextmanager
def _modes(modules: Sequence[nn.Module], train: Sequence[bool]) -> Iterator[None]:
    """Sets the mode of each root module and restores the mode of *every* submodule afterwards."""
    saved = [(m, m.training) for root in modules for m in root.modules()]
    for root, t in zip(modules, train):
        root.train(t)
    try:
        yield
    finally:
        for m, mode in saved:
            m.training = mode


def _params(modules: Sequence[nn.Module]) -> List[nn.Parameter]:
    seen, out = set(), []
    for m in modules:
        for p in m.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


# -------------------------------------------------------------------- frontier
class MahalanobisFrontier(nn.Module):
    """Context-dependent Mahalanobis frontier ``G = ||L(x)(z - mu(x))||^2`` (Eq. 8 of arXiv:2605.06210).

    An :class:`~cjd_flows.conditioners.MLP` maps the context to ``mu(x)`` and
    the entries of the lower-triangular ``L(x)``; the diagonal is
    ``softplus(raw + softplus^{-1}(1)) > 0``. The last layer of the MLP is
    zero-initialized, so initially ``mu = 0``, ``L = I`` and ``G = ||z||^2``.

    Args:
        dim: latent dimension ``d``.
        context_dim: context size (``>= 1``).
        hidden: hidden widths of the MLP.
        **mlp_kwargs: further arguments of :class:`~cjd_flows.conditioners.MLP`.

    Attributes:
        dim: latent dimension.
        context_dim: context size.
    """

    def __init__(self, dim: int, context_dim: int, hidden: Sequence[int] = (64, 64), **mlp_kwargs):
        super().__init__()
        if dim < 1 or context_dim < 1:
            raise ValueError("dim and context_dim must be >= 1")
        self.dim = int(dim)
        self.context_dim = int(context_dim)
        self.net = MLP(
            self.context_dim, self.dim + self.dim * (self.dim + 1) // 2, hidden=hidden, **mlp_kwargs
        )
        r, c = torch.tril_indices(self.dim, self.dim)
        self.register_buffer("_row", r, persistent=False)
        self.register_buffer("_col", c, persistent=False)
        self.register_buffer(
            "_offset", torch.where(r == c, _SOFTPLUS_INV_ONE, 0.0), persistent=False
        )

    def _ref(self) -> Tensor:
        return self.net.inp.weight

    def params(self, context: Tensor) -> Tuple[Tensor, Tensor]:
        """Centre and shape for a context batch.

        Args:
            context: ``(B, context_dim)``, or a shared row ``(context_dim,)`` /
                ``(1, context_dim)``.

        Returns:
            ``(mu, L)`` of shapes ``(B, d)`` (``B = 1`` for a shared row) and
            ``(B, d, d)``, in the dtype of the MLP.
        """
        ref = self._ref()
        ctx = _context_rows(context, _n_rows(context, self.context_dim), self.context_dim, ref)
        out = self.net(ctx)
        d = self.dim
        mu = out[:, :d]
        raw = out[:, d:] + self._offset.to(out)
        entries = torch.where(self._row == self._col, F.softplus(raw), raw)
        L = out.new_zeros(out.shape[0], d, d)
        L[:, self._row, self._col] = entries
        return mu, L

    def log_det_L(self, context: Tensor) -> Tensor:
        """``log det L(x)`` of shape ``(B,)``."""
        _, L = self.params(context)
        return torch.diagonal(L, dim1=-2, dim2=-1).log().sum(-1)

    def score(self, z: Tensor, context: Tensor) -> Tensor:
        """Frontier values ``G`` of shape ``(B,)``; see :meth:`score_and_log_det`."""
        return self.score_and_log_det(z, context)[0]

    def score_and_log_det(self, z: Tensor, context: Tensor) -> Tuple[Tensor, Tensor]:
        """Frontier values ``G`` and ``log det L(x)``, both of shape ``(B,)``.

        Both come from one evaluation of the MLP, so with dropout they use the
        same sampled ``(mu, L)``.

        Args:
            z: latent codes ``(B, dim)``.
            context: ``(B, context_dim)`` or a shared row.

        Raises:
            ValueError: if ``z`` is not ``(B, dim)`` or the context does not
                match ``B``.
        """
        if z.dim() != 2 or z.shape[1] != self.dim:
            raise ValueError(f"z must have shape (B, {self.dim}), got {tuple(z.shape)}")
        ctx = _context_rows(context, z.shape[0], self.context_dim, self._ref())
        mu, L = self.params(ctx)
        w = torch.einsum("bij,bj->bi", L.to(z), z - mu.to(z))
        log_det = torch.diagonal(L, dim1=-2, dim2=-1).log().sum(-1).to(z)
        return w.square().sum(-1), log_det


class QuantileNet(nn.Module):
    """Non-crossing conditional quantiles of ``log G`` at ``(tau - w, tau, tau + w)``.

    The median-type output is ``log d + a(x)`` and the other two are obtained
    by subtracting / adding ``softplus`` gaps, so the quantiles never cross.
    The last layer is zero-initialized.

    Args:
        context_dim: context size (``>= 1``).
        tau: target coverage level in ``(0, 1)``.
        window: half-width ``w`` of the window of levels.
        dim: latent dimension (only used for the initial offset ``log d``).
        hidden: hidden widths of the MLP.
        **mlp_kwargs: further arguments of :class:`~cjd_flows.conditioners.MLP`.
    """

    def __init__(
        self,
        context_dim: int,
        tau: float = 0.9,
        window: float = 0.05,
        dim: int = 1,
        hidden: Sequence[int] = (64, 64),
        **mlp_kwargs,
    ):
        super().__init__()
        _check_tau(tau, window)
        if context_dim < 1:
            raise ValueError("context_dim must be >= 1")
        self.context_dim = int(context_dim)
        self.tau = float(tau)
        self.window = float(window)
        self.log_dim = math.log(max(int(dim), 1))
        self.net = MLP(self.context_dim, 3, hidden=hidden, **mlp_kwargs)
        self.register_buffer(
            "levels", torch.tensor([tau - window, tau, tau + window]), persistent=False
        )

    def forward(self, context: Tensor) -> Tensor:
        """Quantiles ``(B, 3)`` of ``log G`` (columns: low, ``tau``, high)."""
        ref = self.net.inp.weight
        ctx = _context_rows(context, _n_rows(context, self.context_dim), self.context_dim, ref)
        o = self.net(ctx)
        mid = o[:, 0] + self.log_dim
        low = mid - F.softplus(o[:, 1])
        high = mid + F.softplus(o[:, 2])
        return torch.stack([low, mid, high], dim=-1)


def frontier_log_volume(L: Tensor, q: Tensor, log_abs_det: Tensor | float = 0.0) -> Tensor:
    """Exact log-volume of ``{y : ||L (f(y) - mu)||^2 <= q}``.

    ``log V_2 + (d/2) log q - log det L - log|det J_f|`` (Section 4 of
    arXiv:2605.06210, with the unit-ball constant and the Jacobian term
    made explicit).

    Args:
        L: lower-triangular matrices ``(..., d, d)`` with positive diagonal.
        q: squared radii, broadcastable to ``L.shape[:-2]``; ``inf`` gives
            ``inf``.
        log_abs_det: the constant ``log|det J_f|`` of the flow
            (:meth:`~cjd_flows.core.Flow.log_abs_det`).

    Returns:
        Log-volumes of shape ``L.shape[:-2]``.

    Raises:
        ValueError: if ``L`` is not square, has a non-positive diagonal, or
            ``q`` is negative.
    """
    if L.dim() < 2 or L.shape[-1] != L.shape[-2]:
        raise ValueError(f"L must have shape (..., d, d), got {tuple(L.shape)}")
    diag = torch.diagonal(L, dim1=-2, dim2=-1)
    if bool((diag <= 0).any()):
        raise ValueError("L must have a positive diagonal")
    q = torch.as_tensor(q).to(L)
    if bool((q < 0).any()):
        raise ValueError("q must be non-negative")
    return _log_volume(L, torch.log(q), log_abs_det)


def _log_volume(L: Tensor, log_q: Tensor, log_abs_det: Tensor | float) -> Tensor:
    """:func:`frontier_log_volume` from ``log q`` (no overflow of ``q`` in float32)."""
    d = L.shape[-1]
    diag = torch.diagonal(L, dim1=-2, dim2=-1)
    ld = torch.as_tensor(log_abs_det).to(L)
    return log_unit_ball_volume(d, 2.0) + 0.5 * d * log_q.to(L) - diag.log().sum(-1) - ld


# -------------------------------------------------------------------- training
def _pinball(pred: Tensor, target: Tensor, levels: Tensor) -> Tensor:
    diff = target.unsqueeze(-1) - pred
    return torch.maximum(levels * diff, (levels - 1.0) * diff).sum(-1).mean()


def fit_super_level_set(
    flow,
    frontier: MahalanobisFrontier,
    quantile_net: QuantileNet,
    y: Tensor,
    context: Tensor,
    steps: int = 500,
    batch_size: int = 256,
    lr: float = 1e-3,
    warmup_steps: int = 0,
    train_flow: bool = True,
    seed: Optional[int] = 0,
) -> List[float]:
    """Alternating training of the frontier and the quantile network (Algorithm 1 of arXiv:2605.06210).

    Each step (i) updates ``quantile_net`` with the pinball loss at
    ``(tau - w, tau, tau + w)`` on ``log G`` (``G`` held fixed), then (ii)
    updates the frontier (and the flow if ``train_flow``) with the volume
    objective restricted to the points whose ``G`` lies between the low and the
    high quantile (Eqs. 6-7; during ``warmup_steps`` all points are used). The
    volume of the level set through a point is

        ``h = (d/2) log G - log det L(x) - log|det J_f|``

    (the constant ``log V_2`` is dropped). The Jacobian term is needed: for a
    flow with a trainable constant determinant (e.g. ``GlobalScale``) a
    contraction would otherwise lower the loss without shrinking the region
    in data space. The loss is invariant to rescaling ``L`` together with ``q``.

    The tau and window are those of ``quantile_net``. The window is fixed (the
    shrinking schedule of Algorithm 1 is not implemented).

    Args:
        flow: conditional :class:`~cjd_flows.core.Flow` on vector data
            (volume preserving or with a constant determinant).
        frontier: :class:`MahalanobisFrontier` with ``dim`` equal to the
            latent dimension.
        quantile_net: :class:`QuantileNet`.
        y: training data ``(n, d)``.
        context: ``(n, c)`` or a shared row.
        steps: number of alternating steps.
        batch_size: minibatch size.
        lr: Adam learning rate.
        warmup_steps: initial steps without the window mask.
        train_flow: also train the flow. If ``False`` the flow is evaluated in
            eval mode, without gradients, and not modified.
        seed: seed of the minibatch sampler (``None``: global RNG).

    Returns:
        The frontier loss of each step.

    Raises:
        ValueError: on inconsistent shapes or dimensions.
    """
    d = _check_frontier_dim(flow, frontier)
    if y.dim() != 2 or y.shape[1] != d:
        raise ValueError(f"y must have shape (n, {d}), got {tuple(y.shape)}")
    n = y.shape[0]
    if n == 0:
        raise ValueError("y is empty")
    if steps < 0 or batch_size < 1 or warmup_steps < 0:
        raise ValueError("steps and warmup_steps must be >= 0 and batch_size >= 1")
    if frontier.context_dim != quantile_net.context_dim:
        raise ValueError("frontier and quantile_net have different context_dim")
    ctx_all = _context_rows(context, n, frontier.context_dim, y)
    _flow_context(flow, ctx_all)  # validates the size
    levels = quantile_net.levels.to(y)
    gen = None if seed is None else torch.Generator(device="cpu").manual_seed(seed)

    front_params = _params([frontier] + ([flow] if train_flow else []))
    opt_f = torch.optim.Adam(front_params, lr=lr)
    opt_q = torch.optim.Adam(quantile_net.parameters(), lr=lr)
    losses: List[float] = []

    with _modes([flow, frontier, quantile_net], [train_flow, True, True]):
        for step in range(steps):
            idx = torch.randint(0, n, (min(batch_size, n),), generator=gen).to(y.device)
            yb, cb = y[idx], ctx_all[idx]
            fc = _flow_context(flow, cb)

            # (i) quantile step, G held fixed
            with torch.no_grad():
                log_g = torch.log(frontier.score(flow.transform(yb, fc), cb).clamp_min(1e-30))
            loss_q = _pinball(quantile_net(cb).to(y), log_g, levels)
            opt_q.zero_grad()
            loss_q.backward()
            opt_q.step()

            # (ii) frontier step, quantiles held fixed
            if train_flow:
                z = flow.transform(yb, fc)
            else:
                with torch.no_grad():
                    z = flow.transform(yb, fc)
            g, log_det_l = frontier.score_and_log_det(z, cb)  # one (mu, L) for both terms
            log_g = torch.log(g.clamp_min(1e-30))
            vol = 0.5 * d * log_g - log_det_l
            if train_flow:
                vol = vol - flow.log_abs_det().to(y)
            if step < warmup_steps:
                loss_f = vol.mean()
            else:
                with torch.no_grad():
                    qs = quantile_net(cb).to(y)
                    mask = ((log_g >= qs[:, 0]) & (log_g <= qs[:, 2])).to(y)
                loss_f = (mask * vol).sum() / vol.shape[0]
            opt_f.zero_grad()
            loss_f.backward()
            opt_f.step()
            losses.append(float(loss_f.detach()))
    return losses


# ---------------------------------------------------------------------- region
class SuperLevelSetRegion:
    """Calibrated region ``{y : G(x, y) / q(x) <= r̂}`` (marginal or PAC).

    The flow, frontier and quantile network must be trained on data disjoint
    from the calibration data and are not modified; they are evaluated in eval
    mode. ``G / q`` is calibrated with the split-conformal rule of
    :mod:`cjd_flows.conformal`, which gives the marginal guarantee
    ``P(y ∈ A(x)) >= 1 - alpha`` (``delta=None``, exchangeable data) or the PAC
    guarantee (``delta`` given, i.i.d. data); see the module docstring. There
    is no guarantee conditional on the context.

    Args:
        flow: conditional flow on vector data.
        frontier: :class:`MahalanobisFrontier`.
        quantile_net: :class:`QuantileNet`; its ``tau``-output defines ``q(x)``.
        alpha: miscoverage level in ``(0, 1)``.
        delta: ``None`` for marginal, a float in ``(0, 1)`` for PAC calibration.

    Calibration and membership work on log-scores ``log G - log q``, so that
    neither ``G / q`` nor ``q r̂`` has to be representable (float32 overflows
    or underflows for extreme ``q``); the order, and with it the conformal
    guarantee, is the same as for ``G / q``.

    Attributes:
        log_radius: calibrated ``log r̂`` (0-dim; ``inf`` if ``alpha`` is too
            small for the calibration size, ``-inf`` if the threshold score is
            0) after :meth:`fit`.
        radius: ``exp(log_radius)`` (may under- or overflow; for display).
        scores: sorted calibration log-scores.
        k: rank of the threshold score.

    Example:
        >>> region = SuperLevelSetRegion(flow, frontier, qnet, alpha=0.1).fit(y_cal, c_cal)
        >>> region.contains(y_test, c_test)
        >>> region.log_volume(c_test)
    """

    def __init__(
        self,
        flow,
        frontier: MahalanobisFrontier,
        quantile_net: QuantileNet,
        alpha: float = 0.1,
        delta: Optional[float] = None,
    ):
        conformal_index(1, alpha, delta)  # validates alpha, delta
        self.dim = _check_frontier_dim(flow, frontier)
        if frontier.context_dim != quantile_net.context_dim:
            raise ValueError("frontier and quantile_net have different context_dim")
        self.flow = flow
        self.frontier = frontier
        self.quantile_net = quantile_net
        self.alpha = alpha
        self.delta = delta
        self.log_radius: Optional[Tensor] = None
        self.scores: Optional[Tensor] = None
        self.k: Optional[int] = None

    def _eval(self):
        return _modes([self.flow, self.frontier, self.quantile_net], [False, False, False])

    @property
    def radius(self) -> Optional[Tensor]:
        """``r̂ = exp(log_radius)`` (``None`` before :meth:`fit`)."""
        return None if self.log_radius is None else torch.exp(self.log_radius)

    @radius.setter
    def radius(self, value: Optional[Tensor]) -> None:
        self.log_radius = None if value is None else torch.log(torch.as_tensor(value))

    def _check_fitted(self) -> Tensor:
        """The calibrated ``log r̂``."""
        if self.log_radius is None:
            raise RuntimeError("SuperLevelSetRegion is not fitted; call fit() first")
        return self.log_radius

    def _check_y(self, y: Tensor) -> None:
        if y.dim() != 2 or y.shape[1] != self.dim:
            raise ValueError(f"y must have shape (n, {self.dim}), got {tuple(y.shape)}")

    def _score_batch(self, y: Tensor, ctx: Tensor) -> Tensor:
        z = self.flow.transform(y, _flow_context(self.flow, ctx))
        # Log-score log G - log q. No floor on G here (unlike in training):
        # G = 0 must give -inf, or the centre could fall outside a small region.
        log_g = torch.log(self.frontier.score(z, ctx))
        return log_g - self.quantile_net(ctx)[:, 1].to(y)

    @torch.no_grad()
    def _score(self, y: Tensor, context: Tensor, batch_size: int) -> Tensor:
        self._check_y(y)
        n = y.shape[0]
        ctx = _context_rows(context, n, self.frontier.context_dim, y)
        if n == 0:
            return y.new_empty(0)
        with self._eval():
            return torch.cat(
                [
                    self._score_batch(y[i : i + batch_size], ctx[i : i + batch_size])
                    for i in range(0, n, batch_size)
                ]
            )

    def fit(
        self, y_cal: Tensor, context_cal: Tensor, batch_size: int = 4096
    ) -> SuperLevelSetRegion:
        """Calibrates ``r̂`` on held-out data.

        Args:
            y_cal: calibration targets ``(n, d)``.
            context_cal: ``(n, c)`` or a shared row.
            batch_size: evaluation batch size.

        Returns:
            ``self``.
        """
        s = self._score(y_cal, context_cal, batch_size)  # log-scores, same order as G / q
        self.scores = torch.sort(s).values
        self.k = conformal_index(s.numel(), self.alpha, self.delta)
        self.log_radius = conformal_radius(s, self.alpha, self.delta)
        return self

    def score(self, y: Tensor, context: Tensor, batch_size: int = 4096) -> Tensor:
        """Normalized scores ``G / q`` of shape ``(B,)`` (``exp`` of the log-scores; may under- or overflow)."""
        return torch.exp(self._score(y, context, batch_size))

    def log_score(self, y: Tensor, context: Tensor, batch_size: int = 4096) -> Tensor:
        """Log-scores ``log G - log q`` of shape ``(B,)``."""
        return self._score(y, context, batch_size)

    def contains(self, y: Tensor, context: Tensor, batch_size: int = 4096) -> Tensor:
        """Boolean membership ``(B,)``: ``log G(x, y) - log q(x) <= log r̂``."""
        log_r = self._check_fitted()
        return self._score(y, context, batch_size) <= log_r.to(y)

    @torch.no_grad()
    def log_volume(self, context: Tensor) -> Tensor:
        """Exact log-volume of ``A(x)`` for each context row, shape ``(B,)``.

        ``frontier_log_volume(L(x), q(x) r̂, log|det J_f|)``; ``inf`` if the
        radius is infinite. A single shared context row gives one value.
        """
        r = self._check_fitted()
        with self._eval():  # read the weights in eval mode (spectral norm would update buffers)
            ref = self.frontier._ref()
            cd = self.frontier.context_dim
            ctx = _context_rows(context, _n_rows(context, cd), cd, ref)
            _, L = self.frontier.params(ctx)
            log_q = self.quantile_net(ctx)[:, 1].to(L) + r.to(L)
            return _log_volume(L, log_q, self.flow.log_abs_det())

    @torch.no_grad()
    def sample(self, n: int, context: Tensor) -> Tensor:
        """Draws ``n`` points uniformly from ``A(x)``.

        Uniform points ``w`` of the Euclidean ball of radius ``sqrt(q r̂)``
        are mapped to ``z = mu + L^{-1} w`` (uniform in the ellipsoid) and
        pushed through ``f^{-1}``; since the Jacobian is constant, the image is
        uniform in the region.

        Args:
            n: number of samples.
            context: ``(n, c)`` or a shared row (one context for all samples).

        Returns:
            ``(n, d)``.

        Raises:
            ValueError: if the radius is infinite.
        """
        r = self._check_fitted()
        if bool(r == math.inf):
            raise ValueError("the region is unbounded (infinite radius); cannot sample uniformly")
        d = self.dim
        with self._eval():  # read the weights in eval mode (spectral norm would update buffers)
            ref = self.flow._ref()
            ctx = _context_rows(context, n, self.frontier.context_dim, ref)
            mu, L = self.frontier.params(ctx)
            mu, L = mu.to(ref).expand(n, -1), L.to(ref).expand(n, -1, -1)
            log_q = self.quantile_net(ctx)[:, 1].to(ref) + r.to(ref)
            radius = torch.exp(0.5 * log_q)  # sqrt(q r̂) without forming q r̂
            u = sample_unit_sphere(n, (d,), 2.0, device=ref.device, dtype=ref.dtype)
            w = (radius * torch.rand(n, device=ref.device, dtype=ref.dtype) ** (1.0 / d)).unsqueeze(
                -1
            ) * u
            z = mu + torch.linalg.solve_triangular(L, w.unsqueeze(-1), upper=False).squeeze(-1)
            return self.flow.generate(z, _flow_context(self.flow, ctx))
