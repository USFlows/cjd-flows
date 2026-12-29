"""Minimal-volume one-class training (OneFlow) and post-hoc refit of the base.

OneFlow (Maziarka, Śmieja, Sendera, Struski, Tabor, Spurek, "OneFlow: One-class
flow for anomaly detection based on a minimal volume region", IEEE TPAMI 2022,
arXiv:2010.03002) does not maximise the likelihood. It trains the map ``f`` so
that the data-space region

    ``U = f^{-1}(B_p(c, R))``

has minimal volume while it contains a fraction ``1 - alpha`` of the training
data. ``R`` is the upper ``(1 - alpha)``-quantile of the latent norms
``r_i = ||f(x_i) - c||_p`` of a mini-batch, estimated with the smooth
Bernstein-polynomial estimator (:func:`bernstein_quantile`, Section III-C,
Eq. 3 of the paper), so that only points near the boundary of the region
receive a noticeable gradient (Remark 1).

Why the constant determinant matters (Observation 1, Section III-B): for a
flow whose Jacobian determinant does not depend on the input the volume of
``U`` is exact and closed-form,

    ``log vol(U) = log V_p + D log R - log|det J_f|``,

with ``V_p`` the volume of the unit Lp ball (the paper states it for the L2
ball and the origin; the change of variables holds for any norm ball and
centre). For flows with an input-dependent determinant the paper needs a
Monte Carlo estimate whose accuracy is "generally difficult to control"
(Eq. 2). Every :class:`~cjd_flows.core.Flow` built from library bijections
has a constant determinant, so :func:`minimal_volume_loss` is exact and costs
one scalar beyond the forward pass and an ``O(n log n)`` sort.

Pipeline::

    from cjd_flows.oneclass import fit_minimal_volume, refit_base
    from cjd_flows.conformal import ConformalRegion

    fit_minimal_volume(flow, x_train, x_val, alpha=0.05, epochs=50)
    region = ConformalRegion(flow, alpha=0.05).fit(x_cal)   # coverage guarantee
    region.contains(x_test); region.log_volume()            # exact volume
    refit_base(flow, x_heldout)   # optional: fit the base's norm law given f

The anomaly score is the latent norm (``scores.anomaly_scores(...,
kinds=("latent_norm",))`` or :meth:`ConformalRegion.score`); for such a
flow ``anomaly_scores`` computes only ``latent_norm`` by default and refuses
the base-dependent ``nll``, ``typicality``, ``hdr`` and ``hdr_tail`` scores unless
:func:`refit_base` was applied or ``allow_unfitted_likelihood=True``.

Likelihood: a flow trained this way still has a valid, normalised density,
and its ranking of points by latent norm is the trained one, but the absolute
log-likelihood values were never fitted (the base is not part of the loss).
:func:`fit_minimal_volume` therefore sets ``flow.objective =
"minimal_volume"``; :meth:`~cjd_flows.core.Flow.log_prob` then emits a
:class:`~cjd_flows.core.LikelihoodNotFittedWarning` once, and NLL reports
(:func:`cjd_flows.train.evaluate_nll`,
:func:`cjd_flows.radial.recalibration_report`) raise ``ValueError`` unless
:func:`refit_base` was applied or an explicit override is passed.

Pitfalls: data on a lower-dimensional manifold or heavily quantised data let
the minimal volume go to ``-inf`` (degenerate regions). Dequantise or add
noise (``fit(noise=NoiseAugmentation("gaussian", sigma))`` is passed
through), use early stopping on the validation loss, and keep ``fit``'s
non-finite guard (``max_nonfinite``).
"""

from __future__ import annotations

import contextlib
import functools
import math
import warnings
from dataclasses import dataclass
from typing import Any, Iterator, List, Optional, Union

import torch
from torch import Tensor, nn
from torch.optim.optimizer import register_optimizer_step_post_hook
from torch.utils.data import DataLoader

from cjd_flows.bijections.linear import GlobalScale
from cjd_flows.conformal import _base_center, _base_p
from cjd_flows.core import OBJECTIVE_MINIMAL_VOLUME, OBJECTIVE_MLE, REFIT_BASE_SUFFIX, Chain
from cjd_flows.radial.base import RadialBase
from cjd_flows.radial.geometry import log_unit_ball_volume, lp_norm
from cjd_flows.train import DataLike, TrainResult, fit

__all__ = [
    "bernstein_weights",
    "bernstein_quantile",
    "region_log_volume",
    "minimal_volume_loss",
    "fit_minimal_volume",
    "RefitBaseResult",
    "refit_base",
]


def _check_alpha(alpha: float) -> float:
    a = float(alpha)
    if not 0.0 < a < 1.0:  # also rejects nan
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return a


# ------------------------------------------------------------ Bernstein quantile
def bernstein_weights(
    n: int,
    alpha: float,
    dtype: torch.dtype = torch.float64,
    device: Optional[Union[str, torch.device]] = None,
) -> Tensor:
    """Weights of the Bernstein estimator of the upper ``(1 - alpha)``-quantile.

    ``w_k = C(n-1, k-1) alpha^(k-1) (1-alpha)^(n-k)`` for ``k = 1..n``, the
    ``Binomial(n - 1, alpha)`` pmf at ``k - 1`` (Maziarka et al., TPAMI 2022,
    Section III-C, Eq. 3). ``w_k`` multiplies the ``k``-th *largest* sample.
    Computed in float64 log space (``lgamma``, ``log1p``) and normalised with a
    softmax, so it neither underflows nor loses mass for large ``n``.

    Args:
        n: number of samples (``>= 1``).
        alpha: level in ``(0, 1)``.
        dtype: dtype of the returned weights (computed in float64).
        device: device of the returned weights.

    Returns:
        Tensor ``(n,)`` of non-negative weights that sum to one.
    """
    alpha = _check_alpha(alpha)
    n = int(n)
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    j = torch.arange(n, dtype=torch.float64, device=device)  # j = k - 1
    log_w = (
        math.lgamma(n)
        - torch.lgamma(j + 1.0)
        - torch.lgamma(n - j)
        + j * math.log(alpha)
        + (n - 1 - j) * math.log1p(-alpha)
    )
    return torch.softmax(log_w, dim=0).to(dtype)


def bernstein_quantile(r: Tensor, alpha: float, dim: int = -1) -> Tensor:
    """Smooth Bernstein-polynomial estimate of the upper ``(1 - alpha)``-quantile.

    ``R_alpha = sum_k C(n-1, k-1) alpha^(k-1) (1-alpha)^(n-k) r_(k)`` with
    ``r_(1) >= r_(2) >= ... >= r_(n)`` sorted in *descending* order
    (Maziarka et al., TPAMI 2022, Section III-C, Eq. 3; a Harrell-Davis-type
    estimator, cf. Cheng 1995, Leblanc 2012). Unlike the empirical quantile it
    is a continuous, piecewise-smooth function of the samples, and its
    gradient is spread over the order statistics near rank ``n * alpha`` from
    the top. Permutation invariant along ``dim``.

    The weights concentrate on ranks around ``1 + (n - 1) alpha`` with a
    standard deviation of about ``sqrt(n alpha (1 - alpha))`` ranks; for
    ``n * alpha < 1`` the estimate is dominated by the largest samples.

    Args:
        r: samples, floating point; the quantile is taken along ``dim``.
        alpha: level in ``(0, 1)``; the result estimates the
            ``(1 - alpha)``-quantile.
        dim: dimension of the samples.

    Returns:
        Tensor with ``dim`` removed, dtype of ``r``. Differentiable w.r.t. ``r``.
    """
    alpha = _check_alpha(alpha)
    r = torch.as_tensor(r)
    if not r.is_floating_point():
        raise ValueError("r must be a floating-point tensor")
    if r.dim() == 0:
        raise ValueError("r must have at least one dimension")
    r = r.movedim(dim, -1)
    n = r.shape[-1]
    if n == 0:
        raise ValueError("bernstein_quantile needs at least one sample")
    # accumulate at least in float32 (half precision under autocast)
    acc = torch.promote_types(r.dtype, torch.float32)
    srt = torch.sort(r.to(acc), dim=-1, descending=True).values
    w = bernstein_weights(n, alpha, dtype=acc, device=r.device)
    return (srt * w).sum(-1).to(r.dtype)


# ---------------------------------------------------------------- volume / loss
def region_log_volume(flow: Any, radius: Union[Tensor, float], p: Optional[float] = None) -> Tensor:
    """Exact log-volume of ``f^{-1}(B_p(c, radius))`` in data space.

    ``log V_p + D log radius - log|det J_f|`` with ``D`` the latent dimension
    (Maziarka et al., TPAMI 2022, Observation 1, Eq. 1: ``vol = V w r^D`` with
    ``w = det J_{f^{-1}} = 1 / det J_f`` constant). Exact because the flow's
    Jacobian determinant does not depend on the input or the context; the
    centre does not enter. Same value as
    :meth:`cjd_flows.conformal.ConformalRegion.log_volume` for the same radius.

    Args:
        flow: a :class:`~cjd_flows.core.Flow`.
        radius: latent radius ``>= 0`` (tensor or float; differentiable).
            ``0`` gives ``-inf``.
        p: norm exponent (default: the base's ``p``, else 2 for a standard
            normal base).

    Returns:
        0-dim tensor (or the shape of ``radius``), dtype of the flow.
    """
    p = _base_p(flow, p)
    ld = flow.log_abs_det()
    r = torch.as_tensor(radius).to(ld)
    if bool((r < 0).any()):
        raise ValueError("radius must be non-negative")
    d = math.prod(flow.latent_shape)
    return log_unit_ball_volume(d, p) + d * torch.log(r) - ld


def minimal_volume_loss(
    flow: Any,
    x: Tensor,
    context: Optional[Tensor] = None,
    *,
    alpha: float = 0.05,
    p: Optional[float] = None,
    center: Optional[Tensor] = None,
) -> Tensor:
    """OneFlow loss: log-volume of the ``(1 - alpha)`` region, per dimension.

    ``(log V_p + D log R_alpha - log|det J_f|) / D`` with ``R_alpha`` the
    :func:`bernstein_quantile` of ``||f(x) - c||_p`` over the batch
    (Maziarka et al., TPAMI 2022, Section III-C: ``cost = log vol(B(0,1)) +
    log w + D log R_alpha``). Divided by ``D`` like ``fit(normalize_loss=True)``
    so that gradient clipping does not depend on the dimension. With centre
    ``c = 0`` the loss is invariant to a scale of the final latent,
    ``z -> s z`` (``D log s`` cancels), so a final
    :class:`~cjd_flows.bijections.GlobalScale` receives no gradient beyond
    rounding; with ``c != 0``, or for a scale followed by further layers,
    there is no such invariance. The base distribution does not enter at all.

    With a context, ``f`` is the context-conditional map; because
    ``log|det J_f|`` does not depend on the context, every conditional region
    ``f^{-1}(B; context)`` with the pooled radius has the same volume.

    Usable as ``fit(flow, data, loss_fn=functools.partial(minimal_volume_loss,
    alpha=...))``; :func:`fit_minimal_volume` does this.

    Args:
        flow: a :class:`~cjd_flows.core.Flow`.
        x: batch ``(n, *event_shape)``; the quantile is over this batch.
        context: optional context of a conditional flow.
        alpha: target fraction of points outside the region, in ``(0, 1)``.
        p: norm exponent (default: the base's ``p``; required for bases
            without one other than :class:`~cjd_flows.core.StandardNormal`).
        center: latent centre (default: the base's ``loc``, detached, else 0;
            required for multi-centre bases).

    Returns:
        0-dim tensor.
    """
    alpha = _check_alpha(alpha)
    p = _base_p(flow, p)
    z = flow.transform(x, context)
    c = _base_center(flow, center, z)
    r = lp_norm(z - c, p, len(flow.latent_shape))
    radius = bernstein_quantile(r, alpha)
    return region_log_volume(flow, radius, p) / math.prod(flow.latent_shape)


def _num_points(data: Any) -> Optional[int]:
    """Number of samples per epoch of a tensor, dataset or DataLoader, or ``None`` if unknown.

    For a DataLoader this is the length of its sampler (a sampler may draw
    fewer or more points than the dataset holds, e.g.
    ``RandomSampler(ds, num_samples=m)``), falling back to the dataset length
    only if the sampler has no length.
    """
    try:
        if isinstance(data, Tensor):
            return int(data.shape[0])
        if isinstance(data, DataLoader):
            try:
                return len(data.sampler)  # type: ignore[arg-type]
            except TypeError:  # e.g. the infinite sampler of an IterableDataset
                return len(data.dataset)  # type: ignore[arg-type]
        return len(data)
    except TypeError:
        return None


def _train_batch_sizes(data: Any, batch_size: int, drop_last: bool) -> List[int]:
    """Distinct sizes of the training batches ``fit`` forms per epoch (best effort)."""
    if isinstance(data, DataLoader):
        if data.batch_size is None:  # custom batch_sampler: sizes unknown
            return []
        batch_size, drop_last = int(data.batch_size), bool(data.drop_last)
    n = _num_points(data)
    if n is None:
        return [batch_size]
    full, rest = divmod(n, batch_size)
    sizes = [batch_size] if full else []
    if rest and not drop_last:
        sizes.append(rest)
    return sizes


def _flat_bijections(b: Any) -> List[Any]:
    """The bijections of nested :class:`~cjd_flows.core.Chain` s in forward order."""
    if isinstance(b, Chain):
        return [leaf for child in b.bijections for leaf in _flat_bijections(child)]
    return [b]


def _invariant_global_scales(flow: Any, center: Tensor) -> List[GlobalScale]:
    """``GlobalScale`` layers to which :func:`minimal_volume_loss` is exactly invariant.

    Scaling the latent by ``s`` leaves the loss unchanged only if the scale
    acts on the final latent, ``z = s * g(x)``, and the centre is zero:
    then ``||s g(x)||_p = s ||g(x)||_p`` and ``D log s`` cancels against the
    log-determinant. A scale followed by other (nonlinear or affine) layers,
    or a nonzero centre (``||s g(x) - c||`` is not proportional to ``s``),
    breaks the invariance, so those scales are genuine optimisation
    directions. Returns the trailing run of ``GlobalScale`` layers of the
    chain if the centre is zero, else nothing.
    """
    if bool((center != 0).any()):
        return []
    out: List[GlobalScale] = []
    for b in reversed(_flat_bijections(getattr(flow, "bijection", None))):
        if not isinstance(b, GlobalScale):
            break
        out.append(b)
    return out


#: Instance attributes holding a flow's objective label and its warning state
#: (``Flow`` stores ``_objective``; other modules a plain ``objective``).
_OBJECTIVE_STATE = ("_objective", "objective", "_likelihood_warned_for")


def fit_minimal_volume(
    flow: Any,
    train_data: DataLike,
    val_data: Optional[DataLike] = None,
    *,
    alpha: float = 0.05,
    p: Optional[float] = None,
    center: Optional[Tensor] = None,
    batch_size: int = 1000,
    lr: float = 1e-3,
    freeze_global_scale: bool = True,
    **fit_kwargs: Any,
) -> TrainResult:
    """Trains ``flow`` with the OneFlow minimal-volume objective.

    A thin wrapper around :func:`cjd_flows.train.fit` with
    ``loss_fn=minimal_volume_loss`` (Maziarka et al., TPAMI 2022); all other
    keyword arguments (``epochs``, ``ema_decay``, ``early_stopping_patience``,
    ``noise``, ``grad_clip``, ...) are passed through. Validation reports the
    same loss on batches of ``val_batch_size``. Defaults follow the paper
    (batch size 1000, learning rate ``1e-3``, ``alpha = 0.05``).

    Sets ``flow.objective = "minimal_volume"`` (before training starts, so an
    interrupted run is labelled too): the likelihood of the result is valid
    but not fitted, see the module docstring and :func:`refit_base`. If no
    optimizer step reaches the weights -- ``fit`` raises before the first
    successful step (e.g. an unknown keyword argument, ``drop_last`` leaving
    no complete batch, data of the wrong dimension), or returns with
    ``TrainResult.restored_steps == 0`` (``max_steps=0``, every step
    rejected as non-finite, a best validation state before the first step)
    -- the previous objective is restored. In that case no update by the
    minimal-volume loss was applied, but a pending data-dependent
    initialisation (ActNorm/``Shift`` layers of a flow that was never
    trained) may have run; it does not depend on the objective.

    If ``freeze_global_scale`` (default), the parameters of the
    :class:`~cjd_flows.bijections.GlobalScale` layers to which the loss is
    exactly invariant are frozen during training: those at the end of the
    chain (acting on the final latent, as in :class:`~cjd_flows.USFlow`),
    and only if the centre is zero. Their gradient is rounding noise, which
    Adam would turn into a random walk of the latent scale. Scales followed
    by other layers, and all scales if the centre is nonzero
    (``||s z - c||`` is not proportional to ``s``), are trained normally.
    The base distribution does not enter the loss and is not changed.

    Follow with :class:`~cjd_flows.conformal.ConformalRegion` on held-out data
    for a region with a coverage guarantee and exact volume. If ``p`` or
    ``center`` is passed, score with the same geometry:
    ``ConformalRegion(flow, alpha, p=p, center=center)`` and
    ``scores.anomaly_scores(flow, x, kinds=("latent_norm",), p=p,
    center=center)`` (:func:`~cjd_flows.scores.one_class_protocol` takes
    them from ``fit_kwargs``).

    Args:
        flow: a :class:`~cjd_flows.core.Flow` with a radial base, or any base
            together with explicit ``p`` and ``center``.
        train_data: training data, see :func:`~cjd_flows.train.fit`.
        val_data: optional validation data (for early stopping / ``restore``).
        alpha: target fraction of training points outside the region.
        p: norm exponent, see :func:`minimal_volume_loss`.
        center: latent centre, see :func:`minimal_volume_loss`.
        batch_size: batch size; the quantile is estimated per batch, so
            ``batch_size * alpha`` should be well above 1. Unless
            ``drop_last`` is passed, the incomplete last batch of each epoch
            is dropped (``fit(drop_last=True)``) when the data has at least
            ``batch_size`` points, so that no step is taken on a few points.
            A warning is emitted if some training batch has
            ``n * alpha < 1``.
        lr: learning rate.
        freeze_global_scale: freeze the ``GlobalScale`` parameters to which
            the loss is invariant (see above) during training.
        **fit_kwargs: passed to :func:`~cjd_flows.train.fit` (not
            ``loss_fn``).

    Returns:
        The :class:`~cjd_flows.train.TrainResult` with ``objective ==
        "minimal_volume"``; losses are values of :func:`minimal_volume_loss`.
    """
    alpha = _check_alpha(alpha)
    if "loss_fn" in fit_kwargs:
        raise TypeError("fit_minimal_volume sets loss_fn itself")
    p = _base_p(flow, p)
    c0 = _base_center(flow, center, flow._ref())  # fails early for bases without a canonical centre
    if "drop_last" not in fit_kwargs and not isinstance(train_data, DataLoader):
        n_train = _num_points(train_data)
        fit_kwargs["drop_last"] = n_train is not None and n_train >= batch_size
    sizes = _train_batch_sizes(train_data, batch_size, bool(fit_kwargs.get("drop_last", False)))
    small = [m for m in sizes if m * alpha < 1.0]
    if small:
        warnings.warn(
            f"a training batch of {min(small)} points has n * alpha = {min(small) * alpha:.3g} < 1: the quantile "
            "estimate of such a batch is dominated by its largest radii (outliers); use a larger batch_size "
            "(an incomplete last batch is dropped by default when the data has at least batch_size points)",
            stacklevel=2,
        )
    loss = functools.partial(minimal_volume_loss, alpha=alpha, p=p, center=center)
    frozen = []
    if freeze_global_scale:
        frozen = [q for m in _invariant_global_scales(flow, c0) for q in m.parameters() if q.requires_grad]
    # Successful optimizer steps on this flow's parameters (a skipped non-finite step, or one
    # skipped by a GradScaler, does not call ``step`` and is not counted).
    own = {id(q) for q in flow.parameters()}
    stepped = 0

    def count_step(opt: torch.optim.Optimizer, args: Any, kwargs: Any) -> None:
        nonlocal stepped
        if any(id(q) in own for g in opt.param_groups for q in g["params"]):
            stepped += 1

    saved = {k: flow.__dict__[k] for k in _OBJECTIVE_STATE if k in flow.__dict__}

    def restore_label() -> None:
        for k in _OBJECTIVE_STATE:
            flow.__dict__.pop(k, None)
        flow.__dict__.update(saved)

    flow.objective = OBJECTIVE_MINIMAL_VOLUME
    for q in frozen:
        q.requires_grad_(False)
    handle = register_optimizer_step_post_hook(count_step)
    try:
        res = fit(flow, train_data, val_data, batch_size=batch_size, lr=lr, loss_fn=loss, **fit_kwargs)
    except BaseException:
        if stepped == 0:  # no update reached the weights: keep their previous label
            restore_label()
        raise
    finally:
        handle.remove()
        for q in frozen:
            q.requires_grad_(True)
    if res.restored_steps == 0:  # max_steps=0, every step non-finite, or the best state precedes all steps
        restore_label()
    res.objective = OBJECTIVE_MINIMAL_VOLUME
    return res


# ------------------------------------------------------------------ refit_base
@dataclass(frozen=True)
class RefitBaseResult:
    """Outcome of :func:`refit_base`.

    Attributes:
        nll_before, nll_after: mean negative log-likelihood (nats per sample)
            of the flow on the refit data before and after the refit.
            If ``nll_before`` is finite or ``+inf`` (base density 0 at some
            latent), ``nll_after <= nll_before`` (the best evaluated state is
            kept, the initial one included; a non-finite initial state is
            never kept). If ``nll_before`` is ``nan`` or ``-inf`` (a density
            that diverges at a latent), ``nll_after`` is the best *finite*
            NLL, the comparison does not hold and :func:`refit_base` emits a
            ``RuntimeWarning``. ``nll_after`` is always finite.
        n: number of points.
        objective: the flow's objective afterwards.
    """

    nll_before: float
    nll_after: float
    n: int
    objective: str


@contextlib.contextmanager
def _eval_mode(module: nn.Module) -> Iterator[None]:
    """Eval mode for the whole tree, restoring every submodule's own flag afterwards."""
    modes = [(m, m.training) for m in module.modules()]
    module.eval()
    try:
        yield
    finally:
        for m, mode in modes:
            m.training = mode


def _context_rows(flow: Any, context: Optional[Tensor], n: int) -> Optional[Tensor]:
    """Context as ``(1, c)`` (shared) or ``(n, c)`` rows, following ``Flow._context``."""
    if context is None:
        return None
    c = torch.as_tensor(context)
    if c.dim() == 1:
        c = c.unsqueeze(-1) if int(getattr(flow, "context_dim", 0) or 0) == 1 else c.unsqueeze(0)
    if c.dim() != 2 or c.shape[0] not in (1, n):
        raise ValueError(f"context must have shape (c,), (1, c) or ({n}, c), got {tuple(context.shape)}")
    return c


@torch.no_grad()
def _latents(flow: Any, x: Tensor, context: Optional[Tensor], batch_size: int) -> Tensor:
    """Latents ``f(x)`` on the flow's device and dtype; inputs are moved one batch at a time."""
    n = x.shape[0]
    ctx = _context_rows(flow, context, n)
    ref = flow._ref()
    out = []
    with _eval_mode(flow):
        for i in range(0, n, batch_size):
            xb = x[i : i + batch_size].to(device=ref.device, dtype=ref.dtype)
            cb = None if ctx is None else (ctx if ctx.shape[0] == 1 else ctx[i : i + batch_size])
            if cb is not None:
                cb = cb.to(device=ref.device, dtype=ref.dtype)
            out.append(flow.transform(xb, cb))
    return torch.cat(out)


def refit_base(
    flow: Any,
    x: Tensor,
    context: Optional[Tensor] = None,
    *,
    refit_center: bool = False,
    steps: int = 500,
    lr: float = 1e-2,
    batch_size: int = 4096,
    eval_every: int = 25,
) -> RefitBaseResult:
    """Fits the base's norm distribution (and optionally its centre) by maximum likelihood, ``f`` frozen.

    Meant for flows trained with :func:`fit_minimal_volume`, whose base never
    entered the loss. The latents ``z = f(x)`` are computed once (eval mode,
    no gradients; ``f`` is not changed), then the learnable parameters of
    ``flow.base.norm`` (and ``flow.base.loc`` if ``refit_center``) are fitted
    with Adam to maximise the mean ``log p_Z(z)``. The full-data NLL is
    evaluated every ``eval_every`` steps and the best state with a finite NLL,
    the initial one included, is kept, so a finite NLL on ``x`` never gets
    worse. A non-finite initial NLL is always replaced by the best finite
    state; for ``+inf`` (density 0 at some latent) that is an improvement,
    for ``nan`` or ``-inf`` (the norm density diverges at some latent, e.g.
    at ``r = 0``) a ``RuntimeWarning`` says so. Use **held-out**
    data (not the OneFlow training data), so that the reported NLL is not
    optimistically biased.

    Afterwards ``flow.objective`` is ``"<objective>+refit_base"`` (e.g.
    ``"minimal_volume+refit_base"``; unchanged for ``"mle"`` flows): the
    :class:`~cjd_flows.core.LikelihoodNotFittedWarning` is no longer emitted
    and NLL reports are allowed, labelled with that objective.

    Limits of the refit:

    * It gives the best likelihood *given* ``f`` within the radial family.
      With a fixed centre it cannot change the ordering of points by
      ``||f(x) - c||_p`` (points with equal latent norm keep equal
      ``log_prob``); with ``refit_center=True`` it only re-centres within the
      radial family.
    * The misalignment between data density and latent norm that the OneFlow
      objective leaves stays: only the boundary of the ``(1 - alpha)`` region
      is trained, its interior is unconstrained.
    * Maximum likelihood on a US flow trains ``f`` itself so that the density
      aligns with the latent norm (the regularised Deep SVDD view of Abu Zaid
      et al., arXiv:2510.09452). The gap between the refitted OneFlow NLL and
      the MLE NLL on held-out data measures the cost of that misalignment.

    Args:
        flow: a :class:`~cjd_flows.core.Flow` with a
            :class:`~cjd_flows.radial.RadialBase` whose norm distribution has
            learnable parameters.
        x: data ``(N, *event_shape)``, preferably held out.
        context: optional context, ``(c,)``, ``(1, c)`` or ``(N, c)``.
        refit_center: also fit the centre ``loc`` (also if it is a buffer).
        steps: Adam steps (``>= 1``).
        lr: Adam learning rate.
        batch_size: mini-batch size of the latents per step (full batch if
            ``N <= batch_size``) and of the forward pass.
        eval_every: evaluate the full-data NLL every this many steps.

    Returns:
        A :class:`RefitBaseResult`.

    Raises:
        ValueError: if the base is not a ``RadialBase`` or has no learnable
            norm parameters, or for invalid arguments; also if no evaluated
            state (the initial one included) has a finite full-data NLL, in
            which case the base and the objective are left unchanged.
    """
    base = getattr(flow, "base", None)
    hint = (
        "build the flow with a RadialBase whose norm distribution is learnable, e.g. "
        "RadialBase(event_shape, p) (learnable GeneralizedGamma) or USFlow(..., base='gg')"
    )
    if not isinstance(base, RadialBase):
        raise ValueError(f"refit_base needs a RadialBase with learnable radial parameters, got "
                         f"{type(base).__name__}; {hint}")
    params = [q for q in base.norm.parameters() if q.requires_grad]
    if not params:
        raise ValueError(f"the base's norm distribution {type(base.norm).__name__} has no learnable parameters; {hint}")
    if int(steps) != steps or steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps}")
    if not (math.isfinite(lr) and lr > 0):
        raise ValueError(f"lr must be positive and finite, got {lr}")
    if int(batch_size) != batch_size or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size}")
    if int(eval_every) != eval_every or eval_every < 1:
        raise ValueError(f"eval_every must be a positive integer, got {eval_every}")
    n = x.shape[0]
    if n == 0:
        raise ValueError("refit_base needs at least one data point")

    ref = base.loc
    z = _latents(flow, x, context, int(batch_size)).to(device=ref.device, dtype=ref.dtype)
    if not bool(torch.isfinite(z).all()):
        raise ValueError("the latents of x are not all finite")
    with torch.no_grad():
        log_det = float(flow.log_abs_det().double())
    ndim = len(base.event_shape)
    loc = base.loc.detach().clone().requires_grad_(bool(refit_center))

    def log_p(zb: Tensor) -> Tensor:
        return base.norm.log_profile(lp_norm(zb - loc, base.p, ndim))

    @torch.no_grad()
    def mean_nll() -> float:
        total = 0.0
        for i in range(0, n, int(batch_size)):
            total += float(log_p(z[i : i + int(batch_size)]).double().sum())
        return -total / n - log_det

    def snapshot():
        return {k: v.detach().clone() for k, v in base.norm.state_dict().items()}, loc.detach().clone()

    before = mean_nll()
    best = before if math.isfinite(before) else math.inf
    best_state = snapshot()
    opt = torch.optim.Adam(params + ([loc] if refit_center else []), lr=lr)
    for step in range(1, int(steps) + 1):
        zb = z if n <= batch_size else z[torch.randint(0, n, (int(batch_size),), device=z.device)]
        opt.zero_grad(set_to_none=True)
        loss = -log_p(zb).mean()
        if bool(torch.isfinite(loss)):
            loss.backward()
            opt.step()
        if step % eval_every == 0 or step == steps:
            v = mean_nll()
            if math.isfinite(v) and v < best:  # a non-finite NLL (inf, -inf, nan) is never a candidate
                best, best_state = v, snapshot()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        base.norm.load_state_dict(best_state[0])  # also refreshes derived state via load hooks
        base.loc.copy_(best_state[1])
    if not math.isfinite(best):
        # no evaluated state, the initial one included, has a finite likelihood: the base is left
        # as it was and the flow is not labelled as refitted
        raise ValueError(
            f"refit_base found no base state with a finite NLL on x (initial NLL {before}); the base's log-profile "
            "is not finite at these latents (e.g. overflow of the norm distribution). The base is unchanged and "
            "the flow is not marked as refitted; check the data scale or use float64"
        )
    objective = str(getattr(flow, "objective", OBJECTIVE_MLE))
    if objective != OBJECTIVE_MLE and not objective.endswith(REFIT_BASE_SUFFIX):
        flow.objective = objective + REFIT_BASE_SUFFIX
    # Warn only where nll_after <= nll_before fails: nan, or -inf (density diverging at a latent).
    # For +inf (density 0 at a latent) any finite best is smaller, so the comparison holds.
    # Emitted after labelling, so that -W error leaves the flow in a consistent state.
    if math.isnan(before) or before == -math.inf:
        warnings.warn(
            f"refit_base: the initial NLL on x is {before} (nan, or -inf because the base density diverges at "
            f"some latent), so it was replaced by the best finite state with NLL {best}. nll_after <= nll_before "
            "does not hold for this result",
            RuntimeWarning,
            stacklevel=2,
        )
    return RefitBaseResult(
        nll_before=before,
        nll_after=best,
        n=int(n),
        objective=str(getattr(flow, "objective", OBJECTIVE_MLE)),
    )
