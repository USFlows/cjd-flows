"""Shift-only (volume-preserving) autoregressive layers.

* :class:`ShiftAutoregressive` -- ``z_i = x_i + mu_i(x_<i)`` with a
  :class:`~cjd_flows.conditioners.MADE` (vectors).
* :class:`MaskedConvAutoregressive` -- *experimental* spatial version with
  PixelCNN-style causal convolutions (images / sequences / volumes).
* :class:`TransformerAutoregressive` -- token-autoregressive layer with a
  causal transformer (volume-preserving variant of TarFlow), inverse with a
  key/value cache or by parallel (Jacobi / Gauss-Seidel-Jacobi) fixed-point
  iteration.
* :func:`transformer_inverse` -- context manager that selects the inverse
  method of every :class:`TransformerAutoregressive` layer, e.g. for
  :meth:`cjd_flows.Flow.sample`.

The normalizing direction (``forward``) is a single parallel pass; the
generative direction (``inverse``) is sequential. The Jacobian is unit lower
triangular (in the autoregressive order), hence ``log|det J| = 0``.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import numbers
import warnings
from typing import Iterator, Optional, Sequence, Tuple, Union

import torch
import torch.utils.checkpoint
from torch import Tensor, nn
from torch.autograd import forward_ad

from cjd_flows.bijections.linear import _validate_log_bound
from cjd_flows.conditioners import MADE, _JetBlock, _prepare_context, _TokenMLP, make_activation
from cjd_flows.core import ShapeLike, VolumePreserving, as_shape

__all__ = [
    "ShiftAutoregressive",
    "MaskedConvAutoregressive",
    "TransformerAutoregressive",
    "transformer_inverse",
    "causal_kernel_mask",
]


class ShiftAutoregressive(VolumePreserving):
    """Additive autoregressive layer ``z_i = x_i + mu_i(x_{<i}, context)``.

    ``forward`` (data -> latent) costs one MADE pass. ``inverse`` solves the
    triangular system by the fixed-point iteration ``x <- z - mu(x)``, which is
    exact after ``D`` passes (after pass ``k`` the first ``k`` dimensions of
    the autoregressive order are exact).

    Args:
        features: number of dimensions ``D``.
        made: a :class:`MADE` with ``features == D`` and ``out_multiplier == 1``.
            Defaults to ``MADE(features)``.

    ``piecewise_affine`` follows the MADE.
    """

    def __init__(self, features: int, made: Optional[MADE] = None):
        super().__init__()
        if made is None:
            made = MADE(features)
        if made.features != features or made.out_multiplier != 1:
            raise ValueError("made must have features == features and out_multiplier == 1")
        self.features = int(features)
        self.made = made
        self.piecewise_affine = bool(made.piecewise_affine)

    def forward(self, x: Tensor, context: Optional[Tensor] = None) -> Tensor:
        return x + self.made(x, context)

    def inverse(self, z: Tensor, context: Optional[Tensor] = None) -> Tensor:
        x = z
        # mu of the first dimension in the order is constant -> D passes suffice
        for _ in range(self.features):
            x = z - self.made(x, context)
        return x


def causal_kernel_mask(kernel_size: int, ndim: int, include_center: bool) -> Tensor:
    """Raster-order causal mask for an ``ndim``-D kernel (PixelCNN type A/B).

    Kernel offsets that precede the centre in row-major (raster) order are 1;
    the centre itself is 1 iff ``include_center`` (type B).
    """
    K = kernel_size**ndim
    center = K // 2
    m = torch.arange(K) < center
    if include_center:
        m[center] = True
    return m.reshape((kernel_size,) * ndim).to(torch.get_default_dtype())


class _MaskedConv(nn.Module):
    def __init__(self, conv: nn.modules.conv._ConvNd, mask: Tensor):
        super().__init__()
        self.conv = conv
        self.register_buffer("mask", mask)

    def forward(self, x: Tensor) -> Tensor:
        c = self.conv
        return c._conv_forward(x, c.weight * self.mask, c.bias)


_CONV = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}


class MaskedConvAutoregressive(VolumePreserving):
    """**Experimental.** Spatial autoregressive shift layer with causal convolutions.

    ``z[:, :, p] = x[:, :, p] + mu(x[:, :, <p])[:, :, p]`` where ``<p`` are the
    positions preceding ``p`` in raster order (all channels). The shift
    network is a PixelCNN-style stack: a type-A masked convolution (excludes
    the centre), type-B masked hidden convolutions with residual connections,
    and a zero-initialized type-B output convolution. Channels at the same
    position do not condition on each other.

    ``forward`` is one parallel pass; ``inverse`` needs ``prod(spatial)``
    sequential passes (raster scan) and is therefore slow for large inputs.

    Args:
        event_shape: ``(C, *spatial)`` with 1-3 spatial dims.
        hidden: hidden channel widths.
        kernel_size: odd kernel size.
        activation: activation name or module.
        context_dim: context size (added to the first hidden layer through an
            unmasked linear map, broadcast over space).
    """

    def __init__(
        self,
        event_shape: ShapeLike,
        hidden: Sequence[int] = (64, 64),
        kernel_size: int = 3,
        activation: Union[str, nn.Module] = "relu",
        context_dim: int = 0,
    ):
        super().__init__()
        self.event_shape = as_shape(event_shape)
        C, *spatial = self.event_shape
        nd = len(spatial)
        if nd not in _CONV:
            raise ValueError("event_shape must be (C, *spatial) with 1-3 spatial dims")
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        hidden = tuple(int(h) for h in hidden)
        self.spatial_ndim = nd
        self.context_dim = int(context_dim)
        Conv = _CONV[nd]
        pad = kernel_size // 2
        mask_a = causal_kernel_mask(kernel_size, nd, include_center=False)
        mask_b = causal_kernel_mask(kernel_size, nd, include_center=True)
        self.act, _, pa = make_activation(activation)
        self.piecewise_affine = bool(pa)

        self.inp = _MaskedConv(Conv(C, hidden[0], kernel_size, padding=pad), mask_a)
        # context enters through an unmasked 1x1 path (no spatial information)
        self.ctx = nn.Linear(self.context_dim, hidden[0], bias=False) if self.context_dim > 0 else None
        self.blocks = nn.ModuleList(
            _MaskedConv(Conv(hidden[i - 1], hidden[i], kernel_size, padding=pad), mask_b) for i in range(1, len(hidden))
        )
        self.projs = nn.ModuleList(
            Conv(hidden[i - 1], hidden[i], 1, bias=False) if hidden[i - 1] != hidden[i] else nn.Identity()
            for i in range(1, len(hidden))
        )
        out = Conv(hidden[-1], C, kernel_size, padding=pad)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        self.out = _MaskedConv(out, mask_b)

    @property
    def num_positions(self) -> int:
        return math.prod(self.event_shape[1:])

    def shift(self, x: Tensor, context: Optional[Tensor] = None) -> Tensor:
        """The autoregressive shift ``mu(x)``."""
        h = self.inp(x)
        ctx = _prepare_context(context, self.context_dim, x.shape[0], x)
        if ctx is not None:
            h = h + self.ctx(ctx).reshape(x.shape[0], -1, *([1] * self.spatial_ndim))
        for blk, proj in zip(self.blocks, self.projs):
            h = proj(h) + blk(self.act(h))
        return self.out(self.act(h))

    def forward(self, x: Tensor, context: Optional[Tensor] = None) -> Tensor:
        return x + self.shift(x, context)

    def inverse(self, z: Tensor, context: Optional[Tensor] = None) -> Tensor:
        x = z
        for _ in range(self.num_positions):
            x = z - self.shift(x, context)
        return x


# --------------------------------------------------------------------------- transformer
_INVERSE_METHODS = ("sequential", "jacobi", "gauss_seidel")
#: Default number of Gauss-Seidel segments (Liu and Qin 2025 split tough blocks into 8 equal modules).
_DEFAULT_GS_SEGMENTS = 8

_InverseSettings = Tuple[str, Optional[float], Optional[int], Optional[int]]

_INVERSE_SETTINGS: contextvars.ContextVar[Optional[_InverseSettings]] = contextvars.ContextVar(
    "cjd_flows_transformer_inverse", default=None
)


def _positive_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer or None, got {value!r}")
    return int(value)


def _validate_inverse_settings(
    method: str, tol: Optional[float], max_iter: Optional[int], block_size: Optional[int]
) -> _InverseSettings:
    """Checks an inverse configuration of :class:`TransformerAutoregressive` (see its ``inverse``)."""
    if method not in _INVERSE_METHODS:
        raise ValueError(f"method must be one of {_INVERSE_METHODS}, got {method!r}")
    if method == "sequential" and (tol is not None or max_iter is not None or block_size is not None):
        raise ValueError("tol, max_iter and block_size apply only to method='jacobi' or 'gauss_seidel'")
    if method == "jacobi" and block_size is not None:
        raise ValueError("block_size applies only to method='gauss_seidel' (jacobi is one block of all tokens)")
    if tol is not None:
        if isinstance(tol, bool) or not isinstance(tol, numbers.Real):
            raise ValueError(f"tol must be a float in [0, 1) or None, got {tol!r}")
        tol = float(tol)
        if not (0.0 <= tol < 1.0):  # also rejects nan and inf
            raise ValueError(f"tol must lie in [0, 1), got {tol!r}")
    if max_iter is not None:
        max_iter = _positive_int("max_iter", max_iter)
    if block_size is not None:
        block_size = _positive_int("block_size", block_size)
    return method, tol, max_iter, block_size


def _default_tol(dtype: torch.dtype) -> float:
    """Default convergence tolerance: ``16 eps`` (float32/64), ``2 eps`` (float16/bfloat16)."""
    eps = torch.finfo(dtype).eps
    return (16.0 if eps < 1e-6 else 2.0) * eps


def _tracing_or_exporting() -> bool:
    """``True`` under ``torch.jit.trace``/``script``, ONNX export or ``torch.export``.

    The parallel inverse methods stop on data-dependent conditions, which a
    trace would freeze at the example input's iteration count.
    """
    if torch.jit.is_tracing() or torch.jit.is_scripting() or torch.onnx.is_in_onnx_export():
        return True
    is_exporting = getattr(getattr(torch, "compiler", None), "is_exporting", None)
    return bool(is_exporting()) if is_exporting is not None else False


def _derivatives_tracked(tensors: Sequence[Tensor]) -> bool:
    """``True`` if a derivative may be taken through a computation on ``tensors``.

    Covers reverse mode (grad enabled and a tensor requires grad), forward-mode
    dual tensors of :mod:`torch.autograd.forward_ad` (also under
    ``torch.no_grad()``) and every active :mod:`torch.func` transform
    (``jvp``, ``jacfwd``, ``grad``, ``vjp``, ``vmap``, ...), whose tangents
    do not set ``requires_grad``. Conservative: any active ``torch.func``
    transform counts, since its wrapped tensors may carry tangents.
    """
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return True
    functorch = getattr(torch._C, "_functorch", None)
    peek = getattr(functorch, "peek_interpreter_stack", None)
    if peek is not None and peek() is not None:
        return True
    return any(forward_ad.unpack_dual(t).tangent is not None for t in tensors)


@contextlib.contextmanager
def transformer_inverse(
    method: str = "jacobi",
    *,
    tol: Optional[float] = None,
    max_iter: Optional[int] = None,
    block_size: Optional[int] = None,
) -> Iterator[None]:
    """Selects the inverse method of every :class:`TransformerAutoregressive` layer in this context.

    The flow-level switch for parallel sampling: ``Chain``, ``Flow.sample``,
    ``Flow.rsample`` and ``Flow.generate`` call ``inverse(z, context)``
    without extra arguments, so the layers read the method from this context
    (a :mod:`contextvars` variable, thread- and task-local)::

        with transformer_inverse("gauss_seidel", block_size=16):
            x = flow.sample(64)

    Keywords passed to :meth:`TransformerAutoregressive.inverse` directly take
    precedence: an explicit ``method`` replaces the whole context setting,
    explicit ``tol`` / ``max_iter`` / ``block_size`` replace single fields.
    Contexts nest; the innermost wins. Other layers are not affected.

    Args:
        method: ``"sequential"``, ``"jacobi"`` or ``"gauss_seidel"``.
        tol: convergence tolerance (see :meth:`TransformerAutoregressive.inverse`).
        max_iter: maximum number of iterations per block.
        block_size: tokens per Gauss-Seidel block (``"gauss_seidel"`` only).

    Raises:
        ValueError: for an unknown method or invalid ``tol`` / ``max_iter`` /
            ``block_size`` (checked on entry).
    """
    token = _INVERSE_SETTINGS.set(_validate_inverse_settings(method, tol, max_iter, block_size))
    try:
        yield
    finally:
        _INVERSE_SETTINGS.reset(token)


class TransformerAutoregressive(VolumePreserving):
    """Token-autoregressive layer with a causal transformer.

    For a sequence of ``N`` tokens with ``D`` features each (event shape
    ``(N, D)``, e.g. the output of :class:`~cjd_flows.bijections.Patchify`)::

        z_t = x_t + mu_t(x_<t, context)                         (scale=False)
        z_t = x_t * exp(s_t(x_<t, context)) + mu_t(x_<t, context)  (scale=True)

    where ``s_t`` is bounded by ``clamp * tanh(. / clamp)`` and centred over the
    ``D`` features of each token, so ``sum_d s_{t,d} = 0``. The Jacobian is
    block lower triangular with diagonal blocks ``I`` (or ``diag(exp(s_t))``),
    hence ``log|det J| = 0`` in both cases. With ``scale=True`` this is the
    GIN-style (volume-preserving) counterpart of TarFlow (Zhai et al. 2024),
    whose per-token scales change the volume.

    The shift network is a pre-LN transformer with causal attention, QK-norm
    and adaLN-zero context modulation (the blocks of
    :class:`~cjd_flows.conditioners.JetConditioner`). Its inputs are a learned
    start token followed by ``x_0, ..., x_{N-2}``, so output ``t`` only sees
    ``x_<t``. The output head is zero-initialized (identity at init).

    ``forward`` (data -> latent) is one parallel pass. ``inverse`` decodes the
    tokens one by one and reuses the attention keys/values of earlier tokens,
    so it costs about one parallel pass of compute spread over ``N``
    sequential steps. Without autograd (``torch.no_grad``, ``inference_mode``,
    ONNX export) the keys/values go into preallocated buffers and every step
    has fixed shapes; with autograd (e.g. ``rsample``) the cache grows by
    concatenation so that gradients flow through the inverse.

    Parallel inverse (``inverse(z, method="jacobi" | "gauss_seidel")``, or
    :func:`transformer_inverse` for a whole flow) follows the GS-Jacobi
    sampling of Liu and Qin, "Accelerate TarFlow Sampling with GS-Jacobi
    Iteration" (arXiv:2505.12849, 2025). The inverse ``x`` is the fixed point
    of ``x <- invert(z, params(x))``, where ``params`` is one causal parallel
    pass. ``"jacobi"`` iterates over all tokens at once, starting from
    ``x^0 = z``; ``"gauss_seidel"`` processes blocks of ``block_size`` tokens
    in order (earlier blocks fixed, their keys/values cached) with Jacobi
    inside each block. Because ``params`` of token ``i`` only depends on
    tokens ``< i``, after ``k`` iterations the first ``k`` tokens of a block
    are exact, so a block of ``L`` tokens is exact after ``L`` iterations in
    exact arithmetic, also with ``scale=True`` (Liu and Qin, Prop. 1). Often
    far fewer iterations suffice; then the parallel methods trade a few
    ``N``-token passes for ``N`` sequential one-token steps, which pays off on
    GPUs. When to use which method:

    * ``"sequential"`` (default): least compute, deterministic cost, works
      under ONNX export / ``torch.compile`` (fixed shapes); best on CPU and
      for small batches.
    * ``"jacobi"``: fewest sequential steps when the layer is close to the
      identity or the shifts depend weakly on distant tokens (well-trained
      shift-only layers).
    * ``"gauss_seidel"``: for layers on which Jacobi converges slowly
      ("tough" blocks in the paper); each block converges in at most
      ``block_size`` iterations.

    ``scale=True`` caveat: in exact arithmetic the iteration still terminates
    after ``N`` steps, but the per-token scales ``exp(-s)`` amplify the error
    of earlier tokens, so it may converge slowly (up to the worst case of
    ``N`` full passes, more compute than sequential decoding) and in float32
    it may stall at a rounding-level plateau above ``tol``. Measure with
    ``benchmarks/tarflow_sampling.py`` before switching. The parallel methods
    are not traceable (data-dependent stopping): under ``torch.jit.trace``,
    ONNX export or ``torch.export`` ``inverse`` uses ``"sequential"`` instead,
    also inside :func:`transformer_inverse`, and emits a ``RuntimeWarning``
    where the tracer runs Python warnings (``torch.jit.trace``, ONNX export,
    non-strict ``torch.export``, the default). Strict ``torch.export``
    (``strict=True``) traces with Dynamo, which drops the warning: the
    exported graph decodes sequentially without notice.

    Alternate ``reverse`` between stacked layers so that every token is
    conditioned on every other one in some layer.

    Numerics: with ``scale=False`` the inverse is exact up to rounding. With
    ``scale=True`` rounding errors of earlier tokens are multiplied by up to
    ``exp(|s|)`` in later ones, so large log-scales make the sequential
    inverse (sampling) ill-conditioned over long sequences. ``forward`` and
    ``log_prob`` are not affected. Check ``inverse(forward(x))`` on trained
    models, or lower ``clamp``.

    Under fp16/bf16 autocast the cached inverse rounds the shifts differently
    from the parallel ``forward``, so ``inverse(forward(x))`` is only exact to
    about half precision (also with ``scale=False``). Train with autocast if
    you like, but sample and invert without it.

    Args:
        event_shape: ``(N, D)``: number of tokens and features per token.
        embed_dim: transformer width.
        depth: number of transformer blocks.
        num_heads: attention heads (default ``max(1, embed_dim // 64)``).
        mlp_ratio: token MLP hidden width / embed_dim.
        context_dim: context size (``0``: unconditional).
        reverse: process the tokens in reverse order.
        scale: add zero-sum log-scales per token (see above).
        clamp: soft bound of the raw log-scale (``None`` disables it); a float must lie in
            ``[1e-6, 40]``, otherwise ``ValueError``. The cap keeps ``exp`` of the
            zero-sum centred log-scale (below ``2 * clamp``) finite in float32.
        qk_norm: RMSNorm on per-head queries/keys.
        nonlinearity: token MLP activation (default GELU).
        grad_checkpointing: recompute block activations in backward.
    """

    piecewise_affine = False

    def __init__(
        self,
        event_shape: ShapeLike,
        embed_dim: int = 256,
        depth: int = 4,
        num_heads: Optional[int] = None,
        mlp_ratio: float = 4.0,
        context_dim: int = 0,
        reverse: bool = False,
        scale: bool = False,
        clamp: Optional[float] = 2.0,
        qk_norm: bool = True,
        nonlinearity: Optional[nn.Module] = None,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.event_shape = as_shape(event_shape)
        if len(self.event_shape) != 2:
            raise ValueError(f"event_shape must be (num_tokens, token_dim), got {self.event_shape}")
        N, D = self.event_shape
        if num_heads is None:
            num_heads = max(1, embed_dim // 64)
        self.num_tokens, self.token_dim = N, D
        self.context_dim = int(context_dim)
        self.reverse = bool(reverse)
        self.scale = bool(scale)
        self.clamp = _validate_log_bound("clamp", clamp)
        self.grad_checkpointing = grad_checkpointing

        self.inp = nn.Linear(D, embed_dim)
        self.start = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, N, embed_dim) * 0.02)
        # unconditional layers use a learned constant embedding; conditional
        # layers embed the (zero-filled if missing) context, so they carry no
        # parameter that would stay unused (DistributedDataParallel)
        if self.context_dim > 0:
            self.ctx_embed = _TokenMLP(self.context_dim, embed_dim, embed_dim)
            self.null_ctx = None
        else:
            self.ctx_embed = None
            self.null_ctx = nn.Parameter(torch.zeros(embed_dim))
        self.blocks = nn.ModuleList(
            _JetBlock(embed_dim, num_heads, mlp_ratio, qk_norm, True, nonlinearity) for _ in range(depth)
        )
        self.norm_out = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, 2 * D if self.scale else D)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _embed_context(self, context: Optional[Tensor], B: int, ref: Tensor) -> Tensor:
        if self.ctx_embed is None:
            return self.null_ctx.to(ref.dtype).unsqueeze(0).expand(B, -1)
        return self.ctx_embed(_prepare_context(context, self.context_dim, B, ref))

    def _params(self, x: Tensor, c: Tensor) -> Tensor:
        """Shift (and log-scale) parameters for all tokens, ``(B, N, D or 2D)``."""
        B = x.shape[0]
        h = torch.cat([self.start.expand(B, -1, -1).to(x.dtype), self.inp(x[:, :-1])], dim=1)
        h = h + self.pos_embed.to(h.dtype)
        for block in self.blocks:
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(block, h, c, use_reentrant=False)
            else:
                h = block(h, c)
        return self.head(self.norm_out(h))

    def _scale_shift(self, params: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        # zero-sum centring and exp in >= fp32, also under fp16/bf16 autocast
        if params.dtype in (torch.float16, torch.bfloat16):
            params = params.float()
        if not self.scale:
            return params, None
        s, t = params.chunk(2, dim=-1)
        if self.clamp is not None:
            s = self.clamp * torch.tanh(s / self.clamp)
        return t, s - s.mean(dim=-1, keepdim=True)

    def forward(self, x: Tensor, context: Optional[Tensor] = None) -> Tensor:
        if self.reverse:
            x = x.flip(1)
        t, s = self._scale_shift(self._params(x, self._embed_context(context, x.shape[0], x)))
        z = (x + t if s is None else x * s.exp() + t).to(x.dtype)
        return z.flip(1) if self.reverse else z

    def inverse(
        self,
        z: Tensor,
        context: Optional[Tensor] = None,
        *,
        method: Optional[str] = None,
        tol: Optional[float] = None,
        max_iter: Optional[int] = None,
        block_size: Optional[int] = None,
    ) -> Tensor:
        """Generative direction ``x = f^{-1}(z)``.

        Args:
            z: latents ``(B, N, D)``.
            context: optional context ``(B, context_dim)``, ``(1, context_dim)`` or ``(context_dim,)``.
            method: ``"sequential"`` (token by token with a key/value cache),
                ``"jacobi"`` (parallel fixed-point iteration over all tokens)
                or ``"gauss_seidel"`` (Jacobi within blocks of ``block_size``
                tokens, blocks in order; Liu and Qin 2025). ``None`` uses the
                setting of an enclosing :func:`transformer_inverse`, otherwise
                ``"sequential"``, which is bit-identical to earlier versions.
            tol: the iteration of a block stops once every element satisfies
                ``|x^{k+1} - x^k| <= tol * (1 + |x^{k+1}|)`` (mixed
                absolute/relative). Default ``16 eps`` of ``z.dtype`` for
                float32/float64 (``2 eps`` for float16/bfloat16); must lie in
                ``[0, 1)``. ``tol=0`` disables early stopping. Early stopping
                applies only without gradients (see below).
            max_iter: maximum number of parallel passes per block (default
                and cap: the block length, after which the block is exact in
                exact arithmetic). If a block has not converged after
                ``max_iter < block length`` passes, the whole inverse is
                recomputed with sequential decoding and a ``RuntimeWarning``
                is emitted; an unconverged result is never returned. Without
                early stopping (``tol=0`` or gradients needed) ``max_iter``
                below the block length always takes this fallback.
            block_size: tokens per Gauss-Seidel block (``"gauss_seidel"``
                only); default ``ceil(N / 8)`` (the paper's 8 equal modules).
                Values ``>= N`` give one block, i.e. Jacobi.

        Returns:
            ``x`` with the shape and dtype of ``z``.

        Raises:
            ValueError: for an unknown method, ``tol``/``max_iter``/``block_size``
                with ``"sequential"``, ``block_size`` with ``"jacobi"``, or
                values out of range.

        Warns:
            RuntimeWarning: when the parallel iteration falls back to
                sequential decoding (not converged within ``max_iter``, or a
                non-finite iterate for a finite ``z``), and when a parallel
                method is requested under tracing or export (``torch.jit.trace``,
                ONNX export, ``torch.export``), where sequential decoding is
                used instead. Strict ``torch.export`` (Dynamo) drops this
                warning; the fallback to sequential decoding still applies.

        Gradients: after ``k`` passes exactly the first ``k`` tokens of a block
        are exact as functions of ``z`` (value and derivative); later tokens
        may already have the right value but a wrong derivative. Therefore the
        parallel methods never stop early when a derivative may be taken:
        autograd is enabled and ``z``, the context or a parameter of the layer
        requires grad; ``z``, the context, a parameter or a buffer is a
        forward-mode dual tensor (:mod:`torch.autograd.forward_ad`, also under
        ``torch.no_grad()``); or any :mod:`torch.func` transform (``jvp``,
        ``jacfwd``, ``jacrev``, ``grad``, ...) is active. Every
        block then runs its full length ``L`` and (forward or reverse) AD
        differentiates through the unrolled passes, which gives the exact
        derivative of the inverse (up to rounding). This costs ``L`` passes per block and memory for
        all of them; ``"sequential"`` needs less of both.

        ``torch.func.vmap`` over a batch dimension is not supported by the
        parallel methods: their convergence and finiteness checks are
        data-dependent control flow, which ``vmap`` rejects with a
        ``RuntimeError``. Use ``"sequential"`` under ``vmap``, or pass the
        batch directly (``z`` is already batched).
        """
        method, tol, max_iter, block_size = self._resolve_inverse_settings(method, tol, max_iter, block_size)
        if method != "sequential" and _tracing_or_exporting():
            # the early stop and the fallback are data-dependent Python control flow: a
            # trace would freeze the iteration count of the example input
            warnings.warn(
                f"TransformerAutoregressive.inverse: method={method!r} is not traceable/exportable "
                "(data-dependent stopping); using sequential decoding",
                RuntimeWarning,
                stacklevel=2,
            )
            method = "sequential"
        if self.reverse:
            z = z.flip(1)
        c = self._embed_context(context, z.shape[0], z)
        x = None
        if method != "sequential":
            N = self.num_tokens
            if method == "jacobi":
                bs = N
            else:
                bs = block_size if block_size is not None else max(1, math.ceil(N / _DEFAULT_GS_SEGMENTS))
            bs = min(bs, N)
            tol = _default_tol(z.dtype) if tol is None else tol
            # After k passes exactly the first k tokens of a block are exact in value *and*
            # derivative; later tokens can have the right value with a wrong derivative. So
            # stopping early is only allowed when no derivative is taken (reverse or forward
            # mode, torch.func transforms), and tol=0 never stops.
            needs_grad = _derivatives_tracked([z, c, *self.parameters(), *self.buffers()])
            early_stop = tol > 0 and not needs_grad
            if not early_stop and max_iter is not None and max_iter < bs:
                reason = (
                    "derivatives may be tracked or a torch.func transform is active" if needs_grad else "tol=0"
                )
                warnings.warn(
                    f"TransformerAutoregressive.inverse: the {method} iteration runs without early stopping "
                    f"({reason}) and is not exact within max_iter={max_iter} < block length {bs}; "
                    "falling back to sequential decoding",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                x = self._decode_iterative(z, c, bs, tol, max_iter, early_stop)
                if x is None:
                    warnings.warn(
                        f"TransformerAutoregressive.inverse: the {method} iteration did not converge within "
                        f"max_iter={max_iter} (tol={tol}); falling back to sequential decoding",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            if x is not None and not bool(torch.isfinite(x).all()) and bool(torch.isfinite(z).all()):
                warnings.warn(
                    f"TransformerAutoregressive.inverse: the {method} iteration produced non-finite values; "
                    "falling back to sequential decoding",
                    RuntimeWarning,
                    stacklevel=2,
                )
                x = None
        if x is None:
            x = self._decode_autograd(z, c) if torch.is_grad_enabled() else self._decode_static(z, c)
        return x.flip(1) if self.reverse else x

    @staticmethod
    def _resolve_inverse_settings(
        method: Optional[str], tol: Optional[float], max_iter: Optional[int], block_size: Optional[int]
    ) -> _InverseSettings:
        """Merges explicit keywords with the :func:`transformer_inverse` context and validates them."""
        if method is None:
            ctx = _INVERSE_SETTINGS.get()
            if ctx is None:
                method = "sequential"
            else:
                method = ctx[0]
                tol = ctx[1] if tol is None else tol
                max_iter = ctx[2] if max_iter is None else max_iter
                block_size = ctx[3] if block_size is None else block_size
        return _validate_inverse_settings(method, tol, max_iter, block_size)

    def _decode_iterative(
        self,
        z: Tensor,
        c: Tensor,
        block_size: int,
        tol: float,
        max_iter: Optional[int],
        early_stop: bool = True,
    ) -> Optional[Tensor]:
        """GS-Jacobi decoding (Liu and Qin 2025, Algorithm 1) of one layer.

        Blocks ``[a, b)`` of ``block_size`` tokens are solved in order. Within a
        block, Jacobi passes ``x_blk <- invert(z_blk, params(x_<a, x_blk))``
        start from ``x_blk = z_blk``; keys/values of the finished tokens
        ``< a`` are cached. With ``early_stop`` a block stops once the change
        satisfies ``tol``; without it every block runs ``min(max_iter, L)``
        passes (the caller ensures ``max_iter >= L``). ``early_stop`` is also
        switched off when the first iterate carries a derivative (requires
        grad, forward-mode tangent). Returns ``None`` if a
        block did not converge within ``max_iter`` passes (``max_iter`` below
        its length).
        """
        B, N = z.shape[0], self.num_tokens
        caches = [dict() for _ in self.blocks]
        first = self.start.expand(B, -1, -1).to(z.dtype)  # input embedding of the first token of a block
        out = []
        for a in range(0, N, block_size):
            b = min(a + block_size, N)
            L = b - a
            z_blk = z[:, a:b]
            pos = self.pos_embed[:, a:b]
            n_iter = L if max_iter is None else min(max_iter, L)
            x_blk = z_blk  # initial guess x^0 = z (Liu and Qin 2025, Sec. 3.2)
            converged = False
            for _ in range(n_iter):
                x_new = self._invert_token(z_blk, self._block_params(x_blk, first, pos, c, caches, store=False))
                if early_stop and _derivatives_tracked([x_new]):
                    # a derivative source the input check missed (e.g. a tangent on a
                    # non-parameter attribute): never stop early from here on
                    early_stop = False
                if early_stop:
                    converged = bool(((x_new - x_blk).abs() <= tol * (1 + x_new.abs())).all())
                x_blk = x_new
                if converged:
                    break
            if not converged and n_iter < L:
                return None
            out.append(x_blk)
            if b < N:
                self._block_params(x_blk, first, pos, c, caches, store=True)  # keys/values of the finished block
                first = self.inp(x_blk[:, -1]).unsqueeze(1)
        return torch.cat(out, dim=1)

    def _block_params(
        self, x_blk: Tensor, first: Tensor, pos: Tensor, c: Tensor, caches: list, store: bool
    ) -> Tensor:
        """Parameters of a block of tokens given its current iterate and the cached prefix.

        ``first`` is the input embedding of the block's first token (start
        token or embedding of the last finished token), ``pos`` the block's
        positional embeddings. With ``store=False`` the prefix caches stay
        unchanged (shallow copies: ``step`` re-binds, never mutates); with
        ``store=True`` the block's keys/values are appended.
        """
        h = torch.cat([first, self.inp(x_blk[:, :-1])], dim=1) if x_blk.shape[1] > 1 else first
        h = h + pos.to(h.dtype)
        for block, cache in zip(self.blocks, caches):
            h = block.step(h, c, cache if store else dict(cache))
        return self.head(self.norm_out(h))

    def _invert_token(self, z_i: Tensor, params: Tensor) -> Tensor:
        t, s = self._scale_shift(params)
        return (z_i - t if s is None else (z_i - t) * (-s).exp()).to(z_i.dtype)

    def _decode_autograd(self, z: Tensor, c: Tensor) -> Tensor:
        """Token-by-token decoding with a growing key/value cache (differentiable)."""
        caches = [dict() for _ in self.blocks]
        h = self.start.expand(z.shape[0], -1, -1).to(z.dtype)
        xs = []
        for i in range(self.num_tokens):
            h = h + self.pos_embed[:, i : i + 1].to(h.dtype)
            for block, cache in zip(self.blocks, caches):
                h = block.step(h, c, cache)
            xs.append(self._invert_token(z[:, i], self.head(self.norm_out(h))[:, 0]))
            if i + 1 < self.num_tokens:
                h = self.inp(xs[-1]).unsqueeze(1)
        return torch.stack(xs, dim=1)

    def _decode_step(self, h: Tensor, pos: Tensor, mods, bufs) -> Tensor:
        """Shift/scale parameters of token ``pos`` from its input embedding ``h`` (fixed shapes)."""
        h = h + self.pos_embed.index_select(1, pos).to(h.dtype)
        for block, mod, (k_buf, v_buf) in zip(self.blocks, mods, bufs):
            h = block.step_static(h, mod, k_buf, v_buf, pos)
        return self.head(self.norm_out(h))[:, 0]

    def _decode_static(self, z: Tensor, c: Tensor) -> Tensor:
        """Token-by-token decoding with preallocated key/value buffers (no autograd)."""
        B, N = z.shape[0], self.num_tokens
        mods = [block.modulation(c) for block in self.blocks]
        attn = self.blocks[0].attn if len(self.blocks) else None
        dt = mods[0][0].dtype if mods else z.dtype
        bufs = [
            tuple(z.new_zeros(B, attn.num_heads, N, attn.head_dim, dtype=dt) for _ in range(2)) for _ in self.blocks
        ]
        x = torch.empty_like(z)
        h = self.start.expand(B, -1, -1).to(z.dtype)
        for i in range(N):
            pos = torch.full((1,), i, dtype=torch.long, device=z.device)
            x[:, i] = self._invert_token(z[:, i], self._decode_step(h, pos, mods, bufs))
            h = self.inp(x[:, i]).unsqueeze(1)
        return x
