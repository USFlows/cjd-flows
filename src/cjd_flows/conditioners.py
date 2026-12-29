"""Conditioner networks for coupling and autoregressive layers.

All conditioners are plain :class:`torch.nn.Module` objects with the signature
``forward(x, context=None)`` and are pyro-free. Their **last layer is
zero-initialized**, so every coupling / autoregressive layer built on top of
them starts as the identity map.

Each conditioner exposes ``piecewise_affine: bool``. It is ``True`` iff the
network is a piecewise-affine function of its input (ReLU / LeakyReLU
activations, no normalization, no gating, no attention), which is what exact
SMT/MILP verification of the resulting flow requires. Dropout is ignored for
this flag since it is the identity in evaluation mode.

Context handling:
    * :class:`MLP`, :class:`LipschitzMLP` and :class:`MADE`: the context vector is concatenated to the
      input (``MADE``: added through an unmasked linear map, so every output
      may depend on it).
    * :class:`ConvNet`: the context is broadcast over space and appended as
      extra input channels.
    * :class:`JetConditioner`: adaLN-zero modulation in every block.

If a conditioner was built with ``context_dim > 0`` and ``context`` is
``None``, a zero context is used. If it was built with ``context_dim == 0``,
a passed context is ignored (so contextual and non-contextual layers can be
mixed in one flow).
"""

from __future__ import annotations

import copy
import math
from typing import Iterable, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor, nn
from torch.nn.utils.parametrizations import spectral_norm as _spectral_norm

__all__ = [
    "MLP",
    "LipschitzMLP",
    "FrozenLipschitzMLP",
    "SandwichLayer",
    "freeze_conditioners",
    "ConvNet",
    "MADE",
    "JetConditioner",
    "LayerNormChannels",
    "sincos_pos_embed",
    "lipschitz_upper_bound",
    "make_activation",
]

ShapeLike = Union[int, Sequence[int]]

# Activation name -> (factory, Lipschitz constant, piecewise affine)
_ACTIVATIONS = {
    "relu": (nn.ReLU, 1.0, True),
    "leaky_relu": (lambda: nn.LeakyReLU(0.01), 1.0, True),
    "elu": (nn.ELU, 1.0, False),
    "tanh": (nn.Tanh, 1.0, False),
    "gelu": (nn.GELU, 1.13, False),  # max |GELU'| ~= 1.129
    "silu": (nn.SiLU, 1.1, False),  # max |SiLU'| ~= 1.0998
}


def make_activation(activation: Union[str, nn.Module]) -> Tuple[nn.Module, float, bool]:
    """Builds an activation module.

    Args:
        activation: one of ``relu, leaky_relu, elu, tanh, gelu, silu`` or an
            ``nn.Module`` instance (treated as non-piecewise-affine with
            unknown Lipschitz constant ``inf``, except ``nn.ReLU``/``nn.LeakyReLU``).

    Returns:
        ``(module, lipschitz_constant, piecewise_affine)``.
    """
    if isinstance(activation, nn.Module):
        if isinstance(activation, nn.ReLU):
            return activation, 1.0, True
        if isinstance(activation, nn.LeakyReLU):
            return activation, max(1.0, abs(activation.negative_slope)), True
        return activation, math.inf, False
    key = str(activation).lower()
    if key not in _ACTIVATIONS:
        raise ValueError(f"Unknown activation '{activation}'. Choose from {sorted(_ACTIVATIONS)}.")
    factory, lip, pa = _ACTIVATIONS[key]
    return factory(), lip, pa


def _as_shape(shape: ShapeLike) -> Tuple[int, ...]:
    if isinstance(shape, int):
        return (int(shape),)
    return tuple(int(s) for s in shape)


def _prepare_context(context: Optional[Tensor], context_dim: int, batch: int, ref: Tensor) -> Optional[Tensor]:
    """Returns a ``(B, context_dim)`` context (zeros if missing) or ``None`` if unused."""
    if context_dim == 0:
        return None
    if context is None:
        return ref.new_zeros(batch, context_dim)
    context = context.to(device=ref.device, dtype=ref.dtype)
    # One code path for shared ``(c,)`` / ``(1, c)`` and batched ``(B, c)`` context:
    # infer the leading size and broadcast. A Python branch on ``numel()`` would be
    # frozen by tracing exporters (a batch-1 example would bake in ``reshape(1, c)``
    # and break a later dynamic batch with ``(B, c)`` context).
    return context.reshape(-1, context_dim).expand(batch, context_dim)


class _ZeroGain(nn.Module):
    """Scalar gain initialized to zero (used to zero-init spectrally normalized output layers)."""

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gain


# --------------------------------------------------------------------------- spectral norms
def _matrix_spectral_norm(w: Tensor) -> float:
    return float(torch.linalg.matrix_norm(w.detach().double(), ord=2))


def _linear_bound(layer: nn.Linear) -> float:
    return _matrix_spectral_norm(layer.weight)


def _conv_bound(layer: nn.modules.conv._ConvNd) -> float:
    """Upper bound on the operator norm of a stride-1 zero-padded convolution.

    Uses ``min(sqrt(K) * ||W_mat||_2, sum_k ||W_k||_2)`` where ``W_mat`` is the
    ``(C_out, C_in * K)`` reshaped kernel and ``W_k`` the ``(C_out, C_in)``
    slice at kernel offset ``k`` (``K`` offsets). Both are valid bounds: the
    first because every input pixel appears in at most ``K`` unfolded patches,
    the second by the triangle inequality over shifted 1x1 convolutions.
    """
    w = layer.weight.detach().double()
    c_out = w.shape[0]
    K = math.prod(w.shape[2:])
    b1 = math.sqrt(K) * _matrix_spectral_norm(w.reshape(c_out, -1))
    wk = w.reshape(c_out, w.shape[1], K).permute(2, 0, 1)
    b2 = float(torch.linalg.matrix_norm(wk, ord=2).sum())
    return min(b1, b2)


def _layer_bound(layer: nn.Module) -> float:
    if isinstance(layer, nn.Linear):
        return _linear_bound(layer)
    if isinstance(layer, nn.modules.conv._ConvNd):
        return _conv_bound(layer)
    raise TypeError(f"No Lipschitz bound for {type(layer)}")


def lipschitz_upper_bound(module: nn.Module) -> float:
    """Upper bound on the Lipschitz constant (w.r.t. the l2 norm) of a conditioner.

    Supported: :class:`MLP` and :class:`ConvNet` without normalization layers
    and without gating, and :class:`LipschitzMLP`, whose bound is the
    certified ``gamma * |gain|`` (Wang & Manchester, ICML 2023) and holds for
    every activation it accepts. For :class:`MLP` / :class:`ConvNet` the bound
    is the product of per-layer bounds, where a
    residual block ``h -> P h + W act(h)`` contributes ``L_P + L_act * L_W``
    (``L_P = 1`` for the identity skip, i.e. ``1 + L`` per residual block).
    Linear layer norms are computed exactly (SVD of the *effective*, possibly
    spectrally-normalized weight); convolution norms use the bound described in
    :func:`_conv_bound`. The bound refers to evaluation mode (dropout = identity)
    and to the joint input ``(x, context)``, hence also bounds the Lipschitz
    constant in ``x`` alone.

    For a ReLU network this is a true upper bound; for smooth activations the
    activation's maximal slope is used (e.g. 1.13 for GELU).

    Args:
        module: an :class:`MLP`, :class:`ConvNet` or :class:`LipschitzMLP`.

    Returns:
        The bound as a Python float (``inf`` if the activation's Lipschitz constant is unknown).
    """
    fn = getattr(module, "_lipschitz_upper_bound", None)
    if fn is None:
        raise TypeError(f"lipschitz_upper_bound is not implemented for {type(module).__name__}")
    return float(fn())


# --------------------------------------------------------------------------- MLP
class _MLPBlock(nn.Module):
    """``h -> skip(h) + Linear(dropout(act(norm(h))))`` (``skip`` = id / projection / none)."""

    def __init__(self, d_in, d_out, activation, lip_act, residual, norm, dropout, sn):
        super().__init__()
        self.norm = nn.LayerNorm(d_in) if norm == "layernorm" else nn.Identity()
        self.act = activation
        self.lip_act = lip_act
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.linear = nn.Linear(d_in, d_out)
        if sn:
            self.linear = _spectral_norm(self.linear)
        self.residual = residual
        if residual and d_in != d_out:
            self.proj = nn.Linear(d_in, d_out, bias=False)
            if sn:
                self.proj = _spectral_norm(self.proj)
        else:
            self.proj = None

    def forward(self, h: Tensor) -> Tensor:
        out = self.linear(self.drop(self.act(self.norm(h))))
        if not self.residual:
            return out
        return out + (h if self.proj is None else self.proj(h))

    def bound(self) -> float:
        inner = self.lip_act * _layer_bound(self.linear)
        if not self.residual:
            return inner
        skip = 1.0 if self.proj is None else _layer_bound(self.proj)
        return skip + inner


class MLP(nn.Module):
    """Residual MLP conditioner ``x[, context] -> out``.

    Architecture: ``Linear(in + ctx, h0)`` -> residual blocks
    ``h -> h + Linear(act(norm(h)))`` for every subsequent hidden width ->
    ``act`` -> zero-initialized ``Linear(h_last, out)``. With ``hidden=(256, 256)``
    this is a standard 2-hidden-layer MLP (3 linear layers) with one skip connection.

    Input/output may be shapes: if ``in_features`` is a tuple the input is
    flattened, if ``out_features`` is a tuple the output is reshaped, so an
    MLP can be used as conditioner for image-shaped couplings.

    Args:
        in_features: input size (int) or event shape.
        out_features: output size (int) or event shape.
        hidden: hidden widths (non-empty).
        activation: activation name or module.
        context_dim: size of the context vector (concatenated to the input).
        residual: use skip connections (projection if widths differ).
        norm: ``None`` or ``"layernorm"`` (pre-norm in each block).
        dropout: dropout probability inside blocks.
        spectral_norm: wrap all linear layers in
            :func:`torch.nn.utils.parametrizations.spectral_norm`. The output
            layer is then followed by a scalar gain initialized to zero (a
            spectrally normalized zero matrix is undefined).
    """

    def __init__(
        self,
        in_features: ShapeLike,
        out_features: ShapeLike,
        hidden: Sequence[int] = (256, 256),
        activation: Union[str, nn.Module] = "relu",
        context_dim: int = 0,
        residual: bool = True,
        norm: Optional[str] = None,
        dropout: float = 0.0,
        spectral_norm: bool = False,
    ):
        super().__init__()
        hidden = tuple(int(h) for h in hidden)
        if len(hidden) == 0 or any(h <= 0 for h in hidden):
            raise ValueError("hidden must be a non-empty sequence of positive ints")
        if norm not in (None, "layernorm"):
            raise ValueError(f"norm must be None or 'layernorm', got {norm!r}")
        self.in_shape = _as_shape(in_features)
        self.out_shape = _as_shape(out_features)
        self.in_features = math.prod(self.in_shape)
        self.out_features = math.prod(self.out_shape)
        self.context_dim = int(context_dim)
        self.norm = norm
        self.spectral_norm = spectral_norm

        act, lip, pa = make_activation(activation)
        self._lip_act = lip
        self.piecewise_affine = bool(pa and norm is None)

        self.inp = nn.Linear(self.in_features + self.context_dim, hidden[0])
        if spectral_norm:
            self.inp = _spectral_norm(self.inp)
        self.blocks = nn.ModuleList(
            _MLPBlock(hidden[i - 1], hidden[i], act, lip, residual, norm, dropout, spectral_norm)
            for i in range(1, len(hidden))
        )
        self.out_norm = nn.LayerNorm(hidden[-1]) if norm == "layernorm" else nn.Identity()
        self.out_act = act
        self.out = nn.Linear(hidden[-1], self.out_features)
        if spectral_norm:
            self.out = _spectral_norm(self.out)
            self.out_gain = _ZeroGain()
        else:
            nn.init.zeros_(self.out.weight)
            self.out_gain = nn.Identity()
        nn.init.zeros_(self.out.bias)

    def forward(self, x: Tensor, context: Optional[Tensor] = None) -> Tensor:
        B = x.shape[0]
        h = x.reshape(B, self.in_features)
        ctx = _prepare_context(context, self.context_dim, B, h)
        if ctx is not None:
            h = torch.cat([h, ctx], dim=1)
        h = self.inp(h)
        for blk in self.blocks:
            h = blk(h)
        out = self.out_gain(self.out(self.out_act(self.out_norm(h))))
        return out.reshape(B, *self.out_shape)

    def _lipschitz_upper_bound(self) -> float:
        if self.norm is not None:
            raise ValueError("Lipschitz bound is not available with normalization layers")
        bound = _layer_bound(self.inp)
        for blk in self.blocks:
            bound *= blk.bound()
        bound *= self._lip_act * _layer_bound(self.out)
        if isinstance(self.out_gain, _ZeroGain):
            bound *= abs(float(self.out_gain.gain.detach()))
        return bound


# --------------------------------------------------------------------------- Sandwich (LBDN)
# Activations that satisfy Assumption 2.1 of Wang & Manchester (2023): piecewise
# differentiable and slope-restricted in [0, 1]. Name -> (factory, piecewise affine).
_SANDWICH_ACTIVATIONS = {
    "relu": (nn.ReLU, True),
    "leaky_relu": (lambda: nn.LeakyReLU(0.01), True),
    "tanh": (nn.Tanh, False),
    "elu": (nn.ELU, False),  # slope exp(x) in (0, 1] for x < 0, 1 for x > 0 (alpha = 1)
}

# Upper end chosen from float32 working precision: an additive coupling with this
# conditioner has condition number <= (1 + gamma)^2 ~ 1e4 at gamma = 100, the limit
# for accurate float32 round trips (review checklist, "Invertible at working precision").
_GAMMA_RANGE = (1e-6, 1e2)


def _check_gamma(gamma) -> float:
    try:
        gamma = float(gamma)
    except (TypeError, ValueError) as err:
        raise ValueError(f"gamma must be a number, got {gamma!r}") from err
    lo, hi = _GAMMA_RANGE
    if not (math.isfinite(gamma) and lo <= gamma <= hi):
        raise ValueError(f"gamma must be finite and in [{lo:g}, {hi:g}], got {gamma}")
    return gamma


def _sandwich_activation(activation: Union[str, nn.Module]) -> Tuple[nn.Module, bool]:
    """Returns ``(module, piecewise_affine)`` for an activation slope-restricted in ``[0, 1]``.

    A module passed in is validated and then **copied**: later changes of the
    caller's object (e.g. ``negative_slope``) cannot change the layer or void
    the slope condition checked here.
    """
    if isinstance(activation, nn.Module):
        if isinstance(activation, nn.ReLU):
            return copy.deepcopy(activation), True
        if isinstance(activation, nn.LeakyReLU) and 0.0 <= activation.negative_slope <= 1.0:
            return copy.deepcopy(activation), True
        if isinstance(activation, nn.Tanh):
            return copy.deepcopy(activation), False
        if isinstance(activation, nn.ELU) and 0.0 <= activation.alpha <= 1.0:
            return copy.deepcopy(activation), False
        raise ValueError(
            f"{type(activation).__name__} is not known to be slope-restricted in [0, 1] "
            "(Assumption 2.1 of Wang & Manchester, 2023); use ReLU, LeakyReLU(0 <= slope <= 1), Tanh or ELU(alpha <= 1)"
        )
    key = str(activation).lower()
    if key not in _SANDWICH_ACTIVATIONS:
        raise ValueError(
            f"Activation '{activation}' is not allowed in a sandwich layer; choose from {sorted(_SANDWICH_ACTIVATIONS)} "
            "(slope-restricted in [0, 1])"
        )
    factory, pa = _SANDWICH_ACTIVATIONS[key]
    return factory(), pa


def _float64_device(device: torch.device) -> torch.device:
    """Device on which float64 work for tensors on ``device`` is done.

    ``device`` itself, except for backends without float64 support (Apple
    ``mps``), where the float64 computation runs on the CPU and the result is
    moved back.
    """
    device = torch.device(device)
    return torch.device("cpu") if device.type == "mps" else device


def _apply_keeping_float64(module: nn.Module, name: str, fn, recurse: bool, device_of) -> None:
    """``nn.Module._apply`` that keeps the float64 buffer ``name`` float64.

    The buffer is hidden from ``fn`` (set to ``None``, which ``_apply`` skips,
    so the key order of the state_dict is kept): ``fn`` may convert the dtype
    (``.half()``) or move to a device without float64 (``.to("mps")`` raises
    for float64 tensors). Afterwards it is moved to
    ``_float64_device(device_of())``, the device of the converted module (CPU
    for mps). If ``fn`` fails, the buffer is restored unchanged.
    """
    buf = module._buffers[name]
    module._buffers[name] = None
    try:
        nn.Module._apply(module, fn, recurse)
    finally:
        module._buffers[name] = buf
    module._buffers[name] = buf.to(device=_float64_device(device_of()))


def _cayley(X: Tensor, Y: Tensor) -> Tuple[Tensor, Tensor]:
    """Cayley transform of Wang & Manchester (2023), Eqs. 6-7.

    ``[A^T; B^T] = [(I + Z)^{-1} (I - Z); -2 Y (I + Z)^{-1}]`` with
    ``Z = X - X^T + Y^T Y``. The stacked matrix has orthonormal columns, so
    ``A A^T + B B^T = I``. In exact arithmetic ``I + Z`` is always invertible:
    its symmetric part ``I + Y^T Y`` is positive definite, so every singular
    value is at least 1. This bounds the smallest singular value only, not the
    condition number, which grows like ``||Y||^2 + ||X||``: in float32 the
    identity is lost in ``I + Y^T Y`` as soon as ``||Y||^2`` exceeds about
    ``2^24`` and ``I + Z`` becomes numerically singular. The transform is
    therefore always evaluated in float64 and cast back to
    the dtype of the parameters, which keeps it exact for all parameter
    values a float32 / bfloat16 / float16 module can hold in practice.
    Parameters stored in float64 with ``||Y||^2`` near ``2^53`` (about
    ``1e16``) are still beyond any precision; ``torch.linalg.solve`` raises
    for an exactly singular matrix on CPU.

    Cost and devices: the two ``(m, m)`` solves run in float64 in every
    forward and backward pass. On CPU and data-centre GPUs this is cheap
    next to the batch work; consumer GPUs run float64 at 1/32 to 1/64 of
    their float32 rate, so wide layers are noticeably slower there. Backends
    without float64 (Apple ``mps``) solve on the CPU in float64 and move the
    result back (see :func:`_float64_device`); gradients flow through the
    transfer.

    Args:
        X: ``(m, m)`` free matrix.
        Y: ``(n, m)`` free matrix.

    Returns:
        ``(A, B)`` with ``A`` of shape ``(m, m)`` and ``B`` of shape ``(m, n)``,
        in the dtype and on the device of ``X`` (differentiable).
    """
    dtype, device = X.dtype, X.device
    work, work_device = torch.float64, _float64_device(X.device)
    # Move first, then convert (and back: convert, then move): an mps tensor must
    # never be asked to hold float64, not even transiently.
    X, Y = X.to(work_device).to(work), Y.to(work_device).to(work)
    m = X.shape[0]
    eye = torch.eye(m, dtype=work, device=work_device)
    Z = X - X.T + Y.T @ Y
    M = eye + Z
    A_t = torch.linalg.solve(M, eye - Z)  # (I + Z)^{-1} (I - Z)
    B = -2.0 * torch.linalg.solve(M.T, Y.T)  # B = (-2 Y (I + Z)^{-1})^T = -2 (I + Z)^{-T} Y^T
    return A_t.T.to(dtype).to(device), B.to(dtype).to(device)


def _cayley_init(n_in: int, n_out: int) -> Tuple[Tensor, Tensor]:
    """Initial free parameters ``X (n_out, n_out)``, ``Y (n_in, n_out)`` (nn.Linear-style uniform)."""
    w = torch.empty(n_out, n_out + n_in)
    nn.init.kaiming_uniform_(w, a=math.sqrt(5))
    w = w.T  # (n_out + n_in, n_out), split as in the authors' reference code
    return w[:n_out].clone(), w[n_out:].clone()


class SandwichLayer(nn.Module):
    """1-Lipschitz sandwich layer (Wang & Manchester, ICML 2023, Eq. 10).

    ``h_out = sqrt(2) A^T Psi act(sqrt(2) Psi^{-1} B h_in + b)`` with
    ``Psi = diag(exp(d))`` and ``[A^T; B^T] = Cayley([X; Y])`` (Eqs. 6-7). By
    Theorem 3.2 of the paper the layer is 1-Lipschitz in the l2 norm for
    **every** value of the free parameters ``X, Y, d, b``, provided the
    activation is slope-restricted in ``[0, 1]`` (Assumption 2.1). No
    projection, clipping or power iteration is involved; the weights are
    recomputed from the free parameters at every call (no cache).

    With ReLU / LeakyReLU the layer is ``affine -> act -> linear`` and thus
    piecewise affine; :meth:`weights` returns the equivalent dense weights.

    Numerics: ``Psi`` enters as ``exp(d)`` and ``exp(-d)``. The bound holds for
    all finite results, but ``|d|`` above about 88 (float32) or 709 (float64)
    overflows; this only happens if training diverges.

    Reference:
        R. Wang and I. R. Manchester. Direct Parameterization of
        Lipschitz-Bounded Deep Networks. ICML 2023, PMLR 202:36093-36110.
        arXiv:2301.11526.

    Args:
        in_features: input width ``n_in``.
        out_features: output (and hidden) width ``n_out``.
        activation: ``"relu"`` (default), ``"leaky_relu"``, ``"tanh"``,
            ``"elu"`` or a module of one of these types (LeakyReLU slope and
            ELU ``alpha`` in ``[0, 1]``).

    Raises:
        ValueError: for non-positive widths or an activation that is not
            slope-restricted in ``[0, 1]``.
    """

    def __init__(self, in_features: int, out_features: int, activation: Union[str, nn.Module] = "relu"):
        super().__init__()
        if int(in_features) <= 0 or int(out_features) <= 0:
            raise ValueError("in_features and out_features must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.act, self.piecewise_affine = _sandwich_activation(activation)
        X, Y = _cayley_init(self.in_features, self.out_features)
        self.X = nn.Parameter(X)
        self.Y = nn.Parameter(Y)
        self.d = nn.Parameter(torch.zeros(self.out_features))
        bound = 1.0 / math.sqrt(self.in_features)
        self.b = nn.Parameter(torch.empty(self.out_features).uniform_(-bound, bound))

    def weights(self) -> Tuple[Tensor, Tensor, Tensor]:
        """Equivalent weights of the layer (Eq. 8 of the paper, split per layer).

        Returns:
            ``(W_in, b, W_out)`` such that the layer equals
            ``h -> W_out @ act(W_in @ h + b)``: ``W_in = sqrt(2) Psi^{-1} B``
            of shape ``(n_out, n_in)``, the bias ``b`` and
            ``W_out = sqrt(2) A^T Psi`` of shape ``(n_out, n_out)``. They are
            differentiable functions of the free parameters.
        """
        A, B = _cayley(self.X, self.Y)
        s2 = math.sqrt(2.0)
        W_in = s2 * torch.exp(-self.d)[:, None] * B
        W_out = s2 * A.T * torch.exp(self.d)[None, :]
        return W_in, self.b, W_out

    def forward(self, h: Tensor) -> Tensor:
        """Applies the layer to ``h`` of shape ``(B, in_features)``."""
        W_in, b, W_out = self.weights()
        return F.linear(self.act(F.linear(h, W_in, b)), W_out)


class _TanhGain(nn.Module):
    """Scalar gain ``tanh(theta)``, zero at initialization and always in ``(-1, 1)``."""

    def __init__(self):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(()))

    def value(self) -> Tensor:
        return torch.tanh(self.theta)


class LipschitzMLP(nn.Module):
    """MLP conditioner with a certified Lipschitz bound ``gamma`` (sandwich layers).

    Direct parameterization of Wang & Manchester (ICML 2023, Eq. 9):

    ``h_0 = sqrt(gamma) [x, context]``,
    ``h_{k+1} = SandwichLayer_k(h_k)`` for every hidden width,
    ``y = g * sqrt(gamma) B_L h_L + b_L``,

    where ``B_L`` is the lower block of a Cayley transform (``||B_L||_2 <= 1``)
    and ``g = tanh(theta)`` is a scalar gain, initialized to zero. Each
    sandwich layer is 1-Lipschitz (Theorem 3.2), so the network is
    ``gamma * |g| <= gamma`` Lipschitz in the l2 norm of the joint input
    ``(x, context)`` -- hence also in ``x`` alone -- for **all** parameter
    values, during and after training. :func:`lipschitz_upper_bound` returns
    ``gamma * |g|``.

    Zero initialization: ``g = 0`` and ``b_L = 0``, so the output is exactly
    zero and every coupling built on the network starts as the identity. The
    gain replaces the zero-initialized output matrix (a Cayley-parameterized
    zero matrix does not exist), like the gain of spectrally normalized
    :class:`MLP` outputs, but is bounded by 1 by construction.

    Consequences for additive couplings ``y = x + t(x_a)`` with this
    conditioner ``t`` (``MaskedAdditiveCoupling``, ``SplitAdditiveCoupling``):
    forward and inverse are both ``(1 + gamma)``-Lipschitz, so the coupling is
    bi-Lipschitz with ``||x - x'|| / (1 + gamma) <= ||f(x) - f(x')|| <= (1 + gamma) ||x - x'||``
    and its condition number is at most ``(1 + gamma)^2``. The default
    ``gamma = 1`` gives at most 4; the largest allowed ``gamma = 100`` gives
    about ``1e4``, the limit of accurate float32 round trips (hence the range).
    The log-determinant of the coupling stays 0: the conditioner only
    produces the shift.

    With ReLU / LeakyReLU the network is piecewise affine; :meth:`to_sequential`
    materializes the equivalent ``nn.Linear`` / activation stack (Eq. 8) for
    verification tools. The forward pass itself solves linear systems (Cayley
    transform) and is not ONNX-exportable; :func:`cjd_flows.export.to_onnx`
    therefore replaces it by :meth:`freeze` (see :func:`freeze_conditioners`).

    ``gamma`` is stored in the state_dict (buffer ``gamma_``, float64), so
    loading a checkpoint restores the function and the certified bound.

    Reference:
        R. Wang and I. R. Manchester. Direct Parameterization of
        Lipschitz-Bounded Deep Networks. ICML 2023, PMLR 202:36093-36110.
        arXiv:2301.11526.

    Args:
        in_features: input size (int) or event shape (flattened).
        out_features: output size (int) or event shape (reshaped).
        hidden: hidden widths (non-empty); one sandwich layer per width.
        gamma: Lipschitz bound of the network, in ``[1e-6, 100]``.
        activation: activation slope-restricted in ``[0, 1]`` (see
            :class:`SandwichLayer`).
        context_dim: size of the context vector (concatenated to the input).

    Raises:
        ValueError: for an invalid ``gamma`` (non-finite, non-positive or
            outside ``[1e-6, 100]``, also when loaded from a state_dict), empty or non-positive ``hidden`` or a
            disallowed activation.
    """

    def __init__(
        self,
        in_features: ShapeLike,
        out_features: ShapeLike,
        hidden: Sequence[int] = (256, 256),
        gamma: float = 1.0,
        activation: Union[str, nn.Module] = "relu",
        context_dim: int = 0,
    ):
        super().__init__()
        hidden = tuple(int(h) for h in hidden)
        if len(hidden) == 0 or any(h <= 0 for h in hidden):
            raise ValueError("hidden must be a non-empty sequence of positive ints")
        gamma = _check_gamma(gamma)
        if int(context_dim) < 0:
            raise ValueError("context_dim must be non-negative")
        self.in_shape = _as_shape(in_features)
        self.out_shape = _as_shape(out_features)
        self.in_features = math.prod(self.in_shape)
        self.out_features = math.prod(self.out_shape)
        self.context_dim = int(context_dim)
        # gamma is part of the state_dict (it defines the function and the certified
        # bound); the float64 buffer is the stored value, ``_gamma`` its Python mirror.
        self.register_buffer("gamma_", torch.tensor(gamma, dtype=torch.float64))
        self._gamma = gamma
        self.register_load_state_dict_pre_hook(LipschitzMLP._load_gamma)

        widths = (self.in_features + self.context_dim,) + hidden
        # Validated once here; every SandwichLayer stores its own copy.
        act, pa = _sandwich_activation(activation)
        self.piecewise_affine = bool(pa)
        self.layers = nn.ModuleList(SandwichLayer(widths[i], widths[i + 1], act) for i in range(len(hidden)))
        X, Y = _cayley_init(hidden[-1], self.out_features)
        self.out_X = nn.Parameter(X)
        self.out_Y = nn.Parameter(Y)
        self.out_bias = nn.Parameter(torch.zeros(self.out_features))
        self.out_gain = _TanhGain()

    @property
    def gamma(self) -> float:
        """Lipschitz bound of the network (stored in the state_dict as ``gamma_``)."""
        return self._gamma

    @staticmethod
    def _load_gamma(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """Adopts (and validates) the ``gamma`` of a loaded state_dict before it is copied."""
        value = state_dict.get(prefix + "gamma_")
        if value is None:
            return  # reported as a missing key by strict loading
        if not isinstance(value, Tensor) or value.numel() != 1:
            raise ValueError(f"{prefix}gamma_ must be a scalar tensor")
        module._gamma = _check_gamma(float(value))

    def _apply(self, fn, recurse=True):
        # gamma_ follows the device but stays float64 under .float() / .half(), and on
        # the CPU for backends without float64 (e.g. mps; it is only read as a float).
        # It is hidden from ``fn`` (None buffers are skipped, the key order is kept):
        # fn = t.to("mps") would fail on the float64 tensor.
        _apply_keeping_float64(self, "gamma_", fn, recurse, lambda: self.out_bias.device)
        return self

    def freeze(self) -> FrozenLipschitzMLP:
        """Solve-free snapshot with the same call signature (for export).

        Every forward of this module evaluates Cayley transforms with
        ``torch.linalg.solve``, which ONNX cannot express. The returned
        :class:`FrozenLipschitzMLP` wraps :meth:`to_sequential` (plain
        ``nn.Linear`` / activation layers), handles context and shapes like
        this module and computes the same function. It is a detached snapshot:
        later changes of the parameters are not reflected, and its own
        parameters do not require gradients.

        Raises:
            ValueError: if the merged weights are not finite (see
                :meth:`to_sequential`).
        """
        return FrozenLipschitzMLP(self)

    def _output_weight(self) -> Tensor:
        """``g * sqrt(gamma) * B_L`` of shape ``(out_features, hidden[-1])``."""
        _, B = _cayley(self.out_X, self.out_Y)
        return (self.out_gain.value() * math.sqrt(self.gamma)) * B

    def _input(self, x: Tensor, context: Optional[Tensor]) -> Tensor:
        B = x.shape[0]
        h = x.reshape(B, self.in_features)
        ctx = _prepare_context(context, self.context_dim, B, h)
        if ctx is not None:
            h = torch.cat([h, ctx], dim=1)
        return h

    def forward(self, x: Tensor, context: Optional[Tensor] = None) -> Tensor:
        """Evaluates the network.

        Args:
            x: ``(B, *in_shape)``.
            context: ``None``, a shared ``(context_dim,)`` / ``(1, context_dim)``
                vector or a batch ``(B, context_dim)``; ignored if
                ``context_dim == 0``, zeros if ``None``.

        Returns:
            ``(B, *out_shape)``.
        """
        B = x.shape[0]
        h = math.sqrt(self.gamma) * self._input(x, context)
        for layer in self.layers:
            h = layer(h)
        out = F.linear(h, self._output_weight(), self.out_bias)
        return out.reshape(B, *self.out_shape)

    def _lipschitz_upper_bound(self) -> float:
        return self.gamma * abs(float(self.out_gain.value().detach()))

    @torch.no_grad()
    def to_sequential(self) -> nn.Sequential:
        """Materializes the network as ``Linear -> act -> ... -> Linear`` (Eq. 8).

        The merged weights are ``W_0 = sqrt(2 gamma) Psi_0^{-1} B_0``,
        ``W_k = 2 Psi_k^{-1} B_k A_{k-1}^T Psi_{k-1}`` and
        ``W_L = g sqrt(2 gamma) B_L A_{L-1}^T Psi_{L-1}``. The result is a
        detached snapshot on the device and with the dtype of the parameters.
        It acts on the flattened joint input ``[x.reshape(B, -1), context]``
        (``(B, in_features + context_dim)``) and returns the flattened output
        ``(B, out_features)``; it is piecewise affine with ReLU / LeakyReLU and
        can be passed to linear-layer merging, MILP/SMT encoders or ONNX.
        Its parameters have ``requires_grad=False``: the snapshot is not meant
        to be trained (training it would void the certificate of
        :meth:`freeze`).

        Every merged weight has the form ``P * exp(E)`` (a matrix ``P`` and
        the exponents ``E``, e.g. ``E_ij = d_{k-1,j} - d_{k,i}``). It is
        computed in float64 and in log space, ``sign(P) exp(log|P| + E)``, so
        no intermediate overflows or underflows, and then cast to the dtype of
        the parameters. A coefficient above the largest finite value of that
        dtype is rejected (it would become ``inf``). Coefficients below the
        smallest normal number become subnormals or zero; this is accepted as
        long as the error it causes in a row, weighted with the input scale
        ``exp(-d_{k-1,j})`` of its column, stays below half an ulp of the
        row's largest contribution (ordinary rounding), and rejected
        otherwise, e.g. when a whole row lies below that number and would
        vanish, or when a coefficient underflows because its input is scaled
        up by a small ``d_{k-1,j}`` (see :meth:`_merge`). Exact zeros (e.g.
        the zero-initialized gain) are kept. For mps modules the float64 merge
        runs on the CPU.

        Returns:
            An ``nn.Sequential`` of ``nn.Linear`` and activation modules
            (activations are copies, independent of this module).

        Raises:
            ValueError: if a merged weight overflows ("not finite") in the
                dtype of the parameters (e.g. ``|d_{k-1} - d_k|`` above about
                88 in float32), although the unmerged network may still
                evaluate finitely; if a row of a merged weight loses more than
                rounding precision to underflow ("underflow", e.g. a float16
                output gain below about ``1e-3``); or if a bias is not finite.
        """
        s2 = math.sqrt(2.0)
        dtype, device = self.out_bias.dtype, self.out_bias.device
        mods = []
        prev = None  # (A, d) of the previous sandwich layer, float64
        i = 0

        def linear(P: Tensor, E: Tensor, bias: Tensor, col: Optional[Tensor] = None) -> nn.Linear:
            W = self._merge(P, E, dtype, i, col)
            if not torch.isfinite(bias).all():
                raise ValueError(f"bias of linear layer {i} is not finite")
            lin = nn.Linear(W.shape[1], W.shape[0], dtype=dtype, device=device)
            lin.weight.copy_(W)
            lin.bias.copy_(bias)
            return lin

        wd = _float64_device(device)  # float64 merge on the CPU for mps modules

        def f64(t: Tensor) -> Tensor:
            return t.detach().to(wd).double()

        for layer in self.layers:
            A, B = _cayley(f64(layer.X), f64(layer.Y))
            d = f64(layer.d)
            if prev is None:  # W_0 = sqrt(2 gamma) Psi_0^{-1} B_0
                P = (s2 * math.sqrt(self.gamma)) * B
                E = (-d)[:, None].expand_as(P)
            else:  # W_k = 2 Psi_k^{-1} B_k A_{k-1}^T Psi_{k-1}
                A_prev, d_prev = prev
                P = 2.0 * (B @ A_prev.T)
                E = d_prev[None, :] - d[:, None]
            # column exponents d_{k-1}: the inputs of W_k carry exp(-d_{k-1}) (see _merge)
            mods += [linear(P, E, layer.b, None if prev is None else prev[1]), copy.deepcopy(layer.act)]
            prev = (A, d)
            i += 1
        # W_L = g sqrt(2 gamma) B_L A_{L-1}^T Psi_{L-1}
        A_prev, d_prev = prev
        _, B_L = _cayley(f64(self.out_X), f64(self.out_Y))
        g = f64(self.out_gain.value())
        P = (s2 * math.sqrt(self.gamma)) * g * (B_L @ A_prev.T)
        E = d_prev[None, :].expand_as(P)
        mods.append(linear(P, E, self.out_bias, d_prev))
        seq = nn.Sequential(*mods)
        seq.requires_grad_(False)
        return seq

    @staticmethod
    def _merge(
        P: Tensor, E: Tensor, dtype: torch.dtype, index: int, col: Optional[Tensor] = None
    ) -> Tensor:
        """``P * exp(E)`` in log space (float64), cast to ``dtype``; rejects overflow and lossy underflow.

        Overflow: any coefficient above ``finfo(dtype).max`` is rejected.

        Underflow is judged per row ``i`` (one output unit) by the
        contribution of each coefficient, not by its size alone. ``col`` holds
        the column exponents ``c_j`` (``d_{k-1,j}`` for the merged weights
        ``W_k`` and ``W_L``; zero, the default, for ``W_0``, whose input is
        the data): the input of column ``j`` carries the factor ``exp(-c_j)``
        (the ``Psi_{k-1}^{-1}`` of the previous layer's pre-activation), so a
        coefficient that underflows because ``c_j`` is small multiplies a
        correspondingly large input. Coefficient and error are therefore
        rescaled by ``exp(-c_j)`` before they are compared: a coefficient
        ``w_ij`` below the smallest normal number ``tiny`` becomes a subnormal
        or zero with an absolute error of at most ``min(|w_ij|, tiny * eps / 2)``;
        the row is rejected if the sum of these errors times ``exp(-c_j)``
        exceeds ``eps / 2 * max_j |w_ij| exp(-c_j)``, i.e. half an ulp of
        the row's largest contribution, which ordinary rounding already costs.
        The input scales are taken as ``exp(-c_j)`` times a common factor;
        a bias of the previous layer can only enlarge the inputs of columns
        with large ``c_j``, whose coefficients are large, so it can make the
        test stricter but not more lenient. Thus small coefficients next to
        comparable large contributions (typical in float16, where ``tiny`` is
        6.1e-5) are accepted, while a row whose contributions all lie below
        ``tiny`` (it would vanish or keep no precision), or a coefficient that
        underflows because its input is scaled up, is rejected. Rows with
        ``P_i = 0`` (e.g. a zero gain) stay exactly zero.

        Raises:
            ValueError: if a coefficient is not finite in float64, a nonzero
                coefficient lies above ``finfo(dtype).max`` ("not finite"), or
                a row loses more than rounding precision to underflow
                ("underflows").
        """
        if not (torch.isfinite(P).all() and torch.isfinite(E).all()):
            raise ValueError(f"merged weights of linear layer {index} are not finite")
        nz = P != 0
        log_mag = torch.where(nz, torch.log(P.abs().where(nz, torch.ones_like(P))) + E, torch.zeros_like(P))
        fi = torch.finfo(dtype)
        if bool((nz & (log_mag > math.log(fi.max))).any()):
            raise ValueError(
                f"merged weights of linear layer {index} are not finite in {dtype} "
                "(the scales exp(d) of consecutive sandwich layers differ too much); "
                "convert the module to float64 before to_sequential() / freeze() / export"
            )
        log_tiny = math.log(fi.tiny)
        small = nz & (log_mag < log_tiny)
        if bool(small.any()):
            # Contributions (coefficient times input scale exp(-c_j)) relative to the
            # row's largest contribution, in log space, so nothing underflows in
            # float64 either, also for dtype=float64.
            shift = torch.zeros_like(log_mag) if col is None else col.to(log_mag)[None, :].expand_as(log_mag)
            if not torch.isfinite(shift).all():
                raise ValueError(f"merged weights of linear layer {index} are not finite")
            neg_inf = torch.full_like(log_mag, -math.inf)
            row_max = torch.where(nz, log_mag - shift, neg_inf).amax(dim=1, keepdim=True)  # -inf for zero rows
            log_err = torch.minimum(log_mag, torch.full_like(log_mag, log_tiny + math.log(fi.eps / 2)))
            rel_err = torch.where(small, torch.exp(log_err - shift - row_max), torch.zeros_like(log_mag)).sum(dim=1)
            bad = rel_err > fi.eps / 2
            if bool(bad.any()):
                row = int(bad.nonzero()[0, 0])
                raise ValueError(
                    f"merged weights of linear layer {index} underflow in {dtype}: row {row} would lose "
                    f"more than rounding precision of its largest contribution to coefficients below "
                    f"the smallest normal number {fi.tiny:.3g} (a tiny output "
                    "gain, or scales exp(d) of consecutive sandwich layers that differ too much); "
                    "convert the module to a wider dtype (float32 / float64) before "
                    "to_sequential() / freeze() / export"
                )
        W = torch.where(nz, torch.sign(P) * torch.exp(log_mag), torch.zeros_like(P))
        return W.to(dtype)


class FrozenLipschitzMLP(nn.Module):
    """Frozen, solve-free copy of a :class:`LipschitzMLP` (see :meth:`LipschitzMLP.freeze`).

    Holds the :meth:`LipschitzMLP.to_sequential` stack and applies it to the
    flattened joint input ``[x, context]``, with the same context handling and
    output shape as the original. Only standard ops (``Linear``, activation,
    ``cat``, ``reshape``), so it can be exported to ONNX. The certified bound
    of the original is kept for :func:`lipschitz_upper_bound`; it is stored
    in the state_dict (buffer ``bound_``, float64) together with the weights,
    which have ``requires_grad=False`` (training the snapshot would void the
    bound).
    """

    def __init__(self, net: LipschitzMLP):
        super().__init__()
        self.in_shape, self.out_shape = net.in_shape, net.out_shape
        self.in_features, self.out_features = net.in_features, net.out_features
        self.context_dim = net.context_dim
        self.piecewise_affine = net.piecewise_affine
        self.net = net.to_sequential()
        self.register_buffer(
            "bound_",
            torch.tensor(
                net._lipschitz_upper_bound(), dtype=torch.float64, device=_float64_device(net.out_bias.device)
            ),
        )
        self.train(net.training)
        self.register_load_state_dict_pre_hook(FrozenLipschitzMLP._check_loaded_bound)

    @staticmethod
    def _check_loaded_bound(
        module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        """Rejects a loaded ``bound_`` that is not finite or outside ``[0, gamma_max]``.

        A certified bound is ``gamma * |gain|`` with ``|gain| <= 1``. Only the range
        is checked: whether the loaded weights satisfy the loaded bound cannot be
        verified exactly, so the checkpoint must come from :meth:`LipschitzMLP.freeze`.
        """
        value = state_dict.get(prefix + "bound_")
        if value is None:
            return  # reported as a missing key by strict loading
        if not isinstance(value, Tensor) or value.numel() != 1:
            raise ValueError(f"{prefix}bound_ must be a scalar tensor")
        bound = float(value)
        hi = _GAMMA_RANGE[1]
        if not (math.isfinite(bound) and 0.0 <= bound <= hi):
            raise ValueError(f"{prefix}bound_ must be finite and in [0, {hi:g}], got {bound}")

    def _apply(self, fn, recurse=True):
        # bound_ follows the device but stays float64 (see LipschitzMLP._apply).
        _apply_keeping_float64(self, "bound_", fn, recurse, lambda: self.net[0].weight.device)
        return self

    def forward(self, x: Tensor, context: Optional[Tensor] = None) -> Tensor:
        B = x.shape[0]
        h = x.reshape(B, self.in_features)
        ctx = _prepare_context(context, self.context_dim, B, h)
        if ctx is not None:
            h = torch.cat([h, ctx], dim=1)
        return self.net(h).reshape(B, *self.out_shape)

    def _lipschitz_upper_bound(self) -> float:
        return float(self.bound_)


def freeze_conditioners(module: nn.Module) -> nn.Module:
    """Replaces every :class:`LipschitzMLP` inside ``module`` by its :meth:`~LipschitzMLP.freeze` snapshot.

    Used by :func:`cjd_flows.export.to_onnx`: the Cayley transforms of the
    sandwich layers need ``torch.linalg.solve``, which ONNX cannot express.

    Args:
        module: any module (flow, bijection, conditioner).

    Returns:
        ``module`` itself if it contains no :class:`LipschitzMLP`; otherwise a
        deep copy in which each one is replaced (``module`` is not modified).
        A conditioner shared by several submodules is replaced under every
        alias by one common snapshot.
    """
    if isinstance(module, LipschitzMLP):
        return module.freeze()
    if not any(isinstance(m, LipschitzMLP) for m in module.modules()):
        return module
    module = copy.deepcopy(module)
    # remove_duplicate=False: a conditioner shared by several couplings appears under
    # every alias path; each path gets the same snapshot, so sharing is preserved.
    targets = [(name, m) for name, m in module.named_modules(remove_duplicate=False) if isinstance(m, LipschitzMLP)]
    frozen = {}
    for name, m in targets:
        if id(m) not in frozen:
            frozen[id(m)] = m.freeze()
        parent_name, _, child = name.rpartition(".")
        setattr(module.get_submodule(parent_name), child, frozen[id(m)])
    return module


# --------------------------------------------------------------------------- ConvNet
_CONV = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}


class LayerNormChannels(nn.Module):
    """LayerNorm over the channel dimension of ``(B, C, *spatial)`` tensors."""

    def __init__(self, channels: int, spatial_ndim: int, eps: float = 1e-5):
        super().__init__()
        shape = (1, channels) + (1,) * spatial_ndim
        self.weight = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, unbiased=False, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class _ConvBlock(nn.Module):
    """Residual conv block.

    * plain:  ``h -> skip(h) + Conv_k(dropout(act(norm(h))))``
    * gated:  ``h -> skip(h) + val * sigmoid(gate)``, with
      ``[val, gate] = Conv_1(act(Conv_k(dropout(act(norm(h))))))`` (legacy GatedConvND).
    """

    def __init__(self, c_in, c_out, nd, k, dilation, activation, lip_act, residual, gated, norm, dropout, sn):
        super().__init__()
        Conv = _CONV[nd]
        pad = dilation * (k - 1) // 2
        wrap = _spectral_norm if sn else (lambda m: m)
        self.norm = LayerNormChannels(c_in, nd) if norm == "layernorm" else nn.Identity()
        self.act = activation
        self.lip_act = lip_act
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.gated = gated
        self.conv = wrap(Conv(c_in, c_out, k, padding=pad, dilation=dilation))
        self.gate_conv = wrap(Conv(c_out, 2 * c_out, 1)) if gated else None
        self.residual = residual
        self.proj = wrap(Conv(c_in, c_out, 1, bias=False)) if residual and c_in != c_out else None

    def forward(self, h: Tensor) -> Tensor:
        out = self.conv(self.drop(self.act(self.norm(h))))
        if self.gated:
            val, gate = self.gate_conv(self.act(out)).chunk(2, dim=1)
            out = val * torch.sigmoid(gate)
        if not self.residual:
            return out
        return out + (h if self.proj is None else self.proj(h))

    def bound(self) -> float:
        if self.gated:
            raise ValueError("Lipschitz bound is not available for gated blocks")
        inner = self.lip_act * _layer_bound(self.conv)
        if not self.residual:
            return inner
        return (1.0 if self.proj is None else _layer_bound(self.proj)) + inner


class ConvNet(nn.Module):
    """Residual N-D convolutional conditioner ``(B, C_in, *S) -> (B, C_out, *S)``.

    Architecture: ``Conv_k(C_in + ctx, h0)`` -> residual (optionally gated)
    blocks for every subsequent hidden width -> ``act`` -> zero-initialized
    ``Conv_k(h_last, C_out)``. All convolutions are stride 1 with "same"
    padding ``dilation * (k - 1) // 2`` (``kernel_size`` must be odd), so the
    spatial shape is preserved. The context is broadcast over space and
    appended as extra input channels.

    Args:
        in_channels: input channels.
        out_channels: output channels (exactly).
        spatial_ndim: number of spatial dims (1, 2 or 3).
        hidden: hidden channel widths (non-empty).
        kernel_size: odd kernel size.
        activation: activation name or module.
        context_dim: size of the context vector.
        gated: use gated blocks (``val * sigmoid(gate)``; not piecewise affine).
        norm: ``None`` or ``"layernorm"`` (channel LayerNorm, pre-norm).
        dropout: dropout probability inside blocks.
        spectral_norm: spectrally normalize all convolutions (torch normalizes
            the reshaped ``(C_out, C_in*K)`` kernel, which is *not* the operator
            norm; see :func:`lipschitz_upper_bound`). The output conv is then
            followed by a zero-initialized scalar gain.
        dilation: dilation of the ``k x k`` convolutions.
        residual: use skip connections.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        spatial_ndim: int = 2,
        hidden: Sequence[int] = (64, 64),
        kernel_size: int = 3,
        activation: Union[str, nn.Module] = "relu",
        context_dim: int = 0,
        gated: bool = False,
        norm: Optional[str] = None,
        dropout: float = 0.0,
        spectral_norm: bool = False,
        dilation: int = 1,
        residual: bool = True,
    ):
        super().__init__()
        if spatial_ndim not in _CONV:
            raise ValueError(f"spatial_ndim must be 1, 2 or 3, got {spatial_ndim}")
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd to preserve the spatial shape")
        if norm not in (None, "layernorm"):
            raise ValueError(f"norm must be None or 'layernorm', got {norm!r}")
        hidden = tuple(int(h) for h in hidden)
        if len(hidden) == 0 or any(h <= 0 for h in hidden):
            raise ValueError("hidden must be a non-empty sequence of positive ints")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.spatial_ndim = int(spatial_ndim)
        self.context_dim = int(context_dim)
        self.norm = norm
        self.gated = gated

        act, lip, pa = make_activation(activation)
        self._lip_act = lip
        self.piecewise_affine = bool(pa and norm is None and not gated)

        Conv = _CONV[spatial_ndim]
        pad = dilation * (kernel_size - 1) // 2
        wrap = _spectral_norm if spectral_norm else (lambda m: m)
        self.inp = wrap(Conv(self.in_channels + self.context_dim, hidden[0], kernel_size, padding=pad, dilation=dilation))
        self.blocks = nn.ModuleList(
            _ConvBlock(hidden[i - 1], hidden[i], spatial_ndim, kernel_size, dilation, act, lip, residual, gated, norm, dropout, spectral_norm)
            for i in range(1, len(hidden))
        )
        self.out_norm = LayerNormChannels(hidden[-1], spatial_ndim) if norm == "layernorm" else nn.Identity()
        self.out_act = act
        self.out = Conv(hidden[-1], self.out_channels, kernel_size, padding=pad, dilation=dilation)
        nn.init.zeros_(self.out.bias)
        if spectral_norm:
            self.out = _spectral_norm(self.out)
            self.out_gain = _ZeroGain()
        else:
            nn.init.zeros_(self.out.weight)
            self.out_gain = nn.Identity()

    def forward(self, x: Tensor, context: Optional[Tensor] = None) -> Tensor:
        B = x.shape[0]
        ctx = _prepare_context(context, self.context_dim, B, x)
        if ctx is not None:
            ctx = ctx.reshape(B, self.context_dim, *([1] * self.spatial_ndim)).expand(B, self.context_dim, *x.shape[2:])
            x = torch.cat([x, ctx], dim=1)
        h = self.inp(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_gain(self.out(self.out_act(self.out_norm(h))))

    def _lipschitz_upper_bound(self) -> float:
        if self.norm is not None:
            raise ValueError("Lipschitz bound is not available with normalization layers")
        bound = _layer_bound(self.inp)
        for blk in self.blocks:
            bound *= blk.bound()
        bound *= self._lip_act * _layer_bound(self.out)
        if isinstance(self.out_gain, _ZeroGain):
            bound *= abs(float(self.out_gain.gain.detach()))
        return bound


# --------------------------------------------------------------------------- MADE
class _MaskedLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, mask: Tensor):
        super().__init__(in_features, out_features)
        self.register_buffer("mask", mask.to(torch.get_default_dtype()))

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight * self.mask, self.bias)


class MADE(nn.Module):
    """Masked autoregressive MLP (Germain et al., 2015).

    Output ``i`` (for each of the ``out_multiplier`` output blocks) depends only
    on the inputs that precede dimension ``i`` in ``order``; the first
    dimension in the order receives a constant (bias, or context-dependent)
    output. The context (if any) enters every hidden unit of the first layer
    through an unmasked linear map. The output layer is zero-initialized.

    Args:
        features: number of input dimensions ``D``.
        hidden: hidden widths (non-empty).
        context_dim: size of the context vector.
        activation: activation name or module.
        order: ``None`` (identity order), ``"reverse"``, ``"random"`` or a
            permutation (``order[k]`` is the dimension at position ``k``).
        seed: seed for ``order="random"``.
        out_multiplier: number of outputs per input dimension. The output has
            shape ``(B, out_multiplier * D)``, block ``j`` occupying
            ``[:, j*D:(j+1)*D]``.

    Buffers:
        order: the permutation. degrees: ``degrees[d] = position of d + 1``.
    """

    def __init__(
        self,
        features: int,
        hidden: Sequence[int] = (256, 256),
        context_dim: int = 0,
        activation: Union[str, nn.Module] = "relu",
        order: Union[None, str, Sequence[int], Tensor] = None,
        seed: int = 0,
        out_multiplier: int = 1,
    ):
        super().__init__()
        D = int(features)
        hidden = tuple(int(h) for h in hidden)
        if len(hidden) == 0 or any(h <= 0 for h in hidden):
            raise ValueError("hidden must be a non-empty sequence of positive ints")
        self.features = D
        self.context_dim = int(context_dim)
        self.out_multiplier = int(out_multiplier)

        if order is None:
            perm = torch.arange(D)
        elif isinstance(order, str):
            if order == "reverse":
                perm = torch.arange(D - 1, -1, -1)
            elif order == "random":
                g = torch.Generator().manual_seed(seed)
                perm = torch.randperm(D, generator=g)
            else:
                raise ValueError(f"Unknown order '{order}'")
        else:
            perm = torch.as_tensor(order, dtype=torch.long)
            if sorted(perm.tolist()) != list(range(D)):
                raise ValueError("order must be a permutation of range(features)")
        degrees = torch.empty(D, dtype=torch.long)
        degrees[perm] = torch.arange(1, D + 1)
        self.register_buffer("order", perm)
        self.register_buffer("degrees", degrees)

        act, _, pa = make_activation(activation)
        self.act = act
        self.piecewise_affine = bool(pa)

        max_deg = max(D - 1, 1)
        layers = []
        deg_prev = degrees
        for w in hidden:
            deg_h = torch.arange(w) % max_deg + 1
            mask = (deg_h[:, None] >= deg_prev[None, :])
            layers.append(_MaskedLinear(len(deg_prev), w, mask))
            deg_prev = deg_h
        self.hidden_layers = nn.ModuleList(layers)
        deg_out = degrees.repeat(self.out_multiplier)
        self.out = _MaskedLinear(len(deg_prev), D * self.out_multiplier, deg_out[:, None] > deg_prev[None, :])
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.ctx = nn.Linear(self.context_dim, hidden[0], bias=False) if self.context_dim > 0 else None

    def forward(self, x: Tensor, context: Optional[Tensor] = None) -> Tensor:
        h = self.hidden_layers[0](x)
        ctx = _prepare_context(context, self.context_dim, x.shape[0], x)
        if ctx is not None:
            h = h + self.ctx(ctx)
        h = self.act(h)
        for layer in self.hidden_layers[1:]:
            h = self.act(layer(h))
        return self.out(h)

    def connectivity(self) -> Tensor:
        """Boolean ``(D * out_multiplier, D)`` matrix: may output ``i`` depend on input ``j``."""
        m = self.hidden_layers[0].mask
        for layer in list(self.hidden_layers[1:]) + [self.out]:
            m = layer.mask @ m
        return m > 0


# --------------------------------------------------------------------------- Jet / ViT
def sincos_pos_embed(embed_dim: int, grid_shape: Iterable[int]) -> Tensor:
    """Fixed sine-cosine positional embedding for an N-D token grid.

    The embedding dimension is split evenly across grid axes (sin/cos pairs);
    remainder dimensions are zero.

    Returns:
        Tensor of shape ``(prod(grid_shape), embed_dim)`` (float32).
    """
    grid_shape = tuple(int(s) for s in grid_shape)
    ndim = len(grid_shape)
    dim_per_axis = (embed_dim // ndim) // 2 * 2
    if dim_per_axis <= 0:
        raise ValueError(f"embed_dim={embed_dim} too small for {ndim} grid axes")
    coords = torch.meshgrid(*[torch.arange(s, dtype=torch.float64) for s in grid_shape], indexing="ij")
    embs = []
    omega = torch.arange(dim_per_axis // 2, dtype=torch.float64)
    omega = 1.0 / (10000.0 ** (omega / (dim_per_axis / 2)))
    for axis in range(ndim):
        angles = coords[axis].reshape(-1)[:, None] * omega[None, :]
        embs.append(torch.cat([angles.sin(), angles.cos()], dim=1))
    emb = torch.cat(embs, dim=1)
    if emb.shape[1] < embed_dim:
        emb = torch.cat([emb, emb.new_zeros(emb.shape[0], embed_dim - emb.shape[1])], dim=1)
    return emb.float()


class _TokenMLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, activation: Optional[nn.Module] = None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), activation if activation is not None else nn.GELU(), nn.Linear(d_hidden, d_out))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class _SelfAttention(nn.Module):
    """Multi-head self-attention with optional QK-RMSNorm, causal and key-padding masks."""

    def __init__(self, dim: int, num_heads: int, qk_norm: bool = True, causal: bool = False):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.causal = causal
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = nn.RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.head_dim) if qk_norm else nn.Identity()

    def forward(self, x: Tensor, padding_mask: Optional[Tensor] = None) -> Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if padding_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        else:
            mask = padding_mask.to(torch.bool)[:, None, None, :]
            if self.causal:
                mask = mask & torch.ones(N, N, dtype=torch.bool, device=x.device).tril()
            # every token may attend to itself (no fully-masked rows)
            mask = mask | torch.eye(N, dtype=torch.bool, device=x.device)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(out.transpose(1, 2).reshape(B, N, D))

    def step(self, x: Tensor, cache: dict) -> Tensor:
        """Incremental causal attention for new tokens ``x`` of shape ``(B, T, D)``.

        Keys and values of all earlier calls are kept in ``cache`` (a dict,
        empty on the first call), so the result equals rows ``P..P+T-1`` of a
        causal :meth:`forward` over the whole sequence (``P`` = cached length).
        """
        B, T, D = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if "k" in cache:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        cache["k"], cache["v"] = k, v
        mask = None
        if T > 1:
            P = k.shape[2] - T
            mask = torch.ones(T, P + T, dtype=torch.bool, device=x.device).tril(diagonal=P)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(out.transpose(1, 2).reshape(B, T, D))

    def step_static(self, x: Tensor, k_buf: Tensor, v_buf: Tensor, pos: Tensor) -> Tensor:
        """Single-token causal attention with preallocated key/value buffers.

        ``x`` is ``(B, 1, D)``, ``k_buf``/``v_buf`` are zero-initialized
        ``(B, num_heads, L, head_dim)`` buffers and ``pos`` is a long tensor of
        shape ``(1,)`` with the position of ``x``. The new key/value are written
        into the buffers in place and the query attends to positions ``<= pos``.
        All shapes are fixed, so a decoding loop can be compiled or captured as
        a CUDA graph. In-place writes: use without autograd only.
        """
        B, _, D = x.shape
        q, k, v = self.qkv(x).reshape(B, 1, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        k_buf.index_copy_(2, pos, k.to(k_buf.dtype))
        v_buf.index_copy_(2, pos, v.to(v_buf.dtype))
        mask = (torch.arange(k_buf.shape[2], device=x.device) <= pos).view(1, 1, 1, -1)
        out = F.scaled_dot_product_attention(q, k_buf.to(q.dtype), v_buf.to(q.dtype), attn_mask=mask)
        return self.proj(out.transpose(1, 2).reshape(B, 1, D))


class _JetBlock(nn.Module):
    """Pre-LN ViT block with adaLN-zero modulation (gates start closed -> identity)."""

    def __init__(self, dim, num_heads, mlp_ratio=4.0, qk_norm=True, causal=False, activation=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = _SelfAttention(dim, num_heads, qk_norm=qk_norm, causal=causal)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = _TokenMLP(dim, int(dim * mlp_ratio), dim, activation)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: Tensor, c: Tensor, padding_mask: Optional[Tensor] = None) -> Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).unsqueeze(1).chunk(6, dim=-1)
        x = x + g1 * self.attn(self.norm1(x) * (1 + sc1) + s1, padding_mask=padding_mask)
        return x + g2 * self.mlp(self.norm2(x) * (1 + sc2) + s2)

    def step(self, x: Tensor, c: Tensor, cache: dict) -> Tensor:
        """Incremental version of :meth:`forward` for causal blocks (see :meth:`_SelfAttention.step`)."""
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).unsqueeze(1).chunk(6, dim=-1)
        x = x + g1 * self.attn.step(self.norm1(x) * (1 + sc1) + s1, cache)
        return x + g2 * self.mlp(self.norm2(x) * (1 + sc2) + s2)

    def modulation(self, c: Tensor) -> Tuple[Tensor, ...]:
        """The six adaLN modulation tensors for context embedding ``c`` (each ``(B, 1, dim)``)."""
        return self.ada(c).unsqueeze(1).chunk(6, dim=-1)

    def step_static(self, x: Tensor, mod: Tuple[Tensor, ...], k_buf: Tensor, v_buf: Tensor, pos: Tensor) -> Tensor:
        """Single-token step with precomputed modulation (see :meth:`_SelfAttention.step_static`)."""
        s1, sc1, g1, s2, sc2, g2 = mod
        x = x + g1 * self.attn.step_static(self.norm1(x) * (1 + sc1) + s1, k_buf, v_buf, pos)
        return x + g2 * self.mlp(self.norm2(x) * (1 + sc2) + s2)


class JetConditioner(nn.Module):
    """ViT conditioner (Jet, Kolesnikov et al. 2024) with adaLN-zero context.

    Pipeline: patchify (strided conv / token chunking) -> fixed sin-cos
    positional embedding -> ``depth`` pre-LN blocks with QK-norm attention and
    adaLN-zero context modulation -> LayerNorm -> zero-initialized token-wise
    head -> unpatchify. Output is exactly zero at initialization.

    Topologies:
        * vector, ``in_dims == [D]``: chunked into tokens of ``token_size``
          entries (zero-padded). Output ``(B, out_dim)`` (default ``D``).
        * spatial, ``in_dims == [C, *spatial]`` (1-3 spatial dims): patches of
          side ``patch_size`` (must divide all spatial dims). Output
          ``(B, out_dim, *spatial)`` (default ``out_dim = C``).

    If ``context`` is ``None`` (or ``context_dim == 0``) a learned null
    embedding is used. Not piecewise affine.

    Args:
        in_dims: input event shape.
        patch_size: patch side length (spatial inputs).
        embed_dim: token width.
        depth: number of blocks.
        num_heads: attention heads.
        mlp_ratio: token MLP hidden width / embed_dim.
        context_dim: context size (``0``: unconditional). Note: the legacy
            default was ``1``; ``context=None`` still works with any value.
        token_size: entries per token (vector inputs).
        qk_norm: RMSNorm on per-head queries/keys.
        causal: causal attention over the token order.
        nonlinearity: token MLP activation (default GELU).
        grad_checkpointing: recompute block activations in backward.
        out_dim: output features (vector) / channels (spatial). New in v1.
    """

    piecewise_affine = False

    def __init__(
        self,
        in_dims: Iterable[int],
        patch_size: int = 4,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        context_dim: int = 0,
        token_size: int = 8,
        qk_norm: bool = True,
        causal: bool = False,
        nonlinearity: Optional[nn.Module] = None,
        grad_checkpointing: bool = False,
        out_dim: Optional[int] = None,
    ):
        super().__init__()
        in_dims = [int(d) for d in in_dims]
        if not 1 <= len(in_dims) <= 4:
            raise ValueError(f"Unsupported in_dims {in_dims}")
        self.in_dims = in_dims
        self.embed_dim = embed_dim
        self.context_dim = int(context_dim)
        self.grad_checkpointing = grad_checkpointing
        self.is_vector = len(in_dims) == 1

        if self.is_vector:
            d_in = in_dims[0]
            self.out_dim = int(out_dim) if out_dim is not None else d_in
            token_size = min(token_size, d_in)
            self.token_size = token_size
            n_tokens = math.ceil(d_in / token_size)
            self.n_pad = n_tokens * token_size - d_in
            self.out_token = math.ceil(self.out_dim / n_tokens)
            self.patch = nn.Linear(token_size, embed_dim)
            self.head = nn.Linear(embed_dim, self.out_token)
            grid_shape: Tuple[int, ...] = (n_tokens,)
        else:
            c_in, *spatial = in_dims
            rank = len(spatial)
            if any(s % patch_size for s in spatial):
                raise ValueError(f"patch_size {patch_size} must divide spatial dims {spatial}")
            self.out_dim = int(out_dim) if out_dim is not None else c_in
            self.patch_size = patch_size
            self.patch = _CONV[rank](c_in, embed_dim, kernel_size=patch_size, stride=patch_size)
            self.head = nn.Linear(embed_dim, self.out_dim * patch_size**rank)
            grid_shape = tuple(s // patch_size for s in spatial)
        self.grid_shape = grid_shape
        self.register_buffer("pos_embed", sincos_pos_embed(embed_dim, grid_shape).unsqueeze(0))

        self.ctx_embed = _TokenMLP(self.context_dim, embed_dim, embed_dim) if self.context_dim > 0 else None
        self.null_ctx = nn.Parameter(torch.zeros(embed_dim))
        self.blocks = nn.ModuleList(
            _JetBlock(embed_dim, num_heads, mlp_ratio, qk_norm, causal, nonlinearity) for _ in range(depth)
        )
        self.norm_out = nn.LayerNorm(embed_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @property
    def n_tokens(self) -> int:
        return math.prod(self.grid_shape)

    def _embed_context(self, context: Optional[Tensor], B: int, ref: Tensor) -> Tensor:
        if context is None or self.ctx_embed is None:
            return self.null_ctx.to(ref.dtype).unsqueeze(0).expand(B, -1)
        return self.ctx_embed(_prepare_context(context, self.context_dim, B, ref))

    def _tokenize(self, x: Tensor) -> Tensor:
        if self.is_vector:
            if self.n_pad:
                x = F.pad(x, (0, self.n_pad))
            tokens = self.patch(x.reshape(x.shape[0], -1, self.token_size))
        else:
            tokens = self.patch(x).flatten(2).transpose(1, 2)
        return tokens + self.pos_embed.to(tokens.dtype)

    def _untokenize(self, out: Tensor, B: int) -> Tensor:
        if self.is_vector:
            return out.reshape(B, -1)[:, : self.out_dim]
        _, *spatial = self.in_dims
        rank = len(spatial)
        p = self.patch_size
        out = out.reshape(B, *self.grid_shape, self.out_dim, *([p] * rank))
        perm = [0, 1 + rank]
        for axis in range(rank):
            perm += [1 + axis, 2 + rank + axis]
        return out.permute(*perm).reshape(B, self.out_dim, *spatial)

    def forward(self, x: Tensor, context: Optional[Tensor] = None, padding_mask: Optional[Tensor] = None) -> Tensor:
        """Args:
            x: ``(B, *in_dims)``.
            context: optional ``(B, context_dim)`` (or broadcastable single context).
            padding_mask: optional bool ``(B, n_tokens)``; True = valid token.
        """
        if self.is_vector and x.dim() == 3 and x.shape[-1] == 1:
            x = x.squeeze(-1)
        B = x.shape[0]
        tokens = self._tokenize(x)
        c = self._embed_context(context, B, tokens)
        for block in self.blocks:
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                tokens = torch.utils.checkpoint.checkpoint(block, tokens, c, padding_mask, use_reentrant=False)
            else:
                tokens = block(tokens, c, padding_mask=padding_mask)
        return self._untokenize(self.head(self.norm_out(tokens)), B)
