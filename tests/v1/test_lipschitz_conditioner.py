"""Tests of the sandwich-layer conditioner (Wang & Manchester, ICML 2023)."""

import copy
import importlib.util
import math
import warnings

import pytest
import torch
from torch import nn

from cjd_flows.bijections import MaskedAdditiveCoupling, SplitAdditiveCoupling
from cjd_flows.conditioners import (
    _GAMMA_RANGE,
    MLP,
    ElementwiseAffine,
    FrozenLipschitzMLP,
    LipschitzMLP,
    SandwichLayer,
    _cayley,
    freeze_conditioners,
    lipschitz_upper_bound,
)
from cjd_flows.core import Chain, Flow, StandardNormal
from cjd_flows.export import export_module
from cjd_flows.testing import check_bijection

DT = torch.float64


def perturb(module, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)
    return module


def set_gain(net, theta=3.0):
    with torch.no_grad():
        net.out_gain.theta.fill_(theta)
    return net


def jacobian_norm(f, v):
    """Exact spectral norm of the Jacobian of ``f`` (flat -> flat) at ``v`` (float64)."""
    J = torch.autograd.functional.jacobian(f, v)
    return float(torch.linalg.matrix_norm(J, ord=2))


# ------------------------------------------------------------------ Cayley / layer
def test_cayley_orthonormal_columns():
    g = torch.Generator().manual_seed(1)
    for n, m in [(3, 5), (7, 2), (4, 4)]:
        X = 10 * torch.randn(m, m, generator=g, dtype=DT)
        Y = 10 * torch.randn(n, m, generator=g, dtype=DT)
        A, B = _cayley(X, Y)
        assert A.shape == (m, m) and B.shape == (m, n)
        eye = torch.eye(m, dtype=DT)
        torch.testing.assert_close(A @ A.T + B @ B.T, eye, atol=1e-10, rtol=0)
        # independent check: the stacked Q = [A^T; B^T] has orthonormal columns
        Q = torch.cat([A.T, B.T], dim=0)
        torch.testing.assert_close(Q.T @ Q, eye, atol=1e-10, rtol=0)


@pytest.mark.parametrize("activation", ["relu", "leaky_relu", "tanh", "elu", nn.LeakyReLU(0.5)])
@pytest.mark.parametrize("widths", [(5, 8), (8, 3), (4, 4)])
def test_sandwich_layer_is_1_lipschitz(activation, widths):
    torch.manual_seed(0)
    layer = SandwichLayer(*widths, activation=activation).to(DT)
    perturb(layer, scale=2.0)
    with torch.no_grad():
        layer.d.mul_(3.0)  # strongly non-uniform Psi
    u = 3 * torch.randn(500, widths[0], dtype=DT)
    v = u + torch.randn(500, widths[0], dtype=DT) * torch.logspace(-4, 1, 500, dtype=DT)[:, None]
    with torch.no_grad():
        ratio = (layer(u) - layer(v)).norm(dim=1) / (u - v).norm(dim=1)
    assert float(ratio.max()) <= 1.0 + 1e-10
    for i in range(10):
        assert jacobian_norm(lambda x: layer(x[None])[0], u[i]) <= 1.0 + 1e-10


def test_sandwich_layer_weights_reproduce_forward():
    torch.manual_seed(0)
    layer = perturb(SandwichLayer(4, 6).to(DT))
    x = torch.randn(10, 4, dtype=DT)
    W_in, b, W_out = layer.weights()
    torch.testing.assert_close(layer(x), torch.relu(x @ W_in.T + b) @ W_out.T)


def test_sandwich_rejects_bad_activation_and_widths():
    for act in ["gelu", "silu", nn.GELU(), nn.LeakyReLU(2.0), nn.LeakyReLU(-0.1), nn.ELU(alpha=2.0), nn.Softplus()]:
        with pytest.raises(ValueError):
            SandwichLayer(3, 3, activation=act)
    with pytest.raises(ValueError):
        SandwichLayer(0, 3)


# ------------------------------------------------------------------ network bound
@pytest.mark.parametrize("gamma", [0.3, 1.0, 5.0])
@pytest.mark.parametrize("activation", ["relu", "tanh"])
def test_lipschitz_mlp_certified_bound(gamma, activation):
    torch.manual_seed(0)
    ctx = 2
    net = LipschitzMLP(4, 3, hidden=(9, 2, 7), gamma=gamma, activation=activation, context_dim=ctx).to(DT)
    perturb(net, scale=2.0)
    set_gain(net, 5.0)  # |g| ~ 1
    bound = lipschitz_upper_bound(net)
    assert bound == pytest.approx(gamma * math.tanh(float(net.out_gain.theta.detach())), rel=1e-12)
    assert bound <= gamma

    def f(v):  # joint input (x, context)
        return net(v[None, :4], v[None, 4:])[0]

    best = 0.0
    for _ in range(15):
        best = max(best, jacobian_norm(f, 3 * torch.randn(4 + ctx, dtype=DT)))
    assert 0 < best <= bound * (1 + 1e-10)
    # pairs, with distances over several orders of magnitude
    x = 3 * torch.randn(400, 4, dtype=DT)
    c = torch.randn(400, ctx, dtype=DT)
    dx = torch.randn(400, 4, dtype=DT) * torch.logspace(-3, 1, 400, dtype=DT)[:, None]
    dc = torch.randn(400, ctx, dtype=DT) * 0.1
    with torch.no_grad():
        num = (net(x, c) - net(x + dx, c + dc)).norm(dim=1)
    den = torch.cat([dx, dc], dim=1).norm(dim=1)
    assert float((num / den).max()) <= bound * (1 + 1e-10)


def test_bound_tighter_than_spectral_norm_mlp():
    """The certified bound is ``gamma``; the spectral-norm baseline's bound is reported for comparison."""
    torch.manual_seed(0)
    sand = set_gain(perturb(LipschitzMLP(5, 5, hidden=(32, 32), gamma=1.0).to(DT)), 10.0)
    base = MLP(5, 5, hidden=(32, 32), spectral_norm=True).double()
    with torch.no_grad():
        base.out_gain.gain.fill_(1.0)
        for _ in range(50):  # converge the spectral-norm power iteration
            base(torch.randn(4, 5, dtype=DT))
    base.eval()
    b_sand, b_base = lipschitz_upper_bound(sand), lipschitz_upper_bound(base)
    emp_sand = max(jacobian_norm(lambda v: sand(v[None])[0], torch.randn(5, dtype=DT)) for _ in range(10))
    emp_base = max(jacobian_norm(lambda v: base(v[None])[0], torch.randn(5, dtype=DT)) for _ in range(10))
    print(f"sandwich: bound {b_sand:.3f}, empirical {emp_sand:.3f}; spectral-norm MLP: bound {b_base:.3f}, empirical {emp_base:.3f}")
    assert b_sand == pytest.approx(1.0, abs=1e-6)
    assert emp_sand <= b_sand * (1 + 1e-10)
    assert emp_base <= b_base * (1 + 1e-9)
    # the residual spectral-norm MLP with gain 1 only certifies ~ (1 + 1) * 1 = 2
    assert b_base > b_sand


# ------------------------------------------------------------------ zero init / training
def test_zero_init_identity_and_gradient():
    torch.manual_seed(0)
    net = LipschitzMLP(4, 4, hidden=(8, 8), context_dim=2)
    x = torch.randn(6, 4)
    out = net(x, torch.randn(6, 2))
    assert torch.equal(out, torch.zeros_like(out))
    assert lipschitz_upper_bound(net) == 0.0
    coupling = MaskedAdditiveCoupling((4,), net, mask="checkerboard")
    assert torch.equal(coupling(x), x)
    loss = (net(x) - 1.0).square().mean()
    loss.backward()
    assert net.out_gain.theta.grad is not None and float(net.out_gain.theta.grad.abs()) > 0


def test_gain_bounded_after_aggressive_training():
    torch.manual_seed(0)
    gamma = 2.0
    net = LipschitzMLP(3, 3, hidden=(16, 16), gamma=gamma, context_dim=1).to(DT)
    opt = torch.optim.Adam(net.parameters(), lr=0.5)  # large, bounded steps
    x = torch.randn(64, 3, dtype=DT)
    c = torch.randn(64, 1, dtype=DT)
    target = 100 * torch.randn(64, 3, dtype=DT)  # needs a much larger Lipschitz constant
    for _ in range(50):
        opt.zero_grad()
        (net(x, c) - target).square().mean().backward()
        opt.step()
    assert all(torch.isfinite(p).all() for p in net.parameters())
    assert abs(float(torch.tanh(net.out_gain.theta))) <= 1.0
    bound = lipschitz_upper_bound(net)
    assert bound <= gamma
    emp = max(jacobian_norm(lambda v: net(v[None, :3], v[None, 3:])[0], torch.randn(4, dtype=DT)) for _ in range(10))
    assert emp <= bound * (1 + 1e-10)


# ------------------------------------------------------------------ couplings
def _flow_parts(ctx=0, gamma=1.0, seed=0):
    torch.manual_seed(seed)
    masked = MaskedAdditiveCoupling((6,), LipschitzMLP(6, 6, hidden=(10, 10), gamma=gamma, context_dim=ctx), mask="checkerboard")
    split = SplitAdditiveCoupling(
        (6,), lambda sa, sb: LipschitzMLP(sa, sb, hidden=(10,), gamma=gamma, context_dim=ctx), split="channel", parity=1
    )
    for b in (masked, split):
        set_gain(perturb(b.conditioner, scale=1.0, seed=seed), 2.0)
    return masked, split


@pytest.mark.parametrize("ctx", [0, 2])
def test_check_bijection_couplings(ctx):
    for b in _flow_parts(ctx):
        b = b.to(DT)
        x = torch.randn(16, 6, dtype=DT)
        context = torch.randn(16, ctx, dtype=DT) if ctx else None
        check_bijection(b, x, context=context)
        assert float(b.log_abs_det()) == 0.0
        assert b.piecewise_affine and b.volume_preserving


@pytest.mark.parametrize("gamma", [0.5, 3.0])
def test_coupling_bi_lipschitz(gamma):
    for b in _flow_parts(gamma=gamma):
        b = b.to(DT)
        assert lipschitz_upper_bound(b.conditioner) <= gamma
        L = 1.0 + gamma
        x = 3 * torch.randn(500, 6, dtype=DT)
        y = x + torch.randn(500, 6, dtype=DT) * torch.logspace(-3, 1, 500, dtype=DT)[:, None]
        with torch.no_grad():
            d = (x - y).norm(dim=1)
            fwd = (b(x) - b(y)).norm(dim=1) / d
            inv = (b.inverse(x) - b.inverse(y)).norm(dim=1) / d
        for r in (fwd, inv):
            assert float(r.max()) <= L * (1 + 1e-10)
            assert float(r.min()) >= 1 / L * (1 - 1e-10)


def test_float32_round_trip_at_default_gamma():
    for b in _flow_parts(gamma=1.0):
        x = 3 * torch.randn(256, 6)
        with torch.no_grad():
            err = (b.inverse(b(x)) - x).abs().max()
        assert float(err) < 1e-5


def test_float32_round_trip_at_max_gamma():
    """Review #2: at the largest allowed gamma the float32 round trip is still accurate."""
    gamma = _GAMMA_RANGE[1]
    for seed in range(3):
        torch.manual_seed(seed)
        coupling = MaskedAdditiveCoupling((6,), LipschitzMLP(6, 6, hidden=(32, 32), gamma=gamma))
        set_gain(perturb(coupling.conditioner, seed=seed), 5.0)
        x = 3 * torch.randn(512, 6)
        with torch.no_grad():
            y = coupling(x)
            err = (coupling.inverse(y) - x).abs().max()
        assert float(err) < 1e-4
        # and the log-determinant (0) agrees with slogdet of the float64 Jacobian
        c64 = coupling.double()
        J = torch.autograd.functional.jacobian(lambda v, c=c64: c(v[None])[0], x[0].double())
        assert float(torch.linalg.slogdet(J)[1]) == pytest.approx(0.0, abs=1e-10)
        assert float(c64.log_abs_det()) == 0.0


def test_piecewise_affine_flags():
    assert LipschitzMLP(3, 3, hidden=(4,)).piecewise_affine
    assert LipschitzMLP(3, 3, hidden=(4,), activation="leaky_relu").piecewise_affine
    assert not LipschitzMLP(3, 3, hidden=(4,), activation="tanh").piecewise_affine
    c = MaskedAdditiveCoupling((3,), LipschitzMLP(3, 3, hidden=(4,), activation="tanh"))
    assert not c.piecewise_affine


# ------------------------------------------------------------------ export
@pytest.mark.parametrize("activation", ["relu", "leaky_relu"])
@pytest.mark.parametrize("hidden", [(7,), (5, 9, 4)])
def test_to_sequential_reproduces_output(activation, hidden):
    torch.manual_seed(0)
    net = LipschitzMLP((2, 3), (3, 2), hidden=hidden, gamma=2.5, activation=activation, context_dim=2).to(DT)
    set_gain(perturb(net), 0.7)
    seq = net.to_sequential()
    assert all(isinstance(m, (nn.Linear, ElementwiseAffine, nn.ReLU, nn.LeakyReLU)) for m in seq)
    # input scale sqrt(gamma), then W_in, act, W_out per layer, then the output layer
    assert isinstance(seq[0], ElementwiseAffine) and sum(isinstance(m, ElementwiseAffine) for m in seq) == 1
    assert sum(isinstance(m, nn.Linear) for m in seq) == 2 * len(hidden) + 1
    for k, layer in enumerate(net.layers):  # the live per-layer weights, unmerged
        W_in, b, W_out = layer.weights()
        torch.testing.assert_close(seq[1 + 3 * k].weight, W_in.detach(), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(seq[1 + 3 * k].bias, b.detach())
        torch.testing.assert_close(seq[3 + 3 * k].weight, W_out.detach(), atol=1e-12, rtol=1e-12)
    x = torch.randn(20, 2, 3, dtype=DT)
    c = torch.randn(20, 2, dtype=DT)
    with torch.no_grad():
        ref = net(x, c).reshape(20, -1)
        out = seq(torch.cat([x.reshape(20, -1), c], dim=1))
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=1e-10)
    assert seq[0].scale.dtype == DT and seq[1].weight.dtype == DT
    assert not any(p.requires_grad and p.grad_fn is not None for p in seq.parameters())


def test_to_sequential_float32():
    torch.manual_seed(0)
    net = set_gain(perturb(LipschitzMLP(3, 3, hidden=(6, 6), gamma=1.0)), 1.0)
    seq = net.to_sequential()
    assert seq[0].scale.dtype == torch.float32 and seq[1].weight.dtype == torch.float32
    x = torch.randn(8, 3)
    with torch.no_grad():
        torch.testing.assert_close(seq(x), net(x), atol=1e-5, rtol=1e-5)


def _solve_ops(module, *args):
    """Names of linalg-solve ops in the core-ATen graph of ``module(*args)`` (torch.export)."""
    ep = torch.export.export(module, args).run_decompositions()
    return [str(n.target) for n in ep.graph.nodes if n.op == "call_function" and "solve" in str(n.target)]


@pytest.mark.parametrize("ctx", [0, 2])
def test_flow_export_freezes_conditioners(ctx):
    """Review #1: the export wrapper of a flow with sandwich conditioners has no linalg.solve."""
    masked, split = _flow_parts(ctx=ctx)
    flow = Flow(Chain(masked, split), StandardNormal((6,)), context_dim=ctx).to(DT).eval()
    x = 2 * torch.randn(7, 6, dtype=DT)
    c = torch.randn(7, ctx, dtype=DT) if ctx else None
    args = (x, c) if ctx else (x,)
    # the live flow does contain solves (that is what ONNX cannot express)
    assert _solve_ops(export_module(flow, "forward", freeze_linear=False), *args)
    for mode in ("log_prob", "forward", "inverse"):
        wrapper = export_module(flow, mode, freeze_linear=True)
        assert not any(isinstance(m, LipschitzMLP) for m in wrapper.bijection.modules())
        assert sum(isinstance(m, FrozenLipschitzMLP) for m in wrapper.bijection.modules()) == 2
        assert _solve_ops(wrapper, *args) == []
        ref = export_module(flow, mode, freeze_linear=False)
        with torch.no_grad():
            torch.testing.assert_close(wrapper(*args), ref(*args), atol=1e-12, rtol=1e-10)
    with torch.no_grad():
        torch.testing.assert_close(export_module(flow, "log_prob", freeze_linear=True)(*args), flow.log_prob(x, c))
    # the original flow is untouched
    assert isinstance(flow.bijection.bijections[0].conditioner, LipschitzMLP)


def test_freeze_conditioners_contract():
    torch.manual_seed(0)
    net = set_gain(perturb(LipschitzMLP((2, 3), (3, 2), hidden=(5, 4), gamma=3.0, context_dim=2).to(DT)), 1.5)
    frozen = net.freeze()
    assert freeze_conditioners(net).__class__ is FrozenLipschitzMLP
    assert lipschitz_upper_bound(frozen) == lipschitz_upper_bound(net)
    assert frozen.piecewise_affine == net.piecewise_affine
    x = torch.randn(4, 2, 3, dtype=DT)
    c = torch.randn(2, dtype=DT)
    for ctx in (None, c, c[None], c.expand(4, 2)):
        with torch.no_grad():
            torch.testing.assert_close(frozen(x, ctx), net(x, ctx), atol=1e-12, rtol=1e-10)
    plain = MLP(3, 3, hidden=(4,))
    assert freeze_conditioners(plain) is plain  # nothing to freeze: no copy


@pytest.mark.skipif(importlib.util.find_spec("onnx") is None, reason="onnx not installed")
def test_to_onnx_flow_with_sandwich_conditioners(tmp_path):
    pytest.importorskip("onnxruntime")
    from cjd_flows.export import to_onnx, verify_onnx

    flow = Flow(Chain(*_flow_parts()), StandardNormal((6,))).eval()
    x = torch.randn(5, 6)
    for mode in ("log_prob", "inverse"):
        path = to_onnx(flow, tmp_path / f"{mode}.onnx", mode=mode)
        verify_onnx(flow, path, x)


@pytest.mark.skipif(importlib.util.find_spec("onnx") is None, reason="onnx not installed")
def test_to_onnx_conditional_flow_dynamic_batch(tmp_path):
    """Review PR #151 #3: a graph traced with batch 1 runs with a larger batch and (B, c) context."""
    pytest.importorskip("onnxruntime")
    from cjd_flows.export import to_onnx, verify_onnx

    flow = Flow(Chain(*_flow_parts(ctx=2)), StandardNormal((6,)), context_dim=2).eval()
    x, c = torch.randn(9, 6), torch.randn(9, 2)
    for mode in ("log_prob", "inverse"):
        path = to_onnx(flow, tmp_path / f"{mode}.onnx", mode=mode, batch_size=1)
        verify_onnx(flow, path, x, context=c)


def _shared_context(c, B):
    from cjd_flows.conditioners import _prepare_context

    return _prepare_context(c, 2, B, torch.zeros(B, 1, dtype=DT))


def test_prepare_context_traced_with_batch_one():
    """Review PR #151 #3: tracing with a batch-1 context must not bake in ``reshape(1, c)``."""
    torch.manual_seed(0)
    net = set_gain(perturb(LipschitzMLP(3, 2, hidden=(5,), context_dim=2).to(DT)), 1.0)
    frozen = net.freeze().eval()
    # the TorchScript tracer behind the legacy ONNX exporter (public name removed in newer torch)
    trace = getattr(torch.jit, "trace", None) or getattr(getattr(torch.jit, "_trace", None), "trace", None)
    if trace is None:
        pytest.skip("no TorchScript tracer in this torch version")
    for module in (net, frozen):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            traced = trace(module, (torch.randn(1, 3, dtype=DT), torch.randn(1, 2, dtype=DT)), check_trace=False)
        x, c =torch.randn(6, 3, dtype=DT), torch.randn(6, 2, dtype=DT)
        with torch.no_grad():
            torch.testing.assert_close(traced(x, c), net(x, c))
    # the three context layouts still broadcast (and wrong batch sizes still fail)
    c = torch.randn(2, dtype=DT)
    full = c.expand(4, 2)
    for ctx in (c, c[None], full):
        torch.testing.assert_close(_shared_context(ctx, 4), full)
    with pytest.raises(RuntimeError):
        _shared_context(torch.randn(3, 2, dtype=DT), 4)


def _two_scalar_layers(d0, d1):
    """Two scalar hidden layers, zero biases, scales exp(d0), exp(d1) (float32)."""
    net = LipschitzMLP(1, 1, hidden=(1, 1), gamma=1.0)
    with torch.no_grad():
        for layer, d in zip(net.layers, (d0, d1)):
            layer.X.zero_()
            layer.Y.fill_(-0.5)
            layer.d.fill_(d)
            layer.b.zero_()
        net.out_gain.theta.fill_(1.0)
    return net


def _mixed_scale_net(d0, d1):
    """hidden=(2, 1): first layer scales exp(d0) per unit, second exp(d1); zero biases, gain tanh(1)."""
    net = LipschitzMLP(1, 1, hidden=(2, 1), gamma=1.0)
    with torch.no_grad():
        for layer, d in zip(net.layers, (d0, d1)):
            layer.X.zero_()
            layer.Y.fill_(-0.5)
            layer.d.copy_(torch.tensor(d))
            layer.b.zero_()
        net.out_X.zero_()
        net.out_Y.fill_(-0.5)
        net.out_gain.theta.fill_(1.0)
    return net


def _huge_bias_net():
    """Review PR #151 (3rd round) #2: the first-layer bias 1e35 makes the activation of unit 0
    huge; the coefficient exp(-60 - 60) * 1.6e-8 that a merge drops multiplies it, so the
    merged snapshot output 0 while the live output is about 14.49 (all intermediates finite)."""
    net = LipschitzMLP(1, 1, hidden=(2, 1), gamma=1.0)
    with torch.no_grad():
        l0, l1 = net.layers
        l0.X.zero_()
        l0.Y.zero_()
        l0.d.copy_(torch.tensor([-60.0, 0.0]))
        l0.b.copy_(torch.tensor([1e35, 0.0]))
        l1.X.zero_()
        l1.Y.copy_(torch.tensor([[-1e-8], [-0.5]]))
        l1.d.fill_(60.0)
        l1.b.zero_()
        net.out_X.zero_()
        net.out_Y.fill_(-0.5)
        net.out_bias.zero_()
        net.out_gain.theta.fill_(1.0)
    return net


def _small_cayley_net(a, n_in=1, b=1e13):
    """Internal review (4th round): hidden=(1,), Cayley entry A = a (small), d = 60, bias b.

    With n_in = 1 and b = 1e13 the live layer computes (sqrt(2) a exp(60)) * 1e13, about
    1.6e36, finite in float32; a separate scaling exp(60) * 1e13 = 1.1e39 overflows first.
    With n_in = 2, b = 0 and inputs near -2.5e38, the live W_in = sqrt(2) exp(-60) B keeps
    the pre-activation finite (about 4e12); a separate sqrt(2) B h = 5e38 overflows first."""
    net = LipschitzMLP(n_in, n_in, hidden=(1,), gamma=1.0)
    with torch.no_grad():
        (layer,) = net.layers
        layer.X.zero_()
        # Z = n_in y^2 = (1 - a) / (1 + a)  =>  A = (1 - Z) / (1 + Z) = a, B_j = -y (1 + a)
        layer.Y.fill_(math.sqrt((1 - a) / (n_in * (1 + a))))
        layer.d.fill_(60.0)
        layer.b.fill_(b)
        net.out_X.zero_()
        net.out_Y.fill_(-0.5)
        net.out_bias.zero_()
        net.out_gain.theta.fill_(1.0)
    return net


# (builder, inputs): the extreme cases of the earlier review threads of PR #151
_EXTREME = {
    "A=1e-3,d=60,b=1e13": (lambda: _small_cayley_net(1e-3), [[0.0], [1e-3], [-2.0]]),
    "A=1e-4,d=60,b=1e13": (lambda: _small_cayley_net(1e-4), [[0.0], [1e-3], [-2.0]]),
    "A=1e-3,d=60,|x|=2.5e38": (
        lambda: _small_cayley_net(1e-3, n_in=2, b=0.0),
        [[-2.5e38, -2.5e38], [-1e38, -2e38], [-3e38, 0.0]],
    ),
    "d=(50,-50)": (lambda: _two_scalar_layers(50.0, -50.0), [[0.3], [-0.2], [1.0]]),
    "d=(60,-60)": (lambda: _two_scalar_layers(60.0, -60.0), [[0.3], [-0.2], [1.0]]),
    "d=(-60,60)": (lambda: _two_scalar_layers(-60.0, 60.0), [[1.0], [0.5], [-0.2]]),
    "d=(40,40)": (lambda: _two_scalar_layers(40.0, 40.0), [[0.3], [-0.2], [1.0]]),
    "d=([-60,0],60)": (lambda: _mixed_scale_net([-60.0, 0.0], [60.0]), [[0.5], [0.25], [1.0]]),
    "bias=1e35": (_huge_bias_net, [[0.0], [1e-3], [-2.0]]),
}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("case", list(_EXTREME))
def test_snapshot_matches_live_at_extreme_scales(case, dtype):
    """Review PR #151 (3rd round) and internal review (4th round): the snapshot uses the
    per-layer weights of the live forward pass, so it agrees with the live network for
    extreme d in float32 and float64 (a cross-layer merge overflowed, underflowed or dropped
    terms; separate scales exp(+-d) overflowed where a small Cayley entry kept it finite)."""
    build, xs = _EXTREME[case]
    torch.manual_seed(0)
    net = build()
    ref_net = copy.deepcopy(net).double()
    net = net.to(dtype)
    x = torch.tensor(xs, dtype=dtype)
    rtol = 1e-5 if dtype == torch.float32 else 1e-12
    atol = 1e-6 * rtol
    with torch.no_grad():
        ref = ref_net(x.double())
        live = net(x)
        seq = net.to_sequential()
        out_s, out_f = seq(x), net.freeze()(x)
    assert torch.isfinite(live).all() and ref.abs().max() > 0.1
    torch.testing.assert_close(live.double(), ref, rtol=rtol, atol=atol)  # the live network is fine
    for out in (out_s, out_f):
        assert out.dtype == dtype
        torch.testing.assert_close(out, live, rtol=rtol, atol=atol)
    assert any(isinstance(m, ElementwiseAffine) for m in seq)
    # the coupling path (freeze_conditioners, used by to_onnx) agrees too
    coupling = SplitAdditiveCoupling((2 * x.shape[1],), lambda a, b: build(), split="channel").to(dtype)
    frozen_c = freeze_conditioners(coupling)
    x2 = torch.cat([x, x], dim=1)
    with torch.no_grad():
        torch.testing.assert_close(frozen_c(x2), coupling(x2), rtol=rtol, atol=atol)


def test_huge_bias_snapshot_value():
    """The bias-1e35 example of the review: live and snapshot both give about 14.49 in float32."""
    net = _huge_bias_net()
    x = torch.zeros(1, 1)
    with torch.no_grad():
        assert float(net(x)) == pytest.approx(14.4864, rel=1e-4)
        assert float(net.freeze()(x)) == pytest.approx(14.4864, rel=1e-4)


def test_to_sequential_rejects_non_finite_weight():
    """A weight that is not finite in the parameter dtype raises ValueError (float16:
    W_out = sqrt(2) 0.6 exp(12) > 65504); the live float16 weights overflow there as well."""
    net = _two_scalar_layers(12.0, 0.0).half()
    with torch.no_grad():
        assert not torch.isfinite(net.layers[0].weights()[2]).all()
    with pytest.raises(ValueError, match=r"weight of layer 0 .*not finite in torch.float16"):
        net.to_sequential()
    with pytest.raises(ValueError, match="not finite"):
        net.freeze()
    seq = _two_scalar_layers(12.0, 0.0).to_sequential()  # float32 is fine
    assert all(torch.isfinite(p).all() for p in seq.parameters())


def test_snapshot_finite_where_live_weights_finite():
    """Internal review (4th round): exp(60) * 1e13 overflows float32, but the live layer
    multiplies exp(60) with the Cayley entry 1e-3 first; the snapshot must do the same."""
    net = _small_cayley_net(1e-3)
    x = torch.zeros(1, 1)
    with torch.no_grad():
        live = float(net(x))
        assert math.isfinite(live) and live == pytest.approx(9.840e35, rel=1e-3)
        assert torch.isfinite(torch.exp(torch.tensor(60.0)) * 1e13).item() is False
        for snap in (net.to_sequential(), net.freeze()):
            assert float(snap(x)) == pytest.approx(live, rel=1e-5)


def test_snapshot_state_dict_round_trip_and_buffers():
    """Maintainer direction 1: the (input) scale is a buffer saved in the state_dict; a
    snapshot loads another one's state_dict and then computes its function; nothing is
    trainable."""
    a = _mixed_scale_net([-60.0, 0.0], [60.0]).freeze()
    b = _huge_bias_net().freeze()  # same architecture, different function
    sd = a.state_dict()
    scale_keys = [k for k in sd if k.endswith(".scale")]
    assert scale_keys == ["net.0.scale"] and "bound_" in sd
    assert [n for n, p in a.named_parameters() if p.requires_grad] == []
    assert all(not isinstance(m, ElementwiseAffine) or not list(m.parameters(recurse=False)) for m in a.modules())
    x = torch.tensor([[0.5], [0.25], [1.0]])
    with torch.no_grad():
        assert not torch.allclose(b(x), a(x))
        b.load_state_dict(sd)
        torch.testing.assert_close(b(x), a(x), rtol=0, atol=0)
    # and the scales follow dtype conversion
    assert all(m.scale.dtype == torch.float64 for m in a.double().modules() if isinstance(m, ElementwiseAffine))


def test_elementwise_affine_validates_shapes():
    with pytest.raises(ValueError):
        ElementwiseAffine(torch.ones(2, 2))
    with pytest.raises(ValueError):
        ElementwiseAffine(torch.ones(2), torch.ones(3))
    m = ElementwiseAffine(torch.tensor([2.0, 3.0]), torch.tensor([1.0, -1.0]))
    torch.testing.assert_close(m(torch.ones(4, 2)), torch.tensor([[3.0, 2.0]]).expand(4, 2))
    assert "shift" not in ElementwiseAffine(torch.ones(2)).state_dict()


def test_cayley_float32_large_Y_not_singular():
    """Review PR #151 (2nd round) #1: in float32, I + Y^T Y with Y = [[4096, 4096]] rounds to a
    rank-one matrix; the transform must still be exact (float64 working precision)."""
    X = torch.zeros(2, 2)
    Y = torch.tensor([[4096.0, 4096.0]])
    A, B = _cayley(X, Y)
    assert A.dtype == torch.float32 and B.dtype == torch.float32
    A64, B64 = _cayley(X.double(), Y.double())
    torch.testing.assert_close(A.double(), A64, atol=1e-6, rtol=0)
    torch.testing.assert_close(B.double(), B64, atol=1e-6, rtol=0)
    Q = torch.cat([A.T, B.T], dim=0)
    torch.testing.assert_close(Q.T @ Q, torch.eye(2), atol=1e-6, rtol=0)
    # the layer evaluates, has gradients and stays 1-Lipschitz
    layer = SandwichLayer(1, 2)
    with torch.no_grad():
        layer.X.zero_()
        layer.Y.copy_(Y)
    u = torch.tensor([[0.3], [-1.2], [2.0]], requires_grad=True)
    out = layer(u)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(layer.Y.grad).all() and torch.isfinite(u.grad).all()
    with torch.no_grad():
        h = layer(u)
        dist_in = torch.cdist(u, u)
        dist_out = torch.cdist(h, h)
        assert (dist_out <= dist_in * (1 + 1e-5) + 1e-6).all()


def test_freeze_float16_default_init():
    """Internal review A: a float16 snapshot of a 256-wide network (weights with entries below
    finfo(float16).tiny) freezes and matches the float64 network within float16 tolerance."""
    torch.manual_seed(0)
    net = set_gain(LipschitzMLP(8, 8, hidden=(256, 256)), 1.0)
    net64 = LipschitzMLP(8, 8, hidden=(256, 256)).double()
    net64.load_state_dict(net.state_dict())
    half = net.half()
    seq = half.to_sequential()
    assert all(lin.weight.dtype == torch.float16 for lin in seq if isinstance(lin, nn.Linear))
    frozen = half.freeze()
    x = torch.randn(16, 8, dtype=torch.float64)
    with torch.no_grad():
        ref = net64(x)
        out = frozen(x.half()).double()
    assert ref.abs().max() > 0.05
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=1e-2)


def test_float16_tiny_gain_snapshot_matches_live():
    """A float16 output gain of 1e-5 (output weight entries below finfo(float16).tiny) is no
    longer rejected: the snapshot computes what the live float16 network computes."""
    torch.manual_seed(0)
    net = set_gain(perturb(LipschitzMLP(3, 2, hidden=(16,))), 1e-5).half()
    x = torch.randn(8, 3).half()
    with torch.no_grad():
        torch.testing.assert_close(net.freeze()(x), net(x), rtol=2e-2, atol=1e-6)


def test_float64_work_on_cpu_for_mps(monkeypatch):
    """Internal review B: backends without float64 (mps) do the float64 Cayley solve and the
    snapshot's float64 work on the CPU; other devices keep their own device."""
    from cjd_flows import conditioners as C

    assert C._float64_device(torch.device("mps")) == torch.device("cpu")
    assert C._float64_device(torch.device("mps:0")) == torch.device("cpu")
    assert C._float64_device(torch.device("cpu")) == torch.device("cpu")
    assert C._float64_device(torch.device("cuda:1")) == torch.device("cuda:1")
    # _cayley, to_sequential and the float64 buffers route through the helper
    calls = []
    real = C._float64_device

    def spy(device):
        calls.append(torch.device(device))
        return real(device)

    monkeypatch.setattr(C, "_float64_device", spy)
    torch.manual_seed(0)
    net = set_gain(LipschitzMLP(3, 2, hidden=(4,)), 1.0)
    x = torch.randn(5, 3)
    A, B = _cayley(net.out_X, net.out_Y)
    assert A.device == net.out_X.device and A.dtype == torch.float32
    assert calls
    calls.clear()
    frozen = net.freeze()
    assert len(calls) >= 3  # snapshot work device, Cayley transforms, bound_ buffer
    calls.clear()
    net.float()
    assert calls  # gamma_ buffer placement
    with torch.no_grad():
        torch.testing.assert_close(frozen(x), net(x), rtol=1e-5, atol=1e-6)


def _float64_hostile(t):
    """Stands in for ``t.to("mps")``: mps raises for float64 tensors."""
    if t.dtype == torch.float64:
        raise TypeError("Cannot convert a MPS Tensor to float64 dtype")
    return t


def test_apply_hides_float64_buffers_from_fn():
    """Internal re-review #2: .to("mps") applies fn to every buffer; the float64 gamma_ / bound_
    must never reach fn, otherwise the module cannot be moved to mps at all."""
    torch.manual_seed(0)
    net = set_gain(LipschitzMLP(3, 2, hidden=(4,)), 0.5)
    frozen = net.freeze()
    for mod, name in ((net, "gamma_"), (frozen, "bound_")):
        keys = list(mod.state_dict())
        value = float(getattr(mod, name))
        mod._apply(_float64_hostile)  # must not raise
        buf = getattr(mod, name)
        assert buf.dtype == torch.float64 and float(buf) == value
        assert list(mod.state_dict()) == keys  # key order kept
    # a whole flow containing the conditioner moves too
    coupling = SplitAdditiveCoupling((4,), lambda a, b: LipschitzMLP(a, b, hidden=(4,)), split="channel")
    coupling._apply(_float64_hostile)
    # if fn fails on another tensor, the buffer is restored unchanged
    def broken(t):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        net._apply(broken)
    assert net.gamma_.dtype == torch.float64 and float(net.gamma_) == net.gamma


def test_to_sequential_keeps_exact_zero_weights():
    """Zero-initialized gain: the last merged weight is exactly zero and is not rejected as underflow."""
    torch.manual_seed(0)
    net = perturb(LipschitzMLP(3, 2, hidden=(4, 4)), scale=0.5)
    with torch.no_grad():
        net.out_gain.theta.zero_()
        net.out_bias.zero_()
        for layer in net.layers:
            layer.d.fill_(30.0)  # large but equal scales
        net.layers[0].d.fill_(-30.0)  # first merge exp(-60) is representable in float32
    seq = net.to_sequential()
    assert (seq[-1].weight == 0).all()
    x = torch.randn(5, 3)
    with torch.no_grad():
        torch.testing.assert_close(seq(x), net(x))


def test_snapshot_activation_is_independent():
    """Review PR #151 (2nd round) #3: the snapshot (and the live network) copy the activation."""
    torch.manual_seed(0)
    act = nn.LeakyReLU(0.1)
    net = set_gain(perturb(LipschitzMLP(3, 3, hidden=(4, 4), activation=act)), 1.0)
    x = torch.randn(16, 3)
    frozen = net.freeze()
    seq = net.to_sequential()
    with torch.no_grad():
        ref_live, ref_frozen, ref_seq = net(x), frozen(x), seq(x)
    act.negative_slope = 0.9  # the caller's object
    for layer in net.layers:
        layer.act.negative_slope = 0.5  # the live network's activations
    with torch.no_grad():
        torch.testing.assert_close(frozen(x), ref_frozen, rtol=0, atol=0)
        torch.testing.assert_close(seq(x), ref_seq, rtol=0, atol=0)
        assert not torch.allclose(net(x), ref_live)  # the live network did change
    # the caller's object is not shared with the live network either
    net2 = LipschitzMLP(3, 3, hidden=(4,), activation=act)
    assert all(layer.act is not act for layer in net2.layers)
    assert all(m is not layer.act for m in seq for layer in net.layers)


def test_frozen_snapshot_not_trainable():
    """Review PR #151 #2: the frozen snapshot has no trainable parameters, so its bound cannot be voided."""
    torch.manual_seed(0)
    net = set_gain(perturb(LipschitzMLP(3, 3, hidden=(4, 4), gamma=2.0)), 1.0)
    frozen = net.freeze()
    assert all(not p.requires_grad for p in frozen.parameters())
    assert all(not p.requires_grad for p in net.to_sequential().parameters())
    assert all(p.requires_grad for p in net.parameters())  # the original stays trainable
    before = [p.clone() for p in frozen.parameters()]
    x = torch.randn(8, 3, requires_grad=True)
    frozen(x).pow(2).sum().backward()  # input gradients still work
    assert x.grad is not None
    opt = torch.optim.SGD(frozen.parameters(), lr=10.0)
    opt.step()
    for p, q in zip(frozen.parameters(), before):
        assert torch.equal(p, q)


def test_frozen_bound_in_state_dict():
    """Review PR #151 #4: the certified bound of a frozen snapshot survives save/load."""
    torch.manual_seed(0)
    trained = set_gain(perturb(LipschitzMLP(3, 3, hidden=(4,), gamma=3.0)), 1.0).freeze()
    fresh = LipschitzMLP(3, 3, hidden=(4,), gamma=0.5).freeze()  # gain 0: bound 0
    assert lipschitz_upper_bound(fresh) == 0.0
    assert "bound_" in trained.state_dict()
    fresh.load_state_dict(trained.state_dict())
    assert lipschitz_upper_bound(fresh) == lipschitz_upper_bound(trained) > 0
    x = torch.randn(5, 3)
    torch.testing.assert_close(fresh(x), trained(x))
    # the bound stays float64 under dtype conversion
    h = trained.half().float()
    assert h.bound_.dtype == DT and lipschitz_upper_bound(h) == lipschitz_upper_bound(trained)


@pytest.mark.parametrize("bad", [math.nan, -5.0, math.inf, 1e9, -1e-12])
def test_frozen_bound_load_rejects_invalid(bad):
    """Internal review #1: a corrupted ``bound_`` in a checkpoint raises instead of loading."""
    torch.manual_seed(0)
    trained = set_gain(perturb(LipschitzMLP(3, 3, hidden=(4,), gamma=3.0)), 1.0).freeze()
    target = LipschitzMLP(3, 3, hidden=(4,), gamma=0.5).freeze()
    sd = trained.state_dict()
    sd["bound_"] = torch.tensor(bad, dtype=DT)
    with pytest.raises(ValueError, match="bound_"):
        target.load_state_dict(sd)
    assert lipschitz_upper_bound(target) == 0.0  # the target keeps its own bound
    sd["bound_"] = torch.ones(2, dtype=DT)
    with pytest.raises(ValueError, match="scalar"):
        target.load_state_dict(sd)
    # the boundary values are legal
    for ok in (0.0, _GAMMA_RANGE[1]):
        sd["bound_"] = torch.tensor(ok, dtype=DT)
        target.load_state_dict(sd)
        assert lipschitz_upper_bound(target) == ok


def test_freeze_conditioners_shared_instance():
    """Review PR #151 #5: a conditioner shared by two couplings is frozen under both aliases."""
    torch.manual_seed(0)
    shared = set_gain(perturb(LipschitzMLP(3, 3, hidden=(5,), gamma=1.0).to(DT)), 1.0)
    c1 = SplitAdditiveCoupling((6,), lambda a, b: shared, split="channel", parity=0)
    c2 = SplitAdditiveCoupling((6,), lambda a, b: shared, split="channel", parity=1)
    chain = Chain(c1, c2).to(DT)
    frozen = freeze_conditioners(chain)
    assert not any(isinstance(m, LipschitzMLP) for m in frozen.modules(remove_duplicate=False))
    a, b = frozen.bijections[0].conditioner, frozen.bijections[1].conditioner
    assert isinstance(a, FrozenLipschitzMLP) and a is b  # sharing preserved
    assert chain.bijections[0].conditioner is shared  # original untouched
    x = torch.randn(7, 6, dtype=DT)
    with torch.no_grad():
        torch.testing.assert_close(frozen(x), chain(x), atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(frozen.inverse(x), chain.inverse(x), atol=1e-12, rtol=1e-10)
    assert _solve_ops(frozen, x) == []


# ------------------------------------------------------------------ context, dtype, state
def test_gamma_in_state_dict():
    """Review #3: loading a checkpoint restores gamma (function and certified bound)."""
    torch.manual_seed(0)
    a = set_gain(perturb(LipschitzMLP(4, 4, hidden=(8,), gamma=5.0)), 2.0)
    b = LipschitzMLP(4, 4, hidden=(8,), gamma=0.1)
    assert "gamma_" in a.state_dict()
    b.load_state_dict(a.state_dict())
    x = torch.randn(6, 4)
    assert b.gamma == 5.0
    torch.testing.assert_close(b(x), a(x))
    assert lipschitz_upper_bound(b) == lipschitz_upper_bound(a)
    # an invalid stored gamma is rejected, and the target keeps its own value
    sd = a.state_dict()
    sd["gamma_"] = torch.tensor(1e6, dtype=DT)
    c = LipschitzMLP(4, 4, hidden=(8,), gamma=0.5)
    with pytest.raises(ValueError):
        c.load_state_dict(sd)
    assert c.gamma == 0.5
    # gamma stays float64 under dtype conversion, the parameters follow it
    h = LipschitzMLP(4, 4, hidden=(8,), gamma=0.3).half().float()
    assert h.gamma_.dtype == DT and h.gamma == 0.3 and float(h.gamma_) == 0.3
    assert h.out_bias.dtype == torch.float32


@pytest.mark.parametrize("shape", [(1, 1), (1,)])
def test_gamma_load_rejects_non_scalar_shape(shape):
    """Review PR #151 (3rd round) #1: a one-element gamma_ of shape [[5.]] passed a numel check,
    updated the Python mirror and was then rejected by the copy, leaving gamma = 5 with
    gamma_ unchanged. It must raise before anything changes; both values stay as they were."""
    torch.manual_seed(0)
    src = set_gain(perturb(LipschitzMLP(4, 4, hidden=(8,), gamma=5.0)), 1.0)
    target = LipschitzMLP(4, 4, hidden=(8,), gamma=0.5)
    x = torch.randn(3, 4)
    before = target(x)
    sd = src.state_dict()
    sd["gamma_"] = torch.full(shape, 5.0, dtype=DT)
    with pytest.raises(ValueError, match="gamma_ must be a scalar"):
        target.load_state_dict(sd)
    assert target.gamma == 0.5 and float(target.gamma_) == 0.5
    assert target.gamma_.shape == ()
    torch.testing.assert_close(target(x), before)
    assert lipschitz_upper_bound(target) == 0.0


@pytest.mark.parametrize("shape", [(1, 1), (1,)])
def test_frozen_bound_load_rejects_non_scalar_shape(shape):
    """Same rule for bound_ of the frozen snapshot: [[5.]] raises and bound_ stays unchanged."""
    torch.manual_seed(0)
    src = set_gain(perturb(LipschitzMLP(3, 3, hidden=(4,), gamma=5.0)), 1.0).freeze()
    target = LipschitzMLP(3, 3, hidden=(4,), gamma=0.5).freeze()
    sd = src.state_dict()
    sd["bound_"] = torch.full(shape, 5.0, dtype=DT)
    with pytest.raises(ValueError, match="bound_ must be a scalar"):
        target.load_state_dict(sd)
    assert lipschitz_upper_bound(target) == 0.0 and target.bound_.shape == ()


def test_gamma_mirror_follows_buffer_after_load():
    """The Python mirror gamma is refreshed from gamma_ after loading (post hook), so the two
    cannot diverge, also when the load fails on another key."""
    torch.manual_seed(0)
    src = LipschitzMLP(4, 4, hidden=(8,), gamma=5.0)
    target = LipschitzMLP(4, 4, hidden=(8,), gamma=0.5)
    sd = src.state_dict()
    sd["out_bias"] = torch.zeros(7)  # wrong shape: load fails after gamma_ was copied
    with pytest.raises(RuntimeError):
        target.load_state_dict(sd)
    assert target.gamma == float(target.gamma_)



def test_context_broadcasting():
    torch.manual_seed(0)
    net = set_gain(perturb(LipschitzMLP(3, 2, hidden=(5,), context_dim=2).to(DT)))
    x = torch.randn(4, 3, dtype=DT)
    c = torch.randn(2, dtype=DT)
    full = net(x, c.expand(4, 2))
    torch.testing.assert_close(net(x, c), full)
    torch.testing.assert_close(net(x, c[None]), full)
    torch.testing.assert_close(net(x, None), net(x, torch.zeros(4, 2, dtype=DT)))
    # context ignored without context_dim
    net0 = LipschitzMLP(3, 2, hidden=(5,))
    xf = torch.randn(4, 3)
    torch.testing.assert_close(net0(xf, torch.randn(4, 7)), net0(xf))


def test_dtype_follows_module():
    net = LipschitzMLP(3, 3, hidden=(4,), context_dim=1)
    assert net(torch.randn(2, 3), torch.randn(2, 1, dtype=DT)).dtype == torch.float32
    net = net.to(DT)
    assert net(torch.randn(2, 3, dtype=DT)).dtype == DT


def test_state_dict_round_trip():
    masked, split = _flow_parts(ctx=1)
    flow = Flow(Chain(masked, split), StandardNormal((6,)), context_dim=1)
    torch.manual_seed(1)
    other = Flow(Chain(*_flow_parts(ctx=1, seed=5)), StandardNormal((6,)), context_dim=1)
    x, c = torch.randn(5, 6), torch.randn(5, 1)
    assert not torch.allclose(other.log_prob(x, c), flow.log_prob(x, c))
    other.load_state_dict(flow.state_dict())
    torch.testing.assert_close(other.log_prob(x, c), flow.log_prob(x, c))
    assert lipschitz_upper_bound(other.bijection.bijections[0].conditioner) == lipschitz_upper_bound(masked.conditioner)
    net = masked.conditioner
    fresh = LipschitzMLP(6, 6, hidden=(10, 10), context_dim=1)
    fresh.load_state_dict(net.state_dict())
    torch.testing.assert_close(fresh(x, c), net(x, c))


def test_no_mutation_and_train_eval_equal():
    torch.manual_seed(0)
    net = set_gain(perturb(LipschitzMLP(3, 3, hidden=(4, 4))))
    before = {k: v.clone() for k, v in net.state_dict().items()}
    x = torch.randn(5, 3)
    y_train = net(x)
    lipschitz_upper_bound(net)
    net.to_sequential()
    net.eval()
    torch.testing.assert_close(net(x), y_train)
    for k, v in net.state_dict().items():
        assert torch.equal(v, before[k])


def test_float32_extreme_gamma_finite():
    for gamma in (1e-6, 100.0):
        net = set_gain(perturb(LipschitzMLP(4, 4, hidden=(8, 8), gamma=gamma), scale=3.0))
        x = 100 * torch.randn(16, 4)
        out = net(x)
        assert torch.isfinite(out).all()
        assert lipschitz_upper_bound(net) <= gamma


@pytest.mark.parametrize("gamma", [0.0, -1.0, math.inf, math.nan, 1e-7, 101.0, 1e4, 1e6, "abc", None])
def test_invalid_gamma(gamma):
    with pytest.raises(ValueError):
        LipschitzMLP(3, 3, gamma=gamma)


def test_invalid_hidden_and_context():
    with pytest.raises(ValueError):
        LipschitzMLP(3, 3, hidden=())
    with pytest.raises(ValueError):
        LipschitzMLP(3, 3, hidden=(4, 0))
    with pytest.raises(ValueError):
        LipschitzMLP(3, 3, context_dim=-1)
    with pytest.raises(ValueError):
        LipschitzMLP(3, 3, activation="gelu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda")
def test_cuda():
    net = set_gain(perturb(LipschitzMLP(3, 3, hidden=(4,), context_dim=1))).cuda()
    x = torch.randn(4, 3, device="cuda")
    out = net(x, torch.randn(1, device="cuda"))
    assert out.device.type == "cuda"
    seq = net.to_sequential()
    assert seq[0].scale.device.type == "cuda" and seq[1].weight.device.type == "cuda"
