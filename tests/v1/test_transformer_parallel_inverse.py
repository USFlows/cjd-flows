"""Parallel (Jacobi / Gauss-Seidel-Jacobi) inverse of TransformerAutoregressive (issue #90)."""

import warnings

import pytest
import torch

from cjd_flows import Flow, StandardNormal
from cjd_flows.bijections import Chain, TransformerAutoregressive, transformer_inverse

CTX = 2
N, D = 7, 3

# (method, block_size): Jacobi, default GS block, block 1, block N, block not dividing N
METHODS = [("jacobi", None), ("gauss_seidel", None), ("gauss_seidel", 1), ("gauss_seidel", N), ("gauss_seidel", 3)]
# float32 agreement with the sequential inverse at perturbation 0.1; the rounding of the
# parallel pass differs from the one-token steps and is amplified through the tokens
ATOL = {torch.float64: 1e-10, torch.float32: 1e-4}


def perturb(module, scale):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(torch.randn_like(p) * scale)
    return module


def _layer(ctx=0, scale=False, reverse=False, amp=0.1, dtype=torch.float64, shape=(N, D), depth=2):
    layer = TransformerAutoregressive(
        shape, embed_dim=16, depth=depth, num_heads=2, context_dim=ctx, scale=scale, reverse=reverse
    )
    return perturb(layer, amp).to(dtype)


def _kw(method, block_size):
    return {"method": method} if block_size is None else {"method": method, "block_size": block_size}


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("ctx", [0, CTX])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("method,block_size", METHODS)
def test_parallel_matches_sequential_and_round_trips(dtype, scale, ctx, reverse, method, block_size):
    torch.manual_seed(0)
    layer = _layer(ctx, scale, reverse, dtype=dtype)
    x = torch.randn(4, N, D, dtype=dtype)
    c = torch.randn(4, ctx, dtype=dtype) if ctx else None
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error")  # converges: no fallback warning
        z = layer(x, c)
        x_seq = layer.inverse(z, c)
        x_par = layer.inverse(z, c, **_kw(method, block_size))
    assert x_par.dtype == dtype and x_par.shape == z.shape
    assert torch.allclose(x_par, x_seq, atol=ATOL[dtype], rtol=0)
    assert torch.allclose(x_par, x, atol=ATOL[dtype], rtol=0)


@pytest.mark.parametrize("context_shape", [(CTX,), (1, CTX), (4, CTX)])
def test_parallel_context_broadcasting(context_shape):
    torch.manual_seed(1)
    layer = _layer(CTX, scale=True)
    x = torch.randn(4, N, D, dtype=torch.float64)
    c = torch.randn(*context_shape, dtype=torch.float64)
    with torch.no_grad():
        z = layer(x, c)
        for method, block_size in METHODS:
            assert torch.allclose(layer.inverse(z, c, **_kw(method, block_size)), x, atol=1e-10)


@pytest.mark.parametrize("scale,amp", [(False, 0.3), (True, 0.2)])
@pytest.mark.parametrize("method,block_size", METHODS)
def test_max_iter_n_is_exact_for_random_weights(scale, amp, method, block_size):
    # tol=0 disables early stopping: every block runs its full length, which is exact
    torch.manual_seed(2)
    layer = _layer(scale=scale, amp=amp, depth=3)
    x = torch.randn(4, N, D, dtype=torch.float64)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error")
        z = layer(x)
        x_seq = layer.inverse(z)
        x_par = layer.inverse(z, tol=0.0, max_iter=N, **_kw(method, block_size))
    assert torch.allclose(x_par, x_seq, atol=1e-9, rtol=0)
    assert torch.allclose(x_par, x, atol=1e-9, rtol=0)


@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("method,block_size,max_iter", [("jacobi", None, 1), ("jacobi", None, N - 1), ("gauss_seidel", 4, 2)])
def test_fallback_warns_and_is_sequential(grad, method, block_size, max_iter):
    torch.manual_seed(3)
    layer = _layer(scale=True, amp=0.3)
    x = torch.randn(4, N, D, dtype=torch.float64)
    with torch.no_grad():
        z = layer(x)
    with torch.set_grad_enabled(grad):
        x_seq = layer.inverse(z)
        with pytest.warns(RuntimeWarning, match="falling back to sequential"):
            x_par = layer.inverse(z, tol=0.0, max_iter=max_iter, **_kw(method, block_size))
    assert torch.equal(x_par, x_seq)


def test_early_convergence_does_not_warn():
    # identity at initialization (zero head): one pass reproduces z exactly
    torch.manual_seed(4)
    layer = TransformerAutoregressive((N, D), embed_dim=16, depth=2, num_heads=2).double()
    z = torch.randn(4, N, D, dtype=torch.float64)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error")
        for method, block_size in METHODS:
            assert torch.equal(layer.inverse(z, max_iter=1, **_kw(method, block_size)), z)


def test_non_finite_iterate_falls_back(monkeypatch):
    torch.manual_seed(5)
    layer = _layer()
    z = torch.randn(4, N, D, dtype=torch.float64)
    with torch.no_grad():
        x_seq = layer.inverse(z)
        monkeypatch.setattr(layer, "_decode_iterative", lambda z, *a: torch.full_like(z, float("nan")))
        with pytest.warns(RuntimeWarning, match="non-finite"):
            x_par = layer.inverse(z, method="jacobi")
    assert torch.equal(x_par, x_seq)


@pytest.mark.parametrize("scale", [False, True])
def test_sequential_default_is_bit_identical(scale):
    torch.manual_seed(6)
    layer = _layer(CTX, scale=scale, reverse=True)
    z = torch.randn(4, N, D, dtype=torch.float64)
    c = torch.randn(4, CTX, dtype=torch.float64)
    for grad in (False, True):
        with torch.set_grad_enabled(grad):
            decode = layer._decode_autograd if grad else layer._decode_static
            ref = decode(z.flip(1), layer._embed_context(c, 4, z)).flip(1)
            assert torch.equal(layer.inverse(z, c), ref)
            assert torch.equal(layer.inverse(z, c, method="sequential"), ref)


@pytest.mark.parametrize("method,block_size", [("jacobi", None), ("gauss_seidel", 3)])
def test_gradients_flow_through_parallel_inverse(method, block_size):
    torch.manual_seed(7)
    layer = _layer(scale=True, amp=0.2)
    z = torch.randn(3, N, D, dtype=torch.float64)

    def grads(**kw):
        layer.zero_grad(set_to_none=True)
        zz = z.clone().requires_grad_(True)
        layer.inverse(zz, **kw).square().sum().backward()
        return zz.grad, layer.inp.weight.grad, layer.head.weight.grad

    g_seq = grads()
    g_def = grads(**_kw(method, block_size))
    g_full = grads(tol=0.0, **_kw(method, block_size))  # no early stopping: exact gradient
    for gs, gd, gf in zip(g_seq, g_def, g_full):
        assert gd is not None and torch.isfinite(gd).all()
        assert torch.allclose(gf, gs, atol=1e-8)
        assert torch.allclose(gd, gs, atol=1e-6)


def test_validation():
    layer = _layer()
    z = torch.randn(2, N, D, dtype=torch.float64)
    bad = [
        {"method": "newton"},
        {"method": "sequential", "tol": 1e-6},
        {"method": "sequential", "max_iter": 3},
        {"tol": 1e-6},  # no method and no context: sequential
        {"method": "jacobi", "block_size": 2},
        *({"method": "jacobi", "tol": t} for t in (-1e-6, 1.0, float("inf"), float("nan"), True, "1e-6")),
        *({"method": "jacobi", "max_iter": m} for m in (0, -1, 1.5, True)),
        *({"method": "gauss_seidel", "block_size": b} for b in (0, -2, 2.0, False)),
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            layer.inverse(z, **kw)
        if "method" in kw:  # the context manager validates on entry
            kw = dict(kw)
            method = kw.pop("method")
            with pytest.raises(ValueError):
                with transformer_inverse(method, **kw):
                    pass
    # an invalid explicit keyword is rejected also inside a valid context
    with transformer_inverse("gauss_seidel", block_size=2):
        with pytest.raises(ValueError):
            layer.inverse(z, max_iter=0)


def test_block_size_larger_than_n_is_jacobi():
    torch.manual_seed(8)
    layer = _layer(scale=True)
    x = torch.randn(4, N, D, dtype=torch.float64)
    with torch.no_grad():
        z = layer(x)
        assert torch.equal(
            layer.inverse(z, method="gauss_seidel", block_size=N + 5), layer.inverse(z, method="jacobi")
        )


def _flow(dtype=torch.float64):
    torch.manual_seed(9)
    layers = [
        _layer(CTX, scale=False, dtype=dtype),
        _layer(CTX, scale=True, reverse=True, dtype=dtype),
        _layer(CTX, scale=False, dtype=dtype),
    ]
    return Flow(Chain(*layers), StandardNormal((N, D)), context_dim=CTX).to(dtype)


def test_flow_level_context_manager():
    flow = _flow()
    c = torch.randn(CTX, dtype=torch.float64)
    calls = []
    for layer in flow.bijection:
        orig = layer._decode_iterative

        def spy(*a, _orig=orig, **k):
            calls.append(a[2])  # block size
            return _orig(*a, **k)

        layer._decode_iterative = spy
    torch.manual_seed(10)
    x_seq = flow.sample(5, context=c)
    assert calls == []
    for method, block_size in METHODS:
        calls.clear()
        torch.manual_seed(10)
        with transformer_inverse(method, block_size=block_size):
            x_par = flow.sample(5, context=c)
        assert len(calls) == 3  # every layer of the chain
        assert torch.allclose(x_par, x_seq, atol=1e-10)
    # the setting ends with the context; an explicit method overrides it
    calls.clear()
    with transformer_inverse("jacobi"):
        flow.generate(torch.randn(2, N, D, dtype=torch.float64), c)
        assert len(calls) == 3
        calls.clear()
        flow.bijection[0].inverse(torch.randn(2, N, D, dtype=torch.float64), method="sequential")
        assert calls == []
        with transformer_inverse("gauss_seidel", block_size=2):  # nesting: innermost wins
            flow.bijection[0].inverse(torch.randn(2, N, D, dtype=torch.float64))
        assert calls == [2]
    calls.clear()
    flow.sample(2, context=c)
    assert calls == []


def test_flow_level_rsample_is_differentiable():
    flow = _flow()
    torch.manual_seed(11)
    with transformer_inverse("gauss_seidel", block_size=3):
        x = flow.rsample(3)
    x.square().sum().backward()
    grads = [p.grad for p in flow.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def _trace_setup():
    # the example converges in few Jacobi passes, the test input needs more (reviewer's case)
    torch.manual_seed(0)
    layer = TransformerAutoregressive((16, D), embed_dim=16, depth=2, num_heads=2, scale=False, qk_norm=False)
    perturb(layer, 0.05).eval()
    example = 100 * torch.randn(1, 16, D)
    z = torch.randn(64, 16, D)
    return layer, example, z


@pytest.mark.parametrize(
    "module,flag", [("torch.jit", "is_tracing"), ("torch.onnx", "is_in_onnx_export"), ("torch.compiler", "is_exporting")]
)
@pytest.mark.parametrize("explicit", [False, True])
def test_tracing_flags_force_sequential(monkeypatch, module, flag, explicit):
    import importlib

    mod = importlib.import_module(module)
    if not hasattr(mod, flag):
        pytest.skip(f"{module}.{flag} not available")
    layer, _, z = _trace_setup()
    with torch.no_grad():
        x_seq = layer.inverse(z)
        calls = []
        layer._decode_iterative = lambda *a: calls.append(1)
        monkeypatch.setattr(mod, flag, lambda: True)
        with transformer_inverse("gauss_seidel", block_size=4):
            with pytest.warns(RuntimeWarning, match="not traceable"):
                x = layer.inverse(z, method="jacobi") if explicit else layer.inverse(z)
    assert calls == []
    assert torch.equal(x, x_seq)


@pytest.mark.parametrize("strict", [False, True])
def test_torch_export_inside_context_uses_sequential(strict):
    export = getattr(torch, "export", None)
    if export is None or not hasattr(export, "export"):
        pytest.skip("torch.export not available")
    layer, example, z = _trace_setup()

    class Inv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = layer

        def forward(self, t):
            return self.layer.inverse(t)

    with torch.no_grad():
        x_seq = layer.inverse(z)
        with transformer_inverse("jacobi"), warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            ep = export.export(Inv(), (example.expand(64, -1, -1).contiguous(),), strict=strict)
        x_ex = ep.module()(z)
    # the fallback is correct in both modes
    assert torch.allclose(x_ex, x_seq, atol=1e-5, rtol=0)
    traceable = [w for w in rec if issubclass(w.category, RuntimeWarning) and "not traceable" in str(w.message)]
    if not strict:
        # non-strict export runs the Python code, so the warning reaches the user
        assert len(traceable) == 1
    # strict export (Dynamo) drops warnings.warn; documented, nothing to assert


def test_onnx_export_inside_context_uses_sequential(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from cjd_flows.export import to_onnx

    layer, example, z = _trace_setup()
    flow = Flow(Chain(layer), StandardNormal((16, D)))
    path = tmp_path / "inv.onnx"
    with transformer_inverse("jacobi"):
        to_onnx(flow, path, mode="inverse", batch_size=1, example=example, dynamo=False)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (x_onnx,) = sess.run(None, {sess.get_inputs()[0].name: z.numpy()})
    with torch.no_grad():
        x_seq = layer.inverse(z)
    assert torch.allclose(torch.from_numpy(x_onnx), x_seq, atol=1e-5, rtol=0)


def test_tracing_detection_is_off_in_eager_mode():
    from cjd_flows.bijections.autoregressive import _tracing_or_exporting

    assert _tracing_or_exporting() is False
    layer, _, z = _trace_setup()
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error")
        calls = []
        orig = layer._decode_iterative
        layer._decode_iterative = lambda *a: calls.append(1) or orig(*a)
        layer.inverse(z[:2], method="jacobi")
    assert calls == [1]


def test_flow_level_float32_round_trip():
    flow = _flow(torch.float32)
    x = torch.randn(4, N, D)
    c = torch.randn(4, CTX)
    with torch.no_grad(), transformer_inverse("jacobi"):
        xr = flow.generate(flow.transform(x, c), c)
    assert xr.dtype == torch.float32
    assert torch.allclose(xr, x, atol=ATOL[torch.float32])
