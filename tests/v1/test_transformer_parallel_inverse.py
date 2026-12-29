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


@pytest.mark.parametrize("method,block_size,max_iter", [("jacobi", None, 1), ("jacobi", None, 2), ("gauss_seidel", 4, 2)])
def test_unconverged_early_stop_warns_and_is_sequential(method, block_size, max_iter):
    # early stopping enabled (default tol, no grad): the iteration runs and does not converge
    torch.manual_seed(3)
    layer = _layer(scale=True, amp=0.3)
    x = torch.randn(4, N, D, dtype=torch.float64)
    with torch.no_grad():
        z = layer(x)
        x_seq = layer.inverse(z)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            x_par = layer.inverse(z, max_iter=max_iter, **_kw(method, block_size))
    msgs = [str(w.message) for w in rec if issubclass(w.category, RuntimeWarning)]
    assert len(msgs) == 1 and f"did not converge within max_iter={max_iter}" in msgs[0], msgs
    assert torch.equal(x_par, x_seq)


def test_unconverged_later_gauss_seidel_block_warns_and_is_sequential(monkeypatch):
    # the first block (z = 0 at the fixed point) converges after one pass, the second does not
    layer = _fixed_point_layer(True)
    torch.manual_seed(13)
    z = torch.cat([torch.zeros(2, 4, D), torch.randn(2, N - 4, D)], dim=1).double()
    kw = {"method": "gauss_seidel", "block_size": 4, "max_iter": 2, "tol": _FIXED_POINT_TOL}
    stored, results = [], []
    block_params, decode_iterative = layer._block_params, layer._decode_iterative

    def spy_block_params(*args, **kwargs):
        stored.append(kwargs.get("store", args[-1]))
        return block_params(*args, **kwargs)

    def spy_decode_iterative(*args, **kwargs):
        results.append(decode_iterative(*args, **kwargs))
        return results[-1]

    with torch.no_grad():
        x_seq = layer.inverse(z)
        monkeypatch.setattr(layer, "_block_params", spy_block_params)
        monkeypatch.setattr(layer, "_decode_iterative", spy_decode_iterative)
        with pytest.warns(RuntimeWarning, match="did not converge within max_iter=2") as rec:
            x_par = layer.inverse(z, **kw)
    assert not any("without early stopping" in str(w.message) for w in rec)
    assert results == [None]
    # one pass on block 1, its keys/values stored, two unconverged passes on block 2
    assert stored == [False, True, False, False]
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
    g_full = grads(tol=0.0, **_kw(method, block_size))
    for gs, gd, gf in zip(g_seq, g_def, g_full):
        assert gd is not None and torch.isfinite(gd).all()
        # no early stopping under grad, also with the default tol: exact gradients
        assert torch.allclose(gf, gs, atol=1e-8)
        assert torch.allclose(gd, gs, atol=1e-8)


def _fixed_point_layer(scale):
    """Random layer with ``params(0)`` = 0 for the shift: ``z = 0`` has the fixed point ``x = 0``.

    With ``x^0 = z = 0`` the first pass already returns the exact value 0, so a
    value-based stop happens after one pass, while the derivative of token ``i``
    still lacks the chain through tokens ``< i - 1`` (review of #159).
    """
    torch.manual_seed(12)
    layer = TransformerAutoregressive((N, D), embed_dim=16, depth=2, num_heads=2, scale=scale)
    perturb(layer, 0.3)
    with torch.no_grad():
        layer.head.weight.copy_(0.5 * torch.randn_like(layer.head.weight))
        # every token sees the same embeddings at x = 0: the start token equals inp(0)
        layer.pos_embed.zero_()
        layer.start.copy_(layer.inp.bias.view(1, 1, -1))
    layer = layer.double()
    x0 = torch.zeros(1, N, D, dtype=torch.float64)
    with torch.no_grad():
        p0 = layer._params(x0, layer._embed_context(None, 1, x0))
        assert torch.allclose(p0, p0[:, :1].expand_as(p0), atol=1e-10)  # same for all tokens
        layer.head.bias.sub_(p0[0, 0])
        assert layer._params(x0, layer._embed_context(None, 1, x0)).abs().max() < 1e-10  # rounding only
    return layer


# ``_fixed_point_layer`` cancels ``params(0)`` only up to a rounding residual (about 1e-12,
# depending on the machine, BLAS build and thread count), which can exceed the default tol
# (16 eps): the early-stop counts below use a tol far above the residual (review of #159, CI)
_FIXED_POINT_TOL = 1e-9


def _assert_one_pass_per_block(layer, z0, kw, n_blocks):
    """Without derivatives the value criterion stops every block after its first pass."""
    with torch.no_grad():
        x = layer.inverse(z0, **kw)
        assert x.abs().max() < _FIXED_POINT_TOL / 10  # the residual, propagated through the tokens
        assert _count_iterations(layer, lambda: layer.inverse(z0, tol=_FIXED_POINT_TOL, **kw)) == n_blocks


def test_fixed_point_early_stop_count_is_robust_to_the_residual():
    # regression for the CI failure of #159: a residual of params(0) above the default tol
    # (as left by other BLAS builds) costs the default tol a second pass, not the explicit one
    layer = _fixed_point_layer(False)
    with torch.no_grad():
        layer.head.bias.add_(1e-12)
    z0 = torch.zeros(1, N, D, dtype=torch.float64)
    kw = _kw("gauss_seidel", 3)
    with torch.no_grad():
        assert _count_iterations(layer, lambda: layer.inverse(z0, **kw)) > 3  # default tol: fragile
    _assert_one_pass_per_block(layer, z0, kw, 3)


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("method,block_size", [("jacobi", None), ("gauss_seidel", 3)])
@pytest.mark.parametrize("tol", [None, 0.0])
def test_fixed_point_gradients_match_sequential(scale, method, block_size, tol):
    # values converge after one pass at z = 0; gradients must still be those of the exact inverse
    layer = _fixed_point_layer(scale)
    z0 = torch.zeros(1, N, D, dtype=torch.float64)
    kw = _kw(method, block_size)
    n_blocks = 1 if block_size is None else -(-N // block_size)
    _assert_one_pass_per_block(layer, z0, kw, n_blocks)
    if tol is not None:
        kw["tol"] = tol

    # Jacobian w.r.t. z, e.g. dx_2/dz_0 (Copilot's example)
    def jac(**k):
        return torch.autograd.functional.jacobian(lambda t: layer.inverse(t, **k), z0)

    j_seq, j_par = jac(), jac(**kw)
    c = layer._embed_context(None, 1, z0)
    j_one = torch.autograd.functional.jacobian(lambda t: layer._invert_token(t, layer._params(t, c)), z0)
    # a single pass (what an early stop returned) has the right value but a wrong derivative
    assert (j_one[0, 2, :, 0, 0, :] - j_seq[0, 2, :, 0, 0, :]).abs().max() > 1e-3
    assert torch.allclose(j_par, j_seq, atol=1e-10, rtol=0)

    # gradients w.r.t. z and the layer parameters at a point near the fixed point
    w = torch.randn(1, N, D, dtype=torch.float64)

    def grads(**k):
        layer.zero_grad(set_to_none=True)
        zz = z0.clone().requires_grad_(True)
        (layer.inverse(zz, **k) * w).sum().backward()
        return [zz.grad] + [p.grad for p in layer.parameters()]

    for gs, gp in zip(grads(), grads(**kw)):
        if gs is None:
            assert gp is None or gp.abs().max() == 0
            continue
        assert gp is not None and torch.allclose(gp, gs, atol=1e-10, rtol=0)


def _math_sdpa():
    # the CPU flash SDPA kernel has no forward AD (also on the sequential path)
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel(SDPBackend.MATH)


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("method,block_size", [("jacobi", None), ("gauss_seidel", 3)])
@pytest.mark.parametrize(
    "mode",
    ["func_jvp_frozen", "func_jvp_no_grad", "fwad_no_grad", "fwad_frozen", "jacfwd_frozen", "jacfwd_no_grad"],
)
def test_fixed_point_forward_mode_ad_matches_sequential(scale, method, block_size, mode):
    # forward-mode tangents do not set requires_grad: the early stop must still be disabled
    # (internal review of #90: JVP errors of 3.5 / 47 before the fix)
    from torch.autograd import forward_ad as fwAD

    layer = _fixed_point_layer(scale)
    z0 = torch.zeros(1, N, D, dtype=torch.float64)
    t = torch.randn(1, N, D, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    kw = _kw(method, block_size)
    if mode.endswith("frozen"):
        layer.requires_grad_(False)
    ctx = torch.no_grad() if mode.endswith("no_grad") else torch.enable_grad()

    def jvp(**k):
        if mode.startswith("func_jvp"):
            return torch.func.jvp(lambda u: layer.inverse(u, **k), (z0,), (t,))[1]
        if mode.startswith("jacfwd"):
            return torch.func.jacfwd(lambda u: layer.inverse(u, **k))(z0)
        with fwAD.dual_level():
            return fwAD.unpack_dual(layer.inverse(fwAD.make_dual(z0, t), **k)).tangent

    with _math_sdpa(), ctx:
        ref, par = jvp(), jvp(**kw)
        # without tangents the value criterion still stops after one pass per block
        n_blocks = 1 if block_size is None else -(-N // block_size)
        _assert_one_pass_per_block(layer, z0, kw, n_blocks)
    assert torch.isfinite(ref).all() and ref.abs().max() > 1e-3
    assert torch.allclose(par, ref, atol=1e-10, rtol=0)


def test_forward_mode_parameter_tangents_disable_early_stop():
    # a tangent only on a parameter (torch.func.functional_call under jvp, or a dual parameter)
    from torch.autograd import forward_ad as fwAD

    layer = _fixed_point_layer(True)
    layer.requires_grad_(False)
    z0 = torch.zeros(1, N, D, dtype=torch.float64)
    name = "head.weight"
    p = dict(layer.named_parameters())[name]
    tp = torch.randn(p.shape, dtype=p.dtype, generator=torch.Generator().manual_seed(4))

    class _Inverse(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, z, **k):
            return self.inner.inverse(z, **k)

    wrapper = _Inverse(layer)

    def f(w, **k):
        return torch.func.functional_call(wrapper, {"inner." + name: w}, (z0,), k)

    with _math_sdpa(), torch.no_grad():
        ref = torch.func.jvp(lambda w: f(w), (p,), (tp,))[1]
        par = torch.func.jvp(lambda w: f(w, method="jacobi"), (p,), (tp,))[1]
        assert torch.allclose(par, ref, atol=1e-10, rtol=0)
        assert ref.abs().max() > 1e-3
        # forward_ad with functional_call (parameters swapped for dual tensors), no torch.func
        with fwAD.dual_level():
            out_fc = fwAD.unpack_dual(f(fwAD.make_dual(p.detach(), tp), method="jacobi")).tangent
        assert torch.allclose(out_fc, ref, atol=1e-10, rtol=0)
        # a dual tensor on a plain (non-parameter) attribute: caught by the check of the iterate
        with fwAD.dual_level():
            orig = layer.head.weight
            dual = fwAD.make_dual(orig.detach(), tp)
            del layer.head.weight
            layer.head.weight = dual
            try:
                count = _count_iterations(layer, lambda: layer.inverse(z0, method="jacobi"))
                out = fwAD.unpack_dual(layer.inverse(z0, method="jacobi")).tangent
            finally:
                del layer.head.weight
                layer.head.weight = orig
    assert count == N
    assert torch.allclose(out, ref, atol=1e-10, rtol=0)


def test_derivatives_tracked_detection():
    from torch.autograd import forward_ad as fwAD

    from cjd_flows.bijections.autoregressive import _derivatives_tracked

    x = torch.randn(3, dtype=torch.float64)
    assert not _derivatives_tracked([x])
    assert _derivatives_tracked([x.clone().requires_grad_(True)])
    with torch.no_grad():
        assert not _derivatives_tracked([x.clone().requires_grad_(True)])
        with fwAD.dual_level():
            assert _derivatives_tracked([x, fwAD.make_dual(x, torch.ones_like(x))])
            assert not _derivatives_tracked([x])
    seen = []
    torch.func.jvp(lambda u: (seen.append(_derivatives_tracked([x])), u)[1], (x,), (x,))
    torch.func.vmap(lambda u: (seen.append(_derivatives_tracked([x])), u)[1])(x[:, None])
    assert seen == [True, True]


def test_vmap_parallel_inverse_fallback_warning_and_limit():
    # re-review of #90: under vmap (no derivative taken) the fallback warning must not claim
    # that derivatives are tracked, and batched vmap of the parallel iteration is documented
    # as unsupported (data-dependent checks)
    layer = _fixed_point_layer(True)
    z = torch.randn(4, 1, N, D, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        ref = layer.inverse(z.squeeze(1))
        with pytest.warns(RuntimeWarning, match="torch.func transform is active") as rec:
            out = torch.func.vmap(lambda u: layer.inverse(u, method="jacobi", max_iter=3))(z)
        assert all("derivatives are tracked" not in str(w.message) for w in rec)
        assert torch.allclose(out.squeeze(1), ref, atol=1e-10, rtol=0)
        with pytest.raises(RuntimeError, match="data-dependent control flow"):
            torch.func.vmap(lambda u: layer.inverse(u, method="jacobi"))(z)


def _count_iterations(layer, fn):
    count = [0]
    inv = layer._invert_token

    def counting(*a):
        count[0] += 1
        return inv(*a)

    layer._invert_token = counting
    try:
        fn()
    finally:
        del layer._invert_token
    return count[0]


@pytest.mark.parametrize("method,block_size,n_blocks", [("jacobi", None, 1), ("gauss_seidel", 3, 3)])
def test_early_stopping_only_without_grad(method, block_size, n_blocks):
    # identity layer (zero head): the first pass is already the fixed point
    torch.manual_seed(13)
    layer = TransformerAutoregressive((N, D), embed_dim=16, depth=2, num_heads=2).double()
    z = torch.randn(2, N, D, dtype=torch.float64)
    kw = _kw(method, block_size)
    full = N  # sum of the block lengths
    with torch.no_grad():
        assert _count_iterations(layer, lambda: layer.inverse(z, **kw)) == n_blocks  # stops early
        assert _count_iterations(layer, lambda: layer.inverse(z, tol=0.0, **kw)) == full  # tol=0: never
    # with grad: no early stopping, whether the gradient comes from z or from the parameters
    assert _count_iterations(layer, lambda: layer.inverse(z, **kw)) == full
    assert _count_iterations(layer, lambda: layer.inverse(z.clone().requires_grad_(True), **kw)) == full
    layer.requires_grad_(False)
    assert _count_iterations(layer, lambda: layer.inverse(z, **kw)) == n_blocks  # nothing requires grad
    assert _count_iterations(layer, lambda: layer.inverse(z.clone().requires_grad_(True), **kw)) == full


def test_no_early_stop_with_small_max_iter_falls_back():
    # under grad (or tol=0) max_iter below the block length cannot be exact: sequential with a warning
    torch.manual_seed(14)
    layer = TransformerAutoregressive((N, D), embed_dim=16, depth=2, num_heads=2).double()
    z = torch.randn(2, N, D, dtype=torch.float64)
    with pytest.warns(RuntimeWarning, match="without early stopping.*falling back to sequential"):
        x = layer.inverse(z, method="jacobi", max_iter=1)
    assert torch.equal(x, layer.inverse(z))
    assert _count_iterations(layer, lambda: layer.inverse(z, method="jacobi", max_iter=N)) == N
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error")
        assert torch.equal(layer.inverse(z, method="jacobi", max_iter=1), z)  # no grad: stops after one pass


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
