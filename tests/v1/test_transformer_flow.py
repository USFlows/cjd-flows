"""Tests for the TarFlow-like builder :func:`cjd_flows.models.TransformerFlow`."""

import pytest
import torch

from cjd_flows import Chain, TransformerFlow, load, save
from cjd_flows.bijections import GlobalScale, Patchify, Shift, TransformerAutoregressive
from cjd_flows.conditioners import _JetBlock
from cjd_flows.models import TransformerFlow as TransformerFlowDirect
from cjd_flows.testing import check_bijection, jacobian_log_abs_det

SMALL = dict(blocks=3, embed_dim=16, depth=1, num_heads=2)


def _perturb(module: torch.nn.Module, scale: float = 0.2) -> None:
    with torch.no_grad():
        for p in module.parameters():
            fan = p.shape[-1] if p.dim() > 0 else 1
            p.add_(scale * torch.randn_like(p) / fan**0.5)


def _make(shape, ctx=0, **kw):
    torch.manual_seed(0)
    flow = TransformerFlow(shape, context_dim=ctx, **{**SMALL, **kw}).double()
    flow.train()
    flow.log_prob(torch.randn(16, *shape, dtype=torch.float64), None)  # Shift data init
    _perturb(flow)
    return flow.eval()


def test_exported_at_top_level():
    assert TransformerFlow is TransformerFlowDirect


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("ctx", [0, 3])
@pytest.mark.parametrize("shape,patch", [((2, 4, 4), 2), ((6, 3), 2)], ids=["image", "tokens"])
def test_bijection_contract(shape, patch, ctx, scale):
    flow = _make(shape, ctx, patch_size=patch, scale=scale)
    x = torch.randn(4, *shape, dtype=torch.float64)
    c = torch.randn(4, ctx, dtype=torch.float64) if ctx else None
    layers = list(flow.bijection)
    if isinstance(layers[0], Patchify):
        # check_bijection needs shape-preserving layers: test the token part, then
        # the whole image flow (round trip, autograd log-determinant) by hand
        tokens = layers[0](x)
        check_bijection(Chain(*layers[1:]), tokens, context=c)
        z = flow.transform(x, c)
        assert z.shape == (4, *flow.latent_shape)
        assert torch.allclose(flow.generate(z, c), x, atol=1e-8)
        ref = jacobian_log_abs_det(lambda v: flow.transform(v, c[:1] if c is not None else None), x[:2])
        assert torch.allclose(ref, flow.log_abs_det().expand(2), atol=1e-8)
    else:
        check_bijection(flow.bijection, x, context=c)


def test_structure_image_and_tokens():
    flow = TransformerFlow((2, 4, 4), patch_size=2, **SMALL)
    layers = list(flow.bijection)
    assert isinstance(layers[0], Patchify)
    tas = [m for m in layers if isinstance(m, TransformerAutoregressive)]
    assert [m.reverse for m in tas] == [False, True, False]
    assert all(m.event_shape == (4, 8) for m in tas)
    assert isinstance(layers[-2], Shift) and isinstance(layers[-1], GlobalScale)
    assert flow.event_shape == (2, 4, 4) and flow.latent_shape == (4, 8)

    flow = TransformerFlow((6, 3), patch_size=5, **SMALL)  # patch_size is ignored for tokens
    assert not any(isinstance(m, Patchify) for m in flow.bijection)

    flow = TransformerFlow((6, 3), shift=None, global_scale=False, **SMALL)
    assert all(isinstance(m, TransformerAutoregressive) for m in flow.bijection)


@pytest.mark.parametrize("ctx_shape", [(3,), (1, 3), (4, 3)])
def test_context_broadcasting(ctx_shape):
    flow = _make((2, 4, 4), 3, patch_size=2, scale=True)
    x = torch.randn(4, 2, 4, 4, dtype=torch.float64)
    c = torch.randn(*ctx_shape, dtype=torch.float64)
    full = c.expand(4, 3)
    assert torch.allclose(flow.log_prob(x, c), flow.log_prob(x, full))
    assert not torch.allclose(flow.log_prob(x, c), flow.log_prob(x, c + 1))


def test_log_abs_det_constant_and_global_scale_only():
    flow = _make((2, 4, 4), patch_size=2, scale=True)
    gs = [m for m in flow.bijection if isinstance(m, GlobalScale)][0]
    assert torch.allclose(flow.log_abs_det(), gs.log_abs_det())
    assert flow.log_abs_det().dim() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dtype_follows_input(dtype):
    flow = _make((2, 4, 4), patch_size=2, scale=True).to(dtype)
    x = torch.randn(3, 2, 4, 4, dtype=dtype)
    assert flow.log_prob(x).dtype == dtype
    with torch.no_grad():
        assert flow.sample((2,)).dtype == dtype


@pytest.mark.parametrize(
    "shape,kw,ctx",
    [
        ((2, 4, 4), dict(patch_size=2, scale=True, base="ggmix"), 0),
        ((6, 3), dict(shift="channel", p=1.0, base="gg"), 2),
    ],
    ids=["image", "tokens-ctx"],
)
def test_save_load_roundtrip(tmp_path, shape, kw, ctx):
    flow = _make(shape, ctx, **kw)
    x = torch.randn(5, *shape, dtype=torch.float64)
    c = torch.randn(5, ctx, dtype=torch.float64) if ctx else None
    path = save(flow, tmp_path / "f.pt")
    torch.manual_seed(7)
    loaded = load(path)
    assert not loaded.training
    assert loaded.builder_config == flow.builder_config
    assert torch.equal(loaded.log_prob(x, c), flow.log_prob(x, c))
    z = torch.randn(3, *flow.latent_shape, dtype=torch.float64)
    cz = c[:3] if c is not None else None
    assert torch.equal(loaded.generate(z, cz), flow.generate(z, cz))


def test_sample_shapes():
    flow = _make((2, 4, 4), patch_size=2, scale=True)
    with torch.no_grad():
        s = flow.sample((3, 2))
        assert s.shape == (3, 2, 2, 4, 4) and torch.isfinite(flow.log_prob(s)).all()
        assert flow.sample().shape == (2, 4, 4)
    assert flow.rsample((2,)).shape == (2, 2, 4, 4)  # differentiable inverse
    flow = _make((6, 3))
    with torch.no_grad():
        assert flow.sample((4,)).shape == (4, 6, 3)


def test_builder_config_recorded():
    flow = TransformerFlow((2, 4, 4), patch_size=2, scale=True, **SMALL)
    cfg = flow.builder_config
    assert cfg["builder"] == "TransformerFlow"
    kw = cfg["kwargs"]
    assert kw["patch_size"] == 2 and kw["scale"] is True and kw["blocks"] == 3
    assert kw["event_shape"] in ((2, 4, 4), [2, 4, 4])
    assert kw["clamp"] == 0.5 and kw["base"] == "gaussian"  # defaults are recorded


def test_invalid_arguments():
    with pytest.raises(ValueError, match="divisible"):
        TransformerFlow((2, 5, 4), patch_size=2, **SMALL)
    with pytest.raises(ValueError, match="divisible"):
        TransformerFlow((2, 4, 4), patch_size=3, **SMALL)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="patch_size"):
            TransformerFlow((2, 4, 4), patch_size=bad, **SMALL)
    for bad in (0, -2, 1.5, True):
        with pytest.raises(ValueError, match="blocks"):
            TransformerFlow((6, 3), **{**SMALL, "blocks": bad})
    with pytest.raises(ValueError):
        TransformerFlow((5,), **SMALL)
    with pytest.raises(ValueError):  # validated by the layer
        TransformerFlow((6, 3), scale=True, clamp=0.0, **SMALL)
    with pytest.raises(ValueError):
        TransformerFlow((6, 3), base="nope", **SMALL)


@pytest.mark.parametrize("seed", [0, 3, 5, 9, 15, 21, 27, 33])
@pytest.mark.parametrize("shape,kw,std", [
    ((3, 16, 16), dict(embed_dim=16, depth=1, num_heads=2), 0.3 / 4),  # 64 tokens
    ((3, 32, 32), dict(embed_dim=64, depth=2, num_heads=1), 0.3 / 8),  # 256 tokens, default patch
])
def test_float32_sampling_roundtrip_with_saturated_scales_at_default_clamp(seed, shape, kw, std):
    # log-scales saturated at the default clamp: the sequential inverse must
    # still return x in float32, for several seeds (the error depends on them)
    torch.manual_seed(seed)
    flow = TransformerFlow(shape, blocks=4, scale=True, **kw)
    with torch.no_grad():
        for m in flow.modules():
            if isinstance(m, _JetBlock):
                # open the adaLN-zero gates: attention and MLP are active, as after training
                m.ada[-1].weight.normal_(0, 0.1)
                m.ada[-1].bias.normal_(0, 0.5)
            if isinstance(m, TransformerAutoregressive):
                m.head.weight.normal_(0, std)
                D = m.token_dim
                m.head.bias[:D] = 20 * torch.randn(D)
    flow.eval()
    x = torch.rand(4, *shape) * 2 - 1
    with torch.no_grad():
        z = flow.transform(x)
        assert z.dtype == torch.float32
        assert torch.isfinite(flow.log_prob(x)).all()
        assert (flow.generate(z) - x).abs().max() < 1e-3


@pytest.mark.parametrize("shape,kw", [
    ((1, 8), {}),            # one token of data
    ((1, 64), {}),           # mono 1-D signal is token data, one token
    ((3, 8, 8), {"patch_size": 8}),  # one patch
    ((1, 8, 8, 8), {"patch_size": 8}),  # 3-D volume, one patch
])
def test_single_token_rejected(shape, kw):
    with pytest.raises(ValueError, match="at least 2 tokens"):
        TransformerFlow(shape, **{**SMALL, **kw})


def test_two_tokens_accepted():
    flow = TransformerFlow((3, 8, 8), patch_size=4, **SMALL)
    assert flow.log_prob(torch.randn(2, 3, 8, 8)).shape == (2,)


def test_fit_with_gaussian_noise_runs():
    from cjd_flows import fit
    from cjd_flows.train import NoiseAugmentation

    torch.manual_seed(0)
    flow = TransformerFlow((1, 4, 4), patch_size=2, blocks=2, embed_dim=16, depth=1, num_heads=2)
    x = torch.rand(32, 1, 4, 4) * 2 - 1
    fit(flow, x, epochs=1, batch_size=16, noise=NoiseAugmentation("gaussian", sigma=0.05))
    assert torch.isfinite(flow.log_prob(x)).all()
