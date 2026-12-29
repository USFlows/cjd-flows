import pytest
import torch
from torch import nn

from cjd_flows.core import Bijection, Flow, StandardNormal
from cjd_flows.export import export_module, to_onnx, verify_onnx

onnx = pytest.importorskip("onnx")


class AffineCtx(Bijection):
    """z = (x - b - W c) * exp(s): constant det, optional context."""

    def __init__(self, d, context_dim=0):
        super().__init__()
        self.b = nn.Parameter(torch.randn(d) * 0.1)
        self.s = nn.Parameter(torch.tensor(0.2))
        self.d = d
        self.ctx = nn.Linear(context_dim, d, bias=False) if context_dim else None

    def _shift(self, context):
        s = self.b
        if self.ctx is not None and context is not None:
            s = s + self.ctx(context)
        return s

    def forward(self, x, context=None):
        return (x - self._shift(context)) * self.s.exp()

    def inverse(self, z, context=None):
        return z * (-self.s).exp() + self._shift(context)

    def log_abs_det(self):
        return self.d * self.s


class ReluMix(Bijection):
    """Additive coupling with a ReLU MLP conditioner (exercises nonlinear graphs)."""

    volume_preserving = True

    def __init__(self, d):
        super().__init__()
        self.h = d // 2
        self.net = nn.Sequential(nn.Linear(self.h, 8), nn.ReLU(), nn.Linear(8, d - self.h))

    def forward(self, x, context=None):
        a, b = x[:, : self.h], x[:, self.h :]
        return torch.cat([a, b + self.net(a)], 1)

    def inverse(self, z, context=None):
        a, b = z[:, : self.h], z[:, self.h :]
        return torch.cat([a, b - self.net(a)], 1)


def make_flow(d=4, context_dim=0):
    return Flow([AffineCtx(d, context_dim), ReluMix(d)], StandardNormal(d), context_dim=context_dim)


def test_wrapper_matches_flow():
    flow = make_flow()
    x = torch.randn(5, 4)
    assert torch.allclose(export_module(flow, "log_prob")(x), flow.log_prob(x))
    assert torch.allclose(export_module(flow, "forward")(x), flow.transform(x))
    assert torch.allclose(export_module(flow, "sample")(x), flow.generate(x))
    with pytest.raises(ValueError):
        export_module(flow, "nope")


@pytest.mark.parametrize("mode", ["log_prob", "forward", "inverse", "sample"])
def test_onnx_roundtrip(tmp_path, mode):
    torch.manual_seed(0)
    flow = make_flow()
    path = to_onnx(flow, tmp_path / f"{mode}.onnx", mode=mode, batch_size=2)
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    pytest.importorskip("onnxruntime")
    x = torch.randn(7, 4)  # different batch size -> dynamic batch works
    err = verify_onnx(flow, path, x)
    assert err < 1e-4


def test_onnx_context(tmp_path):
    pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    flow = make_flow(context_dim=2)
    with torch.no_grad():
        flow.bijection[0].ctx.weight.normal_()
    path = to_onnx(flow, tmp_path / "ctx.onnx", mode="log_prob")
    x, c = torch.randn(6, 4), torch.rand(6, 2)
    assert verify_onnx(flow, path, x, c) < 1e-4
    # baked-in default context
    path2 = to_onnx(flow, tmp_path / "noctx.onnx", mode="log_prob", with_context=False)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path2), providers=["CPUExecutionProvider"])
    assert len(sess.get_inputs()) == 1
    got = sess.run(None, {"x": x.numpy()})[0]
    assert torch.allclose(torch.from_numpy(got), flow.log_prob(x).detach(), atol=1e-4)


def test_onnx_dynamo_path(tmp_path):
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    flow = make_flow()
    try:
        path = to_onnx(flow, tmp_path / "dyn.onnx", mode="log_prob", dynamo=True)
    except Exception as e:  # pragma: no cover - exporter environment specific
        pytest.skip(f"dynamo exporter unavailable: {e}")
    assert verify_onnx(flow, path, torch.randn(3, 4)) < 1e-4


def _small_tar_flow():
    from cjd_flows.bijections import TransformerAutoregressive

    torch.manual_seed(0)
    tok = (4, 3)
    return Flow([TransformerAutoregressive(tok, embed_dim=16, depth=1, num_heads=2)], StandardNormal(tok))


def _small_jet_flow():
    from cjd_flows.bijections.coupling import SplitAdditiveCoupling
    from cjd_flows.conditioners import JetConditioner

    torch.manual_seed(0)

    def cond(i, o):
        return JetConditioner(i, embed_dim=16, depth=1, num_heads=2, token_size=2, out_dim=o[0])

    layer = SplitAdditiveCoupling((6,), cond, split="channel")
    with torch.no_grad():
        for p in layer.parameters():
            p.add_(torch.randn_like(p) * 0.2)
    return Flow([layer], StandardNormal((6,)))


@pytest.mark.parametrize("make", ["tar", "jet"])
def test_onnx_silent_fallback(tmp_path, capfd, make):
    # QK-RMSNorm models go straight to dynamo: no failed legacy attempt, nothing printed
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    flow = _small_tar_flow() if make == "tar" else _small_jet_flow()
    capfd.readouterr()
    path = to_onnx(flow, tmp_path / "silent.onnx", batch_size=2)
    out = capfd.readouterr()
    assert out.out == "" and out.err == ""
    x = torch.randn(3, *flow.event_shape)
    assert verify_onnx(flow, path, x) < 1e-4


def _spy_export(monkeypatch, fail=False):
    calls = []

    def fake(*a, dynamo=None, **k):
        calls.append(dynamo)
        if fail:
            raise ValueError(f"fail-{dynamo}\n" + "graph line\n" * 5000)

    monkeypatch.setattr(torch.onnx, "export", fake)
    return calls


def test_onnx_rmsnorm_model_skips_legacy(tmp_path, monkeypatch):
    calls = _spy_export(monkeypatch)
    to_onnx(_small_tar_flow(), tmp_path / "x.onnx")
    assert calls == [True]
    calls.clear()
    to_onnx(_small_jet_flow(), tmp_path / "x.onnx")
    assert calls == [True]


@pytest.mark.parametrize("opset", [17, 20, 23, 24])
def test_onnx_rmsnorm_model_skips_legacy_at_every_opset(tmp_path, monkeypatch, opset):
    # the legacy exporter has no symbolic for aten::rms_norm at any opset
    calls = _spy_export(monkeypatch)
    to_onnx(_small_tar_flow(), tmp_path / "x.onnx", opset=opset)
    assert calls == [True]


def test_registry_filter_drops_only_missing_package_records():
    import logging

    from cjd_flows.export import _REGISTRY_FILTER

    def rec(msg):
        return logging.LogRecord("x", logging.WARNING, "f", 1, msg, None, None)

    assert not _REGISTRY_FILTER.filter(rec("torchvision is not installed. Skipping torchvision::nms"))
    assert _REGISTRY_FILTER.filter(rec("some other warning"))


def test_onnx_export_silent_in_subprocess(tmp_path):
    # pytest captures logging and warnings itself, so capfd cannot see them:
    # check the real stdout/stderr of a plain interpreter
    import subprocess
    import sys

    pytest.importorskip("onnxscript")
    script = (
        "import sys, torch\n"
        "from cjd_flows.bijections import TransformerAutoregressive\n"
        "from cjd_flows.core import Flow, StandardNormal\n"
        "from cjd_flows.export import to_onnx\n"
        "torch.manual_seed(0)\n"
        "tok = (4, 3)\n"
        "flow = Flow([TransformerAutoregressive(tok, embed_dim=16, depth=1, num_heads=2)], StandardNormal(tok))\n"
        "to_onnx(flow, sys.argv[1], batch_size=2, opset=None if sys.argv[2] == 'None' else int(sys.argv[2]))\n"
    )
    # (an explicit opset < 18 makes the dynamo exporter itself warn about version conversion)
    for opset in (None, 23):
        r = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path / f"s{opset}.onnx"), str(opset)],
            capture_output=True, text=True, timeout=600,
        )
        assert r.returncode == 0, r.stderr[-2000:]
        assert r.stdout == "" and r.stderr == ""


def test_onnx_model_without_rmsnorm_uses_legacy(tmp_path, monkeypatch):
    calls = _spy_export(monkeypatch)
    to_onnx(make_flow(), tmp_path / "x.onnx")
    assert calls == [False]


def test_onnx_both_exporters_fail(tmp_path, monkeypatch):
    calls = _spy_export(monkeypatch, fail=True)
    with pytest.raises(RuntimeError) as ei:
        to_onnx(make_flow(), tmp_path / "x.onnx")
    msg = str(ei.value)
    assert calls == [False, True]
    assert "fail-False" in msg and "fail-True" in msg and "legacy" in msg and "dynamo" in msg
    assert len(msg) < 1500 and msg.count("graph line") <= 6 and "truncated" in msg
    assert isinstance(ei.value.__cause__, ValueError)
    assert isinstance(ei.value.__cause__.__context__, ValueError)  # full legacy error kept
    assert "graph line" in str(ei.value.__cause__.__context__).splitlines()[-1]


@pytest.mark.parametrize("dynamo", [True, False])
def test_onnx_explicit_exporter_goes_straight(tmp_path, monkeypatch, dynamo):
    calls = _spy_export(monkeypatch, fail=True)
    with pytest.raises(ValueError, match=f"fail-{dynamo}"):
        to_onnx(make_flow(), tmp_path / "x.onnx", dynamo=dynamo)
    assert calls == [dynamo]
    # also for models the automatic choice would route elsewhere
    calls.clear()
    with pytest.raises(ValueError):
        to_onnx(_small_tar_flow(), tmp_path / "x.onnx", dynamo=dynamo)
    assert calls == [dynamo]


@pytest.mark.parametrize("mode", ["log_prob", "forward", "inverse", "sample"])
def test_onnx_transformer_autoregressive(tmp_path, mode):
    # QK-RMSNorm needs the dynamo exporter (to_onnx falls back to it)
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from cjd_flows.bijections import TransformerAutoregressive

    torch.manual_seed(0)
    tok = (4, 3)
    flow = Flow(
        [
            TransformerAutoregressive(tok, embed_dim=16, depth=2, num_heads=2),
            TransformerAutoregressive(tok, embed_dim=16, depth=1, num_heads=2, reverse=True, scale=True),
        ],
        StandardNormal(tok),
    )
    with torch.no_grad():
        for p in flow.parameters():
            p.add_(torch.randn_like(p) * 0.2)
    path = to_onnx(flow, tmp_path / f"tar_{mode}.onnx", mode=mode, batch_size=2)
    assert verify_onnx(flow, path, torch.randn(5, *tok)) < 1e-4
