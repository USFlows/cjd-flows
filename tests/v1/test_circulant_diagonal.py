"""Tests for CirculantDiagonalLinear (CDFlow, Feng and Liao, NeurIPS 2025, arXiv:2510.25323)."""

import copy
import math

import pytest
import torch

from cjd_flows.bijections.linear import (
    AffineFromMatrix,
    CirculantDiagonalLinear,
    LULinear,
    merge_linear,
)
from cjd_flows.core import Chain, Flow, StandardNormal
from cjd_flows.export import export_module
from cjd_flows.testing import check_bijection

F64 = torch.float64


def _randomize(layer, scale=0.7, seed=0):
    """Random non-identity parameters, including random signs of the real entries."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in layer.parameters():
            p.copy_(scale * torch.randn(p.shape, generator=g, dtype=F64).to(p))
        layer.freq_phase.copy_((3.0 * torch.randn(layer.freq_phase.shape, generator=g, dtype=F64)).to(layer.freq_phase))
        for b in (layer.diag_sign, layer.freq_sign):
            b.copy_(torch.where(torch.rand(b.shape, generator=g) < 0.5, -1.0, 1.0).to(b))
    return layer


def _reference_matrix(layer):
    """Dense W built independently: explicit DFT matrices and the full conjugate-symmetric spectrum."""
    n = layer.channels
    eye = torch.eye(n, dtype=torch.complex128)
    Fm = torch.fft.fft(eye, dim=0)  # DFT matrix: Fm @ x == fft(x)
    Finv = torch.linalg.inv(Fm)
    d = layer.diagonals().detach().double()
    half = layer.spectra().detach().to(torch.complex128)
    W = torch.diag(d[0].to(torch.complex128))
    for j in range(layer.num_factors - 1):
        full = torch.empty(n, dtype=torch.complex128)
        full[: half.shape[1]] = half[j]
        for k in range(half.shape[1], n):
            full[k] = half[j, n - k].conj()
        C = Finv @ torch.diag(full) @ Fm
        W = W @ C @ torch.diag(d[j + 1].to(torch.complex128))
    return W


NS = [1, 2, 3, 4, 5, 8]


@pytest.mark.parametrize("m", [1, 2, 3])
@pytest.mark.parametrize("n", NS)
def test_check_bijection_vectors_and_images(n, m):
    for shape in [(n,), (n, 3, 2)]:
        layer = _randomize(CirculantDiagonalLinear(shape, num_factors=m, bias=True).double(), seed=n + 10 * m)
        torch.manual_seed(0)
        x = torch.randn(6, *shape, dtype=F64)
        check_bijection(layer, x)
        assert layer.piecewise_affine and not layer.volume_preserving


@pytest.mark.parametrize("m", [1, 2, 3])
@pytest.mark.parametrize("n", NS + [9, 16])
def test_dense_matrix_real_slogdet_and_inverse(n, m):
    """Mandatory: W from the layer is real, matches an independent DFT construction, and
    slogdet(W) equals log_abs_det() (catches a wrong half-spectrum multiplicity)."""
    shape = (n, 2, 2)
    # unbounded, so the sensitivity check below can shift raw log-moduli additively
    layer = _randomize(CirculantDiagonalLinear(shape, num_factors=m, max_log_modulus=None).double(), seed=3 * n + m)
    W = layer.weight()
    assert W.dtype == F64
    ref = _reference_matrix(layer)
    assert ref.imag.abs().max().item() < 1e-10  # the circulants are real
    torch.testing.assert_close(W, ref.real)
    slog = torch.linalg.slogdet(W).logabsdet
    torch.testing.assert_close(layer.log_abs_det_weight(), slog)
    torch.testing.assert_close(layer.log_abs_det(), 4 * slog)
    # inverse: matrix and data path agree with a dense solve
    torch.testing.assert_close(layer.inverse_weight(), torch.linalg.inv(W))
    z = torch.randn(3, *shape, dtype=F64)
    x_ref = torch.einsum("ij,bj...->bi...", torch.linalg.inv(W), z)
    torch.testing.assert_close(layer.inverse(z), x_ref)
    if m >= 2 and n >= 3:
        # sensitivity: raise the interior log-moduli; slogdet follows the
        # doubled count, a count of one per half-spectrum entry would not
        n_int = (n - 1) // 2
        with torch.no_grad():
            layer.freq_log_modulus[:, 1 : 1 + n_int] += 0.5
        slog2 = torch.linalg.slogdet(layer.weight()).logabsdet
        torch.testing.assert_close(slog2 - slog, torch.tensor(2 * 0.5 * n_int * (m - 1), dtype=F64))
        torch.testing.assert_close(layer.log_abs_det_weight(), slog2)


@pytest.mark.parametrize("n", [2, 3, 6, 7])
def test_unit_det(n):
    layer = _randomize(CirculantDiagonalLinear((n, 3), num_factors=3, unit_det=True).double(), scale=2.0, seed=n)
    assert layer.volume_preserving
    assert abs(layer.log_abs_det().item()) < 1e-12
    assert abs(torch.linalg.slogdet(layer.weight()).logabsdet.item()) < 1e-10
    s, _ = layer.log_moduli()
    assert s.std().item() > 0.5  # anisotropic scaling remains
    check_bijection(layer, torch.randn(5, n, 3, dtype=F64))


@pytest.mark.parametrize("kwargs", [{}, {"max_log_modulus": 3.0}, {"unit_det": True}, {"bias": True}])
@pytest.mark.parametrize("m", [1, 2, 3])
def test_identity_at_init(m, kwargs):
    for n in (1, 4, 5):
        layer = CirculantDiagonalLinear((n, 2), num_factors=m, **kwargs)
        torch.testing.assert_close(layer.weight(), torch.eye(n), atol=1e-6, rtol=0)
        x = torch.randn(3, n, 2)
        torch.testing.assert_close(layer(x), x, atol=1e-6, rtol=0)
        assert layer.log_abs_det().item() == 0.0


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("unit_det", [False, True])
@pytest.mark.parametrize("kwargs", [{}, {"max_log_modulus": 4.0}, {"max_log_modulus": 4.0, "soft_clamp": False}])
@pytest.mark.parametrize("m", [1, 2, 3, 5])
def test_extreme_parameters_float_range(m, kwargs, unit_det, dtype):
    """Regression (internal review): unbounded log-moduli made exp() underflow to 0 / overflow
    to inf, the map NaN while log_abs_det() stayed finite. The default bound prevents that."""
    big = {torch.float32: 120.0, F64: 800.0}[dtype]
    x = torch.randn(4, 6, 2, dtype=F64).to(dtype)
    for diag, freq in [(0.0, -big), (big, 0.0), (-big, big), (big, -big)]:
        layer = CirculantDiagonalLinear((6, 2), num_factors=m, unit_det=unit_det, **kwargs).to(dtype)
        with torch.no_grad():
            layer.diag_log_modulus.fill_(diag)
            layer.diag_log_modulus[:, ::2] *= -1.0  # anisotropic: both extremes inside a factor
            layer.freq_log_modulus.fill_(freq)
            layer.freq_phase.fill_(1e3)
        d, c = layer.diagonals(), layer.spectra()
        assert (d.abs() > 0).all() and torch.isfinite(d).all()
        assert (c.abs() > 0).all() and torch.isfinite(c).all()
        z = layer(x)
        x2 = layer.inverse(z)
        assert torch.isfinite(z).all() and torch.isfinite(x2).all()
        assert torch.isfinite(layer.weight()).all() and torch.isfinite(layer.inverse_weight()).all()
        # log_abs_det stays consistent with the map: compare with float64 slogdet of the dense matrix
        ref = copy.deepcopy(layer).double()
        slog = torch.linalg.slogdet(ref.weight()).logabsdet
        torch.testing.assert_close(layer.log_abs_det_weight().double(), slog, atol=1e-2, rtol=1e-4)


def test_auto_bound_default_and_opt_out():
    for m in (1, 2, 3):
        layer = CirculantDiagonalLinear(4, num_factors=m)
        M = CirculantDiagonalLinear.AUTO_LOG_MODULUS_BUDGET / (2 * m - 1)
        assert layer.max_log_modulus == pytest.approx(M)
        assert layer.max_condition_number == pytest.approx(math.exp(2 * M * (2 * m - 1)))
        # chosen for float32 working precision, not only against overflow (PR #144, finding 1)
        assert layer.max_condition_number == pytest.approx(1e4)
    assert CirculantDiagonalLinear(4, max_log_modulus=None).max_log_modulus is None
    assert CirculantDiagonalLinear(4, max_log_modulus="auto").max_log_modulus == pytest.approx(math.log(1e4) / 6)


@pytest.mark.parametrize("unit_det", [False, True])
def test_auto_bound_keeps_float32_round_trip_accurate(unit_det):
    """Regression (PR #144, finding 1): the old overflow-only default (budget 30) allowed
    cond(W) up to e^60; with n=2, m=2 and spectrum exp(+-10) both columns of the float32
    weight rounded to the same values and inverse(forward([1, 0])) gave [0.5, 0.5]."""
    layer = CirculantDiagonalLinear(2, num_factors=2, unit_det=unit_det)
    with torch.no_grad():
        layer.diag_log_modulus.zero_()
        layer.freq_log_modulus.copy_(torch.tensor([[120.0, -120.0]]))
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.3, -2.0]])
    x2 = layer.inverse(layer(x))
    torch.testing.assert_close(x2, x, atol=1e-5, rtol=1e-5)
    W = layer.weight()
    assert W.dtype == torch.float32
    assert torch.linalg.cond(W.double()).item() <= 1e4 * (1 + 1e-6)
    slog = torch.linalg.slogdet(W.double()).logabsdet
    torch.testing.assert_close(layer.log_abs_det().double(), slog, atol=1e-5, rtol=1e-5)


def test_extreme_parameters_stay_invertible_unbounded_float64():
    layer = CirculantDiagonalLinear((6, 2), num_factors=3, max_log_modulus=None).double()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        layer.diag_log_modulus.copy_(40 * torch.randn(layer.diag_log_modulus.shape, generator=g, dtype=F64))
        layer.freq_log_modulus.copy_(-40 + 5 * torch.randn(layer.freq_log_modulus.shape, generator=g, dtype=F64))
        layer.freq_phase.copy_(1e3 * torch.randn(layer.freq_phase.shape, generator=g, dtype=F64))
    assert (layer.diagonals().abs() > 0).all()
    assert (layer.spectra().abs() > 0).all()
    assert torch.isfinite(layer.log_abs_det())
    x = torch.randn(4, 6, 2, dtype=F64)
    assert torch.isfinite(layer(x)).all() and torch.isfinite(layer.inverse(layer(x))).all()


@pytest.mark.parametrize("soft", [True, False])
@pytest.mark.parametrize("unit_det", [False, True])
@pytest.mark.parametrize("n", [5, 8])
def test_condition_number_bound(n, unit_det, soft):
    M = 1.5
    layer = CirculantDiagonalLinear((n,), num_factors=3, max_log_modulus=M, soft_clamp=soft, unit_det=unit_det).double()
    _randomize(layer, scale=20.0, seed=n)  # far beyond the clamp
    s, t = layer.log_moduli()
    raw = layer.diag_log_modulus
    clamped = M * torch.tanh(raw / M) if soft else raw.clamp(-M, M)
    shift = s - clamped
    if unit_det:  # the projection shifts every log-modulus by the same amount
        torch.testing.assert_close(shift, shift.flatten()[0].expand_as(shift))
    else:
        assert shift.abs().max().item() == 0.0
        assert s.abs().max().item() <= M and t.abs().max().item() <= M
    W = layer.weight()
    cond = torch.linalg.cond(W).item()
    bound = layer.condition_number_bound().item()
    assert cond <= bound * (1 + 1e-9)
    assert bound <= layer.max_condition_number * (1 + 1e-9)
    assert layer.max_condition_number == pytest.approx(math.exp(2 * M * 5))
    log_lip, log_lip_inv = layer.log_norm_bounds()
    assert torch.linalg.matrix_norm(W, 2).log().item() <= log_lip.item() + 1e-9
    assert torch.linalg.matrix_norm(torch.linalg.inv(W), 2).log().item() <= log_lip_inv.item() + 1e-9
    assert CirculantDiagonalLinear(4, max_log_modulus=None).max_condition_number is None


@pytest.mark.parametrize("m, M", [(8, 40.0), (32, 8.0), (2, 14.0)])
def test_bound_too_large_for_num_factors_raises(m, M):
    # review (#146, re-review): the log-norm of W can reach 2 M (2m - 1); it must stay < 80
    with pytest.raises(ValueError):
        CirculantDiagonalLinear((6,), num_factors=m, max_log_modulus=M)


@pytest.mark.parametrize("m", [1, 2, 3, 8])
def test_largest_accepted_bound_max_condition_number_is_finite(m):
    layer = CirculantDiagonalLinear((6,), num_factors=m, max_log_modulus=40.0 / (2 * m - 1))
    assert math.isfinite(layer.max_condition_number)


@pytest.mark.parametrize("n", [255, 256, 384])
def test_float32_accuracy_large_n(n):
    layer = _randomize(CirculantDiagonalLinear((n, 2, 2), num_factors=2), scale=0.3, seed=n)
    torch.manual_seed(0)
    x = torch.randn(16, n, 2, 2)
    z = layer(x)
    assert z.dtype == torch.float32
    err = (layer.inverse(z) - x).abs().max().item()
    assert err < 1e-4 * x.abs().max().item()
    ref = copy.deepcopy(layer).double()
    ld64 = torch.linalg.slogdet(ref.weight()).logabsdet * 4
    torch.testing.assert_close(layer.log_abs_det().double(), ld64, atol=1e-3, rtol=1e-5)
    torch.testing.assert_close(z.double(), ref(x.double()), atol=1e-4, rtol=1e-4)


def test_merge_linear_and_freeze_export():
    torch.manual_seed(0)
    shape = (5, 3, 3)
    cd = _randomize(CirculantDiagonalLinear(shape, num_factors=2, bias=True).double(), seed=1)
    cd2 = _randomize(CirculantDiagonalLinear(shape, num_factors=3).double(), seed=2)
    chain = Chain(cd, LULinear(shape, identity_init=False).double(), cd2.inv).eval()
    merged = merge_linear(chain, min_group=1)
    assert len(merged) == 1 and isinstance(merged[0], AffineFromMatrix)
    x = torch.randn(4, *shape, dtype=F64)
    torch.testing.assert_close(merged(x), chain(x))
    torch.testing.assert_close(merged.inverse(x), chain.inverse(x))
    torch.testing.assert_close(merged.log_abs_det(), chain.log_abs_det())
    # ONNX path: the frozen wrapper contains no FFT and reproduces log_prob
    flow = Flow(Chain(cd, cd2), StandardNormal(shape)).double().eval()
    wrapper = export_module(flow, "log_prob", freeze_linear=True)
    assert not any(isinstance(mod, CirculantDiagonalLinear) for mod in wrapper.bijection.modules())
    torch.testing.assert_close(wrapper(x), flow.log_prob(x))


def test_state_dict_roundtrip_and_dtype_conversion():
    shape = (6, 2)
    a = _randomize(CirculantDiagonalLinear(shape, num_factors=3, bias=True, unit_det=True), seed=5)
    b = CirculantDiagonalLinear(shape, num_factors=3, bias=True, unit_det=True)
    b.load_state_dict(a.state_dict())  # includes the sign buffers
    assert torch.equal(b.diag_sign, a.diag_sign) and torch.equal(b.freq_sign, a.freq_sign)
    x = torch.randn(3, *shape)
    torch.testing.assert_close(a(x), b(x))
    torch.testing.assert_close(a.inverse(x), b.inverse(x))
    ca, cb = Chain(a, LULinear(shape)), Chain(CirculantDiagonalLinear(shape, 3, True, bias=True), LULinear(shape))
    cb.load_state_dict(ca.state_dict())
    torch.testing.assert_close(ca(x), cb(x))
    d = a.double()
    assert d(x.double()).dtype == F64 and d.log_abs_det().dtype == F64 and d.weight().dtype == F64


def test_gradients_reach_all_parameters():
    layer = _randomize(CirculantDiagonalLinear((7, 2), num_factors=2).double(), seed=3)
    x = torch.randn(4, 7, 2, dtype=F64)
    loss = layer(x).square().sum() + layer.log_abs_det()
    grads = torch.autograd.grad(loss, [layer.diag_log_modulus, layer.freq_log_modulus, layer.freq_phase])
    for gr in grads:
        assert torch.isfinite(gr).all() and gr.abs().sum() > 0


def test_no_dense_inverse(monkeypatch):
    layer = _randomize(CirculantDiagonalLinear((6, 3, 3)), seed=0)

    def boom(*a, **k):
        raise AssertionError("dense inverse used")

    monkeypatch.setattr(torch, "inverse", boom)
    monkeypatch.setattr(torch.linalg, "inv", boom)
    monkeypatch.setattr(torch.linalg, "solve", boom)
    x = torch.randn(2, 6, 3, 3)
    layer.inverse(layer(x))
    layer.log_abs_det()


def test_argument_validation():
    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError):
            CirculantDiagonalLinear(4, num_factors=bad)
    for bad in (0.0, -1.0, float("inf"), float("nan"), "none", "AUTO", 1e39, 41.0, 81.0, 700.0, 1e-46, 1e-7):
        with pytest.raises(ValueError):
            CirculantDiagonalLinear(4, max_log_modulus=bad)


@pytest.mark.parametrize("soft", [True, False])
def test_cd_unit_det_saturated_max_bound_is_finite_float32(soft):
    """Review (#146): zero-sum centring doubles the raw bound; exp must stay finite."""
    M = 40.0
    layer = CirculantDiagonalLinear((4,), num_factors=1, max_log_modulus=M, soft_clamp=soft, unit_det=True)
    with torch.no_grad():
        layer.diag_log_modulus.copy_(torch.tensor([[4000.0, -4000.0, -4000.0, -4000.0]]))
    s, _ = layer.log_moduli()
    assert s.abs().max().item() < 2 * M
    assert torch.isfinite(layer.weight()).all()
    assert torch.isfinite(layer(torch.randn(3, 4))).all()


@pytest.mark.parametrize("soft", [True, False])
@pytest.mark.parametrize("unit_det", [False, True])
@pytest.mark.parametrize("m", [2, 3])
def test_cd_multi_factor_saturated_max_bound_is_finite_float32(m, unit_det, soft):
    """Review (#146, re-review): W is a product of 2m - 1 factors; the largest accepted bound must stay finite."""
    n = 4
    layer = CirculantDiagonalLinear((n,), num_factors=m, max_log_modulus=40.0 / (2 * m - 1), soft_clamp=soft, unit_det=unit_det)
    with torch.no_grad():
        for p in (layer.diag_log_modulus, layer.freq_log_modulus):
            p.fill_(4000.0)
            if unit_det:
                p.view(-1)[1::2] = -4000.0
        if unit_det:
            layer.diag_log_modulus.view(-1)[0] = 4000.0
    W = layer.weight()
    assert torch.isfinite(W).all()
    y = layer(torch.randn(3, n))
    assert torch.isfinite(y).all()
    assert torch.isfinite(layer.inverse(y)).all()
    assert torch.isfinite(layer.log_abs_det()).all()


@pytest.mark.parametrize("soft", [True, False])
@pytest.mark.parametrize("M", [1e-6, 40.0 / 3])
def test_extreme_accepted_max_log_modulus_is_finite_in_float32(M, soft):
    # regression: M = 1e39 / 1e-46 used to give NaN (soft) or a RuntimeError (hard) in float32
    torch.manual_seed(0)
    layer = CirculantDiagonalLinear(4, max_log_modulus=M, soft_clamp=soft)
    x = torch.randn(3, 4)
    y = layer(x)
    assert y.dtype == torch.float32
    assert torch.isfinite(y).all()
    assert torch.isfinite(layer.log_abs_det()).all()
    assert torch.allclose(layer.inverse(y), x, atol=1e-4)
