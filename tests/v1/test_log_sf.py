"""Log survival functions of the norm laws and the ``hdr_tail`` score (issue #107)."""

import math

import pytest
import torch
from torch import nn

from cjd_flows.core import Bijection, Flow, StandardNormal
from cjd_flows.radial import RadialBase
from cjd_flows.radial._numerics import log_betainc, log_gammaincc
from cjd_flows.radial.norms import (
    GammaMixture,
    GeneralizedGamma,
    GeneralizedGammaMixture,
    KhinchineNorm,
    LogNormalMixture,
    MonotoneProfileNorm,
    NormDistribution,
    SplineNorm,
    StudentTNorm,
    WeibullMixture,
)
from cjd_flows.radial.recalibration import TabulatedNorm
from cjd_flows.scores import ALL_KINDS, anomaly_scores, auroc

mpmath = pytest.importorskip("mpmath")
mpmath.mp.dps = 40
F64 = torch.float64


def _mp_log_q(a, x):
    return float(mpmath.log(mpmath.gammainc(mpmath.mpf(a), mpmath.mpf(x), mpmath.inf, regularized=True)))


def _chi_ref(r, d):
    return _mp_log_q(d / 2.0, mpmath.mpf(r) ** 2 / 2)


def _close(value, ref, rtol):
    return abs(value - ref) <= rtol * max(1.0, abs(ref))


# ------------------------------------------------------------- special functions
@pytest.mark.parametrize("a", [0.5, 1.0, 3.7, 392.0, 5000.0])
def test_log_gammaincc_matches_mpmath_into_the_underflow_range(a):
    xs = torch.tensor([1e-10, 0.3 * a, a, a + 1, 1.5 * a + 10, 3 * a + 50, 10 * a + 800, 1e6], dtype=F64)
    v = log_gammaincc(torch.tensor(a, dtype=F64), xs)
    assert torch.isfinite(v).all()
    for x, val in zip(xs.tolist(), v.tolist()):
        assert _close(val, _mp_log_q(a, x), 1e-9), (a, x)
    # far beyond the float64 underflow of Q itself
    assert float(v[-1]) < -7e5
    edge = log_gammaincc(torch.tensor(a, dtype=F64), torch.tensor([0.0, math.inf], dtype=F64))
    assert edge.tolist() == [0.0, -math.inf]


@pytest.mark.parametrize("a,b", [(2.5, 392.0), (392.0, 2.5), (0.5, 1.0), (50.0, 50.0)])
def test_log_betainc_matches_mpmath(a, b):
    lx = torch.linspace(-900.0, -1e-8, 17, dtype=F64)
    l1x = torch.log(-torch.expm1(lx))
    v = log_betainc(a, b, lx, l1x)
    for t, val in zip(lx.tolist(), v.tolist()):
        ref = float(mpmath.log(mpmath.betainc(a, b, 0, mpmath.exp(t), regularized=True)))
        assert _close(val, ref, 1e-12), (a, b, t)


# ------------------------------------------------------------- norm distributions
def _perturb(norm: NormDistribution, seed: int, scale: float = 0.2) -> NormDistribution:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for prm in norm.parameters():
            prm.add_(scale * torch.randn(prm.shape, generator=g, dtype=prm.dtype))
    return norm


def _tabulated(d):
    g = torch.Generator().manual_seed(3)
    radii = torch.randn(400, d, generator=g, dtype=F64).norm(dim=-1)
    return TabulatedNorm.from_radii(radii, d)


def _monotone(d):
    norm = MonotoneProfileNorm(d).double()
    with torch.no_grad():
        norm.ramp_logits.copy_(torch.linspace(-3.0, 0.5, norm.ramp_logits.numel(), dtype=F64))
    return norm


FACTORIES = {
    "gg": lambda d: _perturb(GeneralizedGamma(d).double(), 0),
    "ggmix": lambda d: _perturb(GeneralizedGammaMixture(d, n_components=3).double(), 1),
    "gamma": lambda d: _perturb(GammaMixture(d, n_components=2).double(), 2),
    "weibull": lambda d: _perturb(WeibullMixture(d, n_components=2).double(), 3),
    "lognormal": lambda d: _perturb(LogNormalMixture(d, n_components=2).double(), 4),
    "student": lambda d: StudentTNorm(d, df=3.0).double(),
    "khinchine": lambda d: KhinchineNorm(d).double(),
    "spline-normal": lambda d: _perturb(SplineNorm(d).double(), 5, 0.5),
    "spline-logistic": lambda d: _perturb(SplineNorm(d, base="logistic").double(), 6, 0.5),
    "monotone": _monotone,
    "tabulated": _tabulated,
}


def _radii(norm: NormDistribution, n: int = 300, span: float = 25.0) -> torch.Tensor:
    lo, hi = norm.log_radius_bounds()
    return torch.exp(torch.linspace(lo - 1.0, hi + span * (hi - lo) / 10 + 2.0, n, dtype=F64))


@pytest.mark.parametrize("name", list(FACTORIES))
@pytest.mark.parametrize("d", [2, 50])
def test_log_sf_matches_log1p_cdf_where_accurate(name, d):
    norm = FACTORIES[name](d)
    with torch.no_grad():
        r = _radii(norm, 200, span=0.0)
        cdf = norm.cdf(r).double()
        ref = torch.log1p(-cdf)
        v = norm.log_sf(r)
    assert v.dtype == F64 and v.shape == r.shape
    ok = cdf <= 0.999
    assert ok.sum() > 20
    # khinchine, monotone and student have tabulated/quadrature CDFs (error ~1e-5); log_sf
    # of the student law is exact (checked against mpmath below)
    tol = 1e-4 if name in ("khinchine", "monotone", "student") else 1e-8
    torch.testing.assert_close(v[ok], ref[ok], rtol=tol, atol=tol)


@pytest.mark.parametrize("name", list(FACTORIES))
@pytest.mark.parametrize("d", [1, 3, 784])
def test_log_sf_is_finite_and_strictly_decreasing(name, d):
    norm = FACTORIES[name](d)
    with torch.no_grad():
        r = _radii(norm)
        v = norm.log_sf(r)
        cdf = norm.cdf(r).double()
    assert torch.isfinite(v).all()
    assert (v <= 0).all()
    tail = cdf > 0.5  # from the bulk into the far tail (the region of anomalies)
    vt = v[tail]
    assert (vt[1:] < vt[:-1]).all()
    # also in the lower half, as long as the CDF is representable (log1p(-F) ≈ -F)
    # (strictly wherever the CDF increases: a mixture may have gaps of zero float64 density)
    body = cdf > 1e-280
    vb, cb = v[body], cdf[body]
    assert (vb[1:] <= vb[:-1]).all()
    rising = cb[1:] > cb[:-1]
    assert rising.sum() > 10
    assert (vb[1:][rising] < vb[:-1][rising]).all()
    # far beyond the resolution of 1 - cdf in float64 (log(2^-53) = -36.7)
    assert float(vt[-1]) < -50.0
    # r <= 0: P(R >= r) = 1
    assert norm.log_sf(torch.tensor([0.0, -1.0], dtype=F64)).tolist() == [0.0, 0.0]


def _gg_mix_ref(norm: GeneralizedGammaMixture, r: float) -> float:
    a, b, lt, w = (t.detach().tolist() for t in (norm.a, norm.beta, norm.log_theta, norm.weights))
    terms = [
        mpmath.log(wk) + mpmath.log(mpmath.gammainc(ak / bk, (mpmath.mpf(r) / mpmath.exp(ltk)) ** bk, mpmath.inf, regularized=True))
        for ak, bk, ltk, wk in zip(a, b, lt, w)
    ]
    return float(mpmath.log(sum(mpmath.exp(t) for t in terms)))


@pytest.mark.parametrize("name", ["gg", "ggmix", "gamma", "weibull"])
def test_generalized_gamma_log_sf_far_tail_reference(name):
    d = 20
    norm = FACTORIES[name](d)
    scipy_stats = pytest.importorskip("scipy.stats")
    lo, hi = norm.log_radius_bounds()
    rs = [math.exp(hi) * f for f in (1.0, 1.5, 3.0, 10.0)]
    v = norm.log_sf(torch.tensor(rs, dtype=F64)).tolist()
    for r, val in zip(rs, v):
        assert _close(val, _gg_mix_ref(norm, r), 1e-9)
    if name == "gg":  # scipy's generalized gamma, as long as its logsf does not underflow
        a, b, th = (float(t.detach()) for t in (norm.a, norm.beta, norm.theta))
        r = math.exp(hi) * 1.2
        ref = float(scipy_stats.gengamma(a / b, b, scale=th).logsf(r))
        assert math.isfinite(ref)
        assert _close(float(norm.log_sf(torch.tensor(r, dtype=F64)).detach()), ref, 1e-8)


def test_lognormal_student_spline_far_tail_references():
    stats = pytest.importorskip("scipy.stats")
    d = 10
    ln = FACTORIES["lognormal"](d)
    s = torch.tensor([3.0, 6.0, 30.0], dtype=F64)
    v = ln.log_sf(torch.exp(s)).tolist()
    mu, sig, w = ln.mu.tolist(), ln.sigma.tolist(), ln.weights.tolist()
    for si, val in zip(s.tolist(), v):
        ref = mpmath.log(sum(wk * mpmath.ncdf(-(si - mk) / sk) for mk, sk, wk in zip(mu, sig, w)))
        assert _close(val, float(ref), 1e-10)

    st = StudentTNorm(d, df=3.0).double()
    nu = float(st.df.detach())  # the stored parameter (initialized in float32, not exactly 3)
    alpha, bp = d / st.beta, nu / st.beta
    with torch.no_grad():
        for r in (2.0, 10.0, 1e3, 1e40):
            x = (mpmath.mpf(r) / mpmath.exp(float(st.log_theta))) ** st.beta / nu
            ref = float(mpmath.log(mpmath.betainc(bp, alpha, 0, 1 / (1 + x), regularized=True)))
            assert _close(float(st.log_sf(torch.tensor(r, dtype=F64))), ref, 1e-12)
    # scipy: X = (R/θ)^β / ν ~ BetaPrime(α, β')
    r = 6.0
    x = (r / float(st.log_theta.exp())) ** st.beta / nu
    assert _close(float(st.log_sf(torch.tensor(r, dtype=F64))), stats.betaprime(alpha, bp).logsf(x), 1e-9)

    sp = FACTORIES["spline-normal"](d)
    # beyond the spline domain the map is affine: y = (u - shift) e^{-log_scale}
    s_far = sp.ref_loc + sp.ref_scale * (float(sp.shift) + 20.0 * float(sp.log_scale.exp()))
    y = 20.0
    assert _close(float(sp.log_sf(torch.tensor(math.exp(s_far), dtype=F64))), stats.norm.logsf(y), 1e-9)


@pytest.mark.parametrize("d", [1, 3, 784])
def test_khinchine_default_is_chi_also_in_the_far_tail(d):
    old = torch.get_default_dtype()
    torch.set_default_dtype(F64)  # exact float64 parameters (no float32 rounding of the mixing law)
    try:
        norm = KhinchineNorm(d)  # default mixing: R ~ chi(d) exactly
    finally:
        torch.set_default_dtype(old)
    rs = [f * math.sqrt(d) for f in (0.1, 0.7, 1.0, 1.5, 3.0, 10.0)]
    v = norm.log_sf(torch.tensor(rs, dtype=F64)).tolist()
    for r, val in zip(rs, v):
        # bulk: the tabulated Khinchine CDF (≈1e-6); upper tail: quadrature (≈1e-10)
        assert _close(val, _chi_ref(r, d), 1e-5 if r <= 1.01 * math.sqrt(d) else 1e-8), r


def test_monotone_profile_log_sf_matches_quadrature_beyond_the_table():
    integrate = pytest.importorskip("scipy.integrate")
    d = 5
    norm = _monotone(d)
    lo, hi = norm._support()

    def ell(s):
        st = torch.tensor(s, dtype=F64)
        return float(-norm.phi(st) + d * st)

    grid = torch.linspace(lo, hi, 2001, dtype=F64)
    e_max = float((-norm.phi(grid) + d * grid).max())
    z, _ = integrate.quad(lambda x: math.exp(ell(x) - e_max), lo - 5.0, hi + 5.0, epsabs=0, epsrel=1e-12, limit=400)
    log_z = e_max + math.log(z)
    with torch.no_grad():
        mode = float(grid[torch.argmax(-norm.phi(grid) + d * grid)])

    for s in (mode, mode + 0.3, hi - 0.3, hi, hi + 0.5, hi + 2.0):
        e0 = ell(s)
        val, _ = integrate.quad(lambda x, e0=e0: math.exp(ell(x) - e0), s, s + 5.0, epsabs=0, epsrel=1e-12, limit=200)
        ref = e0 + math.log(val) - log_z
        got = float(norm.log_sf(torch.tensor(math.exp(s), dtype=F64)))
        # absolute error of the log = relative error of P(R >= r): the grid normalizer (≈1e-5),
        # constant in the tail (the tail integral itself is exact to quadrature accuracy)
        assert abs(got - ref) < 2e-5, s


def test_tabulated_log_sf_tail_and_no_tail():
    d = 4
    norm = _tabulated(d)
    s_last = float(norm.log_knots[-1])
    for dz in (0.5, 3.0, 40.0):
        s = s_last + dz * norm.tail_scale
        ref = math.log(norm._tau) + float(mpmath.log(mpmath.erfc(dz / math.sqrt(2)))) - norm._log_z
        assert _close(float(norm.log_sf(torch.tensor(math.exp(s), dtype=F64))), ref, 1e-10)
    # without a tail the law ends at the last knot; log_sf continues with the finite surrogate
    # -700 - κ (log r - log r_last): continuous at the knot, strictly decreasing beyond (no ties)
    bare = TabulatedNorm(d, knots=torch.tensor([1.0, 2.0, 3.0]), masses=torch.tensor([0.2, 0.5, 0.3]))
    v = bare.log_sf(torch.tensor([0.5, 1.5, 2.9, 3.0, 4.0, 1e100, 1e300], dtype=F64))
    assert torch.isfinite(v).all() and (v[1:] < v[:-1]).all()
    assert float(v[3]) == pytest.approx(-700.0, abs=1e-12)
    assert float(v[4]) == pytest.approx(-700.0 - d * math.log(4.0 / 3.0), abs=1e-9)
    torch.testing.assert_close(v[:3], torch.log1p(-bare.cdf(torch.tensor([0.5, 1.5, 2.9], dtype=F64))))
    # just below the knot the surrogate mass does not hide the exact value
    eps = 1e-9
    exact = math.log(0.3 * (1 - (1 - eps) ** d) / (1 - (2.0 / 3.0) ** d))
    assert float(bare.log_sf(torch.tensor(3.0 * (1 - eps), dtype=F64))) == pytest.approx(exact, rel=1e-6)


def test_tabulated_no_tail_hdr_tail_keeps_ranking_beyond_the_table():
    # review of #107: without a tail every radius beyond the last knot had hdr_tail = +inf (ties)
    d = 20
    g = torch.Generator().manual_seed(0)
    radii = torch.randn(2000, d, generator=g, dtype=F64).norm(dim=-1)
    norm = TabulatedNorm.from_radii(radii, d, tail=False)
    r_last = float(norm.log_knots[-1].exp())
    flow = Flow([_Id(d, F64)], RadialBase((d,), norm=norm)).double()
    r_in = r_last + 2.0 * torch.rand(300, generator=g, dtype=F64)
    r_out = r_last + 1.0 + 5.0 * torch.rand(300, generator=g, dtype=F64)
    s_in = anomaly_scores(flow, _points(r_in, d, 1), ["latent_norm", "hdr_tail"])
    s_out = anomaly_scores(flow, _points(r_out, d, 2), ["latent_norm", "hdr_tail"])
    assert torch.isfinite(s_in["hdr_tail"]).all() and torch.isfinite(s_out["hdr_tail"]).all()
    a_norm = auroc(s_in["latent_norm"], s_out["latent_norm"])
    assert a_norm > 0.8
    assert auroc(s_in["hdr_tail"], s_out["hdr_tail"]) == pytest.approx(a_norm, abs=1e-12)


@pytest.mark.parametrize("name", list(FACTORIES))
def test_log_sf_non_finite_radii(name):
    # review of #107: NaN radii were mapped to log_sf = 0 (the most typical score), inf to NaN
    norm = FACTORIES[name](5)
    with torch.no_grad():
        v = norm.log_sf(torch.tensor([math.nan, math.inf, 0.0], dtype=F64))
        w = norm.log_sf_log_radius(torch.tensor([math.inf], dtype=F64))
    assert math.isnan(float(v[0]))
    assert v[1:].tolist() == [-math.inf, 0.0]
    assert float(w) == -math.inf


@pytest.mark.parametrize("name", ["gg", "monotone", "tabulated"])
def test_hdr_tail_non_finite_latents_are_not_scored_as_typical(name):
    d = 4
    flow = Flow([_Id(d, F64)], RadialBase((d,), norm=FACTORIES[name](d))).double()
    x = torch.ones(3, d, dtype=F64)
    x[1, 0] = math.nan
    x[2, 0] = math.inf
    s = anomaly_scores(flow, x, ["latent_norm", "hdr_tail"])
    t = s["hdr_tail"]
    assert math.isfinite(float(t[0])) and math.isnan(float(t[1])) and float(t[2]) == math.inf
    with pytest.raises(ValueError):
        auroc(t[:2], t[:1])


def test_monotone_profile_lower_tail_d784_matches_chi():
    # review of #107: below the grid log_sf was exactly 0 and near it flat (ties)
    d = 784
    norm = MonotoneProfileNorm(d).double()  # initial law: the reference law, chi(784)
    with torch.no_grad():
        r = torch.linspace(20.0, 300.0, 10000, dtype=F64)
        v = norm.log_sf(r)
        assert (v[1:] < v[:-1]).all()
        rs = [18.0, 20.0, 22.0, 25.0, 26.5]
        got = (-torch.expm1(norm.log_sf(torch.tensor(rs, dtype=F64)))).tolist()
    for rr, f in zip(rs, got):
        ref = float(mpmath.gammainc(d / 2, 0, mpmath.mpf(rr) ** 2 / 2, regularized=True))
        assert abs(f - ref) <= 1e-4 * ref, rr  # relative error of the grid normalizer


@pytest.mark.parametrize("tail", [True, False])
def test_tabulated_lower_tail_resolves_small_cdf(tail):
    d = 4
    g = torch.Generator().manual_seed(3)
    radii = torch.randn(400, d, generator=g, dtype=F64).norm(dim=-1)
    norm = TabulatedNorm.from_radii(radii, d, tail=tail)
    lo, hi = norm.log_radius_bounds()
    r = torch.exp(torch.linspace(lo - 3.0, hi, 400000, dtype=F64))
    v = norm.log_sf(r)
    assert (v[1:] < v[:-1]).all()  # 185k exact ties before the fix
    cdf = norm.cdf(r)
    low = (cdf < 0.5) & (cdf > 1e-300)
    torch.testing.assert_close(-v[low], -torch.log1p(-cdf[low]), rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("name", ["gg", "lognormal", "student", "khinchine", "spline-normal", "monotone", "tabulated"])
def test_log_sf_float32_module_and_inputs(name):
    d = 30
    norm64 = FACTORIES[name](d)
    norm32 = FACTORIES[name](d).float()
    r = _radii(norm64, 50)
    with torch.no_grad():
        v64 = norm64.log_sf(r)
        v32 = norm32.log_sf(r.float())
    assert v32.dtype == F64 and torch.isfinite(v32).all()
    torch.testing.assert_close(v32, v64, rtol=1e-4, atol=1e-4)


def test_default_log_sf_saturates_documented():
    class Exp(NormDistribution):
        def log_prob_log_radius(self, s):
            return s - torch.exp(s)

        def cdf(self, r):
            return -torch.expm1(-torch.as_tensor(r))

        def log_radius_bounds(self):
            return -30.0, 4.0

    norm = Exp(1).double()
    v = norm.log_sf(torch.tensor([0.5, 2.0, 50.0], dtype=F64))
    torch.testing.assert_close(v[:2], torch.tensor([-0.5, -2.0], dtype=F64))
    assert v[2] == -math.inf  # the base-class fallback saturates (subclasses override it)


# ------------------------------------------------------------- hdr_tail score
class _Id(Bijection):
    volume_preserving = True

    def __init__(self, d, dtype):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(d, dtype=dtype))

    def forward(self, x, context=None):
        return x - self.b

    def inverse(self, z, context=None):
        return z + self.b


def _points(radii: torch.Tensor, d: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(radii.numel(), d, generator=g, dtype=F64)
    return u / u.norm(dim=-1, keepdim=True) * radii.unsqueeze(-1)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_hdr_tail_issue_107_standard_normal_d784(dtype):
    d = 784
    flow = Flow([_Id(d, dtype)], StandardNormal(d)).to(dtype)
    r = torch.linspace(20.0, 10 * math.sqrt(d), 300, dtype=F64)
    x = _points(r, d).to(dtype)
    s = anomaly_scores(flow, x, ["latent_norm", "hdr", "hdr_tail"], batch_size=128)
    t = s["hdr_tail"]
    assert t.dtype == F64 and torch.isfinite(t).all()
    assert (t[1:] > t[:-1]).all()  # strictly increasing in r (Spearman correlation 1)
    assert (s["latent_norm"][1:] > s["latent_norm"][:-1]).all()
    assert (s["hdr"] == 1).sum() > 200  # the saturation of the issue
    ref = [-_chi_ref(float(v), d) for v in s["latent_norm"][::37].double()]
    for got, want in zip(t[::37].tolist(), ref):
        assert _close(got, want, 1e-8)

    # synthetic in/out split in the saturated range (as in the issue: hdr == 1 for both),
    # e.g. a flow whose in-distribution latents are already too large
    g = torch.Generator().manual_seed(1)
    r_in = 36.0 + 14.0 * torch.rand(400, generator=g, dtype=F64)
    r_out = 40.0 + 30.0 * torch.rand(400, generator=g, dtype=F64)
    s_in = anomaly_scores(flow, _points(r_in, d, 2).to(dtype), ["latent_norm", "hdr", "hdr_tail"])
    s_out = anomaly_scores(flow, _points(r_out, d, 3).to(dtype), ["latent_norm", "hdr", "hdr_tail"])
    assert (s_in["hdr"] == 1).all() and (s_out["hdr"] == 1).all()
    a_norm = auroc(s_in["latent_norm"], s_out["latent_norm"])
    assert a_norm > 0.8
    assert auroc(s_in["hdr_tail"], s_out["hdr_tail"]) == pytest.approx(a_norm, abs=1e-12)
    assert auroc(s_in["hdr"], s_out["hdr"]) == 0.5  # all tied


@pytest.mark.parametrize("name", ["gg", "student", "khinchine", "monotone", "tabulated"])
def test_hdr_tail_radial_base_equals_minus_log_sf(name):
    d = 6
    norm = FACTORIES[name](d)
    flow = Flow([_Id(d, F64)], RadialBase((d,), norm=norm)).double()
    r = torch.exp(torch.linspace(-1.0, 3.5, 40, dtype=F64))
    s = anomaly_scores(flow, _points(r, d), ["latent_norm", "hdr_tail"])
    with torch.no_grad():
        torch.testing.assert_close(s["hdr_tail"], -norm.log_sf(s["latent_norm"]))


def test_hdr_tail_in_all_kinds_and_duck_typed_fallback():
    assert "hdr_tail" in ALL_KINDS

    class Norm(nn.Module):
        def log_prob(self, r):
            return -r

        def cdf(self, r):
            return 1 - torch.exp(-r)

    class RadialLike(StandardNormal):
        def __init__(self, d):
            super().__init__(d)
            self.norm = Norm()
            self.p = 1.0

        def norm_of(self, z):
            return z.abs().sum(-1)

    flow = Flow([_Id(3, torch.float32)], RadialLike(3))
    x = torch.randn(20, 3)
    s = anomaly_scores(flow, x)
    assert "hdr_tail" in s
    torch.testing.assert_close(s["hdr_tail"], x.abs().sum(-1).double(), rtol=1e-5, atol=1e-5)
