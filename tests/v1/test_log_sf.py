"""Log survival functions of the norm laws and the ``hdr_tail`` score (issue #107)."""

import math
import warnings

import pytest
import torch
from torch import nn

from cjd_flows.core import Bijection, Flow, StandardNormal
from cjd_flows.radial import RadialBase
from cjd_flows.radial._numerics import (
    log1mexp,
    log_betainc,
    log_decreasing_tail_integral,
    log_gammaincc,
    log_increasing_tail_integral,
)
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


# ----------------------------------------------------- review findings on PR #160
def _rel_close(value, ref, rtol):
    return abs(value - ref) <= rtol * abs(ref)


@pytest.mark.parametrize("a", [1e-20, 1e-12, 1e-10, 1e-6, 1e-3, 0.05, 0.5, 0.9])
def test_log_gammaincc_small_shape_keeps_small_upper_tail(a):
    # Q(a, x) ≈ a E_1(x) is tiny for tiny a although x <= a; 1 - P loses it (finding 1).
    # torch.special.gammaincc takes 1 - P up to x = 1.1 (internal review A: 4x off at x = 1.1)
    xs = [a, 1e-12, 1e-3, 0.1, 0.5, 1.0, 1.0000001, 1.05, 1.1, 1.2, 1.5, 1.5000001, 1.6, 2.0, 5.0]
    v = log_gammaincc(torch.tensor(a, dtype=F64), torch.tensor(xs, dtype=F64))
    for x, val in zip(xs, v.tolist()):
        assert math.isfinite(val)
        assert _rel_close(val, _mp_log_q(a, x), 1e-10), (a, x, val)
    # strictly decreasing across both switches (x = 1 of the old code, x = 1.5 of the series)
    xs = torch.cat([torch.linspace(0.9, 1.7, 801, dtype=F64), torch.tensor([1.0, 1.5], dtype=F64)]).unique()
    v = log_gammaincc(torch.tensor(a, dtype=F64), xs)
    assert bool((v.diff() < 0).all()), a
    assert _rel_close(float(log_gammaincc(torch.tensor(1e-20, dtype=F64), torch.tensor(1e-20, dtype=F64))),
                      -42.23455043416663, 1e-12)


def test_generalized_gamma_small_shape_log_sf():
    g = GeneralizedGamma(1, a=1e-20, beta=1.0, theta=1.0, learn_shape=False).double()
    r = torch.tensor([1e-20, 1e-10, 0.5, 1.0, 1.0000001, 1.1, 1.2, 1.5, 2.0], dtype=F64)
    with torch.no_grad():
        v = g.log_sf(r)
        # internal review A: log_sf jumped up by 1.29 just above r = 1
        dense = g.log_sf(torch.linspace(0.5, 2.5, 2001, dtype=F64))
    a = float((g.a / g.beta).detach())  # the float32-rounded shape the module stores
    assert a == pytest.approx(1e-20, rel=1e-5)
    for x, val in zip(r.tolist(), v.tolist()):
        assert _rel_close(val, _mp_log_q(a, x), 1e-10), (x, val)
    assert bool((dense.diff() < 0).all())


@pytest.mark.parametrize("name", list(FACTORIES))
def test_log_sf_python_scalars_are_not_rounded_to_float32(name):
    # finding 2: a Python radius went through the default float32 dtype (1e40 -> inf, 1e-50 -> 0)
    norm = FACTORIES[name](3)
    with torch.no_grad():
        for r in (1e40, 1e-50):
            assert float(norm.log_sf(r)) == float(norm.log_sf(torch.tensor(r, dtype=F64))), r


def test_student_log_sf_python_scalar_closed_form():
    # d = 2, ν = 2, θ = 1: X = r²/2 ~ BetaPrime(1, 1), so P(R >= r) = 1 / (1 + r²/2)
    st = StudentTNorm(2, df=2.0, theta=1.0).double()
    # with the stored (float32-rounded) ν: P(R >= r) = (1 + x)^{-ν/2}, x = (r/θ)² / ν
    nu, theta = float(st.df.detach()), float(st.log_theta.detach().exp())
    assert nu == pytest.approx(2.0, rel=1e-6) and theta == pytest.approx(1.0, rel=1e-6)
    with torch.no_grad():
        big, small = float(st.log_sf(1e40)), float(st.log_sf(1e-50))
    ref_big = -nu / 2 * float(mpmath.log1p(mpmath.mpf(1e40) ** 2 / theta**2 / nu))
    ref_small = -nu / 2 * float(mpmath.log1p(mpmath.mpf(1e-50) ** 2 / theta**2 / nu))
    assert _rel_close(big, ref_big, 1e-12) and big == pytest.approx(-183.5137, abs=1e-4)
    assert _rel_close(small, ref_small, 1e-10) and small < 0


def test_lognormal_log_sf_lower_tail_below_ndtr_underflow():
    # finding 3: torch.special.ndtr returns 0 at z = -9 and -10
    ln = LogNormalMixture(1, n_components=2, loc=[0.0, 0.5], scale=[1.0, 1.0], weights=[0.3, 0.7], spread=0.0).double()
    z = [-9.0, -10.0, -20.0]
    with torch.no_grad():
        v = ln.log_sf_log_radius(torch.tensor(z, dtype=F64))
        v_r = ln.log_sf(torch.exp(torch.tensor(z, dtype=F64)))
    w, mu, sig = (x.detach().tolist() for x in (ln.weights, ln.mu, ln.sigma))
    for s, val, val_r in zip(z, v.tolist(), v_r.tolist()):
        ref = -float(sum(wk * mpmath.ncdf((s - mk) / sk) for wk, mk, sk in zip(w, mu, sig)))
        assert _rel_close(val, ref, 1e-10), (s, val, ref)
        assert _rel_close(val_r, ref, 1e-10), (s, val_r, ref)
    assert bool((v.diff() > 0).all())


def test_khinchine_float32_lower_tail_resolved():
    # finding 4: the float32 CDF underflowed at r = 16, 17 (d = 784), so hdr_tail tied at 0
    r = torch.tensor([14.0, 15.0, 16.0, 17.0, 18.0], dtype=F64)
    with torch.no_grad():
        v32 = KhinchineNorm(784).log_sf(r)
        v64 = KhinchineNorm(784).double().log_sf(r)
    assert bool((v32 < 0).all()) and bool((v32.diff() < 0).all())
    torch.testing.assert_close(v32, v64, rtol=1e-3, atol=0.0)
    # (below the median F_R is now a quadrature of F_C, not the grid density, so every r is
    # resolved; the remaining 1e-3 covers the float32-rounded θ = √2 of the mixing law)
    for x, val in zip(r.tolist(), v64.tolist()):
        # default mixing: R ~ chi(784); log P(R >= r) = log1p(-P(392, r²/2)) ≈ -P
        ref = -float(mpmath.gammainc(392, 0, mpmath.mpf(x) ** 2 / 2, regularized=True))
        assert _rel_close(val, ref, 1e-3), (x, val, ref)


def _separated_khinchine_ref(s, mix):
    # P(log R >= s) = Σ_k π_k E[(1 - e^{-(log C_k - s)})_+], log C_k ~ N(μ_k, σ_k²), d = 1
    tot = mpmath.mpf(0)
    for w, mu, sig in zip(*(x.detach().tolist() for x in (mix.weights, mix.mu, mix.sigma))):
        if s < mu + 20 * sig:
            pts = sorted({s, max(s, mu - 20 * sig), max(s, mu), mu + 20 * sig, mu + 1})
            tot += w * mpmath.quad(lambda c, mu=mu, sig=sig: mpmath.npdf(c, mu, sig) * (1 - mpmath.e ** (s - c)), pts)
    return float(mpmath.log(tot))


def test_khinchine_separated_mixture_not_missed():
    # finding 5: a tilt by the local hazard missed the far component (log_sf rose from -2.925 to -2.303)
    mix = LogNormalMixture(
        1, n_components=2, loc=[0.0, 10.0], scale=[0.001, 0.001], weights=[0.9, 0.1], spread=0.0
    ).double()
    norm = KhinchineNorm(1, mixing=mix).double()
    s = torch.tensor([0.0, 0.01, 0.02, 2.0, 5.0, 9.99, 10.0], dtype=F64)
    with torch.no_grad():
        v = norm.log_sf_log_radius(s)
        assert float(norm.log_sf(1.0)) > float(norm.log_sf(math.exp(0.01)))
    assert bool((v.diff() < 0).all())
    for x, val in zip(s.tolist(), v.tolist()):
        assert _rel_close(val, _separated_khinchine_ref(x, mix), 1e-10), (x, val)


# ------------------------------------------------- internal review of the fixes (B, C, D)
def _lognormal_khinchine_exact(s, mix, d):
    """Exact ``log P(log R >= s)`` for ``KhinchineNorm(d, mixing=LogNormalMixture)``.

    ``E[(1 - e^{-d(X - s)})_+]`` for ``X ~ N(μ, σ²)`` is
    ``Φ(z) - e^{d(s - μ) + d²σ²/2} Φ(z - dσ)`` with ``z = (μ - s)/σ``.
    """
    s = mpmath.mpf(s)
    tot = mpmath.mpf(0)
    for w, mu, sig in zip(*(x.detach().tolist() for x in (mix.weights, mix.mu, mix.sigma))):
        z = (mu - s) / sig
        tot += w * (mpmath.ncdf(z) - mpmath.exp(d * (s - mu) + d * d * sig * sig / 2) * mpmath.ncdf(z - d * sig))
    return float(mpmath.log(tot))


@pytest.mark.parametrize("d,s", [(1, [-3.0, -0.5, -0.05, -0.01]), (10, [-0.5, -0.05, -0.01]), (50, [-0.1, -0.02, -0.005])])
def test_khinchine_below_median_separated_mixture(d, s):
    # internal review B: below the median log1p(-F_R) with the grid density was 10 % off (d = 1, s = -0.05)
    mix = LogNormalMixture(d, n_components=2, loc=[0.0, 10.0], scale=[1e-3] * 2, weights=[0.5, 0.5], spread=0.0)
    norm = KhinchineNorm(d, mixing=mix.double()).double()
    with torch.no_grad():
        v = norm.log_sf_log_radius(torch.tensor(s, dtype=F64))
    assert bool((v > -math.log(2.0)).all())  # really the below-median branch
    for x, val in zip(s, v.tolist()):
        assert _rel_close(val, _lognormal_khinchine_exact(x, norm.mixing, d), 1e-11), (d, x, val)


def test_khinchine_narrow_components_no_ties_d50():
    # internal review B: 40 narrow components (σ = 1e-5), d = 50: log_sf was constant (ties) on [0.0002, 0.0399]
    w = torch.tensor([0.9**k for k in range(40)], dtype=F64)
    mix = LogNormalMixture(
        50, n_components=40, loc=[0.04 * k for k in range(40)], scale=[1e-5] * 40, weights=(w / w.sum()).tolist(),
        spread=0.0,
    ).double()
    norm = KhinchineNorm(50, mixing=mix).double()
    s = torch.linspace(-0.1, 0.1, 81, dtype=F64)
    with torch.no_grad():
        v = norm.log_sf_log_radius(s)
    assert bool((v.diff() < 0).all())
    for i in (0, 20, 41, 42, 50, 60, 80):
        x = float(s[i])
        assert _rel_close(float(v[i]), _lognormal_khinchine_exact(x, mix, 50), 1e-11), (x, float(v[i]))


def test_khinchine_plateau_accuracy_and_monotone_to_tolerance():
    # internal review C1: on the plateau log_sf rose by up to 2.1e-12 (rtol 1e-12); now 1e-14
    mix = LogNormalMixture(3, n_components=2, loc=[0.0, 10.0], scale=[1e-3] * 2, weights=[0.9, 0.1], spread=0.0)
    norm = KhinchineNorm(3, mixing=mix.double()).double()
    s = torch.linspace(-3.0, 16.0, 1201, dtype=F64)
    with torch.no_grad():
        v = norm.log_sf_log_radius(s)
    assert float(v.diff().max()) < 1e-13
    for i in range(0, 1201, 60):
        ref = _lognormal_khinchine_exact(float(s[i]), norm.mixing, 3)
        assert _rel_close(float(v[i]), ref, 1e-12), (float(s[i]), float(v[i]), ref)


def test_khinchine_plateau_monotone_on_dense_grid():
    # re-review 1: on a dense plateau grid the per-window budget rtol * total added up over the many
    # small windows at the distant step: isolated errors of 1.5e-13 (rises up to 1.4e-13; with the old
    # defaults rtol = 1e-12, max_iter = 400 up to 3e-12). Now monotone up to float64 rounding.
    mix = LogNormalMixture(3, n_components=2, loc=[0.0, 10.0], scale=[1e-3] * 2, weights=[0.9, 0.1], spread=0.0)
    norm = KhinchineNorm(3, mixing=mix.double()).double()
    s = torch.linspace(1.5, 2.5, 20001, dtype=F64)
    with torch.no_grad():
        v = norm.log_sf_log_radius(s)
    assert float(v.diff().max()) <= 1e-15  # one ulp of |log P| ≈ 2.3 is 4.4e-16
    for i in range(0, 20001, 2000):
        ref = _lognormal_khinchine_exact(float(s[i]), norm.mixing, 3)
        assert abs(float(v[i]) - ref) <= 1e-14, (float(s[i]), float(v[i]), ref)


def test_khinchine_failed_quadrature_not_routed_below_median():
    # re-review 2: σ = 1e-11 components: the quadrature accepted unchecked windows and returned
    # log P = +3.37; the median switch then gave -2.5e-8 (the most typical score; exact -17.5)
    mix = LogNormalMixture(
        1, n_components=2, loc=[0.0, 5.0], scale=[1e-11] * 2, weights=[0.5, 0.5], spread=0.0
    ).double()
    s = torch.tensor([5.0 + 3e-11], dtype=F64)
    with pytest.warns(RuntimeWarning, match="unreliable"):
        log_decreasing_tail_integral(mix.log_sf_log_radius, s, 1.0)
    _, converged = log_decreasing_tail_integral(mix.log_sf_log_radius, s, 1.0, return_converged=True)
    assert not bool(converged.any())
    with pytest.warns(RuntimeWarning, match="KhinchineNorm.log_sf: the tail quadrature did not converge"), \
            torch.no_grad():
        v = float(KhinchineNorm(1, mixing=mix).log_sf_log_radius(s))
        log_sc = float(mix.log_sf_log_radius(s))
    assert v <= min(0.0, log_sc) and v < -math.log(2.0) + 1e-12
    # converged queries report so
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _, ok = log_decreasing_tail_integral(
            lambda u: torch.special.log_ndtr(-u), torch.tensor([0.1, 3.0], dtype=F64), 1.0, return_converged=True
        )
    assert bool(ok.all())


def test_khinchine_many_separated_components_converge():
    # internal review C2: max_iter = 400 stopped silently at -0.0700065 (exact -0.0699830)
    mix = LogNormalMixture(
        1, n_components=40, loc=[0.5 * k for k in range(40)], scale=[1e-4] * 40, weights=[1 / 40] * 40, spread=0.0
    )
    norm = KhinchineNorm(1, mixing=mix.double()).double()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with torch.no_grad():
            v = float(norm.log_sf_log_radius(torch.tensor([0.1], dtype=F64)))
    assert _rel_close(v, _lognormal_khinchine_exact(0.1, norm.mixing, 1), 1e-11)
    assert v == pytest.approx(-0.0699830, abs=1e-7)


def test_tail_quadrature_warns_when_not_converged_and_validates_arguments():
    s = torch.tensor([0.1, 0.2], dtype=F64)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        log_decreasing_tail_integral(lambda u: torch.special.log_ndtr(-u), s, 1.0, max_iter=2)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        log_increasing_tail_integral(lambda u: torch.special.log_ndtr(u), s, 1.0, max_iter=2)
    for kw in ({"d": 0.0}, {"d": -1.0}, {"d": math.inf}, {"window": 0.0}, {"rtol": 0.0}, {"rtol": 1.0},
               {"rtol": math.nan}, {"max_iter": 0}):
        args = {"d": 1.0, **kw}
        d = args.pop("d")
        for fn in (log_decreasing_tail_integral, log_increasing_tail_integral):
            with pytest.raises(ValueError):
                fn(lambda u: torch.special.log_ndtr(-u), s, d, **args)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_increasing_tail_integral_closed_forms(dtype):
    # ∫_0^∞ e^{-e} Φ(s + e/d) de = Φ(s) + e^{d s + d²/2} Φ(-s - d)
    def exact(s, d):
        s = mpmath.mpf(s)
        return float(mpmath.log(mpmath.ncdf(s) + mpmath.exp(d * s + d * d / mpmath.mpf(2)) * mpmath.ncdf(-s - d)))

    cases = [(-3.0, 1.0), (-40.0, 1.0), (0.0, 1.0), (5.0, 1.0), (-3.0, 50.0), (-30.0, 784.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for s, d in cases:
            v = log_increasing_tail_integral(lambda u: torch.special.log_ndtr(u), torch.tensor([s], dtype=dtype), d)
            assert v.dtype == F64
            # relative in the integral (≈ 1 - 4.5e-8 at s = 5, so absolute in its log there)
            ref = exact(float(torch.tensor(s, dtype=dtype)), d)
            assert abs(float(v) - ref) <= 1e-12 * max(abs(ref), 1e-3), (s, d, float(v), ref)
        # very narrow steps of F: σ = 1e-5 (the integrand rises by e^{12.5 million} towards the step)
        v = log_increasing_tail_integral(
            lambda u: torch.special.log_ndtr(u / 1e-5), torch.tensor([-0.05], dtype=F64), 1.0
        )
    ref = float(mpmath.log(mpmath.ncdf(-0.05 / 1e-5) + mpmath.exp(-0.05 + 1e-10 / 2) * mpmath.ncdf(0.05 / 1e-5 - 1e-5)))
    assert _rel_close(float(v), ref, 1e-12)
    # non-finite queries give -inf (like the decreasing variant)
    v = log_increasing_tail_integral(lambda u: torch.special.log_ndtr(u), torch.tensor([math.inf, -math.inf]), 1.0)
    assert v.tolist() == [-math.inf, -math.inf]


def test_log1mexp():
    x = torch.tensor([-math.inf, -800.0, -40.0, -1.0, -math.log(2.0), -0.5, -1e-10, -1e-300, 0.0], dtype=F64)
    v = log1mexp(x)
    for xi, vi in zip(x.tolist(), v.tolist()):
        ref = float(mpmath.log(1 - mpmath.exp(xi))) if xi < 0 else -math.inf
        assert vi == ref or _rel_close(vi, ref, 1e-15), (xi, vi, ref)
    assert log1mexp(torch.tensor([-1e-3], dtype=torch.float32)).dtype == torch.float32


def test_khinchine_log_sf_log_radius_non_finite_and_float32():
    mix = LogNormalMixture(10, n_components=2, loc=[0.0, 3.0], scale=[1e-2] * 2, weights=[0.5, 0.5], spread=0.0)
    n64 = KhinchineNorm(10, mixing=mix).double()
    n32 = KhinchineNorm(10, mixing=LogNormalMixture(
        10, n_components=2, loc=[0.0, 3.0], scale=[1e-2] * 2, weights=[0.5, 0.5], spread=0.0
    )).float()
    s = torch.tensor([-math.inf, -2.0, -0.2, 0.0, 1.0, 3.0, 5.0, math.inf, math.nan], dtype=F64)
    with torch.no_grad():
        v64 = n64.log_sf_log_radius(s)
        v32 = n32.log_sf_log_radius(s)
    for v in (v64, v32):
        assert v.dtype == F64
        assert float(v[0]) == 0.0 and float(v[7]) == -math.inf and math.isnan(float(v[8]))
        assert bool((v[:8].diff() < 0).all())
    # the float32 module evaluates in float64 from its (float32-rounded) parameters
    torch.testing.assert_close(v32[1:7], v64[1:7], rtol=1e-6, atol=0.0)
    for i in range(1, 7):
        ref = _lognormal_khinchine_exact(float(s[i]), n64.mixing, 10)
        assert _rel_close(float(v64[i]), ref, 1e-11), (float(s[i]), float(v64[i]), ref)
