"""Tests for latent calibration and radial latent recalibration (``radial/recalibration.py``)."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from cjd_flows.bijections import GlobalScale
from cjd_flows.conformal import conformal_radius
from cjd_flows.core import Bijection, Flow, Identity, StandardNormal
from cjd_flows.radial import (
    RadialBase,
    RadialMixture,
    TabulatedNorm,
    fit_latent_recalibration,
    hdr_pvalue,
    latent_ece,
    latent_norms,
    latent_pit,
    recalibrate_flow,
    recalibration_report,
    udl_radius,
)
from cjd_flows.testing import check_flow_normalization


def _gauss_flow(d, scale=1.0, dtype=torch.float64):
    """Identity flow with a standard normal radial base; data ``scale * N(0, I)`` is misfit for scale != 1."""
    return Flow(Identity(), RadialBase.gaussian((d,))).to(dtype)


def _data(n, d, scale, seed, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    return (scale * torch.randn(n, d, generator=g, dtype=torch.float64)).to(dtype)


# ----------------------------------------------------------------------------- L-ECE
def test_latent_ece_exact_values():
    assert latent_ece(torch.tensor([0.5])) == pytest.approx(0.25)
    assert latent_ece(torch.zeros(5)) == pytest.approx(0.5)
    assert latent_ece(torch.ones(5)) == pytest.approx(0.5)
    n = 1000
    mid = (torch.arange(n) + 0.5) / n  # evenly spread: error 1/(4n)
    assert latent_ece(mid) == pytest.approx(1 / (4 * n), rel=1e-6)
    with pytest.raises(ValueError):
        latent_ece(torch.tensor([1.5]))
    with pytest.raises(ValueError):
        latent_ece(torch.empty(0))


def test_latent_ece_matches_numerical_integral():
    u = torch.rand(50, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    a = torch.linspace(0, 1, 200_001, dtype=torch.float64)
    f = (u[None, :] <= a[:, None]).double().mean(1)
    ref = torch.trapezoid((f - a).abs(), a)
    assert latent_ece(u) == pytest.approx(float(ref), abs=1e-4)


# ------------------------------------------------------------------- PIT / calibration
def test_pit_uniform_for_exact_model():
    flow = _gauss_flow(3)
    pit = latent_pit(flow, _data(4000, 3, 1.0, 0), batch_size=700)
    assert pit.dtype == torch.float64
    assert latent_ece(pit) < 0.01
    assert flow.training  # state restored


def test_pit_standard_normal_base_matches_radial_base():
    x = _data(300, 3, 1.0, 1)
    a = latent_pit(Flow(Identity(), StandardNormal((3,))).double(), x)
    b = latent_pit(_gauss_flow(3), x)
    assert torch.allclose(a, b, atol=1e-9)


def test_recalibration_fixes_scale_misfit_heldout():
    flow = _gauss_flow(3)
    cal, test = _data(4000, 3, 1.5, 2), _data(4000, 3, 1.5, 3)
    new = recalibrate_flow(flow, cal)
    rep = recalibration_report(flow, new, test)
    assert rep.ece_before > 0.15 and rep.ks_before > 0.3
    assert rep.ece_after < 0.01 and rep.ks_after < 0.03
    assert rep.nll_after < rep.nll_before
    assert rep.n == 4000
    assert recalibrate_flow(flow, cal).base.loc.dtype == torch.float64


def test_recalibration_improves_ks_of_norm_law():
    def ks2(a, b):  # two-sample KS statistic (as RadialFlowEvaluator.ks_norm_statistic)
        grid = torch.sort(torch.cat([a, b])).values
        fa = torch.searchsorted(torch.sort(a).values, grid, right=True) / a.numel()
        fb = torch.searchsorted(torch.sort(b).values, grid, right=True) / b.numel()
        return float((fa - fb).abs().max())

    flow = _gauss_flow(3)
    cal, test = _data(3000, 3, 0.7, 4), _data(3000, 3, 0.7, 5)
    new = recalibrate_flow(flow, cal)
    torch.manual_seed(0)
    before = ks2(latent_norms(flow, test), flow.base.norm.sample((5000,)))
    after = ks2(latent_norms(new, test), new.base.norm.sample((5000,)))
    assert after < before / 3


def test_recalibration_does_not_touch_bijection():
    flow = Flow(GlobalScale((2,), init=0.8), RadialBase.gaussian((2,))).double()
    before = flow.log_abs_det().clone()
    state = {k: v.clone() for k, v in flow.state_dict().items()}
    new = recalibrate_flow(flow, _data(500, 2, 1.7, 6))
    assert new.bijection is flow.bijection
    assert torch.equal(new.log_abs_det(), before) and new.log_abs_det().dtype == torch.float64
    for k, v in flow.state_dict().items():
        assert torch.equal(v, state[k])
    assert isinstance(flow.base.norm, type(RadialBase.gaussian((2,)).norm))  # original base unchanged


def test_recalibrated_flow_is_normalized():
    flow = _gauss_flow(2)
    new = recalibrate_flow(flow, _data(3000, 2, 1.5, 7))
    torch.manual_seed(0)
    assert check_flow_normalization(new, n=400_000, radius=10.0) == pytest.approx(1.0, abs=0.05)
    r = torch.linspace(1e-4, 40, 400_001, dtype=torch.float64)
    mass = torch.trapezoid(new.base.norm.log_prob(r).exp(), r)
    assert float(mass) == pytest.approx(1.0, abs=1e-3)


def test_equivalence_with_conformal_balls():
    """Eqs. 17, 18: alpha-level latent balls of the (smoothed) empirical map ~ conformal balls."""
    flow = _gauss_flow(4)
    cal = _data(3000, 4, 1.4, 8)
    norms = latent_norms(flow, cal)
    new = recalibrate_flow(flow, cal)
    for alpha in (0.1, 0.5):
        ball = float(new.base.norm.icdf(torch.tensor(1 - alpha, dtype=torch.float64)))
        conf = float(conformal_radius(norms, alpha))
        assert ball == pytest.approx(conf, rel=0.02)
    # the ball has (marginally) the right coverage on held-out data
    test_norms = latent_norms(flow, _data(6000, 4, 1.4, 9))
    ball = float(new.base.norm.icdf(torch.tensor(0.9, dtype=torch.float64)))
    assert float((test_norms <= ball).double().mean()) == pytest.approx(0.9, abs=0.02)


# ------------------------------------------------------------------------ monotone option
def test_projection_gives_strictly_decreasing_profile():
    flow = _gauss_flow(3)
    new = recalibrate_flow(flow, _data(4000, 3, 1.0, 10), project=True)
    norm = new.base.norm
    assert new.base.is_monotone() and norm.profile_is_monotone()
    assert norm.projection_error < 0.03
    r = torch.linspace(0.05, 6.0, 4000, dtype=torch.float64)
    assert bool((norm.log_profile(r)[1:] < norm.log_profile(r)[:-1]).all())
    ball = udl_radius(new.base, 0.9)  # no monotonicity error
    assert float(ball) == pytest.approx(float(norm.icdf(torch.tensor(0.9, dtype=torch.float64))))
    x = _data(50, 3, 1.0, 11)
    z = new.transform(x)
    assert torch.allclose(hdr_pvalue(new.base, z), norm.cdf(new.base.norm_of(z)))
    # the density rank is the rank of the latent norm
    lp = new.log_prob(x)
    assert torch.equal(torch.argsort(-lp), torch.argsort(latent_norms(new, x)))
    rep = recalibration_report(flow, new, _data(4000, 3, 1.0, 12))
    assert rep.ece_after < 0.02


def test_unprojected_shell_law_is_not_monotone():
    new = recalibrate_flow(_gauss_flow(5), _data(3000, 5, 1.0, 13))
    assert not new.base.is_monotone()
    with pytest.raises(ValueError):
        udl_radius(new.base, 0.9)
    p = hdr_pvalue(new.base, new.transform(_data(20, 5, 1.0, 14)))  # general path works
    assert bool(((p >= 0) & (p <= 1)).all())


# ------------------------------------------------------------------------ TabulatedNorm
def test_tabulated_norm_high_dimension_knots_do_not_collapse():
    d = 500
    norm = TabulatedNorm(d, 2.0, knots=torch.tensor([1.0, 2.0, 10.0]), cdf=torch.tensor([0.0, 0.5, 1.0]))
    assert float(norm.cdf(torch.tensor(0.1))) == 0.0
    assert float(norm.cdf(torch.tensor(1.0))) == 0.0
    assert float(norm.cdf(torch.tensor(2.0))) == pytest.approx(0.5)
    assert float(norm.cdf(torch.tensor(10.0))) == pytest.approx(1.0)
    r = float(norm.icdf(torch.tensor(0.25, dtype=torch.float64)))
    assert 1.9 < r <= 2.0  # uniform in volume: almost all mass of (1, 2] sits near 2
    r = float(norm.icdf(torch.tensor(0.75, dtype=torch.float64)))
    assert 9.9 < r <= 10.0
    q = torch.linspace(0.01, 0.99, 50, dtype=torch.float64)
    assert torch.allclose(norm.cdf(norm.icdf(q)), q, atol=1e-9)
    assert bool(torch.isfinite(norm.log_prob(norm.sample((100,)))).all())
    assert not norm.profile_is_monotone()  # no mass in (0, 1]


@pytest.mark.parametrize("d", [1, 2, 7, 300])
@pytest.mark.parametrize("tilt,tail", [(0.0, 0.0), (0.05, 0.3)])
def test_tabulated_norm_is_a_consistent_law(d, tilt, tail):
    knots = torch.tensor([0.5, 1.0, 1.1, 3.0], dtype=torch.float64)
    masses = torch.tensor([0.1, 0.4, 0.0, 0.5], dtype=torch.float64)
    norm = TabulatedNorm(d, 2.0, knots, masses=masses, tilt=tilt, tail_scale=tail)
    q = torch.linspace(0.001, 0.999, 200, dtype=torch.float64)
    r = norm.icdf(q)
    assert bool((r[1:] >= r[:-1]).all())
    assert torch.allclose(norm.cdf(r), q, atol=1e-9)
    # density integrates to the CDF increments (log-radius quadrature)
    lo, hi = norm.log_radius_bounds()
    s = torch.linspace(lo - 1.0, hi + 1.0, 400_001, dtype=torch.float64)
    mass = torch.trapezoid(norm.log_prob_log_radius(s).exp(), s)
    assert float(mass) == pytest.approx(1.0, abs=2e-3)
    # sampling follows the CDF
    g = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    smp = norm.sample((20000,))
    assert float((smp <= norm.icdf(torch.tensor(0.5, dtype=torch.float64))).double().mean()) == pytest.approx(0.5, abs=0.02)
    del g
    if tail > 0:
        assert bool(torch.isfinite(norm.log_prob(torch.tensor([5.0, 8.0], dtype=torch.float64))).all())
    else:
        assert float(norm.log_prob(torch.tensor(5.0, dtype=torch.float64))) == -math.inf


def test_uniform_disk_density_rank_mass_is_one():
    """A plateau must not take the CDF shortcut of ``hdr_pvalue`` (density-rank mass of a tie is 1)."""
    disk = TabulatedNorm(2, 2.0, knots=torch.tensor([1.0]), cdf=torch.tensor([1.0]))
    assert not disk.profile_is_monotone()
    assert float(disk.cdf(torch.tensor(0.5))) == pytest.approx(0.25)
    p = hdr_pvalue(disk, torch.tensor([0.25, 0.5, 0.9], dtype=torch.float64))
    assert torch.allclose(p, torch.ones_like(p), atol=1e-3)
    # the tie-broken (strictly decreasing) variant reports monotone and ranks by radius
    tilted = TabulatedNorm(2, 2.0, knots=torch.tensor([1.0]), cdf=torch.tensor([1.0]), tilt=1e-3)
    assert tilted.profile_is_monotone()
    p = hdr_pvalue(tilted, torch.tensor([0.5], dtype=torch.float64))
    assert float(p) == pytest.approx(0.25, abs=1e-2)


def test_tabulated_norm_validation():
    k = torch.tensor([1.0, 2.0])
    for kwargs in [
        dict(knots=torch.tensor([2.0, 1.0]), cdf=torch.tensor([0.5, 1.0])),  # not increasing
        dict(knots=torch.tensor([0.0, 1.0]), cdf=torch.tensor([0.5, 1.0])),  # non-positive
        dict(knots=torch.tensor([[1.0, 2.0]]), cdf=torch.tensor([0.5, 1.0])),  # shape
        dict(knots=k, cdf=torch.tensor([0.5, 0.9])),  # does not reach 1
        dict(knots=k, cdf=torch.tensor([0.7, 0.5])),  # decreasing
        dict(knots=k, cdf=torch.tensor([0.5, 1.0]), masses=torch.tensor([0.5, 0.5])),  # both
        dict(knots=k, masses=torch.tensor([0.5, -0.5])),
        dict(knots=k, cdf=torch.tensor([0.5, 1.0]), tilt=2.0),  # tilt >= d
        dict(knots=k, cdf=torch.tensor([0.5, 1.0]), tail_scale=-1.0),
    ]:
        with pytest.raises(ValueError):
            TabulatedNorm(2, 2.0, **kwargs)
    with pytest.raises(ValueError):
        TabulatedNorm.from_radii(torch.tensor([1.0, -1.0]), 2)
    with pytest.raises(ValueError):
        TabulatedNorm.from_radii(torch.tensor([1.0, float("nan")]), 2)
    with pytest.raises(ValueError):
        TabulatedNorm.from_radii(torch.ones(5), 2)  # identical radii need a bandwidth
    assert TabulatedNorm.from_radii(torch.ones(5), 2, bandwidth=0.05).cdf(torch.tensor(1.0)).item() == pytest.approx(0.5, abs=0.05)


def test_tabulated_norm_dtype_float32_roundtrip():
    norm = TabulatedNorm.from_radii(torch.rand(500).add(0.5), 3).to(torch.float32)
    r = norm.sample((10,))
    assert r.dtype == torch.float32 and norm.cdf(r).dtype == torch.float32 and norm.log_prob(r).dtype == torch.float32


# --------------------------------------------------------------------------- conditional
class _CondShift(Bijection):
    """``z = x - W c``: constant determinant (1), context dependent map."""

    volume_preserving = True

    def __init__(self, d, c):
        super().__init__()
        self.w = nn.Parameter(torch.randn(c, d, generator=torch.Generator().manual_seed(0)))

    def forward(self, x, context=None):
        return x - context.to(x.dtype) @ self.w.to(x.dtype)

    def inverse(self, z, context=None):
        return z + context.to(z.dtype) @ self.w.to(z.dtype)


def _cond_data(n, scale, seed):
    g = torch.Generator().manual_seed(seed)
    c = torch.randn(n, 2, generator=g, dtype=torch.float64)
    w = torch.randn(2, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    return c @ w + scale * torch.randn(n, 3, generator=g, dtype=torch.float64), c


def test_conditional_flow_recalibration_and_shared_context():
    flow = Flow(_CondShift(3, 2), RadialBase.gaussian((3,)), context_dim=2).double()
    x, c = _cond_data(3000, 1.6, 20)
    xt, ct = _cond_data(3000, 1.6, 21)
    new = recalibrate_flow(flow, x, c)
    rep = recalibration_report(flow, new, xt, ct)
    assert rep.ece_after < rep.ece_before / 5 and rep.ece_after < 0.02
    assert new.context_dim == 2
    # one radial map for every context: the base does not depend on the context
    z0 = new.transform(xt[:5], ct[:5])
    assert torch.allclose(new.base.log_prob(z0), new.log_prob(xt[:5], ct[:5]) - new.log_abs_det())
    # a shared context, n > batch_size (every batch must see the context)
    shared = torch.tensor([0.3, -0.2], dtype=torch.float64)
    ref = latent_norms(flow, xt[:50], shared.expand(50, 2), batch_size=7)
    for ctx in (shared, shared[None]):
        assert torch.allclose(latent_norms(flow, xt[:50], ctx, batch_size=7), ref)
    assert torch.allclose(latent_norms(flow, xt[:50], shared, batch_size=1000), ref)
    rep = recalibration_report(flow, new, xt[:50], shared, batch_size=7)
    assert rep.n == 50
    with pytest.raises(ValueError):
        latent_norms(flow, xt[:50], ct[:10])
    with pytest.raises(ValueError):
        latent_norms(flow, xt[:50], torch.zeros(50, 3))


# --------------------------------------------------------------------- robustness / dtype
def test_float64_centre_is_exact_and_float64_end_to_end():
    loc = torch.tensor([1e8 + 0.123456789, -3e7 + 1e-5, 0.5], dtype=torch.float64)
    base = RadialBase((3,), 2.0, loc=loc)
    base = base.to(torch.float64)
    base.loc.copy_(loc)  # RadialBase.__init__ converts through float32: restore the exact centre
    flow = Flow(Identity(), base)
    x = loc + _data(500, 3, 1.5, 30)
    new = recalibrate_flow(flow, x)
    assert new.base.loc.dtype == torch.float64 and torch.equal(new.base.loc, loc)
    assert new.base.norm.cdf(torch.tensor(1.0)).dtype == torch.float64
    assert latent_norms(new, x).dtype == torch.float64
    assert latent_pit(new, x).dtype == torch.float64
    assert not new.base.loc.requires_grad


def test_float32_flow_stays_float32():
    flow = Flow(Identity(), RadialBase.gaussian((3,)))
    new = recalibrate_flow(flow, _data(500, 3, 1.3, 31, torch.float32))
    assert new.base.loc.dtype == torch.float32 and new.base.norm._dtype == torch.float32
    assert new.log_prob(_data(5, 3, 1.0, 32, torch.float32)).dtype == torch.float32


def test_training_mode_is_preserved_and_inputs_validated():
    flow = _gauss_flow(3)
    flow.eval()
    assert not recalibrate_flow(flow, _data(100, 3, 1.0, 33)).training
    flow.train()
    assert recalibrate_flow(flow, _data(100, 3, 1.0, 33)).training and flow.training
    with pytest.raises(ValueError):
        latent_norms(flow, torch.zeros(10, 4))
    with pytest.raises(ValueError):
        latent_norms(flow, torch.zeros(0, 3))
    with pytest.raises(ValueError):
        latent_norms(flow, _data(10, 3, 1.0, 0), batch_size=0)
    with pytest.raises(TypeError):
        latent_norms(Flow(Identity(), RadialMixture((3,), 2)), _data(10, 3, 1.0, 0))
    with pytest.raises(TypeError):
        fit_latent_recalibration(nn.Linear(2, 2), torch.zeros(3, 2))
    bad = _data(10, 3, 1.0, 0)
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError):
        fit_latent_recalibration(flow, bad)


# --------------------------------------------------------------------- review round 2
def test_projection_keeps_positive_upper_tail_mass():
    # Differencing cumulative sums near 1 erased the last segment masses, so the
    # projected law lost its Gaussian tail and had an infinite NLL above it.
    radii = torch.ones(200, dtype=torch.float64)
    norm = TabulatedNorm.from_radii(radii, 3, bandwidth=0.05, n_knots=2048, project=True)
    assert float(norm.masses[-1]) > 0 and norm._tau > 0
    r_hi = torch.tensor([math.exp(float(norm.log_knots[-1]) + 0.1)], dtype=torch.float64)
    assert torch.isfinite(norm.log_prob(r_hi)).all()


def test_float32_module_keeps_float64_tables():
    # float32 tables merged neighbouring log knots and broke the CDF.
    radii = torch.tensor([100.0, 100.0 + 1e-5], dtype=torch.float64).repeat(500)
    n64 = TabulatedNorm.from_radii(radii, 3)
    n32 = TabulatedNorm.from_radii(radii, 3).to(torch.float32)
    assert n32.log_knots.dtype == torch.float64
    assert bool((n32.log_knots[1:] > n32.log_knots[:-1]).all())
    r = torch.tensor([100.0, 100.0 + 1e-5], dtype=torch.float32)
    c32 = n32.cdf(r)
    assert c32.dtype == torch.float32
    assert torch.allclose(c32.double(), n64.cdf(r.double()), atol=1e-6)
    assert float(c32[1]) > 0.5


def test_cdf_is_zero_at_non_positive_radii():
    norm = TabulatedNorm(1, knots=torch.tensor([1.0]), masses=torch.tensor([1.0]), tilt=0.99).to(torch.float32)
    out = norm.cdf(torch.tensor([0.0, -1.0, 1e-30]))
    assert float(out[0]) == 0.0 and float(out[1]) == 0.0
    assert float(out[2]) >= 0.0


def test_diagnostics_and_wrapper_keep_mixed_training_modes():
    flow = _gauss_flow(3)
    flow.train()
    flow.bijection.eval()  # deliberately mixed modes
    x = _data(100, 3, 1.0, 40)
    latent_norms(flow, x, batch_size=7)
    latent_pit(flow, x)
    assert flow.training and not flow.bijection.training
    new = recalibrate_flow(flow, x)
    assert new.training and not flow.bijection.training and not new.bijection.training


def test_batches_are_moved_one_at_a_time():
    # The input stays where it is; each batch is converted to the flow's dtype.
    flow = _gauss_flow(3)
    x = _data(50, 3, 1.0, 41, torch.float32)
    norms = latent_norms(flow, x, batch_size=7)
    assert norms.dtype == torch.float64 and x.dtype == torch.float32
    assert torch.allclose(norms, latent_norms(flow, x.double(), batch_size=1000))


# --------------------------------------------------------------------- review round 3
def test_load_state_dict_refreshes_derived_values():
    # Loading replaced the tables but kept the destination's tail mass, strictness and bounds.
    src = TabulatedNorm(
        3, knots=torch.tensor([0.5, 1.0, 2.0]), masses=torch.tensor([0.2, 0.5, 0.3]), tilt=0.1, tail_scale=0.3
    )
    dst = TabulatedNorm(3, knots=torch.tensor([0.4, 0.9, 1.5]), masses=torch.tensor([0.6, 0.3, 0.1]))
    dst.load_state_dict(src.state_dict())
    r = torch.tensor([0.3, 0.7, 1.5, 2.5, 4.0], dtype=torch.float64)
    for f in ("cdf", "log_prob", "log_profile"):
        assert torch.allclose(getattr(dst, f)(r), getattr(src, f)(r)), f
    assert dst.tilt == src.tilt and dst.tail_scale == src.tail_scale
    assert dst.profile_is_monotone() == src.profile_is_monotone()
    assert dst.log_radius_bounds() == src.log_radius_bounds()
    assert dst.n_knots == 3


def test_recalibrated_flow_survives_save_and_load(tmp_path):
    from cjd_flows import io

    flow = _gauss_flow(3)
    new = recalibrate_flow(flow, _data(400, 3, 1.4, 50))
    other = recalibrate_flow(flow, _data(400, 3, 0.7, 51))  # same shapes, different law
    path = tmp_path / "rec.pt"
    io.save(new, path)
    loaded = io.load(path, model=other)
    x = _data(20, 3, 1.0, 52)
    assert torch.allclose(loaded.log_prob(x), new.log_prob(x))


def test_float32_radius_is_located_in_float64():
    # A float32 log of the radius could land beyond the last knot (infinite NLL).
    norm = TabulatedNorm(
        3, knots=torch.tensor([99.99999, 100.000001], dtype=torch.float64), masses=torch.tensor([0.0, 1.0])
    ).to(torch.float32)
    r = torch.tensor([100.0], dtype=torch.float32)
    assert torch.isfinite(norm.log_prob(r)).all() and torch.isfinite(norm.log_profile(r)).all()
    assert norm.log_prob(r).dtype == torch.float32
