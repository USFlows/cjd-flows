import math

import pytest
import torch

from cjd_flows import Flow, RadialBase, StandardNormal
from cjd_flows.bijections.linear import GlobalScale, OrthogonalLinear
from cjd_flows.conformal import (
    ConformalRegion,
    conformal_index,
    conformal_pvalue,
    conformal_radius,
    empirical_coverage,
    latent_norm_score,
)
from cjd_flows.core import Identity
from cjd_flows.radial.geometry import log_unit_ball_volume
from cjd_flows.radial.levelsets import density_threshold_radius, udl_radius
from cjd_flows.radial.norms import GeneralizedGamma

D = 3


def _flow(p=2.0, scale=1.7, seed=0, monotone=False):
    g = torch.Generator().manual_seed(seed)
    rot = OrthogonalLinear((D,), init_std=0.0).double()
    with torch.no_grad():
        rot.skew_raw.copy_(0.5 * torch.randn(D, D, generator=g, dtype=torch.float64))
    gs = GlobalScale((D,), init=scale).double()
    norm = GeneralizedGamma(D, p, monotone=True) if monotone else None
    return Flow([rot, gs], RadialBase((D,), p=p, norm=norm).double()).double()


# ------------------------------------------------------------ index / radius
def test_index_marginal():
    assert conformal_index(99, 0.1) == 90
    assert conformal_index(9, 0.1) == 9
    assert conformal_index(8, 0.1) == 9  # k > n: no finite threshold
    assert conformal_index(1000, 0.05) == math.ceil(1001 * 0.95)


def test_radius_edge_cases():
    s = torch.tensor([3.0, 1.0, 2.0, 5.0, 4.0])
    assert float(conformal_radius(s, 0.5)) == 3.0  # k = ceil(6 * 0.5) = 3
    assert float(conformal_radius(s, 1 / 6 + 1e-3)) == 5.0  # k = n
    assert math.isinf(float(conformal_radius(s, 1 / 6 - 1e-3)))  # alpha < 1/(n+1)
    assert math.isinf(float(conformal_radius(s[:0], 0.5)))
    with pytest.raises(ValueError):
        conformal_index(10, 1.0)
    with pytest.raises(ValueError):
        conformal_index(10, 0.1, delta=0.0)


def test_pac_index_reference_values():
    assert conformal_index(1000, 0.05, delta=0.01) / 1000 == pytest.approx(0.966, abs=5e-4)
    assert conformal_index(10000, 0.05, delta=0.01) / 10000 == pytest.approx(0.9551, abs=5e-5)
    # too few points for a PAC guarantee: (1 - eps)^n > delta
    assert conformal_index(20, 0.05, delta=0.01) == 21
    # PAC index is more conservative than the marginal one
    assert conformal_index(500, 0.1, delta=0.05) > conformal_index(500, 0.1)


def test_pac_index_matches_direct_binomial_tail():
    n, eps, delta = 60, 0.1, 0.05
    k = conformal_index(n, eps, delta)

    def tail(kk):
        return sum(math.comb(n, j) * (1 - eps) ** j * eps ** (n - j) for j in range(kk, n + 1))

    assert tail(k) <= delta < tail(k - 1)


def test_pac_guarantee_over_calibration_draws():
    # Scores U(0,1): the coverage of threshold s_(k) is s_(k) itself (Beta(k, n+1-k)).
    g = torch.Generator().manual_seed(0)
    n, eps, delta, reps = 200, 0.1, 0.1, 4000
    s = torch.rand(reps, n, generator=g, dtype=torch.float64).sort(dim=1).values
    k_pac = conformal_index(n, eps, delta)
    k_marg = conformal_index(n, eps)
    viol_pac = (s[:, k_pac - 1] < 1 - eps).double().mean().item()
    viol_marg = (s[:, k_marg - 1] < 1 - eps).double().mean().item()
    assert viol_pac <= delta + 0.02
    assert viol_pac > delta - 0.05  # tight, not vacuous
    assert viol_marg > 0.3  # the marginal guarantee is not training-conditional


# ------------------------------------------------------------ p-values
def test_pvalue_formula_and_validity():
    cal = torch.tensor([1.0, 2.0, 2.0, 3.0])
    p = conformal_pvalue(cal, torch.tensor([0.5, 2.0, 10.0]))
    assert torch.allclose(p, torch.tensor([1.0, 4.0 / 5.0, 1.0 / 5.0], dtype=torch.float64))
    g = torch.Generator().manual_seed(1)
    reps, n = 2000, 50
    cal = torch.rand(reps, n, generator=g, dtype=torch.float64)
    test = torch.rand(reps, dtype=torch.float64, generator=g)
    pv = torch.stack([conformal_pvalue(cal[i], test[i]) for i in range(reps)])
    for a in (0.05, 0.2):
        assert (pv <= a).double().mean() <= a + 0.02


# ------------------------------------------------------------ coverage
@pytest.mark.parametrize("p", [1.0, 2.0, math.inf])
@pytest.mark.parametrize("alpha", [0.1, 0.3])
def test_coverage_exact_model(p, alpha):
    torch.manual_seed(0)
    flow = _flow(p)
    reps, n, n_test = 200, 49, 400
    y = flow.sample((reps * (n + n_test),)).reshape(reps, n + n_test, D)
    covs = []
    for i in range(reps):
        reg = ConformalRegion(flow, alpha=alpha).fit(y[i, :n])
        covs.append(empirical_coverage(reg, y[i, n:]))
    mean = sum(covs) / reps
    k = conformal_index(n, alpha)
    assert mean >= 1 - alpha - 0.015
    assert mean == pytest.approx(k / (n + 1), abs=0.02)  # and not wildly conservative


def test_coverage_misspecified_flow():
    # Identity flow with a Gaussian base on skewed, heavy-tailed data.
    torch.manual_seed(1)
    flow = Flow(Identity(), StandardNormal((D,))).double()
    reps, n, n_test, alpha = 200, 49, 400, 0.1
    y = torch.distributions.Exponential(torch.tensor(0.3, dtype=torch.float64)).sample((reps, n + n_test, D))
    covs = [
        empirical_coverage(ConformalRegion(flow, alpha=alpha).fit(y[i, :n]), y[i, n:]) for i in range(reps)
    ]
    assert sum(covs) / reps >= 1 - alpha - 0.015


def test_pac_coverage_with_flow():
    torch.manual_seed(2)
    flow = _flow(2.0)
    n, eps, delta, reps = 300, 0.1, 0.1, 150
    y_test = flow.sample((20000,))
    viol = 0
    for _ in range(reps):
        reg = ConformalRegion(flow, alpha=eps, delta=delta).fit(flow.sample((n,)))
        viol += empirical_coverage(reg, y_test) < 1 - eps
    assert viol / reps <= delta + 0.08


# ------------------------------------------------------------ geometry
def test_score_matches_base_norm():
    flow = _flow(1.0)
    y = flow.sample((50,))
    s = latent_norm_score(flow, y)
    assert torch.allclose(s, flow.base.norm_of(flow.transform(y)))
    s2 = latent_norm_score(flow, y, p=math.inf)
    assert torch.allclose(s2, flow.transform(y).abs().amax(-1))


@pytest.mark.parametrize("p", [1.0, 2.0, math.inf])
def test_log_volume_matches_monte_carlo(p):
    torch.manual_seed(3)
    flow = _flow(p, scale=1.7)
    reg = ConformalRegion(flow, alpha=0.2).fit(flow.sample((500,)))
    # importance sampling with a wide Gaussian proposal in data space
    sig = 6.0
    prop = torch.distributions.Normal(torch.zeros(D, dtype=torch.float64), sig)
    y = prop.sample((400000,))
    w = reg.contains(y).double() * torch.exp(-prop.log_prob(y).sum(-1))
    mc = math.log(w.mean().item())
    assert reg.log_volume().item() == pytest.approx(mc, abs=0.05)
    # closed form
    expected = log_unit_ball_volume(D, p) + D * math.log(reg.radius.item()) - flow.log_abs_det().item()
    assert reg.log_volume().item() == pytest.approx(expected)


def test_sample_is_uniform_in_region():
    torch.manual_seed(4)
    for p in (1.0, 2.0, math.inf):
        flow = _flow(p)
        reg = ConformalRegion(flow, alpha=0.2).fit(flow.sample((500,)))
        y = reg.sample(20000)
        assert reg.contains(y).all()
        # uniform in the latent ball <=> P(||z|| <= q/2) = 2^-d
        frac = (reg.score(y) <= reg.radius / 2).double().mean().item()
        assert frac == pytest.approx(2.0**-D, abs=0.01)


def test_agrees_with_model_based_radius_for_exact_model():
    torch.manual_seed(5)
    flow = _flow(2.0, monotone=True)
    alpha = 0.1
    reg = ConformalRegion(flow, alpha=alpha).fit(flow.sample((50000,)))
    r_model = udl_radius(flow.base, 1 - alpha)
    assert reg.radius.item() == pytest.approx(r_model.item(), rel=0.02)
    thr = flow.base.norm.log_profile(r_model)
    assert density_threshold_radius(flow.base, thr).item() == pytest.approx(r_model.item(), rel=1e-4)
    # the region is the model's HDR: contains(y) <=> log p(y) >= threshold + log|det|
    y = flow.sample((200,))
    in_hdr = flow.log_prob(y) >= thr + flow.log_abs_det()
    r = reg.radius
    assert (reg.contains(y) == (flow.base.norm_of(flow.transform(y)) <= r)).all()
    assert (in_hdr == (flow.base.norm_of(flow.transform(y)) <= density_threshold_radius(flow.base, thr))).all()


def test_small_calibration_set_gives_unbounded_region():
    flow = _flow(2.0)
    reg = ConformalRegion(flow, alpha=0.05).fit(flow.sample((10,)))
    assert math.isinf(reg.radius.item()) and math.isinf(reg.log_volume().item())
    assert reg.contains(flow.sample((5,)) * 100).all()
    with pytest.raises(ValueError):
        reg.sample(3)


def test_not_fitted():
    with pytest.raises(RuntimeError):
        ConformalRegion(_flow()).contains(torch.zeros(2, D, dtype=torch.float64))


# ------------------------------------------------------------ residual variant
def test_residual_variant():
    torch.manual_seed(6)
    flow = _flow(2.0)
    A = torch.tensor([[1.0, 0.5], [0.0, -1.0], [2.0, 0.0]], dtype=torch.float64)

    def predictor(x):
        return x @ A.T

    def draw(n):
        x = torch.randn(n, 2, dtype=torch.float64)
        return x, predictor(x) + flow.sample((n,))

    xc, yc = draw(999)
    reg = ConformalRegion(flow, alpha=0.1, predictor=predictor).fit(yc, x_cal=xc)
    xt, yt = draw(5000)
    assert empirical_coverage(reg, yt, x=xt) >= 0.9 - 0.02
    with pytest.raises(ValueError):
        reg.contains(yt)
    ys = reg.sample(100, x=xt[:100])
    assert reg.contains(ys, x=xt[:100]).all()
    # volume is unaffected by the shift
    plain = ConformalRegion(flow, alpha=0.1).fit(yc - predictor(xc))
    assert reg.log_volume().item() == pytest.approx(plain.log_volume().item())


# ------------------------------------------------------------ review fixes
def test_pvalue_does_not_narrow_test_scores():
    cal = torch.tensor([1, 2, 2, 3])  # integer calibration scores
    p = conformal_pvalue(cal, torch.tensor([2.5]))
    assert p.item() == pytest.approx(2.0 / 5.0)


def test_module_predictor_is_scored_in_eval_mode():
    torch.manual_seed(7)
    flow = _flow(2.0)
    predictor = torch.nn.Sequential(torch.nn.Linear(2, D), torch.nn.BatchNorm1d(D), torch.nn.Dropout(0.5)).double()
    predictor.train()
    with torch.no_grad():  # non-trivial running statistics
        predictor[1].running_mean.fill_(0.3)
        predictor[1].running_var.fill_(2.0)
    stats = predictor[1].running_mean.clone()
    x = torch.randn(64, 2, dtype=torch.float64)
    y = torch.randn(64, D, dtype=torch.float64)
    reg = ConformalRegion(flow, alpha=0.1, predictor=predictor).fit(y, x_cal=x)
    # the score of a point does not depend on the batch it is evaluated in
    full = reg.score(y, x=x)
    single = torch.cat([reg.score(y[i : i + 1], x=x[i : i + 1]) for i in range(8)])
    assert torch.allclose(full[:8], single)
    assert torch.equal(reg.score(y, x=x), full)  # no dropout randomness
    assert predictor.training  # mode restored
    assert torch.equal(predictor[1].running_mean, stats)  # running statistics untouched


def test_sample_runs_in_eval_mode():
    flow = _flow(2.0)
    reg = ConformalRegion(flow, alpha=0.1).fit(flow.sample((200,)))
    seen = []
    generate = flow.generate

    def recording_generate(z, context=None):
        seen.append(flow.training)
        return generate(z, context)

    flow.generate = recording_generate
    flow.train()
    reg.sample(10)
    assert seen == [False]
    assert flow.training


def test_frozen_submodule_mode_is_preserved():
    flow = _flow(2.0)
    predictor = torch.nn.Sequential(torch.nn.Linear(2, D), torch.nn.BatchNorm1d(D)).double()
    predictor.train()
    predictor[1].eval()  # deliberately frozen child
    x = torch.randn(20, 2, dtype=torch.float64)
    reg = ConformalRegion(flow, alpha=0.1, predictor=predictor).fit(torch.randn(20, D, dtype=torch.float64), x_cal=x)
    reg.sample(5, x=x[:5])
    assert predictor.training and predictor[0].training
    assert not predictor[1].training


def test_empty_input_gives_empty_scores():
    flow = _flow(2.0)
    empty = torch.empty(0, D, dtype=torch.float64)
    reg = ConformalRegion(flow, alpha=0.1).fit(empty)
    assert math.isinf(reg.radius.item())
    assert reg.score(empty).shape == (0,)
    assert reg.contains(empty).shape == (0,)


def test_batches_with_single_row_input_and_small_batch_size():
    torch.manual_seed(8)
    flow = _flow(2.0)
    calls = []

    def predictor(x):
        calls.append(x.shape[0])
        return x @ torch.ones(2, D, dtype=torch.float64)

    y = torch.randn(10, D, dtype=torch.float64)
    reg = ConformalRegion(flow, alpha=0.1, predictor=predictor)
    x1 = torch.randn(1, 2, dtype=torch.float64)  # one predictor input for all points
    batched = reg.score(y, x=x1, batch_size=3)
    assert torch.allclose(batched, reg.score(y, x=x1.expand(10, 2)))
    x = torch.randn(10, 2, dtype=torch.float64)
    calls.clear()
    reg.score(y, x=x, batch_size=4)
    assert max(calls) <= 4  # the predictor is batched as well


def test_marginal_index_is_exact_at_quantile_boundaries():
    assert conformal_index(1, 0.5 - 1e-12) == 2  # just below the boundary: rank must not drop
    assert conformal_index(1, 0.5) == 1
    assert conformal_index(999, 0.1) == 900  # (n+1)(1-alpha) = 900 up to float noise
    assert conformal_index(99, 0.05) == 95


def test_multi_centre_and_unknown_bases_need_explicit_centre():
    from cjd_flows.core import BaseDistribution
    from cjd_flows.radial.base import RadialMixture

    locs = torch.tensor([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float64)
    mix = Flow(Identity(), RadialMixture((D,), n_components=2, locs=locs, p=2.0).double()).double()
    y = torch.randn(50, D, dtype=torch.float64)
    with pytest.raises(ValueError, match="several centres"):
        ConformalRegion(mix, alpha=0.1).fit(y)
    ConformalRegion(mix, alpha=0.1, center=torch.zeros(D)).fit(y)  # explicit centre is allowed

    class Custom(BaseDistribution):
        def __init__(self):
            super().__init__()
            self.event_shape = (D,)

    flow = Flow(Identity(), StandardNormal((D,)).double()).double()
    flow.base = Custom()
    with pytest.raises(ValueError, match="norm exponent"):
        ConformalRegion(flow, alpha=0.1)
    with pytest.raises(ValueError, match="centre"):
        ConformalRegion(flow, alpha=0.1, p=2.0).fit(y)
    # StandardNormal keeps the default: centre 0, p = 2
    std = Flow(Identity(), StandardNormal((D,)).double()).double()
    assert torch.allclose(ConformalRegion(std, alpha=0.1).score(y), y.norm(dim=1))
