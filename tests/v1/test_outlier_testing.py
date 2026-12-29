"""Conformal outlier testing with FDR control (Bates et al., Annals of Statistics 2023)."""

import math
from fractions import Fraction

import pytest
import torch

from cjd_flows import Flow, RadialBase, StandardNormal
from cjd_flows.bijections.coupling import MaskedAdditiveCoupling
from cjd_flows.bijections.linear import GlobalScale, OrthogonalLinear
from cjd_flows.conditioners import MLP
from cjd_flows.conformal import (
    bh_reject,
    ccv_sequence,
    conformal_outlier_test,
    conformal_pvalue,
    conformal_pvalue_ccv,
    latent_norm_score,
)
from cjd_flows.core import Identity
from cjd_flows.radial.levelsets import udl_radius
from cjd_flows.radial.norms import GeneralizedGamma
from cjd_flows.scores import fdr_power

D = 3


def _flow(p=2.0, scale=1.7, seed=0, monotone=False, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    rot = OrthogonalLinear((D,), init_std=0.0).double()
    with torch.no_grad():
        rot.skew_raw.copy_(0.5 * torch.randn(D, D, generator=g, dtype=torch.float64))
    gs = GlobalScale((D,), init=scale).double()
    norm = GeneralizedGamma(D, p, monotone=True) if monotone else None
    return Flow([rot, gs], RadialBase((D,), p=p, norm=norm).double()).to(dtype)


def _bh_reference(p, alpha, lam=None):
    """Independent step-up BH in plain Python, in exact rational arithmetic.

    ``p`` may hold floats (taken at their exact value) or ``Fraction`` objects.
    """
    p = [v if isinstance(v, Fraction) else Fraction(float(v)) for v in p]
    m = len(p)
    level = Fraction(alpha)
    if lam is not None:
        lam = lam if isinstance(lam, Fraction) else Fraction(lam)
        level = level / ((1 + sum(v > lam for v in p)) / (m * (1 - lam)))
    order = sorted(range(m), key=lambda i: p[i])
    k = 0
    for rank, i in enumerate(order, start=1):
        if p[i] <= rank * level / m:
            k = rank
    rejected = set(order[:k])
    return [i in rejected for i in range(m)]


# ------------------------------------------------------------ BH
@pytest.mark.parametrize("lam", [None, 0.5])
def test_bh_matches_reference_implementation(lam):
    g = torch.Generator().manual_seed(0)
    for rep in range(200):
        m = int(torch.randint(1, 40, (1,), generator=g))
        p = torch.rand(m, generator=g, dtype=torch.float64) ** 3
        if rep % 3 == 0:  # ties on a conformal-style grid
            p = torch.ceil(p * 11) / 11
        alpha = 0.05 + 0.4 * float(torch.rand(1, generator=g))
        assert bh_reject(p, alpha, lam).tolist() == _bh_reference(p.tolist(), alpha, lam)


def test_bh_hand_computed_and_shapes():
    p = torch.tensor([0.01, 0.04, 0.03, 0.5, 0.02])  # thresholds 0.02, 0.04, 0.06, 0.08, 0.1
    assert bh_reject(p, 0.1).tolist() == [True, True, True, False, True]
    assert bh_reject(p.reshape(5, 1), 0.1).shape == (5, 1)
    assert bh_reject(torch.empty(0), 0.1).shape == (0,)
    assert bh_reject(torch.tensor([0.05]), 0.1).tolist() == [True]  # m = 1
    assert bh_reject(torch.tensor([0.2]), 0.1).tolist() == [False]
    # step-up: p_(1) > alpha/m but p_(2) <= 2 alpha/m rejects both
    assert bh_reject(torch.tensor([0.06, 0.09], dtype=torch.float64), 0.1).tolist() == [True, True]


@pytest.mark.parametrize("m", [19, 38, 76, 81, 95])
def test_bh_rejects_pvalues_exactly_on_the_threshold(m):
    # regression (review of #141): k * (alpha / m) rounded one ulp below alpha,
    # so p-values equal to alpha were not rejected
    for alpha in (0.1, 0.05, 0.2, 0.01):
        assert bh_reject(torch.full((m,), alpha, dtype=torch.float64), alpha).all()


def test_bh_does_not_reject_just_above_the_threshold():
    # the other rounding direction: k * (alpha / m) one ulp above alpha
    for alpha in (0.15, 0.3, 0.1):
        above = math.nextafter(alpha, math.inf)
        for m in range(1, 120):
            assert not bh_reject(torch.full((m,), above, dtype=torch.float64), alpha).any()


def test_bh_exact_when_the_step_underflows():
    # regression (review of #141): float(alpha / m) underflowed to 0, so the float
    # comparison p <= 0 lost the second rejection although exact BH rejects both
    tiny = 5e-324
    assert bh_reject(torch.tensor([0.0, tiny], dtype=torch.float64), tiny).tolist() == [True, True]
    gen = torch.Generator().manual_seed(3)
    for alpha in (tiny, 3 * tiny, 1e-310, 2.2250738585072014e-308, 1e-300):
        for m in (1, 2, 5, 17):
            # p-values on and around the (subnormal) thresholds k * alpha / m
            k = torch.randint(0, 2 * m, (m,), generator=gen).double()
            p = (k * alpha / m).clamp(0.0, 1.0)
            p = torch.where(torch.rand(m, generator=gen) < 0.3, torch.nextafter(p, torch.ones_like(p)), p)
            assert bh_reject(p, alpha).tolist() == _bh_reference(p.tolist(), alpha), (alpha, m)


def test_bh_exact_branch_far_above_a_subnormal_step():
    # regression (internal review of #141): p < 1e-290 always takes the exact branch;
    # with a subnormal alpha, ceil(p / (alpha / m)) exceeded int64 and torch raised
    tiny = 5e-324
    cases = [
        ([1e-295], tiny),
        ([1e-291], 1e-310),
        ([1e-291], 1e-300),
        ([0.0, 1e-295, 1e-291, 0.5], tiny),
        ([0.0, tiny, 1e-300, 1e-292], 1e-310),
        ([1e-300] * 7 + [tiny], 2.2250738585072014e-308),
    ]
    for p, alpha in cases:
        for lam in (None, 0.5):
            pt = torch.tensor(p, dtype=torch.float64)
            assert bh_reject(pt, alpha, lam).tolist() == _bh_reference(p, alpha, lam), (p, alpha, lam)
    # float32 input with a subnormal alpha (only 0.0 is below the exact band)
    pt = torch.tensor([0.0, 1e-40, 1e-30], dtype=torch.float32)
    assert bh_reject(pt, tiny).tolist() == _bh_reference(pt.double().tolist(), tiny)


def test_bh_exact_on_grid_ties_matches_rational_reference():
    for alpha in (0.01, 0.05, 0.1, 0.15, 0.2, 0.3):
        for n in range(5, 120, 7):
            for m in (1, 3, 19, 40, 76):
                j = max(1, round(alpha * (n + 1)))
                for lam in (None, Fraction(n // 2 + 1, n + 1)):
                    # a tie group at j / (n + 1) plus a spread of other grid values
                    js = [j] * (m // 2 + 1) + [1 + (7 * i) % (n + 1) for i in range(m // 2)]
                    p = torch.tensor([v / (n + 1.0) for v in js], dtype=torch.float64)
                    lam_f = None if lam is None else float(lam)
                    assert bh_reject(p, alpha, lam_f).tolist() == _bh_reference(p.tolist(), alpha, lam_f)


def test_outlier_test_rejects_grid_ties_at_alpha():
    # review of #141: every p-value is exactly 29/290 = 0.1 = alpha; BH must reject all 76
    flow = Flow(Identity(), StandardNormal((1,))).double()
    x_cal = torch.arange(1.0, 290.0, dtype=torch.float64).reshape(-1, 1)
    x_test = torch.full((76, 1), 261.5, dtype=torch.float64)
    res = conformal_outlier_test(flow, x_cal, x_test, alpha=0.1)
    assert res.n_rejected == 76 and res.reject.all()
    assert torch.equal(res.reject, res.scores > res.radius)
    assert torch.equal(res.reject, res.pvalues <= res.threshold)


@pytest.mark.parametrize("storey", [False, True])
def test_outlier_test_matches_exact_reference_on_grid_ties(storey):
    # conformal_outlier_test decides BH on the exact marginal p-values j / (n + 1)
    flow = Flow(Identity(), StandardNormal((1,))).double()
    for alpha in (0.05, 0.1, 0.15, 0.2, 0.3):
        for n in range(9, 90, 4):
            x_cal = torch.arange(1.0, n + 1.0, dtype=torch.float64).reshape(-1, 1)
            for m in (19, 20, 38):
                j0 = max(1, round(alpha * (n + 1)))
                js = [j0] * (m - m // 3) + [1 + (5 * i) % (n + 1) for i in range(m // 3)]
                # test point with #{cal >= x} = j - 1
                x_test = torch.tensor([[n - (jj - 1) + 0.5] for jj in js], dtype=torch.float64)
                lam = Fraction(n // 2, n + 1) if storey else None
                res = conformal_outlier_test(
                    flow, x_cal, x_test, alpha=alpha, storey_lambda=None if lam is None else float(lam)
                )
                ref = _bh_reference([Fraction(jj, n + 1) for jj in js], alpha, lam)
                assert res.reject.tolist() == ref, (alpha, n, m)
                assert torch.equal(res.reject, res.scores > res.radius)
                assert torch.equal(res.reject, res.pvalues <= res.threshold)
                assert res.n_rejected == sum(ref)


def test_nan_scores_raise():
    # review of #141: NaN was ranked above every score, giving silently wrong p-values
    cal = torch.linspace(0.0, 1.0, 99)
    with pytest.raises(ValueError, match="test scores"):
        conformal_pvalue(cal, torch.tensor([math.nan, 50.0]))
    with pytest.raises(ValueError, match="calibration"):
        conformal_pvalue_ccv(torch.tensor([1.0, 2.0, 3.0, math.nan]), torch.tensor([10.0]), 0.2)
    flow = Flow(Identity(), StandardNormal((1,))).double()
    x_cal = cal.double().reshape(-1, 1)
    with pytest.raises(ValueError, match="test scores"):
        conformal_outlier_test(flow, x_cal, torch.tensor([[math.nan], [50.0]], dtype=torch.float64), alpha=0.1)
    with pytest.raises(ValueError, match="calibration"):
        conformal_outlier_test(flow, torch.cat([x_cal, x_cal[:1] * math.nan]), x_cal[:3], alpha=0.1)


def test_infinite_scores_are_ranked_largest():
    flow = Flow(Identity(), StandardNormal((1,))).double()
    x_cal = torch.linspace(0.0, 1.0, 99, dtype=torch.float64).reshape(-1, 1)
    x_test = torch.tensor([[math.inf], [50.0], [0.5]], dtype=torch.float64)
    res = conformal_outlier_test(flow, x_cal, x_test, alpha=0.1)
    assert res.reject.tolist() == [True, True, False]
    assert torch.equal(res.reject, res.scores > res.radius)
    assert conformal_pvalue(torch.tensor([1.0, math.inf]), torch.tensor([math.inf])).item() == pytest.approx(2 / 3)


@pytest.mark.parametrize("lam", [math.inf, -math.inf, math.nan])
def test_non_finite_storey_lambda_raises_value_error(lam):
    # review of #141: round(inf) raised OverflowError before the range check
    flow = _flow()
    x = flow.sample((99,))
    with pytest.raises(ValueError, match="K / \\(n \\+ 1\\)"):
        conformal_outlier_test(flow, x, x, storey_lambda=lam)
    with pytest.raises(ValueError):
        bh_reject(torch.tensor([0.1]), 0.1, storey_lambda=lam)


def test_bh_validation():
    with pytest.raises(ValueError):
        bh_reject(torch.tensor([0.1]), 0.0)
    with pytest.raises(ValueError):
        bh_reject(torch.tensor([0.1]), 1.0)
    with pytest.raises(ValueError):
        bh_reject(torch.tensor([1.1]), 0.1)
    with pytest.raises(ValueError):
        bh_reject(torch.tensor([-0.1]), 0.1)
    with pytest.raises(ValueError):
        bh_reject(torch.tensor([math.nan]), 0.1)
    with pytest.raises(ValueError):
        bh_reject(torch.tensor([0.1]), 0.1, storey_lambda=1.0)


def test_bh_on_uniform_pvalues_rejects_nothing_with_probability_one_minus_alpha():
    # independent uniform nulls: P(any rejection) = alpha exactly (Simes)
    g = torch.Generator().manual_seed(1)
    reps, m, alpha = 4000, 20, 0.1
    p = torch.rand(reps, m, generator=g, dtype=torch.float64)
    none = sum(not bool(bh_reject(p[i], alpha).any()) for i in range(reps)) / reps
    assert none == pytest.approx(1 - alpha, abs=0.015)


# ------------------------------------------------------------ FDR simulations
def _fdr_simulation(flow, draw_in, draw_out, reps=300, n=200, m=100, pi1=0.1, alpha=0.2, seed=0, **kw):
    g = torch.Generator().manual_seed(seed)
    fdps, powers = [], []
    m1 = int(m * pi1)
    for _ in range(reps):
        x_cal = draw_in(n, g)
        x_test = torch.cat([draw_in(m - m1, g), draw_out(m1, g)])
        is_out = torch.arange(m) >= m - m1
        res = conformal_outlier_test(flow, x_cal, x_test, alpha=alpha, **kw)
        stats = fdr_power(res.reject, is_out)
        fdps.append(stats["fdp"])
        powers.append(stats["power"])
    return sum(fdps) / reps, sum(powers) / reps


def test_fdr_controlled_with_exact_model():
    # Gaussian inliers, shifted-mean outliers, scored by the exact Gaussian model
    gauss = Flow(Identity(), StandardNormal((D,))).double()

    def draw_g(k, g, shift=0.0):
        return torch.randn(k, D, generator=g, dtype=torch.float64) + shift

    alpha, pi1 = 0.2, 0.1
    fdr, power = _fdr_simulation(gauss, draw_g, lambda k, g: draw_g(k, g, 3.0), alpha=alpha, pi1=pi1)
    # Corollary 1: FDR <= pi0 alpha = 0.18; Monte Carlo SE about 0.01
    assert fdr <= (1 - pi1) * alpha + 0.03
    assert power > 0.3  # not vacuous
    fdr_s, power_s = _fdr_simulation(
        gauss, draw_g, lambda k, g: draw_g(k, g, 3.0), alpha=alpha, pi1=pi1, storey_lambda=100 / 201, seed=1
    )
    assert fdr_s <= alpha + 0.03  # Theorem 3
    assert power_s >= power - 0.05


def test_fdr_controlled_with_misspecified_flow():
    # Identity flow with a Gaussian base on skewed, heavy-tailed data
    flow = Flow(Identity(), StandardNormal((D,))).double()
    expo = torch.distributions.Exponential(torch.tensor(0.3, dtype=torch.float64))

    def draw_in(k, g):
        u = torch.rand(k, D, generator=g, dtype=torch.float64)
        return -torch.log1p(-u) / expo.rate

    def draw_out(k, g):
        return draw_in(k, g) + 8.0

    fdr, power = _fdr_simulation(flow, draw_in, draw_out, alpha=0.2, seed=2)
    assert fdr <= 0.9 * 0.2 + 0.03
    assert power > 0.1


def test_ccv_fdr_conditional_on_calibration():
    # With probability >= 1 - delta over the calibration set, BH on the
    # conditional p-values controls the FDR given that set.
    flow = Flow(Identity(), StandardNormal((D,))).double()
    g = torch.Generator().manual_seed(3)
    n_cal_sets, n_test_sets, n, m, m1, alpha, delta = 20, 40, 300, 100, 10, 0.2, 0.1
    bad = 0
    for _ in range(n_cal_sets):
        x_cal = torch.randn(n, D, generator=g, dtype=torch.float64)
        fdps = []
        for _ in range(n_test_sets):
            x_test = torch.cat(
                [torch.randn(m - m1, D, generator=g, dtype=torch.float64),
                 torch.randn(m1, D, generator=g, dtype=torch.float64) + 4.0]
            )
            res = conformal_outlier_test(flow, x_cal, x_test, alpha=alpha, delta=delta)
            fdps.append(fdr_power(res.reject, torch.arange(m) >= m - m1)["fdp"])
        bad += sum(fdps) / n_test_sets > alpha + 0.05
    assert bad / n_cal_sets <= delta + 0.1


# ------------------------------------------------------------ geometry of the rejection set
@pytest.mark.parametrize("delta", [None, 0.1])
@pytest.mark.parametrize("p", [1.0, 2.0, math.inf])
def test_rejection_mask_is_complement_of_latent_ball(delta, p):
    flow = _flow(p)
    torch.manual_seed(4)
    x_cal = flow.sample((300,))
    x_test = torch.cat([flow.sample((80,)), 5 * flow.sample((20,))])
    res = conformal_outlier_test(flow, x_cal, x_test, alpha=0.2, delta=delta)
    assert res.n_rejected > 0
    assert torch.equal(res.reject, res.scores > res.radius)
    assert torch.equal(res.scores, latent_norm_score(flow, x_test))
    assert res.reject.sum().item() == res.n_rejected
    assert torch.equal(res.reject, res.pvalues <= res.threshold)
    # the BH mask computed from the returned p-values agrees
    assert torch.equal(res.reject, bh_reject(res.pvalues, 0.2))
    # region: a new point just outside the radius has a p-value at most the BH threshold
    s_cal = latent_norm_score(flow, x_cal)
    probe = torch.stack([res.radius, torch.nextafter(res.radius, torch.tensor(math.inf, dtype=res.radius.dtype))])
    pv = conformal_pvalue(s_cal, probe) if delta is None else conformal_pvalue_ccv(s_cal, probe, delta)
    assert pv[0] > res.threshold and pv[1] <= res.threshold


def test_rejection_set_with_tied_scores():
    flow = Flow(Identity(), StandardNormal((1,))).double()
    x_cal = torch.tensor([[1.0], [2.0], [2.0], [3.0], [3.0], [3.0]] * 10)
    x_test = torch.tensor([[2.0], [3.0], [3.0], [3.5], [4.0], [4.0], [0.5]])
    res = conformal_outlier_test(flow, x_cal, x_test, alpha=0.3)
    assert torch.equal(res.reject, res.scores > res.radius)
    assert res.reject.tolist() == _bh_reference(conformal_pvalue(x_cal.abs().flatten(), x_test.abs().flatten()), 0.3)
    assert res.reject[3:6].all() and not res.reject[:3].any()


@pytest.mark.parametrize("cal_dtype, test_dtype", [(torch.float64, torch.float32), (torch.float32, torch.float64)])
def test_rejection_set_with_mixed_score_dtypes(cal_dtype, test_dtype):
    # Review finding 1 on #152: the calibration radius 1 - 2**-26 rounds to 1.0 in
    # float32, so casting it to a float32 test score dtype broke reject == (scores > radius)
    flow = Flow(Identity(), StandardNormal((1,))).double()
    x_cal = torch.full((9, 1), 1 - 2**-26, dtype=torch.float64).to(cal_dtype)
    x_test = torch.ones(1, 1, dtype=test_dtype)
    res = conformal_outlier_test(flow, x_cal, x_test, alpha=0.1)
    common = torch.promote_types(cal_dtype, test_dtype)
    assert res.scores.dtype == common and res.radius.dtype == common
    assert torch.equal(res.reject, res.scores > res.radius)
    if cal_dtype == torch.float64:
        # p = 1 / 10 <= 1 * 0.1 / 1: rejected, strictly beyond the float64 radius
        assert res.pvalues.item() == pytest.approx(0.1) and res.reject.item()
        assert res.radius.item() == 1 - 2**-26


def test_radius_matches_model_level_set_for_exact_model():
    # all-inlier batch, alpha small: few rejections; compare the radius scale with the model radius
    flow = _flow(2.0, monotone=True)
    torch.manual_seed(5)
    x_cal = flow.sample((20000,))
    x_test = torch.cat([flow.sample((900,)), 4 * flow.sample((100,))])
    res = conformal_outlier_test(flow, x_cal, x_test, alpha=0.1)
    # BH threshold tau -> rejection region {p <= tau} has inlier mass about tau
    r_model = udl_radius(flow.base, 1 - res.threshold)
    assert res.radius.item() == pytest.approx(r_model.item(), rel=0.03)


# ------------------------------------------------------------ calibration-conditional p-values
def test_simes_sequence_matches_direct_formula():
    n, delta, k = 12, 0.1, 4
    b = ccv_sequence(n, delta, "simes", k)
    for i in range(1, n + 1):
        prod = math.prod((i - j) / (n - j) for j in range(k)) if i >= k else 0.0
        expected = 1 - delta ** (1 / k) * prod ** (1 / k)
        assert b[n - i].item() == pytest.approx(expected, rel=1e-12, abs=1e-15)
    # k = 1 is the classical Simes bound b_{n+1-i} = 1 - delta i / n
    b1 = ccv_sequence(n, delta, "simes", 1)
    assert torch.allclose(b1, torch.tensor([1 - delta * (n + 1 - j) / n for j in range(1, n + 1)], dtype=torch.float64))


def test_dkwm_sequence_formula():
    n, delta = 50, 0.05
    b = ccv_sequence(n, delta, "dkwm")
    eps = math.sqrt(math.log(2 / delta) / (2 * n))
    assert torch.allclose(b, torch.tensor([min(i / n + eps, 1.0) for i in range(1, n + 1)], dtype=torch.float64))


@pytest.mark.parametrize("method", ["simes", "dkwm"])
@pytest.mark.parametrize("n", [1, 7, 100])
def test_sequence_satisfies_uniform_order_statistic_bound(method, n):
    # Eq. 10: P(U_(i) <= b_i for all i) >= 1 - delta
    delta = 0.1
    b = ccv_sequence(n, delta, method)
    assert b.dtype == torch.float64 and b.shape == (n,)
    assert bool((b[1:] >= b[:-1]).all()) and bool((b <= 1).all()) and bool((b > 0).all())
    g = torch.Generator().manual_seed(n)
    u = torch.rand(20000, n, generator=g, dtype=torch.float64).sort(dim=1).values
    cover = (u <= b).all(dim=1).double().mean().item()
    assert cover >= 1 - delta - 0.007  # Monte Carlo SE about 0.002
    if method == "simes":
        assert cover <= 1 - delta + 0.02  # tight


def test_sequence_large_n_float_safe():
    b = ccv_sequence(10**6, 1e-6, "simes")
    assert torch.isfinite(b).all() and bool((b[1:] >= b[:-1]).all())
    assert b[0].item() > 0


def test_ccv_conditional_false_positive_rate():
    # Eq. 4 / Theorem 4. Scores U(0,1): given the calibration set, a test inlier with
    # 1 + n_ge = j has p = b_j; P(p_ccv <= b_j | cal) = P(1 + n_ge <= j | cal) = 1 - U_(n-j+1).
    g = torch.Generator().manual_seed(6)
    n, delta, reps = 100, 0.1, 3000
    u = torch.rand(reps, n, generator=g, dtype=torch.float64).sort(dim=1).values
    j = torch.arange(1, n + 1)
    fpr = 1 - u[:, n - j]  # conditional P(1 + n_ge <= j), for j = 1..n

    for method in ("simes", "dkwm"):
        b = ccv_sequence(n, delta, method)
        viol = (fpr > b).any(dim=1).double().mean().item()
        assert viol <= delta + 0.02
    # the marginal p-values j / (n + 1) are not calibration-conditional
    viol_marg = (fpr > j / (n + 1.0)).any(dim=1).double().mean().item()
    assert viol_marg > 0.5


def test_ccv_pvalue_values_and_edge_cases():
    cal = torch.tensor([1.0, 2.0, 2.0, 3.0])
    s = torch.tensor([0.5, 2.0, 10.0])
    b = ccv_sequence(4, 0.2, "simes")
    p = conformal_pvalue_ccv(cal, s, 0.2)
    # 1 + n_ge = 5, 4, 1
    assert p.tolist() == [1.0, b[3].item(), b[0].item()]
    assert bool((p >= conformal_pvalue(cal, s)).all())  # conservative
    assert conformal_pvalue_ccv(cal, s.reshape(3, 1), 0.2).shape == (3, 1)
    # no calibration data: every p-value is 1
    assert conformal_pvalue_ccv(torch.empty(0), s, 0.2).tolist() == [1.0, 1.0, 1.0]
    # integer calibration scores do not narrow float test scores
    assert conformal_pvalue_ccv(torch.tensor([1, 2, 2, 3]), torch.tensor([2.5]), 0.2).item() == b[1].item()


def test_ccv_validation():
    with pytest.raises(ValueError):
        ccv_sequence(10, 0.0)
    with pytest.raises(ValueError):
        ccv_sequence(10, 1.0)
    with pytest.raises(ValueError):
        ccv_sequence(10, 0.1, "asymptotic")
    with pytest.raises(ValueError):
        ccv_sequence(10, 0.1, "simes", k=0)
    with pytest.raises(ValueError):
        ccv_sequence(10, 0.1, "simes", k=11)
    with pytest.raises(ValueError):
        ccv_sequence(10, 0.1, "dkwm", k=3)
    with pytest.raises(ValueError):
        ccv_sequence(-1, 0.1)
    assert ccv_sequence(0, 0.1).shape == (0,)
    assert ccv_sequence(0, 0.1, "dkwm").shape == (0,)


# ------------------------------------------------------------ outlier test edge cases
def test_small_calibration_set_cannot_reject():
    # p_min = 1/(n+1) = 0.2 > alpha: nothing can be rejected
    flow = _flow()
    res = conformal_outlier_test(flow, flow.sample((4,)), 100 * flow.sample((5,)), alpha=0.1)
    assert res.n_rejected == 0 and not res.reject.any()
    assert math.isinf(res.radius.item()) and res.radius.item() > 0
    assert res.pvalues.min().item() == pytest.approx(0.2)


def test_single_test_point_and_empty_inputs():
    flow = _flow()
    torch.manual_seed(7)
    x_cal = flow.sample((99,))
    res = conformal_outlier_test(flow, x_cal, 100 * flow.sample((1,)), alpha=0.1)
    assert res.reject.tolist() == [True] and res.pvalues.item() == pytest.approx(0.01)
    empty = conformal_outlier_test(flow, x_cal, x_cal[:0], alpha=0.1)
    assert empty.reject.shape == (0,) and empty.n_rejected == 0 and math.isinf(empty.radius.item())
    none_cal = conformal_outlier_test(flow, x_cal[:0], x_cal[:3], alpha=0.1)
    assert none_cal.pvalues.tolist() == [1.0, 1.0, 1.0] and none_cal.n_rejected == 0


def test_everything_rejected_gives_minus_inf_radius():
    # Storey with very small pi0 estimate pushes the level above 1
    flow = Flow(Identity(), StandardNormal((1,))).double()
    x_cal = torch.linspace(0.0, 1.0, 9).reshape(9, 1)
    x_test = torch.full((50, 1), 10.0)
    res = conformal_outlier_test(flow, x_cal, x_test, alpha=0.5, storey_lambda=0.5)
    assert res.reject.all()
    assert torch.equal(res.reject, res.scores > res.radius)


def test_outlier_test_validation():
    flow = _flow()
    x = flow.sample((99,))
    with pytest.raises(ValueError):
        conformal_outlier_test(flow, x, x, alpha=0.0)
    with pytest.raises(ValueError, match="K / \\(n \\+ 1\\)"):
        conformal_outlier_test(flow, x, x, storey_lambda=0.123)
    with pytest.raises(ValueError):
        conformal_outlier_test(flow, x, x, storey_lambda=1.0)
    with pytest.raises(ValueError, match="marginal"):
        conformal_outlier_test(flow, x, x, delta=0.1, storey_lambda=0.5)
    with pytest.raises(ValueError, match="delta"):
        conformal_outlier_test(flow, x, x, method="dkwm")
    conformal_outlier_test(flow, x, x, storey_lambda=0.5)  # 50 / 100 is on the grid


def test_storey_lambda_just_off_the_grid_raises():
    # regression (review of #141): a 1e-9 tolerance accepted 0.4999999995 as 50 / 100;
    # with all p-values 0.5 that turns "no rejection" into "reject everything"
    flow = Flow(Identity(), StandardNormal((1,))).double()
    x_cal = torch.arange(1.0, 100.0, dtype=torch.float64).reshape(-1, 1)  # n = 99
    x_test = torch.full((100, 1), 50.5, dtype=torch.float64)  # p = 50 / 100 = 0.5
    for lam in (0.4999999995, math.nextafter(0.5, 0.0), math.nextafter(0.5, 1.0)):
        with pytest.raises(ValueError, match="K / \\(n \\+ 1\\)"):
            conformal_outlier_test(flow, x_cal, x_test, alpha=0.1, storey_lambda=lam)
    # the two values really give different answers: off-grid λ taken literally
    # rejects nothing (every p = 0.5 > λ), the grid value 0.5 rejects everything
    pv = torch.full((100,), 0.5, dtype=torch.float64)
    assert not bh_reject(pv, 0.1, storey_lambda=0.4999999995).any()
    res = conformal_outlier_test(flow, x_cal, x_test, alpha=0.1, storey_lambda=0.5)
    assert res.n_rejected == 100
    # every grid value K / (n + 1) as computed in Python is still accepted
    for n in (1, 2, 6, 9, 10, 99):
        x_c = torch.arange(1.0, n + 1.0, dtype=torch.float64).reshape(-1, 1)
        for K in range(1, n + 1):
            conformal_outlier_test(flow, x_c, x_c[:2], alpha=0.1, storey_lambda=K / (n + 1))


def test_storey_lambda_on_grid_matches_reference():
    flow = _flow()
    torch.manual_seed(8)
    x_cal = flow.sample((100,))
    x_test = torch.cat([flow.sample((60,)), 4 * flow.sample((40,))])
    lam = 50 / 101
    res = conformal_outlier_test(flow, x_cal, x_test, alpha=0.1, storey_lambda=lam)
    assert res.reject.tolist() == _bh_reference(res.pvalues, 0.1, lam)
    assert torch.equal(res.reject, res.scores > res.radius)


def test_float32_flow_and_mode_preserved():
    flow = _flow(dtype=torch.float32)
    flow.train()
    torch.manual_seed(9)
    x_cal = flow.sample((200,)).detach()
    x_test = torch.cat([flow.sample((40,)), 5 * flow.sample((10,))]).detach()
    state = {k: v.clone() for k, v in flow.state_dict().items()}
    res = conformal_outlier_test(flow, x_cal, x_test, alpha=0.2, delta=0.1, method="dkwm")
    assert res.scores.dtype == torch.float32 and res.radius.dtype == torch.float32
    assert res.pvalues.dtype == torch.float64
    assert torch.equal(res.reject, res.scores > res.radius)
    assert flow.training
    assert all(torch.equal(v, state[k]) for k, v in flow.state_dict().items())
    ref = conformal_outlier_test(flow.double(), x_cal.double(), x_test.double(), alpha=0.2, delta=0.1, method="dkwm")
    assert res.reject.tolist() == ref.reject.tolist()


@pytest.mark.parametrize("shape", ["vector", "single", "batch"])
def test_conditional_flow_context_shapes(shape):
    torch.manual_seed(10)
    layers = [MaskedAdditiveCoupling((2,), MLP(2, 2, hidden=(8,), context_dim=3), mask="channel", parity=q) for q in (0, 1)]
    for layer in layers:  # non-trivial conditioner so the context matters
        for prm in layer.parameters():
            torch.nn.init.normal_(prm, std=0.3)
    flow = Flow(layers, StandardNormal((2,)), context_dim=3).double()
    c = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    n, m = 50, 30
    ctx = {"vector": (c, c), "single": (c[None], c[None]), "batch": (c.expand(n, 3), c.expand(m, 3))}[shape]
    x_cal = torch.randn(n, 2, dtype=torch.float64)
    x_test = torch.randn(m, 2, dtype=torch.float64) * 3
    res = conformal_outlier_test(flow, x_cal, x_test, alpha=0.3, context_cal=ctx[0], context_test=ctx[1], batch_size=7)
    full = c.expand(m, 3)
    expected = latent_norm_score(flow, x_test, full)
    assert torch.allclose(res.scores, expected)
    exp_cal = latent_norm_score(flow, x_cal, c.expand(n, 3))
    assert torch.allclose(res.pvalues, conformal_pvalue(exp_cal, expected))


def test_conformal_region_shared_context_vector_is_not_sliced():
    # regression: a (c,) context was sliced like a batch when n > batch_size
    from cjd_flows.conformal import ConformalRegion

    torch.manual_seed(12)
    layer = MaskedAdditiveCoupling((2,), MLP(2, 2, hidden=(8,), context_dim=3), mask="channel", parity=0)
    for prm in layer.parameters():
        torch.nn.init.normal_(prm, std=0.3)
    flow = Flow([layer], StandardNormal((2,)), context_dim=3).double()
    c = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    y = torch.randn(20, 2, dtype=torch.float64)
    reg = ConformalRegion(flow, alpha=0.1)
    assert torch.allclose(reg.score(y, c, batch_size=4), latent_norm_score(flow, y, c.expand(20, 3)))


# ------------------------------------------------------------ fdr_power
def test_fdr_power_values_and_edge_cases():
    reject = torch.tensor([True, True, False, True, False])
    out = torch.tensor([True, False, False, True, True])
    r = fdr_power(reject, out)
    assert r["fdp"] == pytest.approx(1 / 3) and r["power"] == pytest.approx(2 / 3) and r["n_rejected"] == 3
    none = fdr_power(torch.zeros(4, dtype=torch.bool), torch.tensor([1, 0, 0, 1]))
    assert none["fdp"] == 0.0 and none["power"] == 0.0
    assert math.isnan(fdr_power(reject, torch.zeros(5, dtype=torch.bool))["power"])
    with pytest.raises(ValueError):
        fdr_power(reject, out[:4])
    with pytest.raises(ValueError):
        fdr_power(torch.tensor([0.5, 1.0]), torch.tensor([True, False]))


def test_fdr_power_against_reference_bh():
    g = torch.Generator().manual_seed(11)
    p = torch.cat([torch.rand(80, generator=g, dtype=torch.float64), torch.rand(20, generator=g, dtype=torch.float64) * 1e-3])
    is_out = torch.arange(100) >= 80
    ref = _bh_reference(p.tolist(), 0.1)
    v = sum(r and not o for r, o in zip(ref, is_out.tolist()))
    t = sum(r and o for r, o in zip(ref, is_out.tolist()))
    stats = fdr_power(bh_reject(p, 0.1), is_out)
    assert stats["fdp"] == pytest.approx(v / max(1, v + t))
    assert stats["power"] == pytest.approx(t / 20)
