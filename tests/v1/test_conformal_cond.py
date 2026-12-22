import math

import pytest
import torch
from torch import nn

from cjd_flows import Flow, StandardNormal
from cjd_flows.bijections.coupling import MaskedAdditiveCoupling
from cjd_flows.bijections.linear import GlobalScale, Shift
from cjd_flows.conditioners import MLP
from cjd_flows.conformal import ConformalRegion, empirical_coverage, latent_norm_score
from cjd_flows.conformal_cond import (
    MahalanobisFrontier,
    QuantileNet,
    SuperLevelSetRegion,
    fit_super_level_set,
    frontier_log_volume,
)
from cjd_flows.core import Identity
from cjd_flows.testing import check_bijection

D = 2


def _flow(coupling=True, context_dim=1, seed=0, extra=()):
    torch.manual_seed(seed)
    layers = list(extra)
    if coupling:
        for parity in (0, 1):
            cond = MLP(D, D, hidden=(16,), context_dim=context_dim)
            layers.append(MaskedAdditiveCoupling((D,), cond, mask="channel", parity=parity))
    if not layers:
        layers = [Identity()]
    return Flow(layers, StandardNormal((D,)), context_dim=context_dim).double()


def _nets(context_dim=1, seed=0, tau=0.9, window=0.05):
    torch.manual_seed(seed)
    fr = MahalanobisFrontier(D, context_dim, hidden=(32, 32)).double()
    qn = QuantileNet(context_dim, tau=tau, window=window, dim=D, hidden=(32, 32)).double()
    return fr, qn


def _data(n, seed):
    """y | x ~ N((x, -x), s(x)^2 I) with s(x) = 0.2 + 1.5 x, x ~ U(0, 1)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, generator=g, dtype=torch.float64)
    eps = torch.randn(n, D, generator=g, dtype=torch.float64)
    mean = torch.cat([x, -x], 1)
    return mean + (0.2 + 1.5 * x) * eps, x


def _set_head(frontier, mu, L_raw_offdiag=None, diag=1.0):
    """Sets the (zero-initialised) output layer of a frontier to a constant mu, L."""
    d = frontier.dim
    out = torch.zeros(d + d * (d + 1) // 2, dtype=torch.float64)
    out[:d] = torch.as_tensor(mu, dtype=torch.float64)
    k = d
    for r in range(d):
        for c in range(r + 1):
            if r == c:
                out[k] = math.log(math.expm1(diag if isinstance(diag, float) else diag[r]))
                out[k] -= math.log(math.e - 1.0)
            elif L_raw_offdiag is not None:
                out[k] = L_raw_offdiag
            k += 1
    with torch.no_grad():
        frontier.net.out.bias.copy_(out)


# ----------------------------------------------------------- flow / frontier
def test_conditional_additive_flow_has_zero_log_det():
    flow = _flow()
    for p in flow.parameters():  # non-trivial couplings
        nn.init.normal_(p, std=0.3)
    x, c = _data(8, 1)
    check_bijection(flow.bijection, x, c)
    assert float(flow.log_abs_det()) == 0.0
    for seed in range(3):
        _, c = _data(5, seed)
        z = flow.transform(x[:5], c)
        assert torch.allclose(flow.generate(z, c), x[:5])


def test_frontier_init_is_unit_ball_score():
    flow = _flow(coupling=False, context_dim=1)
    fr, _ = _nets()
    y, c = _data(50, 2)
    mu, L = fr.params(c)
    assert torch.equal(mu, torch.zeros_like(mu))
    assert torch.allclose(L, torch.eye(D, dtype=torch.float64).expand(50, D, D))
    g = fr.score(flow.transform(y, c), c)
    s = latent_norm_score(flow, y, c, p=2.0, center=torch.zeros(D, dtype=torch.float64))
    assert torch.allclose(g, s**2)


def test_frontier_is_lower_triangular_with_positive_diagonal():
    fr, _ = _nets()
    with torch.no_grad():
        fr.net.out.bias.normal_(std=2.0)
    _, L = fr.params(torch.rand(6, 1, dtype=torch.float64))
    assert torch.equal(L, L.tril())
    assert bool((torch.diagonal(L, dim1=-2, dim2=-1) > 0).all())


def test_quantiles_do_not_cross():
    _, qn = _nets()
    with torch.no_grad():
        for p in qn.net.out.parameters():
            p.normal_(std=3.0)
    q = qn(torch.rand(20, 1, dtype=torch.float64))
    assert bool((q[:, 0] <= q[:, 1]).all() and (q[:, 1] <= q[:, 2]).all())


def test_closed_form_volume_matches_monte_carlo():
    flow = _flow(coupling=False)
    fr, qn = _nets()
    _set_head(fr, mu=[0.3, -0.2], L_raw_offdiag=0.4, diag=[2.0, 0.5])
    region = SuperLevelSetRegion(flow, fr, qn, alpha=0.2)
    region.radius = torch.tensor(1.7, dtype=torch.float64)  # r̂ (q = d from the init offset)
    c = torch.tensor([[0.5]], dtype=torch.float64)
    lv = float(region.log_volume(c))
    g = torch.Generator().manual_seed(0)
    box = torch.rand(400_000, D, generator=g, dtype=torch.float64) * 8 - 4  # [-4, 4]^2
    inside = region.contains(box, c).double().mean()
    assert math.log(float(inside) * 64.0) == pytest.approx(lv, abs=0.03)


def test_log_volume_includes_flow_log_det():
    L = torch.eye(D, dtype=torch.float64)
    base = frontier_log_volume(L, torch.tensor(1.0, dtype=torch.float64))
    assert float(base) == pytest.approx(math.log(math.pi))  # unit disc
    shifted = frontier_log_volume(
        L, torch.tensor(1.0, dtype=torch.float64), torch.tensor(0.7, dtype=torch.float64)
    )
    assert float(base - shifted) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        frontier_log_volume(torch.zeros(D, D), torch.tensor(1.0))
    with pytest.raises(ValueError):
        frontier_log_volume(torch.eye(D), torch.tensor(-1.0))
    assert math.isinf(float(frontier_log_volume(torch.eye(D), torch.tensor(math.inf))))


# ------------------------------------------------------- training / coverage
@pytest.fixture(scope="module")
def trained():
    flow = _flow()
    fr, qn = _nets()
    y, c = _data(1500, 3)
    fit_super_level_set(flow, fr, qn, y, c, steps=250, batch_size=256, lr=5e-3, warmup_steps=50)
    return flow, fr, qn


def test_marginal_coverage_and_smaller_volume_than_ball(trained):
    flow, fr, qn = trained
    y_cal, c_cal = _data(1000, 4)
    y_te, c_te = _data(4000, 5)
    alpha = 0.1
    region = SuperLevelSetRegion(flow, fr, qn, alpha=alpha).fit(y_cal, c_cal)
    assert float(region.contains(y_te, c_te).double().mean()) >= 1 - alpha - 0.02

    ball = ConformalRegion(flow, alpha=alpha).fit(y_cal, c_cal)
    ball_cov = empirical_coverage(ball, y_te, c_te)
    assert ball_cov >= 1 - alpha - 0.02
    # heteroscedastic: adaptive ellipsoids are smaller on average than the global ball
    assert float(region.log_volume(c_te).mean()) < float(ball.log_volume()) - 0.2


def test_pac_region_is_more_conservative(trained):
    flow, fr, qn = trained
    y_cal, c_cal = _data(1000, 4)
    marg = SuperLevelSetRegion(flow, fr, qn, alpha=0.1).fit(y_cal, c_cal)
    pac = SuperLevelSetRegion(flow, fr, qn, alpha=0.1, delta=0.05).fit(y_cal, c_cal)
    assert pac.k > marg.k and float(pac.radius) >= float(marg.radius)


def test_samples_lie_in_region_and_are_uniform_in_a_linear_case():
    flow = _flow(coupling=False, extra=[Shift((D,), data_init=False)])
    with torch.no_grad():
        for p in flow.parameters():
            p.copy_(
                torch.tensor([1.0, 2.0], dtype=p.dtype)
            )  # shift: the region is not centred at 0
    fr, qn = _nets()
    _set_head(fr, mu=[0.0, 0.0], L_raw_offdiag=0.5, diag=[2.0, 1.0])
    region = SuperLevelSetRegion(flow, fr, qn, alpha=0.2)
    region.radius = torch.tensor(1.0, dtype=torch.float64)
    c = torch.tensor([0.3], dtype=torch.float64)
    torch.manual_seed(0)
    y = region.sample(20_000, c)
    assert y.shape == (20_000, D) and y.dtype == torch.float64
    assert bool(region.contains(y, c).all())
    # uniform: a concentric ellipse with half the linear size holds a quarter of the points
    z = flow.transform(y, c)
    g = fr.score(z, c)
    q = float((torch.exp(qn(c)[:, 1]) * region.radius).detach())
    assert float((g <= q / 4).double().mean()) == pytest.approx(0.25, abs=0.015)
    assert float((g <= q).double().mean()) == 1.0


# ------------------------------------------------------------------ findings
def test_dimension_mismatch_raises():
    flow = _flow()  # 2-D latent
    fr1 = MahalanobisFrontier(1, 1).double()
    qn = QuantileNet(1, dim=1).double()
    y, c = _data(20, 6)
    with pytest.raises(ValueError, match="dim"):
        fit_super_level_set(flow, fr1, qn, y, c, steps=1)
    with pytest.raises(ValueError, match="dim"):
        SuperLevelSetRegion(flow, fr1, qn)
    fr2, qn2 = _nets()
    with pytest.raises(ValueError, match="shape"):
        fr2.score(torch.zeros(5, 1, dtype=torch.float64), c[:5])  # would broadcast silently
    with pytest.raises(ValueError, match="shape"):
        fr2.score(torch.zeros(5, D, D, dtype=torch.float64), c[:5])
    with pytest.raises(ValueError, match="rows"):
        fr2.score(torch.zeros(5, D, dtype=torch.float64), c[:3])
    with pytest.raises(ValueError, match="shape"):
        fit_super_level_set(flow, fr2, qn2, y[:, :1], c, steps=1)
    region = SuperLevelSetRegion(flow, fr2, qn2).fit(y, c)
    with pytest.raises(ValueError, match="shape"):
        region.contains(y[:, :1], c)


def test_vector_data_only():
    flow = Flow([Identity()], StandardNormal((2, 2)), event_shape=(2, 2))
    with pytest.raises(ValueError, match="vector"):
        SuperLevelSetRegion(flow, MahalanobisFrontier(4, 1), QuantileNet(1))


def test_train_flow_false_keeps_flow_untouched_and_in_eval_mode():
    shift = Shift((D,), data_init=True)
    flow = _flow(extra=[shift], seed=1)
    flow.train()
    fr, qn = _nets()
    y, c = _data(200, 7)
    before = {k: v.clone() for k, v in flow.state_dict().items()}
    assert not bool(shift.initialized)
    fit_super_level_set(flow, fr, qn, y + 5.0, c, steps=3, train_flow=False)
    after = flow.state_dict()
    assert all(
        torch.equal(before[k], after[k]) for k in before
    )  # no data-dependent re-initialization
    assert not bool(shift.initialized)
    assert flow.training  # restored
    # with train_flow=True the data init runs in training mode
    fit_super_level_set(flow, fr, qn, y + 5.0, c, steps=1, train_flow=True)
    assert bool(shift.initialized)


def test_train_flow_false_is_deterministic_with_dropout_and_restores_modes():
    cond = MLP(D, D, hidden=(16, 16), context_dim=1, dropout=0.5)
    nn.init.normal_(cond.out.weight, std=0.5)
    flow = Flow(
        [MaskedAdditiveCoupling((D,), cond, mask="channel")], StandardNormal((D,)), context_dim=1
    ).double()
    flow.train()
    frozen = flow.bijection.bijections[0].conditioner.inp
    frozen.eval()  # a deliberately frozen child
    fr, qn = _nets()
    y, c = _data(64, 8)
    fit_super_level_set(flow, fr, qn, y, c, steps=2, train_flow=False)
    assert flow.training and not frozen.training
    assert fr.training and qn.training  # their own previous mode (train) restored
    region = SuperLevelSetRegion(flow, fr, qn).fit(y, c)
    assert torch.equal(region.score(y, c), region.score(y, c))  # eval mode: no dropout noise
    assert flow.training and not frozen.training


def test_jacobian_term_keeps_global_scale_from_collapsing():
    gs = GlobalScale((D,), init=1.0)
    flow = Flow([gs], StandardNormal((D,)), context_dim=1).double()
    fr, qn = _nets()
    y, c = _data(800, 9)
    fit_super_level_set(flow, fr, qn, y, c, steps=200, batch_size=128, lr=1e-2, warmup_steps=20)
    # G scales with exp(2 log_scale) and log|det| = D log_scale: the volume loss is invariant to the
    # scale, so it is not driven down (without the Jacobian term it would drift to -inf at this lr).
    assert abs(float(gs.log_scale)) < 0.5


# ------------------------------------------------- context / dtype / device
def test_shared_context_shapes_agree():
    flow = _flow()
    fr, qn = _nets()
    y, _ = _data(30, 10)
    row = torch.tensor([[0.4]], dtype=torch.float64)
    region = SuperLevelSetRegion(flow, fr, qn).fit(y, row)  # (1, c) shared
    full = row.expand(30, 1)
    assert torch.allclose(region.score(y, row), region.score(y, full))
    assert torch.allclose(region.score(y, row[0]), region.score(y, full))  # (c,)
    assert torch.allclose(region.log_volume(row), region.log_volume(row[0]))
    assert region.log_volume(row).shape == (1,)
    assert region.sample(7, row).shape == (7, D) and region.sample(7, row[0]).shape == (7, D)
    assert region.sample(7, torch.rand(7, 1, dtype=torch.float64)).shape == (7, D)
    # a 1-D context of length n with context_dim == 1 is a column
    col = torch.linspace(0, 1, 30, dtype=torch.float64)
    assert torch.allclose(region.score(y, col), region.score(y, col[:, None]))
    with pytest.raises(ValueError, match="rows"):
        region.score(y, torch.rand(5, 1, dtype=torch.float64))
    with pytest.raises(ValueError, match="context"):
        region.score(y, torch.rand(30, 3, dtype=torch.float64))
    with pytest.raises(ValueError, match="context"):
        region.score(y, None)


def test_float64_stays_float64_and_float32_inputs_work_with_float32_modules():
    flow = _flow()
    fr, qn = _nets()
    y, c = _data(40, 11)
    region = SuperLevelSetRegion(flow, fr, qn).fit(y, c)
    assert region.radius.dtype == torch.float64
    assert region.score(y, c).dtype == torch.float64
    assert region.log_volume(c).dtype == torch.float64
    assert region.sample(5, c[:5]).dtype == torch.float64
    flow32 = _flow().float()
    fr32, qn32 = MahalanobisFrontier(D, 1).float(), QuantileNet(1, dim=D).float()
    losses = fit_super_level_set(flow32, fr32, qn32, y.float(), c.float(), steps=3)
    assert all(math.isfinite(v) for v in losses)
    r32 = SuperLevelSetRegion(flow32, fr32, qn32).fit(y.float(), c.float())
    assert r32.score(y.float(), c.float()).dtype == torch.float32
    assert r32.sample(4, c[:4].float()).dtype == torch.float32


def test_unfitted_and_unbounded_regions_raise():
    flow = _flow()
    fr, qn = _nets()
    region = SuperLevelSetRegion(flow, fr, qn, alpha=0.01)
    y, c = _data(20, 12)
    with pytest.raises(RuntimeError):
        region.contains(y, c)
    region.fit(y, c)  # alpha < 1/(n+1): infinite radius
    assert math.isinf(float(region.radius))
    assert bool(region.contains(y, c).all())
    assert math.isinf(float(region.log_volume(c)[0]))
    with pytest.raises(ValueError, match="unbounded"):
        region.sample(3, c[:3])
    assert region.fit(y[:0], c[:0]).radius.item() == math.inf  # empty calibration set


def test_fit_argument_validation():
    flow = _flow()
    fr, qn = _nets()
    y, c = _data(20, 13)
    with pytest.raises(ValueError):
        fit_super_level_set(flow, fr, qn, y[:0], c[:0])
    with pytest.raises(ValueError):
        QuantileNet(1, tau=0.98, window=0.05)
    with pytest.raises(ValueError):
        SuperLevelSetRegion(flow, fr, qn, alpha=1.5)
    with pytest.raises(ValueError, match="rows"):
        fit_super_level_set(flow, fr, qn, y, c[:5], steps=1)


# ---------------------------------------------------------------- review round 2
def test_volume_step_uses_one_frontier_evaluation(monkeypatch):
    # With dropout, score and log det L must come from the same sampled (mu, L).
    torch.manual_seed(0)
    fr = MahalanobisFrontier(D, 1, hidden=(16,), dropout=0.5).double()
    nn.init.normal_(fr.net.out.weight, std=0.5)
    fr.train()
    calls = []
    orig = fr.params
    monkeypatch.setattr(fr, "params", lambda ctx: calls.append(1) or orig(ctx))
    z, c = _data(32, 1)
    g, log_det = fr.score_and_log_det(z, c)
    assert len(calls) == 1
    # recompute both from the dropout mask that was used: same seed, one call
    torch.manual_seed(5)
    g1, ld1 = fr.score_and_log_det(z, c)
    torch.manual_seed(5)
    mu, L = orig(c)
    w = torch.einsum("bij,bj->bi", L, z - mu)
    assert torch.allclose(g1, w.square().sum(-1))
    assert torch.allclose(ld1, torch.diagonal(L, dim1=-2, dim2=-1).log().sum(-1))


def test_centre_is_contained_when_calibrated_on_centres():
    # A floor on G at inference made the region reject its own centre.
    flow = _flow(coupling=False)
    fr, qn = _nets()
    _, c = _data(50, 2)
    y0 = torch.zeros(50, D, dtype=torch.float64)  # mu = 0 at init: every point is a centre
    region = SuperLevelSetRegion(flow, fr, qn, alpha=0.1).fit(y0, c)
    assert float(region.radius) == 0.0
    with torch.no_grad():
        qn.net.out.bias.copy_(torch.tensor([-5.0, 0.0, 0.0], dtype=torch.float64))  # other q
    assert bool(region.contains(y0, c).all())


def test_log_volume_does_not_change_a_spectral_norm_frontier():
    flow = _flow(coupling=False)
    torch.manual_seed(0)
    fr = MahalanobisFrontier(D, 1, hidden=(16,), spectral_norm=True).double()
    qn = QuantileNet(1, dim=D, hidden=(16,)).double()
    y, c = _data(100, 3)
    fr.train()
    region = SuperLevelSetRegion(flow, fr, qn).fit(y, c)
    before = {k: v.clone() for k, v in fr.state_dict().items()}
    s0 = region.score(y, c)
    region.log_volume(c)
    region.sample(5, c[:1])
    after = fr.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert torch.equal(s0, region.score(y, c))
    assert fr.training


def test_float32_volume_and_samples_stay_finite_for_large_q_and_small_radius():
    # q = exp(90) overflows float32, but q * r̂ ~ 1 describes a bounded region.
    flow = _flow(coupling=False).float()
    torch.manual_seed(0)
    fr = MahalanobisFrontier(D, 1, hidden=(16,))
    qn = QuantileNet(1, dim=D, hidden=(16,))
    with torch.no_grad():
        qn.net.out.bias.copy_(torch.tensor([90.0 - math.log(D), 0.0, 0.0]))
    region = SuperLevelSetRegion(flow, fr, qn)
    region.log_radius = torch.tensor(-90.0, dtype=torch.float32)
    c = torch.full((4, 1), 0.5)
    lv = region.log_volume(c)
    assert torch.isfinite(lv).all()
    assert torch.allclose(lv, torch.full_like(lv, math.log(math.pi)), atol=1e-3)  # unit disk
    s = region.sample(200, c[:1])
    assert torch.isfinite(s).all() and float(s.norm(dim=1).max()) <= 1.0 + 1e-4


# ---------------------------------------------------------------- review round 3
def test_float32_calibration_in_log_space_agrees_with_geometry():
    # With log q = 110, exp(log G - log q) underflowed to 0 in float32: the
    # radius became 0, contains() accepted far points and the volume was -inf.
    flow = _flow(coupling=False).float()
    torch.manual_seed(0)
    fr = MahalanobisFrontier(D, 1, hidden=(16,))
    qn = QuantileNet(1, dim=D, hidden=(16,))
    with torch.no_grad():
        qn.net.out.bias.copy_(torch.tensor([110.0 - math.log(D), 0.0, 0.0]))
    g = torch.Generator().manual_seed(3)
    y = torch.randn(200, D, generator=g)
    c = torch.rand(200, 1, generator=g)
    region = SuperLevelSetRegion(flow, fr, qn, alpha=0.1).fit(y, c)
    assert torch.isfinite(region.log_radius) and float(region.log_radius) < -100
    inside = region.contains(y, c).float().mean()
    assert 0.85 <= float(inside) <= 0.95
    lv = region.log_volume(c[:3])
    assert torch.isfinite(lv).all()
    s = region.sample(300, c[:1])
    assert torch.isfinite(s).all() and bool(region.contains(s, c[:1]).float().mean() > 0.99)
