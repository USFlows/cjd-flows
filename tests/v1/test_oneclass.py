"""Tests of the OneFlow minimal-volume objective, the ``fit`` loss hook and ``refit_base``."""

import copy
import functools
import math
import warnings

import pytest
import torch
from torch import nn

from cjd_flows import (
    Flow,
    LikelihoodNotFittedWarning,
    RadialBase,
    RadialMixture,
    StandardNormal,
    USFlow,
    fit,
    load,
    save,
)
from cjd_flows.bijections.linear import GlobalScale, OrthogonalLinear
from cjd_flows.conformal import ConformalRegion, empirical_coverage, latent_norm_score
from cjd_flows.core import BaseDistribution, Chain, check_likelihood_fitted, likelihood_is_fitted  # noqa: F401
from cjd_flows.io import load_metadata
from cjd_flows.oneclass import (
    bernstein_quantile,
    bernstein_weights,
    fit_minimal_volume,
    minimal_volume_loss,
    refit_base,
    region_log_volume,
)
from cjd_flows.radial import recalibrate_flow, recalibration_report
from cjd_flows.radial.norms import GeneralizedGamma
from cjd_flows.train import evaluate_nll


# ------------------------------------------------------------------ helpers
def _small_flow(d=2, seed=0, base="gg", context_dim=0, dtype=torch.float64):
    torch.manual_seed(seed)
    flow = USFlow((d,), blocks=2, hidden=(16,), base=base, context_dim=context_dim).to(dtype)
    with torch.no_grad():  # non-trivial couplings (the conditioners start at zero)
        for p in flow.bijection.parameters():
            p.add_(0.3 * torch.randn_like(p))
    for m in flow.modules():
        if hasattr(m, "initialized"):
            m.initialized.fill_(True)
    return flow.eval()


def _toy(n, g):
    """Correlated Gaussian plus 5 % uniform outliers."""
    x = torch.randn(n, 2, generator=g) @ torch.tensor([[2.0, 0.0], [1.2, 0.4]])
    out = torch.rand(n // 20, 2, generator=g) * 16 - 8
    return torch.cat([x, out])


class _NoPBase(BaseDistribution):
    """A base without a norm exponent or centre."""

    def __init__(self, d):
        super().__init__()
        self.event_shape = (d,)
        self.w = nn.Parameter(torch.zeros(()))

    def log_prob(self, z):
        return -0.5 * (z**2).sum(-1) + 0 * self.w


@pytest.fixture(scope="module")
def trained():
    """A OneFlow-trained and an MLE-trained flow on the same toy data (shared by several tests)."""
    g = torch.Generator().manual_seed(0)
    x, x_val, x_cal, x_test = _toy(2000, g), _toy(500, g), _toy(1000, g), _toy(4000, g)
    torch.manual_seed(0)
    one = USFlow((2,), blocks=4, hidden=(32,), base="gg")
    gs_before = [p.detach().clone() for m in one.modules() if isinstance(m, GlobalScale) for p in m.parameters()]
    base_before = copy.deepcopy(one.base.state_dict())
    with warnings.catch_warnings():
        warnings.simplefilter("error", LikelihoodNotFittedWarning)  # training never evaluates log_prob
        res = fit_minimal_volume(one, x, x_val, epochs=40, batch_size=500, lr=3e-3, seed=0)
    torch.manual_seed(0)
    mle = USFlow((2,), blocks=4, hidden=(32,), base="gg")
    fit(mle, x, epochs=40, batch_size=500, lr=3e-3, seed=0)
    return dict(one=one, mle=mle, res=res, x=x, x_val=x_val, x_cal=x_cal, x_test=x_test,
                gs_before=gs_before, base_before=base_before)


# --------------------------------------------------------- Bernstein quantile
def test_bernstein_weights_formula_and_normalisation():
    n, a = 12, 0.2
    w = bernstein_weights(n, a)
    ref = torch.tensor([math.comb(n - 1, k - 1) * a ** (k - 1) * (1 - a) ** (n - k) for k in range(1, n + 1)],
                       dtype=torch.float64)
    torch.testing.assert_close(w, ref, rtol=1e-12, atol=1e-15)
    assert float(w.sum()) == pytest.approx(1.0, abs=1e-12)
    assert bernstein_weights(1, 0.3).tolist() == [1.0]


@pytest.mark.parametrize("alpha", [1e-6, 0.05, 0.5, 1 - 1e-6])
def test_bernstein_large_n_float32_finite(alpha):
    w = bernstein_weights(5000, alpha, dtype=torch.float32)
    assert w.dtype == torch.float32 and bool(torch.isfinite(w).all()) and bool((w >= 0).all())
    assert float(w.double().sum()) == pytest.approx(1.0, abs=1e-5)
    r = torch.rand(5000, generator=torch.Generator().manual_seed(0))
    q = bernstein_quantile(r, alpha)
    assert q.dtype == torch.float32 and math.isfinite(float(q)) and 0.0 <= float(q) <= 1.0


def test_bernstein_converges_to_upper_quantile():
    g = torch.Generator().manual_seed(0)
    r = torch.empty(100_000, dtype=torch.float64).exponential_(generator=g)
    q = float(bernstein_quantile(r, 0.05))
    assert q == pytest.approx(-math.log(0.05), abs=0.04)  # the 0.95-quantile of Exp(1), not the 0.05-quantile
    assert q == pytest.approx(float(torch.quantile(r, 0.95)), abs=0.01)


def test_bernstein_permutation_invariance_dim_and_gradient():
    g = torch.Generator().manual_seed(1)
    r = torch.rand(3, 200, dtype=torch.float64, generator=g)
    q = bernstein_quantile(r, 0.1)
    assert q.shape == (3,)
    perm = torch.randperm(200, generator=g)
    torch.testing.assert_close(bernstein_quantile(r[:, perm], 0.1), q, rtol=0, atol=1e-14)
    torch.testing.assert_close(bernstein_quantile(r.T, 0.1, dim=0), q, rtol=0, atol=1e-14)
    rg = r[0].clone().requires_grad_(True)
    bernstein_quantile(rg, 0.1).backward()
    assert int((rg.grad.abs() > 1e-3).sum()) >= 5  # spread over several order statistics
    assert float(rg.grad.sum()) == pytest.approx(1.0, abs=1e-12)  # translation equivariance


def test_bernstein_half_precision_and_errors():
    r = torch.linspace(0, 1, 101)
    assert bernstein_quantile(r.to(torch.bfloat16), 0.5).dtype == torch.bfloat16
    assert float(bernstein_quantile(r, 0.5)) == pytest.approx(0.5, abs=1e-6)
    for bad in (0.0, 1.0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            bernstein_quantile(r, bad)
    with pytest.raises(ValueError):
        bernstein_quantile(torch.zeros(0), 0.1)
    with pytest.raises(ValueError):
        bernstein_quantile(torch.arange(5), 0.1)
    with pytest.raises(ValueError):
        bernstein_weights(0, 0.1)


# ------------------------------------------------------------- region volume
def test_region_log_volume_matches_conformal_region():
    flow = _small_flow()
    x = torch.randn(300, 2, dtype=torch.float64)
    region = ConformalRegion(flow, alpha=0.1).fit(x)
    torch.testing.assert_close(region_log_volume(flow, region.radius), region.log_volume(), rtol=0, atol=1e-12)
    assert float(region_log_volume(flow, 0.0).detach()) == -math.inf
    with pytest.raises(ValueError):
        region_log_volume(flow, -1.0)


@pytest.mark.parametrize("p", [1.0, 2.0, float("inf")])
def test_region_log_volume_monte_carlo(p):
    """Exact volume vs the fraction of a bounding box whose image lies in the latent ball."""
    torch.manual_seed(0)
    flow = _small_flow(base="gg", seed=3)
    flow.base = RadialBase((2,), p=p).double()
    r = 1.3
    region = ConformalRegion(flow, alpha=0.5, p=p)
    region.radius = torch.tensor(r, dtype=torch.float64)
    edge = region.sample(20_000)
    lo, hi = edge.min(0).values - 0.2, edge.max(0).values + 0.2
    u = lo + (hi - lo) * torch.rand(400_000, 2, dtype=torch.float64)
    frac = float((latent_norm_score(flow, u, p=p) <= r).double().mean())
    mc = math.log(frac) + float(torch.log(hi - lo).sum())
    assert float(region_log_volume(flow, r, p).detach()) == pytest.approx(mc, abs=0.02)


def test_loss_is_invariant_to_global_scale():
    flow = _small_flow()
    x = torch.randn(256, 2, dtype=torch.float64)
    scaled = Flow(Chain(flow.bijection, GlobalScale((2,), init=7.3).double()), flow.base)
    torch.testing.assert_close(minimal_volume_loss(scaled, x), minimal_volume_loss(flow, x), rtol=0, atol=1e-10)


def test_loss_value_and_options():
    flow = _small_flow()
    x = torch.randn(400, 2, dtype=torch.float64)
    z = flow.transform(x)
    c = torch.tensor([0.3, -0.2], dtype=torch.float64)
    for p in (1.0, 2.0, float("inf")):
        r = torch.linalg.vector_norm(z - c, ord=p, dim=1)
        expected = region_log_volume(flow, bernstein_quantile(r, 0.1), p) / 2
        got = minimal_volume_loss(flow, x, alpha=0.1, p=p, center=c)
        torch.testing.assert_close(got, expected, rtol=0, atol=1e-12)
    # the base is not part of the loss
    loss = minimal_volume_loss(flow, x)
    loss.backward()
    assert all(q.grad is None for q in flow.base.parameters())


def test_loss_errors_for_bases_without_geometry():
    bij = OrthogonalLinear((2,)).double()
    x = torch.randn(50, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="pass `p`"):
        minimal_volume_loss(Flow(bij, _NoPBase(2).double()), x)
    with pytest.raises(ValueError, match="centre"):
        minimal_volume_loss(Flow(bij, _NoPBase(2).double()), x, p=2.0)
    assert math.isfinite(float(minimal_volume_loss(Flow(bij, _NoPBase(2).double()), x, p=2.0, center=torch.zeros(2))))
    mix = Flow(bij, RadialMixture((2,), n_components=2).double())
    with pytest.raises(ValueError, match="several centres"):
        minimal_volume_loss(mix, x)
    with pytest.raises(ValueError):
        minimal_volume_loss(Flow(bij, StandardNormal((2,)).double()), x, alpha=1.0)


@pytest.mark.parametrize("shape", ["shared", "singleton", "batch"])
def test_loss_with_context(shape):
    flow = _small_flow(context_dim=3)
    x = torch.randn(64, 2, dtype=torch.float64)
    c = torch.randn(3, dtype=torch.float64)
    ctx = {"shared": c, "singleton": c[None], "batch": c.expand(64, 3)}[shape]
    torch.testing.assert_close(minimal_volume_loss(flow, x, ctx), minimal_volume_loss(flow, x, c.expand(64, 3)))


# ------------------------------------------------------------- the fit hook
def _tiny(seed=0):
    torch.manual_seed(seed)
    return USFlow((2,), blocks=2, hidden=(8,), base="gg")


def test_fit_default_behaviour_unchanged_and_hook_equivalent():
    """loss_fn = per-dimension NLL reproduces the default objective step by step."""
    x = torch.randn(256, 2, generator=torch.Generator().manual_seed(0))
    a, b = _tiny(), _tiny()
    ra = fit(a, x, x[:64], epochs=3, batch_size=64, ema_decay=0.9, seed=0, prior_weight=0)
    rb = fit(b, x, x[:64], epochs=3, batch_size=64, ema_decay=0.9, seed=0,
             loss_fn=lambda f, xb, c: -f.log_prob(xb).mean() / 2)
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa, pb, rtol=1e-5, atol=1e-6)
    assert ra.objective == "mle" and rb.objective == "custom" and a.objective == "mle"
    torch.testing.assert_close(torch.tensor(ra.train_losses) / 2, torch.tensor(rb.train_losses), rtol=1e-5, atol=1e-6)
    assert ra.val_losses[-1] == pytest.approx(evaluate_nll(a, x[:64]), rel=1e-6)
    assert len(ra.bits_per_dim(2)) == 3
    with pytest.raises(ValueError, match="bits/dim"):
        rb.bits_per_dim(2)


def test_fit_default_matches_develop_reference():
    """``fit`` with default arguments (MAP prior active) reproduces values recorded before the change.

    The reference numbers were produced by the code at the diff base of this
    change (before the ``loss_fn`` hook) with exactly this call; the
    ``prior_weight=0`` run shows that they depend on the prior term.
    """
    from cjd_flows.train import _prior_modules

    def make():
        torch.manual_seed(0)
        flow = USFlow((2,), blocks=2, hidden=(8,), base="gg").double()
        priors = _prior_modules(flow)
        assert len(priors) == 3  # the default prior_weight resolves to 1
        for m in priors:
            m.prior_scale = 0.01  # a prior that matters (the default scale None gives log_prior = 0)
        return flow

    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 2, generator=g, dtype=torch.float64) @ torch.tensor([[1.5, 0.0], [0.8, 0.5]],
                                                                              dtype=torch.float64)
    kw = dict(epochs=4, batch_size=16, lr=1e-2, ema_decay=0.9, seed=0)
    flow = make()
    res = fit(flow, x, x[:32], **kw)
    assert res.train_losses == pytest.approx(
        [3.297929286956787, 3.195816397666931, 3.179819107055664, 3.1419710516929626], rel=1e-6)
    assert res.val_losses == pytest.approx(
        [3.4448006180178856, 3.4959249766814304, 3.4655228710201182, 3.4351584234661288], rel=1e-6)
    with torch.no_grad():
        assert float(sum(p.sum() for p in flow.parameters())) == pytest.approx(-4.6640825785457976, rel=1e-6)
        assert float(flow.log_prob(x[:5]).sum()) == pytest.approx(-18.705428605811814, rel=1e-6)
        assert [float(m.log_prior()) for m in _prior_modules(flow)] == pytest.approx(
            [-0.27854092995622326, -0.26782008064436086, -0.26117782814077795], rel=1e-5)
    assert res.objective == "mle" and flow.objective == "mle"
    # the reference depends on the prior term: without it the result differs clearly
    no_prior = make()
    fit(no_prior, x, x[:32], prior_weight=0, **kw)
    with torch.no_grad():
        assert float(sum(p.sum() for p in no_prior.parameters())) == pytest.approx(-4.466645454543044, rel=1e-6)


def test_fit_hook_guards():
    x = torch.randn(128, 2)
    with pytest.raises(ValueError, match="prior"):
        fit(_tiny(), x, loss_fn=lambda f, xb, c: f.transform(xb).sum(), prior_weight=1.0)
    with pytest.raises(ValueError, match="compile"):
        fit(_tiny(), x, loss_fn=lambda f, xb, c: f.transform(xb).sum(), compile=True)
    with pytest.raises(ValueError, match="scalar"):
        fit(_tiny(), x, loss_fn=lambda f, xb, c: f.transform(xb), epochs=1)
    with pytest.raises(TypeError):
        fit(_tiny(), x, loss_fn="minimal_volume")
    # the non-finite guard still applies
    with pytest.warns(UserWarning, match="non-finite"):
        res = fit(_tiny(), x, epochs=5, batch_size=16, max_nonfinite=3,
                  loss_fn=lambda f, xb, c: f.transform(xb).sum() * math.nan)
    assert res.aborted and res.steps == 0
    # early stopping on the loss_fn validation value
    res = fit(_tiny(), x, x[:32], epochs=50, batch_size=32, early_stopping_patience=1, lr=1e-9,
              loss_fn=functools.partial(minimal_volume_loss, alpha=0.2))
    assert res.stopped_early and len(res.val_losses) == res.epochs < 50


def test_fit_best_state_ignores_non_finite_validation_loss():
    """Same mistake as review finding 2 (PR #154) in ``fit``: a -inf validation loss is never the best state."""
    x = torch.randn(64, 2)
    calls = {"val": 0}

    def loss(f, xb, c):
        out = minimal_volume_loss(f, xb, c, alpha=0.2)
        if xb.shape[0] == 7:  # the validation batch
            calls["val"] += 1
            if calls["val"] == 2:  # epoch 2: a degenerate (-inf) validation value
                return out * 0 - math.inf
        return out

    res = fit(_tiny(), x, x[:7], epochs=4, batch_size=32, loss_fn=loss, val_batch_size=7)
    assert res.val_losses[1] == -math.inf
    assert res.best_epoch != 2 and math.isfinite(res.best_val_loss)


def test_mle_fit_relabels_flow():
    flow = _tiny()
    flow.objective = "minimal_volume"
    with warnings.catch_warnings():
        warnings.simplefilter("error", LikelihoodNotFittedWarning)  # internal review 3: MLE fit does not warn
        fit(flow, torch.randn(64, 2), torch.randn(32, 2), epochs=1, batch_size=32)
    assert flow.objective == "mle"


def _likelihood_hits(rec):
    return [w for w in rec if issubclass(w.category, LikelihoodNotFittedWarning)]


def test_mle_fit_does_not_warn_or_use_up_the_warning():
    """Internal review 3: the forwards of MLE fit (data init, training, validation) emit nothing."""
    x = torch.randn(64, 2)
    flow = _tiny()  # data-dependent init pending: the data-init forward runs too
    assert any(not bool(m.initialized) for m in flow.modules() if hasattr(m, "initialized"))
    flow.objective = "minimal_volume"
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = fit(flow, x, x[:32], epochs=2, batch_size=32, max_steps=0)  # no update: stays unfitted
        assert res.steps == 0 and flow.objective == "minimal_volume"
        assert not _likelihood_hits(rec)
        flow.log_prob(x)  # the single warning was not consumed by fit
        assert len(_likelihood_hits(rec)) == 1
        # a user callback is not covered by the suppression
        g = _tiny()
        g.objective = "minimal_volume"
        fit(g, x, epochs=1, batch_size=32, callback=lambda info: bool(info["flow"].log_prob(x[:4]) is None))
        assert len(_likelihood_hits(rec)) == 2 and g.objective == "mle"
    # the suppression context is left also when fit raises
    from cjd_flows.core import _LIKELIHOOD_WARNING_SUPPRESSED

    bad = _tiny()
    bad.objective = "minimal_volume"
    with pytest.raises(RuntimeError):
        fit(bad, torch.randn(64, 3), epochs=1, batch_size=32)  # wrong data dimension: the forward raises
    assert _LIKELIHOOD_WARNING_SUPPRESSED.get() is False


def test_warning_rearmed_when_objective_is_set_again(tmp_path):
    """Internal review 1: the once-per-instance state does not go stale."""
    x = torch.randn(64, 2)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        flow = _tiny()
        flow.objective = "minimal_volume"
        flow.log_prob(x)
        flow.log_prob(x)
        assert len(_likelihood_hits(rec)) == 1
        fit(flow, x, epochs=1, batch_size=32)  # MLE: relabelled "mle"
        assert flow.objective == "mle"
        fit_minimal_volume(flow, x, epochs=1, batch_size=32, alpha=0.1)
        assert flow.objective == "minimal_volume"
        flow.log_prob(x)
        assert len(_likelihood_hits(rec)) == 2  # warns again for the new unfitted phase
        flow.log_prob(x)
        assert len(_likelihood_hits(rec)) == 2
        # a deepcopy of a flow that has warned is a new instance and warns once itself
        twin = copy.deepcopy(flow)
        twin.log_prob(x)
        twin.log_prob(x)
        assert len(_likelihood_hits(rec)) == 3
        flow.log_prob(x)  # the original stays silent
        assert len(_likelihood_hits(rec)) == 3
        # io.load of an unfitted file into a model that has already warned
        other = _small_flow()
        other.objective = "minimal_volume"
        path = save(other, tmp_path / "f.pt")
        m = _small_flow()
        m.objective = "minimal_volume"
        m.log_prob(x.double())
        assert len(_likelihood_hits(rec)) == 4
        load(path, model=m).log_prob(x.double())
        assert len(_likelihood_hits(rec)) == 5
    # the property behaves as an attribute: hasattr, default, and modules pickled with a plain attribute
    fresh = _tiny()
    assert hasattr(fresh, "objective") and fresh.objective == "mle" and "_objective" not in fresh.__dict__
    fresh.__dict__["objective"] = "minimal_volume"  # as in a module pickled before it was a property
    assert fresh.objective == "minimal_volume" and not likelihood_is_fitted(fresh)
    fresh.objective = "mle"
    assert fresh.objective == "mle" and likelihood_is_fitted(fresh)


def test_mle_fit_without_successful_update_keeps_objective():
    """Review finding 1: no relabelling to "mle" before a likelihood update has succeeded."""
    x = torch.randn(64, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LikelihoodNotFittedWarning)
        flow = _tiny()
        flow.objective = "minimal_volume"
        res = fit(flow, x, x[:32], epochs=2, batch_size=32, max_steps=0)
        assert res.steps == 0 and flow.objective == "minimal_volume"
        with pytest.raises(ValueError, match="allow_unfitted_likelihood"):
            evaluate_nll(flow, x)
        # every step rejected by the non-finite guard
        flow = _tiny()
        flow.objective = "minimal_volume"
        with pytest.warns(UserWarning, match="non-finite"):
            res = fit(flow, torch.full((64, 2), math.nan), epochs=2, batch_size=16, max_nonfinite=3)
        assert res.aborted and res.steps == 0 and flow.objective == "minimal_volume"


# ------------------------------------------------------ fit_minimal_volume
def test_fit_minimal_volume_coverage_volume_and_state(trained):
    one, mle, x = trained["one"], trained["mle"], trained["x"]
    assert one.objective == "minimal_volume" and trained["res"].objective == "minimal_volume"
    assert trained["res"].val_losses and trained["res"].steps > 0
    s = latent_norm_score(one, x)
    inside = float((s <= bernstein_quantile(s, 0.05)).double().mean())
    assert inside == pytest.approx(0.95, abs=0.01)
    # smaller (1 - alpha) region than the MLE flow on the same data
    v_one = float(region_log_volume(one, torch.quantile(s, 0.95)))
    v_mle = float(region_log_volume(mle, torch.quantile(latent_norm_score(mle, x), 0.95)))
    assert v_one < v_mle
    # GlobalScale frozen (and unfrozen again), base untouched
    gs = [m for m in one.modules() if isinstance(m, GlobalScale)]
    assert gs and all(q.requires_grad for m in gs for q in m.parameters())
    for q, q0 in zip((q for m in gs for q in m.parameters()), trained["gs_before"]):
        assert torch.equal(q.detach(), q0)
    for k, v in one.base.state_dict().items():
        assert torch.equal(v, trained["base_before"][k])


def test_pipeline_conformal_coverage(trained):
    region = ConformalRegion(trained["one"], alpha=0.05).fit(trained["x_cal"])
    assert empirical_coverage(region, trained["x_test"]) >= 0.95 - 0.02
    assert math.isfinite(float(region.log_volume()))


def _scale_grad(flow, x, center=None):
    flow.zero_grad()
    minimal_volume_loss(flow, x, alpha=0.1, center=center).backward()
    return [float(m.log_scale.grad) for m in flow.modules() if isinstance(m, GlobalScale)]


def test_global_scale_frozen_only_where_loss_is_invariant():
    """Review finding 2: freeze a GlobalScale only at the end of the chain and with zero centre."""
    x = torch.randn(256, 2, generator=torch.Generator().manual_seed(1)) * 2 + 1
    # USFlow: [..., Shift, GlobalScale]; zero centre -> its gradient is only rounding (frozen, see the
    # trained fixture test)
    assert abs(_scale_grad(_tiny().double(), x.double())[0]) < 1e-10
    # nonzero centre: a genuine direction (non-zero gradient), not frozen, and trained
    for set_loc in (True, False):
        flow = _tiny()
        c = torch.tensor([1.5, -0.5])
        if set_loc:
            flow.base.loc.data.copy_(c)
        kw = {} if set_loc else {"center": c}
        assert abs(_scale_grad(copy.deepcopy(flow), x, kw.get("center"))[0]) > 1e-4
        s0 = [m for m in flow.modules() if isinstance(m, GlobalScale)][0].log_scale.detach().clone()
        fit_minimal_volume(flow, x, epochs=3, batch_size=128, alpha=0.1, lr=1e-2, **kw)
        assert not torch.equal([m for m in flow.modules() if isinstance(m, GlobalScale)][0].log_scale.detach(), s0)
    # a GlobalScale followed by a nonlinear coupling: not invariant, not frozen, trained
    inner = _tiny()
    flow = Flow(Chain(GlobalScale((2,), init=0.7), *list(inner.bijection)[:-1]), RadialBase((2,)))
    first = flow.bijection[0]
    s0 = first.log_scale.detach().clone()
    fit_minimal_volume(flow, x, epochs=3, batch_size=128, alpha=0.1, lr=1e-2)
    assert not torch.equal(first.log_scale.detach(), s0)
    # the selection rule itself
    from cjd_flows.oneclass import _invariant_global_scales

    usflow = _tiny()
    assert _invariant_global_scales(usflow, torch.zeros(2)) == [m for m in usflow.modules() if isinstance(m, GlobalScale)]
    assert _invariant_global_scales(usflow, torch.tensor([0.0, 1.0])) == []
    assert _invariant_global_scales(flow, torch.zeros(2)) == []


def test_fit_minimal_volume_argument_checks():
    x = torch.randn(64, 2)
    with pytest.raises(ValueError):
        fit_minimal_volume(_tiny(), x, alpha=0.0)
    with pytest.raises(TypeError):
        fit_minimal_volume(_tiny(), x, loss_fn=lambda *a: 0)
    with pytest.raises(ValueError, match="pass `p`"):
        fit_minimal_volume(Flow(OrthogonalLinear((2,)), _NoPBase(2)), x)
    with pytest.warns(UserWarning, match="batch_size"):
        fit_minimal_volume(_tiny(), x, batch_size=10, alpha=0.05, epochs=1)


def test_fit_minimal_volume_failure_before_first_step_keeps_objective():
    """Internal review 2: a fit that raises before any training step does not relabel the flow."""
    x = torch.randn(64, 2)
    failing = [
        (TypeError, dict(epochs=1, batch_size=32, epoch=3)),  # unknown keyword
        (ValueError, dict(epochs=1, batch_size=128, drop_last=True)),  # no complete batch
        (ValueError, dict(epochs=1, batch_size=32, prior_weight=1.0)),
        (ValueError, dict(epochs=1, batch_size=32, restore="ema")),
    ]
    for exc, kw in failing:
        flow = _tiny()
        sd = copy.deepcopy(flow.state_dict())
        with pytest.raises(exc):
            fit_minimal_volume(flow, x, alpha=0.1, **kw)
        assert flow.objective == "mle" and "_objective" not in flow.__dict__
        for k, v in flow.state_dict().items():
            assert torch.equal(v, sd[k])
        assert all(q.requires_grad for q in flow.parameters())
        assert math.isfinite(evaluate_nll(flow, x))  # the intact MLE likelihood is still accepted
    # a previous non-default label and its warning state are restored exactly
    flow = _tiny()
    flow.objective = "minimal_volume+refit_base"
    with pytest.raises(TypeError):
        fit_minimal_volume(flow, x, epochs=1, batch_size=32, epoch=3)
    assert flow.objective == "minimal_volume+refit_base"
    flow = _small_flow()
    flow.objective = "minimal_volume"
    with pytest.warns(LikelihoodNotFittedWarning):
        flow.log_prob(x.double())
    with pytest.raises(TypeError):
        fit_minimal_volume(flow, x.double(), epochs=1, batch_size=32, epoch=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", LikelihoodNotFittedWarning)
        flow.log_prob(x.double())  # already warned before: still silent
    # an exception after training started keeps the label (the weights have changed)
    flow = _tiny()

    def stop(info):
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        fit_minimal_volume(flow, x, epochs=2, batch_size=32, alpha=0.1, callback=stop)
    assert flow.objective == "minimal_volume"
    assert all(q.requires_grad for q in flow.parameters())


def _initialised_tiny(x):
    flow = _tiny()
    fit(flow, x, epochs=1, batch_size=32)  # runs the data-dependent init; stays "mle"
    assert flow.objective == "mle"
    return flow


def test_fit_minimal_volume_without_successful_step_keeps_objective():
    """Re-review 1: the label follows successful optimizer steps, not training forwards."""
    x = torch.randn(64, 2)

    def check_unchanged(flow, sd):
        assert flow.objective == "mle" and "_objective" not in flow.__dict__
        for k, v in flow.state_dict().items():
            assert torch.equal(v, sd[k])
        assert all(q.requires_grad for q in flow.parameters())
        assert math.isfinite(evaluate_nll(flow, x))

    # max_steps=0: returns without a step
    flow = _initialised_tiny(x)
    sd = copy.deepcopy(flow.state_dict())
    res = fit_minimal_volume(flow, x, epochs=1, batch_size=32, alpha=0.1, max_steps=0)
    assert res.steps == 0 and res.restored_steps == 0 and res.objective == "minimal_volume"
    check_unchanged(flow, sd)
    # every step non-finite: aborted without an update
    flow = _initialised_tiny(x)
    sd = copy.deepcopy(flow.state_dict())
    with pytest.warns(UserWarning, match="aborting"):
        res = fit_minimal_volume(flow, torch.full((64, 2), float("nan")), epochs=1, batch_size=32, alpha=0.1,
                                 max_nonfinite=2)
    assert res.aborted and res.steps == 0
    check_unchanged(flow, sd)
    # the first training forward raises on an initialised flow (no pending data init)
    flow = _initialised_tiny(x)
    sd = copy.deepcopy(flow.state_dict())
    with pytest.raises(RuntimeError):
        fit_minimal_volume(flow, torch.randn(64, 3), epochs=1, batch_size=32, alpha=0.1)
    check_unchanged(flow, sd)
    # one successful step does relabel, and restored_steps counts it
    flow = _initialised_tiny(x)
    res = fit_minimal_volume(flow, x, epochs=1, batch_size=32, alpha=0.1, max_steps=1)
    assert res.steps == 1 and res.restored_steps == 1 and flow.objective == "minimal_volume"


def test_fit_minimal_volume_setup_error_after_data_init_restores_label():
    """Re-review 2: an error after data init restores the label; only the data init changed the weights."""
    x = torch.randn(64, 2)
    flow = _tiny()
    with pytest.raises(ValueError):
        fit_minimal_volume(flow, x, epochs=1, batch_size=32, alpha=0.1, lr=-1.0, seed=0)  # torch.optim: lr < 0
    assert flow.objective == "mle" and "_objective" not in flow.__dict__
    assert all(q.requires_grad for q in flow.parameters())
    # the weights equal those after the (objective-independent) data init alone, as documented
    ref = _tiny()
    fit(ref, x, epochs=1, batch_size=32, max_steps=0, seed=0)
    assert not torch.equal(flow.state_dict()["bijection.bijections.5.shift"], _tiny().state_dict()["bijection.bijections.5.shift"])
    for k, v in flow.state_dict().items():
        assert torch.allclose(v, ref.state_dict()[k])


def _record_batch_sizes(monkeypatch):
    import cjd_flows.oneclass as oc

    sizes = []

    def rec(flow, x, context=None, **kw):
        if flow.training:
            sizes.append(x.shape[0])
        return minimal_volume_loss(flow, x, context, **kw)

    monkeypatch.setattr(oc, "minimal_volume_loss", rec)
    return sizes


def test_fit_minimal_volume_drops_incomplete_last_batch(monkeypatch):
    """N = k * batch_size + m: no training step on the m trailing points (n * alpha < 1)."""
    sizes = _record_batch_sizes(monkeypatch)
    x = torch.randn(1010, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = fit_minimal_volume(_tiny(), x, x[:100], epochs=2, batch_size=1000, alpha=0.05)
    assert set(sizes) == {1000} and res.steps == 2
    # fewer points than batch_size: one full-data batch, nothing dropped
    sizes.clear()
    fit_minimal_volume(_tiny(), x[:500], epochs=2, batch_size=1000, alpha=0.05)
    assert set(sizes) == {500}
    # keeping the trailing batch explicitly (or via a DataLoader) warns about its size
    sizes.clear()
    with pytest.warns(UserWarning, match="batch of 10 points"):
        fit_minimal_volume(_tiny(), x, epochs=1, batch_size=1000, alpha=0.05, drop_last=False)
    assert set(sizes) == {10, 1000}
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x), batch_size=1000, shuffle=True)
    with pytest.warns(UserWarning, match="batch of 10 points"):
        fit_minimal_volume(_tiny(), loader, epochs=1, alpha=0.05)
    with pytest.raises(ValueError, match="no complete batch"):
        fit(_tiny(), x[:10], batch_size=64, drop_last=True)


def test_fit_minimal_volume_batch_warning_uses_sampler_length(monkeypatch):
    """Review finding 1 (PR #154): the epoch size of a DataLoader is its sampler length, not the dataset length."""
    sizes = _record_batch_sizes(monkeypatch)
    ds = torch.utils.data.TensorDataset(torch.randn(2000, 2))
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=1010)
    loader = torch.utils.data.DataLoader(ds, batch_size=1000, sampler=sampler)
    with pytest.warns(UserWarning, match="batch of 10 points"):
        fit_minimal_volume(_tiny(), loader, epochs=1, alpha=0.05)
    assert set(sizes) == {10, 1000}
    # a sampler drawing more points than the dataset holds: 2 full batches, no warning
    small =torch.utils.data.TensorDataset(torch.randn(500, 2))
    loader = torch.utils.data.DataLoader(small, batch_size=1000,
                                         sampler=torch.utils.data.RandomSampler(small, True, num_samples=2000))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit_minimal_volume(_tiny(), loader, epochs=1, alpha=0.05)


def test_fit_minimal_volume_with_batch_context():
    torch.manual_seed(0)
    flow = USFlow((2,), blocks=2, hidden=(8,), base="gg", context_dim=1)
    x, c = torch.randn(128, 2), torch.rand(128, 1)
    ds = torch.utils.data.TensorDataset(x, c)
    res = fit_minimal_volume(flow, ds, ds, epochs=2, batch_size=64, batch_context=True, alpha=0.1)
    assert res.steps == 4 and all(math.isfinite(v) for v in res.val_losses)


# ------------------------------------------------------------ likelihood use
def test_warning_exactly_once_per_instance():
    flow = _small_flow()
    x = torch.randn(10, 2, dtype=torch.float64)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        flow.log_prob(x)
        assert not [w for w in rec if issubclass(w.category, LikelihoodNotFittedWarning)]
        flow.objective = "minimal_volume"
        flow.log_prob(x)
        flow(x)
        flow.log_prob(x)
        other = copy.deepcopy(_small_flow())
        other.objective = "minimal_volume"
        other.log_prob(x)
    hits = [w for w in rec if issubclass(w.category, LikelihoodNotFittedWarning)]
    assert len(hits) == 2  # once for each instance
    msg = str(hits[0].message)
    for phrase in ("normalised", "ranking", "latent norm", "not fitted", "NLL", "bits/dim", "refit_base"):
        assert phrase in msg


def test_nll_reports_refuse_without_override():
    flow = _small_flow()
    flow.objective = "minimal_volume"
    x = torch.randn(50, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="allow_unfitted_likelihood"):
        evaluate_nll(flow, x)
    with pytest.raises(ValueError):
        recalibration_report(flow, flow, x)
    with pytest.warns(LikelihoodNotFittedWarning):
        assert math.isfinite(evaluate_nll(flow, x, allow_unfitted_likelihood=True))
    rec = recalibrate_flow(flow, x)
    assert rec.objective == "minimal_volume"  # f is unchanged
    with pytest.raises(ValueError):
        recalibration_report(_small_flow(), rec, x)
    with pytest.warns(LikelihoodNotFittedWarning):  # a new instance warns once itself
        assert recalibration_report(flow, rec, x, allow_unfitted_likelihood=True).n == 50
    assert not likelihood_is_fitted(flow)
    check_likelihood_fitted(flow, "x", allow_unfitted_likelihood=True)
    flow.objective = "minimal_volume+refit_base"
    assert likelihood_is_fitted(flow) and math.isfinite(evaluate_nll(flow, x))


def test_anomaly_scores_refuse_base_dependent_scores_of_unfitted_flow():
    from cjd_flows.export import export_module
    from cjd_flows.scores import anomaly_scores

    flow = _small_flow()
    x = torch.randn(40, 2, dtype=torch.float64)
    full = anomaly_scores(flow, x)
    assert set(full) == {"nll", "latent_norm", "typicality", "hdr", "hdr_tail"}
    flow.objective = "minimal_volume"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = anomaly_scores(flow, x)  # default: only the trained score, no likelihood use
        assert set(s) == {"latent_norm"}
        torch.testing.assert_close(s["latent_norm"], full["latent_norm"])
        assert set(anomaly_scores(flow, x, kinds=("latent_norm",))) == {"latent_norm"}
    for kind in ("nll", "typicality", "hdr", "hdr_tail"):
        with pytest.raises(ValueError, match="allow_unfitted_likelihood"):
            anomaly_scores(flow, x, kinds=(kind, "latent_norm"))
    s = anomaly_scores(flow, x, allow_unfitted_likelihood=True)
    assert set(s) == set(full)
    flow.objective = "minimal_volume+refit_base"
    assert set(anomaly_scores(flow, x)) == set(full)
    # the other paths that bypass Flow.log_prob warn too
    for use in (lambda f: f.latent_log_prob(x), lambda f: export_module(f, "log_prob")):
        f = _small_flow()
        f.objective = "minimal_volume"
        with pytest.warns(LikelihoodNotFittedWarning):
            use(f)


@pytest.mark.parametrize("objective", ["minimal_volume", "minimal_volume+refit_base"])
def test_objective_survives_save_load(tmp_path, objective):
    flow = _small_flow()
    flow.objective = objective
    path = save(flow, tmp_path / "f.pt")
    assert load_metadata(path)["objective"] == objective
    assert load(path).objective == objective
    assert load(path, model=_small_flow()).objective == objective
    # a file without the field (written before it existed) loads as "mle"
    payload = torch.load(path, weights_only=True)
    del payload["objective"]
    torch.save(payload, tmp_path / "old.pt")
    supplied = _small_flow()
    supplied.objective = "minimal_volume"
    assert load(tmp_path / "old.pt", model=supplied).objective == "mle"
    assert load_metadata(tmp_path / "old.pt")["objective"] == "mle"
    payload["objective"] = 3
    torch.save(payload, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="objective"):
        load(tmp_path / "bad.pt")


# ------------------------------------------------------------------ refit_base
def test_refit_base_improves_heldout_nll(trained):
    flow = copy.deepcopy(trained["one"])
    x_fit, x_test = trained["x_cal"], trained["x_test"]
    with pytest.warns(LikelihoodNotFittedWarning):
        before = evaluate_nll(flow, x_test, allow_unfitted_likelihood=True)
    bij = copy.deepcopy(flow.bijection.state_dict())
    res = refit_base(flow, x_fit)
    assert res.objective == flow.objective == "minimal_volume+refit_base"
    assert res.nll_after <= res.nll_before and res.n == x_fit.shape[0]
    after = evaluate_nll(flow, x_test)  # allowed now
    assert after <= before
    for k, v in flow.bijection.state_dict().items():
        assert torch.equal(v, bij[k])
    with warnings.catch_warnings():
        warnings.simplefilter("error", LikelihoodNotFittedWarning)
        flow.log_prob(x_test[:5])


def test_refit_base_fixed_center_keeps_latents_and_norm_ordering():
    flow = _small_flow()
    flow.objective = "minimal_volume"
    g = torch.Generator().manual_seed(0)
    x = 1.5 * torch.randn(500, 2, dtype=torch.float64, generator=g)
    # points with equal latent norm
    u = torch.randn(20, 2, dtype=torch.float64, generator=g)
    xs = flow.generate(1.7 * u / u.norm(dim=1, keepdim=True)).detach()
    z0 = flow.transform(xs).detach()
    loc0 = flow.base.loc.clone()
    norm0 = copy.deepcopy(flow.base.norm.state_dict())
    refit_base(flow, x, steps=200, lr=5e-2)
    assert any(not torch.equal(v, norm0[k]) for k, v in flow.base.norm.state_dict().items())
    assert torch.equal(flow.transform(xs).detach(), z0)
    assert torch.equal(flow.base.loc, loc0)
    lp = flow.log_prob(xs).detach()
    torch.testing.assert_close(lp, lp[:1].expand(20), rtol=0, atol=1e-9)


def test_refit_base_center():
    flow = Flow(OrthogonalLinear((2,), init_std=0.0).double(), RadialBase((2,)).double())
    flow.objective = "minimal_volume"
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2000, 2, dtype=torch.float64, generator=g) + torch.tensor([1.0, -0.5], dtype=torch.float64)
    fixed = copy.deepcopy(flow)
    r_fixed = refit_base(fixed, x, steps=300, lr=5e-2)
    r_free = refit_base(flow, x, refit_center=True, steps=300, lr=5e-2)
    torch.testing.assert_close(flow.base.loc, torch.tensor([1.0, -0.5], dtype=torch.float64), rtol=0, atol=0.1)
    assert r_free.nll_after < r_fixed.nll_after
    assert isinstance(flow.base.loc, torch.Tensor) and not isinstance(flow.base.loc, nn.Parameter)


def test_refit_base_context_and_float32():
    flow = _small_flow(context_dim=3, dtype=torch.float32)
    flow.objective = "minimal_volume"
    x = torch.randn(100, 2)
    c = torch.randn(3)
    results = []
    for ctx in (c, c[None], c.expand(100, 3)):
        f = copy.deepcopy(flow)
        torch.manual_seed(0)  # same mini-batches
        results.append(refit_base(f, x, ctx, steps=20, batch_size=32).nll_after)
    assert results[0] == pytest.approx(results[1], rel=1e-6) and results[0] == pytest.approx(results[2], rel=1e-5)
    with pytest.raises(ValueError, match="context"):
        refit_base(copy.deepcopy(flow), x, c.expand(7, 3))


def test_refit_base_converts_inputs_to_flow_dtype():
    """Review finding 3: inputs and context are converted per batch before ``transform``."""
    flow = _small_flow(context_dim=3)  # float64
    flow.objective = "minimal_volume"
    x, c = torch.randn(100, 2), torch.randn(100, 3)  # float32
    a, b = copy.deepcopy(flow), copy.deepcopy(flow)
    torch.manual_seed(0)
    ra = refit_base(a, x, c, steps=10, batch_size=32)
    torch.manual_seed(0)
    rb = refit_base(b, x.double(), c.double(), steps=10, batch_size=32)
    assert ra.nll_after == pytest.approx(rb.nll_after, rel=1e-6)
    assert ra.nll_before == pytest.approx(rb.nll_before, rel=1e-6)


def test_anomaly_scores_use_training_geometry():
    """Review finding 4: ``latent_norm`` can be computed in the p / centre used for training."""
    from cjd_flows.scores import anomaly_scores, one_class_protocol

    flow = Flow(OrthogonalLinear((2,), init_std=0.0).double(), RadialBase((2,)).double())  # identity, p = 2
    flow.objective = "minimal_volume"
    x = torch.tensor([[3.0, 0.0], [2.0, 2.0]], dtype=torch.float64)
    l2 = anomaly_scores(flow, x)["latent_norm"]
    assert l2[0] > l2[1]  # 3 > sqrt(8)
    l1 = anomaly_scores(flow, x, p=1)["latent_norm"]
    torch.testing.assert_close(l1, torch.tensor([3.0, 4.0], dtype=torch.float64))  # opposite ranking
    c = torch.tensor([1.0, 0.0])
    torch.testing.assert_close(anomaly_scores(flow, x, p=1, center=c)["latent_norm"],
                               torch.tensor([2.0, 3.0], dtype=torch.float64))
    torch.testing.assert_close(anomaly_scores(flow, x, center=c)["latent_norm"],
                               latent_norm_score(flow, x, center=c))
    # one_class_protocol scores with the p / centre passed to fit_minimal_volume
    seen = {}

    def train_fn(f, data, **kw):
        seen.update(kw)
        f.objective = "minimal_volume"

    x_in = torch.tensor([[3.0, 0.0]] * 4, dtype=torch.float64)
    x_out = torch.tensor([[2.0, 2.0]] * 4, dtype=torch.float64)
    make = lambda _: Flow(OrthogonalLinear((2,), init_std=0.0).double(), RadialBase((2,)).double())  # noqa: E731
    res = one_class_protocol([0], make, lambda _: (x_in, x_in, x_out), {"p": 1}, kinds=("latent_norm",),
                             train_fn=train_fn)
    assert seen == {"p": 1} and res[0]["latent_norm"]["auroc"] == 1.0
    res = one_class_protocol([0], make, lambda _: (x_in, x_in, x_out), {}, kinds=("latent_norm",),
                             train_fn=train_fn)
    assert res[0]["latent_norm"]["auroc"] == 0.0  # L2 ranks them the other way


def test_refit_base_errors_and_mle_label():
    x = torch.randn(30, 2, dtype=torch.float64)
    bij = OrthogonalLinear((2,)).double()
    with pytest.raises(ValueError, match="RadialBase"):
        refit_base(Flow(bij, StandardNormal((2,)).double()), x)
    with pytest.raises(ValueError, match="RadialBase"):
        refit_base(Flow(bij, RadialMixture((2,), n_components=2).double()), x)
    with pytest.raises(ValueError, match="no learnable parameters"):
        refit_base(Flow(bij, RadialBase.gaussian((2,)).double()), x)
    flow = Flow(bij, RadialBase((2,), norm=GeneralizedGamma(2, 2.0)).double())
    for kw in ({"steps": -1}, {"steps": 0}, {"lr": 0.0}, {"lr": math.inf}, {"batch_size": 0}, {"eval_every": 0}):
        with pytest.raises(ValueError):
            refit_base(flow, x, **kw)
    with pytest.raises(ValueError):
        refit_base(flow, x[:0])
    assert refit_base(flow, x, steps=5).objective == "mle"  # an MLE flow stays "mle"


@pytest.mark.parametrize("value", [-math.inf, math.inf, math.nan])
def test_refit_base_refuses_non_finite_nll(value):
    """Review finding 2 (PR #154): finite latents with a non-finite log-profile are not marked as refitted."""
    flow = _small_flow()
    flow.objective = "minimal_volume"
    norm0 = copy.deepcopy(flow.base.norm.state_dict())
    loc0 = flow.base.loc.clone()
    params = list(flow.base.norm.parameters())

    def bad_profile(r):  # e.g. overflow of the norm law; keeps the parameters in the graph
        return torch.full_like(r, value) + 0.0 * sum(q.sum() for q in params)

    flow.base.norm.log_profile = bad_profile
    x = torch.randn(50, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="finite NLL"):
        refit_base(flow, x, steps=10, eval_every=2)
    assert flow.objective == "minimal_volume" and not likelihood_is_fitted(flow)
    del flow.base.norm.log_profile
    for k, v in flow.base.norm.state_dict().items():
        assert torch.equal(v, norm0[k])
    assert torch.equal(flow.base.loc, loc0)


@pytest.mark.parametrize("value", [math.inf, math.nan])
def test_refit_base_non_finite_initial_nll_warns(value):
    """Internal review: a non-finite initial NLL (nan, or -inf from a diverging density) followed by finite
    states keeps the best finite state, warns, and reports fields consistently."""
    flow = _small_flow()
    flow.objective = "minimal_volume"
    orig = flow.base.norm.log_profile
    calls = {"n": 0}

    def first_call_bad(r):  # only the initial mean_nll sees the non-finite value
        calls["n"] += 1
        out = orig(r)
        return out + value if calls["n"] == 1 else out

    flow.base.norm.log_profile = first_call_bad
    x = torch.randn(50, 2, dtype=torch.float64)
    with pytest.warns(RuntimeWarning, match="initial NLL"):
        res = refit_base(flow, x, steps=10, eval_every=2)
    del flow.base.norm.log_profile
    before_expected = -math.inf if value == math.inf else math.nan
    assert (math.isnan(res.nll_before) and math.isnan(before_expected)) or res.nll_before == before_expected
    assert math.isfinite(res.nll_after)
    assert res.objective == "minimal_volume+refit_base" == flow.objective
    # the kept state is the reported one
    assert evaluate_nll(flow, x) == pytest.approx(res.nll_after, rel=1e-9, abs=1e-9)


def _first_call_offset(flow, value):
    orig = flow.base.norm.log_profile
    calls = {"n": 0}

    def first_call_bad(r):
        calls["n"] += 1
        out = orig(r)
        return out + value if calls["n"] == 1 else out

    flow.base.norm.log_profile = first_call_bad


def test_refit_base_plus_inf_initial_nll_no_warning():
    """Re-review: an initial NLL of +inf (density 0 at a latent) is improved upon by any finite state, so
    nll_after <= nll_before holds and no warning claiming otherwise is emitted."""
    flow = _small_flow()
    flow.objective = "minimal_volume"
    _first_call_offset(flow, -math.inf)
    x = torch.randn(50, 2, dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = refit_base(flow, x, steps=10, eval_every=2)
    del flow.base.norm.log_profile
    assert res.nll_before == math.inf
    assert math.isfinite(res.nll_after) and res.nll_after <= res.nll_before
    assert res.objective == "minimal_volume+refit_base" == flow.objective
    assert evaluate_nll(flow, x) == pytest.approx(res.nll_after, rel=1e-9, abs=1e-9)


def test_refit_base_warning_as_error_after_labelling():
    """Re-review: with RuntimeWarning turned into an error, the refitted base is already labelled when the
    warning is raised, so base state and objective stay consistent."""
    flow = _small_flow()
    flow.objective = "minimal_volume"
    _first_call_offset(flow, math.nan)
    x = torch.randn(50, 2, dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="initial NLL"):
            refit_base(flow, x, steps=10, eval_every=2)
    del flow.base.norm.log_profile
    assert flow.objective == "minimal_volume+refit_base"


def test_refit_base_finite_initial_nll_no_warning():
    flow = _small_flow()
    flow.objective = "minimal_volume"
    x = torch.randn(50, 2, dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = refit_base(flow, x, steps=10, eval_every=2)
    assert math.isfinite(res.nll_before) and res.nll_after <= res.nll_before
