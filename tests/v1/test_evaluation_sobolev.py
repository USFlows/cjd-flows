"""Sobolev tests of directional uniformity (Rayleigh, Bingham), effect sizes and the spherical-symmetry test."""

import math

import numpy as np
import pytest
import torch

pytest.importorskip("scipy")
pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")

from scipy import stats  # noqa: E402

import cjd_flows.evaluation as evaluation  # noqa: E402
from cjd_flows import Flow, RadialBase, StandardNormal, USFlow  # noqa: E402
from cjd_flows.core import Identity  # noqa: E402
from cjd_flows.evaluation import RadialFlowEvaluator  # noqa: E402


def _ev(latents, p=2.0, norm_distribution=None):
    """Evaluator on given centred latents (bypasses the flow)."""
    latents = torch.as_tensor(latents)
    ev = object.__new__(RadialFlowEvaluator)
    ev.latents = latents
    ev.p = p
    ev.device = "cpu"
    ev.dim = latents.shape[1]
    ev.loc = torch.zeros(latents.shape[1], dtype=latents.dtype)
    ev.norm_distribution = norm_distribution
    return ev


def _gaussian_norm(d):
    return RadialBase.gaussian((d,)).norm.double()


def _uniform_dirs(rng, b, n, d):
    g = rng.standard_normal((b, n, d))
    return g / np.linalg.norm(g, axis=-1, keepdims=True)


def _batched_stats(v):
    """Rayleigh and Bingham statistics of a batch of samples ``(B, n, D)``, straight from the definitions."""
    _, n, d = v.shape
    vbar = v.mean(axis=1)
    rayleigh = d * n * np.sum(vbar**2, axis=1)
    s = np.einsum("bid,bie->bde", v, v) / n
    tr_s2 = np.einsum("bde,bed->b", s, s)
    bingham = n * d * (d + 2) / 2 * (tr_s2 - 1 / d)
    return rayleigh, bingham


# ------------------------------------------------------------------ statistics
def test_statistics_match_definitions_on_both_paths(monkeypatch):
    rng = np.random.default_rng(0)
    for n, d in [(40, 7), (7, 40)]:  # scatter path (D <= n) and Gram path (D > n)
        z = rng.standard_normal((n, d)) * np.linspace(0.5, 2.0, d) + 0.3
        v = z / np.linalg.norm(z, axis=1, keepdims=True)
        r_ref, q_ref = _batched_stats(v[None])
        # Rayleigh as the double sum (D/n) sum_{i,j} v_i'v_j
        assert np.isclose(d / n * np.sum(v @ v.T), r_ref[0])
        ev = _ev(z)
        assert np.isclose(ev.rayleigh_test(method="chi2")[0], r_ref[0], rtol=1e-12)
        assert np.isclose(ev.bingham_test(method="chi2")[0], q_ref[0], rtol=1e-12)
        # Gram matrix in many small blocks gives the same value
        monkeypatch.setattr(evaluation, "_CHUNK_ELEMENTS", 3 * n)
        assert np.isclose(ev.bingham_test(method="chi2")[0], q_ref[0], rtol=1e-12)
        monkeypatch.undo()


def test_float32_latents_are_processed_in_float64():
    # tr(S^2) - 1/D cancels badly in float32 for large D; the statistic must
    # not depend on the precision the latents are stored in
    rng = np.random.default_rng(1)
    z32 = torch.as_tensor(rng.standard_normal((60, 3000)), dtype=torch.float32)
    q32 = _ev(z32).bingham_test(method="pearson3")
    q64 = _ev(z32.double()).bingham_test(method="pearson3")
    assert np.isfinite(q32[0]) and q32[0] == pytest.approx(q64[0], rel=1e-12)
    assert q32[1] == pytest.approx(q64[1], rel=1e-9)
    es32 = _ev(z32).directional_effect_sizes(n_null=0)
    es64 = _ev(z32.double()).directional_effect_sizes(n_null=0)
    for key in ("mean_direction_sq", "anisotropy_cv2", "worst_direction"):
        assert es32[key] == pytest.approx(es64[key], rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("factor", [1e-200, 1e200, 1e-300, 1e300])
def test_tiny_and_huge_finite_latents(factor):
    # the unscaled squared L2 norm underflows to 0 / overflows to inf for such
    # finite latents; directions are scale invariant, so every directional
    # result must equal that of the unit-scale latents, and the radial part
    # must see the true (finite, nonzero) norms instead of raising
    rng = np.random.default_rng(3)
    z = rng.standard_normal((40, 5)) * np.linspace(0.5, 2.0, 5) + 0.2
    ev, ev_scaled = _ev(z), _ev(z * factor)
    for method in ("chi2", "pearson3"):
        assert ev_scaled.rayleigh_test(method=method) == pytest.approx(ev.rayleigh_test(method=method), rel=1e-9)
        assert ev_scaled.bingham_test(method=method) == pytest.approx(ev.bingham_test(method=method), rel=1e-9)
    es, es_scaled = ev.directional_effect_sizes(n_null=0), ev_scaled.directional_effect_sizes(n_null=0)
    for key in ("mean_direction_sq", "anisotropy_cv2", "worst_direction"):
        assert es_scaled[key] == pytest.approx(es[key], rel=1e-9, abs=1e-12)
    assert ev_scaled._latent_norms() == pytest.approx(np.linalg.norm(z, axis=1) * factor, rel=1e-9)
    assert _ev(z * factor, p=1.0)._latent_norms() == pytest.approx(np.abs(z).sum(axis=1) * factor, rel=1e-9)
    ev_scaled.norm_distribution = _gaussian_norm(5)
    res = ev_scaled.test_spherical_symmetry(seed=0)  # raised before the fix
    assert res["rejected"] and 0 <= res["p_value"] <= 1


def test_large_gram_uses_iterative_eigensolver(monkeypatch):
    rng = np.random.default_rng(2)
    v = _uniform_dirs(rng, 1, 30, 50)[0]
    dense = evaluation._top_scatter_eigenvalue(v)
    monkeypatch.setattr(evaluation, "_DENSE_EIGEN_MAX", 10)
    assert evaluation._top_scatter_eigenvalue(v) == pytest.approx(dense, rel=1e-8)
    assert dense == pytest.approx(np.linalg.eigvalsh(v.T @ v / 30)[-1], rel=1e-10)


# ------------------------------------------------------- derived null moments
@pytest.mark.parametrize("n,d", [(10, 5), (6, 30), (40, 2)])
def test_exact_null_moments_by_monte_carlo(n, d):
    """Mean, variance and third central moment of R and Q under uniformity (derived, not in the papers)."""
    rng = np.random.default_rng(3)
    r, q = _batched_stats(_uniform_dirs(rng, 40_000, n, d))
    for x, (mean, var, k3) in [
        (r, evaluation._rayleigh_null_moments(n, d)),
        (q, evaluation._bingham_null_moments(n, d)),
    ]:
        c = x - x.mean()
        b = len(x)
        assert abs(x.mean() - mean) < 5 * x.std() / math.sqrt(b)
        assert abs(np.mean(c**2) - var) < 5 * np.std(c**2) / math.sqrt(b)
        assert abs(np.mean(c**3) - k3) < 5 * np.std(c**3) / math.sqrt(b)
    assert evaluation._rayleigh_null_moments(n, d)[1] == pytest.approx(2 * d * (n - 1) / n)
    df = (d - 1) * (d + 2) / 2
    assert evaluation._bingham_null_moments(n, d)[:2] == pytest.approx((df, 2 * df * (n - 1) / n))


# -------------------------------------------------------------------- size
@pytest.mark.parametrize(
    "n,d,methods",
    [
        (50, 3, ("auto", "chi2", "pearson3")),
        (200, 50, ("chi2", "pearson3")),
        (40, 200, ("chi2", "normal", "pearson3")),
        (100, 500, ("chi2", "normal", "pearson3")),
    ],
)
@pytest.mark.parametrize("test", ["rayleigh_test", "bingham_test"])
def test_analytic_p_values_have_correct_size(n, d, methods, test):
    reps = 2000
    rng = np.random.default_rng(n * 1000 + d)
    p = {method: np.empty(reps) for method in methods}
    for i in range(reps):
        ev = _ev(rng.standard_normal((n, d)))  # identity flow, StandardNormal base
        for method in methods:
            p[method][i] = getattr(ev, test)(method=method)[1]
    tol = 3.3 * math.sqrt(0.05 * 0.95 / reps)
    for method in methods:
        assert abs(np.mean(p[method] < 0.05) - 0.05) < tol, (method, np.mean(p[method] < 0.05))
        assert stats.kstest(p[method], "uniform").pvalue > 1e-3, method


@pytest.mark.parametrize("n,d", [(5, 30), (20, 50)])
def test_pearson3_is_calibrated_for_small_n_and_large_d(n, d):
    # the two-moment approximations are liberal here (Bingham: about 1.6 % at the 1 % level)
    rng = np.random.default_rng(4)
    r, q = _batched_stats(_uniform_dirs(rng, 6000, n, d))
    for x, moments in [
        (r, evaluation._rayleigh_null_moments(n, d)),
        (q, evaluation._bingham_null_moments(n, d)),
    ]:
        p = np.array([evaluation._sobolev_p_value(t, moments, "pearson3") for t in x])
        for alpha in (0.05, 0.01):
            assert abs(np.mean(p < alpha) - alpha) < 3.3 * math.sqrt(alpha * (1 - alpha) / len(p))


def _lp_radial(rng, p, size):
    """Exactly Lp-radial latents for p in {1, 2, inf}."""
    if p == 2:
        return rng.standard_normal(size)
    if p == 1:
        return rng.laplace(size=size)
    return rng.uniform(-1.0, 1.0, size=size)  # uniform on the cube: L-infinity radial


@pytest.mark.parametrize("p", [2.0, 1.0, math.inf])
@pytest.mark.parametrize("n,d", [(50, 3), (20, 60)])  # scatter path and Gram path
def test_monte_carlo_p_values_are_exact(n, d, p):
    rng = np.random.default_rng(5 + n + d)
    reps = 300
    p_r, p_b = np.empty(reps), np.empty(reps)
    for i in range(reps):
        ev = _ev(_lp_radial(rng, p, (n, d)), p=p)
        p_r[i] = ev.rayleigh_test(method="mc", n_mc=99, seed=rng)[1]
        p_b[i] = ev.bingham_test(method="mc", n_mc=99, seed=rng)[1]
    tol = 3.3 * math.sqrt(0.05 * 0.95 / reps)
    for pv in (p_r, p_b):
        assert abs(np.mean(pv <= 0.05) - 0.05) < tol
        # uniform on {1/100, ..., 1}: at most 0.01 away from U(0, 1) in KS distance
        assert stats.kstest(pv, "uniform").pvalue > 1e-3


def test_auto_uses_monte_carlo_for_small_n():
    # the three-moment approximation is liberal for tiny samples (review of #148)
    rng = np.random.default_rng(15)
    n, d = 3, 2
    r, q = _batched_stats(_uniform_dirs(rng, 200_000, n, d))
    for x, moments in [(r, evaluation._rayleigh_null_moments(n, d)), (q, evaluation._bingham_null_moments(n, d))]:
        a = moments[2] / (4 * moments[1])
        nu = moments[1] / (2 * a * a)
        p = stats.chi2.sf((x - moments[0]) / a + nu, nu)
        assert np.mean(p < 0.05) > 0.065
    # so "auto" falls back to the exact Monte-Carlo p-value below n = 20 ...
    for size in [(3, 2), (19, 5), (10, 300)]:
        ev = _ev(rng.standard_normal(size))
        for test in (ev.rayleigh_test, ev.bingham_test):
            assert test(n_mc=99, seed=1) == test(method="mc", n_mc=99, seed=1)
    # ... and keeps the analytic one from n = 20 on
    ev = _ev(rng.standard_normal((20, 5)))
    assert ev.bingham_test() == ev.bingham_test(method="pearson3")
    # the default has the right size for tiny samples
    reps = 1000
    rej = np.zeros(2)
    for _ in range(reps):
        ev = _ev(rng.standard_normal((n, d)))
        rej += [ev.rayleigh_test(n_mc=99, seed=rng)[1] <= 0.05, ev.bingham_test(n_mc=99, seed=rng)[1] <= 0.05]
    assert np.all(np.abs(rej / reps - 0.05) < 3.3 * math.sqrt(0.05 * 0.95 / reps))


def test_monte_carlo_is_reproducible_and_auto_uses_it_for_p_not_2():
    rng = np.random.default_rng(6)
    ev = _ev(rng.laplace(size=(200, 3)), p=1.0)
    p_auto = ev.bingham_test(n_mc=199, seed=0)
    assert p_auto == ev.bingham_test(method="mc", n_mc=199, seed=0)  # same seed, same p-value
    assert p_auto[1] in {k / 200 for k in range(1, 201)}  # (1 + #{null >= stat}) / (n_mc + 1)
    # the null samples have the base's direction law
    np.random.seed(0)
    v = ev._null_directions(20000, 3, np.random.default_rng(0))
    ref = rng.laplace(size=(20000, 3))
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    assert stats.ks_2samp(np.abs(v[:, 0]), np.abs(ref[:, 0])).pvalue > 1e-3
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)


def test_null_directions_for_small_p_are_finite():
    # p = 0.01, D = 1000: the Lp-unit coordinates are about 1e-300 and their
    # squared L2 norm underflows to 0 (review of #155); the null directions
    # must be generated in log space
    ev = _ev(np.ones((4, 1000)), p=0.01)
    v = ev._null_directions(30, 1000, np.random.default_rng(0))
    assert np.isfinite(v).all() and np.allclose(np.linalg.norm(v, axis=1), 1.0)
    # same law as the (finite) direct simulation where that does not underflow
    ev2 = _ev(np.ones((4, 5)), p=0.3)
    a = ev2._null_directions(20000, 5, np.random.default_rng(1))
    b = ev2._simulate_lp_directions(20000, 5, np.random.default_rng(2))
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    assert stats.ks_2samp(np.abs(a[:, 0]), np.abs(b[:, 0])).pvalue > 1e-3
    # exactly null latents are not rejected with the minimal Monte-Carlo p-value
    null = _ev(ev._null_directions(20, 1000, np.random.default_rng(3)), p=0.01)
    for test in (null.rayleigh_test, null.bingham_test):
        stat, p_value = test(method="mc", n_mc=99, seed=4)
        assert np.isfinite(stat) and p_value > 0.05
    es = null.directional_effect_sizes(n_null=5, seed=5)
    assert all(np.isfinite(es[k]) for k in ("shift_null", "anisotropy_cv_null", "worst_direction_null"))


@pytest.mark.parametrize("n", [21, 50, 101])
@pytest.mark.parametrize("p", [2.0, 1.0])
def test_auto_rayleigh_is_exact_in_one_dimension(n, p):
    # D = 1: the directions are signs; the continuous approximations are not
    # calibrated for this discrete law (pearson3: 7.8 % at the 5 % level for
    # n = 21, review of #155). Exact null rejection rate by enumeration.
    pmf = stats.binom.pmf(np.arange(n + 1), n, 0.5)
    p_auto = np.empty(n + 1)
    for k in range(n + 1):  # k positive latents
        z = np.where(np.arange(n) < k, 1.0, -1.0)[:, None] * 0.7
        p_auto[k] = _ev(z, p=p).rayleigh_test()[1]
        assert p_auto[k] == pytest.approx(stats.binomtest(k, n, 0.5).pvalue, rel=1e-9)
    for alpha in (0.05, 0.01):
        assert np.sum(pmf[p_auto <= alpha]) <= alpha
    if n == 21:  # the analytic approximation the default used before
        z = np.where(np.arange(n) < 15, 1.0, -1.0)[:, None]  # sign imbalance 9
        assert _ev(z).rayleigh_test(method="pearson3")[1] < 0.05 < _ev(z).rayleigh_test()[1]


def test_rayleigh_does_not_build_second_moment_matrices(monkeypatch):
    # Rayleigh only needs the direction sum: O(nD), also per Monte-Carlo replicate (review of #155)
    rng = np.random.default_rng(18)
    ev = _ev(rng.standard_normal((30, 400)))
    ev1 = _ev(rng.laplace(size=(30, 400)), p=1.0)
    expected = [ev.rayleigh_test(method=m, n_mc=19, seed=0) for m in ("auto", "pearson3", "chi2", "normal", "mc")]
    expected.append(ev1.rayleigh_test(n_mc=19, seed=0))

    def forbidden(*args, **kwargs):
        raise AssertionError("second-moment matrix built for the Rayleigh test")

    # the s2 helper, and the combined (s1, s2) helper the tests once used
    for name in ("_inner_sq_sum", "_sobolev_sums"):
        monkeypatch.setattr(evaluation, name, forbidden, raising=False)
    got = [ev.rayleigh_test(method=m, n_mc=19, seed=0) for m in ("auto", "pearson3", "chi2", "normal", "mc")]
    got.append(ev1.rayleigh_test(n_mc=19, seed=0))
    assert got == expected


# ------------------------------------------------------------------- power
def test_rayleigh_detects_shift_and_bingham_detects_anisotropy():
    rng = np.random.default_rng(7)
    n, d = 500, 10
    shifted = rng.standard_normal((n, d))
    shifted[:, 0] += 0.3
    assert _ev(shifted).rayleigh_test()[1] < 1e-3

    scale = np.ones(d)
    scale[0] = 2.0
    assert _ev(rng.standard_normal((n, d)) * scale).bingham_test()[1] < 1e-6
    # Rayleigh is blind to centred anisotropy: rejection at the nominal rate
    reps = 400
    rej = np.mean([_ev(rng.standard_normal((n, d)) * scale).rayleigh_test()[1] < 0.05 for _ in range(reps)])
    assert rej < 0.05 + 3.3 * math.sqrt(0.05 * 0.95 / reps)


@pytest.mark.parametrize("stretch,reject", [(1.0, False), (2.0, True)])
def test_bingham_agrees_with_binned_test_in_2d(stretch, reject):
    flow = USFlow((2,), blocks=2, hidden=(16,), base="gaussian", p=2.0).double().eval()
    torch.manual_seed(0)
    np.random.seed(0)
    with torch.no_grad():
        z = flow.base.sample((600,))
        z[:, 0] *= stretch
        x = flow.bijection.inverse(z)
    ev = RadialFlowEvaluator(flow, x)
    p_bingham = ev.bingham_test()[1]
    p_binned = ev.binned_uniformity_test(n_bins=4)[1]
    assert (p_bingham < 0.01) == reject and (p_binned < 0.01) == reject


# ------------------------------------------------------------ effect sizes
def _axis_latents(rng, n, w_plus, w_minus):
    """Latents ``r * (+-e_k)`` with ``P(+e_k) = w_plus[k]``, ``P(-e_k) = w_minus[k]``."""
    d = len(w_plus)
    probs = np.concatenate([w_plus, w_minus])
    idx = rng.choice(2 * d, size=n, p=probs)
    z = np.zeros((n, d))
    z[np.arange(n), idx % d] = np.where(idx < d, 1.0, -1.0) * rng.chisquare(d, size=n) ** 0.5
    return z


def test_effect_sizes_are_unbiased():
    rng = np.random.default_rng(8)
    reps, n, d = 600, 40, 6
    # uniform directions: both unbiased estimates have mean 0
    es = [_ev(rng.standard_normal((n, d))).directional_effect_sizes(n_null=0) for _ in range(reps)]
    for key in ("mean_direction_sq", "anisotropy_cv2"):
        x = np.array([e[key] for e in es])
        assert abs(x.mean()) < 4 * x.std() / math.sqrt(reps), key
        # the reported exact null standard deviation matches the spread
        assert x.std() == pytest.approx(es[0][key + "_null_sd"], rel=0.15), key
    assert es[0]["mean_direction_sq_null_sd"] == pytest.approx(math.sqrt(2 / (d * n * (n - 1))))
    # known law on the coordinate axes: E v = w+ - w-, E vv' = diag(w+ + w-)
    w_plus = np.array([0.25, 0.1, 0.1, 0.05, 0.05, 0.05])
    w_minus = np.array([0.05, 0.1, 0.1, 0.05, 0.05, 0.05])
    mean_sq_true = np.sum((w_plus - w_minus) ** 2)
    cv2_true = d * np.sum((w_plus + w_minus) ** 2) - 1
    es = [_ev(_axis_latents(rng, n, w_plus, w_minus)).directional_effect_sizes(n_null=0) for _ in range(reps)]
    for key, true in (("mean_direction_sq", mean_sq_true), ("anisotropy_cv2", cv2_true)):
        x = np.array([e[key] for e in es])
        assert abs(x.mean() - true) < 4 * x.std() / math.sqrt(reps), key
    assert es[0]["anisotropy_cv"] == pytest.approx(math.sqrt(max(es[0]["anisotropy_cv2"], 0)))
    assert es[0]["shift"] == pytest.approx(math.sqrt(d * max(es[0]["mean_direction_sq"], 0)))


@pytest.mark.parametrize("p", [2.0, 1.0])
def test_square_root_effect_sizes_have_null_references(p):
    # shift and anisotropy_cv are truncated square roots: biased upward under
    # H0, strongly for large D (review of #148); the null means absorb the bias
    rng = np.random.default_rng(16)
    reps, n, d = 300, 100, 1000
    es = [_ev(_lp_radial(rng, p, (n, d)), p=p).directional_effect_sizes(n_null=0) for _ in range(reps)]
    shift, cv = np.array([e["shift"] for e in es]), np.array([e["anisotropy_cv"] for e in es])
    assert shift.mean() > 0.15 and cv.mean() > 0.03  # far from the "about 0" a user would expect
    ref = _ev(_lp_radial(rng, p, (n, d)), p=p).directional_effect_sizes(n_null=300, seed=0)
    assert ref["shift_null"] == pytest.approx(shift.mean(), rel=0.2)
    assert ref["anisotropy_cv_null"] == pytest.approx(cv.mean(), rel=0.2)
    cv2 = np.array([e["anisotropy_cv2"] for e in es])
    assert ref["anisotropy_cv2_null_sd"] == pytest.approx(cv2.std(), rel=0.3)
    none = _ev(_lp_radial(rng, p, (n, d)), p=p).directional_effect_sizes(n_null=0)
    assert math.isnan(none["shift_null"]) and math.isnan(none["anisotropy_cv_null"])
    assert math.isnan(none["anisotropy_cv2_null_sd"]) == (p != 2)


def test_effect_sizes_of_gaussian_shift_and_anisotropy():
    rng = np.random.default_rng(9)
    n, d = 4000, 50
    z = rng.standard_normal((n, d))
    z[:, 0] += 0.5
    assert _ev(z).directional_effect_sizes(n_null=0)["shift"] == pytest.approx(0.5, rel=0.05)
    # half the coordinates with standard deviation 1.2: for large D, E vv' is
    # about diag(s^2) / sum(s^2), whose eigenvalues {1.44, 1} (each half) have CV 0.22 / 1.22
    d = 200
    scale = np.where(np.arange(d) < d // 2, 1.2, 1.0)
    es = _ev(rng.standard_normal((n, d)) * scale).directional_effect_sizes(n_null=0)
    assert es["anisotropy_cv"] == pytest.approx(0.22 / 1.22, rel=0.1)
    assert abs(es["mean_direction_sq"]) < 1e-3


def test_worst_direction_and_null_reference():
    rng = np.random.default_rng(10)
    n, d = 200, 50
    es = _ev(rng.standard_normal((n, d))).directional_effect_sizes(n_null=20, seed=0)
    # biased upward under H0, close to the Marchenko-Pastur edge; the null reference absorbs the bias
    assert es["worst_direction"] > 1.5
    assert es["worst_direction_null"] == pytest.approx((1 + math.sqrt(d / n)) ** 2, rel=0.1)
    assert es["worst_direction_ratio"] == pytest.approx(1.0, abs=0.1)
    # one direction with twice the variance stands out
    z = rng.standard_normal((5000, 10))
    z[:, 0] *= 2.0
    es = _ev(z).directional_effect_sizes(n_null=5, seed=0)
    assert es["worst_direction_ratio"] > 2.0
    assert math.isnan(_ev(z).directional_effect_sizes(n_null=0)["worst_direction_null"])


# ------------------------------------------------------ spherical symmetry
def _radial_latents(rng, n, d, norm_scale=1.0, dir_scale=None):
    g = rng.standard_normal((n, d))
    if dir_scale is not None:
        g = g * dir_scale
    v = g / np.linalg.norm(g, axis=1, keepdims=True)
    return v * rng.chisquare(d, size=(n, 1)) ** 0.5 * norm_scale


def test_spherical_symmetry_components():
    rng = np.random.default_rng(11)
    n, d = 400, 8
    ok = _ev(_radial_latents(rng, n, d), norm_distribution=_gaussian_norm(d)).test_spherical_symmetry(seed=0)
    assert ok["radial_method"] == "ks" and not ok["rejected"]
    assert set(ok["effect_sizes"]) >= {"shift", "anisotropy_cv", "worst_direction"}

    # right directions, wrong norm law: rejected through the radial part
    res = _ev(_radial_latents(rng, n, d, norm_scale=1.3), norm_distribution=_gaussian_norm(d)).test_spherical_symmetry()
    assert res["rejected"] and res["radial_p_value"] < 1e-6 and res["direction_p_value"] > 0.01

    # right norm law, anisotropic directions: rejected through the directional part
    dir_scale = np.ones(d)
    dir_scale[0] = 2.0
    ev = _ev(_radial_latents(rng, n, d, dir_scale=dir_scale), norm_distribution=_gaussian_norm(d))
    res = ev.test_spherical_symmetry(direction="bingham")
    assert res["rejected"] and res["radial_p_value"] > 0.01 and res["direction_p_value"] < 1e-6
    assert res["rayleigh"] is None and res["bingham"][1] == res["direction_p_value"]
    # Fisher's method with 4 degrees of freedom
    fisher = -2 * (math.log(res["radial_p_value"]) + math.log(res["direction_p_value"]))
    assert res["statistic"] == pytest.approx(fisher)
    assert res["p_value"] == pytest.approx(stats.chi2.sf(fisher, 4))
    both = ev.test_spherical_symmetry()
    assert both["direction_p_value"] == pytest.approx(min(1.0, 2 * min(both["rayleigh"][1], both["bingham"][1])))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_spherical_symmetry_one_dimensional(dtype):
    # D = 1: Bingham is undefined (v v' = 1); the default drops it, without a
    # Bonferroni factor, and reports the direction actually used
    rng = np.random.default_rng(21)
    z = torch.as_tensor(rng.standard_normal((101, 1)), dtype=dtype)
    ev = _ev(z, norm_distribution=_gaussian_norm(1))
    res = ev.test_spherical_symmetry(seed=0)
    assert res["direction"] == "rayleigh" and res["bingham"] is None
    assert res["rayleigh"] == ev.rayleigh_test()
    assert res["direction_p_value"] == res["rayleigh"][1]  # no Bonferroni factor
    fisher = -2 * (math.log(res["radial_p_value"]) + math.log(res["direction_p_value"]))
    assert res["statistic"] == pytest.approx(fisher)
    assert math.isfinite(res["p_value"]) and not res["rejected"]
    assert res["effect_sizes"]["dim"] == 1
    assert ev.test_spherical_symmetry(direction="rayleigh", seed=0)["direction_p_value"] == res["direction_p_value"]
    # an explicit Bingham request still raises
    with pytest.raises(ValueError, match="D >= 2"):
        ev.test_spherical_symmetry(direction="bingham")
    # a clear mean direction (all latents positive) is rejected through Rayleigh
    shifted = _ev(z.abs() + 0.5, norm_distribution=_gaussian_norm(1)).test_spherical_symmetry(seed=0)
    assert shifted["direction"] == "rayleigh" and shifted["direction_p_value"] < 1e-20 and shifted["rejected"]


def test_spherical_symmetry_size():
    rng = np.random.default_rng(12)
    reps, n, d = 400, 100, 5
    norm_d = _gaussian_norm(d)
    rej = np.mean(
        [
            _ev(_radial_latents(rng, n, d), norm_distribution=norm_d).test_spherical_symmetry(n_null=0)["rejected"]
            for _ in range(reps)
        ]
    )
    assert rej < 0.05 + 3.3 * math.sqrt(0.05 * 0.95 / reps)  # conservative with the Bonferroni directional part


def test_spherical_symmetry_size_for_l1_base():
    # p != 2: "auto" uses Monte-Carlo directional p-values; the L1 norm of
    # i.i.d. Laplace coordinates is Gamma(D, 1)
    rng = np.random.default_rng(17)
    reps, n, d = 200, 60, 4
    norm_d = torch.distributions.Gamma(torch.tensor(float(d), dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64))
    res = [
        _ev(rng.laplace(size=(n, d)), p=1.0, norm_distribution=norm_d).test_spherical_symmetry(
            n_mc=99, n_null=0, seed=rng
        )
        for _ in range(reps)
    ]
    assert all(r["radial_method"] == "ks" for r in res)
    assert all(r["rayleigh"][1] in {k / 100 for k in range(1, 101)} for r in res)  # Monte-Carlo grid
    rej = np.mean([r["rejected"] for r in res])
    assert rej < 0.05 + 3.3 * math.sqrt(0.05 * 0.95 / reps)


def test_spherical_symmetry_without_cdf_uses_two_sample_ks():
    class SampleOnly(torch.distributions.Distribution):
        arg_constraints = {}

        def __init__(self):
            super().__init__(validate_args=False)

        def sample(self, sample_shape=()):
            return torch.distributions.Chi2(torch.tensor(4.0, dtype=torch.float64)).sample(sample_shape).sqrt()

    torch.manual_seed(0)
    rng = np.random.default_rng(13)
    res = _ev(_radial_latents(rng, 300, 4), norm_distribution=SampleOnly()).test_spherical_symmetry(n_samples=2000)
    assert res["radial_method"] == "ks_2samp" and 0 <= res["p_value"] <= 1


def test_flows_subtract_the_base_centre():
    # identity flow, RadialBase with an off-origin centre: the latents are radial around loc
    torch.manual_seed(0)
    loc = torch.full((6,), 3.0, dtype=torch.float64)
    base = RadialBase.gaussian((6,)).double()
    base.loc.copy_(loc)
    flow = Flow(Identity(), base).double()
    x = flow.sample(500)
    ev = RadialFlowEvaluator(flow, x)
    res = ev.test_spherical_symmetry(seed=0)
    assert not res["rejected"] and res["effect_sizes"]["shift"] < 0.3
    # a StandardNormal base is L2-radial with a chi(D) norm law
    flow = Flow(Identity(), StandardNormal((6,))).double()
    res = RadialFlowEvaluator(flow, torch.randn(500, 6, dtype=torch.float64)).test_spherical_symmetry(seed=0)
    assert res["radial_method"] == "ks" and not res["rejected"]
    # a trained-model style flow with a Gaussian base
    flow = USFlow((4,), blocks=2, hidden=(16,), base="gaussian", p=2.0).double().eval()
    with torch.no_grad():
        x = flow.sample(500)
    assert not RadialFlowEvaluator(flow, x).test_spherical_symmetry(seed=0)["rejected"]


# ------------------------------------------------------------------ errors
def test_errors():
    rng = np.random.default_rng(14)
    z = rng.standard_normal((50, 4))
    zero = z.copy()
    zero[3] = 0.0
    ev0 = _ev(zero, norm_distribution=_gaussian_norm(4))
    for call in (ev0.rayleigh_test, ev0.bingham_test, ev0.directional_effect_sizes, ev0.test_spherical_symmetry):
        with pytest.raises(ValueError):
            call()
    with pytest.raises(ValueError):
        _ev(np.full((5, 4), np.nan)).rayleigh_test()
    ev1 = _ev(z, p=1.0)
    for method in ("chi2", "normal", "pearson3"):
        with pytest.raises(ValueError):
            ev1.rayleigh_test(method=method)
        with pytest.raises(ValueError):
            ev1.bingham_test(method=method)
    ev = _ev(z, norm_distribution=_gaussian_norm(4))
    with pytest.raises(ValueError):
        ev.rayleigh_test(method="nope")
    for n_mc in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            ev.bingham_test(method="mc", n_mc=n_mc)
    with pytest.raises(ValueError):
        ev.directional_effect_sizes(n_null=-1)
    with pytest.raises(ValueError):
        ev.test_spherical_symmetry(direction="nope")
    for alpha in (0.0, 1.0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            ev.test_spherical_symmetry(alpha=alpha)
    with pytest.raises(ValueError):
        _ev(z[:1]).rayleigh_test()  # a single latent
    one_d = _ev(z[:, :1])
    assert 0 <= one_d.rayleigh_test()[1] <= 1
    with pytest.raises(ValueError):
        one_d.bingham_test()  # needs D >= 2
