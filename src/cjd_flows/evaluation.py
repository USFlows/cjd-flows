"""Latent-space diagnostics for flows with an Lp-radial base distribution.

:class:`RadialFlowEvaluator` maps data to the latent space of a trained flow
and checks how well the latents match the radial structure of the base:

* **norm distribution**: Wasserstein distance and Kolmogorov-Smirnov test
  between the latent norms ``||z - loc||_p`` and the base norm law; QQ, PP and
  KDE plots;
* **radiality**: sign symmetry of the coordinates and uniformity of the
  normalized absolute latents on the simplex (L1 bases), binned directional
  uniformity, and a permutation HSIC test of norm/direction independence;
* **directional uniformity** for any dimension: the Rayleigh (mean direction)
  and Bingham (anisotropy) Sobolev tests of the L2 directions, effect sizes
  of the directional deviation, and a combined spherical-symmetry test
  (radial KS test and directional test merged by Fisher's method);
* **density alignment**: scatter plots of the negative log-likelihood against
  latent norms, and of learned against reference log-probabilities.

Mismatches in the norm diagnostics tell over- from under-approximation of the
density level sets (latent norms too large / too small compared to the base).

Works with v1 flows (:class:`~cjd_flows.Flow` with a
:class:`~cjd_flows.RadialBase` or :class:`~cjd_flows.StandardNormal` base) and
with the pyro-based 0.9 flows (``base_distribution`` and ``backward``).
Needs the ``eval`` extra (``pip install "cjd-flows[eval]"``).
"""

from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np
import torch

try:
    import matplotlib.pyplot as plt
    import scipy.stats as stats
    from scipy.special import logsumexp
    from scipy.stats import binom, binomtest, chi2, ks_2samp, norm, wasserstein_distance, wilcoxon
    from sklearn.neighbors import KernelDensity
except ImportError as e:  # pragma: no cover - depends on the environment
    raise ImportError('cjd_flows.evaluation needs the "eval" extra: pip install "cjd-flows[eval]"') from e

__all__ = ["RadialFlowEvaluator"]

_PLOT_RC = {
    "text.usetex": False,
    "font.size": 14,
    "axes.labelsize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
}


def _plot_context():
    """Plot style for the diagnostics, without changing the global matplotlib state."""
    import matplotlib

    return matplotlib.rc_context({**plt.style.library["ggplot"], **_PLOT_RC})


def _radial_parts(flow):
    """``(p, norm_distribution, loc, to_latent)`` of a v1 or 0.9 flow, or ``None`` entries if unknown."""
    base = getattr(flow, "base", None)
    if base is not None and hasattr(flow, "transform"):  # v1 Flow
        from cjd_flows.core import StandardNormal
        from cjd_flows.radial import RadialBase

        if isinstance(base, RadialBase):
            return base.p, base.norm, base.loc, flow.transform
        if isinstance(base, StandardNormal):
            # standard normal = L2-radial with a chi(d) norm law
            gauss = RadialBase.gaussian(base.event_shape)
            return 2.0, gauss.norm, gauss.loc, flow.transform
        return None, None, None, flow.transform
    # pyro-based 0.9 flow
    bd = getattr(flow, "base_distribution", None)
    p = getattr(bd, "p", None)
    norm_distribution = getattr(bd, "norm_distribution", None)
    loc = getattr(bd, "loc", None)
    return p, norm_distribution, loc, flow.backward


Seed = Optional[Union[int, np.random.Generator]]
_SOBOLEV_METHODS =("auto", "pearson3", "chi2", "normal", "mc")
_CHUNK_ELEMENTS = 2**22  # entries of one block of the Gram matrix (32 MiB in float64)
_DENSE_EIGEN_MAX = 2048  # largest min(n, D) for a dense eigendecomposition
# below this sample size "auto" uses the exact Monte-Carlo p-value also for
# p = 2: the three-moment approximation is liberal for very small n (about
# 7 % at the 5 % level for n = 3, D = 2; 5.3 % for n = 10)
_AUTO_MC_BELOW_N = 20


def _unit_directions(latents: np.ndarray) -> np.ndarray:
    """L2 directions ``z / ||z||_2`` of centred latents ``(n, D)``, in float64.

    Each row is first divided by its largest absolute coordinate: the squared
    L2 norm of an unscaled row underflows to 0 for tiny finite latents
    (``[3e-200, 4e-200]``) and overflows to ``inf`` for huge ones
    (``[3e200, 4e200]``). The direction is scale invariant, so the rescaling
    does not change it; after it every row has norm in ``[1, sqrt(D)]``.
    """
    z = np.asarray(latents, dtype=np.float64)
    if not np.isfinite(z).all():
        raise ValueError("Directional tests need finite latents")
    scale = np.max(np.abs(z), axis=1, keepdims=True)
    if not (scale > 0).all():
        raise ValueError("Directional tests need nonzero latents (a latent lies at the centre)")
    z = z / scale
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def _direction_sum_sq(v: np.ndarray) -> float:
    """``s1 = ||sum_i v_i||^2 = sum_{i,j} v_i'v_j`` of unit vectors ``v`` ``(n, D)``, in ``O(nD)``."""
    total = v.sum(axis=0)
    return float(total @ total)


def _inner_sq_sum(v: np.ndarray) -> float:
    """``s2 = sum_{i,j} (v_i'v_j)^2`` of unit vectors ``v`` ``(n, D)``, in ``O(nD min(n, D))``.

    ``s2 = ||V'V||_F^2 = ||VV'||_F^2``: the ``D x D`` scatter matrix is used
    if ``D <= n``, otherwise the Gram matrix in row blocks of at most
    ``_CHUNK_ELEMENTS`` entries, so memory stays ``O(min(n, D)^2)`` resp.
    ``O(nD)``.
    """
    n, d = v.shape
    if d <= n:
        s2 = float(np.sum(np.square(v.T @ v)))
    else:
        rows = max(1, _CHUNK_ELEMENTS // n)
        s2 = 0.0
        for start in range(0, n, rows):
            s2 += float(np.sum(np.square(v[start:start + rows] @ v.T)))
    return s2


def _top_scatter_eigenvalue(v: np.ndarray) -> float:
    """Largest eigenvalue of ``S = V'V / n`` (equal to that of the Gram matrix ``VV' / n``)."""
    n, d = v.shape
    if min(n, d) <= _DENSE_EIGEN_MAX:
        m = v.T @ v if d <= n else v @ v.T
        return float(np.linalg.eigvalsh(m)[-1]) / n
    from scipy.sparse.linalg import LinearOperator, eigsh

    op = LinearOperator((d, d), matvec=lambda x: v.T @ (v @ x), dtype=np.float64)
    return float(eigsh(op, k=1, which="LA", v0=np.full(d, d**-0.5), return_eigenvectors=False)[0]) / n


def _rayleigh_statistic(v: np.ndarray) -> float:
    """Rayleigh statistic ``R = (D/n) sum_{i,j} v_i'v_j = D n ||v_bar||^2``, in ``O(nD)``."""
    n, d = v.shape
    return d * _direction_sum_sq(v) / n


def _bingham_statistic(v: np.ndarray) -> float:
    """Bingham statistic ``Q = n D (D+2)/2 (tr S^2 - 1/D)`` with ``n^2 tr S^2 = s2``."""
    n, d = v.shape
    return d * (d + 2) / (2.0 * n) * (_inner_sq_sum(v) - n * n / d)


def _sign_rayleigh_p_value(v: np.ndarray) -> float:
    """Exact p-value of the Rayleigh test for ``D = 1``.

    In one dimension the directions are signs ``+-1``, i.i.d. symmetric under
    every radial law, and ``R = S^2 / n`` with ``S = sum_i v_i = 2B - n``,
    ``B ~ Bin(n, 1/2)``. The p-value ``P(|S'| >= |S|)`` is the two-sided
    binomial sign-test p-value; no continuous approximation is calibrated for
    this discrete law.
    """
    n = v.shape[0]
    s = int(round(abs(float(v.sum()))))
    if s == 0:
        return 1.0
    upper = (n + s) // 2  # n + s is even
    return float(min(1.0, binom.sf(upper - 1, n, 0.5) + binom.cdf(n - upper, n, 0.5)))


def _rayleigh_null_moments(n: int, d: int) -> tuple:
    """Exact ``(df, variance, third central moment)`` of ``R`` under uniformity.

    ``R = D + (2D/n) U`` with the degenerate U-statistic ``U = sum_{i<j} v_i'v_j``:
    ``E (v'w)^2 = 1/D`` and ``E[(u'v)(v'w)(w'u)] = 1/D^2``, the only
    non-vanishing terms of ``E U^2`` and ``E U^3``.
    """
    return float(d), 2.0 * d * (n - 1) / n, 8.0 * d * (n - 1) * (n - 2) / (n * n)


def _bingham_eh2(d: int) -> float:
    """``E h^2`` of the Bingham kernel ``h = (v'w)^2 - 1/D`` for independent uniform ``v, w``."""
    return 2.0 * (d - 1) / (d * d * (d + 2.0))


def _bingham_null_moments(n: int, d: int) -> tuple:
    """Exact ``(df, variance, third central moment)`` of ``Q`` under uniformity.

    ``Q = df + (D(D+2)/n) U`` with ``U = sum_{i<j} h(v_i, v_j)``,
    ``h = (v'w)^2 - 1/D`` and ``(v'w)^2 ~ Beta(1/2, (D-1)/2)``:
    ``E h^2 = 2(D-1)/(D^2(D+2))``, ``E h^3 = 8(D-1)(D-2)/(D^3(D+2)(D+4))``
    and ``E[h(u,v) h(v,w) h(w,u)] = 2 E h^2 / (D(D+2))``.
    """
    df = (d - 1) * (d + 2) / 2.0
    m = n * (n - 1) / 2.0
    eh2 = _bingham_eh2(d)
    eh3 = 8.0 * (d - 1) * (d - 2) / (d**3 * (d + 2.0) * (d + 4.0))
    triangle = 2.0 * eh2 / (d * (d + 2.0))
    scale = d * (d + 2.0) / n
    return df, scale**2 * m * eh2, scale**3 * (m * eh3 + n * (n - 1.0) * (n - 2.0) * triangle)


def _sobolev_p_value(stat: float, moments: tuple, method: str, null_stats: Optional[np.ndarray] = None) -> float:
    """One-sided p-value of a degenerate Sobolev statistic with exact null ``moments = (df, var, k3)``.

    ``"chi2"``: the fixed-dimension limit ``chi2(df)``; ``"normal"``: the
    exactly standardized statistic against ``N(0, 1)``; ``"pearson3"``: the
    shifted gamma law ``c + a chi2(nu)`` with the exact mean, variance and
    third central moment (``a = k3 / (4 var)``, ``nu = var / (2 a^2)``,
    ``c = df - a nu``), which equals ``chi2(df)`` as ``n -> infinity`` and
    tends to the normal limit as ``D -> infinity``; ``"mc"``:
    ``(1 + #{null >= stat}) / (B + 1)``.
    """
    df, var, k3 = moments
    if method == "chi2":
        return float(chi2.sf(stat, df))
    if method == "normal" or (method == "pearson3" and not k3 > 0):
        return float(norm.sf((stat - df) / math.sqrt(var)))
    if method == "pearson3":
        a = k3 / (4.0 * var)
        nu = var / (2.0 * a * a)
        return float(chi2.sf((stat - df) / a + nu, nu))
    if method == "mc":
        return float((1 + np.count_nonzero(null_stats >= stat)) / (len(null_stats) + 1))
    raise ValueError(f"Unknown method: {method}")  # pragma: no cover - checked by the callers


class RadialFlowEvaluator:
    """Diagnostics of the latent radial structure of a trained flow.

    Args:
        flow: trained flow. For a v1 :class:`~cjd_flows.Flow` with a
            :class:`~cjd_flows.RadialBase` or :class:`~cjd_flows.StandardNormal`
            base, and for 0.9 flows with a ``RadialDistribution`` base, ``p``,
            the norm distribution and ``loc`` are read from the flow.
        data: data tensor ``(N, *event_shape)`` to evaluate on.
        device: device for the computations.
        p: norm exponent, required if the base is not radial (e.g. a
            :class:`~cjd_flows.RadialMixture`); overrides the flow's otherwise.
        norm_distribution: distribution of the latent norm (needs ``sample``;
            ``cdf`` is used if available), required with ``p``.
        loc: latent centre, required if the base has none.
    """

    def __init__(
        self,
        flow,
        data: torch.Tensor,
        device="cpu",
        p: Optional[float] = None,
        norm_distribution=None,
        loc: Optional[torch.Tensor] = None,
    ):
        self.flow = flow.to(device)
        self.data = data.to(device)
        self.device = device
        self.dim = math.prod(self.data.shape[1:])

        flow_p, flow_norm, flow_loc, self._to_latent = _radial_parts(flow)
        if p is None:
            p = flow_p
            norm_distribution = flow_norm if norm_distribution is None else norm_distribution
        if p is None:
            raise ValueError("p must be specified for flows without an Lp-radial base")
        if not isinstance(p, (int, float)) or isinstance(p, bool):
            raise TypeError("p must be an integer or float")
        if p <= 0:
            raise ValueError("p must be a positive number")
        if norm_distribution is None:
            raise ValueError("norm_distribution must be specified together with p")
        self.p = float(p)
        self.norm_distribution = norm_distribution

        if loc is None:
            loc = flow_loc
        if loc is None:
            raise ValueError("loc must be specified for flows without a base centre")
        self.loc = torch.as_tensor(loc).to(device)

        with torch.no_grad():
            self.latents = self._latents_of(self.data)

    # ------------------------------------------------------------------ helpers
    def _latents_of(self, x: torch.Tensor) -> torch.Tensor:
        """Centred, flattened latents ``(N, D)`` of data ``x``."""
        z = self._to_latent(x) - self.loc.to(x.dtype)
        return z.reshape(z.shape[0], -1)

    def _latent_norms(self) -> np.ndarray:
        """Lp norms of the centred latents, in float64.

        Each finite, nonzero row is divided by its largest absolute coordinate
        before taking the norm and the factor is multiplied back afterwards
        (the norm is absolutely homogeneous): unscaled, ``|z_i|^p`` underflows
        to 0 for tiny finite latents (``[3e-200, 4e-200]``) and overflows to
        ``inf`` for huge ones. Zero and non-finite rows keep their plain norm.
        """
        z = self.latents.detach().cpu().to(torch.float64)
        scale = z.abs().amax(dim=1, keepdim=True)
        scale = torch.where(torch.isfinite(scale) & (scale > 0), scale, torch.ones_like(scale))
        return (torch.linalg.vector_norm(z / scale, ord=self.p, dim=1) * scale.squeeze(1)).numpy()

    def _norm_samples(self, n_samples: int) -> np.ndarray:
        with torch.no_grad():
            return self.norm_distribution.sample((n_samples,)).detach().cpu().numpy().reshape(-1)

    # ------------------------------------------------------- norm distribution
    def wasserstein_norm_distance(self, n_samples=10000):
        """Wasserstein-1 distance between the latent norms and the base norm law."""
        return wasserstein_distance(self._latent_norms(), self._norm_samples(n_samples))

    def ks_norm_statistic(self, n_samples=10000):
        """Two-sample Kolmogorov-Smirnov test of latent norms vs. base norm samples.

        Returns the scipy result (``statistic``, ``pvalue``).
        """
        return ks_2samp(self._latent_norms(), self._norm_samples(n_samples))

    def qq_plot_norms(self, ax=None, n_samples=10000):
        """QQ plot of the latent norms against the base norm law."""
        latent_q = np.quantile(self._latent_norms(), np.linspace(0, 1, 100))
        sample_q = np.quantile(self._norm_samples(n_samples), np.linspace(0, 1, 100))
        with _plot_context():
            if ax is None:
                _, ax = plt.subplots(figsize=(8, 6))
            ax.scatter(sample_q, latent_q, alpha=0.7)
            lo, hi = min(sample_q.min(), latent_q.min()), max(sample_q.max(), latent_q.max())
            ax.plot([lo, hi], [lo, hi], "r--")
            ax.set_title("QQ-plot of Latent Norms")
            ax.set_xlabel("Base Distribution Quantiles")
            ax.set_ylabel("Data Latent Quantiles")
        return ax

    def kde_plot_norms(self, ax=None, n_samples=10000, bandwidth=0.2):
        """Kernel density estimates of the latent norms and the base norm law."""
        latent_norms = self._latent_norms()
        sample_norms = self._norm_samples(n_samples)
        kde_latent = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(latent_norms.reshape(-1, 1))
        kde_base = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(sample_norms.reshape(-1, 1))
        grid = np.linspace(
            min(latent_norms.min(), sample_norms.min()), max(latent_norms.max(), sample_norms.max()), 1000
        )[:, None]
        with _plot_context():
            if ax is None:
                _, ax = plt.subplots(figsize=(10, 6))
            ax.plot(grid, np.exp(kde_latent.score_samples(grid)), label="Data Latents")
            ax.plot(grid, np.exp(kde_base.score_samples(grid)), label="Base Distribution")
            ax.set_title("KDE of Norm Distributions")
            ax.set_xlabel("Norm Value")
            ax.set_ylabel("Density")
            ax.legend()
        return ax

    def pp_plot_norms(self, ax=None, n_samples=10000):
        """PP plot: empirical CDF of the latent norms against the base norm CDF.

        Uses ``norm_distribution.cdf`` if available, otherwise a Monte-Carlo CDF.
        """
        sorted_norms = np.sort(self._latent_norms())
        n = len(sorted_norms)
        empirical_cdf = np.arange(1, n + 1) / n
        theoretical_cdf = None
        if hasattr(self.norm_distribution, "cdf"):
            try:
                with torch.no_grad():
                    r = torch.as_tensor(sorted_norms, device=self.device, dtype=self.latents.dtype)
                    theoretical_cdf = self.norm_distribution.cdf(r).detach().cpu().numpy()
            except NotImplementedError:  # e.g. torch.distributions without a CDF
                theoretical_cdf = None
        if theoretical_cdf is None:
            samples = np.sort(self._norm_samples(n_samples))
            theoretical_cdf = np.searchsorted(samples, sorted_norms) / n_samples
        with _plot_context():
            if ax is None:
                _, ax = plt.subplots(figsize=(8, 6))
            ax.scatter(theoretical_cdf, empirical_cdf, alpha=0.7)
            ax.plot([0, 1], [0, 1], "r--")
            ax.set_title("PP-plot of Norm Distributions")
            ax.set_xlabel("Theoretical CDF (Base Distribution)")
            ax.set_ylabel("Empirical CDF (Data Latents)")
            ax.grid(True)
        return ax

    # --------------------------------------------------------------- radiality
    def binned_uniformity_test(self, n_bins=10, n_reference=None):
        """Chi-squared test of the binned directions ``z / ||z||_p`` against an Lp-radial law.

        Every coordinate of the direction is binned into ``n_bins`` cells on
        ``[-1, 1]``. The expected cell probabilities are those of the cone
        measure on the Lp unit sphere (the direction law of every Lp-radial
        distribution), estimated from ``n_reference`` exact simulations
        (default ``max(100_000, 50 N)``). Cells with an expected count below 5
        are pooled, and the statistic is divided by ``1 + N / n_reference``
        to account for the Monte-Carlo error of the reference. Only
        meaningful for low dimensions (``n_bins ** dim`` cells). Returns
        ``(chi2, p_value)``.
        """
        total_bins = n_bins**self.dim
        if total_bins > 2**62:
            raise ValueError(f"n_bins ** dim = {n_bins}**{self.dim} cells is too many; use a low-dimensional latent")
        norms = torch.linalg.vector_norm(self.latents, ord=self.p, dim=1, keepdim=True)
        if not (torch.isfinite(norms).all() and (norms > 0).all()):
            raise ValueError("Binned uniformity test needs finite, nonzero latent norms (a latent lies at the centre)")
        directions = (self.latents / norms).detach().cpu().numpy()
        n = len(directions)
        if n_reference is None:
            n_reference = max(100_000, 50 * n)
        ref = self._simulate_lp_directions(n_reference, self.dim)
        obs_bins, obs_counts = np.unique(self._bin_index(directions, n_bins), return_counts=True)
        ref_bins, ref_counts = np.unique(self._bin_index(ref, n_bins), return_counts=True)
        cells = np.union1d(obs_bins, ref_bins)
        observed = np.zeros(len(cells))
        observed[np.searchsorted(cells, obs_bins)] = obs_counts
        expected = np.zeros(len(cells))
        expected[np.searchsorted(cells, ref_bins)] = ref_counts * (n / n_reference)
        rare = expected < 5
        if rare.any():
            observed = np.append(observed[~rare], observed[rare].sum())
            expected = np.append(expected[~rare], expected[rare].sum())
            if expected[-1] == 0:  # observations only in cells the reference never hit
                expected[-1] = n / n_reference
        if len(expected) < 2:
            raise ValueError("Too few populated cells for a chi-squared test; use more data or fewer bins")
        # the expected counts are Monte-Carlo estimates: Var(O - E) = n p (1 + n / M)
        chi2_stat = np.sum((observed - expected) ** 2 / expected) / (1.0 + n / n_reference)
        p_value = 1 - chi2.cdf(chi2_stat, df=len(expected) - 1)
        return chi2_stat, p_value

    def _simulate_lp_directions(self, n, d, rng=None):
        """Exact samples of the cone measure on the Lp unit sphere.

        ``rng`` is a :class:`numpy.random.Generator`; the default uses the
        global :mod:`numpy.random` state.
        """
        rng = np.random if rng is None else rng
        if math.isinf(self.p):
            g = rng.uniform(-1.0, 1.0, size=(n, d))
            return g / np.abs(g).max(axis=1, keepdims=True)
        signs, log_abs = self._simulate_lp_log_directions(n, d, rng)
        return signs * np.exp(log_abs)

    def _simulate_lp_log_directions(self, n, d, rng):
        """``(signs, log|x|)`` of exact cone-measure samples ``x`` on the Lp unit sphere (finite ``p``).

        The log-magnitudes stay finite where ``|x|`` itself underflows (small
        ``p``, large ``d``: coordinates around ``1e-300`` and below).
        """
        # i.i.d. coordinates x_i with density proportional to exp(-|x|^p), so
        # |x_i|^p = G_i ~ Gamma(1/p); x / ||x||_p = sign * (G_i / sum G)^(1/p)
        # stays in [-1, 1] (no overflow for small p)
        # log G via G = G1 * U^(1/a), G1 ~ Gamma(a + 1): finite even when
        # Gamma(a) underflows to 0 for tiny shapes a = 1/p (large p)
        a = 1.0 / self.p
        log_g = np.log(rng.gamma(a + 1.0, 1.0, size=(n, d))) + np.log(rng.uniform(size=(n, d))) / a
        log_ratio = log_g - logsumexp(log_g, axis=1, keepdims=True)
        return rng.choice([-1.0, 1.0], size=(n, d)), log_ratio / self.p

    @staticmethod
    def _bin_index(directions, n_bins):
        edges = np.linspace(-1, 1, n_bins + 1)
        index = np.zeros(len(directions), dtype=np.int64)
        for dim in range(directions.shape[1]):
            idx = np.clip(np.digitize(directions[:, dim], edges) - 1, 0, n_bins - 1)
            index += idx.astype(np.int64) * (n_bins**dim)
        return index

    def hs_independence_test(self, n_permutations=1000):
        """Permutation HSIC test of H0: latent norm and direction are independent.

        Returns ``(hsic, p_value)``.
        """
        norms = torch.linalg.vector_norm(self.latents, ord=self.p, dim=1).unsqueeze(1)
        if not (torch.isfinite(norms).all() and (norms > 0).all()):
            raise ValueError("HSIC test needs finite, nonzero latent norms (a latent lies at the centre)")
        directions = self.latents / norms
        norm_std, dir_std = norms.std(), directions.std(dim=0)
        if not (torch.isfinite(norm_std) and norm_std > 0 and torch.isfinite(dir_std).all() and (dir_std > 0).all()):
            raise ValueError("HSIC test needs non-constant latent norms and direction coordinates")
        norms = (norms - norms.mean()) / norm_std
        directions = (directions - directions.mean(dim=0)) / dir_std
        K_n = self._rbf_kernel(norms)
        K_d = self._rbf_kernel(directions)
        n = len(norms)
        H = torch.eye(n, device=K_n.device, dtype=K_n.dtype) - 1.0 / n
        K_n = H @ K_n @ H
        K_d = H @ K_d @ H
        # trace(A @ B) = sum(A * B.T): O(N^2) per permutation instead of O(N^3)
        hsic_value = torch.sum(K_n * K_d.T) / (n * n)
        permuted = np.empty(n_permutations)
        for i in range(n_permutations):
            perm = torch.randperm(n, device=K_d.device)
            permuted[i] = torch.sum(K_n * K_d[perm][:, perm].T).item()
        p_value = (permuted / (n * n) >= hsic_value.item()).mean()
        return hsic_value.item(), p_value

    def _rbf_kernel(self, X, sigma=None):
        """RBF kernel matrix with the median heuristic for ``sigma``."""
        X_norm = torch.sum(X**2, dim=1).reshape(-1, 1)
        pairwise_dist = (X_norm + X_norm.T - 2 * X @ X.T).clamp_min(0)
        if sigma is None:
            sigma = torch.median(pairwise_dist[pairwise_dist > 0]).sqrt()
        return torch.exp(-pairwise_dist / (2 * sigma**2))

    def test_uniformity_simplex(self, alpha=0.05, method="energy", n_samples_ref=1000, n_boot=1000):
        """Uniformity of ``|z| / ||z||_1`` on the simplex (L1 bases only).

        Args:
            alpha: significance level.
            method: ``"energy"`` (energy distance) or ``"bhattacharyya"``
                (KS distance of centred log-coordinates); both with
                p-values from simulated uniform samples.
            n_samples_ref: reference samples for the energy distance.
            n_boot: simulation repetitions for the p-value.

        Returns:
            ``(p_value, reject)``.
        """
        if self.p != 1:
            raise ValueError(f"Uniformity test requires L1 norm (p=1), current p={self.p}")
        abs_latents = torch.abs(self.latents)
        row_sums = abs_latents.sum(dim=1, keepdim=True)
        valid = (row_sums > 1e-8).squeeze(1)
        if valid.sum() < 10:
            raise ValueError("Insufficient non-zero latent vectors for uniformity test")
        u = (abs_latents[valid] / row_sums[valid]).detach().cpu().numpy()
        if method == "energy":
            return self._energy_uniformity_test(u, alpha, n_samples_ref, n_boot)
        if method == "bhattacharyya":
            return self._bhattacharyya_uniformity_test(u, alpha, n_boot)
        raise ValueError(f"Unknown method: {method}")

    def _energy_uniformity_test(self, u, alpha, n_samples_ref, n_boot):
        n, d = u.shape
        ref = self._simulate_uniform_simplex(n_samples_ref, d)
        stat_obs = self._energy_distance(u, ref)
        stat_boot = np.array([self._energy_distance(self._simulate_uniform_simplex(n, d), ref) for _ in range(n_boot)])
        p_value = np.mean(stat_boot >= stat_obs)
        return p_value, p_value < alpha

    def _bhattacharyya_uniformity_test(self, u, alpha, n_boot=1000):
        """KS distance of the centred log-coordinates to a Gumbel law, calibrated by simulation.

        The centred log-coordinates of a uniform simplex sample are neither
        exactly Gumbel nor independent, so the p-value comes from the same
        statistic on ``n_boot`` simulated uniform samples of the same size.
        Pooling all coordinates makes it weak against anisotropic latents;
        the energy test (default) has much more power there.
        """

        def statistic(v):
            y = -np.log(v)
            return stats.kstest((y - y.mean(axis=1, keepdims=True)).ravel(), "gumbel_r").statistic

        n, d = u.shape
        stat_obs = statistic(u)
        stat_boot = np.array([statistic(self._simulate_uniform_simplex(n, d)) for _ in range(n_boot)])
        p_value = np.mean(stat_boot >= stat_obs)
        return p_value, p_value < alpha

    def _simulate_uniform_simplex(self, n, d):
        """Uniform samples on the simplex (normalized exponentials)."""
        e = np.random.exponential(scale=1.0, size=(n, d))
        return e / e.sum(axis=1, keepdims=True)

    def _energy_distance(self, X, Y):
        """Energy distance between samples ``X`` and ``Y`` (rows)."""
        n, m = X.shape[0], Y.shape[0]
        xx = np.sum(X**2, axis=1)
        yy = np.sum(Y**2, axis=1)
        d_xx = xx[:, None] + xx[None, :] - 2 * X @ X.T
        d_yy = yy[:, None] + yy[None, :] - 2 * Y @ Y.T
        d_xy = xx[:, None] + yy[None, :] - 2 * X @ Y.T
        # round-off can make squared distances slightly negative
        term1 = np.sum(np.sqrt(np.clip(d_xy, 0.0, None))) / (n * m)
        term2 = np.sum(np.sqrt(np.clip(d_xx, 0.0, None))) / (n * n)
        term3 = np.sum(np.sqrt(np.clip(d_yy, 0.0, None))) / (m * m)
        return 2 * term1 - term2 - term3

    def test_sign_symmetry(self, alpha=0.05, method="sign", combine="stouffer"):
        """Per-coordinate sign symmetry of the latents (L1 bases only).

        Args:
            alpha: significance level.
            method: ``"sign"`` (binomial) or ``"wilcoxon"`` (signed rank).
            combine: ``"fisher"``, ``"stouffer"`` (sign test only) or ``None``
                (Bonferroni).

        Returns:
            dict with ``p_values``, ``reject``, ``combined_p`` and ``method``.
        """
        if self.p != 1:
            raise ValueError(f"Sign symmetry test requires L1 norm (p=1), current p={self.p}")
        if combine == "stouffer" and method != "sign":
            raise ValueError("Stouffer method requires sign test")
        p_values, z_scores = [], []
        latents = self.latents.detach().cpu().numpy()
        for j in range(latents.shape[1]):
            coord = latents[:, j]
            if method == "sign":
                n_pos = int((coord > 0).sum())
                p_val = binomtest(n_pos, len(coord), p=0.5, alternative="two-sided").pvalue
                z_scores.append((n_pos - len(coord) / 2) / np.sqrt(len(coord) / 4))
            elif method == "wilcoxon":
                _, p_val = wilcoxon(coord, zero_method="wilcox", alternative="two-sided")
                z_scores.append(norm.ppf(1 - p_val / 2) * np.sign(np.median(coord)))
            else:
                raise ValueError(f"Unknown method: {method}")
            p_values.append(p_val)

        combined_p = None
        if combine == "fisher":
            combined_p = 1 - chi2.cdf(-2 * np.sum(np.log(p_values)), 2 * len(p_values))
            reject = combined_p < alpha
        elif combine == "stouffer":
            z_combined = np.sum(z_scores) / np.sqrt(len(z_scores))
            combined_p = 2 * (1 - norm.cdf(np.abs(z_combined)))
            reject = combined_p < alpha
        else:
            reject = any(pv < alpha / self.dim for pv in p_values)
        return {
            "p_values": p_values,
            "reject": reject,
            "combined_p": combined_p,
            "method": f"{method} with {combine}" if combine else f"{method} with Bonferroni",
        }

    def test_l1_radial_symmetry(self, alpha=0.05, sign_method="wilcoxon", sign_combine="fisher", uniform_method="energy"):
        """Sign symmetry and simplex uniformity, each at level ``alpha / 2`` (L1 bases only).

        Returns:
            dict with the sign and uniformity results and ``l1_radial_rejected``.
        """
        if self.p != 1:
            raise ValueError(f"L1-radial test requires p=1, current p={self.p}")
        sign = self.test_sign_symmetry(alpha=alpha / 2, method=sign_method, combine=sign_combine)
        uniformity_pval, uniformity_reject = self.test_uniformity_simplex(alpha=alpha / 2, method=uniform_method)
        return {
            "sign_pvals": sign["p_values"],
            "sign_reject": sign["reject"],
            "sign_combined_p": sign["combined_p"],
            "sign_method": sign["method"],
            "uniformity_pval": uniformity_pval,
            "uniformity_reject": uniformity_reject,
            "l1_radial_rejected": sign["reject"] or uniformity_reject,
        }

    # ------------------------------------- directional uniformity (Sobolev tests)
    def _directions(self) -> np.ndarray:
        """L2 directions of the centred latents, float64 ``(n, D)``; needs ``n >= 2``."""
        v = _unit_directions(self.latents.detach().cpu().numpy())
        if v.shape[0] < 2:
            raise ValueError("Directional tests need at least two latents")
        return v

    def _null_directions(self, n: int, d: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` L2 directions ``z / ||z||_2`` of an exactly Lp-radial law (uniform on the sphere for ``p = 2``).

        For finite ``p != 2`` the Lp-unit coordinates are generated in log
        space and rescaled by their row maximum before exponentiating: for
        small ``p`` and large ``d`` they underflow (``p = 0.01``, ``d = 1000``:
        about ``1e-300``), and their squared L2 norm would be 0. The L2
        direction is scale invariant, so the rescaling does not change it.
        """
        if self.p == 2:
            g = rng.standard_normal((n, d))
        elif math.isinf(self.p):
            g = self._simulate_lp_directions(n, d, rng)
        else:
            signs, log_abs = self._simulate_lp_log_directions(n, d, rng)
            g = signs * np.exp(log_abs - log_abs.max(axis=1, keepdims=True))
        return g / np.linalg.norm(g, axis=1, keepdims=True)

    def _sobolev_test(self, which: str, method: str, n_mc: int, seed: Seed) -> tuple:
        if method not in _SOBOLEV_METHODS:
            raise ValueError(f"Unknown method {method!r}; use one of {_SOBOLEV_METHODS}")
        auto = method == "auto"
        if method != "mc" and not auto and self.p != 2:
            raise ValueError(
                f"method={method!r} assumes uniform L2 directions (p = 2); use method='mc' for p = {self.p}"
            )
        v = self._directions()
        n, d = v.shape
        if which == "bingham" and d < 2:
            raise ValueError("The Bingham test needs latent dimension D >= 2")
        if auto:
            if d == 1:  # discrete sign law: exact binomial p-value for every p
                return float(_rayleigh_statistic(v)), _sign_rayleigh_p_value(v)
            method = "pearson3" if self.p == 2 and n >= _AUTO_MC_BELOW_N else "mc"
        if method == "mc" and (isinstance(n_mc, bool) or not isinstance(n_mc, (int, np.integer)) or n_mc < 1):
            raise ValueError(f"n_mc must be a positive integer, got {n_mc!r}")
        if which == "rayleigh":
            statistic, moments = _rayleigh_statistic, _rayleigh_null_moments(n, d)
        else:
            statistic, moments = _bingham_statistic, _bingham_null_moments(n, d)
        stat = statistic(v)
        null_stats = None
        if method == "mc":
            rng = np.random.default_rng(seed)
            null_stats = np.array([statistic(self._null_directions(n, d, rng)) for _ in range(n_mc)])
        return float(stat), _sobolev_p_value(stat, moments, method, null_stats)

    def rayleigh_test(self, method: str = "auto", n_mc: int = 999, seed: Seed = None) -> tuple:
        """Rayleigh test of a mean direction of the latents (Sobolev test of degree 1).

        With the L2 directions ``v_i = (z_i - loc) / ||z_i - loc||_2`` the
        statistic is ``R = (D/n) sum_{i,j} v_i'v_j = D n ||v_bar||^2``
        (Paindaveine and Verdebout, 2016, Eq. 1). It rejects for large values,
        i.e. when the latents are shifted away from the base centre. For an
        L2-radial base (``StandardNormal`` or ``RadialBase`` with ``p = 2``)
        the directions are uniform on the sphere under H0. Under uniformity
        ``R`` has mean ``D``, variance ``2D(n-1)/n`` and third central moment
        ``8D(n-1)(n-2)/n^2`` exactly (the kernel is degenerate; derived for
        this implementation and checked by Monte Carlo in the tests);
        ``R -> chi2(D)`` for fixed ``D``, and
        ``(R - D)/sqrt(2D) -> N(0, 1)`` when ``n, D -> infinity`` in an
        arbitrary way (Paindaveine and Verdebout, 2016, Theorem 2.1). Rayleigh
        is the degree-1 Sobolev test (García-Portugués, Navarro-Esteban and
        Cuesta-Albertos, 2023; Ebner, García-Portugués and Verdebout, 2025).

        For ``p != 2`` the L2 directions are not uniform, but sign symmetry
        still gives ``E v = 0``; the null law is then simulated exactly
        (``method="mc"``). The statistic and each Monte-Carlo replicate cost
        ``O(nD)``.

        Args:
            method: ``"pearson3"`` (shifted gamma law with the exact null
                mean, variance and third central moment; it equals
                ``chi2(D)`` as ``n -> infinity`` and tends to the normal limit
                as ``D -> infinity``), ``"chi2"`` (``chi2(D)``), ``"normal"``
                (exactly standardized statistic, one-sided; anti-conservative
                unless ``D`` is large, as the statistic is right-skewed),
                ``"mc"`` (Monte-Carlo p-value from ``n_mc`` simulated samples
                of the base's direction law, exact for every ``p`` and ``n``)
                or ``"auto"`` (``"pearson3"`` for ``p = 2`` and ``n >= 20``,
                ``"mc"`` otherwise: for very small ``n`` the three-moment
                approximation is liberal, e.g. about 7 % rejections at the
                5 % level for ``n = 3``, ``D = 2``). For ``D = 1`` the
                directions are signs and ``"auto"`` uses the exact two-sided
                binomial sign-test p-value (for every ``p``); the continuous
                approximations are not calibrated for this discrete law
                (``"pearson3"`` rejects about 7.8 % at the 5 % level for
                ``n = 21``). The analytic methods need ``p = 2``.
            n_mc: number of Monte-Carlo samples for ``"mc"`` (also used by
                ``"auto"`` when it falls back to ``"mc"``).
            seed: seed or :class:`numpy.random.Generator` for ``"mc"``.

        Returns:
            ``(statistic, p_value)``.

        Raises:
            ValueError: for a latent at the centre, fewer than two latents, an
                unknown method, ``n_mc < 1`` or an asymptotic method with
                ``p != 2``.

        References:
            D. Paindaveine, T. Verdebout. On high-dimensional sign tests.
            Bernoulli 22(3), 1745-1769, 2016 (arXiv:1311.3118).
            E. García-Portugués, P. Navarro-Esteban, J. A. Cuesta-Albertos.
            On a projection-based class of uniformity tests on the
            hypersphere. Bernoulli 29(1), 181-204, 2023 (arXiv:2008.09897).
        """
        return self._sobolev_test("rayleigh", method, n_mc, seed)

    def bingham_test(self, method: str = "auto", n_mc: int = 999, seed: Seed = None) -> tuple:
        """Bingham test of anisotropic latent directions (Sobolev test of degree 2).

        With the L2 directions ``v_i`` and their scatter matrix
        ``S = n^{-1} sum_i v_i v_i'`` the statistic is
        ``Q = n D (D+2)/2 (tr S^2 - 1/D)`` (Cutting, Paindaveine and
        Verdebout, 2020); it rejects for large values, i.e. when the scatter of
        the directions is not ``I / D``, the typical failure of a flow that has
        not whitened its latent. ``tr S^2`` is computed in float64 from the
        ``D x D`` scatter matrix if ``D <= n`` and from blocks of the Gram
        matrix otherwise. Under uniformity ``Q`` has mean
        ``df = (D-1)(D+2)/2`` and variance ``2 df (n-1)/n`` exactly (the
        third central moment used by ``"pearson3"`` is in
        ``_bingham_null_moments``);
        ``Q -> chi2(df)`` for fixed ``D``, and the standardized statistic
        tends to ``N(0, 1)`` when ``n, D -> infinity`` (Ebner,
        García-Portugués and Verdebout, 2025, Theorem 2.1 and Eq. 9).

        Bingham is blind to some alternatives that Rayleigh detects, and
        vice versa (Ebner et al., Section 2.4); use both. For ``p != 2`` the
        L2 directions still have ``E vv' = I / D`` by sign and permutation
        symmetry, and the null law is simulated (``method="mc"``).

        Args:
            method: ``"pearson3"``, ``"chi2"`` (``chi2(df)``), ``"normal"``,
                ``"mc"`` or ``"auto"``, as in :meth:`rayleigh_test`.
            n_mc: number of Monte-Carlo samples for ``"mc"``.
            seed: seed or :class:`numpy.random.Generator` for ``"mc"``.

        Returns:
            ``(statistic, p_value)``.

        Raises:
            ValueError: as :meth:`rayleigh_test`, and for ``D < 2``.

        References:
            C. Cutting, D. Paindaveine, T. Verdebout. On the power of axial
            tests of uniformity on spheres. Electron. J. Stat. 14,
            2123-2154, 2020 (arXiv:1910.09391).
            B. Ebner, E. García-Portugués, T. Verdebout. High-dimensional
            Sobolev tests on hyperspheres. Preprint, arXiv:2501.10898, 2025.
        """
        return self._sobolev_test("bingham", method, n_mc, seed)

    def directional_effect_sizes(self, n_null: int = 20, seed: Seed = None) -> dict:
        """Effect sizes of the deviation of the latent directions from isotropy.

        p-values of the directional tests become tiny for any fixed deviation
        once ``n`` is large; these estimates say how large the deviation is.
        All are computed in float64 from the L2 directions ``v_i`` and are
        meaningful for every ``p`` (an Lp-radial law has ``E v = 0`` and
        ``E vv' = I / D``).

        * ``mean_direction_sq``: the unbiased estimate
          ``(n ||v_bar||^2 - 1) / (n - 1)`` of ``||E v||^2`` (0 in
          expectation under H0, may be negative).
        * ``shift``: ``sqrt(D max(mean_direction_sq, 0))``, for Gaussian-like
          latents approximately the distance of the latent centre from
          ``loc`` in latent standard deviations.
        * ``anisotropy_cv2``: the unbiased estimate ``D tr(Sigma^2) - 1`` of
          the squared coefficient of variation of the eigenvalues of
          ``Sigma = E vv'`` around their mean ``1/D``, with ``tr(Sigma^2)``
          estimated by the off-diagonal U-statistic
          ``(n^2 tr S^2 - n) / (n (n - 1))``; ``anisotropy_cv`` is
          ``sqrt(max(anisotropy_cv2, 0))``. ``Sigma`` is a second moment, so a
          mean shift also contributes.
        * Only the squared estimates are unbiased. ``shift`` and
          ``anisotropy_cv`` are truncated square roots and therefore biased
          upward under H0, more so for large ``D`` and small ``n`` (the null
          noise of ``shift`` is about ``(2D)^{1/4} / sqrt(n)``).
          ``mean_direction_sq_null_sd`` (``sqrt(2 / (D n (n-1)))``, exact for
          every ``p``) and ``anisotropy_cv2_null_sd`` (exact for ``p = 2``,
          Monte Carlo from the ``n_null`` samples otherwise) are the null
          standard deviations of the squared estimates; ``shift_null`` and
          ``anisotropy_cv_null`` are the Monte-Carlo null means of ``shift``
          and ``anisotropy_cv``. Compare an effect size with its null
          reference before reading it as a deviation.
        * ``worst_direction``: the largest eigenvalue of ``D S`` (1 for
          isotropic directions in the population). It is biased upward when
          ``D / n`` is not small (about ``(1 + sqrt(D/n))^2`` under H0), so
          ``worst_direction_null`` gives its Monte-Carlo mean under H0 over
          ``n_null`` simulated samples of the same size, and
          ``worst_direction_ratio`` the ratio of the two.

        Args:
            n_null: Monte-Carlo samples for the null references
                ``worst_direction_null``, ``shift_null``,
                ``anisotropy_cv_null`` (and ``anisotropy_cv2_null_sd`` for
                ``p != 2``, which needs ``n_null >= 2``); 0 skips them
                (``nan`` entries).
            seed: seed or :class:`numpy.random.Generator` for the null reference.

        Returns:
            dict with the entries above and ``n``, ``dim``.

        Raises:
            ValueError: for a latent at the centre, fewer than two latents or
                a negative ``n_null``.
        """
        if isinstance(n_null, bool) or not isinstance(n_null, (int, np.integer)) or n_null < 0:
            raise ValueError(f"n_null must be a non-negative integer, got {n_null!r}")
        v = self._directions()
        n, d = v.shape
        s1, s2 = _direction_sum_sq(v), _inner_sq_sum(v)
        pairs = n * (n - 1.0)
        mean_sq = (s1 - n) / pairs
        cv2 = d * (s2 - n) / pairs - 1.0
        worst = d * _top_scatter_eigenvalue(v)
        worst_null = math.nan
        shift_null = cv_null = math.nan
        null_cv2 = np.empty(0)
        if n_null > 0:
            rng = np.random.default_rng(seed)
            null_worst, null_shift, null_cv2 = np.empty(n_null), np.empty(n_null), np.empty(n_null)
            for b in range(n_null):
                u = self._null_directions(n, d, rng)
                u1, u2 = _direction_sum_sq(u), _inner_sq_sum(u)
                null_shift[b] = math.sqrt(d * max((u1 - n) / pairs, 0.0))
                null_cv2[b] = d * (u2 - n) / pairs - 1.0
                null_worst[b] = d * _top_scatter_eigenvalue(u)
            worst_null = float(null_worst.mean())
            shift_null = float(null_shift.mean())
            cv_null = float(np.sqrt(np.maximum(null_cv2, 0.0)).mean())
        # exact null standard deviations of the unbiased estimates (degenerate
        # U-statistics): Var = 2 E h^2 / (n (n - 1)) times the squared scale,
        # E (v'w)^2 = 1/D for every Lp-radial law; E h^2 of the Bingham kernel
        # is known in closed form only for uniform directions (p = 2)
        mean_sq_sd = math.sqrt(2.0 / (d * pairs))
        if self.p == 2:
            cv2_sd = d * math.sqrt(2.0 * _bingham_eh2(d) / pairs) if d >= 2 else 0.0
        else:
            cv2_sd = float(null_cv2.std(ddof=1)) if len(null_cv2) >= 2 else math.nan
        return {
            "mean_direction_sq": float(mean_sq),
            "mean_direction_sq_null_sd": mean_sq_sd,
            "shift": math.sqrt(d * max(mean_sq, 0.0)),
            "shift_null": shift_null,
            "anisotropy_cv2": float(cv2),
            "anisotropy_cv2_null_sd": cv2_sd,
            "anisotropy_cv": math.sqrt(max(cv2, 0.0)),
            "anisotropy_cv_null": cv_null,
            "worst_direction": float(worst),
            "worst_direction_null": worst_null,
            "worst_direction_ratio": float(worst / worst_null) if n_null > 0 else math.nan,
            "n": n,
            "dim": d,
        }

    def _radial_ks(self, n_samples: int) -> tuple:
        """KS test of the latent norms: against ``norm_distribution.cdf`` if available, else two-sample."""
        norms = self._latent_norms()
        if not (np.isfinite(norms).all() and (norms > 0).all()):
            raise ValueError("Radial test needs finite, nonzero latent norms (a latent lies at the centre)")
        if hasattr(self.norm_distribution, "cdf"):
            try:
                with torch.no_grad():
                    r = torch.as_tensor(norms, device=self.device, dtype=self.latents.dtype)
                    u = self.norm_distribution.cdf(r).detach().cpu().to(torch.float64).numpy().reshape(-1)
            except NotImplementedError:  # e.g. torch.distributions without a CDF
                u = None
            if u is not None:
                res = stats.kstest(u, "uniform")
                return float(res.statistic), float(res.pvalue), "ks"
        res = self.ks_norm_statistic(n_samples)
        return float(res.statistic), float(res.pvalue), "ks_2samp"

    def test_spherical_symmetry(
        self,
        direction: str = "rayleigh+bingham",
        alpha: float = 0.05,
        method: str = "auto",
        n_mc: int = 999,
        n_samples: int = 10000,
        n_null: int = 20,
        seed: Seed = None,
    ) -> dict:
        """Combined test that the latents follow the base's radial law (norm law and directions).

        Under H0 the latent ``z - loc`` is Lp-radial with the base norm law:
        its norm ``||z - loc||_p`` follows the norm law, and its direction is
        independent of the norm (the L2 direction is a function of the Lp
        direction). Following Ebner, García-Portugués and Verdebout (2025,
        Section 3.2), a radial goodness-of-fit p-value and a directional
        p-value are therefore independent under H0 and are combined by
        Fisher's method, ``-2 (log p_radial + log p_direction) ~ chi2(4)``.

        * Radial part: one-sample Kolmogorov-Smirnov test of the latent norms
          against ``norm_distribution.cdf``, or the two-sample test of
          :meth:`ks_norm_statistic` with ``n_samples`` base samples if the norm
          law has no CDF.
        * Directional part: :meth:`rayleigh_test`, :meth:`bingham_test` or both
          combined by Bonferroni (``min(1, 2 min(p_R, p_B))``). The Bonferroni
          p-value is super-uniform, so the combination is then conservative.
          For latent dimension ``D = 1`` the Bingham test is undefined
          (``v v' = 1``), so ``"rayleigh+bingham"`` uses Rayleigh alone, without
          Bonferroni factor, and reports ``direction="rayleigh"``; an explicit
          ``direction="bingham"`` raises.

        The radial p-value is exact only if the norm law was not fitted on the
        same latents. A learnable :class:`~cjd_flows.RadialBase` (or one
        recalibrated on data) must be tested on **held-out** data; otherwise
        the radial part is too optimistic.

        Args:
            direction: ``"rayleigh+bingham"``, ``"rayleigh"`` or ``"bingham"``.
            alpha: significance level in ``(0, 1)``.
            method: p-value method of the directional tests (see
                :meth:`rayleigh_test`).
            n_mc: Monte-Carlo samples for ``method="mc"``.
            n_samples: base norm samples for the two-sample fallback.
            n_null: Monte-Carlo samples for :meth:`directional_effect_sizes`.
            seed: seed or :class:`numpy.random.Generator` for the simulations
                (the two-sample fallback uses torch's global RNG).

        Returns:
            dict with ``statistic`` (Fisher), ``p_value``, ``rejected``,
            ``alpha``, ``radial_statistic``, ``radial_p_value``,
            ``radial_method`` (``"ks"`` or ``"ks_2samp"``), ``direction``
            (the directional test actually used),
            ``direction_p_value``, ``rayleigh`` and ``bingham``
            (``(statistic, p_value)`` or ``None``) and ``effect_sizes``
            (:meth:`directional_effect_sizes`).

        Raises:
            ValueError: for an unknown ``direction``, ``alpha`` outside
                ``(0, 1)``, and as the component tests.

        References:
            B. Ebner, E. García-Portugués, T. Verdebout. High-dimensional
            Sobolev tests on hyperspheres. Preprint, arXiv:2501.10898, 2025.
        """
        if direction not in ("rayleigh+bingham", "rayleigh", "bingham"):
            raise ValueError(f"Unknown direction {direction!r}; use 'rayleigh+bingham', 'rayleigh' or 'bingham'")
        if not (isinstance(alpha, (int, float)) and 0 < alpha < 1):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
        if direction == "rayleigh+bingham" and self.latents.shape[1] == 1:
            # v v' = 1 for D = 1: Bingham is undefined, and Rayleigh alone needs
            # no Bonferroni factor
            direction = "rayleigh"
        rng = np.random.default_rng(seed)
        rayleigh = self.rayleigh_test(method, n_mc, rng) if "rayleigh" in direction else None
        bingham = self.bingham_test(method, n_mc, rng) if "bingham" in direction else None
        dir_ps = [res[1] for res in (rayleigh, bingham) if res is not None]
        dir_p = min(1.0, len(dir_ps) * min(dir_ps))
        rad_stat, rad_p, rad_method = self._radial_ks(n_samples)
        with np.errstate(divide="ignore"):
            fisher = float(-2.0 * (np.log(rad_p) + np.log(dir_p)))
        p_value = float(chi2.sf(fisher, 4))
        return {
            "statistic": fisher,
            "p_value": p_value,
            "rejected": bool(p_value < alpha),
            "alpha": float(alpha),
            "radial_statistic": rad_stat,
            "radial_p_value": rad_p,
            "radial_method": rad_method,
            "direction": direction,
            "direction_p_value": float(dir_p),
            "rayleigh": rayleigh,
            "bingham": bingham,
            "effect_sizes": self.directional_effect_sizes(n_null, rng),
        }

    # -------------------------------------------------------- density alignment
    def nll_norm_scatter_plot(self, ref_distribution, ax=None, n_samples=10000):
        """Scatter of the reference NLL against the latent norms of reference samples.

        ``ref_distribution`` needs ``sample`` and ``log_prob`` (e.g. the true
        data distribution of a toy dataset). The legend reports Pearson,
        Spearman and Kendall correlations.
        """
        with torch.no_grad():
            samples = ref_distribution.sample((n_samples,)).to(self.device)
            nlls = -ref_distribution.log_prob(samples).cpu().numpy()
            latent_norms = torch.linalg.vector_norm(self._latents_of(samples), ord=self.p, dim=1).cpu().numpy()
        pearson_r, _ = stats.pearsonr(nlls, latent_norms)
        spearman_rho, _ = stats.spearmanr(nlls, latent_norms)
        kendall_tau, _ = stats.kendalltau(nlls, latent_norms)
        with _plot_context():
            if ax is None:
                _, ax = plt.subplots()
            ax.scatter(nlls, latent_norms, alpha=0.5)
            ax.set_xlabel("Negative Log-Likelihood")
            ax.set_ylabel("Latent Norm")
            ax.set_title("Negative Log-Likelihood vs Latent Norm")
            ax.text(
                0.6, 0.05,
                f"Pearson R: {pearson_r:.2f}\nSpearman Rho: {spearman_rho:.2f}\nKendall Tau: {kendall_tau:.2f}",
                transform=ax.transAxes, bbox=dict(facecolor="white", alpha=0.5),
            )
        return ax

    def logprob_reference_scatter_plot(self, ref_distribution, ax=None, n_samples=10000):
        """Scatter of the flow's log-probabilities against reference log-probabilities."""
        with torch.no_grad():
            samples = ref_distribution.sample((n_samples,)).to(self.device)
            ref_log_probs = ref_distribution.log_prob(samples).cpu().numpy()
            learned_log_probs = self.flow.log_prob(samples).cpu().numpy()
        pearson_r, _ = stats.pearsonr(ref_log_probs, learned_log_probs)
        spearman_rho, _ = stats.spearmanr(ref_log_probs, learned_log_probs)
        kendall_tau, _ = stats.kendalltau(ref_log_probs, learned_log_probs)
        with _plot_context():
            if ax is None:
                _, ax = plt.subplots()
            ax.scatter(ref_log_probs, learned_log_probs, alpha=0.5)
            ax.set_xlabel("Reference Log-Probability")
            ax.set_ylabel("Estimated Log-Probability")
            ax.set_title("Log-Probability Comparison")
            ax.text(
                0.6, 0.05,
                f"Pearson R: {pearson_r:.2f}\nSpearman Rho: {spearman_rho:.2f}\nKendall Tau: {kendall_tau:.2f}",
                transform=ax.transAxes, bbox=dict(facecolor="white", alpha=0.5),
            )
        return ax
