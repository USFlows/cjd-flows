# Evaluation suite

{class}`~cjd_flows.evaluation.RadialFlowEvaluator` checks how well the latents
of a trained flow match the radial structure of its base. It needs the `eval`
extra.

- norm-distribution diagnostics (KS, Wasserstein, PP/QQ/KDE),
- radiality diagnostics (sign symmetry and simplex-uniformity tests),
- directional uniformity in any dimension (Rayleigh and Bingham tests,
  directional effect sizes) and a combined spherical-symmetry test,
- calibration-oriented latent-space analysis,
- fine-grained mismatch diagnostics that help distinguish over- vs.
  under-approximation of density level sets.

```python
from cjd_flows import USFlow, fit
from cjd_flows.data.toy import make_toy
from cjd_flows.evaluation import RadialFlowEvaluator

x = make_toy("two_moons", 20_000, seed=0)
x_test = make_toy("two_moons", 2_000, seed=1)
flow = USFlow((2,), blocks=8, base="ggmix-monotone", p=1.0)
fit(flow, x, epochs=30, lr=1e-3)

ev = RadialFlowEvaluator(flow, x_test)   # p, norm law and centre are read from the base
print(ev.ks_norm_statistic())            # latent norms vs. the base norm distribution
print(ev.wasserstein_norm_distance())
ev.pp_plot_norms()                       # returns a matplotlib Axes
print(ev.test_l1_radial_symmetry())      # L1 bases: sign symmetry + simplex uniformity
```

The evaluator works with v1 flows with a radial or Gaussian base (the Gaussian
is treated as L2-radial with a chi norm law) and with the 0.9 flows. For other
bases, pass `p`, `norm_distribution` and `loc` explicitly.

The binned uniformity test and the simplex tests take their p-values from
simulations (cone measure of the Lp sphere, uniform simplex samples). The
binned test is only meaningful for low dimensions. The Bhattacharyya variant
of the simplex test has little power against anisotropic latents; the energy
test (default) is preferable.

## Directional uniformity and spherical symmetry

For an L2-radial base (`StandardNormal`, or `RadialBase` with `p = 2`) the
direction `v = (z - loc) / ||z - loc||_2` of a latent is uniform on the sphere
and independent of its norm. Norm diagnostics cannot see the directions: a
latent that is shifted or anisotropic can still have the right norm law, and
its density level sets are then wrong in specific directions. Two Sobolev
tests check the directions in any dimension, at a cost of `O(nD)` and
`O(nD min(n, D))`:

- {meth}`~cjd_flows.evaluation.RadialFlowEvaluator.rayleigh_test` detects a
  mean direction (latents off the centre; Paindaveine and Verdebout, 2016);
- {meth}`~cjd_flows.evaluation.RadialFlowEvaluator.bingham_test` detects
  anisotropy (the scatter of the directions is not `I / D`; Cutting,
  Paindaveine and Verdebout, 2020).

Each one is blind to some alternatives that the other detects (Ebner,
García-Portugués and Verdebout, 2025), so use both. Their p-values use the
exact null mean, variance and skewness (`method="pearson3"`, the default for
`p = 2`). This works for small `D` as well as for `D` much larger than `n`,
but it is liberal for very small samples (about 7 % rejections at the 5 %
level for `n = 3`, `D = 2`), so for `n < 20` the default switches to the exact
Monte-Carlo p-value (`method="mc"`; pass `seed` for reproducibility).
For other `p`, sign symmetry still gives `E v = 0` and `E vv' = I / D`, and
the p-values are simulated exactly from the base's direction law
(`method="mc"`). In one dimension the directions are signs, and the default
Rayleigh p-value is the exact binomial sign-test p-value.

{meth}`~cjd_flows.evaluation.RadialFlowEvaluator.test_spherical_symmetry`
combines a Kolmogorov-Smirnov test of the latent norms against the base norm
law with the directional p-value by Fisher's method (Ebner et al., Section
3.2). Under the null hypothesis, norm and direction are independent.

```python
res = ev.test_spherical_symmetry(seed=0)
print(res["p_value"], res["radial_p_value"], res["direction_p_value"])
print(res["effect_sizes"])               # shift, anisotropy_cv, worst_direction, ...
```

**Use held-out latents.** The radial p-value is exact only against a norm law
that was *not* fitted on the same latents. A learnable `RadialBase` (or a
recalibrated one) must be tested on held-out data. Otherwise the radial part
is too optimistic.

**p-values and effect sizes.** The significance of a fixed deviation grows
with `n`: on a large test set these exact tests reject almost every trained
model. A p-value says whether a deviation is detectable; it does not say
whether it matters.
{meth}`~cjd_flows.evaluation.RadialFlowEvaluator.directional_effect_sizes`
reports how large the deviation is. It gives the approximate shift of the
latent centre in latent standard deviations (`shift`), the coefficient of
variation of the directional variances (`anisotropy_cv`), and the variance
factor of the worst direction. Only the squared estimates
`mean_direction_sq` and `anisotropy_cv2` are unbiased (mean 0 for a radial
latent); they come with their exact null standard deviations.
`shift`, `anisotropy_cv` and the worst direction are biased upward under the
null, strongly so for large `D` and small `n` (`shift` of a perfectly radial
latent is about 0.25 on average for `n = 200`, `D = 3072`). Each is therefore
reported next to its Monte-Carlo null mean (`shift_null`,
`anisotropy_cv_null`, `worst_direction_null`); compare with that, not
with 0. Read both: compare effect sizes across
models or checkpoints, and use the p-value to see whether a difference is
more than noise.

```{image} ../images/eval_suite.svg
:alt: Overview of the evaluation suite
```
