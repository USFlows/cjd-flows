# Anomaly scores

With a radial base whose profile decreases with the radius, a uniformly
scaling flow ranks inputs by density through the latent norm, so `latent_norm`
and `nll` give the same ranking. For non-monotone profiles (e.g. the
unconstrained `"ggmix"`) the two can differ; use a monotone base
(`"ggmix-monotone"`, `"monotone"`, `"khinchine"`) when the latent norm should be
the anomaly score. {func}`~cjd_flows.scores.anomaly_scores` computes several
scores (higher = more anomalous) batch-wise:

| Score | Definition | Needs |
|---|---|---|
| `nll` | $-\log p(x)$ | any base |
| `latent_norm` | $\lVert f(x) - \mathrm{loc} \rVert_p$ | any base |
| `typicality` | $-\log p_R(\lVert z \rVert)$ | radial base; for other bases a {class}`~cjd_flows.scores.TypicalityScorer` fitted on reference data gives $\lvert \mathrm{nll}(x) - \overline{\mathrm{nll}}_{\mathrm{ref}} \rvert$ |
| `hdr` | radius CDF $F_R(\lVert z \rVert)$; for radially decreasing profiles this is the mass of the latent region more likely than $z$ (HDR p-value $= 1 -$ `hdr`) | radial base with a CDF |
| `hdr_tail` | $-\log(1 - F_R(\lVert z \rVert)) = -\log P(R \ge \lVert z \rVert)$, the negative log HDR p-value, computed directly as an upper tail in log space (float64) | radial base with a CDF |

**High dimensions: use `hdr_tail`, not `hdr`.** The latent norm concentrates on
a thin shell (around $\sqrt{d}$ for a Gaussian base), so a moderately larger
norm already pushes $F_R$ to within float64 resolution of 1: for $d = 784$
(MNIST) the chi CDF is exactly `1.0` from $\lVert z \rVert \approx 36$ on,
while typical norms are about 28. All clear anomalies then get the score
`1.0`, and the ties collapse the AUROC (issue #107). `hdr_tail` uses the
norm law's `log_sf` (e.g. $\log Q(d/2, r^2/2)$ for the Gaussian base) and stays
finite and strictly increasing in the norm wherever the norm density is
positive and $F_R$ is above the float64 underflow ($\approx 10^{-300}$), so it
ranks like `latent_norm`. Exception: with a `KhinchineNorm` base, `log_sf`
comes from an adaptive quadrature accurate to about $10^{-14}$ (relative), so
on plateaus of its mixing law radii whose true tail probabilities differ by
less than that may be ranked in reverse. A NaN latent gives a NaN score (the detection
metrics then raise), an infinite one `+inf`. A `TabulatedNorm` without a tail
has no mass beyond its last knot; there `log_sf` returns a finite, strictly
decreasing surrogate (about $-700 - \kappa \log(r / r_{\mathrm{last}})$), a
tie-breaker rather than a probability.

```python
import torch
from cjd_flows import USFlow, fit
from cjd_flows.data.toy import make_toy
from cjd_flows.scores import anomaly_scores, detection_metrics

x_train = make_toy("two_moons", 20_000, seed=0)
x_in = make_toy("two_moons", 2_000, seed=1)       # normal test data
x_out = 4 * torch.rand(2_000, 2) - 2               # anomalies: uniform on a box

flow = USFlow((2,), blocks=8, base="ggmix-monotone")   # decreasing profile: norm ranks by density
fit(flow, x_train, epochs=30, lr=1e-3)

s_in = anomaly_scores(flow, x_in)
s_out = anomaly_scores(flow, x_out)
for kind in s_in:
    print(kind, detection_metrics(s_in[kind], s_out[kind]))   # AUROC, AUPR, FPR@95
```

{func}`~cjd_flows.scores.detection_metrics` treats the anomalies as the
positive class. {func}`~cjd_flows.scores.one_class_protocol` runs the "train on
one class, test against the rest" protocol for a list of classes.

Uniformly scaling flows for one-class classification are studied in Abu Zaid
et al. (2025), [arXiv:2510.09452](https://arxiv.org/abs/2510.09452).
