# Conformal prediction regions

A trained flow gives model-based level sets (see
{func}`~cjd_flows.radial.levelsets.udl_radius`): they contain mass $1-\alpha$
*if the model is exact*. Split-conformal calibration on held-out data turns
the same construction into a region with a **distribution-free coverage
guarantee**, whatever the quality of the fit.
{class}`~cjd_flows.conformal.ConformalRegion` implements this with the latent
norm as score (CONTRA, Fang, Tan and Huang,
[arXiv:2605.08561](https://arxiv.org/abs/2605.08561)):

$$
C = f^{-1}\bigl(B_p(c, \hat q)\bigr), \qquad
\hat q = s_{(k)}, \quad s_i = \lVert f(y_i) - c \rVert_p ,
$$

where $s_{(k)}$ is the $k$-th smallest calibration score.

```python
import torch
from cjd_flows import USFlow, fit
from cjd_flows.conformal import ConformalRegion, empirical_coverage
from cjd_flows.data.toy import make_toy

# eight_gaussians draws i.i.d. points, as the guarantees require
x_train = make_toy("eight_gaussians", 20_000, seed=0)
x_cal = make_toy("eight_gaussians", 2_000, seed=1)     # held out from training
x_test = make_toy("eight_gaussians", 5_000, seed=2)

flow = USFlow((2,), blocks=8, base="ggmix-monotone")
fit(flow, x_train, epochs=30, lr=1e-3)

region = ConformalRegion(flow, alpha=0.1).fit(x_cal)
print(region.radius, region.log_volume().item())
print(empirical_coverage(region, x_test))        # ≈ 0.9; at least 0.9 on average
```

## What is guaranteed

- **Marginal coverage** (`delta=None`, the default). If calibration and test
  points are exchangeable, $P(y \in C) \ge 1 - \alpha$, with
  $k = \lceil (n+1)(1-\alpha) \rceil$. The probability is over the calibration
  set *and* the test point: a single calibrated region may cover slightly less
  or more. Without ties, coverage is also at most $1 - \alpha + 1/(n+1)$.
- **PAC coverage** (`delta` given). If calibration and test points are
  i.i.d., then with probability at least $1 - \delta$ over the calibration
  set, the calibrated region covers at least $1 - \alpha$. The rank $k$ is
  chosen from the binomial tail, so the radius is a little larger (for
  $n = 10\,000$, $\alpha = 0.05$, $\delta = 0.01$ the quantile level is
  0.9551 instead of 0.9501).
- **Not guaranteed:** coverage conditional on a context $x$ (only marginal
  over $x$), coverage under distribution shift, and anything if the
  calibration data were used for training.

```python
pac = ConformalRegion(flow, alpha=0.1, delta=0.01).fit(x_cal)
print(pac.radius > region.radius)                # True: the price of the PAC guarantee
```

## What the constant determinant adds

The guarantee holds for any flow. With a constant Jacobian determinant and a
radially decreasing base, two things come on top:

- the region is a **density level set of the model**, i.e. the model's
  highest-density region rescaled to guaranteed coverage;
- its **volume is exact**: $\log \mathrm{vol}(C) = \log V_p + d \log \hat q -
  \log\lvert\det J_f\rvert$ ({meth}`~cjd_flows.conformal.ConformalRegion.log_volume`),
  so regions of different models can be compared by size directly. For flows
  with an input-dependent determinant the volume has to be estimated.

{meth}`~cjd_flows.conformal.ConformalRegion.sample` draws points uniformly
from the region (uniform in the latent ball, pushed through $f^{-1}$, which
preserves uniformity because the determinant is constant).

## Conformal p-values for anomaly detection

The same calibration scores give p-values
$p(y) = \bigl(1 + \#\{i : s_i \ge s(y)\}\bigr) / (n+1)$. For normal data
$P(p \le \alpha) \le \alpha$, so flagging $p \le \alpha$ has a **guaranteed
false-alarm rate**, unlike the model-based
{func}`~cjd_flows.radial.levelsets.hdr_pvalue`:

```python
x_out = 8 * torch.rand(2_000, 2) - 4              # anomalies: uniform on a box
print((region.pvalue(x_test) <= 0.05).float().mean())   # false-alarm rate ≈ 0.05 or less
print((region.pvalue(x_out) <= 0.05).float().mean())    # detection rate
```

## Conditional flows and the residual variant

For conditional flows pass `context_cal` to `fit` and `context` to the other
methods. With a point predictor `g`, `ConformalRegion(flow, predictor=g)`
models the residuals $y - g(x)$ (ResCONTRA); then `x_cal` / `x` are the
predictor inputs. In both cases coverage is marginal over the context. Flow
and predictor are evaluated in eval mode, so BatchNorm or dropout do not
change the scores.

## Training for a small region: OneFlow

Maximum likelihood fits the whole density. If only the region matters, the
OneFlow objective (Maziarka et al., TPAMI 2022) trains the flow so that the
region containing a fraction $1-\alpha$ of the training data has minimal
volume. With a constant determinant that volume is exact, so the loss is
exact as well. Calibrate the radius afterwards on held-out data to get the
coverage guarantee:

```python
from cjd_flows.oneclass import fit_minimal_volume, refit_base

one = USFlow((2,), blocks=4, hidden=(64,), base="gg")
x_val = make_toy("eight_gaussians", 2_000, seed=3)
fit_minimal_volume(one, x_train, x_val, alpha=0.05, epochs=50)   # sets one.objective = "minimal_volume"
region = ConformalRegion(one, alpha=0.05).fit(x_cal)
print(region.log_volume().item(), empirical_coverage(region, x_test))
```

The density of such a flow is still valid, but its absolute values were not
fitted: `one.log_prob` warns once (`LikelihoodNotFittedWarning`), and
`evaluate_nll` refuses to run. `refit_base(one, x_heldout)` (held-out data; the refit does not change $f$, so the conformal region stays valid) fits the base's
norm distribution with `f` frozen; after that, NLL reports are allowed
(objective `"minimal_volume+refit_base"`).
