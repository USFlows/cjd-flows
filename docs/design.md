# CJD-Flows v1 design

This document fixes the architecture of the pyro-free v1 core. All new code
follows it.

## Contract

See `src/cjd_flows/core.py`:

* `Bijection(nn.Module)` with
  * `forward(x, context=None) -> z` — **normalizing direction** (data → latent),
  * `inverse(z, context=None) -> x` — generative direction,
  * `log_abs_det() -> Tensor` — a 0-dim tensor; constant in `x` and `context`.
  * Class flags: `piecewise_affine` and `volume_preserving`.
* `Chain`, `InverseBijection` (`b.inv`), `Identity`.
* `BaseDistribution(nn.Module)` with `event_shape`, `log_prob(z) -> (B,)` and `sample(sample_shape)`.
* `Flow(bijection, base, context_dim=0, default_context=0.0)` with `log_prob`, `sample`, `rsample`, `transform`, `generate`, `log_abs_det` and `fit`.

## Conventions

* Tensors are `(B, *event_shape)`. Vector data is `(B, D)`. Spatial data is `(B, C, *spatial)` (1–3 spatial dims). The **channel dimension is dim 1**; for vectors, D is the channel dimension.
* No hidden caches and no custom `.to()` overrides. Masks, permutations and constant matrices are **buffers**. Create every tensor with the `device`/`dtype` of the parameters or the input (`x.new_*`, `torch.eye(n, device=..., dtype=...)`).
* `log_abs_det()` must be differentiable w.r.t. parameters and must not depend on the input. Layers whose determinant depends on the spatial size receive `event_shape` at construction.
* Every bijection must pass `cjd_flows.testing.check_bijection` in float64.
* Conditioners are plain `nn.Module`s `(B, C, *spatial)[, context (B, ctx)] -> (B, C_out, *spatial)`. **Their last layer is zero-initialized**, so every coupling starts as the identity.
* Docstrings are Google style with type hints. No bare `except`. Do not import pyro anywhere in the new modules.
* Optional dependencies (scipy, sklearn, onnx, torchvision, matplotlib) are imported lazily inside functions.

## Package layout (new modules)

| Module | Content |
|---|---|
| `core.py` | Contract, `Chain`, `Flow`, `StandardNormal` |
| `testing.py` | `check_bijection`, `jacobian_log_abs_det`, `check_flow_normalization` |
| `bijections/linear.py` | LU (free / SL(n) unit-det), Householder (efficient), orthogonal (Cayley / matrix-exp), circulant-diagonal (CDFlow, FFT; log-moduli bounded by default so that `cond(W) <= 1e4`, which keeps float32 round trips accurate, overall scale being ActNorm's job; every float log-scale bound of `LULinear`, `CirculantDiagonalLinear`, `GINCoupling` and `TransformerAutoregressive` must lie in `[1e-6, 40]`, finite in float32 also after zero-sum centring, whose effective log-scale is below `2 M`; `CirculantDiagonalLinear` multiplies `2m - 1` factors and so needs `M <= 40 / (2m - 1)`; `None` = no bound), ActNorm (free or zero-sum log-scale), `GlobalScale`, `Shift` (per-coordinate bias, det 1, data init), permutations, all applied channel-wise ("one-star conv") |
| `bijections/coupling.py` | Additive masked coupling (checkerboard / channel / custom mask), split coupling (channel/spatial, Jet-style), GIN coupling (zero-sum log-scale, bounded) |
| `bijections/autoregressive.py` | Autoregressive layers with det = 1: MADE shifts (vectors), causal convolutions, causal transformer over tokens |
| `bijections/reshape.py` | Squeeze (space-to-depth), Haar wavelet (orthonormal), Patchify |
| `conditioners.py` | `MLP`, `ConvNet` (gated, residual, ND), `MADE`, `JetConditioner` (ViT); optional spectral norm; zero-init output; `LipschitzMLP` (sandwich layers, certified Lipschitz bound `gamma`, zero-init gain `tanh(theta)`) |
| `radial/` | Lp-radial base distributions with learnable 1-D norm distributions (`norms.py`), geometry (`geometry.py`), `RadialBase` (`base.py`), multi-centre radial mixtures, level-set / HDR utilities (`levelsets.py`), latent calibration error and radial recalibration (`recalibration.py`) |
| `train.py` | `fit()` trainer: DataLoader, AdamW + warmup + cosine, EMA, grad clip, validation + early stopping, optional soft training / noise augmentation, AMP |
| `data/` | Preprocessing (uniform dequantization, affine scaling, bpd), toy 2-D datasets, MAF tabular benchmarks, image datasets |
| `scores.py` | Anomaly / OOD scores (NLL, latent norm, typicality, HDR p-value `hdr`, its negative log `hdr_tail` from `NormDistribution.log_sf`, which does not saturate in high dimension) and metrics (AUROC, AUPR, FPR@95) |
| `conformal.py` | Split-conformal prediction regions as pre-images of latent Lp balls (marginal and PAC calibration, conformal p-values, exact log-volume, uniform sampling, residual variant); conformal outlier testing with FDR control (BH/Storey, calibration-conditional p-values, rejection radius; Bates et al. 2023) |
| `conformal_cond.py` | Context-dependent super-level-set regions (arXiv:2605.06210): `MahalanobisFrontier` (`mu(x)`, lower-triangular `L(x)`), `QuantileNet`, volume-minimizing `fit_super_level_set`, exact `frontier_log_volume`, `SuperLevelSetRegion` (conformal calibration of `G/q`, membership, uniform sampling); vector data only |
| `oneclass.py` | OneFlow minimal-volume one-class objective (Maziarka et al., TPAMI 2022): Bernstein quantile of latent norms, exact region log-volume, `minimal_volume_loss`, `fit_minimal_volume` (a wrapper around `fit(loss_fn=...)`), `refit_base` (ML refit of the radial base with `f` frozen) |
| `evaluation.py` | `RadialFlowEvaluator`: latent norm-distribution and radiality diagnostics (KS, Wasserstein, PP/QQ/KDE, sign symmetry, simplex uniformity, HSIC, Rayleigh/Bingham Sobolev tests with effect sizes, spherical symmetry) for v1 and 0.9 flows (formerly `explib/eval.py`) |
| `io.py` | `save` / `load` with the recorded builder configuration (`register_builder`), weights-only file format |
| `export.py` | ONNX export wrappers (log_prob / sample / forward / inverse), `to_affine_network` |
| `models.py` | High-level builders (`USFlow`, presets) |

Legacy pyro-based modules (`flows.py`, `transforms.py`, `distributions.py`,
`networks.py`) stay importable for backward compatibility. pyro
becomes an optional `[legacy]` extra. The experiment framework `explib/` was
removed in 1.0 (tag `archive/explib-final`).

## Theory notes for implementers

* A constant-Jacobian flow cannot change the distribution of density values
  of its base (`μ(t) = vol{p>t}` is invariant up to the global scale). The
  learnable 1-D norm distribution of the radial base (introduced with
  VeriFlow) removes this limitation. Draxler et al. (ICML 2024) prove the
  corresponding non-universality of volume-preserving flows with a fixed
  base. The choice of `p` in the Lp norm does not change expressivity.
* Radial profile: `h(r) = p_R(r) / (d V_p r^{d-1})`, with `V_p = (2Γ(1+1/p))^d / Γ(1+d/p)` and `V_∞ = 2^d`. Use `lgamma`; never form `r^{d-1}`.
* Volume coordinate `t = V_p r^d`: `p_T(t) = h(r)`. A radially *decreasing*
  base corresponds to a decreasing 1-D density in `t`.
* Monotonicity: Gamma(k) norms are monotone iff `k ≤ d` and bounded iff
  `k ≥ d`. LogNormal norms are always "shell" profiles (non-monotone). The
  Khinchine construction `R = C·U^{1/d}` gives monotone profiles for any
  law of `C`.

## Training objectives other than maximum likelihood

`fit(..., loss_fn=...)` replaces the likelihood by a custom objective while
keeping EMA, clipping, the schedule, early stopping and the non-finite guard.
A flow trained so that its likelihood is not fitted records it in
`flow.objective` (`"mle"` by default; `"minimal_volume"` after
`oneclass.fit_minimal_volume`). `io.save`/`io.load` persist the attribute.
For such a flow `Flow.log_prob` emits `LikelihoodNotFittedWarning` once per
instance, and absolute-likelihood reports (`train.evaluate_nll`,
`radial.recalibration_report`, `TrainResult.bits_per_dim`) raise
`ValueError` unless the caller passes `allow_unfitted_likelihood=True` or the
base was refitted. `scores.anomaly_scores` computes only `latent_norm` by
default for such a flow and refuses the base-dependent `nll`, `typicality`,
`hdr` and `hdr_tail` scores under the same conditions. A flow trained with explicit
`p`/`center` is scored in that geometry with
`anomaly_scores(..., p=p, center=center)` (and
`ConformalRegion(..., p=p, center=center)`). Maximum-likelihood `fit`
relabels a flow `"mle"` only if the restored weights contain at least one
successful update. New reports of absolute
likelihoods call `core.check_likelihood_fitted`; code that evaluates
`base.log_prob` directly instead of `Flow.log_prob` calls
`Flow._warn_if_likelihood_not_fitted`.

`oneclass.refit_base(flow, x_heldout)` freezes `f` and fits the radial base's
norm distribution (optionally its centre) by maximum likelihood on the
latents; the objective becomes `"minimal_volume+refit_base"`. Limits of the
refit:

* It gives the best likelihood *given f*. With a fixed centre it cannot
  change the ordering of points by `||f(x) - c||`; with `refit_center=True`
  it only re-centres within the radial family.
* The misalignment between data density and latent norm that the OneFlow
  objective leaves stays: only the boundary of the `(1 - alpha)` region is
  trained, its interior is unconstrained.
* Maximum likelihood on a US flow trains `f` itself so that the density
  aligns with the latent norm (Abu Zaid et al., arXiv:2510.09452, the
  regularised Deep SVDD view). The gap between the refitted OneFlow NLL and
  the MLE NLL on held-out data measures the cost of that misalignment.
* No benchmark numbers are committed for this comparison; tests use toy data.
