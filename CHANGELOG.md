# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [semantic versioning](https://semver.org/).

## [Unreleased]

### Added

- Zenodo DOI for the software: `CITATION.cff` carries the concept DOI
  10.5281/zenodo.25764654 (all versions), and the README has a DOI badge and
  explains when to cite the software rather than the paper.

### Changed

- **Review checklist, second round of lessons** from the reviews of #151 to
  #160 (`.github/agent/review-checklist.md`): complements and lower tails,
  derivatives of iterative methods, ordering claims on dense grids, Monte
  Carlo at the range edges, checkpoint shapes, explicit factors, data helpers
  that follow the module's device, explicit overrides downstream, supported
  ranges, and a new section "Design and tests" (simplest approach, no
  process-wide side effects, deterministic tests, valid test references).
  The implementation agent is asked to take the simplest approach and to
  justify it in the PR ("Design choice"), and to design for a supported range
  stated in the task; the internal reviewer reports needlessly complex
  approaches and rates findings outside the supported range as low.
  MISSION.md explains the supported range and the `edge-case` label as the
  point to stop review rounds.

## [1.2.0] - 2026-12-29

This release extends the statistical tooling on the latent space: an anomaly
score that does not saturate in high dimension, conformal outlier testing with
false-discovery-rate control, minimal-volume one-class training, latent
recalibration, context-dependent regions and new tests of directional
uniformity. On the modelling side it adds a TarFlow-like `TransformerFlow`
with parallel sampling, circulant-diagonal channel mixing and a conditioner
with a certified Lipschitz bound. Existing code keeps working unchanged.

### Added

- **`hdr_tail` anomaly score and `NormDistribution.log_sf`** (#107):
  `anomaly_scores(..., kinds=("hdr_tail",))` returns
  `−log(1 − F_R(r)) = −log P(R ≥ r)` in float64, computed directly as an upper
  tail, so it stays finite and ranks like `latent_norm` far into the tail where
  `hdr` saturates at `1.0`. A NaN latent gives NaN, an infinite one `+inf`; it
  follows the same refusal rules as `hdr` and is part of `ALL_KINDS`. Every
  norm law gets `log_sf(r)` (float64): closed forms or continued fractions for
  the generalized-gamma family, Student-t, log-normal mixtures and splines,
  adaptive quadrature with an error check (and a `RuntimeWarning` if it does
  not converge) for `KhinchineNorm`, and table sums for `MonotoneProfileNorm`
  and `TabulatedNorm`. The numerical methods and their accuracy are described
  in the API reference of `cjd_flows.radial`.
- **`TransformerFlow` builder** (`cjd_flows.models`, also
  `cjd_flows.TransformerFlow`; registered, so `save`/`load` rebuild it): a
  TarFlow-like flow (Zhai et al. 2024, arXiv:2412.06329), `Patchify` ->
  `blocks` x `TransformerAutoregressive` with alternating direction -> `Shift`
  -> `GlobalScale` -> radial base. Token data `(N, D)` skip `Patchify`. The
  log-determinant is the single constant of `GlobalScale`. Example in
  `examples/transformer_flow.py`.
- **Parallel sampling for `TransformerAutoregressive`** (GS-Jacobi, Liu and
  Qin 2025, arXiv:2505.12849): `inverse(z, context, *, method="sequential" |
  "jacobi" | "gauss_seidel", tol=None, max_iter=None, block_size=None)`.
  Gauss-Seidel solves blocks of tokens in order with Jacobi iterations inside
  each block; a block of `L` tokens is exact after `L` passes. The iteration
  stops early at `tol` only when no derivative is taken, so reverse- and
  forward-mode derivatives are exact. Without convergence within `max_iter`
  or with non-finite values, the layer decodes sequentially and warns; under
  tracing, ONNX export and `torch.export` the parallel methods fall back to
  sequential decoding, and `torch.func.vmap` is not supported. The context
  manager `cjd_flows.bijections.transformer_inverse` selects the method for
  every such layer of a flow (`Flow.sample`, `rsample`, `generate`).
  `"sequential"` stays the default. Benchmark script
  `benchmarks/tarflow_sampling.py`.
- **Certified Lipschitz conditioner** (`LipschitzMLP` and `SandwichLayer` in
  `cjd_flows.conditioners`, Wang and Manchester, ICML 2023,
  arXiv:2301.11526): sandwich layers with a Cayley parameterization,
  `gamma`-Lipschitz in the joint input `(x, context)` for all parameter values
  (`gamma` in `[1e-6, 100]`, stored in the state_dict). The output gain is
  zero at initialization, so couplings start as the identity; additive
  couplings with this conditioner are `(1 + gamma)`-bi-Lipschitz, and
  `lipschitz_upper_bound` returns the certified bound. `to_sequential()`
  materializes an equivalent solve-free stack (piecewise affine with ReLU) for
  verification; `freeze()` / `freeze_conditioners` give solve-free copies,
  which `to_onnx` (with `freeze_linear=True`, the default) uses for export.
  The Cayley transform is evaluated in float64; modules can still be moved to
  `mps` and converted with `.half()` / `.float()`.
- **Circulant-diagonal channel mixing** (`CirculantDiagonalLinear` in
  `cjd_flows.bijections.linear`, CDFlow, Feng and Liao, NeurIPS 2025,
  arXiv:2510.25323): `W = D_1 C_2 D_3 ... D_{2m-1}` with `m` diagonal and
  `m - 1` circulant factors, `O(mn)` parameters, `O(mn log n)` forward and
  inverse via `rfft`/`irfft`, optional `unit_det`. The log-moduli are bounded
  by default (`max_log_modulus="auto"`, certified condition number at most
  `1e4`, so float32 round trips stay accurate); larger bounds or `None` opt
  out. Certified bounds on the condition number and the Lipschitz constants
  (`condition_number_bound`, `log_norm_bounds`, `max_condition_number`). Works
  with `merge_linear` and ONNX export with `freeze_linear=True`.
  Micro-benchmark against `LULinear` in `benchmarks/linear_layers.py`.
- **Tests of directional uniformity and spherical symmetry** in
  `RadialFlowEvaluator` (#148): `rayleigh_test` (mean direction, Paindaveine
  and Verdebout, Bernoulli 2016) and `bingham_test` (anisotropy, Cutting,
  Paindaveine and Verdebout, EJS 2020) on the L2 directions of the centred
  latents in any dimension, with Pearson type III, chi-squared, normal or
  exact Monte-Carlo p-values; `directional_effect_sizes` with null
  references; and `test_spherical_symmetry`, which combines a radial KS test
  of the latent norms with the directional tests by Fisher's method (Ebner,
  García-Portugués and Verdebout, arXiv:2501.10898). Learnable norm laws must
  be tested on held-out latents.
- **Conformal outlier testing with FDR control** (`cjd_flows.conformal`,
  Bates, Candès, Lei, Romano, Sesia, Annals of Statistics 51(1), 2023,
  arXiv:2104.08279): `bh_reject` (Benjamini-Hochberg, optional Storey
  correction, decided in exact rational arithmetic so ties with a threshold
  are rejected as BH prescribes), `ccv_sequence` and `conformal_pvalue_ccv`
  (calibration-conditional p-values with the generalized Simes or DKWM
  sequence), and `conformal_outlier_test`, which returns the rejection mask
  together with the latent radius `r` such that `reject == (scores > r)`: the
  rejection set is the complement of one latent ball. New metric
  `cjd_flows.scores.fdr_power` (false discovery proportion and power).
- **Context-dependent super-level-set regions** (`cjd_flows.conformal_cond`,
  Super-Level-Set Regression, arXiv:2605.06210): `MahalanobisFrontier`,
  `QuantileNet` (non-crossing quantiles), `fit_super_level_set` (alternating
  pinball and windowed volume steps), `frontier_log_volume` (exact volume)
  and `SuperLevelSetRegion` (marginal or PAC conformal calibration,
  `contains`, `log_volume(context)`, uniform `sample`). Vector data only; no
  union of regions yet.
- **OneFlow minimal-volume one-class training** (`cjd_flows.oneclass`,
  Maziarka et al., IEEE TPAMI 2022, arXiv:2010.03002): `bernstein_quantile`
  (smooth upper quantile of the latent norms), `region_log_volume` (exact),
  `minimal_volume_loss`, `fit_minimal_volume` (a wrapper around `fit`) and
  `refit_base` (maximum-likelihood refit of the radial base's norm law with
  `f` frozen). Calibrate the region afterwards with `ConformalRegion`. With
  it come:
  - `fit(..., loss_fn=...)`: a custom objective `(flow, x, context) -> scalar`
    replaces the likelihood, keeping EMA, clipping, schedule, early stopping
    and the non-finite guard; `TrainResult.objective` records it and
    `TrainResult.bits_per_dim` refuses non-likelihood losses.
  - `Flow.objective` (`"mle"`, `"minimal_volume"`,
    `"minimal_volume+refit_base"`), persisted by `io.save`/`io.load` (older
    files load as `"mle"`) and reported by `io.load_metadata`. For a flow
    whose likelihood was not fitted, `log_prob`, `latent_log_prob` and
    `export_module(mode="log_prob")` emit the new `LikelihoodNotFittedWarning`
    (also `cjd_flows.LikelihoodNotFittedWarning`) once per instance;
    `evaluate_nll`, `recalibration_report` and the base-dependent kinds of
    `anomaly_scores` raise `ValueError` unless
    `allow_unfitted_likelihood=True` is passed or `refit_base` was applied.
    Maximum-likelihood training resets the objective to `"mle"` once the
    restored weights contain at least one successful update.
  - `scores.anomaly_scores(..., p=None, center=None)`: geometry of the
    `latent_norm` score; `one_class_protocol` takes them from `fit_kwargs`.
  - `fit(..., drop_last=False)` and `TrainResult.restored_steps` (the number
    of successful optimizer steps in the weights the flow holds after `fit`).
- **Latent calibration error and radial latent recalibration** (Dheur & Ben
  Taieb, NeurIPS 2025, arXiv:2505.16636) in `cjd_flows.radial.recalibration`
  (also importable from `cjd_flows.radial`): `latent_norms`, `latent_pit`,
  `latent_ece` (L-ECE), `fit_latent_recalibration` (new `RadialBase` with a
  `TabulatedNorm` fitted to the calibration norms), `recalibrate_flow` (same
  bijection, so the log-determinant is unchanged), `recalibration_report`
  (before/after L-ECE, KS, NLL), and `TabulatedNorm` (KDE in `log r` with
  tails, usable for `d` in the hundreds, optional projection onto strictly
  decreasing profiles). Only for strictly decreasing profiles do latent and
  HDR calibration coincide.

### Changed

- `anomaly_scores` with the default `kinds=None` now also returns `hdr_tail`
  wherever `hdr` is available (it is in `ALL_KINDS`), and only `latent_norm` for flows whose likelihood was not
  fitted.
- NaN scores raise `ValueError` in the conformal p-value functions, including
  the existing `conformal_pvalue`; `+inf` ranks above every finite score.
- `fit`: a non-finite validation loss (also `-inf`) is never taken as the best
  state for `restore="best"` or as an improvement for early stopping.
- The `legacy` extra requires `pyro-ppl>=1.9.3`, the first release that works
  with torch 2.16, and no longer caps torch below 2.16. Pyro's JIT features
  are unavailable on torch 2.16; the legacy API does not use them.
- Citation and licence: `CITATION.cff` describes the software itself (the
  library author Faried Abu Zaid, the docs URL); the VeriFlow paper stays the
  preferred citation with all its authors. Citation metadata spell the
  surname correctly as "Abu Zaid", and the BibTeX key of the VeriFlow paper is
  now `AbuZaid_Neider_Yalciner_2026`. `LICENCE.md` uses the standard BSD
  3-Clause text with explicit copyright lines (appliedAI Institute for Europe
  gGmbH for code written before March 2026, Faried Abu Zaid since); the
  licence terms are unchanged.
- Development process (no effect on the installed package):
  - Release pipeline (adapted from AutStr): `prepare-release.yml` lets a
    sandboxed release agent prepare the changelog, docs check and
    announcement and push `release/vX.Y.Z`; `release.yml` links the PR
    `develop` -> `main` and creates a draft GitHub release; `publish.yml`
    uploads to PyPI when a GitHub release is published (instead of on tag
    pushes). Described in MISSION.md.
  - Agent review loop (`implement.yml`): revision mode on the PR branch with
    unresolved review threads and maintainer comments, an internal review
    gate against `.github/agent/review-checklist.md` with a re-review of the
    fixes, and complexity routing (`complexity:low` by Sonnet, everything
    else by Opus). The agent sandbox installs the `eval` and `onnx` extras.
  - The literature scout has no date cutoff any more (ranking by fit, then
    peer review, then recency; input `recent_months` replaces `weeks`),
    searches more thoroughly and runs Mondays at 05:17 UTC.
  - Dependabot opens weekly update PRs against `develop` for `uv.lock` and the
    GitHub Actions versions.
  - CI: new job `test (eval + onnx extras)`; the tests that need scipy,
    scikit-learn or onnx were skipped in every CI job before.

### Fixed

- The `hdr` score saturates at exactly `1.0` in high dimension (for a
  Gaussian base with `d = 784` from a latent norm of about 36 on, typical
  norms being about 28), so anomalies tie and the AUROC collapses (#107).
  `hdr` keeps its meaning (`F_R(r)`, in `[0, 1]`); the documentation now
  explains the saturation and recommends the new `hdr_tail` score there.
- Conditioners with context (`MLP`, `ConvNet`, `LipschitzMLP`, MADE, Jet and
  the autoregressive layers) no longer branch in Python on the context size:
  a graph traced with batch size 1 (the default example of `to_onnx`) now
  also accepts a larger batch with a `(B, c)` context.
- `to_onnx` no longer prints the legacy exporter's graph dump (about 80 kB on
  stdout for QK-RMSNorm models): models containing `nn.RMSNorm` go straight to
  the dynamo exporter, whose progress output is silenced; other models keep
  legacy-then-dynamo. If both exporters fail, the `RuntimeError` names both
  errors (#92).
- `LULinear(max_log_scale=...)`, `GINCoupling(clamp=...)` and
  `TransformerAutoregressive(clamp=...)` validate their bound: a float must be
  finite and lie in `[1e-6, 40]`, otherwise `ValueError` (`None` still means
  no clamp). Before, values such as `0`, `inf` or `1e39` gave an all-NaN
  layer, and a negative bound silently gave a wrong log-determinant.
- `ConformalRegion` no longer slices a shared 1-D context vector `(c,)` into
  batches as if it had one row per point (wrong or failing scores when the
  data exceeded `batch_size`); 1-D contexts are read as `Flow` reads them.
- The norm diagnostics of `RadialFlowEvaluator` rescale latents per row
  before taking their norm, so tiny or huge finite latents (`1e-200`,
  `1e200`) no longer underflow or overflow.

### Security

- The implementation agent runs every command in a bubblewrap sandbox
  (`.github/agent/sbx`: no network, empty environment, hidden home and runner
  temp dir, read-only system and `.git`), self-tested before each run and
  weekly, and reaches it only through a small MCP server instead of a Bash
  tool. Before, code the agent ran could read the Claude token from the
  environment of the Claude process.
- Claude's file tools in the agent workflows are limited by permission rules,
  repository settings files and `.mcp.json` are ignored, `.mcp.json` and
  `.claude/` are rejected in agent patches, and PR descriptions are accepted
  only as regular files. The sandbox refuses to bind the runner temp dir and
  `~/.claude`, `~/.config`, `~/.ssh`.
- The scout has no shell: it writes proposals to files and a separate job
  without the agent files them; it no longer has `id-token: write` or
  persisted checkout credentials.

## [1.1.0] - 2026-12-18

### Added

- **Conformal prediction regions** (`cjd_flows.conformal`): split-conformal
  regions `f^{-1}(B_p(c, q̂))` from the latent norm score (CONTRA, Fang, Tan,
  Huang, arXiv:2605.08561), with `latent_norm_score`, `conformal_radius`,
  `ConformalRegion` (`fit`, `contains`, `pvalue`, exact `log_volume`, uniform
  `sample`, residual variant via `predictor`), optional PAC
  (training-conditional) calibration via `delta`, conformal p-values with a
  guaranteed false-alarm rate, and `empirical_coverage`.
- Tutorial "Conformal prediction regions" in the docs.

## [1.0.1] - 2026-12-16

### Fixed

- The `legacy` extra now caps `torch<2.16`. torch 2.16 removed
  `torch.jit.script`, which pyro-ppl 1.9.2 calls on import, so
  `import cjd_flows.flows` failed with an `AttributeError`. The core is not
  affected.

## [1.0.0] - 2026-11-22

A new, pyro-free core. The constant Jacobian determinant is now part of the
API contract instead of a property of particular layer combinations. The
pyro-based API of 0.9 stays available as an optional extra.

### Added

- **Core** (`cjd_flows.core`): `Bijection` contract with `forward(x, context)`
  (data → latent), `inverse(z, context)` and `log_abs_det()`, which returns a
  constant 0-dim tensor; `Chain`, `InverseBijection` (`b.inv`), `Identity` and
  `Flow` with `log_prob`, `sample`, `rsample`, `transform`, `generate` and `fit`.
  Plain `nn.Module`s without hidden caches, so `.to()`, `.double()`,
  `state_dict` and `torch.compile` work as usual.
- **Builders** (`cjd_flows.models`): `USFlow(...)` and the verification preset
  `VeriFlow(...)` (piecewise affine, adjoint LU blocks, monotone L1-radial base).
- **Bijections** (`cjd_flows.bijections`): split and masked additive couplings,
  GIN couplings, autoregressive layers (MADE shifts, causal convolutions, and a
  causal transformer over tokens with an optional zero-sum scale), LU (free or unit
  determinant), Householder, orthogonal (Cayley / matrix exponential), ActNorm,
  `GlobalScale`, `Shift` (data-initialized bias with unit determinant),
  permutations, Squeeze, Haar wavelet and Patchify; `merge_linear` for export.
- **Conditioners** (`cjd_flows.conditioners`): `MLP`, `ConvNet` (1–3 spatial
  dimensions, optionally gated), `MADE` and `JetConditioner` (ViT with adaLN-zero
  context). All zero-initialize their output; optional spectral normalization
  with `lipschitz_upper_bound`.
- **Radial base distributions** (`cjd_flows.radial`): Lp-radial bases for any
  `p > 0` with learnable norm distributions (generalized Gamma and mixtures,
  monotone variants, Khinchine construction, monotone profile, spline,
  Student-t, LogNormal mixture), multi-centre `RadialMixture`, and level-set
  utilities (`udl_radius`, `hdr_pvalue`, `density_threshold_radius`,
  `udl_intervals`).
- **Training** (`cjd_flows.train.fit`): AdamW with warmup and cosine schedule,
  EMA, gradient clipping, validation and early stopping, bf16/fp16, noise
  augmentation and soft training, a separate learning rate for scale-like
  parameters, data-dependent initialization before the first step.
- **Data** (`cjd_flows.data`): toy 2-D datasets with exact densities, the MAF
  tabular benchmarks, image datasets, uniform dequantization and bits/dim helpers.
- **Scores and export**: anomaly scores (NLL, latent norm, typicality, HDR
  p-value) with AUROC/AUPR/FPR@95 (`cjd_flows.scores`); ONNX export of
  `log_prob`, `sample`, `forward` and `inverse` graphs for all bases
  (`cjd_flows.export`).
- **Evaluation suite** (`cjd_flows.evaluation`): `RadialFlowEvaluator`, moved
  from `cjd_flows.explib.eval` and extended to v1 flows with a radial or
  Gaussian base. Needs the `eval` extra, not pyro.
- **Saving and loading** (`cjd_flows.io`, also `cjd_flows.save` / `cjd_flows.load`):
  weights plus the JSON builder configuration (`USFlow`, `VeriFlow` or builders
  registered with `register_builder`), dtype and library version in a file read
  with `torch.load(..., weights_only=True)`; `load` rebuilds the flow, or loads
  into a given `model`.
- **Testing helpers** (`cjd_flows.testing`): `check_bijection`,
  `jacobian_log_abs_det` and `check_flow_normalization` for custom layers.
- Benchmark scripts in `benchmarks/` (density suite and a CIFAR-10 study).
- Documentation site (Sphinx): API reference and tutorials, built in CI and
  published to <https://usflows.github.io/cjd-flows/>.

### Changed

- Packaging moved from Poetry to [uv](https://docs.astral.sh/uv/) and hatchling.
  The core only depends on `torch` and `numpy`; everything else is an extra
  (`legacy`, `onnx`, `eval`, `vision`, `tabular`, `docs`).
- Requires Python ≥ 3.11 (3.10 has reached end of life; Pillow, pulled in by
  the `eval`/`vision` extras, no longer ships fixes for it).
- `pyro-ppl` is no longer a dependency of the core. The 0.9 API
  (`cjd_flows.flows`, `transforms`, `distributions`) needs the `legacy` extra.
- `LULinear.log_prior` uses the exact prior scaling `σ / (h·w·√c)` for the
  diagonal so that the total log-determinant has standard deviation `σ`.

### Removed

- The YAML/Ray experiment framework `cjd_flows.explib` (config parser,
  hyperparameter search, experiment datasets, TensorBoard visualization), the
  experiment runner `scripts/` with its launchers and `dockerfile`, the paper
  experiment configs in `experiments/` and the `experiments` extra. Paper experiments live in their own
  repositories; the last state is tagged `archive/explib-final`. Use
  `cjd_flows.evaluation` instead of `cjd_flows.explib.eval`.
- Support for Python 3.10.

### Fixed (0.9 API)

- Training: `shuffle=False` raised a swallowed `NameError`; bare `except`
  hid batch-loading errors; optimizer instances lost their state between calls;
  the log prior was not weighted by `1/N`.
- Conditioners: `CondConvNet(c_out=-1)` returned one channel too many;
  `ConvNet2D` and `GatedConv` did not preserve the spatial shape.
- Soft training: `sample` and the transform directions ignored the default context.
- Radial distributions: the `p = ∞` sampler never produced points on the
  negative faces; wrong L1 normalizer; wrong sample shapes for multi-dimensional
  events; integer `p` was rejected; a broken duplicate `Categorical` shadowed
  the working one.
- Evaluation suite: the HSIC independence test failed on GPU; plots changed
  the global matplotlib style; the NLL/latent-norm scatter plot flattened
  samples before the flow (broke image flows); binned uniformity mishandled
  directions on the bin edge.
- Transforms: Householder and rotation inverses, per-sample LeakyReLU
  log-determinant, block-LU sign, dtype handling of the LU transform, and the
  coupling mask is now a non-persistent buffer.

## [0.9.0]

Last release of the pyro-based implementation.
