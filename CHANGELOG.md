# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [semantic versioning](https://semver.org/).

## [Unreleased]

### Added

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

- **`hdr_tail` anomaly score and `NormDistribution.log_sf`** (#107):
  `anomaly_scores(..., kinds=("hdr_tail",))` returns
  `−log(1 − F_R(r)) = −log P(R ≥ r)` in float64, computed directly as an
  upper tail in log space (below the median as `−log1p(−F)` with `F` computed
  directly, so small CDF values are resolved too). It is strictly increasing in the
  latent norm wherever the density is positive and the CDF is above the
  float64 underflow, so it ranks like `latent_norm` (for `KhinchineNorm`
  bases only up to the quadrature tolerance of about `1e-14` relative, on
  plateaus of the mixing law); a NaN latent gives NaN
  (not the most typical score) and an infinite one `+inf`. It stays finite far into the tail and
  is in `ALL_KINDS`; it follows the same `LikelihoodNotFittedWarning` /
  refusal rules as `hdr`. Every norm law gets `log_sf(r)` (float64; the base
  class falls back to `log1p(−cdf)`, which saturates): chi for
  `StandardNormal` and `GeneralizedGamma(Mixture)` / `GammaMixture` /
  `WeibullMixture` via `log Q(a, x)` (`torch.special.gammaincc`, Legendre's
  continued fraction, DLMF 8.9.2, where it underflows, and the series of
  DLMF 8.7.1 for shapes `a < 1` at `x <= 1.5`, where `Q ≈ a E_1(x)` is tiny
  and `gammaincc` cancels up to `x = 1.1`;
  log-sum-exp over components), `LogNormalMixture` and `SplineNorm` via
  `log_ndtr` / `-softplus` (component CDFs as `exp(log_ndtr)`, since
  `torch.special.ndtr` returns 0 below `z ≈ -8.3`), `StudentTNorm` via the
  incomplete beta continued fraction (DLMF 8.17.22), `KhinchineNorm` via
  `E[S_C(r e^{E/d})]` by adaptive windowed Clenshaw–Curtis quadrature with
  an error check (so separated mixing components are not missed; relative
  tolerance `1e-14` of each window's own mass plus `1e-3` of the accumulated
  integral, plus the rounding noise of the integrand; a `RuntimeWarning` if
  `max_iter` windows do not suffice or windows are accepted unchecked, and
  then the value is clamped to its upper bound `min(0, log S_C)` and not
  routed to the below-median branch) and below the median
  `log1p(−F_R)` with `F_R = E[F_C(r e^{E/d})]` by the same quadrature (so
  narrow or separated components are resolved there too; float64 also for
  float32 modules), `MonotoneProfileNorm` by suffix sums of its grid
  plus quadrature of the exact density beyond it, and `TabulatedNorm` by
  survival sums of its segment masses and the exact Gaussian tail; without a
  tail it has no mass beyond the last knot, and `log_sf` returns a finite,
  strictly decreasing tie-breaking surrogate there (phantom mass `e^{-700}`
  decaying like `(r / r_last)^{-κ}`) instead of tied `-inf` values.

- **Release pipeline** (adapted from AutStr): the manual workflow
  `prepare-release.yml` lets a release agent (Opus, sandboxed like the
  implementation agent) turn "Unreleased" into the version section, check
  README and docs and write an announcement; fixed steps set the version and
  push `release/vX.Y.Z`. `release.yml` links the PR `develop` -> `main` once
  the release PR is merged and creates a draft GitHub release from the merge
  into `main`. `publish.yml` now uploads to PyPI when a GitHub release is
  published (instead of on tag pushes). The process is described in
  MISSION.md.

- **Parallel sampling for `TransformerAutoregressive`** (GS-Jacobi, Liu and
  Qin 2025, arXiv:2505.12849): `inverse(z, context, *, method="sequential" |
  "jacobi" | "gauss_seidel", tol=None, max_iter=None, block_size=None)`.
  Jacobi iterates `x <- invert(z, params(x))` over all tokens in parallel
  from `x^0 = z`. Gauss-Seidel solves blocks of `block_size` tokens in order
  (default `ceil(N / 8)`), with Jacobi inside each block and the keys and
  values of finished blocks cached. Because the map is causal, a block of `L`
  tokens is exact after `L` passes, also with `scale=True`. The iteration
  stops early once `|x^{k+1} - x^k| <= tol (1 + |x^{k+1}|)` (default
  `16 eps` of the dtype), but only when no derivative is taken: `tol=0` never
  stops early, and when autograd is enabled and `z`, the context or a
  parameter requires grad, when an input or parameter is a forward-mode dual
  tensor (`torch.autograd.forward_ad`, also under `torch.no_grad()`), or
  inside a `torch.func` transform (`jvp`, `jacfwd`, `jacrev`, ...), every block
  runs its full length, so reverse- and forward-mode derivatives through the
  parallel inverse are exact (an early stop can leave the right values with
  wrong derivatives). Batched `torch.func.vmap` is not supported by the
  parallel methods (data-dependent convergence checks). If it has not converged within `max_iter`, or
  produces non-finite values, the layer decodes sequentially and emits a
  `RuntimeWarning`. The context manager `cjd_flows.bijections.transformer_inverse`
  selects the method for every such layer of a flow (`Flow.sample`,
  `rsample`, `generate`). `"sequential"` stays the default and is unchanged.
  Under `torch.jit.trace`, ONNX export or `torch.export` the parallel methods
  fall back to sequential decoding (a trace would freeze the iteration
  count), with a `RuntimeWarning` except under strict `torch.export`, whose
  Dynamo tracer drops Python warnings. New benchmark script
  `benchmarks/tarflow_sampling.py` (time, number of passes including the
  cache-filling passes, fallback flag, round-trip error).
- **`TransformerFlow` builder** (`cjd_flows.models`, also `cjd_flows.TransformerFlow`;
  registered, so `save`/`load` rebuild it): TarFlow-like flow (Zhai et al. 2024,
  arXiv:2412.06329) `Patchify` -> `blocks` x `TransformerAutoregressive` with
  alternating `reverse` -> `Shift` -> `GlobalScale` -> radial base. Token data
  `(N, D)` skip `Patchify`; no channel mixing (dim 1 indexes tokens). The
  log-determinant is the single constant of `GlobalScale`. Example in
  `examples/transformer_flow.py` (noise augmentation via `NoiseAugmentation`).
- **Certified Lipschitz conditioner** (`LipschitzMLP` and `SandwichLayer` in
  `cjd_flows.conditioners`, Wang and Manchester, ICML 2023,
  arXiv:2301.11526): sandwich layers
  `h -> sqrt(2) A^T Psi act(sqrt(2) Psi^{-1} B h + b)` with a Cayley
  parameterization, 1-Lipschitz for all parameter values (activations
  slope-restricted in `[0, 1]`: ReLU, LeakyReLU, tanh, ELU). The network is
  `gamma`-Lipschitz in the joint input `(x, context)` by construction
  (`gamma` in `[1e-6, 100]`, so that couplings stay invertible in float32;
  stored in the state_dict); the output gain `tanh(theta)` is zero at
  initialization (identity couplings) and bounded by 1, and
  `lipschitz_upper_bound` returns `gamma * |gain|`. Additive couplings with
  this conditioner are `(1 + gamma)`-bi-Lipschitz with log-determinant 0.
  `to_sequential()` materializes an equivalent solve-free stack (piecewise
  affine with ReLU) for verification; `freeze()` /
  `freeze_conditioners` give solve-free copies, which `to_onnx` (with
  `freeze_linear=True`, the default) uses so flows with this conditioner
  can be exported. The Cayley transform is evaluated in float64 (float32
  loses the identity in `I + Y^T Y` for large `Y`; on `mps`, which has no
  float64, on the CPU). The snapshot uses exactly the per-layer weights of
  the forward pass (`Linear(sqrt(2) Psi_k^{-1} B_k, b_k) -> act ->
  Linear(sqrt(2) A_k^T Psi_k)`, computed in float64 and cast once), after
  the input scaling `sqrt(gamma)` (`ElementwiseAffine`, a buffer in the
  state_dict; ONNX `Mul`). It does not merge across layers as Eq. 8 of the
  paper does, which overflowed, underflowed or silently dropped terms in
  float32 for extreme `d`, and does not keep `exp(+-d_k)` as separate
  scalings, which overflow where a small Cayley entry keeps the live
  weights finite. It evaluates the same products as the live network and
  so is finite wherever that is; a weight that is not finite in the
  parameter dtype raises `ValueError`. The float64 buffers `gamma_` / `bound_` (zero-dimensional;
  a loaded value of another shape, non-finite or out of range raises
  `ValueError` and changes nothing) stay float64 under
  `.half()` / `.float()` and are never passed to the conversion function, so
  modules (and flows containing them) can be moved to `mps`, where the
  buffers stay on the CPU. Activation modules are copied (into the layers and into
  snapshots). Snapshots have `requires_grad=False`, the
  frozen copy stores its bound in the state_dict (`bound_`, float64; a loaded
  value that is not finite or outside `[0, 100]` raises `ValueError`), and a
  conditioner shared by several couplings is frozen under every alias.
- **Sobolev tests of directional uniformity and a spherical-symmetry test**
  in `RadialFlowEvaluator` (#148). `rayleigh_test` (mean direction,
  Paindaveine and Verdebout, Bernoulli 2016) and `bingham_test` (anisotropy,
  Cutting, Paindaveine and Verdebout, EJS 2020) work on the L2 directions of
  the centred latents in any dimension. They cost `O(nD)` and
  `O(nD min(n, D))`, computed in float64, with a blocked Gram matrix when
  `D > n`. The p-value methods are `"pearson3"` (exact null mean, variance and
  third moment; the default for `p = 2` and `n >= 20`), `"chi2"`, `"normal"`,
  and `"mc"` (exact Monte Carlo from the base's direction law, the default for
  `p != 2` and for `n < 20`; for `D = 1` the default Rayleigh p-value is the
  exact binomial sign test). Monte-Carlo null directions for small `p` are
  generated in log space, so they stay finite where the Lp-unit coordinates
  underflow. Observed latents are rescaled per row before their L2 direction
  and their norm are taken, so tiny or huge finite latents (`1e-200`,
  `1e200`) do not underflow or overflow; this also makes the existing norm
  diagnostics of `RadialFlowEvaluator` exact for such latents.
  `directional_effect_sizes` gives an unbiased squared mean direction and
  squared coefficient of variation of the directional variances with their
  exact null standard deviations, the derived `shift` and `anisotropy_cv`
  (biased upward) with Monte-Carlo null means, and the worst-direction
  variance factor with a Monte-Carlo null reference.
  `test_spherical_symmetry` combines a radial KS test of the latent norms with
  the directional tests (Bonferroni) by Fisher's method (`chi2(4)`, Ebner,
  García-Portugués and Verdebout, arXiv:2501.10898) and reports the effect
  sizes; for `D = 1` the default directional part is Rayleigh alone (Bingham
  is undefined there). Learnable norm laws must be tested on held-out latents.
  `_simulate_lp_directions` accepts an optional `numpy` generator.
- **Conformal outlier testing with FDR control** (`cjd_flows.conformal`,
  Bates, Candès, Lei, Romano, Sesia, Annals of Statistics 51(1), 2023,
  arXiv:2104.08279): `bh_reject` (Benjamini-Hochberg, optional Storey
  correction), `ccv_sequence` and `conformal_pvalue_ccv`
  (calibration-conditional p-values with the generalized Simes or DKWM
  sequence, valid with probability `1 - delta` over the calibration set), and
  `conformal_outlier_test` (latent norm scores, marginal or conditional
  p-values, BH), which returns the rejection mask together with the latent
  radius `r` such that `reject == (scores > r)`: the rejection set is the
  complement of one latent ball (scores and radius are returned in the common
  dtype of calibration and test scores, so this holds for mixed dtypes too).
  Storey's `lambda` must lie on the grid
  `K / (n + 1)` required by the paper's Theorem 3 (exactly the float
  `K / (n + 1)`; other values raise `ValueError`). The BH comparison
  `p_(k) <= k alpha / m` is decided in exact rational arithmetic (also where
  `alpha / m` is subnormal or underflows), so p-values
  that tie with a threshold (the normal case on the conformal grid
  `j / (n + 1)`) are rejected as BH prescribes. NaN scores raise `ValueError`
  in the conformal p-value functions, including the existing
  `conformal_pvalue`; `+inf` ranks above every finite score. New metric
  `cjd_flows.scores.fdr_power` (false discovery proportion and power).
- **OneFlow minimal-volume one-class training** (`cjd_flows.oneclass`,
  Maziarka et al., IEEE TPAMI 2022, arXiv:2010.03002): `bernstein_quantile`
  (smooth upper `(1 - alpha)`-quantile of the latent norms, Eq. 3, weights in
  float64 log space), `region_log_volume` (exact
  `log V_p + D log r - log|det J_f|`, Observation 1),
  `minimal_volume_loss` and `fit_minimal_volume` (a thin wrapper around
  `fit`; freezes the trailing `GlobalScale` layers when the centre is zero,
  the only case in which the loss is scale invariant),
  and `refit_base` (maximum-likelihood refit of the radial base's norm law,
  optionally its centre, with `f` frozen; raises `ValueError` and leaves the
  flow unlabelled if no state has a finite NLL). Calibrate the region afterwards
  with `ConformalRegion`.
- `fit(..., loss_fn=...)`: a custom objective `(flow, x, context) -> scalar`
  replaces the likelihood, keeping EMA, clipping, schedule, early stopping and
  the non-finite guard; `TrainResult.objective` records it and
  `TrainResult.bits_per_dim` refuses non-likelihood losses. The default
  behaviour is unchanged, except that maximum-likelihood training resets a
  flow's `objective` to `"mle"` once the restored weights contain at least
  one successful update.
- `Flow.objective` (`"mle"`, `"minimal_volume"`,
  `"minimal_volume+refit_base"`), persisted by `io.save`/`io.load` (files
  without it load as `"mle"`) and reported by `io.load_metadata`. For a flow
  whose likelihood was not fitted, `Flow.log_prob` emits the new
  `LikelihoodNotFittedWarning` once per instance, and `evaluate_nll` and
  `recalibration_report` raise `ValueError` unless
  `allow_unfitted_likelihood=True` is passed or `refit_base` was applied.
  For such flows `scores.anomaly_scores` computes only `latent_norm` by
  default and raises for the base-dependent `nll`, `typicality` and `hdr`
  (same override); `Flow.latent_log_prob` and `export_module(mode="log_prob")`
  warn like `log_prob`. `recalibrate_flow` keeps the objective of the
  original flow.
- `scores.anomaly_scores(..., p=None, center=None)`: geometry of the
  `latent_norm` score, e.g. the `p`/`center` passed to `fit_minimal_volume`;
  `one_class_protocol` takes them from `fit_kwargs`.
- `fit(..., drop_last=False)`: optionally drop the incomplete last training
  batch. `fit_minimal_volume` enables it when the data has at least
  `batch_size` points and warns if any training batch has `n * alpha < 1`
  (for a `DataLoader`, batch sizes follow the length of its sampler).
- `fit`: a non-finite validation loss (now also `-inf`, e.g. a degenerate
  minimal-volume region) is never taken as the best state for
  `restore="best"` or as an improvement for early stopping.
- `TrainResult.restored_steps`: the number of successful optimizer steps
  contained in the weights the flow holds after `fit`.

- **Circulant-diagonal channel mixing** (`CirculantDiagonalLinear` in
  `cjd_flows.bijections.linear`, CDFlow, Feng and Liao, NeurIPS 2025,
  arXiv:2510.25323): `W = D_1 C_2 D_3 ... D_{2m-1}` with `m` diagonal and
  `m - 1` circulant factors, applied channel-wise; `O(mn)` parameters and
  log-determinant, `O(mn log n)` forward and inverse via `rfft`/`irfft`.
  Real and invertible (log-modulus plus sign or phase for every entry, `rfft`
  half-spectrum with real DC/Nyquist terms); the log-moduli are bounded by
  default for the working precision (`max_log_modulus="auto"`,
  `M = ln(1e4) / (2 (2m - 1))`, about 1.5 for `m = 2`), so the certified
  condition number is at most `1e4`, float32 round trips stay accurate and
  `log_abs_det()` stays consistent with the map; scale is left to `ActNorm`.
  Larger float values (up to `40 / (2m - 1)`, so that the product of the `2m - 1`
  factors stays finite in float32; values outside `[1e-6, 40 / (2m - 1)]` raise
  `ValueError`) or `max_log_modulus=None` opt out and can make float32
  round trips inaccurate. Log-determinant over the
  full spectrum, optional `unit_det` (zero-sum log-moduli), and certified bounds
  on the condition number and the
  Lipschitz constants (`condition_number_bound`, `log_norm_bounds`,
  `max_condition_number`, which is `inf` when the bound exceeds the float
  range). Works with `merge_linear` and ONNX export with
  `freeze_linear=True`. Micro-benchmark against `LULinear` in
  `benchmarks/linear_layers.py`.
- **Context-dependent super-level-set regions** (`cjd_flows.conformal_cond`,
  Super-Level-Set Regression, arXiv:2605.06210): `MahalanobisFrontier`
  (`G = ||L(x)(f(y; x) - mu(x))||^2`, zero-initialised so `G = ||z||^2`),
  `QuantileNet` (non-crossing quantiles of `log G`), `fit_super_level_set`
  (alternating pinball and windowed volume steps, with the Jacobian term),
  `frontier_log_volume` (exact volume) and `SuperLevelSetRegion` (marginal or
  PAC conformal calibration of `G/q`, `contains`, `log_volume(context)`,
  uniform `sample`). Vector data only; no union of regions yet.

### Fixed

- The `hdr` score saturates at exactly `1.0` in high dimension (for a
  Gaussian base with `d = 784` from a latent norm of about 36 on, typical
  norms being about 28), so anomalies tie and the AUROC collapses (#107).
  `hdr` keeps its meaning (`F_R(r)`, in `[0, 1]`); the documentation now
  explains the saturation and recommends the new `hdr_tail` score there.
- Conditioners with context (`MLP`, `ConvNet`, `LipschitzMLP`, MADE, Jet
  and the autoregressive layers, via `_prepare_context`) no longer branch in
  Python on the context size: a graph traced with batch size 1 (the default
  example of `to_onnx`) now also accepts a larger batch with a `(B, c)`
  context instead of failing in a fixed `reshape(1, c)`.
- `to_onnx` no longer prints the legacy exporter's graph dump (about 80 kB on
  stdout for QK-RMSNorm models): with the automatic choice, models containing
  `nn.RMSNorm` (at any opset) go straight to the dynamo exporter, whose
  progress lines and torchvision registry warnings are silenced; other models
  keep legacy-then-dynamo. Nothing is captured or redirected. If both
  exporters fail, the `RuntimeError` names both errors, truncated, and chains
  the full one (#92).

### Security

- The implementation agent runs every command in a bubblewrap sandbox
  (`.github/agent/sbx`: no network, empty environment, hidden home and runner
  temp dir, read-only system and `.git`), self-tested before each run and
  weekly (`sandbox-selftest.yml`). Before, code the agent ran could read the
  Claude token from the environment of the Claude process. The agent has no
  Bash tool: it calls the sandbox through a small MCP server
  (`.github/agent/sbx_mcp.py`) that passes the command to `sbx` without a
  host shell, so no variable expansion or redirection happens outside.
- Claude's file tools in the agent workflows are limited by permission rules
  (edits only in the workspace, no reads of `/proc`, the runner temp dir or
  Claude's config), and repository settings files are ignored
  (`--setting-sources user`). The PR description is accepted only as a regular
  file (no symlinks to host files).
- The scout has no shell: it writes proposals to files and a separate job
  without the agent files them; it no longer has `id-token: write` or
  persisted checkout credentials.

### Added

- Latent calibration error and radial latent recalibration (Dheur & Ben Taieb,
  NeurIPS 2025, arXiv:2505.16636) in `cjd_flows.radial.recalibration`:
  `latent_norms`, `latent_pit`, `latent_ece` (L-ECE), `fit_latent_recalibration`
  (new `RadialBase` with a `TabulatedNorm` fitted to the calibration norms),
  `recalibrate_flow` (same bijection, so the log-determinant is unchanged),
  `recalibration_report` (before/after L-ECE, KS, NLL), and `TabulatedNorm`
  (KDE in `log r` with tails, log-domain tables that also work for `d` in the
  hundreds, optional projection onto strictly decreasing profiles via a concave
  majorant). Only for strictly decreasing profiles do latent and HDR calibration
  coincide.

### Fixed

- `LULinear(max_log_scale=...)` is validated like
  `CirculantDiagonalLinear(max_log_modulus=...)`: a float must be finite and
  lie in `[1e-6, 40]` (finite in float32), otherwise `ValueError` (`None` still means no clamp).
  Before, `0`, `inf`, `1e39` and `1e-46` gave an all-NaN layer (or a float32
  `RuntimeError`) and a negative bound such as `-2` silently gave
  `log_diag() = -2` and a log-determinant of `-6` instead of `0` at identity
  initialisation. The check is one shared helper in `cjd_flows.bijections.linear`;
  `GINCoupling(clamp=...)` and `TransformerAutoregressive(clamp=...)`, which
  write the same soft clamp inline and gave NaN for the same values, use it too.
  Zero-sum centring (`unit_det`, GIN, TransformerAR) can double the raw
  log-scale (effective value below `2 M`), so the maximum 40 gives `2 M = 80 <
  ln(FLT_MAX) ≈ 88.7`: an accepted bound keeps `exp` finite in float32 even
  after centring (a round trip at that conditioning is not accurate).
  `CirculantDiagonalLinear` multiplies `2m - 1` factors, so it additionally
  requires `2 M (2m - 1) <= 80`, i.e. `M <= 40 / (2m - 1)`.

### Changed

- `ConformalRegion` no longer slices a shared 1-D context vector `(c,)` into
  batches as if it had one row per point (wrong or failing scores when the
  data exceeded `batch_size`); 1-D contexts are read as `Flow._context`
  reads them.
- The `legacy` extra requires `pyro-ppl>=1.9.3`, the first release that works
  with torch 2.16, and no longer caps torch below 2.16. Pyro's JIT features
  are unavailable on torch 2.16; the legacy API does not use them.

- `CITATION.cff` now describes the software itself: the library author
  (Faried Abu Zaid) instead of the VeriFlow paper authors, and the docs URL
  instead of the paper's DOI and URL. The paper stays the preferred citation
  with all its authors.
- Citation metadata (`CITATION.cff`, `CITATION.bib`, README, docs) spell the
  surname correctly as "Abu Zaid" (given name "Faried"); the BibTeX key of the
  VeriFlow paper is now `AbuZaid_Neider_Yalciner_2026`.
- `LICENCE.md` uses the standard BSD 3-Clause text with explicit copyright
  lines: appliedAI Institute for Europe gGmbH for code written before the move
  to the USFlows organization (March 2026), Faried Abu Zaid for code written
  since. The licence terms are unchanged.
- The literature scout has no date cutoff any more: it ranks candidates by fit,
  then peer-reviewed over preprint, then recency (input `recent_months`,
  default 12, replaces `weeks`). It is asked to search thoroughly (at least
  10 searches, OpenReview and proceedings) and to list its queries. It runs
  Mondays at 05:17 UTC instead of the full hour.
- Dependabot opens weekly update PRs against `develop` for `uv.lock` (minor and
  patch updates grouped) and for the GitHub Actions versions
  (`.github/dependabot.yml`).
- The agent workflows install the venv's Python outside the runner temp dir
  (setup-uv 7 puts it into `$RUNNER_TEMP`, which the sandbox hides), and
  `sbx-setup.sh` refuses to bind any directory inside the runner temp dir or
  `~/.claude`, `~/.config`, `~/.ssh`.
- Agent review loop (`implement.yml`):
  - **Revision mode:** re-adding `agent-ready` to an issue with an open agent
    PR continues on the PR branch instead of rebuilding from `develop`. The
    agent receives the unresolved review threads (maintainers and Copilot)
    and new maintainer comments, pushes a commit with a regression test per
    fix, and answers each finding on the PR.
  - **Internal review gate:** before a branch is pushed, an independent
    reviewer (Opus) checks the change against the new
    `.github/agent/review-checklist.md` (the kinds of mistakes reviews found
    on earlier agent PRs) and the paper; the implementer then fixes its
    findings in a second session.
  - **Complexity routing:** the scout (now Opus) rates each proposal
    `low`/`medium`/`high` and the file job sets the label `complexity:*`;
    `low` is implemented by Sonnet, everything else by Opus.
  - Every agent session loads only the sandbox MCP server
    (`--strict-mcp-config`), so a `.mcp.json` written by one session cannot
    start host processes in a later one; `.mcp.json` and `.claude/` are
    rejected in agent patches. Changes the reviewer makes outside its report
    (in the tree or in `.agent/`) are undone. The review collector
    paginates all threads, comments and reviews.
  - **Re-review of fixes:** if the fix session after the internal review
    changed files, the reviewer checks the fixes and the code they added
    (`fix.diff`) once more, and the implementer gets one more fix session
    for what is still open. On #151 all five Copilot findings were in code
    the first fix session had added. The host steps between the sessions
    moved to `.github/agent/review-prepare.sh` and `review-read.sh`.
  - The agent sandbox installs the `eval` and `onnx` extras, so agents can run
    the scipy/scikit-learn and ONNX tests (the sandbox self-test checks it).
- CI: new job `test (eval + onnx extras)`. The tests that need scipy,
  scikit-learn or onnx were skipped in every CI job before. Running them
  showed that `test_metrics_match_sklearn` compared against scikit-learn
  given float32 input (which then computes average precision in float32);
  it now passes float64.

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
