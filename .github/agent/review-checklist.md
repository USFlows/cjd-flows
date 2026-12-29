# Review checklist for agent changes

Read by the implementation agent before it writes code and by the internal
reviewer before a change is pushed (`.github/workflows/implement.yml`). Every
item comes from a finding of a code review on an earlier agent pull request;
the PR numbers say where. Add an item when a review finds a new kind of
mistake, with the PR number, and keep each item short and checkable.

## Numerics

- **float32 range and cancellation.** Products and quotients of many factors,
  `exp` of large values, `1 - p` for `p` near 1 and sums of many small terms
  overflow, underflow or cancel in float32. Work in log space (`logsumexp`,
  `log1p`, `expm1`, survival sums instead of `1 - cdf`) and test with
  float32 inputs at extreme but legal parameter values. (#133, #134)
- **Invertible at working precision.** A bound that only prevents overflow
  is not enough: if the condition number of a map exceeds what float32
  resolves (about `1e4` for accurate round trips), the inverse is wrong while
  the log-determinant still looks fine. Choose default bounds from the
  working precision and test, in float32 at the bound, that
  `inverse(forward(x))` returns `x` and that the log-determinant matches
  `torch.linalg.slogdet` of the float64 matrix. (#144)
- **Python scalars overflow too.** `math.exp`, `math.pow` and similar in
  properties, diagnostics and bounds raise `OverflowError` for legal but
  large settings; return `math.inf` (or work in log space) instead. (#144)
- **Precision of stored tables.** Lookup tables, knots and quantiles that
  must resolve small differences are stored in float64 and stay float64
  when the module is converted with `.float()` / `.to(dtype)`; convert the
  input, compute, cast the result back. Take the log before casting down,
  not after. (#134)
- **Clamps.** A clamp such as `x.clamp_min(1e-30)` changes results silently;
  use it only where the value is mathematically positive and the clamp only
  guards rounding, and never at inference on a quantity the user relies on.
  (#133)

- **Complements and lower tails.** `log1p(-P)` loses `Q` when `P` is near
  1, and `ndtr(z)` is 0 far in the lower tail although the value is
  representable: compute the small side directly (`log_ndtr`, upper
  incomplete functions, series near the boundary). Create tensors from Python
  scalars directly in the working dtype (`torch.as_tensor(x,
  dtype=float64)`), not via the default float32, and do not route internal
  computations through public methods that cast to the module's dtype. (#160)
- **Derivatives of iterative methods.** Values can converge before their
  derivatives do. An iteration with early stopping gives wrong gradients if
  it stops early while autograd or forward-mode AD (`torch.func`, dual
  tensors) tracks it. For iterations that are exact after a finite number of
  steps (e.g. Jacobi on a causal/triangular system, #159), run all those
  steps under AD or use the exact sequential path. For general solvers
  (fixed-point, Newton) with no finite exact count, use implicit
  differentiation or a convergence test on the derivatives as well, and
  document the accuracy. Test reverse- and forward-mode derivatives against
  an exact reference, including inputs where the values converge after one
  step. (#159)
- **Ordering claims.** Monotonicity or a strict ranking ("larger radius,
  lower score") is tested on a dense grid, with multimodal and widely
  separated mixtures, and across the switch points of piecewise formulas,
  not only on a few points of a smooth case. (#160)
- **Monte Carlo at the edges.** Simulations and estimators stay stable at the
  edges of the parameter range (heavy tails, tiny or huge scales, few
  samples); check them there, not only at typical values. (#155)

## State

- **Derived state vs. buffers.** Every value derived from parameters or
  buffers is either recomputed when used or refreshed after
  `load_state_dict` (`register_load_state_dict_post_hook`). Test a save/load
  round trip of the module and of every wrapper that contains it. (#134)
- **train/eval mode.** Code that switches to `eval()` temporarily restores
  each submodule's own `training` flag afterwards, not one flag for the
  whole tree. Wrappers copy the mode of what they wrap without changing the
  wrapped module. (#133, #134)
- **No hidden mutation.** Evaluating a model (scores, volumes, diagnostics)
  does not change its parameters, buffers or spectral-norm state; run it under
  `torch.no_grad()` and in eval mode where power iterations would otherwise
  update. (#133)

- **Checkpoints.** Validate the shapes of loaded tensors against the module
  before copying or mirroring them into derived state, and raise a clear
  error on a mismatch. (#151)
- **Keep factors explicit.** Do not fold several factors (scales, gains,
  normalizers) into one when that loses information a later step needs
  (an inverse, a bound, a separate learning rate); keep them as separate
  modules or buffers. (#151)

## Shapes, devices and dtypes

- **Device and dtype follow the input.** New tensors (`arange`, `zeros`,
  constants) are created on the device and with the dtype of the data or the
  module. Test on CPU with float32 and float64; reason through CUDA. (#134)
- **Context broadcasting.** Context may be a shared vector `(c,)`, a
  singleton batch `(1, c)` or a full batch `(B, c)`; follow `Flow._context`
  and test all three. (#133, #134)
- **Batched work.** Move or convert data one batch at a time, not the whole
  dataset at once. (#134)

- **Helpers that take data.** Functions such as `refit`, `fit_*` and scoring
  helpers move the data to the module's device and dtype (or the module to
  the data's) instead of assuming both match, e.g. held-out data on CPU after
  training on CUDA. (#154)

## Preconditions and edge cases

- **Check what the maths assumes.** Positivity, monotonicity, non-empty
  calibration sets, `n >= 1`, distinct values, finite inputs: check them
  with a clear `ValueError`, or document that they are the caller's duty.
  Cover the boundary values (0, 1, empty, a single sample, ties, `inf`) in
  tests. (#133, #134)
- **Validate user bounds.** Every user-supplied bound, scale or tolerance
  (`max_log_*`, clamps, step sizes) is checked against the range in which the
  computation stays finite in float32: zero, negative, `inf` and tiny or huge
  values raise `ValueError` instead of producing NaN. `None` is the explicit
  "no bound" opt-out. (#144)
- **No silently wrong results.** A wrong density, log-determinant, radius or
  coverage that raises no error is the most severe class of bug. Compare
  every closed-form quantity with an independent computation in float64
  (autograd Jacobian, `torch.linalg.slogdet`, brute-force integration,
  Monte Carlo) in the tests.

- **Explicit overrides are respected downstream.** When a function accepts
  an explicit `p`, `center`, base or similar override, every helper it calls
  uses the override, not the module's default. Test with a non-default
  value. (#154)
- **Supported range.** If the task states a supported range (parameters,
  sizes, dtypes), test its ends. Outside it, results must not be silently
  wrong: raise, warn or document the limit. (#160, #162)

## Design and tests

- **Simplest approach.** If the task allows several approaches, take the
  simplest one that meets it. No process-wide side effects (redirected file
  descriptors, patched globals or environment) unless the task asks for
  them: avoid what triggers a problem instead of catching its symptoms.
  (#151, #158)
- **Deterministic tests.** No exact comparisons of quantities that depend on
  rounding (iteration counts, "converged after k steps", ties of floats):
  build exact cases or use explicit tolerances well above the residual, and
  make sure the result does not depend on the thread count or BLAS build.
  The sandbox and CI machines differ. (#159)
- **Valid references.** Where a test expects a finite value, check that the
  reference (mpmath, closed form, sklearn) is finite and computed with the
  precision it needs (`expm1`, enough digits): a reference that becomes
  `inf` or `nan` can make a relative-error check pass for a wrong result.
  Test intentional non-finite results (`-inf` for `log1mexp(0)`, NaN for a NaN
  input) with explicit checks instead. (#160, #162)

## Security and process

- No new dependencies, no network access at import or run time, no
  `pickle`/`torch.load` of untrusted data without `weights_only=True`.
- Do not touch `.github/`, `pyproject.toml` or `uv.lock`.
