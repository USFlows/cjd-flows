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

## Shapes, devices and dtypes

- **Device and dtype follow the input.** New tensors (`arange`, `zeros`,
  constants) are created on the device and with the dtype of the data or the
  module. Test on CPU with float32 and float64; reason through CUDA. (#134)
- **Context broadcasting.** Context may be a shared vector `(c,)`, a
  singleton batch `(1, c)` or a full batch `(B, c)`; follow `Flow._context`
  and test all three. (#133, #134)
- **Batched work.** Move or convert data one batch at a time, not the whole
  dataset at once. (#134)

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

## Security and process

- No new dependencies, no network access at import or run time, no
  `pickle`/`torch.load` of untrusted data without `weights_only=True`.
- Do not touch `.github/`, `pyproject.toml` or `uv.lock`.
