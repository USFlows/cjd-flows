# Mission

CJD-Flows is a PyTorch library of normalizing flows whose Jacobian determinant
is **constant** (uniformly scaling flows, US flows), together with the radial
base distributions and level-set tools that make their latent space useful for
**anomaly detection**, **verification** and other applications that profit from
exact, norm-shaped density level sets.

This file is the contract for what the library takes in. It is written for
human contributors and for the agents that scan the literature and implement
proposals (issue #98). A technique that does not meet it is not added, however
good it is in general.

## In scope

1. **Bijections with a constant Jacobian determinant.** `log_abs_det()` must
   not depend on the input `x` or the context. Determinant 1 (additive
   couplings, shifts, autoregressive shifts, orthogonal maps) and a free but
   global determinant (LU, ActNorm, `GlobalScale`) both qualify. Affine layers
   qualify only if their scale is constrained so that the total log-determinant
   is constant, as in GIN (zero-sum log-scale).
2. **Conditioners** for these bijections, in particular piecewise-affine ones
   (ReLU/LeakyReLU, no normalization) and ones with Lipschitz control.
3. **Radial base distributions** and learnable norm distributions for any
   Lp norm, especially those with a guaranteed monotone (radially decreasing)
   density.
4. **Level-set and latent-geometry tools:** radii and masses of density level
   sets, HDR p-values, alignment diagnostics.
5. **Goodness-of-fit diagnostics specialized for US flows and radial bases:**
   tests and visualizations of how well the latents match the radial structure
   of the base (norm distribution, directional uniformity, independence of
   norm and direction), calibration of level-set masses, and diagnostics that
   exploit the constant determinant. `RadialFlowEvaluator` is the current
   example.
6. **Anomaly-detection tooling** that relies on the constant determinant:
   scores, metrics, evaluation protocols.
7. **Verification tooling:** exact encodings, merging of linear layers, export
   (ONNX), bounds (Lipschitz, bi-Lipschitz).
8. **Other applications and their tooling**, in the same sense as anomaly
   detection and verification: methods that become exact, cheaper or
   certifiable because density level sets are pre-images of norm balls, for
   example calibrated prediction or confidence regions, sampling from or
   within a level set, density-based clustering or mode analysis, and
   robustness or uncertainty statements in the latent space. A proposal names
   the application and what the constant determinant buys there.
9. **Training and data utilities** only where US flows need them (e.g.
   initialization, regularization of the global scale, dequantization).

## Out of scope

- Layers whose log-determinant depends on the input: free affine couplings
  (RealNVP/Glow scale), spline couplings, invertible residual layers with
  estimated log-determinants, continuous-time flows (FFJORD), the original
  TarFlow with data-dependent scaling.
- Generative models that are not flows (diffusion, VAEs, GANs, energy-based
  models), except as baselines inside `benchmarks/`.
- Experiment frameworks, hyperparameter search and dataset collections beyond
  what tests, tutorials and `benchmarks/` need. Paper experiments live in their
  own repositories.
- Published benchmark results. Result tables enter the repository or the docs
  only after a maintainer has reviewed them.
- New hard dependencies. The core depends on `torch` and `numpy` only; anything
  else is an optional extra, imported lazily.

## Acceptance criteria for new code

- The design rules in `docs/design.md` hold (contract, tensor layout, buffers,
  zero-initialized conditioner outputs, no pyro in new modules).
- Every new bijection passes `cjd_flows.testing.check_bijection` in float64,
  including the check that the log-determinant is constant, and sets the class
  flags `piecewise_affine` and `volume_preserving` correctly.
- Unit tests for the new behaviour; the existing test suite stays green.
- Google-style docstrings with type hints, an entry in the API reference
  (`docs/api/`) and a `CHANGELOG.md` entry under "Unreleased".
- A short argument (in the PR description or the docstring) why the
  log-determinant is constant.

## Attribution

- Cite the original paper for every technique taken over, in the docstring and
  the PR.
- The **learnable radial base distribution** is the contribution of VeriFlow
  (Abu Zaid, Diekmann, Neider; AISoLA 2023), first published in full at
  AAAI 2026 (Abu Zaid, Neider, Yalciner). Cite both. Draxler et al. (ICML 2024) are
  cited only for the proof that volume-preserving flows with a fixed base are
  not universal, never for the learnable norm distribution.

## Process

1. **Proposal:** an issue labelled `proposal` (template: "Technique proposal"),
   filed by a person or by the literature scout.
2. **Approval:** a maintainer adds the label `agent-ready`. Nothing is
   implemented without it.
3. **Implementation:** a pull request against `develop` that meets the
   acceptance criteria above, reviewed by CI and code review. Adding
   `agent-ready` starts the implementation agent
   (`.github/workflows/implement.yml`), which builds on `develop`, pushes the
   branch `agent/issue-<n>` and comments on the issue with a link that opens
   the pull request against `develop`. Maintainer comments on the issue are
   passed to the agent and refine the proposal. Before the branch is pushed,
   an independent reviewer agent checks the change against
   `.github/agent/review-checklist.md` and the paper, and the implementer
   fixes what it finds; if the fixes changed code, the reviewer checks them
   once more and the implementer gets one more fix session. The scout rates each proposal's complexity
   (label `complexity:low|medium|high`, changeable before approval); `low`
   is implemented by Sonnet, everything else by Opus.
4. **Revision:** once the pull request is open, unresolved review threads (by
   maintainers or Copilot) and maintainer comments are handed back to the
   agent by removing and re-adding `agent-ready`. It continues on the PR
   branch, adds a commit with a regression test per fix and answers every
   finding on the PR. Resolve threads that should not be addressed. When a
   review finds a new kind of mistake, add it to the review checklist.
5. **Merge:** always by a maintainer, into `develop`.

Supported range and when to stop review rounds: when a maintainer approves a
proposal with numerical code (densities, tails, scores, special functions),
the requirements state the supported range, e.g. "df in [0.5, 1e6], radii
>= 1e-300, d <= 1e4, float32 and float64". The agents design and test for
that range, and outside it results must not be silently wrong (raise, warn
or document the limit). Review findings inside the range are fixed before
the merge, including those at its ends. Findings that need inputs outside
the stated range go into a follow-up issue labelled `edge-case` (example:
#162), and the pull request can be merged without them; if no range was
stated, the maintainer states it before deferring anything. When a review
only finds such cases, that is the point to stop.

Agent safety: the agents never hold a write token and never run a command
outside a sandbox. The implementation agent has no shell; it runs commands only through the
MCP tool of `sbx` (`.github/agent/`), a bubblewrap sandbox without network, secrets, other
processes or write access to `.git`; it is self-tested before every run and
weekly. The scout has no shell at all: it writes proposals to files, and a
separate job without the agent files them as issues. Changes to
`.github/agent/` or the agent workflows need the same care as changes to
secrets.

## Branches and releases

- `develop` is the default branch. Every pull request, by people or agents,
  targets `develop`, and new entries go to the "Unreleased" section of
  `CHANGELOG.md`.
- `main` always equals the latest release. It only receives release merges
  from `develop`.
- Releases are cut periodically (rolling, roughly weekly to monthly) in three
  steps (`.github/workflows/prepare-release.yml`, `release.yml`, `publish.yml`):
  1. Start **Prepare release** (Actions, optional version and notes). A release
     agent turns "Unreleased" into the new version section, checks README and
     docs and writes the announcement `docs/announcements/vX.Y.Z.md`; fixed
     steps set the version (`pyproject.toml`, `src/cjd_flows/__init__.py`,
     `CITATION.cff` with `date-released`, `uv.lock`) and push
     `release/vX.Y.Z`. Open the PR from the link in the run summary, review,
     merge into `develop`.
  2. The merge posts a link on that PR for the PR `develop` -> `main`, titled
     "Release vX.Y.Z". Merging it creates a draft GitHub release `vX.Y.Z`
     with the announcement and the changelog section as notes.
  3. Publish the draft and tick "Create a discussion for this release" with
     the category Announcements, so the notes are posted there (a draft
     cannot carry the category itself). Publishing uploads to PyPI (approve the `pypi`
     environment) and Zenodo archives the release and mints a DOI. The push
     to `main` deploys the docs.
- Semantic versioning: new features bump the minor version, fixes only the
  patch version.
