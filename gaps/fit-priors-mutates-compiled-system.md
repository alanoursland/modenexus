# fit_priors mutates the compiled system in place (and has no control hook)

Reported 2026-08-07 from black-box testing of the ModeNexus 0.2.0
checkout on Windows with Python 3.11.7.

## Evidence

`CompiledSystem.fit_priors(observations, ...)` writes the fitted
categorical priors **into the compiled system's own weights**
(`self._weights[mvlit] = w` per EM iteration) and returns only the
likelihood trace. Two consequences for any host that treats a compiled
circuit as an immutable, versioned artifact:

1. **There is no non-destructive way to ask "what would the fitted
   priors be?"** A monitoring console that wants to show a
   declared-vs-fitted diff (and put adoption behind a confirmation)
   must first compile a scratch copy of the model, fit *that*, and read
   the result back off it via `mode_posteriors({})` — because fitting
   the live circuit would silently change what every concurrent
   diagnosis/tracker query returns, mid-incident, with no version
   bump. A regression test of the scratch-compile workaround verified
   that the live circuit still answers with declared priors after a fit.
2. Reading fitted priors back has no public surface: the workaround
   relies on `mode_posteriors({})` equaling the priors, which holds
   only when no evidence constrains the mode variables' marginals — a
   modeling coincidence, not a contract.

Secondary: like compilation preprocessing (see
`compile-control-preprocessing-coverage.md`), `fit_priors` has **no
progress or cancel hook** — `iterations` and `tol` bound it, but a host
cannot stream EM progress or cancel a long fit over a large telemetry
set. (`fit_priors_torch` has epochs but the same absence.)

## Why it matters

The library's own ethos (CONTRACTS.md) treats compiled artifacts as
exact, reproducible answer machines. In-place prior mutation makes the
artifact's identity ambiguous: same object, different answers, no
record. Any UI or audit story built on "model vN → compile → circuit
#K" has to defend itself against the library's only learning entry
point.

## Completion criteria

- A non-mutating fit surface: e.g. `fit_priors(..., in_place=False)`
  returning `(trace, fitted_priors_by_var)` — or a documented
  `copy()`/`with_priors()` on `CompiledSystem` — so hosts can fit,
  diff, and adopt through their own versioning without a scratch
  recompile.
- A public accessor for current per-variable priors (not via
  `mode_posteriors({})`).
- (Secondary) optional `progress`/`cancel` callbacks on both fit paths,
  mirroring `CompileControl`.
