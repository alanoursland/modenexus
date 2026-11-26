# Define the learning objective under hard constraints

MN-02 in the ModeNexus 0.2.0 review, confirmed on the Windows checkout
with Anaconda Python 3.11.7 on 2026-11-26.

## Evidence

Create two modes `a` and `b` with labels `("no", "yes")` and priors
`(0.5, 0.5)`. Add `iff(a == "yes", b == "yes")` and compile a fresh
model for each learner. Fit `[{"a": "yes"}] * 8 + [{"a": "no"}] * 2`
using `fit_priors` with defaults and `fit_priors_torch` with 400 epochs.
Both runs give `mode_posteriors({})["a"]["yes"]` near 0.94117647.
Fitting each independent yes weight to 0.8
yields that posterior after conditioning on equality because
`0.8² / (0.8² + 0.2²) ≈ 0.94117647`.

For telemetry sampled conditional on the constraints, the normalized
likelihood uses `sum(log Z(e)) - N * log Z`. Here `Z(e)` is the
evidence-weighted mass of satisfying states and `Z` is their mass before
evidence. The normalized MLE for the yes posterior in this example is 0.8.
The current objective is appropriate when fitting the joint event that the
constraints hold and the telemetry is observed.

## Why it matters

Users fitting telemetry collected from systems that already satisfy their
constraints can obtain a different estimate from the one implied by their
sampling process.

## Completion criteria

- Document the sampling assumptions and objective for both learners, including
  the default and any supported objective selection.
- If conditional fitting is supported, verify that both learners recover the
  0.8 posterior on the equality case and retain the expected behavior on
  unconstrained models. Cover any retained joint-event objective separately.
