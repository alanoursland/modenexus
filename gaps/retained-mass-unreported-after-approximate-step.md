# Retained probability mass is unreported after the first approximate step

Reported 2026-08-07 while testing replay with the ModeNexus 0.2.0
checkout on Windows with Python 3.11.7.

## Evidence

`ModeTracker` computes `retained_probability_mass` only while the
*previous* belief was exact and expansion was not truncated
(`tracking.py`, step():

```python
retained_probability_mass = None
if not expansion_truncated and previous_belief_exact:
    all_z = _logsumexp(list(merged.values()))
    retained_probability_mass = math.exp(z - all_z)
```

So a tracker running at `beam < joint_state_count` reports a real mass
at initialization only and `None` from the first step on. Reproduction
(verified 2026-08-07): on the valve model (9 joint states),
`ModeTracker(system, beam=2)` reports `0.9751` at init; after one
`step()` over nominal flows, `belief().retained_probability_mass is
None`, and it stays `None` thereafter.

## Why it matters

Retained mass is the library's own headline honesty metric ("beam
approximation with retained-mass metadata"), and the one number an
operator console can badge an approximate belief with. In the long-run
approximate regime — the only regime where the number matters — it is
unavailable, and the host must render "APPROX · MASS UNREPORTED".

The per-step conditional mass (this step's `z / all_z` regardless of
prefix exactness) is already computed when the prefix was exact; the
general quantity is a *bound* problem: cumulative products of per-step
conditional retention give a lower bound on total retained mass.

## Completion criteria

- Either a documented per-step conditional retention figure on
  `TrackingStepInfo` for every step (with docs stating it conditions on
  the retained prefix), or a maintained cumulative lower bound on
  `TrackedBelief.retained_probability_mass` — with the semantics stated
  in CONTRACTS.md.
- If neither is sound to provide, CONTRACTS.md documents explicitly
  that retained mass is only defined for exact-prefix beliefs, so hosts
  design their badges accordingly.
