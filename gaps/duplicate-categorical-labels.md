# Duplicate categorical labels invalidate decoded inference

MN-05 in the ModeNexus 0.2.0 review, confirmed on the Windows checkout
on 2026-11-26.

## Evidence

`SystemModel.mode("d", ("x", "x"), (0.3, 0.7))` accepts two domain slots
with the same public label. Label lookup selects the first slot, while
decoded results can collapse both slots into one label. With this model,
`mode_posteriors({})` raises `ModeNexusInvariantError` because the decoded
row sums to 0.7. The review also reports indistinguishable assignments
from ranked MAP. Query `map_diagnoses({}, k=2)` on the compiled
duplicate-label model to inspect both results.

## Why it matters

An ambiguous model accepted at construction can fail later during inference
or return distinct internal states that the caller cannot tell apart.

## Completion criteria

- Reject repeated labels with a clear input error when constructing a
  categorical domain. Audit planner and deserialization entry points for
  equivalent validation.
- Verify that ordinary distinct-label domains still decode to unique
  assignments and normalized posterior rows.
