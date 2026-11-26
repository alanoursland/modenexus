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

## Verification

The [domain validator](../../modenexus/diagnosis.py) rejects repeated values
using label equality. Model declarations validate before allocating a
domain, planner modes, commands, and observables reuse the validator, and
compiled-system loading validates categorical domains when reconstructing
their variables.

The [model regressions](../../tests/test_diagnosis.py) cover repeated
strings, equal Boolean and numeric labels, and unhashable labels. They
also verify that a valid declaration can follow a rejected one, with
normalized posteriors and distinct MAP assignments. The
[planner and persistence regressions](../../tests/test_persistence_planning.py)
cover all three planner declarations and a saved system with duplicate
labels. The Anaconda Python 3.11.7 suite passed with 420 passed and one
skip because c2d was unavailable.
