# Zero-result diagnosis requests can return a result

MN-06 in the ModeNexus 0.2.0 review, confirmed on the Windows checkout
with Anaconda Python 3.11.7 on 2026-11-26.

## Evidence

Declare `SystemModel.mode("a", ("x", "y"), (0.5, 0.5))` on a fresh
model and compile without constraints. On the compiled model,
`diagnoses({}, k=0)` returns one result because the loop
appends before checking the limit. `map_diagnoses({}, k=0)` yields an
empty list.

## Why it matters

Callers using a shared result limit can receive an unwanted item from
one diagnosis API for the same zero limit.

## Completion criteria

- Both APIs return an empty list for `k=0` without ranked enumeration.
- Document and test consistent handling of negative `k`. Preserve
  positive-limit ranking and result counts.

## Verification

Both [diagnosis APIs](../../modenexus/diagnosis.py) return an empty list
before evidence evaluation for `k=0` and raise `ValueError` for negative
limits. The [regression tests](../../tests/test_diagnosis.py) verify that
zero skips weighted counting and ranked enumeration, negative limits
are rejected, and a positive limit returns the expected top diagnosis.

The full suite ran with Anaconda Python 3.11.7 (429 passed, 1 skipped
because c2d was unavailable).
