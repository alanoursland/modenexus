# Ranked diagnosis fails on deep circuits

MN-01 in the ModeNexus 0.2.0 review, confirmed on the Windows checkout
with Anaconda Python 3.11.7 on 2026-11-26.

## Evidence

Build a `SystemModel` with modes `("normal", "degraded", "failed")`
and priors `(0.8, 0.15, 0.05)` for each component. For each adjacent pair
`a, b`, add `(a != "failed") | (b != "failed")`, then compile with the
defaults. At both 500 and 1,000
components, `diagnoses({}, k=1)` and `map_diagnoses({}, k=1)` raise
`RecursionError` at the default recursion limit. Direct `fd.mpe` succeeds at
1,000 components on the 7,996-node circuit.

[`_NodeStream`](../modenexus/kbest.py) recursively requests child derivations
and can request successors while materializing the current derivation. The
same problem affects a request for the first result.

## Why it matters

A circuit that compiles and supports direct inference can still fail through
the public diagnosis APIs because its depth exceeds the ranked iterator's
effective stack limit.

## Completion criteria

- Both ranked diagnosis APIs return correct results for `k=1` and `k>1` on
  the deep chain at the default recursion limit.
- Small exhaustive references verify ranked costs and probabilities, mode
  projection and deduplication for MPE diagnoses, and summation over hidden
  assignments for MAP diagnoses. Any single-best fast path preserves the
  evidence normalization used by the corresponding API.
