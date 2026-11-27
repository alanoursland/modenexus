# Torch marginals lack a validity signal for impossible evidence

MN-04 in the ModeNexus 0.2.0 review, confirmed on the Windows checkout
with Anaconda Python 3.11.7 on 2026-11-26.

## Evidence

Compile `CNF(1, [(1,)])` with `smooth=True` and wrap it in
`TorchCircuit`. Pass the float64 log-weight tensor `[[-inf, 0.]]` to
both the circuit and its `marginals` method. The log WMC is `-inf`
and the marginals are `[[0., 0.]]`. The posterior for that row is
undefined. The weighted reference cases with positive evidence mass
passed.

## Why it matters

A caller using the marginal tensor alone can interpret all-zero entries
as posterior probabilities despite the absence of a conditional
distribution.

## Completion criteria

- Define and document how the API identifies zero-evidence rows, such as
  a per-row validity mask or a documented NaN convention.
- Test a mixed batch with finite and zero evidence mass. The invalid
  row is identifiable and the valid rows retain their reference
  marginals.

## Verification

[`TorchCircuit.marginals()`](../../modenexus/torch_backend.py) returns
all-NaN rows when log WMC is non-finite. The tensor shape and literal
indexing are preserved. The [contract](../../CONTRACTS.md) documents
how this applies to mixed batches.

The [Torch regressions](../../tests/test_torch.py) compare valid rows
against analytic values on either side of an impossible row in float32
and float64. They also cover impossible evidence supplied as a single
row and a structurally unsatisfiable circuit. The full suite ran with
Anaconda Python 3.11.7 (423 passed, 1 skipped because c2d was unavailable).
