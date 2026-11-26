# CompileControl does not cover formula preprocessing

Reported 2026-07-28 from black-box testing of the ModeNexus 0.2.0
checkout on Windows with Python 3.11.7.

## Evidence

A `SystemModel` whose constraint set includes a pairwise-folded XOR over
24 booleans spends ~97 s **before any circuit nodes are created**, and
during that phase:

- the `CompileControl.progress` callback never fires (2 total calls:
  effectively start/final), and
- `CompileControl.cancel` is never polled — the compile cannot be
  cancelled or budgeted during preprocessing.

Reproduction (measured 97.09 s / 98.47 s on the two variants):

```python
import modenexus as mn
m = mn.SystemModel()
vs = [m.mode(f"v{i}", ("ok", "so", "sc"), priors=(.98, .01, .01))
      for i in range(24)]
fs = [m.bool(f"f{i}") for i in range(24)]
for i in range(24):
    m.add(mn.iff(fs[i], vs[i] != "sc"))
acc = fs[0]
for f in fs[1:]:
    acc = mn.xor(acc, f)          # folded XOR: expansion blows up
m.add(acc)
ctl = mn.CompileControl(timeout_seconds=5, max_nodes=10_000,
                        cancel=lambda: True,          # ignored ~97 s
                        progress=print)
m.compile(control=ctl)            # returns ~97 s later, 571 nodes
```

Note `timeout_seconds=5` and an always-true `cancel` are both ignored
for the duration. Final circuit is small (571 nodes) — the cost is
formula expansion, not compilation search. By contrast, a coupled
10×10-grid model (~21.5 k nodes, ~2.8 s) shows healthy progress
streaming at `progress_interval=0.1`.

Secondary observation (display-facing, minor): progress `nodes` counts
overshoot the final circuit size (e.g. 32,673 seen → 21,507 final);
docstring or field naming could clarify "created so far" vs "retained".

## Why it matters

Operator consoles submit compiles as cancellable jobs with progress and
budgets (the JPL-style workflow the README advertises). A model shape
that silently exempts itself from all cooperative control turns a
"cancel" button into a lie and a timeout into dead code. Worker
processes hosting compiles cannot protect themselves without process
kill.

## Completion criteria

1. `cancel`, `timeout_seconds`/`deadline`, and (coarse) `progress` are
   honored during formula normalization/expansion, not only during
   node-creation — verified by the reproduction above cancelling in
   ≤ progress_interval seconds.
2. Either `CompilationStats` gains a phase indicator (e.g.
   `phase: "expand" | "compile"`) or docs state explicitly what the
   control does and does not cover.
3. (Optional, from the secondary observation) `nodes` semantics
   documented as created-not-retained, or split into two fields.

## Verification

`SystemModel.compile()` now shares a control session across encoding and
solving, with phase-specific snapshots and compile-local CNF state. The
encoder reuses results for shared formula nodes, avoiding repeated walks
through the folded XOR. The [contract](../../CONTRACTS.md) documents
checkpoint behavior and node counts.

The [regressions](../../tests/test_compile_control.py) interrupt encoding
after clauses have been generated, verify that the model can be retried,
and independently exercise relative timeouts and absolute deadlines with
a deterministic clock. Progress is throttled independently of cancellation.
On the original 24-term setup, an immediate cancellation reported
`phase="expand"` in under 1 ms. An unrestricted retry finished in about
26 ms in one local run and matched the analytic odd-parity probability.

The full suite ran with Anaconda Python 3.11.7 (413 passed, 1 skipped
because c2d was unavailable).
