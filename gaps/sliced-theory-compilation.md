# Sliced-theory compilation

**Status:** Confirmed open (2026-07-26); constant-factor mitigation landed
2026-07-27 (see addendum) — structural completion criteria still unmet.
**Affected surfaces:** `modenexus.fd.compile_fd`, `modenexus.compiler.minfill_order` / dtree construction, `SystemModel.compile(var_order=...)`

## Summary

Temporal/transition theories — k copies of a state vocabulary ("slices")
chained by per-variable transition constraints plus a few cross-slice
global constraints — compile pathologically under the default variable
order, even when the resulting circuit is tiny. The downstream consumer is
the qsim_dnnf sandbox (`E:\Projects\qsim_dnnf`), which encodes QSIM
qualitative-simulation semantics as 2-slice P/I transition theories and
horizon-unrolled trajectory theories (`src/qsim_dnnf/temporal.py`,
validated exactly against qrlib's envisionment edges — 263/263 across two
models). Any host that unrolls a transition relation over time hits the
same shape.

Measured on the 2-tank cascade model (7 quantities → 14 FD variables per
slice, plus Tseitin auxiliaries):

| theory | order | result |
|---|---|---|
| 2-slice P-theory | min-fill (default) | killed after **>1 h CPU, >80 GB RSS** |
| 2-slice P-theory | explicit per-quantity interleave | **4.2 s, 276 nodes** |
| unrolled H=2 (3 slices) | time-major | 88–95 s, 700 nodes, 482 models |
| unrolled H=2 | per-quantity or min-fill | >90 s budget exceeded |
| unrolled H=3 | any tried order | >120 s budget exceeded |
| 3-tank cascade, H=2 | time-major | >120 s budget exceeded |

Bathtub (5 quantities): H=2 compiles in ~6 s / 252 nodes; H=3 proves
UNSAT in ~12 s; H≥4 exceeds budgets under quantity-major order while
plain min-fill proves H=4 UNSAT in ~22 s — order quality is erratic
across closely related instances.

Two facts pin the bottleneck on compile-time search rather than
representation:

- Final circuits are small (hundreds of nodes) whenever compilation
  finishes; the same theories explode or complete depending only on the
  variable order.
- The theory has an obvious decomposition the heuristics never find: the
  slice chain. Component caching keyed on slice-boundary assignments
  would give per-slice work times chain length, but neither min-fill nor
  any static `var_order` tried (time-major, quantity-major, per-quantity
  interleave) reliably induces it, and cross-slice global constraints
  (identity exclusion between consecutive slices, encoded via Tseitin
  auxiliaries) further degrade the heuristic orders.

`var_order` is today's only steering handle; there is no way to supply a
decomposition/dtree directly, and no circuit-composition surface that
would avoid the monolithic compile altogether.

## Impact

- QSIM-as-knowledge-compilation (trajectory counting, smoothing, MPE
  trajectories, bounded reachability, UNSAT proofs about behavior
  lengths) is validated but capped at horizons of ~2–3 steps for
  7-quantity models; the approach's scaling claim currently rests only on
  the single-slice (static) encoding.
- Any planner-style horizon unrolling over a finite-domain transition
  relation inherits the same wall.
- A wrong default can consume the machine (>80 GB) rather than fail: the
  practical mitigation today is `CompileControl` budgets plus caller-side
  order experimentation.

## Candidate directions

1. **Structure-aware decomposition:** let callers pass a variable
   partition (e.g. one block per slice, in chain order) that dtree
   construction respects — recursive splits at block boundaries,
   min-fill only within blocks. The slice chain is known to the encoder;
   it just has no way to say so.
2. **APPLY-style composition:** conjoin two compiled circuits and
   existentially project an interface variable set. The transition
   relation T(s, s') then compiles once (4 s with a good order) and
   horizons compose incrementally — reachable-set and frontier circuits
   instead of one monolithic CNF. Likely requires an OBDD/SDD-flavored
   representation for the composed intermediates; worth scoping even if
   it lands as a separate surface from the d-DNNF core.

## Addendum 2026-07-27 — profiling result and constant-factor fixes

Profiling overturned one hypothesis: on cascade2 H=2 the *search* is tiny
(5,937 decisions, ~16k memo entries — component caching handles the chain
exactly as hoped). 67% of wall time was `components()` union-find over
every clause at every visit (259M `find` calls), most of the rest
`assign_set` looping over untouched clauses. Landed in `fd.py`
(`_FDCompiler`), all 402 tests unchanged, circuits identical:

- per-clause variable bitmasks; `components()`/`split()` via greedy
  single-component mask accumulation with an exact disjoint-mask merge
  fallback; component masks feed `pick_var` directly;
- `by_var` clause index: branching reduces only clauses that mention the
  decision variable, untouched clauses carried by set arithmetic;
- precomputed unit summaries for BCP.

New envelope (same benchmark, 180s budget): bathtub H=2 1.3s (was 5.7);
cascade2 H=2 17s (was 71); cascade2 H=3/H=4/H=6 now compile
(36s/67s/154s — all previously impossible); cascade3 H=2 still exceeds
the budget. Growth per added slice remains superlinear (~2x) because
every visit still pays O(total clauses) in frozenset copies/hashes — the
residual-set representation's floor. The structural directions below are
unchanged and still needed for cascade3+ and long horizons.

## Completion criteria

- A supported way to exploit caller-known slice structure: either a
  decomposition hint honored by `compile_fd`, or a compose/project
  surface with documented complexity bounds.
- The qsim_dnnf temporal benchmark (`E:\Projects\qsim_dnnf\experiments\
  exp07_temporal.py`, Part D; venv `E:\Projects\qsim_dnnf\.venv`)
  compiles cascade2 at H≥4 and cascade3 at H≥3 within tens of seconds.
- Semantic regression guard: model counts unchanged on the validated
  Part A/B cases (bathtub P=10/I=9 edges, cascade2 P=134/I=110 edges,
  bathtub H=2 count 18, H=3 count 0).
- Compilation statistics report the decomposition actually used, so
  pathological orders are visible before they eat 80 GB.
- Document the recommended encoding pattern for sliced theories.
