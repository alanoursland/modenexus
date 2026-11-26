# Confirmed gaps

This directory is an actionable bug and project-gap queue. Each file records
evidence and defines concrete completion criteria.

## Lifecycle

- Never delete a gap file.
- Keep unresolved gaps in this directory.
- After the corresponding fix is implemented and verified, move the gap file
  to `fixed/`.
- Add verification evidence to the gap file before moving it.
- When the owner explicitly punts work, move its record to `deferred/`
  without marking it fixed.

## Current gaps

- [Sliced-theory compilation](sliced-theory-compilation.md) — temporal /
  transition theories blow up compile-time search under default variable
  ordering (>1 h / 80 GB) while compiling to tiny circuits (seconds, a few
  hundred nodes) under structure-aware orders; needs a decomposition hint
  or an APPLY/compose surface.
- [CompileControl preprocessing coverage](compile-control-preprocessing-coverage.md)
  — formula expansion runs outside all cooperative control: a folded
  24-term XOR spends ~97 s ignoring `cancel`, `timeout_seconds`, and
  `progress` before node creation begins (final circuit only 571 nodes).
- [fit_priors mutates the compiled system](fit-priors-mutates-compiled-system.md)
  — the only learning entry point rewrites the live circuit's weights in
  place with no non-destructive fit surface, no public priors accessor,
  and no progress/cancel hook; hosts that version artifacts must fit on
  a scratch compile.
- [Retained mass unreported after approximate step](retained-mass-unreported-after-approximate-step.md)
  — `retained_probability_mass` goes `None` once the belief prefix is
  approximate — precisely the regime where the honesty metric matters;
  consoles must render "mass unreported".

- [MN-01 · Ranked diagnosis recursion](ranked-diagnosis-recursion.md) —
  both ranked diagnosis APIs fail on deep circuits, even for one result.
- [MN-02 · Constrained learning objective](constrained-learning-objective.md) —
  EM and Adam need an explicit contract for telemetry sampled conditional
  on hard constraints.
- [MN-03 · Tracked belief certificate provenance](tracked-belief-certificate-provenance.md) —
  editing a nested state can change the recommended action while the planner
  still certifies the edited input as an exact tracker belief.
- [MN-04 · Impossible Torch evidence marginals](torch-impossible-evidence-marginals.md) —
  zero-evidence rows return all-zero values through the posterior API.
- [MN-05 · Duplicate categorical labels](duplicate-categorical-labels.md) —
  duplicate labels can make distinct states indistinguishable and invalidate
  decoded posterior rows.
- [MN-06 · Zero-result diagnosis queries](diagnosis-zero-result-count.md) —
  `diagnoses(k=0)` can return one result.

## Deferred

None.

## Fixed

None.
