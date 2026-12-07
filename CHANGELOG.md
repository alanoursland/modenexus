# Changelog

Notable user-facing changes are recorded here for inclusion in release notes.

## Unreleased

## 0.3.0 - 2026-12-07

### Added

- `model_count()` and `fd.model_count()` now accept an optional `evidence`
  mapping (`{var: bool}` for Boolean circuits, `{var: value_or_values}` for
  finite-domain circuits) to compute conditioned counts directly in
  arbitrary-precision `int` arithmetic without rebuilding the circuit or losing
  precision above $2^{53}$ in floating-point `wmc()`.

### Fixed

- Editing a state dictionary in a `TrackedBelief` now clears its exactness
  and retained-mass claims when the metadata is read. Copies and slices
  have independent state dictionaries, and slices that omit rows drop the
  claims. The planner no longer attributes an edited belief to the
  tracker's exact posterior.
- `SystemModel.compile()` now honors cancellation and time limits during
  formula expansion. Progress snapshots identify the `expand` and
  `compile` phases. An interrupted compile leaves the model ready to
  retry.
- System and planner declarations reject duplicate categorical labels.
  Loading compiled systems also rejects duplicate labels that would make
  decoded states ambiguous.
- `FDSpec.full()` and finite-domain clause normalization reject negative or
  out-of-range variable indices with `ValueError`.
- `TorchCircuit.marginals()` returns NaNs for rows with impossible evidence.
  Valid rows in the same batch still return posterior probabilities.
- `diagnoses()` and `map_diagnoses()` return an empty list without running
  inference for `k=0`. Both raise `ValueError` for negative limits.
- Ranked MPE and marginal-MAP queries use an explicit work stack, avoiding
  Python recursion errors on deep compiled circuits.

### Performance

- `compile_fd()` now performs signed-CNF domain-narrowing unit propagation to
  fixpoint instead of singleton-only BCP. Multi-value unary restrictions
  intersect allowed variable domains, satisfy subsumed clauses, strip falsified
  literals before component splitting, emit deterministic gadgets when narrowed
  variables detach, key component caches on active narrowed domains, and branch
  strictly over surviving domain values. Raw FD clauses are also normalized
  defensively at compiler entry.
- Finite-domain formula encoding reuses shared subexpressions, avoiding
  repeated traversal in formulas such as a folded XOR.
- Sped up FD compilation roughly 4x on large chained/temporal theories by
  replacing per-visit union-find component detection with clause variable
  bitmasks (greedy single-component fast path + exact disjoint-mask merge),
  indexing clauses by variable so branching only touches the clauses that
  mention the decision variable, and precomputing per-clause unit summaries
  for BCP. Same algorithm, identical circuits and counts (402-test suite
  unchanged). Measured on the qsim_dnnf temporal benchmark
  (`gaps/sliced-theory-compilation.md`): a 3-slice 2-tank-cascade theory
  compiles in 17s vs 71s, and horizons that previously exceeded every
  budget (H=3, 4, 6) now compile. The gap stays open for the structural
  fix (interface-based composition); the remaining per-visit cost is
  O(clauses) set copies inherent to the residual-set representation.

## 0.2.0 - 2026-07-25

**your numbers will change.** ModeNexus 0.2.0 corrects inference and planning
behavior that can produce different posteriors from the same inputs than
0.1.0. The new results are the intended ones, but upgrading can shift logged
history, stored baselines, and regression fixtures. Recompute and review those
artifacts when adopting this release.

### Documentation

- Trimmed package docstrings to practical API usage: inputs, outputs, result
  selection, errors, and resource controls.
- Moved detailed exactness, representation, normalization, certificate, and
  complexity claims into `CONTRACTS.md`, including their scope and the
  distinction between a mathematical contract and independent certification.
- Trimmed the README's guarantee-heavy prose and linked the practical API
  examples to the centralized contracts reference.

### Reliability and planning observability

- Added the package-root `ModeNexusInvariantError` and always-on
  postcondition checks for returned probabilities, normalized posterior and
  belief rows, EM monotonicity, VOI bounds, conditioned evidence, and planner
  certificate relationships. Invalid caller inputs continue to use
  `ValueError`; the dedicated exception signals an implementation invariant.
- Added an independent exhaustive horizon-two planning oracle for tiny state,
  outcome, and observation spaces. It checks exact conditional policies,
  chance and branch constraints, pruning bounds, and scenario-robust metrics
  without calling ModeNexus planning or inference internals.
- The new oracle exposed and fixed a robust-audit evidence-composition defect:
  target evidence had overwritten conflicting scenario state evidence, which
  could yield a goal probability above one. Conflicts now contribute zero
  probability.
- Added `CompiledPlanner.estimate_belief_work()` preflight forecasts and
  per-result `PlanningWorkReport` measurements for action evaluations, goal
  queries, callbacks, policy nodes, branches, frontier work, and elapsed time.
  Forecasts are explicitly workload estimates, not runtime guarantees.
- Added grouped `approximation_details`, `certificate`, and `diagnostics`
  views to `ConditionalBeliefPolicyResult` while retaining the existing flat
  fields for compatibility.

### Fixed — adversarial stress suite

- **Stress GAP-001 — explicit outcome composition:** belief planning now
  intersects target queries with already observed next-state evidence.
  Explicit stochastic outcomes fully determine reached-state probability;
  compiled transition weights no longer leak into a declared failure branch.
- **Stress GAP-002/GAP-003 — structural conditioning and smoothness:**
  `Circuit.condition()` retains evidence as asserted root literals, preventing
  re-smoothing from freeing conditioned variables. `Circuit.is_smooth()` and
  `FDCircuit.is_smooth()` now use the same global all-variables contract as
  counting guards.
- **Stress GAP-004 — singleton domains:** finite-domain variables may have one
  value. Empty domains are rejected with declaration-specific names in
  `SystemModel` and `Planner`.
- **Stress GAP-005 — dtree order coverage:** `fd.dtree_order()` now returns a
  full variable permutation, appending clause-unmentioned variables after the
  dtree prefix.
- **Stress GAP-006/GAP-007 — observed-variable posterior and VOI:** posterior
  queries intersect their value mask with existing evidence instead of
  replacing it. Observed variables return point masses, keeping entropy and
  value-of-information results normalized and bounded.
- **Stress GAP-008 — conditional sequence cap:** `max_action_sequences` is
  checked before both open-loop and observation-conditional lookahead.
- **Stress GAP-009 — chain compilation scaling:** acyclic unary/binary CNFs
  now use exact tree-DP compilation. The recorded 800-variable implication
  chain fell from roughly 9 seconds to 0.019 seconds; circuit size and compile
  time are linear.
- **Stress GAP-010 — belief accessor consistency:**
  `BeliefPolicyExecution.belief()` now matches `ModeTracker.belief()` in the
  monitor-plan-execute workflow.

### Fixed

- **GAP-001 — observed-candidate VOI:** `CompiledSystem.value_of_information`
  now omits explicitly supplied candidates that are already fixed by the
  evidence. This prevents negative values for tests whose result is known.
- **GAP-002 — mode-prior validation:** categorical priors now reject
  non-finite values, negative values, length mismatches, and vectors without
  a positive total. Valid positive vectors remain relative weights and are
  normalized automatically. Validation also covers Boolean priors, planner
  initial-state priors, dynamic mode-prior overrides, learning with empty
  observations, and loaded compiled-system weights.
- **GAP-003 — sensor-probability validation:** `false_positive` and
  `false_negative` now reject non-finite values and values outside the closed
  interval `[0, 1]`, with errors naming the sensor and parameter.
- **GAP-007 — static planner modes:** planner modes without explicit
  transition rules now persist automatically across the planning horizon.
  Static persistence is lowered directly without creating an invalid
  one-value transition selector, and detailed planner results report the
  implicit transition as a zero-cost noop.
- **GAP-015 — tracked-belief metadata preservation:** `TrackedBelief.copy()`
  and slicing now return metadata-preserving `TrackedBelief` instances, so a
  routine copy can no longer silently upgrade a beam-scoped certificate to
  `caller-supplied-belief`. In-place mutation (`belief[:] = ...`, `append`,
  `sort`, and the other mutating list methods) invalidates exactness and
  retained mass instead of reporting stale guarantees. `list(belief)` remains
  the explicit way to obtain an unscoped plain list.
- **GAP-016 — callback probability contract:** `outcome_model` and
  `observation_model` probabilities must now sum to 1 within `1e-6` relative
  tolerance. Subnormalized, supernormalized, and zero totals raise a
  `ValueError` naming the state, action, and observed total instead of being
  silently rescaled, which previously masked forgotten outcome branches.
  Input belief masses are unchanged: they remain validated, normalized
  relative weights.
- **GAP-018 — policy observation routing:** `BeliefPolicyNode.continuation()`
  now projects the supplied observation onto the node's observation schema,
  so telemetry mappings carrying extra sensor fields match their retained
  branch instead of silently routing to the pruned-observation fallback. New
  `BeliefPolicyNode.observation_schema` exposes the required keys, and
  `route()` returns a structured `BeliefPolicyRouting` reporting exact,
  fallback, terminal, or unmatched routing with the projected observation.
- **GAP-021 — certificate-bearing policy immutability:** action,
  observation, posterior-state, contributing-observation, projected-routing,
  and certificate mappings reachable from a conditional result are now
  recursively immutable. Public convenience properties still return mutable
  defensive copies for execution.
- **GAP-022 — heterogeneous observation routing:** policy routing now treats
  key absence as part of observation identity. Callback branches with
  different key sets route exactly as returned, unrelated telemetry fields
  are ignored, and a present `None` remains distinct from an absent key.
- **GAP-023 — branch-constraint certification:** every active whole-policy
  and per-branch reliability constraint now participates in
  `constraint_certification`; branch-only constraints no longer receive a
  missing status, and an infeasible branch constraint cannot be reported
  certified feasible.
- **GAP-024 — branch safety under observation pruning:** a per-branch floor
  is no longer certified feasible after raw observations are merged into a
  fallback posterior. Pruned branch certificates are `indeterminate` unless
  exact, unaggregated analysis certifies the result; exact raw-branch
  infeasibility remains `certified-infeasible`.
- **GAP-026 — best-achievable reliability scope:** constrained conditional
  results now distinguish Pareto-frontier exactness from observation
  partition optimality. `best_achievable_goal_probability_scope` identifies
  full-observation versus selected-coarsening ceilings, and pruned results
  expose an unrestricted reliability upper bound instead of presenting the
  coarsened value as a global ceiling.
- **GAP-028 — robust scenario execution costs:** native robust policy audits
  now stop a path when the compiled target is already satisfied. Scenario
  action costs and utilities no longer include continuation actions after
  physical success and match independent policy enumeration.
- **GAP-029 — inherited robust metric scope:** robust results now expose
  `inherited_metric_scope="scenario-weighted-candidate-generation"` and the
  selected candidate's `selected_scenario_weights`. Callers can distinguish
  inherited scalarization metrics from worst-case and per-scenario values
  without matching policy objects into the candidate portfolio.
- **GAP-031 — mixed terminal/nonterminal continuation costs:** ordinary
  conditional planning now charges a continuation action only to unresolved
  posterior mass. Noisy observations that mix target-satisfied and failed
  states preserve all goal probability without overcharging satisfied paths
  or understating policy utility.

### Added

- **GAP-004 — compilation controls:** added `CompileControl`,
  `CompilationStats`, `CompilationCancelled`, and
  `CompilationBudgetExceeded`. Boolean and finite-domain compilation now
  support cooperative time, node, and cache budgets; cancellation callbacks;
  and progress callbacks. The same control object is accepted by
  `compile_cnf`, `compile_fd`, `SystemModel.compile`, and `Planner.compile`.
  Interrupted exceptions carry the latest statistics snapshot.
- **GAP-005 — planner cost explanations:** added `plan_detailed()` and
  `estimate_detailed()`. Their structured results include the selected state
  trajectory, commands, normalized initial-state prior cost, each selected
  transition and its cost, hard-evidence cost, other model cost, and total
  cost. Existing `plan()` and `estimate()` tuple return values are unchanged.
- **GAP-006 — exact tracking ergonomics:** added
  `ModeTracker(..., exact=True)` with automatic joint-mode state-space sizing
  and a configurable `max_exact_states` guard. Trackers expose
  `joint_state_count`, `is_exact`, and `last_step_info`, including expansion
  truncation, beam truncation, and retained probability mass when measurable.
- **GAP-008 — belief-aware planning:** added one-step
  `CompiledPlanner.plan_belief()`. It optimizes exact expected goal
  probability or expected utility over a correlated joint belief such as
  `ModeTracker.belief()`, supports explicit stochastic outcome models,
  separates action costs from physical outcome probabilities, validates and
  normalizes belief/outcome masses, and returns every action evaluation.
  The original `BeliefPlanResult` remains the horizon-one result type.
- **GAP-009 — multi-step belief lookahead:** `plan_belief()` now supports
  planners compiled with horizons greater than one. It enumerates bounded
  command sequences, propagates explicit stochastic outcome branches,
  accumulates action costs, and maximizes terminal expected utility. New
  `BeliefPolicyResult` and `BeliefSequenceEvaluation` types expose the best
  sequence, every alternative, per-step goal probabilities, and the explicit
  `observation_branching=False` limitation. Sequence and outcome-branch
  budgets fail early with the required resource count.
- **GAP-010 — observation-contingent belief policies:** `plan_belief()` now
  accepts an `observation_model` alongside explicit stochastic outcomes and
  returns a bounded `ConditionalBeliefPolicyResult`. `BeliefPolicyNode` and
  `BeliefPolicyBranch` expose the selected action, observation probabilities,
  posterior-specific continuations, expected terminal goal probability,
  expected action cost, and utility. Perfect, partial, and stochastic
  observations use the same callback surface. Explicit policy-node,
  outcome-branch, and observation-branch budgets bound the potentially
  exponential policy tree, and successful results report the corresponding
  expansion counts.
- **GAP-011 — conditional observation pruning:** conditional planning no
  longer expands observations after the final action, where no decision
  remains. New `min_observation_probability` and
  `max_observations_per_node` controls merge rare readings into an optimized
  fallback posterior instead of dropping their mass. Policy nodes route
  unmatched readings through `continuation()`, while results expose
  generated/pruned branch counts, retained/discarded probability,
  exact-versus-heuristic action ranking, and lower-bound status. Existing
  hard node and branch budgets remain available.
- **GAP-012 — approximate action certificates:** every conditional root
  evaluation now exposes utility lower and upper bounds. Approximate results
  report the unrestricted optimal-utility upper bound, maximum possible
  root-action regret, and `root_action_certified`. A pruned result uses
  `action_ranking="certified"` when its selected lower bound dominates every
  alternative upper bound; otherwise it remains explicitly `"heuristic"`.
  Bounds use the maximum remaining reward on collapsed observation branches
  and require no exact reference run.
- **GAP-013 — tracker/planner certificate composition:** `ModeTracker.belief`
  now returns a list-compatible `TrackedBelief` with exactness and
  retained-mass metadata. Conditional planning composes known retained mass
  adversarially into per-action bounds and reports certificate scope,
  policy-only certification, and end-to-end certification separately.
  Unknown tracker mass receives conservative missing-state bounds, preventing
  a certificate valid only for a normalized beam from being presented as an
  exact-posterior guarantee.
- **GAP-014 — adaptive tracker refinement:** `ModeTracker` can now retain
  successful evidence and per-step transition overrides on request.
  `refine()` reconstructs a fresh larger tracker by replaying that history,
  while `from_history()` supports explicit checkpoints. `refine_until()`
  evaluates a downstream predicate over successively larger beliefs and
  returns every attempt with its beam, expansion width, replayed steps,
  generated candidates, replay/evaluation time, retained mass, certificate
  scope, and regret.
  Exact fallback remains deliberate and respects `max_exact_states`.
- **GAP-017 — planning cooperative controls:** `plan_belief()` accepts an
  optional `PlanControl` with cooperative `timeout_seconds`/`deadline`
  limits, a cancellation callback, and progress callbacks receiving
  `PlanningStats` snapshots (elapsed time, policy-node/outcome/observation
  counts, and the best fully evaluated root action so far), mirroring
  `CompileControl` for compilation. Cancellation raises `PlanningCancelled`;
  time budgets raise `PlanningBudgetExceeded`. The existing hard
  `max_action_sequences`/`max_outcome_branches`/`max_policy_nodes`/
  `max_observation_branches` caps now also raise `PlanningBudgetExceeded`
  carrying partial statistics; it subclasses `ValueError`, so existing
  handlers keep working.
- **GAP-020 — policy-branch posterior explainability:** every retained
  `BeliefPolicyBranch` now exposes the normalized observation-conditioned
  `posterior` the planner optimized its continuation against, plus a
  `posterior_marginals()` convenience. The aggregated pruned-observation
  fallback is exposed as `BeliefPolicyNode.fallback_branch` with its
  aggregate posterior and the `contributing_observations` merged into it;
  `route()` returns that branch for fallback routing.
- **GAP-019 — chance-constrained belief planning:** `plan_belief()` accepts
  `min_goal_probability`, a whole-policy reliability floor: feasibility is
  decided first and utility ranks only the feasible candidates. Conditional
  planning enforces the constraint by Pareto-frontier dynamic programming
  over (goal probability, expected cost) pairs — a chance constraint cannot
  be enforced per node, since the reliability one observation branch must
  deliver depends on what the others deliver.
  `min_branch_goal_probability` adds the stricter per-branch safety
  variant. Infeasibility is reported, not raised: the most reliable policy
  returns with `feasible=False` and `best_achievable_goal_probability`.
  `max_frontier_points` bounds each frontier with endpoints preserved, so
  feasibility and best-achievable stay exact within the selected observation
  partition under frontier truncation, while cost-optimality can degrade
  (`constraint_optimality`). Action
  certificates gain goal-probability lower/upper bounds, and
  `constraint_certification` composes observation pruning and
  tracker-retained mass into certified-feasible, certified-infeasible, or
  indeterminate, scoped like the utility certificates. The same floor works
  on the one-step and open-loop paths.
- **GAP-025 — frontier provisioning diagnostics:** constrained conditional
  results and `PlanningStats` now expose generated and retained frontier
  points, largest pre-cap frontier, truncated-node count, saturation by
  depth and root action, and a conservative feasible-utility upper bound and
  optimality gap. Callers can measure progress as `max_frontier_points`
  increases without weakening exact feasibility endpoints.
- **GAP-027 — scenario-robust outcome planning:** `plan_belief()` now accepts
  named `outcome_scenarios` with `robust_objective="maximin"`. A bounded,
  positive scenario-weight grid generates common executable policy trees,
  which are independently audited under every scenario. Results expose the
  candidate portfolio, per-scenario probability/cost/utility, worst-case
  metrics, robust feasibility, and the explicit
  `weight-grid-heuristic`/`robust-scenario-weight-grid` scope.
- **GAP-030 — robust branch goal constraints:** scenario-robust planning now
  accepts `min_branch_goal_probability`. Candidate audits expose per-scenario
  minimum branch probability and observation path, the limiting scenario,
  robust branch feasibility/certification, and the best minimum branch floor
  generated by the bounded weight grid.
- **GAP-032 — policy execution posterior carryover:** conditional planning
  results now create a public `BeliefPolicyExecution` through
  `result.execution(...)`. The execution state consumes concrete outcome and
  observation evidence, updates posterior belief on both terminal and
  nonterminal paths, routes the policy, tracks physical termination and
  accumulated action cost, and supports named robust outcome scenarios.
- **GAP-033 — one-step belief execution:** `BeliefPlanResult` now implements
  the same execution protocol for its selected action. Receding-horizon
  controllers can consume a concrete physical outcome, recover the updated
  latent posterior and action cost, and replan without constructing an
  observation policy or increasing the planning horizon.

### Documentation and examples

- Documented compilation controls, detailed planner results, and exact
  tracking in the README and API docstrings.
- Updated the recovery-planner example to display its cost decomposition.
- Updated the service-reliability example to request exact tracking without
  manually calculating beam capacity.
- Updated the microgrid belief-control experiment to use `plan_belief`
  instead of its application-local expected-utility loop.
- Updated the microgrid receding-horizon controller and policy trial to use
  two-step belief lookahead for prerequisite recovery actions.
- Updated the conditional microgrid experiment to validate the public policy
  tree against its independent exhaustive evaluator.
- Updated the noisy-observation scaling experiment and conditional
  controller to use explicit observation pruning with fallback behavior.
- Updated the pruning-tradeoff experiment to compare retrospective exact
  regret with the public worst-case regret certificate.
- Updated the tracker-certificate experiment to distinguish policy-only and
  end-to-end root-action guarantees.
- Updated the microgrid controller and tracker-refinement experiment to
  retain history, replay an uncertified beam at explicit exact capacity, and
  expose the resulting computational work and certificate transition.
- Documented the tracked-belief copy/mutation contract, the strict callback
  probability contract, `PlanControl` cooperative planning controls, policy
  observation routing, and branch posteriors in the README and docstrings.
- Updated the belief-metadata, validation-edge, operational-control,
  observation-routing, and branch-explainability experiments and their lab
  reports to validate the fixed behavior.
- Updated the microgrid risk-constraint experiment to exercise the public
  `min_goal_probability` chance constraint, including infeasibility
  reporting for an unreachable floor.
- Updated the mutation, heterogeneous-observation, branch-constraint,
  branch-pruning, and islanded-frontier experiments to validate GAP-021
  through GAP-025 and report the new diagnostic surface.
- Updated the best-achievable counterexample and adaptive island controller
  to validate scoped reliability ceilings and bounded scenario-robust
  planning.
- Updated the robust metric-scope, branch-safety, terminal-cost, regime
  phase-diagram, online-controller, and execution-posterior experiments to
  validate GAP-029 through GAP-033.
- Updated the black-box edge-case experiment and archived GAP-001 through
  GAP-033 under `modenexus_apps/gaps/fixed`.

### Verification

- ModeNexus test suite: **402 passed, 1 skipped**.
- Adversarial stress suite: **1,086 passed, 0 xfailed** in 13.44
  seconds.
- Black-box API edge-case checks: all fixed cases report `OK`.
- Companion applications: all **81 tests passed** in bounded partitions.
  The intentionally expensive exact island-policy partition completed in
  308.93 seconds; the remaining partitions completed without failures.
