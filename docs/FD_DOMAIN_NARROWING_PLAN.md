# Implementation Plan: Signed-CNF Domain-Narrowing BCP in `modenexus.fd`

Companion execution plan for [FD_DOMAIN_NARROWING_DESIGN.md](FD_DOMAIN_NARROWING_DESIGN.md).

---

## Scope & Files Touched

| File | Role |
|---|---|
| `modenexus/fd.py` | Normalize raw clauses in `_compile_fd`; upgrade `_FDCompiler` to bitmask domain-narrowing BCP, domain-aware memo keys, detached gadgets, and narrowed branching. |
| `tests/test_fd.py` | Add targeted soundness-invariant unit tests (Section 4A) and multi-heuristic randomized differential fuzzing against brute force (Section 4B). |
| `CONTRACTS.md` | Document FD domain-narrowing BCP semantics, 0-decision deduction accounting, and detached-gadget preservation under Compilation & Native FD sections. |
| `CHANGELOG.md` | Record the FD compiler improvement under `Unreleased`. |

No public function signatures, circuit serialization formats, evaluators, or PyTorch layers change.

---

## Step-by-Step Implementation Phases

### Phase 1 — Defensive Pre-Compilation Clause Normalization (`modenexus/fd.py`)

1. Extract clause normalization logic from `FDCnf.add_clause()` into a shared helper `_normalize_clause(spec: FDSpec, lits) -> Optional[FDClause]` returning:
   - `None` when the clause is a tautology ($S = D_0(v)$ for some literal);
   - `()` when all literals simplify to empty sets (contradiction);
   - `Tuple[FDLit, ...]` sorted by `var` with per-variable value sets unioned and clipped to `spec.full(var)`.
2. Call `_normalize_clause` from `FDCnf.add_clause()` (preserving exact existing behavior) and defensively normalize `cnf.clauses` inside `_compile_fd()` before checking for `()` or interning clauses.
3. Verify singleton initial domains (`size == 1`) continue to normalize tautological/empty literals cleanly.

### Phase 2 — Bitmask Tables & Unified Clause Reduction (`modenexus/fd.py`)

1. Add bitmask helpers at module level in `fd.py`:
   - `_iter_bits(mask: int) -> Iterator[int]` using `lsb = mask & -mask`, `val = lsb.bit_length() - 1`, `mask ^= lsb`.
   - `_set_to_mask(values: FrozenSet[int]) -> int`.
   - `_mask_to_frozenset(mask: int) -> FrozenSet[int]` (memoized or computed only on new clause interning).
2. Update `_FDCompiler.__init__` and `intern`:
   - Precompute `self.full_masks = [(1 << s) - 1 for s in cnf.spec.sizes]`.
   - Store `self.clit_masks: List[Tuple[Tuple[int, int], ...]]` alongside `self.table`.
   - Generalize `self.cunits`:
     - `()` when `not clause`;
     - `(var, smask)` whenever `len(clause) == 1` (regardless of whether `smask` has 1 bit or multiple bits);
     - `None` when `len(clause) >= 2`.
   - Replace `_assign_cache` with `self._reduce_cache: Dict[Tuple[int, int, int], int]` keyed by `(cid, var, dmask)`.
3. Implement `reduce_clause(cid: int, var: int, dmask: int) -> int` and `reduce_set(cids: FrozenSet[int], var: int, dmask: int) -> FrozenSet[int]`:
   - Skip untouched clauses in C speed via `touched = cids & self.by_var.get(var, ())`.
   - For each `(cvar, smask)` in `clit_masks[cid]`:
     - If `cvar == var`:
       - `inter = dmask & smask`
       - If `inter == dmask`: clause is satisfied $\rightarrow$ return `-1`.
       - If `inter == 0`: literal is falsified $\rightarrow$ omit literal.
       - If `inter == smask` (`0 < inter < dmask` unchanged): because normalized clauses contain `var` at most once, the entire clause is unchanged $\rightarrow$ **return `cid` immediately** (no set allocation or `intern()` call).
       - Else (`0 < inter < dmask` and `inter != smask`): keep canonical narrowed literal `(var, _mask_to_frozenset(inter))`.
     - Else: keep original literal from `self.table[cid]`.
   - Keep `assign_set(cids, var, val)` as a thin alias `self.reduce_set(cids, var, 1 << val)` if helpful for readability.

### Phase 3 — Generalized Fixpoint `bcp` & Detached Domain Gadgets (`modenexus/fd.py`)

1. Add `domain_gadget(self, var: int, dmask: int) -> int` on `_FDCompiler` (memoized in `self._gadget_cache`):
   - Emit `self.builder.or_([self.builder.leaf(var, val) for val in _iter_bits(dmask)])`.
2. Upgrade `bcp(self, cids: FrozenSet[int], narrowed: Tuple[Tuple[int, int], ...])`:
   - Precondition: all literals in `cids` are already pre-reduced against `narrowed`.
   - Seed `dom: Dict[int, int] = dict(narrowed)` and `current = cids`.
   - Loop to fixpoint:
     - Initialize `to_reduce: Dict[int, int] = {}`.
     - Scan `current` via `u = self.cunits[cid]`:
       - `if u is None: continue` (explicit `is None` check so empty tuple `()` is never skipped as falsy).
       - `if not u: return None` (`u == ()` empty clause $\rightarrow$ UNSAT).
       - `var, smask = u`: compute `nd = dom.get(var, full_masks[var]) & smask`; if `nd == 0`, return `None`; set `dom[var] = nd` and `to_reduce[var] = nd` (always marking `var` in `to_reduce` whenever a unit clause on `var` is present, ensuring subsumed 1-literal clauses are eliminated too).
     - If `not to_reduce`: break (zero empty or 1-literal clauses remain in `current`).
     - For `var, nd in to_reduce.items()`:
       - `current = self.reduce_set(current, var, nd)`.
   - Compute `res_mask = 0` over `cid in current` (`res_mask |= cmasks[cid]`).
   - Partition `sorted(dom.items())` into:
     - `singletons: Dict[int, int]` (`dmask & (dmask - 1) == 0`);
     - `detached: List[Tuple[int, int]]` (`dmask & (dmask - 1) != 0` and not `(res_mask >> v) & 1`);
     - `active_narrowed: Tuple[Tuple[int, int], ...]` (`dmask & (dmask - 1) != 0` and `(res_mask >> v) & 1`).
   - Return `(singletons, detached, active_narrowed, current)`.

### Phase 4 — Domain-Aware Iterative `solve()` & Branching (`modenexus/fd.py`)

1. Change `self.memo` type to `Dict[Tuple[FrozenSet[int], Tuple[Tuple[int, int], ...]], int]`.
2. Update `cache_entries` property to include `len(self.memo) + len(self._reduce_cache) + len(self.index)`.
3. Update `solve(self, root: FrozenSet[int]) -> int`:
   - `root_state = (root, ())`; push `("visit", root_state)`.
   - **`visit` frame:**
     - Check `state in memo` (increment `cache_hits` if hit).
     - Run `res = self.bcp(cids, narrowed)`. On `None`, set `memo[state] = b.false()` and `continue`.
     - Unpack `singletons, detached, active_narrowed, residual = res`.
     - Run `comps = self.split(residual)` and update `session.components += len(comps)`.
     - Build `comp_items = []` where for each `(comp_cids, comp_mask)` in `comps`:
       - `comp_narrowed = tuple((v, dm) for v, dm in active_narrowed if (comp_mask >> v) & 1)` (fast path `()` when `not active_narrowed`).
       - `comp_key = (comp_cids, comp_narrowed)`.
       - `comp_items.append((comp_key, comp_mask))`.
     - Push `("finish_set", state, singletons, detached, [ck for ck, _ in comp_items])`.
     - For `comp_key, comp_mask` in `comp_items`: if `comp_key not in memo`, push `("comp", comp_key, comp_mask)`, else increment `cache_hits`.
   - **`comp` frame:**
     - Check `comp_key in memo` (increment `cache_hits` if hit).
     - Unpack `comp_cids, comp_narrowed = comp_key`.
     - Choose `var = self.pick_var(comp_cids, comp_mask)`.
     - Increment `session.decisions += 1`.
     - Extract `(dmask, rest_narrowed)` in a single scan over `comp_narrowed` (fast path `(full_masks[var], ())` when `not comp_narrowed`).
     - Build `branches = [(val, (self.reduce_set(comp_cids, var, 1 << val), rest_narrowed)) for val in _iter_bits(dmask)]`.
     - Push `("finish_comp", comp_key, var, branches)`.
     - For `_, sub_state` in `branches`: if `sub_state not in memo`, push `("visit", sub_state)`.
   - **`finish_comp` frame:**
     - `memo[comp_key] = b.or_([b.and_([b.leaf(var, val), memo[sub_state]]) for val, sub_state in branches])`.
   - **`finish_set` frame:**
     - Combine `[b.leaf(v, val) for v, val in sorted(singletons.items())]` + `[self.domain_gadget(v, dm) for v, dm in detached]` + `[memo[ck] for ck in comp_keys]` via `b.and_(parts)`.

### Phase 5 — Targeted Invariant Unit Tests (`tests/test_fd.py`)

Add explicit tests covering every invariant and trap from Section 4A:

1. `test_fd_detached_narrowed_variable_root_and_midtree`:
   - Single clause `(v, {0, 1})` with $D_0(v) = \{0, 1, 2, 3\}$: `model_count == 2`, exact models `{(0,), (1,)}`, `decisions == 0`, decomposable/deterministic/smooth.
   - Two-variable detachment $(v \in \{0, 1\}) \land ((v \in \{0\}) \lor (w \in \{1\}))$ with $D_0(v) = \{0, 1, 2, 3\}, D_0(w) = \{0, 1\}$ and `var_order=[w, v]`: `model_count == 3`, zero models with $v \in \{2, 3\}$, and verify `enumerate_map` with both `map_vars=[w]` and `map_vars=[w, v]`.
   - Detachment via falsified literal: $(v \in \{0, 1\}) \land ((v \in \{2\}) \lor (w \in \{0\}) \lor (u \in \{1\}))$ where falsifying $(v \in \{2\})$ detaches $v$ while leaving $(w, u)$ active.
2. `test_fd_component_cache_narrowed_domain_no_collision`:
   - 3-variable formula over $z \in \{0, 1\}, v \in \{0, 1, 2\}, w \in \{0, 1\}$ where `z = 0` narrows $D^*(v) = \{0, 1\}$ with residual $(v \in \{0\}) \lor (w \in \{1\})$ (count 3) and `z = 1` leaves $D^*(v) = \{0, 1, 2\}$ with identical residual clause (count 4); assert total `model_count == 7` (neither `6` nor `8`).
3. `test_fd_multistep_nonsingleton_fixpoint_zero_decisions`:
   - Multi-step chain over 4-valued variables where unary narrowing shrinks $x$ to $\{0, 1\}$, falsifies $(x \in \{2, 3\})$ to shrink $y$ to $\{1, 2\}$, satisfies $(y \in \{0, 1, 2\}) \lor \dots$, and narrows $z$—asserting `stats.decisions == 0` via `CompileControl(progress=...)` for both SAT and mid-fixpoint empty-clause (`()`) UNSAT variants.
4. `test_fd_raw_clause_normalization`:
   - Directly populate `cnf.clauses` with unmerged duplicate variables `((v, frozenset({0})), (v, frozenset({1})), (w, frozenset({0})))` alongside `((v, frozenset({0, 1})),)` and verify `(w = 1)` models are preserved (`model_count == 4` for $D_0(v)=\{0,1,2\}, D_0(w)=\{0,1\}$).
5. `test_fd_binary_equivalence_with_boolean_compiler`:
   - Cross-check randomized binary `FDCnf` instances (`|D_0(v)| = 2`) against `modenexus.compile_cnf` unconditionally on `model_count`, `wmc`, and `mpe`, and assert exact `decisions` parity under fixed `var_order` on ternary/cyclic instances that do not trigger `compile_cnf`'s acyclic unary/binary tree-DP fast path.

### Phase 6 — Randomized Differential Fuzzing (`tests/test_fd.py`)

Add seeded randomized fuzz tests covering:
- 4–7 variables, mixed domain sizes $d \in \{1, 2, 3, 4, 5\}$;
- Mixed unary, binary, and ternary signed clauses + random root unary restrictions (both SAT and UNSAT regimes);
- All four ordering modes: `heuristic="dynamic"`, `heuristic="minfill"`, `heuristic="dtree"`, and explicit `var_order`;
- Assertions on every instance:
  - `circuit.is_decomposable()`, `circuit.is_deterministic()`, `circuit.is_smooth()`;
  - Exact model set from `enumerate_models` equals `set(cnf.models())` (bijection, no duplicates);
  - `model_count`, `wmc`, `log_wmc`, `mpe`, and `enumerate_map` match brute force.

### Phase 7 — Regression, Benchmarks & Documentation

1. Run full `python -m pytest` suite across all ModeNexus modules (`diagnosis`, `tracking`, `planning`, `torch_backend`, `torch_learn`, `tutorial`).
2. Run `python bench/run.py` and `python bench/scale.py` to verify compile-time, decision-count, and node-count improvements with zero regressions on binary models.
3. If `arithmetic_ddnnf` (`fd_partial_z_factoring.py`) or `qsim_dnnf` (`exp07_temporal.py`) is present in sibling workspaces, run empirical before/after decision and wall-time comparisons on `fd_radix4`, `fd_radix8`, and `fd_bin`.
4. Update `CONTRACTS.md` and `CHANGELOG.md`.

---

## Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Extra tuple allocation on pure binary CNFs slows inner loop | Keep `active_narrowed = ()` as singleton empty tuple whenever no variable has $1 < |D^*(v)| < |D_0(v)|$; skip comprehension when `not active_narrowed`. |
| Subsumed unit clause `(v, S)` with $D(v) \subseteq S$ remains in `cids` if `dom[v]` didn't change | Always run `reduce_set(current, v, dom[v])` for every variable appearing in a unit clause in that `bcp` pass, guaranteeing `current` contains zero 1-literal clauses on exit. |
| Detached variable lost when `comp` branch assignment satisfies its last clause | `comp` passes `rest_narrowed` into child `visit((sub_cids, rest_narrowed))`, which runs detachment detection on `res_mask` even when `sub_cids` is empty. |
| Caller mutates `cnf.clauses` directly without `FDCnf.add_clause()` | `_compile_fd` normalizes all clauses at entry before interning. |
