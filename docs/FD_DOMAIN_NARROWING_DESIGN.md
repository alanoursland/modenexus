# Design: Signed-CNF Generalized Unit Propagation (Domain Narrowing) for `modenexus.fd`

## 1. Motivation & Problem Statement

`modenexus.fd` compiles finite-domain CNF theories (`FDCnf`) directly into multi-valued deterministic decomposable negation normal form (`FDCircuit`) without one-hot Boolean encoding. Each clause is already a **signed clause**—a disjunction of set-membership literals `(var, allowed_values)`—but `_FDCompiler` currently restricts Boolean Constraint Propagation (`bcp`) and branching in two ways:

1. **Singleton-only unit detection (`_FDCompiler.intern`):** `cunits[cid]` only records a unit clause when `len(clause) == 1 and len(clause[0][1]) == 1`. Any unit clause `(v, S)` with $2 \le |S| < |D_0(v)|$ is treated as an ordinary unresolved clause (`cunits[cid] = None`).
2. **Full-domain branching (`_FDCompiler.solve`):** At a `comp` frame, branching always iterates `range(self.spec.sizes[var])`, even when unary clauses in the component already exclude values of `var`.

Whenever $|D_0(v)| \ge 3$, non-singleton unary restrictions fail to propagate:

- **3-mode component diagnosis (`modenexus.diagnosis`):** With `v` over `("ok", "stuck_open", "stuck_closed")`, observing flow forces `v != "stuck_closed"`, i.e., the size-2 unit clause `(v, {0, 1})`. Today this unit clause does not narrow `v`, consumes a search decision (`decisions += 1`), branches on the excluded value `2` only to hit `FALSE`, and fails to satisfy downstream clauses like `(v, {0, 1}) | (w, {1})` or strip falsified literals like `(v, {2})` from `(v, {2}) | (u, {0})`.
- **Quantized continuous variables (`SystemModel.quantized`):** Threshold atoms (`level.below(t)`) over 4+ buckets produce multi-value unit clauses `(level, {0, ..., k})` that stall until explicit branching.
- **Qualitative simulation (`gaps/sliced-theory-compilation.md`) & higher-radix arithmetic (`arithmetic_ddnnf`):** Multi-valued interval/digit bounds (e.g., `fd_radix4`, `fd_radix8` under partial product observations) explore nearly the full $d^n$ search tree because non-singleton digit restrictions never cascade through carry/borrow clauses.

Upgrading `_FDCompiler` to **generalized signed-CNF domain-narrowing BCP** resolves all of these cases while keeping `FDCircuit` node types, query evaluators, `TorchCircuit`, and external APIs completely unchanged.

---

## 2. Formal Semantics & ModeNexus Contract Alignment

Let $V = \{0, \dots, n - 1\}$, where each $v \in V$ has initial domain $D_0(v) = \{0, \dots, |D_0(v)| - 1\}$ with **$|D_0(v)| \ge 1$**.

> **ModeNexus Contract Note (`CONTRACTS.md`):** Unlike textbook formulations that assume $|D_0(v)| \ge 2$, ModeNexus explicitly permits singleton initial domains (`FDSpec.add_var(1)`). Defining strict narrowing by $\emptyset \subsetneq D(v) \subsetneq D_0(v)$ handles $|D_0(v)| = 1$ seamlessly: a singleton variable has no non-empty strict subset, never enters narrowed-domain maps, never appears in normalized clauses (any non-empty literal covers $D_0(v)$ and makes its clause tautological; any empty literal is dropped), and is padded by `FDCircuit.smooth()` as `leaf(v, 0)`.

### 2.1 Clause Normalization

Every input clause $C = \bigvee_j (v_j \in S_j)$ is normalized before search so each variable appears **at most once**:

1. Intersect each literal with $D_0(v_j)$ and union duplicate variables: $(v \in S_1) \lor (v \in S_2) \mapsto (v \in (S_1 \cup S_2) \cap D_0(v))$.
2. Drop falsified literals $(v \in \emptyset)$.
3. If any literal has $S = D_0(v)$, drop the entire clause (tautology).
4. Sort remaining literals by `var`. An empty tuple `()` denotes immediate contradiction ($\bot$).

`FDCnf.add_clause()` already enforces rules 1–4. To protect callers that construct or mutate `cnf.clauses` directly, `_compile_fd()` will also normalize raw clauses once at compiler entry.

### 2.2 Subproblem State

A compilation subproblem over variable scope $U \subseteq V$ is represented by a pair $(D, \mathcal{F})$ where:

- $D(v) \subseteq D_0(v)$ is the current non-empty allowed domain of $v$, stored sparsely as overrides for strictly narrowed variables ($\emptyset \subsetneq D(v) \subsetneq D_0(v)$), defaulting to $D_0(v)$ elsewhere;
- $\mathcal{F}$ is a set of interned normalized clauses.

Its Boolean semantics over $U$ is:

$$\Phi(D, \mathcal{F}) \;\equiv\; \left(\bigwedge_{v \in U} (v \in D(v))\right) \land \bigwedge_{C \in \mathcal{F}} C.$$

---

## 3. Generalized Domain-Narrowing Fixpoint (`bcp`)

### 3.1 Literal & Clause Reduction Under $D$

Given current domain $D(v)$ and a literal $\ell = (v \in S)$:

| Bitmask Condition (`inter = dmask & smask`) | Semantic Relation | Action on Clause $C$ |
|---|---|---|
| `inter == dmask` | $D(v) \subseteq S$ (**Satisfied**) | Drop $C$ from $\mathcal{F}$ (`-1`). |
| `inter == 0` | $D(v) \cap S = \emptyset$ (**Falsified**) | Strip $\ell$ from $C$. |
| `0 < inter < dmask` | $\emptyset \subsetneq D(v) \cap S \subsetneq D(v)$ (**Active**) | Replace $\ell$ by canonical narrowed literal $(v \in D(v) \cap S)$. |

### 3.2 Mandatory Clause Canonicalization in `_FDCompiler`

In general signed-CNF theory, cache keys may hold original clauses plus $D$. In `_FDCompiler`, **canonicalizing active literals to $S \cap D(v)$ and stripping falsified literals is mandatory** for two architectural reasons:

1. **Bitmask component splitting (`_FDCompiler.split`):** `split()` computes connected components solely from `self.cmasks[cid]`. If $(v \in \{2\})$ in $(v \in \{2\}) \lor (w \in \{0\}) \lor (u \in \{1\})$ is falsified under $D^*(v) = \{0, 1\}$ without stripping $v$ from the interned clause, `cmasks[cid]` retains bit $v$, falsely bridging components that are now independent.
2. **Exact detachment detection (Invariant 1, Case 2):** If the clause above was the *only* clause mentioning $v$, falsifying $(v \in \{2\})$ detaches $v$ from the residual formula. Leaving bit $v$ set in `cmasks[cid]` would hide that detachment during `bcp`, pass $v$ into the $(w, u)$ component, and silently drop $v$'s narrowed domain $D^*(v) = \{0, 1\}$ once $w = 0$ satisfies the clause—causing silent model overcounting.
3. **Higher cache hit rate:** Two distinct clauses such as $(v \in \{0, 2\}) \lor (w \in \{1\})$ and $(v \in \{0\}) \lor (w \in \{1\})$ become identical under $D^*(v) = \{0, 1\}$ and intern to the same clause ID.

### 3.3 Fixpoint Loop & Confluence

**Precondition (`bcp` input invariant):** Whenever `bcp(cids, narrowed_in)` is invoked inside `solve()`, every literal `(u, S)` in `cids` is **already reduced** against `narrowed_in` ($0 < |S| < |D(u)|$):
- At the root `visit`, `narrowed_in == ()`, so normalized input clauses trivially satisfy $0 < |S| < |D_0(u)|$.
- At a child `visit` spawned by `comp`, `comp_cids` was post-fixpoint under `comp_narrowed`, and `reduce_set(comp_cids, var, 1 << val)` only removes `var` (or drops satisfied clauses) without altering any other literal `(u, S)`—at most exposing `(u, S)` as a new 1-literal unit clause with $S \subsetneq D(u)$, which the first fixpoint scan immediately processes.

Starting from `(cids, narrowed_in)`:

1. Initialize sparse map `dom: Dict[int, int] = dict(narrowed_in)` (defaulting to `full_masks[v]` for unnarrowed variables) and `current = cids`.
2. Loop while `current` contains any empty clause or 1-literal clause:
   - Scan `cid in current` via `u = self.cunits[cid]`:
     - **`if u is None: continue`** ($\ge 2$ literals; note explicit `is None` guard so empty tuple `()` is never skipped as falsy).
     - **`if not u: return None`** (`u == ()`, empty clause $\rightarrow$ **UNSAT**).
     - Otherwise `var, smask = u`: compute `nd = dom.get(var, full_masks[var]) & smask`. If `nd == 0`, return **UNSAT**. Update `dom[var] = nd` and record `to_reduce[var] = nd` (always marking `var` in `to_reduce` even when `nd` did not shrink, so subsumed unit clauses with $D(v) \subseteq S$ are guaranteed to be stripped from `current`).
   - If `not to_reduce`: break (fixpoint reached; zero empty or 1-literal clauses remain in `current`).
   - For each `var, nd` in `to_reduce.items()`, set `current = self.reduce_set(current, var, nd)`:
     - Clauses with `inter == nd` (including all unit clauses on `var`) drop out (`-1`).
     - Clauses with `inter == 0` lose literal `var` (potentially creating `()` or new unit clauses for the next iteration).
     - Clauses with `0 < inter < nd` and **`inter == smask`** return `cid` immediately with zero allocation or interning (since each variable occurs at most once per normalized clause).
     - Clauses with `0 < inter < nd` and `inter != smask` intern with narrowed literal `(var, inter)`.
3. At fixpoint:
   - Every surviving clause in `residual` (`current`) has **at least 2 literals**, and every literal `(v, smask)` satisfies `0 < smask < dom[v]`.
   - Every variable $v$ in `dom` satisfies $1 \le |D^*(v)| < |D_0(v)|$.

**Termination & Confluence:** Each round strictly decreases $\sum_{v \in V} |D(v)|$, terminating in at most $\sum_v (|D_0(v)| - 1)$ domain-tightening steps. Because set intersection is monotone, associative, and commutative, and clause satisfaction/falsification is monotone under shrinking $D$, the fixpoint $(D^*, \mathcal{F}^*)$ is unique (Church–Rosser) regardless of iteration order. When $|D_0(v)| \le 2$ for all $v$, every strict non-empty subset has size 1, so the fixpoint specializes identically to singleton BCP.

---

## 4. Compiler Architecture & The Four d-DNNF Invariants

### 4.1 Bitmask Data Structures in `_FDCompiler`

Extend `_FDCompiler` with integer bitmasks (leveraging Python's arbitrary-precision `int` operations):

- `self.full_masks: List[int]` — `(1 << size) - 1` for each variable `var`.
- `self.clit_masks: List[Tuple[Tuple[int, int], ...]]` — parallel to `self.table`, storing `(var, smask)` per interned clause for fast C-speed integer `&` reductions.
- `self.cunits: List[Optional[Tuple[int, int]]]` — `()` for the empty clause, `(var, smask)` for **any** 1-literal clause (singleton or non-singleton), `None` for $\ge 2$-literal clauses.
- `self._reduce_cache: Dict[Tuple[int, int, int], int]` — memoizes `(cid, var, dmask) -> reduced_cid_or_minus_1`. Note that assigning `var = val` is simply `reduce_clause(cid, var, 1 << val)`, unifying singleton assignment and domain narrowing behind one cache and one `by_var` set-intersection path (`reduce_set(cids, var, dmask)`).
- `self._gadget_cache: Dict[Tuple[int, int], int]` — memoizes deterministic domain gadgets $G(v, D^*(v)) = \bigvee_{x \in D^*(v)} \text{leaf}(v, x)$ by `(var, dmask)`.

### 4.2 Invariant 1 — Single-Owner Lifecycle for Narrowed Variables

At the end of `bcp(cids, narrowed_in)`, compute `res_mask = 0` as the bitwise OR of `cmasks[cid]` over `cid in residual`. Partition all narrowed variables `v, dmask` in `dom` into three pairwise-disjoint buckets:

1. **Singletons (`dmask & (dmask - 1) == 0`):**
   - `val = dmask.bit_length() - 1`.
   - Placed in `singletons[v] = val` and emitted as `b.leaf(v, val)` in `finish_set`. Because reducing by a 1-bit `dmask` either satisfies a literal (`inter == dmask`) or falsifies it (`inter == 0`), `v` never appears in `residual` (`(res_mask >> v) & 1 == 0`).
2. **Detached narrowed variables (`dmask & (dmask - 1) != 0` and `(res_mask >> v) & 1 == 0`):**
   - Placed in `detached: List[Tuple[int, int]]` and **immediately emitted** in `finish_set` as the deterministic gadget:
     $$G(v, D^*(v)) = \bigvee_{x \in D^*(v)} (v = x).$$
   - Because $v \notin \operatorname{vars}(\mathcal{F}^*)$, $G(v, D^*(v))$ is variable-disjoint from `singletons`, all other `detached` variables, and every component of `residual` (**decomposable**), while its leaves $(v = x)$ are pairwise mutually exclusive (**deterministic**) with exact count $|D^*(v)|$.
3. **Active narrowed variables (`dmask & (dmask - 1) != 0` and `(res_mask >> v) & 1 == 1`):**
   - **Not** emitted in `finish_set` (emitting here would duplicate $v$ with its component and break decomposability).
   - Passed exclusively into the unique connected component $(K_i, \text{comp\_mask}_i)$ of `split(residual)` having `(comp_mask_i >> v) & 1 == 1`.

### 4.3 Invariant 2 — Domain-Aware Subproblem & Component Cache Keys

Define `NarrowedTuple = Tuple[Tuple[int, int], ...]`, sorted by `var`, containing `(v, dmask)` only for non-singleton narrowed variables ($1 < |D(v)| < |D_0(v)|$).

Both `visit` states and `comp` states use the unified key type:

$$\text{StateKey} = \bigl(\text{FrozenSet[int]},\; \text{NarrowedTuple}\bigr).$$

- At root: `root_state = (root_clauses, ())`.
- After `split(residual)` in `visit`: for each component `(comp_cids, comp_mask)`, construct
  ```python
  comp_narrowed = tuple(
      (v, dm) for v, dm in active_narrowed if (comp_mask >> v) & 1
  )
  comp_key = (comp_cids, comp_narrowed)
  ```
- **Why `visit` also takes `(sub_cids, rest_narrowed)` from `comp`:**
  When `comp` branches on `var = val`, reducing `comp_cids` by `var = val` may satisfy the **last** clause mentioning another narrowed variable $u \in \text{comp\_narrowed}$ ($u \neq \text{var}$). Passing `rest_narrowed = tuple((u, dm) for u, dm in comp_narrowed if u != var)` into `visit((sub_cids, rest_narrowed))` ensures the child `visit` sees `(res_mask >> u) & 1 == 0` and emits $G(u, D^*(u))$ without colliding in `self.memo` against an unconstrained occurrence of `sub_cids`.
- **Zero-overhead binary specialization:** When $|D_0(v)| \le 2$ for all $v$, no variable can have $1 < |D^*(v)| < |D_0(v)|$, so `NarrowedTuple` is **always `()`** at every node.

### 4.4 Invariant 3 — Narrowed Branching & Decision Accounting

At a `comp` frame for `comp_key = (comp_cids, comp_narrowed)` with `comp_mask`:

1. Choose `var = self.pick_var(comp_cids, comp_mask)`. Because `comp_cids` is post-fixpoint, $|D^*(var)| \ge 2$ holds unconditionally.
2. Increment `self.session.decisions += 1` (only genuine `comp` branches count as decisions; BCP narrowings and detached-gadget emissions count as `0` decisions).
3. Extract `(dmask, rest_narrowed)` in a **single pass** over `comp_narrowed` (with fast path `(self.full_masks[var], ())` when `not comp_narrowed`), and iterate **only over set bits `val` of `dmask`**.
4. For each allowed `val`:
   - Compute `sub_cids = self.reduce_set(comp_cids, var, 1 << val)`.
   - Form `sub_state = (sub_cids, rest_narrowed)` where `rest_narrowed` drops `var`.
   - Push `("visit", sub_state)` if not already in `self.memo`.
5. In `finish_comp`:
   ```python
   memo[comp_key] = b.or_(
       [b.and_([b.leaf(var, val), memo[sub_state]]) for val, sub_state in branches]
   )
   ```
   Every surviving child of `b.or_` asserts a distinct `leaf(var, val)`, preserving syntactic determinism (`FDCircuit.is_deterministic()`).

### 4.5 Invariant 4 — Entry Path, Query, Smoothing, Marginal-MAP & Torch Compatibility

- **`_compile_fd()` root path:** Aside from returning `FALSE` when an empty clause `()` is already present after normalization, `_compile_fd()` has **no early-exit shortcuts** that bypass `_FDCompiler.solve()`. In particular, 0-clause, 1-clause, and unit-only formulas (such as a single non-singleton unit clause `(v, {0, 1})`) always run through `solve()` $\rightarrow$ `bcp()` $\rightarrow$ `finish_set`, guaranteeing detached gadgets $G(v, D^*(v))$ are emitted.
- **Shared `self.memo` across `visit` and `comp`:** Storing both `visit` states `(cids, narrowed)` and `comp` states `(comp_cids, comp_narrowed)` in one dictionary is sound: `comp_key == state` occurs if and only if `state` is already a post-fixpoint single component with zero singletons and zero detached variables, in which case `finish_set` wraps `[memo[comp_key]]` via `b.and_([x]) == x`.
- **`FDCircuit.smooth()`:** Detached narrowed variables already mention $v$ via $G(v, D^*(v))$; completely unconstrained variables ($D^*(v) = D_0(v)$ and $v \notin \operatorname{vars}(\mathcal{F}^*)$) remain unmentioned until `smooth()` pads them with full-domain gadgets $\bigvee_{x \in D_0(v)} (v = x)$.
- **Counting, WMC, `log_wmc`, MPE, `enumerate_models`, `sample`, `TorchCircuit`:** Operate purely on `FDCircuit` arrays (`AND`, `OR`, `LIT`, `TRUE`, `FALSE`), which are unchanged.
- **Marginal MAP (`fd.enumerate_map`):** `enumerate_map` checks that every `OR` node whose subtree mentions a `map_vars` variable asserts at least one common `map_vars` variable across all its children. Both narrowed `comp` `OR` nodes (`var` asserted on every branch) and detached gadgets $G(v, D^*(v))$ (`v` asserted on every leaf child) satisfy this check directly.
- **`CompileControl.cache_entries`:** `len(self.memo) + len(self._reduce_cache) + len(self.index)` continues to report total interned/cached state accurately for cooperative memory caps (`max_cache_entries`).

---

## 5. Worked Trace on the Spec's Two Corner Cases

1. **Mid-tree detachment:** $D_0(v) = \{0, 1, 2, 3\}$, $D_0(w) = \{0, 1\}$, clauses $(v \in \{0, 1\}) \land ((v \in \{0\}) \lor (w \in \{1\}))$, `var_order = [w, v]`.
   - Root `visit`: unit clause $(v \in \{0, 1\})$ narrows $D^*(v) = \{0, 1\}$ and is absorbed. Residual clause $((v \in \{0\}) \lor (w \in \{1\}))$ stays active (`0 < 0b0001 < 0b0011`). Component key: `({cid}, ((v, 0b0011),))`.
   - `comp` picks `w` (`decisions = 1`), `rest_narrowed = ((v, 0b0011),)`:
     - Branch `w = 0`: reduces residual to unit `(v in {0})`. Child `visit` narrows $v$ to `{0}` (singleton), emits `leaf(v, 0)` (1 model: `(0, 0)`).
     - Branch `w = 1`: satisfies residual (`sub_cids = frozenset()`). Child `visit((frozenset(), ((v, 0b0011),)))` sees `res_mask == 0`, classifies `v` as **detached**, and emits $G(v, \{0, 1\}) = (v = 0) \lor (v = 1)$ (2 models: `(0, 1), (1, 1)`).
   - Total models = **3**, `decisions = 1`.
2. **Component-cache collision trap:** Branch `z = 0` yields `({C}, ((v, 0b011),))` while branch `z = 1` yields `({C}, ())` for the same residual clause $C = (v \in \{0\}) \lor (w \in \{1\})$. Their `StateKey`s differ in the second slot, compiling cleanly to model counts $3 + 4 = 7$.
