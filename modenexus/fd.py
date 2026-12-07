"""Native finite-domain circuits, compilation, and queries.

Variables use direct ``variable=value`` leaves rather than one-hot Boolean
encodings. Representation and evaluation contracts are in ``CONTRACTS.md``.
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from itertools import product
from typing import (
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from .circuit import AND, FALSE, LIT, OR, TRUE
from .compile_control import CompileControl, _CompileSession
from .eval import _forward
from .kbest import _NodeStream

FDLit = Tuple[int, FrozenSet[int]]  # (var, allowed value indices)
FDClause = Tuple[FDLit, ...]
FDNarrowed = Tuple[Tuple[int, int], ...]  # sorted (var, domain_bitmask)
FDStateKey = Tuple[FrozenSet[int], FDNarrowed]


def _iter_bits(mask: int) -> Iterator[int]:
    while mask:
        lsb = mask & -mask
        yield lsb.bit_length() - 1
        mask ^= lsb


def _set_to_mask(values: Iterable[int]) -> int:
    mask = 0
    for val in values:
        mask |= 1 << val
    return mask


def _mask_to_frozenset(mask: int) -> FrozenSet[int]:
    return frozenset(_iter_bits(mask))


def _normalize_clause(
    spec: "FDSpec", lits: Iterable[Tuple[int, Iterable[int]]]
) -> Optional[FDClause]:
    """Normalize a signed FD clause: union duplicate variables, drop empty
    literals, and return ``None`` if tautological or ``()`` if contradictory."""
    if isinstance(lits, tuple):
        prev_var = -1
        already_normal = True
        for item in lits:
            if not (isinstance(item, tuple) and len(item) == 2):
                already_normal = False
                break
            var, vs = item
            if not (
                isinstance(var, int)
                and 0 <= var < spec.num_vars
                and var > prev_var
                and isinstance(vs, frozenset)
                and 0 < len(vs) < spec.sizes[var]
                and all(isinstance(v, int) and 0 <= v < spec.sizes[var] for v in vs)
            ):
                already_normal = False
                break
            prev_var = var
        if already_normal:
            return lits

    merged: Dict[int, FrozenSet[int]] = {}
    for var, values in lits:
        if not 0 <= var < spec.num_vars:
            raise ValueError(f"variable {var} out of range for FDSpec")
        vs = frozenset(values) & spec.full(var)
        merged[var] = merged.get(var, frozenset()) | vs
    clause: List[FDLit] = []
    for var, vs in sorted(merged.items()):
        if vs == spec.full(var):
            return None  # tautology
        if vs:
            clause.append((var, vs))
    return tuple(clause)


class FDSpec:
    """Variable table: domain sizes and dense mvlit numbering."""

    def __init__(self) -> None:
        self.sizes: List[int] = []
        self.offsets: List[int] = []
        self.total = 0

    @property
    def num_vars(self) -> int:
        return len(self.sizes)

    def add_var(self, size: int) -> int:
        if size < 1:
            raise ValueError(
                f"domain size must be at least 1; got {size}"
            )
        self.offsets.append(self.total)
        self.sizes.append(size)
        self.total += size
        return len(self.sizes) - 1

    def mvlit(self, var: int, val: int) -> int:
        if not 0 <= val < self.sizes[var]:
            raise ValueError(f"value {val} out of domain for var {var}")
        return self.offsets[var] + val

    def decode(self, mvlit: int) -> Tuple[int, int]:
        # Linear scan is fine for the sizes we handle; callers in hot loops
        # keep their own mapping.
        for var in range(len(self.offsets) - 1, -1, -1):
            if mvlit >= self.offsets[var]:
                return var, mvlit - self.offsets[var]
        raise ValueError(f"bad mvlit {mvlit}")

    def full(self, var: int) -> FrozenSet[int]:
        if not 0 <= var < len(self.sizes):
            raise ValueError(f"variable {var} out of range for FDSpec")
        return frozenset(range(self.sizes[var]))


class FDCnf:
    """A conjunction of FD clauses over an :class:`FDSpec`."""

    def __init__(self, spec: Optional[FDSpec] = None):
        self.spec = spec or FDSpec()
        self.clauses: List[FDClause] = []

    def copy(self) -> FDCnf:
        """Copy the declarations and clauses for independent modification."""
        cnf = FDCnf()
        cnf.spec.sizes = self.spec.sizes.copy()
        cnf.spec.offsets = self.spec.offsets.copy()
        cnf.spec.total = self.spec.total
        cnf.clauses = self.clauses.copy()
        return cnf

    def add_clause(self, lits: Iterable[Tuple[int, Iterable[int]]]) -> None:
        """Add a disjunction of ``(var, values)`` literals.  Same-variable
        literals are unioned; a literal covering the full domain makes the
        clause a tautology (dropped); empty-set literals are dropped."""
        norm = _normalize_clause(self.spec, lits)
        if norm is not None:
            self.clauses.append(norm)

    # -- reference semantics (exponential; tests and tiny problems) ----
    def satisfied_by(self, assignment: Sequence[int]) -> bool:
        for clause in self.clauses:
            if not any(assignment[var] in vs for var, vs in clause):
                return False
        return True

    def models(self) -> Iterator[Tuple[int, ...]]:
        for assignment in product(*(range(s) for s in self.spec.sizes)):
            if self.satisfied_by(assignment):
                yield assignment


# ----------------------------------------------------------------------
# Circuit
# ----------------------------------------------------------------------
class FDCircuit:
    """Finite-domain NNF circuit; ``lits[i]`` holds the mvlit for leaves."""

    def __init__(self, spec: FDSpec, kinds, lits, children, root):
        self.spec = spec
        self.kinds = kinds
        self.lits = lits
        self.children = children
        self.root = root

    def __len__(self) -> int:
        return len(self.kinds)

    @property
    def num_edges(self) -> int:
        return sum(len(c) for c in self.children)

    # Duck-typed hooks used by shared evaluators / the torch backend.
    def leaf_index(self, lit: int) -> int:
        return lit

    @property
    def num_weight_slots(self) -> int:
        return self.spec.total

    def var_sets(self) -> List[frozenset]:
        out: List[frozenset] = []
        for i, kind in enumerate(self.kinds):
            if kind == LIT:
                out.append(frozenset((self.spec.decode(self.lits[i])[0],)))
            elif kind in (AND, OR):
                s: frozenset = frozenset()
                for c in self.children[i]:
                    s = s | out[c]
                out.append(s)
            else:
                out.append(frozenset())
        return out

    def mentioned_vars(self) -> frozenset:
        return self.var_sets()[self.root]

    def asserted_values(self) -> List[frozenset]:
        """Per-node sets of (var, value) pairs every model must take."""
        out: List[frozenset] = []
        for i, kind in enumerate(self.kinds):
            if kind == LIT:
                out.append(frozenset((self.spec.decode(self.lits[i]),)))
            elif kind == AND:
                s: frozenset = frozenset()
                for c in self.children[i]:
                    s = s | out[c]
                out.append(s)
            else:
                out.append(frozenset())
        return out

    def is_decomposable(self) -> bool:
        vs = self.var_sets()
        for i, kind in enumerate(self.kinds):
            if kind != AND:
                continue
            seen: set = set()
            for c in self.children[i]:
                if seen & vs[c]:
                    return False
                seen |= vs[c]
        return True

    def is_smooth(self) -> bool:
        if self.kinds[self.root] == FALSE:
            return True
        vs = self.var_sets()
        for i, kind in enumerate(self.kinds):
            if kind != OR:
                continue
            ch = self.children[i]
            if ch and any(vs[c] != vs[ch[0]] for c in ch[1:]):
                return False
        return vs[self.root] == frozenset(
            range(self.spec.num_vars)
        )

    def is_deterministic(self) -> bool:
        """Run the circuit's conservative syntactic determinism check."""
        asserted = self.asserted_values()
        for i, kind in enumerate(self.kinds):
            if kind != OR:
                continue
            ch = self.children[i]
            for a in range(len(ch)):
                da = dict(asserted[ch[a]])
                for b in range(a + 1, len(ch)):
                    if not any(
                        var in da and da[var] != val
                        for var, val in asserted[ch[b]]
                    ):
                        return False
        return True

    def smooth(self) -> "FDCircuit":
        """Return the smoothed form used by counting evaluators."""
        if self.kinds[self.root] == FALSE:
            return FDCircuit(self.spec, [FALSE], [0], [()], 0)
        vs = self.var_sets()
        b = FDBuilder(self.spec)
        gadgets: Dict[int, int] = {}

        def gadget(var: int) -> int:
            if var not in gadgets:
                gadgets[var] = b.or_(
                    [b.leaf(var, v) for v in range(self.spec.sizes[var])]
                )
            return gadgets[var]

        def pad(node_id: int, missing) -> int:
            missing = sorted(missing)
            if not missing:
                return node_id
            return b.and_([node_id] + [gadget(v) for v in missing])

        new_id: List[int] = []
        for i, kind in enumerate(self.kinds):
            if kind == FALSE:
                new_id.append(b.false())
            elif kind == TRUE:
                new_id.append(b.true())
            elif kind == LIT:
                var, val = self.spec.decode(self.lits[i])
                new_id.append(b.leaf(var, val))
            elif kind == AND:
                new_id.append(b.and_([new_id[c] for c in self.children[i]]))
            else:
                union: frozenset = frozenset()
                for c in self.children[i]:
                    union = union | vs[c]
                new_id.append(
                    b.or_(
                        [pad(new_id[c], union - vs[c]) for c in self.children[i]]
                    )
                )
        root = pad(
            new_id[self.root],
            frozenset(range(self.spec.num_vars)) - vs[self.root],
        )
        return b.finish(root)

    def stats(self) -> Dict[str, int]:
        c = Counter(self.kinds)
        return {
            "nodes": len(self),
            "edges": self.num_edges,
            "and": c[AND],
            "or": c[OR],
            "lit": c[LIT],
            "vars": self.spec.num_vars,
        }

    def __repr__(self) -> str:  # pragma: no cover
        s = self.stats()
        return (
            f"FDCircuit(nodes={s['nodes']}, edges={s['edges']}, "
            f"and={s['and']}, or={s['or']}, lit={s['lit']}, vars={s['vars']})"
        )


class FDBuilder:
    """Hash-consing bottom-up builder (FD twin of CircuitBuilder)."""

    def __init__(self, spec: FDSpec):
        self.spec = spec
        self.kinds: List[int] = []
        self.lits: List[int] = []
        self.children: List[Tuple[int, ...]] = []
        self._unique: Dict[Tuple, int] = {}

    def _emit(self, kind: int, lit: int, children: Tuple[int, ...]) -> int:
        key = (kind, lit, children)
        idx = self._unique.get(key)
        if idx is None:
            idx = len(self.kinds)
            self.kinds.append(kind)
            self.lits.append(lit)
            self.children.append(children)
            self._unique[key] = idx
        return idx

    def false(self) -> int:
        return self._emit(FALSE, 0, ())

    def true(self) -> int:
        return self._emit(TRUE, 0, ())

    def leaf(self, var: int, val: int) -> int:
        return self._emit(LIT, self.spec.mvlit(var, val), ())

    def and_(self, child_ids: Sequence[int]) -> int:
        flat: List[int] = []
        for c in child_ids:
            kind = self.kinds[c]
            if kind == FALSE:
                return self.false()
            if kind == TRUE:
                continue
            if kind == AND:
                flat.extend(self.children[c])
            else:
                flat.append(c)
        flat = sorted(set(flat))
        if not flat:
            return self.true()
        if len(flat) == 1:
            return flat[0]
        return self._emit(AND, 0, tuple(flat))

    def or_(self, child_ids: Sequence[int]) -> int:
        kept: List[int] = []
        for c in child_ids:
            kind = self.kinds[c]
            if kind == TRUE:
                return self.true()
            if kind == FALSE:
                continue
            kept.append(c)
        kept = sorted(set(kept))
        if not kept:
            return self.false()
        if len(kept) == 1:
            return kept[0]
        return self._emit(OR, 0, tuple(kept))

    def finish(self, root: int) -> FDCircuit:
        reachable = [False] * len(self.kinds)
        stack = [root]
        reachable[root] = True
        while stack:
            n = stack.pop()
            for c in self.children[n]:
                if not reachable[c]:
                    reachable[c] = True
                    stack.append(c)
        remap = [-1] * len(self.kinds)
        kinds: List[int] = []
        lits: List[int] = []
        children: List[Tuple[int, ...]] = []
        for i in range(len(self.kinds)):
            if reachable[i]:
                remap[i] = len(kinds)
                kinds.append(self.kinds[i])
                lits.append(self.lits[i])
                children.append(tuple(remap[c] for c in self.children[i]))
        return FDCircuit(self.spec, kinds, lits, children, remap[root])


# ----------------------------------------------------------------------
# Compilation: exhaustive d-way DPLL with domain-narrowing BCP,
# components, and caching.
#
# Clauses are interned to integer ids: residual states pair a frozenset
# of clause ids with any active non-singleton narrowed variable domains,
# per-clause domain reductions are memoized globally in `_reduce_cache`,
# and clauses untouched by a domain update keep their id without rescan.
# ----------------------------------------------------------------------
class _FDCompiler:
    def __init__(
        self, cnf: FDCnf, var_order: Optional[Sequence[int]], session=None
    ):
        self.spec = cnf.spec
        self.var_order = var_order
        self.session = session
        self.builder = FDBuilder(cnf.spec)
        self.full_masks: List[int] = [(1 << s) - 1 for s in cnf.spec.sizes]
        self.table: List[FDClause] = []
        self.clit_masks: List[Tuple[Tuple[int, int], ...]] = []
        self.cvars: List[frozenset] = []
        # per-clause variable bitmask (bit v set iff var v occurs) and
        # unit summary: () for the empty clause, (var, smask) for any
        # 1-literal clause (singleton or multi-value), None otherwise.
        self.cmasks: List[int] = []
        self.cunits: List[Optional[Tuple[int, int]]] = []
        # var -> set of interned clause ids mentioning it, so reduce_set
        # can separate touched from untouched clauses with C-speed set
        # intersection instead of a per-clause Python loop
        self.by_var: Dict[int, set] = {}
        self.index: Dict[FDClause, int] = {}
        # (clause id, var, dmask) -> new clause id, or -1 when satisfied
        self._reduce_cache: Dict[Tuple[int, int, int], int] = {}
        self._fset_cache: Dict[int, FrozenSet[int]] = {}
        self._gadget_cache: Dict[Tuple[int, int], int] = {}
        self.memo: Dict[FDStateKey, int] = {}

    @property
    def cache_entries(self) -> int:
        """Total entries across residual, reduction, and clause caches."""
        return len(self.memo) + len(self._reduce_cache) + len(self.index)

    def intern(self, clause: FDClause) -> int:
        cid = self.index.get(clause)
        if cid is None:
            cid = len(self.table)
            self.table.append(clause)
            self.cvars.append(frozenset(var for var, _ in clause))
            lit_masks: List[Tuple[int, int]] = []
            mask = 0
            by_var = self.by_var
            for var, vs in clause:
                smask = _set_to_mask(vs)
                lit_masks.append((var, smask))
                mask |= 1 << var
                by_var.setdefault(var, set()).add(cid)
            self.clit_masks.append(tuple(lit_masks))
            self.cmasks.append(mask)
            if not clause:
                self.cunits.append(())
            elif len(clause) == 1:
                self.cunits.append(lit_masks[0])
            else:
                self.cunits.append(None)
            self.index[clause] = cid
        return cid

    def reduce_clause(self, cid: int, var: int, dmask: int) -> int:
        if not (self.cmasks[cid] >> var & 1):
            return cid
        key = (cid, var, dmask)
        r = self._reduce_cache.get(key)
        if r is None:
            clause = self.table[cid]
            lit_masks = self.clit_masks[cid]
            keep: List[FDLit] = []
            satisfied = False
            unchanged = False
            for idx, (cvar, smask) in enumerate(lit_masks):
                if cvar == var:
                    inter = dmask & smask
                    if inter == dmask:
                        satisfied = True
                        break
                    if inter == smask:
                        # Normalized clauses contain ``var`` at most once, so
                        # an unchanged active literal leaves ``cid`` intact.
                        unchanged = True
                        break
                    if inter:
                        fset = self._fset_cache.get(inter)
                        if fset is None:
                            fset = _mask_to_frozenset(inter)
                            self._fset_cache[inter] = fset
                        keep.append((var, fset))
                else:
                    keep.append(clause[idx])
            if satisfied:
                r = -1
            elif unchanged:
                r = cid
            else:
                r = self.intern(tuple(keep))
            self._reduce_cache[key] = r
        return r

    def reduce_set(
        self, cids: FrozenSet[int], var: int, dmask: int
    ) -> FrozenSet[int]:
        # Most clauses do not mention ``var``: separate the touched few
        # with one C-speed intersection and carry the rest wholesale.
        watchers = self.by_var.get(var)
        if not watchers:
            return cids
        touched = cids & watchers
        if not touched:
            return cids
        reduce_clause = self.reduce_clause
        out = set(cids - touched)
        add = out.add
        for cid in touched:
            r = reduce_clause(cid, var, dmask)
            if r >= 0:
                add(r)
        return frozenset(out)

    def assign_set(
        self, cids: FrozenSet[int], var: int, val: int
    ) -> FrozenSet[int]:
        return self.reduce_set(cids, var, 1 << val)

    def domain_gadget(self, var: int, dmask: int) -> int:
        key = (var, dmask)
        g = self._gadget_cache.get(key)
        if g is None:
            b = self.builder
            g = b.or_([b.leaf(var, val) for val in _iter_bits(dmask)])
            self._gadget_cache[key] = g
        return g

    def bcp(
        self, cids: FrozenSet[int], narrowed: FDNarrowed = ()
    ) -> Optional[
        Tuple[Dict[int, int], List[Tuple[int, int]], FDNarrowed, FrozenSet[int]]
    ]:
        """Signed-CNF domain-narrowing fixpoint.

        Precondition: every literal in ``cids`` is already pre-reduced
        against ``narrowed``. Returns ``(singletons, detached,
        active_narrowed, residual)`` or ``None`` on contradiction.
        """
        dom: Dict[int, int] = dict(narrowed) if narrowed else {}
        current = cids
        cunits = self.cunits
        full_masks = self.full_masks
        while True:
            to_reduce: Dict[int, int] = {}
            for cid in current:
                u = cunits[cid]
                if u is None:
                    continue
                if not u:  # u == (): the empty clause
                    return None
                var, smask = u
                cur_dom = to_reduce.get(var)
                if cur_dom is None:
                    cur_dom = dom.get(var, full_masks[var])
                nd = cur_dom & smask
                if not nd:
                    return None
                to_reduce[var] = nd
            if not to_reduce:
                break
            for var, nd in to_reduce.items():
                dom[var] = nd
                current = self.reduce_set(current, var, nd)

        if not dom:
            return {}, [], (), current
        res_mask = 0
        cmasks = self.cmasks
        for cid in current:
            res_mask |= cmasks[cid]
        singletons: Dict[int, int] = {}
        detached: List[Tuple[int, int]] = []
        active: List[Tuple[int, int]] = []
        for var in sorted(dom):
            dmask = dom[var]
            if dmask & (dmask - 1) == 0:
                singletons[var] = dmask.bit_length() - 1
            elif (res_mask >> var) & 1:
                active.append((var, dmask))
            else:
                detached.append((var, dmask))
        return singletons, detached, tuple(active) if active else (), current

    def split(
        self, cids: FrozenSet[int]
    ) -> List[Tuple[FrozenSet[int], int]]:
        """Variable-connected components with their variable bitmasks.

        Pass 1 merges only masks (a few C-speed AND/OR ops per clause;
        the invariant that live masks stay pairwise disjoint makes the
        result order-independent). The overwhelmingly common single-
        component case returns the input set unchanged with no member
        bookkeeping at all; only genuine splits pay for a second pass
        assigning clauses to their (disjoint) group masks.
        """
        cmasks = self.cmasks
        # Greedy fast path: try to grow a single connected mask. When
        # every clause overlaps the accumulator (the overwhelmingly
        # common case), the set is one component and we are done in two
        # integer ops per clause. A clause disjoint from the accumulator
        # is inconclusive (a later clause may still bridge), so fall
        # through to the exact merge below.
        acc = 0
        connected = True
        for cid in cids:
            m = cmasks[cid]
            if not m:  # variable-less clause: needs the exact pass
                connected = False
                break
            if acc & m or not acc:
                acc |= m
            else:
                connected = False
                break
        if connected:
            return [(cids, acc)] if cids else []

        masks: List[int] = []
        zeros: List[int] = []  # variable-less clauses: singleton groups
        for cid in cids:
            m = cmasks[cid]
            if m == 0:
                zeros.append(cid)
                continue
            hit = -1
            for gi in range(len(masks)):
                gm = masks[gi]
                if gm & m:
                    if hit < 0:
                        hit = gi
                        masks[gi] = gm | m
                    else:  # clause bridges two groups: merge, tombstone
                        masks[hit] |= gm
                        masks[gi] = 0
            if hit < 0:
                masks.append(m)
        live = [gm for gm in masks if gm]
        if not zeros:
            if not live:
                return []
            if len(live) == 1:
                return [(cids, live[0])]
        members: List[set] = [set() for _ in live]
        for cid in cids:
            m = cmasks[cid]
            if m == 0:
                continue
            for gi, gm in enumerate(live):
                if gm & m:
                    members[gi].add(cid)
                    break
        out: List[Tuple[FrozenSet[int], int]] = [
            (frozenset(ms), gm) for ms, gm in zip(members, live) if ms
        ]
        out.extend((frozenset((cid,)), 0) for cid in zeros)
        return out

    def components(self, cids: FrozenSet[int]) -> List[FrozenSet[int]]:
        return [comp for comp, _ in self.split(cids)]

    def pick_var(self, cids: FrozenSet[int], mask: int = 0) -> int:
        if self.var_order is not None:
            present = mask
            if not present:
                cmasks = self.cmasks
                for cid in cids:
                    present |= cmasks[cid]
            for v in self.var_order:
                if present >> v & 1:
                    return v
        counts: Counter = Counter()
        for cid in cids:
            counts.update(self.cvars[cid])
        return min(counts, key=lambda v: (-counts[v], v))

    def solve(self, root: FrozenSet[int]) -> int:
        """Iterative (explicit-stack) version of the exhaustive search —
        no Python recursion, so circuit depth is unbounded by the
        interpreter's recursion limit.  Frames: ``visit`` runs
        BCP/decomposition for a ``(cids, narrowed)`` state; ``comp``
        branches a component on a variable over its allowed domain;
        ``finish_*`` combine memoized results (pushed below their
        dependencies, LIFO order resolves them)."""
        b = self.builder
        memo = self.memo
        full_masks = self.full_masks
        root_state: FDStateKey = (root, ())
        stack: List[Tuple] = [("visit", root_state)]
        while stack:
            if self.session is not None:
                self.session.check(len(b.kinds), self.cache_entries)
            frame = stack.pop()
            tag = frame[0]
            if tag == "visit":
                state: FDStateKey = frame[1]
                if state in memo:
                    if self.session is not None:
                        self.session.cache_hits += 1
                    continue
                cids, narrowed = state
                bcp_res = self.bcp(cids, narrowed)
                if bcp_res is None:
                    memo[state] = b.false()
                    continue
                singletons, detached, active_narrowed, residual = bcp_res
                comps = self.split(residual)
                if self.session is not None:
                    self.session.components += len(comps)
                comp_items: List[Tuple[FDStateKey, int]] = []
                for comp_cids, comp_mask in comps:
                    if active_narrowed:
                        comp_narrowed = tuple(
                            (v, dm)
                            for v, dm in active_narrowed
                            if (comp_mask >> v) & 1
                        )
                    else:
                        comp_narrowed = ()
                    comp_items.append(((comp_cids, comp_narrowed), comp_mask))
                stack.append(
                    (
                        "finish_set",
                        state,
                        singletons,
                        detached,
                        [ck for ck, _ in comp_items],
                    )
                )
                for comp_key, comp_mask in comp_items:
                    if comp_key not in memo:
                        stack.append(("comp", comp_key, comp_mask))
                    elif self.session is not None:
                        self.session.cache_hits += 1
            elif tag == "comp":
                comp_key = frame[1]
                if comp_key in memo:
                    if self.session is not None:
                        self.session.cache_hits += 1
                    continue
                comp_cids, comp_narrowed = comp_key
                var = self.pick_var(comp_cids, frame[2])
                if self.session is not None:
                    self.session.decisions += 1
                if not comp_narrowed:
                    dmask = full_masks[var]
                    rest_narrowed: FDNarrowed = ()
                else:
                    dmask = full_masks[var]
                    rest_list: List[Tuple[int, int]] = []
                    for u, dm in comp_narrowed:
                        if u == var:
                            dmask = dm
                        else:
                            rest_list.append((u, dm))
                    rest_narrowed = tuple(rest_list) if rest_list else ()
                branches: List[Tuple[int, FDStateKey]] = [
                    (
                        val,
                        (
                            self.reduce_set(comp_cids, var, 1 << val),
                            rest_narrowed,
                        ),
                    )
                    for val in _iter_bits(dmask)
                ]
                stack.append(("finish_comp", comp_key, var, branches))
                for _, sub_state in branches:
                    if sub_state not in memo:
                        stack.append(("visit", sub_state))
            elif tag == "finish_comp":
                _, comp_key, var, branches = frame
                if comp_key not in memo:
                    memo[comp_key] = b.or_(
                        [
                            b.and_([b.leaf(var, val), memo[sub_state]])
                            for val, sub_state in branches
                        ]
                    )
            else:  # finish_set
                _, state, singletons, detached, comp_keys = frame
                parts = [
                    b.leaf(var, val) for var, val in singletons.items()
                ]
                for var, dm in detached:
                    parts.append(self.domain_gadget(var, dm))
                parts.extend(memo[ck] for ck in comp_keys)
                memo[state] = b.and_(parts)
        return memo[root_state]


def compile_fd(
    cnf: FDCnf,
    var_order: Optional[Sequence[int]] = None,
    smooth: bool = False,
    heuristic: str = "dynamic",
    control: Optional[CompileControl] = None,
) -> FDCircuit:
    """Compile an FD-CNF using the selected branching heuristic.

    ``control`` supplies optional cooperative limits and progress reporting.
    See ``CONTRACTS.md`` for circuit properties and complexity scope.
    """
    session = control._start() if control is not None else None
    return _compile_fd(cnf, var_order, smooth, heuristic, session)


def _compile_fd(
    cnf: FDCnf,
    var_order: Optional[Sequence[int]],
    smooth: bool,
    heuristic: str,
    session: Optional[_CompileSession],
) -> FDCircuit:
    if var_order is None and heuristic not in ("dynamic", "minfill", "dtree"):
        raise ValueError(f"unknown heuristic {heuristic!r}")
    spec = cnf.spec
    if session is not None:
        session.phase = "compile"
        session.check(0, 0, force=True)

    norm_clauses: List[FDClause] = []
    unsat = False
    for raw in cnf.clauses:
        norm = _normalize_clause(spec, raw)
        if norm is None:
            continue
        if norm == ():
            unsat = True
            break
        norm_clauses.append(norm)

    if unsat:
        b = FDBuilder(spec)
        circuit = b.finish(b.false())
        if session is not None:
            session.check(len(circuit), 0)
            session.finish(len(circuit), 0)
        return circuit

    norm_cnf = FDCnf(spec)
    norm_cnf.clauses = norm_clauses
    if var_order is None and heuristic == "minfill":
        var_order = minfill_order(norm_cnf)
    elif var_order is None and heuristic == "dtree":
        var_order = dtree_order(norm_cnf)

    comp = _FDCompiler(norm_cnf, var_order, session=session)
    root_clauses = frozenset(comp.intern(c) for c in norm_clauses)
    if session is not None:
        session.check(0, comp.cache_entries)
    root = comp.solve(root_clauses)
    circuit = comp.builder.finish(root)
    if smooth:
        circuit = circuit.smooth()
    if session is not None:
        session.check(len(circuit), comp.cache_entries)
        session.finish(len(circuit), comp.cache_entries)
    return circuit


# ----------------------------------------------------------------------
# Queries (weights are vectors indexed by mvlit, length spec.total)
# ----------------------------------------------------------------------
def _require_smooth_ddnnf(circuit: FDCircuit) -> None:
    cached = getattr(circuit, "_smooth_ddnnf_ok", None)
    if cached is None:
        if circuit.kinds[circuit.root] == FALSE:
            cached = True
        else:
            cached = (
                circuit.is_smooth()
                and circuit.is_deterministic()
                and circuit.mentioned_vars()
                == frozenset(range(circuit.spec.num_vars))
            )
        circuit._smooth_ddnnf_ok = cached  # type: ignore[attr-defined]
    if not cached:
        raise ValueError(
            "circuit is not a smooth FD d-DNNF; compile with smooth=True"
        )


def is_satisfiable(circuit: FDCircuit) -> bool:
    vals = _forward(
        circuit, lambda ml: True, lambda a, b: a or b,
        lambda a, b: a and b, False, True,
    )
    return vals[circuit.root]


def model_count(
    circuit: FDCircuit,
    evidence: Optional[Mapping[int, Union[int, Iterable[int]]]] = None,
) -> int:
    """Return the exact integer model count for a smooth FD d-DNNF.

    When ``evidence`` maps ``var`` to a single domain index or an iterable
    of allowed domain indices, counts only consistent models in
    arbitrary-precision ``int`` arithmetic without rebuilding the circuit.
    """
    _require_smooth_ddnnf(circuit)
    if evidence is not None:
        if not isinstance(evidence, Mapping):
            raise ValueError(
                "evidence must be a mapping of {var: value_or_values}"
            )
        spec = circuit.spec
        allowed = [1] * spec.total
        for var, raw in evidence.items():
            if (
                not isinstance(var, int)
                or isinstance(var, bool)
                or not 0 <= var < spec.num_vars
            ):
                raise ValueError(
                    f"evidence variable {var!r} out of range for FDSpec"
                )
            size = spec.sizes[var]
            if isinstance(raw, int) and not isinstance(raw, bool):
                if not 0 <= raw < size:
                    raise ValueError(
                        f"value {raw} out of domain for var {var}"
                    )
                keep = {raw}
            elif isinstance(raw, Iterable) and not isinstance(
                raw, (str, bytes)
            ):
                keep = set()
                for val in raw:
                    if not isinstance(val, int) or isinstance(val, bool):
                        raise ValueError(
                            f"evidence value {val!r} for var {var} must be an int"
                        )
                    if not 0 <= val < size:
                        raise ValueError(
                            f"value {val} out of domain for var {var}"
                        )
                    keep.add(val)
            else:
                raise ValueError(
                    f"evidence for var {var} must be an int or iterable of ints"
                )
            base = spec.offsets[var]
            for val in range(size):
                if val not in keep:
                    allowed[base + val] = 0
        if evidence:
            vals = _forward(
                circuit,
                lambda ml: allowed[ml],
                lambda a, b: a + b,
                lambda a, b: a * b,
                0,
                1,
            )
            return vals[circuit.root]
    vals = _forward(
        circuit, lambda ml: 1, lambda a, b: a + b,
        lambda a, b: a * b, 0, 1,
    )
    return vals[circuit.root]


def wmc(circuit: FDCircuit, weights: Sequence[float]) -> float:
    _require_smooth_ddnnf(circuit)
    vals = _forward(
        circuit, lambda ml: weights[ml], lambda a, b: a + b,
        lambda a, b: a * b, 0.0, 1.0,
    )
    return vals[circuit.root]


def log_values(circuit: FDCircuit, log_weights: Sequence[float]) -> List[float]:
    _require_smooth_ddnnf(circuit)

    def lse(a: float, b: float) -> float:
        if a == -math.inf:
            return b
        if b == -math.inf:
            return a
        m = max(a, b)
        return m + math.log(math.exp(a - m) + math.exp(b - m))

    return _forward(
        circuit, lambda ml: log_weights[ml], lse,
        lambda a, b: a + b, -math.inf, 0.0,
    )


def log_wmc(circuit: FDCircuit, log_weights: Sequence[float]) -> float:
    return log_values(circuit, log_weights)[circuit.root]


def mpe(
    circuit: FDCircuit, costs: Sequence[float]
) -> Tuple[float, Optional[Dict[int, int]]]:
    """Min-cost model under additive per-(var,value) costs; returns
    ``(cost, {var: value})`` or ``(inf, None)``."""
    vals = _forward(
        circuit, lambda ml: costs[ml], min, lambda a, b: a + b,
        math.inf, 0.0,
    )
    best = vals[circuit.root]
    if best == math.inf:
        return math.inf, None
    assignment: Dict[int, int] = {}
    stack = [circuit.root]
    while stack:
        i = stack.pop()
        kind = circuit.kinds[i]
        if kind == LIT:
            var, val = circuit.spec.decode(circuit.lits[i])
            assignment[var] = val
        elif kind == AND:
            stack.extend(circuit.children[i])
        elif kind == OR:
            stack.append(min(circuit.children[i], key=lambda c: vals[c]))
    return best, assignment


def sample(
    circuit: FDCircuit, log_weights: Sequence[float], rng
) -> Optional[Dict[int, int]]:
    """Sample one weighted model, or return ``None`` for zero total mass."""
    circuit = _ensure_smooth(circuit)
    vals = log_values(circuit, log_weights)
    if vals[circuit.root] == -math.inf:
        return None
    assignment: Dict[int, int] = {}
    stack = [circuit.root]
    while stack:
        i = stack.pop()
        kind = circuit.kinds[i]
        if kind == LIT:
            var, val = circuit.spec.decode(circuit.lits[i])
            assignment[var] = val
        elif kind == AND:
            stack.extend(circuit.children[i])
        elif kind == OR:
            total = vals[i]
            u = rng.random()
            acc = 0.0
            chosen = circuit.children[i][-1]
            for c in circuit.children[i]:
                if vals[c] == -math.inf:
                    continue
                acc += math.exp(vals[c] - total)
                if u <= acc:
                    chosen = c
                    break
            stack.append(chosen)
    return assignment


def dtree_order(cnf: FDCnf, seed: int = 0, restarts: int = 2) -> List[int]:
    """Return an experimental hypergraph-bisection branching order.

    ``seed`` and ``restarts`` control the heuristic search. See
    ``docs/FUTURE_WORK.md`` for benchmark notes.
    """
    import random as _random

    spec = cnf.spec
    clause_vars = [
        frozenset(var for var, _ in c) for c in cnf.clauses if c
    ]
    w = [math.log(max(s, 2)) for s in spec.sizes]
    rng = _random.Random(seed)
    placed: set = set()
    order: List[int] = []

    def place(vs) -> None:
        for v in sorted(vs):
            if v not in placed:
                placed.add(v)
                order.append(v)

    def bisect(idxs: List[int]):
        n = len(idxs)
        lo, hi = n // 3, n - n // 3
        best = None

        def bfs_seed() -> Dict[int, int]:
            # Connectivity-aware initial split: BFS over the clause
            # adjacency (shared variables) from a random clause, cut at
            # the median — far better than random on spatial structure.
            var_to: Dict[int, List[int]] = {}
            for i in idxs:
                for v in clause_vars[i]:
                    var_to.setdefault(v, []).append(i)
            def bfs(start):
                seen = {start}
                frontier = [start]
                out = [start]
                while frontier:
                    nxt = []
                    for i in frontier:
                        for v in clause_vars[i]:
                            for j in var_to[v]:
                                if j not in seen:
                                    seen.add(j)
                                    nxt.append(j)
                                    out.append(j)
                    frontier = nxt
                for i in idxs:  # disconnected leftovers
                    if i not in seen:
                        out.append(i)
                return out

            # Two complementary seeds: a ball around a random start
            # (good on 2-D/spatial structure) and a diameter-aligned
            # order via double-BFS (good on chains).  Neither dominates;
            # both enter the restart pool.
            ball = bfs(idxs[rng.randrange(n)])
            diam = bfs(ball[-1])
            half = n // 2
            return [
                {i: (0 if k < half else 1) for k, i in enumerate(o)}
                for o in (ball, diam)
            ]

        seeds = bfs_seed() + [
            {i: rng.randint(0, 1) for i in idxs}
            for _ in range(max(restarts - 1, 0))
        ]
        for side in seeds:
            counts: Dict[int, List[int]] = {}
            n_left = 0
            for i in idxs:
                if side[i] == 0:
                    n_left += 1
                for v in clause_vars[i]:
                    c = counts.setdefault(v, [0, 0])
                    c[side[i]] += 1

            def delta(i: int) -> float:
                s, o = side[i], 1 - side[i]
                d = 0.0
                for v in clause_vars[i]:
                    c = counts[v]
                    if c[s] == 1 and c[o] > 0:
                        d -= w[v]  # leaves the cut
                    elif c[o] == 0 and c[s] > 1:
                        d += w[v]  # enters the cut
                return d

            def apply(i: int) -> None:
                nonlocal n_left
                s = side[i]
                for v in clause_vars[i]:
                    counts[v][s] -= 1
                    counts[v][1 - s] += 1
                side[i] ^= 1
                n_left += 1 if side[i] == 0 else -1

            for _pass in range(2):
                locked: set = set()
                while True:
                    move, move_delta = None, None
                    for i in idxs:
                        if i in locked:
                            continue
                        nl = n_left - 1 if side[i] == 0 else n_left + 1
                        if not lo <= nl <= hi:
                            continue
                        d = delta(i)
                        if move_delta is None or d < move_delta:
                            move, move_delta = i, d
                    if move is None or move_delta >= 0:
                        break
                    apply(move)
                    locked.add(move)
            score = sum(
                w[v] for v, c in counts.items() if c[0] > 0 and c[1] > 0
            )
            if best is None or score < best[0]:
                best = (score, dict(side))
        side = best[1]
        left = [i for i in idxs if side[i] == 0]
        right = [i for i in idxs if side[i] == 1]
        return left, right

    def rec(idxs: List[int]) -> None:
        if len(idxs) <= 2:
            for i in idxs:
                place(clause_vars[i])
            return
        left, right = bisect(idxs)
        if not left or not right:  # degenerate split: flatten
            for i in idxs:
                place(clause_vars[i])
            return
        lvars = set().union(*(clause_vars[i] for i in left))
        rvars = set().union(*(clause_vars[i] for i in right))
        place(sorted(lvars & rvars))
        rec(left)
        rec(right)

    rec(list(range(len(clause_vars))))
    # Match minfill_order's public contract: return a full permutation.
    # Unmentioned variables are operationally irrelevant to the dtree, so
    # appending them preserves the branching behavior while making the
    # result safe for callers that treat an order as total.
    place(range(spec.num_vars))
    return order


def minfill_order(cnf: FDCnf) -> List[int]:
    """Min-fill elimination order over the FD primal graph, reversed for
    branch-first-on-central-variables (see the boolean
    :func:`modenexus.compiler.minfill_order`)."""
    adj: Dict[int, set] = {v: set() for v in range(cnf.spec.num_vars)}
    for clause in cnf.clauses:
        cvars = [var for var, _ in clause]
        for i in range(len(cvars)):
            for j in range(i + 1, len(cvars)):
                adj[cvars[i]].add(cvars[j])
                adj[cvars[j]].add(cvars[i])
    remaining = set(adj)
    elim: List[int] = []

    def fill_cost(v: int) -> int:
        nbrs = list(adj[v])
        return sum(
            1
            for i in range(len(nbrs))
            for j in range(i + 1, len(nbrs))
            if nbrs[j] not in adj[nbrs[i]]
        )

    while remaining:
        v = min(remaining, key=lambda u: (fill_cost(u), len(adj[u]), u))
        nbrs = list(adj[v])
        for i in range(len(nbrs)):
            for j in range(i + 1, len(nbrs)):
                adj[nbrs[i]].add(nbrs[j])
                adj[nbrs[j]].add(nbrs[i])
        for u in nbrs:
            adj[u].discard(v)
        del adj[v]
        remaining.remove(v)
        elim.append(v)
    return list(reversed(elim))


# ----------------------------------------------------------------------
# Ordered enumeration and marginal MAP
# ----------------------------------------------------------------------
def _ensure_smooth(circuit: FDCircuit) -> FDCircuit:
    if not circuit.is_smooth() or (
        circuit.kinds[circuit.root] != FALSE
        and circuit.mentioned_vars() != frozenset(range(circuit.spec.num_vars))
    ):
        return circuit.smooth()
    return circuit


def enumerate_models(
    circuit: FDCircuit, costs: Sequence[float], k: Optional[int] = None
) -> Iterator[Tuple[float, Dict[int, int]]]:
    """Yield models as ``(cost, {var: value})`` in nondecreasing additive
    cost, best first — infinite-cost (evidence-contradicting) models are
    suppressed."""
    circuit = _ensure_smooth(circuit)
    streams: List[Optional[_NodeStream]] = [None] * len(circuit)
    for i, kind in enumerate(circuit.kinds):
        if kind == FALSE:
            streams[i] = _NodeStream(FALSE, (), None)
        elif kind == TRUE:
            streams[i] = _NodeStream(TRUE, (), (0.0, ()))
        elif kind == LIT:
            cost = costs[circuit.lits[i]]
            first = None if cost == math.inf else (cost, (circuit.lits[i],))
            streams[i] = _NodeStream(LIT, (), first)
        else:
            streams[i] = _NodeStream(
                kind, [streams[c] for c in circuit.children[i]], None
            )
    yield from _drain(circuit, streams, k)


def enumerate_map(
    circuit: FDCircuit,
    log_weights: Sequence[float],
    map_vars,
    k: Optional[int] = None,
) -> Iterator[Tuple[float, Dict[int, int]]]:
    """Ranked marginal MAP over ``map_vars`` (see the boolean
    :func:`modenexus.kbest.enumerate_map`; identical semantics with ``(var,
    value)`` assignments).  Requires map variables decided above all
    others — compile with ``var_order=list(map_vars)``."""
    map_vars = frozenset(map_vars)
    circuit = _ensure_smooth(circuit)
    vals = log_values(circuit, log_weights)
    var_sets = circuit.var_sets()
    asserted = circuit.asserted_values()
    has_map = [bool(var_sets[i] & map_vars) for i in range(len(circuit))]

    for i, kind in enumerate(circuit.kinds):
        if kind != OR or not has_map[i]:
            continue
        candidates = map_vars & {v for v, _ in asserted[circuit.children[i][0]]}
        for c in circuit.children[i][1:]:
            candidates = candidates & {v for v, _ in asserted[c]}
            if not candidates:
                break
        if not candidates:
            raise ValueError(
                "circuit is not constrained for marginal MAP over these "
                "variables; compile with var_order listing them first"
            )

    streams: List[Optional[_NodeStream]] = [None] * len(circuit)
    for i, kind in enumerate(circuit.kinds):
        if not has_map[i]:
            cost = -vals[i]
            first = None if cost == math.inf else (cost, ())
            streams[i] = _NodeStream(LIT, (), first)
        elif kind == LIT:
            cost = -log_weights[circuit.lits[i]]
            first = None if cost == math.inf else (cost, (circuit.lits[i],))
            streams[i] = _NodeStream(LIT, (), first)
        else:
            streams[i] = _NodeStream(
                kind, [streams[c] for c in circuit.children[i]], None
            )
    yield from _drain(circuit, streams, k)


# ----------------------------------------------------------------------
# Formula atoms and Tseitin encoding over FD literals
# ----------------------------------------------------------------------
from .formula import And, Formula, Not, Or  # noqa: E402


class FDAtom(Formula):
    """The atom ``value(var) in values`` — e.g. ``shutters=open`` or a
    threshold set like ``level in {low, medium}``."""

    def __init__(self, var: int, values: FrozenSet[int], name: str = ""):
        self.var = var
        self.values = frozenset(values)
        self.name = name

    def __repr__(self) -> str:  # pragma: no cover
        return self.name or f"v{self.var}in{sorted(self.values)}"


def encode(
    formulas: Iterable[Formula],
    cnf: FDCnf,
    *,
    _session: Optional[_CompileSession] = None,
) -> None:
    """Tseitin-encode formulas into ``cnf`` in place."""
    spec = cnf.spec
    cache: Dict[Tuple, FDLit] = {}
    # Keep each visited object alive as well as its literal. A shared child
    # in a folded XOR should be encoded once, before structural hash-consing.
    encoded: Dict[int, Tuple[Formula, FDLit]] = {}

    def neg(lit: FDLit) -> FDLit:
        var, vs = lit
        return (var, spec.full(var) - vs)

    def enc(f: Formula) -> FDLit:
        if _session is not None:
            _session.check(0, 0)
        key = id(f)
        if key not in encoded:
            encoded[key] = (f, encode_node(f))
        return encoded[key][1]

    def encode_node(f: Formula) -> FDLit:
        if isinstance(f, FDAtom):
            return (f.var, f.values)
        if isinstance(f, Not):
            return neg(enc(f.child))
        if isinstance(f, (And, Or)):
            child_lits = tuple(
                sorted(
                    (enc(c) for c in f.children),
                    key=lambda l: (l[0], tuple(sorted(l[1]))),
                )
            )
            key = (type(f).__name__, child_lits)
            if key in cache:
                return cache[key]
            aux_var = spec.add_var(2)
            aux: FDLit = (aux_var, frozenset((1,)))
            if isinstance(f, And):
                for cl in child_lits:
                    cnf.add_clause((neg(aux), cl))
                cnf.add_clause((aux,) + tuple(neg(cl) for cl in child_lits))
            else:
                cnf.add_clause((neg(aux),) + child_lits)
                for cl in child_lits:
                    cnf.add_clause((aux, neg(cl)))
            cache[key] = aux
            return aux
        raise TypeError(f"unknown formula node: {f!r}")

    def literal_clause(f: Formula) -> Optional[List[FDLit]]:
        def lit_of(g: Formula) -> Optional[FDLit]:
            if isinstance(g, FDAtom):
                return (g.var, g.values)
            if isinstance(g, Not) and isinstance(g.child, FDAtom):
                return neg((g.child.var, g.child.values))
            return None

        if isinstance(f, (FDAtom, Not)):
            l = lit_of(f)
            return [l] if l is not None else None
        if isinstance(f, Or):
            out = []
            for c in f.children:
                if _session is not None:
                    _session.check(0, 0)
                l = lit_of(c)
                if l is None:
                    return None
                out.append(l)
            return out
        return None

    def top(f: Formula) -> None:
        if _session is not None:
            _session.check(0, 0)
        if isinstance(f, And):
            for c in f.children:
                top(c)
            return
        clause = literal_clause(f)
        if clause is not None:
            cnf.add_clause(clause)
        else:
            cnf.add_clause((enc(f),))

    for f in formulas:
        top(f)


def _drain(
    circuit: FDCircuit, streams, k: Optional[int]
) -> Iterator[Tuple[float, Dict[int, int]]]:
    root = streams[circuit.root]
    emitted = 0
    seen: set = set()
    i = 0
    while k is None or emitted < k:
        d = root.get(i)
        i += 1
        if d is None:
            return
        cost, lits = d
        if cost == math.inf:
            return
        if lits in seen:
            continue
        seen.add(lits)
        yield cost, dict(circuit.spec.decode(ml) for ml in lits)
        emitted += 1
