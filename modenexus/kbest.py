"""Lazy cost-ordered enumeration over compiled circuits.

See ``CONTRACTS.md`` for structural requirements and marginal-MAP scope.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .circuit import AND, FALSE, LIT, OR, TRUE, Circuit, lit_index

Derivation = Tuple[float, Tuple[int, ...]]  # (cost, sorted literal tuple)


@dataclass(frozen=True, slots=True)
class _RankedItem:
    cost: float
    literals: Tuple[int, ...] = ()
    children: Tuple[_RankedItem, ...] = ()


class _NodeStream:
    """Ranked derivation stream for one circuit node, materialized on demand.

    ``get(i)`` returns the i-th cheapest derivation or None if fewer exist.
    """

    __slots__ = (
        "items", "_heap", "_seen", "_kind", "_children", "_counter",
        "_initialized", "_pending",
    )

    def __init__(self, kind: int, children: Sequence["_NodeStream"],
                 first: Optional[Derivation]):
        self.items: List[_RankedItem] = []
        self._kind = kind
        self._children = list(children)
        self._heap: List = []
        self._seen: set = set()
        self._counter = 0
        self._initialized = kind in (LIT, TRUE, FALSE)
        self._pending: Optional[Tuple[int, ...]] = None
        if first is not None:
            self.items.append(_RankedItem(*first))

    def _push(self, item: _RankedItem, state: Tuple[int, ...]) -> None:
        heapq.heappush(self._heap, (item.cost, self._counter, state, item))
        self._counter += 1

    def _offer_branch(
        self, child_index: int, rank: int
    ) -> Iterator[Tuple[_NodeStream, int]]:
        child = self._children[child_index]
        if rank >= len(child.items):
            yield child, rank
        if rank < len(child.items):
            self._push(child.items[rank], (child_index, rank))

    def _offer_product(
        self, vec: Tuple[int, ...]
    ) -> Iterator[Tuple[_NodeStream, int]]:
        if vec in self._seen:
            return
        self._seen.add(vec)
        cost = 0.0
        children = []
        for child, idx in zip(self._children, vec):
            if idx >= len(child.items):
                yield child, idx
            if idx >= len(child.items):
                return
            item = child.items[idx]
            cost += item.cost
            children.append(item)
        self._push(_RankedItem(cost, children=tuple(children)), vec)

    def _fill(self, rank: int) -> Iterator[Tuple[_NodeStream, int]]:
        """Yield child requests for the explicit work stack to service."""
        if not self._initialized:
            if self._kind == OR:
                for child_index in range(len(self._children)):
                    yield from self._offer_branch(child_index, 0)
            else:  # AND
                yield from self._offer_product((0,) * len(self._children))
            self._initialized = True

        while len(self.items) <= rank:
            # Expand successors only when another item is requested.
            pending = self._pending
            if pending is not None:
                if self._kind == OR:
                    child_index, child_rank = pending
                    yield from self._offer_branch(child_index, child_rank + 1)
                else:  # AND
                    for pos, child_rank in enumerate(pending):
                        successor = (
                            pending[:pos] + (child_rank + 1,) + pending[pos + 1:]
                        )
                        yield from self._offer_product(successor)
                self._pending = None
            if not self._heap:
                return
            _, _, self._pending, item = heapq.heappop(self._heap)
            self.items.append(item)

    def get(self, i: int) -> Optional[Derivation]:
        if i >= len(self.items):
            work = [self._fill(i)]
            while work:
                request = next(work[-1], None)
                if request is None:
                    work.pop()
                else:
                    child, rank = request
                    work.append(child._fill(rank))
        if i >= len(self.items):
            return None

        item = self.items[i]
        literals = []
        stack = [item]
        while stack:
            node = stack.pop()
            literals.extend(node.literals)
            stack.extend(reversed(node.children))
        return item.cost, tuple(sorted(literals, key=abs))


def enumerate_map(
    circuit: Circuit,
    log_weights: Sequence[float],
    map_vars,
    k: Optional[int] = None,
) -> Iterator[Tuple[float, Dict[int, bool]]]:
    """Yield marginal-MAP assignments as ``(neg_log_mass, assignment)``.

    ``map_vars`` must have been placed first in the compilation order. A
    structurally incompatible circuit raises :class:`ValueError`.
    """
    from .eval import log_values

    map_vars = frozenset(map_vars)
    if not circuit.is_smooth() or (
        circuit.kinds[circuit.root] != FALSE
        and circuit.mentioned_vars()
        != frozenset(range(1, circuit.num_vars + 1))
    ):
        circuit = circuit.smooth()

    vals = log_values(circuit, log_weights)
    var_sets = circuit.var_sets()
    asserted = circuit.asserted_literals()
    has_map = [bool(var_sets[i] & map_vars) for i in range(len(circuit))]

    # Verify the constrained structure: every OR mentioning a map variable
    # must be a decision on one, i.e. each child asserts a literal of some
    # common map variable.
    for i, kind in enumerate(circuit.kinds):
        if kind != OR or not has_map[i]:
            continue
        candidates = map_vars & {abs(l) for l in asserted[circuit.children[i][0]]}
        for c in circuit.children[i][1:]:
            candidates = candidates & {abs(l) for l in asserted[c]}
            if not candidates:
                break
        if not candidates:
            raise ValueError(
                "circuit is not constrained for marginal MAP over these "
                "variables; compile with var_order listing the MAP "
                "variables first"
            )

    streams: List[Optional[_NodeStream]] = [None] * len(circuit)
    for i, kind in enumerate(circuit.kinds):
        if not has_map[i]:
            # Terminal: entire subtree is summed out.
            cost = -vals[i]
            first = None if cost == math.inf else (cost, ())
            streams[i] = _NodeStream(LIT, (), first)
        elif kind == LIT:
            lit = circuit.lits[i]
            cost = -log_weights[lit_index(lit)]
            first = None if cost == math.inf else (cost, (lit,))
            streams[i] = _NodeStream(LIT, (), first)
        else:  # AND / OR in the upper (map) region
            streams[i] = _NodeStream(
                kind, [streams[c] for c in circuit.children[i]], None
            )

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
        yield cost, {abs(l): l > 0 for l in lits}
        emitted += 1


def enumerate_models(
    circuit: Circuit,
    costs: Sequence[float],
    k: Optional[int] = None,
    dedup: bool = True,
) -> Iterator[Tuple[float, Dict[int, bool]]]:
    """Yield up to ``k`` models as ``(cost, {var: bool})`` in nondecreasing
    cost order (all models when ``k`` is None).

    ``costs`` is a per-literal additive cost vector (index via
    :func:`modenexus.circuit.lit_index`); use neg-log probabilities to get
    most-probable-first enumeration.  Models with infinite cost (e.g. those
    contradicting evidence applied via
    :func:`modenexus.eval.condition_weights`) are suppressed.

    The circuit is smoothed automatically if needed so every yielded model
    assigns every variable.
    """
    if not circuit.is_smooth() or (
        circuit.kinds[circuit.root] != FALSE
        and circuit.mentioned_vars()
        != frozenset(range(1, circuit.num_vars + 1))
    ):
        circuit = circuit.smooth()

    streams: List[Optional[_NodeStream]] = [None] * len(circuit)
    for i, kind in enumerate(circuit.kinds):
        if kind == FALSE:
            streams[i] = _NodeStream(FALSE, (), None)
        elif kind == TRUE:
            streams[i] = _NodeStream(TRUE, (), (0.0, ()))
        elif kind == LIT:
            lit = circuit.lits[i]
            cost = costs[lit_index(lit)]
            first = None if cost == math.inf else (cost, (lit,))
            streams[i] = _NodeStream(LIT, (), first)
        else:
            streams[i] = _NodeStream(
                kind, [streams[c] for c in circuit.children[i]], None
            )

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
        if dedup:
            if lits in seen:
                continue
            seen.add(lits)
        yield cost, {abs(l): l > 0 for l in lits}
        emitted += 1
