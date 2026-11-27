"""Model declaration, compilation, diagnosis, and learning APIs.

Models combine finite-domain modes, observables, priors, and logical
constraints. Query semantics and exactness scope are in ``CONTRACTS.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

from . import fd
from .compile_control import CompileControl
from .fd import FDAtom, FDCircuit, FDCnf
from .formula import Formula, Not, iff
from .invariants import (
    ModeNexusInvariantError,
    check_distribution,
    check_interval,
    check_nondecreasing,
)

EvidenceValue = Union[bool, str, int, float]


def _validate_probability(owner: str, parameter: str, value: float) -> float:
    """Return a finite probability or raise a modeling-level error."""
    try:
        probability = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{owner} {parameter} must be a probability in [0, 1]; "
            f"got {value!r}"
        ) from None
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(
            f"{owner} {parameter} must be a finite probability in [0, 1]; "
            f"got {value!r}"
        )
    return probability


def _categorical_values(name: str, values: Sequence, kind: str) -> Tuple:
    values = tuple(values)
    if not values:
        raise ValueError(f"{kind} {name!r} needs at least 1 value; got {values!r}")
    try:
        if len(set(values)) == len(values):
            return values
    except TypeError:
        # Formula-only finite variables can have unhashable labels.
        pass
    for index, value in enumerate(values):
        # Match the equality semantics of FiniteVar._index, including labels
        # such as True and 1 that compare equal despite different types.
        if values.index(value) != index:
            raise ValueError(f"{kind} {name!r} has duplicate value {value!r}")
    return values


def _normalize_categorical_weights(
    name: str, values: Sequence, priors: Sequence[float]
) -> List[float]:
    """Validate non-negative relative weights and normalize them to one."""
    raw = list(priors)
    if len(raw) != len(values):
        raise ValueError(
            f"{name!r} priors length must match its {len(values)} values; "
            f"got {raw!r}"
        )
    numeric: List[float] = []
    for weight in raw:
        try:
            number = float(weight)
        except (TypeError, ValueError):
            raise ValueError(
                f"{name!r} priors must be finite non-negative relative "
                f"weights with a positive total; got {raw!r}"
            ) from None
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(
                f"{name!r} priors must be finite non-negative relative "
                f"weights with a positive total; got {raw!r}"
            )
        numeric.append(number)
    total = sum(numeric)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(
            f"{name!r} priors must have a positive finite total; got {raw!r}"
        )
    return [weight / total for weight in numeric]


class FiniteVar:
    """A named finite-domain variable; ``var == value`` yields an atom."""

    def __init__(self, name: str, values: Sequence, fd_var: int):
        self.name = name
        self.values = _categorical_values(name, values, "variable")
        self.fd_var = fd_var

    def _index(self, value) -> int:
        try:
            return self.values.index(value)
        except ValueError:
            raise KeyError(f"{self.name} has no value {value!r}") from None

    def __eq__(self, value) -> Formula:  # type: ignore[override]
        return FDAtom(
            self.fd_var, frozenset((self._index(value),)),
            f"{self.name}={value}",
        )

    def __ne__(self, value) -> Formula:  # type: ignore[override]
        idx = self._index(value)
        rest = frozenset(range(len(self.values))) - {idx}
        return FDAtom(self.fd_var, rest, f"{self.name}!={value}")

    def in_(self, values) -> Formula:
        """Atom: this variable's value is one of ``values``."""
        idxs = frozenset(self._index(v) for v in values)
        return FDAtom(self.fd_var, idxs, f"{self.name}in{list(values)}")

    def __hash__(self):
        return hash((self.name, self.fd_var))


class QuantizedVar(FiniteVar):
    """A continuous quantity quantized into bounded intervals.

    ``boundaries = [b0, b1, ..., bn]`` defines n buckets ``[b_i, b_{i+1})``;
    threshold atoms (:meth:`below`, :meth:`at_least`, :meth:`between`) are
    single set-literals over bucket indices, and numeric evidence is
    bucketed automatically.
    """

    def __init__(self, name: str, boundaries: Sequence[float], fd_var: int):
        bs = list(boundaries)
        if len(bs) < 3 or any(a >= b for a, b in zip(bs, bs[1:])):
            raise ValueError(
                "boundaries must be strictly increasing with >= 2 buckets"
            )
        labels = [f"[{a},{b})" for a, b in zip(bs, bs[1:])]
        super().__init__(name, labels, fd_var)
        self.boundaries = bs

    def _boundary_index(self, x: float) -> int:
        try:
            return self.boundaries.index(x)
        except ValueError:
            raise ValueError(
                f"{x} is not a quantization boundary of {self.name}; "
                f"boundaries are {self.boundaries}"
            ) from None

    def below(self, x: float) -> Formula:
        """Atom: value < x (x must be a boundary)."""
        j = self._boundary_index(x)
        return FDAtom(self.fd_var, frozenset(range(j)), f"{self.name}<{x}")

    def at_least(self, x: float) -> Formula:
        j = self._boundary_index(x)
        return FDAtom(
            self.fd_var,
            frozenset(range(j, len(self.values))),
            f"{self.name}>={x}",
        )

    def between(self, lo: float, hi: float) -> Formula:
        """Atom: lo <= value < hi (both boundaries)."""
        i, j = self._boundary_index(lo), self._boundary_index(hi)
        return FDAtom(
            self.fd_var, frozenset(range(i, j)), f"{lo}<={self.name}<{hi}"
        )

    def bucket_of(self, x: float) -> int:
        for i in range(len(self.boundaries) - 1):
            if self.boundaries[i] <= x < self.boundaries[i + 1]:
                return i
        raise ValueError(
            f"{x} outside the quantized range "
            f"[{self.boundaries[0]}, {self.boundaries[-1]}) of {self.name}"
        )


@dataclass
class Diagnosis:
    """One ranked explanation."""

    modes: Dict[str, str]
    state: Dict[str, EvidenceValue]
    cost: float  # neg-log (unnormalized) mass
    posterior: float  # normalized P(. | evidence)

    def __repr__(self) -> str:  # pragma: no cover
        modes = ", ".join(f"{k}={v}" for k, v in sorted(self.modes.items()))
        return f"Diagnosis({modes}; p={self.posterior:.4g})"


class SystemModel:
    """Declarative system description over native finite domains."""

    def __init__(self) -> None:
        self.cnf = FDCnf()
        self._constraints: List[Formula] = []
        self.vars: Dict[str, FiniteVar] = {}
        # mvlit -> weight (only non-default entries stored)
        self._prior_weights: Dict[int, float] = {}
        self._mode_vars: List[str] = []
        self._prev_map: Dict[str, str] = {}  # mode name -> prev-var name

    def _register(self, var: FiniteVar) -> FiniteVar:
        if var.name in self.vars:
            raise ValueError(f"duplicate variable {var.name!r}")
        self.vars[var.name] = var
        return var

    # -- variable declaration ------------------------------------------
    def bool(self, name: str, prior: Optional[float] = None) -> Formula:
        """Declare a boolean variable; returns the atom "name is true".
        ``prior`` (if given) is ``P(true)``; omitted means uninformative
        weight 1 per polarity."""
        fd_var = self.cnf.spec.add_var(2)
        v = self._register(FiniteVar(name, (False, True), fd_var))
        if prior is not None:
            prior = _validate_probability(name, "prior", prior)
            self._prior_weights[self.cnf.spec.mvlit(fd_var, 0)] = 1.0 - prior
            self._prior_weights[self.cnf.spec.mvlit(fd_var, 1)] = prior
        return v == True  # noqa: E712

    def finite(
        self,
        name: str,
        values: Sequence,
        priors: Optional[Sequence[float]] = None,
        mode: bool = False,
    ) -> FiniteVar:
        """Declare a finite-domain variable and optional relative priors.

        ``mode=True`` includes the variable in reported diagnoses. Supplying
        ``priors`` also marks it as a mode.
        """
        v = FiniteVar(name, values, self.cnf.spec.num_vars)
        normalized = (
            _normalize_categorical_weights(name, v.values, priors)
            if priors is not None
            else None
        )
        self._register(v)
        fd_var = self.cnf.spec.add_var(len(v.values))
        if normalized is not None:
            for i, p in enumerate(normalized):
                self._prior_weights[self.cnf.spec.mvlit(fd_var, i)] = p
        if mode or priors is not None:
            self._mode_vars.append(name)
        return v

    def mode(
        self, name: str, values: Sequence, priors: Sequence[float]
    ) -> FiniteVar:
        """Shorthand for a component mode variable with priors."""
        return self.finite(name, values, priors=priors, mode=True)

    def quantized(
        self,
        name: str,
        boundaries: Sequence[float],
        priors: Optional[Sequence[float]] = None,
        mode: bool = False,
    ) -> QuantizedVar:
        """Declare a continuous quantity quantized into the bounded
        intervals ``[b0,b1), [b1,b2), ...``.  Threshold atoms:
        ``v.below(x)``, ``v.at_least(x)``, ``v.between(lo, hi)`` (x at
        boundaries).  Evidence may be given as a raw number and is
        bucketed automatically."""
        fd_var = self.cnf.spec.add_var(len(boundaries) - 1)
        v = QuantizedVar(name, boundaries, fd_var)
        self._register(v)
        if priors is not None:
            normalized = _normalize_categorical_weights(name, v.values, priors)
            for i, p in enumerate(normalized):
                self._prior_weights[self.cnf.spec.mvlit(fd_var, i)] = p
        if mode or priors is not None:
            self._mode_vars.append(name)
        return v

    def add(self, formula: Formula) -> None:
        self._constraints.append(formula)

    def prev(self, name: str) -> FiniteVar:
        """Return a previous-step copy for joint transition constraints.

        Example::

            m.add(~((m.prev("a") == "ok") & (m.prev("b") == "ok")
                    & (a == "bad") & (b == "bad")))   # no common-cause pair failure
        """
        if name not in self._mode_vars:
            raise KeyError(f"{name!r} is not a mode variable")
        if name in self._prev_map:
            return self.vars[self._prev_map[name]]
        cur = self.vars[name]
        fd_var = self.cnf.spec.add_var(len(cur.values))
        pv = self._register(FiniteVar(f"{name}@prev", cur.values, fd_var))
        self._prev_map[name] = pv.name
        return pv

    def sensor(
        self,
        name: str,
        expr: Formula,
        false_positive: float = 0.0,
        false_negative: float = 0.0,
    ) -> Formula:
        """Declare a Boolean sensor for ``expr`` with optional error rates."""
        false_positive = _validate_probability(
            name, "false_positive", false_positive
        )
        false_negative = _validate_probability(
            name, "false_negative", false_negative
        )
        s = self.bool(name)
        true_when: Formula = expr
        if false_negative > 0.0:
            g_fn = self.bool(f"_{name}_fn", prior=false_negative)
            true_when = expr & ~g_fn
        if false_positive > 0.0:
            g_fp = self.bool(f"_{name}_fp", prior=false_positive)
            self._constraints.append(iff(s, true_when | (Not(expr) & g_fp)))
        else:
            self._constraints.append(iff(s, true_when))
        return s

    # ------------------------------------------------------------------
    def compile(
        self,
        var_order: Optional[Sequence[int]] = None,
        modes_first: bool = True,
        control: Optional[CompileControl] = None,
    ) -> "CompiledSystem":
        """Compile the model for diagnosis queries.

        Keep ``modes_first=True`` when using :meth:`map_diagnoses`.
        ``control`` supplies optional limits and progress reporting.
        """
        session = control._start() if control is not None else None
        if session is not None:
            session.phase = "expand"
            session.check(0, 0, force=True)
        # Encoding creates auxiliary variables. Keep them local to this
        # invocation so a failed or repeated compile leaves declarations intact.
        cnf = self.cnf.copy()
        fd.encode(self._constraints, cnf, _session=session)
        if session is not None:
            session.check(0, 0)
        if var_order is None and modes_first:
            var_order = [self.vars[n].fd_var for n in self._mode_vars]
        circuit = fd._compile_fd(
            cnf, var_order, smooth=True, heuristic="dynamic", session=session
        )
        return CompiledSystem(
            circuit=circuit,
            variables=dict(self.vars),
            prior_weights=dict(self._prior_weights),
            mode_vars=list(self._mode_vars),
            prev_map=dict(self._prev_map),
        )


class CompiledSystem:
    def __init__(
        self,
        circuit: FDCircuit,
        variables: Dict[str, FiniteVar],
        prior_weights: Dict[int, float],
        mode_vars: List[str],
        prev_map: Optional[Dict[str, str]] = None,
    ):
        self.circuit = circuit
        self.vars = variables
        self.mode_vars = mode_vars
        self.prev_map = prev_map or {}
        self._weights = [1.0] * circuit.spec.total
        for mvlit, w in prior_weights.items():
            if not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
                raise ValueError(
                    f"weight for leaf {mvlit} must be finite and non-negative; "
                    f"got {w!r}"
                )
            self._weights[mvlit] = w
        self._costs = [
            0.0 if w == 1.0 else (math.inf if w <= 0 else -math.log(w))
            for w in self._weights
        ]

    # Backwards-compatible view: finite variables by name.
    @property
    def finites(self) -> Dict[str, FiniteVar]:
        return self.vars

    # -- evidence -------------------------------------------------------
    def _value_index(self, name: str, value: EvidenceValue) -> int:
        var = self.vars.get(name)
        if var is None:
            raise KeyError(f"unknown variable {name!r}")
        if isinstance(var, QuantizedVar) and isinstance(value, (int, float)) \
                and not isinstance(value, bool):
            return var.bucket_of(float(value))
        return var._index(value)

    def log_weights_for(
        self,
        evidence: Dict[str, EvidenceValue],
        mode_priors: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> List[float]:
        """Log value weights with evidence applied and, optionally, some
        variables' static priors replaced by ``{value: prob}`` rows."""
        weights = list(self._weights)
        spec = self.circuit.spec
        if mode_priors:
            for name, dist in mode_priors.items():
                var = self.vars[name]
                normalized = _normalize_categorical_weights(
                    name,
                    var.values,
                    [dist.get(value, 0.0) for value in var.values],
                )
                for i, probability in enumerate(normalized):
                    weights[spec.mvlit(var.fd_var, i)] = probability
        for name, value in evidence.items():
            var = self.vars[name]
            lik = self._soft_likelihoods(var, value)
            if lik is not None:
                for i, l in enumerate(lik):
                    weights[spec.mvlit(var.fd_var, i)] *= l
                continue
            chosen = self._value_index(name, value)
            for i in range(len(var.values)):
                if i != chosen:
                    weights[spec.mvlit(var.fd_var, i)] = 0.0
        return [-math.inf if w <= 0 else math.log(w) for w in weights]

    @staticmethod
    def _soft_likelihoods(var: FiniteVar, value) -> Optional[List[float]]:
        """Soft (virtual) evidence: an observation may be a per-value
        likelihood vector instead of a hard value — ``(0.9, 0.1)`` (in
        the variable's value order) or ``{value: likelihood}``.  These
        are Pearl virtual-evidence likelihoods ``P(reading | var=v)``,
        multiplied into the value weights; they need not sum to 1 (only
        ratios matter)."""
        if isinstance(value, dict):
            return [float(value.get(v, 0.0)) for v in var.values]
        if isinstance(value, (tuple, list)):
            if len(value) != len(var.values):
                raise ValueError(
                    f"likelihood vector for {var.name} needs "
                    f"{len(var.values)} entries"
                )
            return [float(x) for x in value]
        return None

    def _conditioned_costs(
        self, evidence: Dict[str, EvidenceValue]
    ) -> List[float]:
        costs = list(self._costs)
        spec = self.circuit.spec
        for name, value in evidence.items():
            var = self.vars[name]
            lik = self._soft_likelihoods(var, value)
            if lik is not None:
                for i, l in enumerate(lik):
                    costs[spec.mvlit(var.fd_var, i)] += (
                        math.inf if l <= 0 else -math.log(l)
                    )
                continue
            chosen = self._value_index(name, value)
            for i in range(len(var.values)):
                if i != chosen:
                    costs[spec.mvlit(var.fd_var, i)] = math.inf
        return costs

    # -- queries --------------------------------------------------------
    def log_evidence(self, evidence: Dict[str, EvidenceValue]) -> float:
        """``log P(evidence)`` up to the constant weighting of unweighted
        observables."""
        return fd.log_wmc(self.circuit, self.log_weights_for(evidence))

    def diagnoses(
        self,
        evidence: Dict[str, EvidenceValue],
        k: int = 5,
        project_to_modes: bool = True,
    ) -> List[Diagnosis]:
        """The ``k`` most probable complete system states consistent with
        the evidence (MPE semantics: mode assignments ranked by their best
        supporting state; see :meth:`map_diagnoses` for summed posteriors).

        Zero returns an empty list without evaluating the evidence.
        Negative limits raise ``ValueError``.
        """
        if k < 0:
            raise ValueError("k must be non-negative")
        if k == 0:
            return []
        costs = self._conditioned_costs(evidence)
        log_z = self.log_evidence(evidence)
        if log_z == -math.inf:
            return []
        out: List[Diagnosis] = []
        seen_modes: set = set()
        for cost, assignment in fd.enumerate_models(
            self.circuit, costs, k=None
        ):
            modes = {
                name: self.vars[name].values[assignment[self.vars[name].fd_var]]
                for name in self.mode_vars
            }
            key = tuple(sorted(modes.items()))
            if project_to_modes:
                if key in seen_modes:
                    continue
                seen_modes.add(key)
            out.append(
                Diagnosis(
                    modes=modes,
                    state=self._decode_state(assignment),
                    cost=cost,
                    posterior=math.exp(-cost - log_z),
                )
            )
            if len(out) >= k:
                break
        return out

    def map_diagnoses(
        self, evidence: Dict[str, EvidenceValue], k: int = 5
    ) -> List[Diagnosis]:
        """Return the top ``k`` joint mode assignments by marginal mass.

        Requires the default ``modes_first`` compilation.
        Zero returns an empty list without evaluating the evidence.
        Negative limits raise ``ValueError``.
        """
        if k < 0:
            raise ValueError("k must be non-negative")
        if k == 0:
            return []
        log_w = self.log_weights_for(evidence)
        log_z = fd.log_wmc(self.circuit, log_w)
        if log_z == -math.inf:
            return []
        return [
            Diagnosis(
                modes=modes,
                state=dict(modes),
                cost=cost,
                posterior=math.exp(-cost - log_z),
            )
            for cost, modes in self.ranked_map(log_w, k)
        ]

    def ranked_map(
        self, log_w: Sequence[float], k: Optional[int]
    ) -> List[Tuple[float, Dict[str, str]]]:
        """Ranked joint mode assignments under explicit log weights:
        ``(cost, {mode_var: value})``.  Building block for
        :meth:`map_diagnoses` and :class:`modenexus.tracking.ModeTracker`."""
        map_fd_vars = [self.vars[n].fd_var for n in self.mode_vars]
        by_fd = {self.vars[n].fd_var: n for n in self.mode_vars}
        out: List[Tuple[float, Dict[str, str]]] = []
        for cost, assignment in fd.enumerate_map(
            self.circuit, log_w, map_fd_vars, k=k
        ):
            modes = {
                by_fd[v]: self.vars[by_fd[v]].values[val]
                for v, val in assignment.items()
                if v in by_fd
            }
            out.append((cost, modes))
        return out

    def posteriors(
        self,
        evidence: Dict[str, EvidenceValue],
        names: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Return posterior rows for named variables.

        Names default to mode variables and may include hidden variables.
        """
        log_z = self.log_evidence(evidence)
        if log_z == -math.inf:
            raise ValueError("evidence is inconsistent with the model")
        out: Dict[str, Dict[str, float]] = {}
        conditioned_log_weights = self.log_weights_for(evidence)
        spec = self.circuit.spec
        for name in (self.mode_vars if names is None else names):
            var = self.vars[name]
            dist: Dict[str, float] = {}
            for index, value in enumerate(var.values):
                query_weights = list(conditioned_log_weights)
                for other in range(len(var.values)):
                    if other != index:
                        query_weights[spec.mvlit(var.fd_var, other)] = (
                            -math.inf
                        )
                log_joint = fd.log_wmc(self.circuit, query_weights)
                dist[value] = (
                    0.0
                    if log_joint == -math.inf
                    else math.exp(log_joint - log_z)
                )
            dist = {
                value: check_interval(
                    probability,
                    0.0,
                    1.0,
                    f"posterior probability {name!r}={value!r}",
                )
                for value, probability in dist.items()
            }
            check_distribution(dist, f"posterior row for {name!r}")
            if (
                name in evidence
                and self._soft_likelihoods(var, evidence[name]) is None
            ):
                observed_index = self._value_index(name, evidence[name])
                for index, value in enumerate(var.values):
                    expected = 1.0 if index == observed_index else 0.0
                    if not math.isclose(
                        dist[value],
                        expected,
                        rel_tol=1e-9,
                        abs_tol=1e-9,
                    ):
                        raise ModeNexusInvariantError(
                            f"posterior row for observed variable {name!r} "
                            f"does not respect evidence {evidence[name]!r}: "
                            f"{dist!r}"
                        )
            out[name] = dist
        return out

    def mode_posteriors(
        self, evidence: Dict[str, EvidenceValue]
    ) -> Dict[str, Dict[str, float]]:
        """Return posterior rows for all mode variables."""
        return self.posteriors(evidence)

    # -- learning -------------------------------------------------------
    def fit_priors(
        self,
        observations: Sequence[Dict[str, EvidenceValue]],
        names: Optional[Sequence[str]] = None,
        iterations: int = 25,
        tol: float = 1e-6,
    ) -> List[float]:
        """Fit categorical priors from partial observations using EM.

        Priors are updated in place. The return value is the average
        log-likelihood trace; ``tol`` controls early stopping.
        """
        if not observations:
            raise ValueError("observations must not be empty")
        fit_names = list(self.mode_vars if names is None else names)
        spec = self.circuit.spec
        history: List[float] = []
        for _ in range(iterations):
            sums = {
                name: [0.0] * len(self.vars[name].values)
                for name in fit_names
            }
            log_lik = 0.0
            for obs in observations:
                log_lik += self.log_evidence(obs)
                post = self.posteriors(obs, fit_names)
                for name in fit_names:
                    values = self.vars[name].values
                    for i, value in enumerate(values):
                        sums[name][i] += post[name][value]
            history.append(log_lik / max(len(observations), 1))
            if len(history) >= 2:
                check_nondecreasing(
                    history[-2],
                    history[-1],
                    "EM average log-likelihood",
                )
            for name in fit_names:
                var = self.vars[name]
                total = sum(sums[name])
                for i in range(len(var.values)):
                    w = sums[name][i] / total if total > 0 else 0.0
                    mvlit = spec.mvlit(var.fd_var, i)
                    self._weights[mvlit] = w
                    self._costs[mvlit] = (
                        math.inf if w <= 0 else -math.log(w)
                    )
            if len(history) >= 2 and history[-1] - history[-2] < tol:
                break
        return history

    def fit_priors_torch(
        self,
        observations: Sequence[Dict[str, EvidenceValue]],
        names: Optional[Sequence[str]] = None,
        epochs: int = 300,
        lr: float = 0.05,
        device: str = "cpu",
    ) -> List[float]:
        """Gradient-based alternative to :meth:`fit_priors`: trains the
        same priors by Adam on the differentiable torch backend (batched
        masked log-WMC), writes them back, and returns the average
        log-likelihood trace.  Scales to large telemetry sets and GPU;
        requires torch."""
        if not observations:
            raise ValueError("observations must not be empty")
        from .torch_learn import PriorLearner

        return PriorLearner(self, names=names, device=device).fit(
            observations, epochs=epochs, lr=lr
        )

    def sample_state(self, rng) -> Dict[str, EvidenceValue]:
        """Draw one complete state using the model's current weights."""
        assignment = fd.sample(
            self.circuit, self.log_weights_for({}), rng
        )
        if assignment is None:
            raise ValueError("model has zero total mass")
        return self._decode_state(assignment)

    def diagnoses_min_cardinality(
        self, evidence: Dict[str, EvidenceValue], k: int = 5
    ) -> List[Tuple[int, Dict[str, str]]]:
        """The ``k`` mode assignments with fewest faults consistent with
        the evidence, fewest first: ``(fault_count, modes)``.  A fault is
        any mode value other than the variable's nominal (highest-prior)
        value.  Classic minimum-cardinality diagnosis via the tropical
        semiring with unit fault costs."""
        spec = self.circuit.spec
        costs = [0.0] * spec.total
        nominal: Dict[str, int] = {}
        for name in self.mode_vars:
            var = self.vars[name]
            weights = [
                self._weights[spec.mvlit(var.fd_var, i)]
                for i in range(len(var.values))
            ]
            nom = max(range(len(var.values)), key=lambda i: weights[i])
            nominal[name] = nom
            for i in range(len(var.values)):
                if i != nom:
                    costs[spec.mvlit(var.fd_var, i)] = 1.0
        for name, value in evidence.items():
            var = self.vars[name]
            lik = self._soft_likelihoods(var, value)
            chosen = None if lik is not None else self._value_index(name, value)
            for i in range(len(var.values)):
                if lik is not None:
                    if lik[i] <= 0:
                        costs[spec.mvlit(var.fd_var, i)] = math.inf
                elif i != chosen:
                    costs[spec.mvlit(var.fd_var, i)] = math.inf
        out: List[Tuple[int, Dict[str, str]]] = []
        seen: set = set()
        for cost, assignment in fd.enumerate_models(self.circuit, costs):
            modes = {
                name: self.vars[name].values[assignment[self.vars[name].fd_var]]
                for name in self.mode_vars
            }
            key = tuple(sorted(modes.items()))
            if key in seen:
                continue
            seen.add(key)
            out.append((round(cost), modes))
            if len(out) >= k:
                break
        return out

    def value_of_information(
        self,
        evidence: Dict[str, EvidenceValue],
        candidates: Optional[Sequence[str]] = None,
    ) -> List[Tuple[str, float]]:
        """Rank candidate observations by expected entropy reduction.

        Candidates default to unobserved public non-mode variables. The
        result contains ``(name, value)`` pairs, best first.
        """
        if candidates is None:
            candidates = [
                n for n in self.vars
                if n not in evidence and not n.startswith("_")
                and n not in self.mode_vars and "@prev" not in n
            ]
        else:
            candidates = [name for name in candidates if name not in evidence]

        def entropy(ev) -> float:
            h = 0.0
            for name in self.mode_vars:
                for p in self.posteriors(ev, names=[name])[name].values():
                    if p > 0:
                        h -= p * math.log(p)
            return h

        h0 = entropy(evidence)
        out: List[Tuple[str, float]] = []
        for c in candidates:
            var = self.vars[c]
            dist = self.posteriors(evidence, names=[c])[c]
            expected = 0.0
            for value, p in dist.items():
                if p <= 0:
                    continue
                ev = dict(evidence)
                ev[c] = value
                expected += p * entropy(ev)
            voi = check_interval(
                h0 - expected,
                0.0,
                h0,
                f"value of information for {c!r}",
            )
            out.append((c, voi))
        out.sort(key=lambda nv: -nv[1])
        return out

    # -- persistence ----------------------------------------------------
    def save(self, path: str) -> None:
        """Serialize the compiled system (circuit, variables, weights) to
        JSON so the offline/online split survives process boundaries:
        compile once, ship the file, load in the monitoring service."""
        import json

        c = self.circuit
        doc = {
            "format": "modenexus.compiled_system.v1",
            # All resource requirements up front, flight-software style:
            # a loader can make one allocation pass from the header alone
            # before reading any body section (the original spacecraft
            # deployments of this architecture loaded with a single
            # memory allocation and ran for the mission duration).
            "header": {
                "num_nodes": len(c),
                "num_edges": c.num_edges,
                "max_children": max(
                    (len(ch) for ch in c.children), default=0
                ),
                "num_fd_vars": c.spec.num_vars,
                "num_weight_slots": c.spec.total,
                "max_domain": max(c.spec.sizes, default=0),
                "num_named_vars": len(self.vars),
            },
            "spec_sizes": list(c.spec.sizes),
            "kinds": list(c.kinds),
            "lits": list(c.lits),
            "children": [list(ch) for ch in c.children],
            "root": c.root,
            "weights": list(self._weights),
            "mode_vars": list(self.mode_vars),
            "prev_map": dict(self.prev_map),
            "vars": [
                {
                    "name": v.name,
                    "fd_var": v.fd_var,
                    "values": list(v.values),
                    "boundaries": getattr(v, "boundaries", None),
                }
                for v in self.vars.values()
            ],
        }
        with open(path, "w") as f:
            json.dump(doc, f)

    @classmethod
    def load(cls, path: str) -> "CompiledSystem":
        import json

        with open(path) as f:
            doc = json.load(f)
        if doc.get("format") != "modenexus.compiled_system.v1":
            raise ValueError(f"unrecognized format in {path}")
        spec = fd.FDSpec()
        for size in doc["spec_sizes"]:
            spec.add_var(size)
        circuit = fd.FDCircuit(
            spec,
            doc["kinds"],
            doc["lits"],
            [tuple(ch) for ch in doc["children"]],
            doc["root"],
        )
        variables: Dict[str, FiniteVar] = {}
        for v in doc["vars"]:
            if v["boundaries"] is not None:
                var = QuantizedVar(v["name"], v["boundaries"], v["fd_var"])
            else:
                var = FiniteVar(v["name"], v["values"], v["fd_var"])
            variables[v["name"]] = var
        system = cls(
            circuit=circuit,
            variables=variables,
            prior_weights={},
            mode_vars=doc["mode_vars"],
            prev_map=doc["prev_map"],
        )
        system._weights = list(doc["weights"])
        if len(system._weights) != circuit.spec.total or any(
            not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight < 0.0
            for weight in system._weights
        ):
            raise ValueError(f"compiled system {path} contains invalid weights")
        for name in system.mode_vars:
            var = system.vars[name]
            row = [
                system._weights[circuit.spec.mvlit(var.fd_var, i)]
                for i in range(len(var.values))
            ]
            if sum(row) <= 0.0:
                raise ValueError(
                    f"compiled system {path} has zero-total priors for {name!r}"
                )
        system._costs = [
            0.0 if w == 1.0 else (math.inf if w <= 0 else -math.log(w))
            for w in system._weights
        ]
        return system

    # -- decoding -------------------------------------------------------
    def _decode_state(
        self, assignment: Dict[int, int]
    ) -> Dict[str, EvidenceValue]:
        state: Dict[str, EvidenceValue] = {}
        for name, var in self.vars.items():
            if name.startswith("_"):
                continue  # hidden noise-injection variables
            if var.fd_var in assignment:
                state[name] = var.values[assignment[var.fd_var]]
        return state
