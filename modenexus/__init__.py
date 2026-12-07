"""modenexus: compilation of propositional theories to Decomposable Negation
Normal Form, tractable weighted reasoning, ordered model enumeration, and
model-based diagnosis — with an optional PyTorch backend for batched
GPU evaluation.

Typical offline/online split::

    import modenexus

    cnf = modenexus.CNF.from_dimacs("theory.cnf")
    circuit = modenexus.compile_cnf(cnf, smooth=True)   # offline, once

    modenexus.model_count(circuit)                      # online queries
    modenexus.wmc(circuit, weights)
    cost, best = modenexus.mpe(circuit, costs)
    for cost, model in modenexus.enumerate_models(circuit, costs, k=10):
        ...

GPU evaluation (requires ``pip install modenexus[torch]``)::

    from modenexus.torch_backend import TorchCircuit
    tc = TorchCircuit(circuit, semiring="logprob", device="cuda")
    log_z = tc(weights)          # (B,) batched log-WMC
    marg = tc.marginals(weights) # (B, 2n) posterior literal marginals
"""

from .circuit import Circuit, CircuitBuilder, lit_index
from .cnf import CNF
from .compiler import compile_cnf, minfill_order
from .compile_control import (
    CompilationBudgetExceeded,
    CompilationCancelled,
    CompilationInterrupted,
    CompilationStats,
    CompileControl,
)
from .diagnosis import CompiledSystem, Diagnosis, SystemModel
from .eval import (
    condition_weights,
    costs_from_probs,
    is_satisfiable,
    log_wmc,
    model_count,
    mpe,
    uniform_weights,
    weights_from_probs,
    wmc,
)
from .formula import And, Formula, Not, Or, Prop, at_most_one, exactly_one, iff, xor
from .kbest import enumerate_map, enumerate_models
from .invariants import ModeNexusInvariantError
from .planning import (
    BeliefActionEvaluation,
    BeliefActionCertificate,
    BeliefPlanResult,
    BeliefPolicyBranch,
    BeliefPolicyExecution,
    BeliefPolicyExecutionStep,
    BeliefPolicyNode,
    BeliefPolicyResult,
    BeliefPolicyRouting,
    BeliefSequenceEvaluation,
    ConditionalPolicyApproximation,
    ConditionalPolicyCertificate,
    ConditionalPolicyDiagnostics,
    ConditionalBeliefPolicyResult,
    EstimateResult,
    PlanControl,
    PlanResult,
    Planner,
    PlannerCostBreakdown,
    RobustPolicyEvaluation,
    RobustScenarioEvaluation,
    PlanningBudgetExceeded,
    PlanningCancelled,
    PlanningInterrupted,
    PlanningStats,
    PlanningWorkEstimate,
    PlanningWorkReport,
    TransitionCost,
)
from .tracking import (
    ModeTracker,
    TrackedBelief,
    TrackingHistoryStep,
    TrackingRefinementAttempt,
    TrackingRefinementResult,
    TrackingReplayInfo,
    TrackingStepInfo,
)
from . import nnf_io

__version__ = "0.3.0"

__all__ = [
    "CNF",
    "Circuit",
    "CircuitBuilder",
    "CompiledSystem",
    "CompilationBudgetExceeded",
    "CompilationCancelled",
    "CompilationInterrupted",
    "CompilationStats",
    "CompileControl",
    "Diagnosis",
    "SystemModel",
    "And",
    "Formula",
    "Not",
    "Or",
    "Prop",
    "at_most_one",
    "exactly_one",
    "iff",
    "xor",
    "compile_cnf",
    "condition_weights",
    "costs_from_probs",
    "enumerate_map",
    "enumerate_models",
    "minfill_order",
    "ModeTracker",
    "TrackedBelief",
    "TrackingHistoryStep",
    "TrackingReplayInfo",
    "TrackingRefinementAttempt",
    "TrackingRefinementResult",
    "TrackingStepInfo",
    "Planner",
    "BeliefActionEvaluation",
    "BeliefActionCertificate",
    "BeliefPlanResult",
    "BeliefPolicyBranch",
    "BeliefPolicyExecution",
    "BeliefPolicyExecutionStep",
    "BeliefPolicyNode",
    "BeliefPolicyResult",
    "BeliefPolicyRouting",
    "BeliefSequenceEvaluation",
    "ConditionalBeliefPolicyResult",
    "ConditionalPolicyApproximation",
    "ConditionalPolicyCertificate",
    "ConditionalPolicyDiagnostics",
    "ModeNexusInvariantError",
    "PlanControl",
    "PlanResult",
    "PlanningBudgetExceeded",
    "PlanningCancelled",
    "PlanningInterrupted",
    "PlanningStats",
    "PlanningWorkEstimate",
    "PlanningWorkReport",
    "EstimateResult",
    "PlannerCostBreakdown",
    "RobustPolicyEvaluation",
    "RobustScenarioEvaluation",
    "TransitionCost",
    "is_satisfiable",
    "lit_index",
    "log_wmc",
    "model_count",
    "mpe",
    "nnf_io",
    "uniform_weights",
    "weights_from_probs",
    "wmc",
]
