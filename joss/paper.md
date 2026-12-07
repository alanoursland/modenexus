---
title: 'modenexus: compiled finite-domain reasoning, model-based diagnosis, belief planning, and differentiable learning in Python'
tags:
  - Python
  - knowledge compilation
  - d-DNNF
  - model-based diagnosis
  - belief-space planning
  - probabilistic circuits
  - PyTorch
authors:
  - name: Alan Oursland
    orcid: 0009-0006-4976-3801
    affiliation: 1
affiliations:
  - name: Independent researcher, USA
    index: 1
date: 7 December 2026
bibliography: paper.bib
---

# Summary

`modenexus` is a Python library that compiles logical models of engineered systems into tractable circuits and uses those circuits for probabilistic inference, fault diagnosis, state tracking, planning under uncertainty, and parameter learning. Users describe how a system works in plain declarative terms: components with discrete operating and fault modes, failure priors, noisy sensors, quantized continuous measurements, and logical rules linking them. `modenexus` compiles that description once offline into a smooth deterministic decomposable negation normal form (d-DNNF) circuit [@darwiche2001; @darwiche2002map].

Once compiled, online queries reduce to fast feed-forward passes over the circuit in time linear in its size [@chavira2008; @kimmig2017]. From one compiled artifact, `modenexus` computes exact unconditional and conditioned model counts, posterior probabilities, ranked fault explanations [@darwiche2004weighted; @huang2005], active sensor recommendations, filtered beliefs over time, observation-conditional recovery plans, and learned failure rates or neural sensor models via an optional batched PyTorch backend.

# Statement of need

Systems that monitor and control physical equipment (such as valves, pumps, batteries, or spacecraft subsystems) must reason simultaneously about hard physical rules and uncertain failures or noisy measurements. Running exact probabilistic inference directly on raw logical constraints at runtime is $\#\mathrm{P}$-hard in the worst case, while hand-building Bayesian networks or factor graphs makes deterministic multi-mode fault logic awkward to express and maintain.

Compiled autonomy architectures developed at NASA/JPL, such as MEXEC [@barrett2004; @barrett2005; @barrett2006], showed how to solve this problem by compiling a declarative system model offline into a circuit and answering diagnosis and command-planning queries online. However, those historic flight systems were closed-source C++ engines restricted to minimum-cost explanations, without calibrated posterior probabilities, marginal-MAP fault ranking, certified belief-space policies, or learning from telemetry. Researchers, educators, and engineers prototyping autonomous health-management or neurosymbolic systems have lacked an open-source, inspectable package that brings this complete lifecycle together. `modenexus` provides that stack with a zero-dependency pure-Python core, an optional `torch` GPU extra, and a thirteen-chapter tutorial suitable for classroom and self-guided study.

# State of the field

Several existing open-source packages cover specific parts of tractable reasoning, neurosymbolic learning, and fault analysis. `modenexus` complements them by combining these tasks over one representation:

- **Knowledge compilers and decision-diagram engines.** C++ compilers such as `dsharp` [@muise2012] and `D4` [@lagniez2017] set the performance standard for large-scale Boolean CNF compilation and $\#\mathrm{SAT}$ counting, `ddnnife` [@sundermann2024ddnnife] provides fast post-compilation queries for software feature models, and `SDD` [@darwiche2011sdd] provides canonical decision diagrams supporting incremental Boolean operations. Those tools focus on Boolean logic and configuration analysis rather than declarative multi-valued fault modeling, temporal belief tracking, planning, or parameter learning.
- **GPU probabilistic-circuit libraries.** Frameworks such as Einsum Networks [@peharz2020] and `PyJuice` [@liu2024pyjuice] deliver high-throughput GPU inference and parameter/structure learning for large statistical probabilistic circuits [@choi2020]. Their focus is statistical generative modeling rather than compiling declarative logical constraint specifications or providing model-based diagnosis and belief-planning engines.
- **Neurosymbolic logic systems.** `DeepProbLog` [@manhaeve2018], building on differentiable WMC objectives such as Semantic Loss [@xu2018], introduced end-to-end neural training through compiled logic programs. `modenexus` applies differentiable WMC to finite-domain component health management, marginal-MAP fault ranking, and conditional recovery planning.
- **SAT-based diagnosis and fault-simulation toolkits.** In Python, `PySAT` [@ignatiev2018pysat] is widely used for online SAT/MaxSAT consistency and hitting-set diagnosis, avoiding offline circuit blowup on large single-shot checks while running solver search online without exact WMC posteriors or circuit learning. NASA's `fmdtools` [@hulse2021fmdtools] simulates how injected faults propagate *forward* during early resilience design, whereas `modenexus` infers fault distributions and recovery actions *backward* from partial, noisy telemetry.

Contributing this full lifecycle upstream into any single existing package would cut against its design scope: specialized C++/Rust $\#\mathrm{SAT}$ tools stay focused on Boolean counting without probabilistic diagnosis or PyTorch layers, while GPU statistical-circuit libraries are not built around signed-CNF compilation or belief-tree planning. `modenexus` provides a self-contained mid-scale stack over a single multi-valued circuit representation.

# Software design

Four design choices shape the library:

1. **Native finite-domain circuits (`modenexus.fd`).** Variables keep their categorical domains directly (`valve1=stuck_closed`) instead of expanding into public one-hot Boolean encodings, and decision `OR` nodes branch $d$-ways. An iterative compiler combines bitmask connected-component splitting, component caching, and fixpoint domain-narrowing unit propagation on set literals, emitting deterministic domain gadgets when narrowed variables detach from remaining clauses.
2. **Semiring evaluation and marginal-MAP ordering (`modenexus.eval`, `modenexus.kbest`, `modenexus.diagnosis`).** Online queries change only the arithmetic operations at `AND` and `OR` nodes: arbitrary-precision `int` counting (preserving exactness above $2^{53}$), floating-point and log-space WMC for posteriors and sensor value of information, and tropical $(\min, +)$ sweeps with lazy hypergraph enumeration [@huang2005] for MPE explanations. Ordering mode variables first during compilation (`modes_first=True`) enables exact marginal-MAP diagnosis (`map_diagnoses`) by summing out non-mode subtrees in closed form.
3. **Resource controls, approximation tracking, and runtime invariants (`CompileControl`, `modenexus.tracking`, `modenexus.planning`).** Offline compilation and multi-step planning accept `CompileControl` and `PlanControl` objects for cooperative timeouts, node/branch caps, cancellation, and progress snapshots. `ModeTracker` maintains a beam-filtered belief over time and records exactness and retained probability mass on `TrackedBelief` objects, with `refine_until` replaying history at wider beams when needed. `Planner.plan_belief` builds observation-conditional policy trees with regret and chance-constraint bounds that narrow their claim scope when upstream belief mass is truncated. Runtime postcondition checks (`ModeNexusInvariantError`, documented in `CONTRACTS.md`) verify probability normalization, evidence retention, EM monotonicity, and certificate bounds.
4. **Batched differentiable evaluation (`modenexus.torch_backend`, `modenexus.torch_learn`).** `TorchCircuit` groups circuit nodes by depth into batched tensor operations. Using Darwiche's differential semantics [@darwiche2003], one forward pass and one `autograd` backward pass compute all posterior marginals across a batch, supporting both closed-form EM (`fit_priors`) and weakly supervised training of neural observation models from unlabeled sensor inputs.

**Scope and limitations.** Choosing a readable, pure-Python finite-domain compiler trades raw C++ SAT-competition throughput for inspectability and vertical integration. `modenexus` targets structured system and research models with tens to roughly two hundred components (circuits of thousands to tens of thousands of nodes), rather than large unstructured CNF benchmarks. Likewise, `modes_first` marginal-MAP compilation is nearly free on serial process lines (`bench/scale.py`) but can grow exponentially on densely coupled gate networks, and unrolling long planning horizons increases compile work superlinearly. Resource budgets and preflight work estimators (`estimate_belief_work`) expose these costs before and during execution.

# Research impact statement

`modenexus` currently supports three publicly verifiable lines of research and educational use:

- **Testing EM and gradient-descent equivalence on exact circuits:** Because a smooth d-DNNF evaluated in log space is a directed acyclic graph of `logsumexp` and sum nodes with exact ground-truth posteriors, `tests/test_implicit_em.py` uses `modenexus` to test the predictions of @oursland2025 directly. Those experiments verify to float64 precision (`2.2e-16`) that backpropagation computes exact E-step posterior probabilities, confirm that closed-form EM (`fit_priors`) and gradient descent (`fit_priors_torch`) converge to the same maximum-likelihood priors, and reproduce the unnormalized scale degeneracies that motivate `ObservationTrainer`'s per-observable `log_softmax` blocks.
- **Arithmetic circuit bounds and qualitative-physics compilation:** The public `arithmetic_ddnnf` study [@oursland2026arithmetic] builds on `modenexus` to investigate d-DNNF circuit representations and bounded divisor counting across binary and higher-radix multiplication encodings, which motivated `0.3.0`'s signed-CNF domain-narrowing propagation and $>2^{53}$ exact conditioned `model_count`. Within `modenexus` itself, `examples/cascaded_tanks.py` and `tests/test_qsim_tanks.py` compile qualitative differential equation rules into circuits whose model sets recover complete QSIM qualitative envisionments in a single sweep.
- **Verification baselines and executable curriculum:** Every compiler, evaluator, tracker, learner, and planner path is checked by 493 automated tests against brute-force enumeration, closed-form posteriors, and an independent exhaustive horizon-two planning oracle (`tests/planning_oracle.py`). Reproducible scaling benchmarks (`bench/scale.py`) document linear circuit growth on structured topologies (a 32-bit ripple-carry adder with 160 fault modes compiles to 5,777 nodes in under one second; a 120-stage process line compiles to 5,521 nodes in ~6 seconds), and all code blocks across the thirteen-chapter `tutorial/` curriculum are continuously executed in CI (`tests/test_tutorial_blocks.py`).

# AI usage disclosure

Generative AI tools were used across implementation, testing, documentation, and manuscript editing: Claude Fable 5 (Anthropic) assisted with initial compiler, evaluator, PyTorch backend, tutorial, and draft paper scaffolding; GPT-5.6 Sol and GPT-6.2 Sol (OpenAI) assisted with belief-space planning, resource-control and contract hardening, compiler bitmask indexing, and adversarial test suites; and Gemini 3.1 Pro via Antigravity (Google DeepMind) assisted with signed-CNF domain-narrowing propagation, arbitrary-precision conditioned model counting, CI configuration, and editing of this manuscript. The human author specified all problem framing, architectural tradeoffs, mathematical contracts (`CONTRACTS.md`), and verification criteria, and reviewed, edited, and validated all AI-assisted outputs against independent brute-force enumerators, exhaustive reference oracles, and runtime invariant checks.

# Acknowledgements

The motivation for `modenexus` traces back to the author's 2003 internship at NASA's Jet Propulsion Laboratory working with Anthony Barrett on compiled model-based diagnosis and execution [@barrett2004cluster; @barrett2004; @barrett2005; @barrett2006], building on the knowledge-compilation work of Adnan Darwiche. This work received no external funding.

# References
