"""Finite-domain core cross-validated against brute force."""

import math
import random
from collections import defaultdict

import pytest

from modenexus import fd


def test_singleton_domain_and_total_dtree_order():
    spec = fd.FDSpec()
    singleton = spec.add_var(1)
    binary = spec.add_var(2)
    cnf = fd.FDCnf(spec)
    cnf.add_clause([(binary, [1])])

    circuit = fd.compile_fd(cnf, smooth=True)
    assert fd.model_count(circuit) == 1
    assert fd.dtree_order(cnf) == [binary, singleton]
    assert sorted(fd.dtree_order(cnf)) == [singleton, binary]


def random_fd_cnf(rng, num_vars, num_clauses):
    cnf = fd.FDCnf()
    sizes = [rng.randint(2, 4) for _ in range(num_vars)]
    for s in sizes:
        cnf.spec.add_var(s)
    for _ in range(num_clauses):
        width = rng.choice((1, 2, 2, 3))
        cvars = rng.sample(range(num_vars), min(width, num_vars))
        lits = []
        for v in cvars:
            k = rng.randint(1, sizes[v] - 1)
            lits.append((v, rng.sample(range(sizes[v]), k)))
        cnf.add_clause(lits)
    return cnf


def random_fd_weights(rng, spec):
    return [rng.uniform(0.1, 2.0) for _ in range(spec.total)]


def model_weight(assignment, spec, weights):
    w = 1.0
    for var, val in enumerate(assignment):
        w *= weights[spec.mvlit(var, val)]
    return w


@pytest.mark.parametrize("seed", range(25))
def test_fd_compile_count_wmc_mpe(seed):
    rng = random.Random(seed)
    cnf = random_fd_cnf(rng, rng.randint(3, 6), rng.randint(2, 10))
    circuit = fd.compile_fd(cnf, smooth=True)
    assert circuit.is_decomposable()
    assert circuit.is_deterministic()
    assert circuit.is_smooth()

    models = list(cnf.models())
    assert fd.model_count(circuit) == len(models)

    weights = random_fd_weights(rng, cnf.spec)
    expected_wmc = sum(model_weight(m, cnf.spec, weights) for m in models)
    assert fd.wmc(circuit, weights) == pytest.approx(expected_wmc, rel=1e-9)
    log_w = [math.log(x) for x in weights]
    if expected_wmc > 0:
        assert fd.log_wmc(circuit, log_w) == pytest.approx(
            math.log(expected_wmc), rel=1e-9
        )

    costs = random_fd_weights(rng, cnf.spec)
    if models:
        expected_best = min(
            sum(costs[cnf.spec.mvlit(v, val)] for v, val in enumerate(m))
            for m in models
        )
        got_cost, got_assign = fd.mpe(circuit, costs)
        assert got_cost == pytest.approx(expected_best, rel=1e-9)
        assert cnf.satisfied_by([got_assign[v] for v in range(cnf.spec.num_vars)])
    else:
        assert fd.mpe(circuit, costs) == (math.inf, None)


@pytest.mark.parametrize("seed", range(15))
def test_fd_enumerate_models_ordered(seed):
    rng = random.Random(100 + seed)
    cnf = random_fd_cnf(rng, rng.randint(3, 5), rng.randint(2, 8))
    circuit = fd.compile_fd(cnf, smooth=True)
    costs = random_fd_weights(rng, cnf.spec)
    expected = sorted(
        sum(costs[cnf.spec.mvlit(v, val)] for v, val in enumerate(m))
        for m in cnf.models()
    )
    got = list(fd.enumerate_models(circuit, costs))
    assert len(got) == len(expected)
    for (cost, assignment), exp in zip(got, expected):
        assert cost == pytest.approx(exp, rel=1e-9)
        assert cnf.satisfied_by(
            [assignment[v] for v in range(cnf.spec.num_vars)]
        )
    keys = {tuple(sorted(a.items())) for _, a in got}
    assert len(keys) == len(got)


@pytest.mark.parametrize("seed", range(15))
def test_fd_enumerate_map_matches_brute_force(seed):
    rng = random.Random(200 + seed)
    cnf = random_fd_cnf(rng, rng.randint(3, 6), rng.randint(2, 8))
    map_vars = [0, 1]
    circuit = fd.compile_fd(cnf, var_order=map_vars, smooth=True)
    weights = random_fd_weights(rng, cnf.spec)
    log_w = [math.log(x) for x in weights]

    mass = defaultdict(float)
    for m in cnf.models():
        mass[(m[0], m[1])] += model_weight(m, cnf.spec, weights)
    expected = sorted((-math.log(v), k) for k, v in mass.items() if v > 0)

    got = list(fd.enumerate_map(circuit, log_w, map_vars))
    assert len(got) == len(expected)
    for (cost, assignment), (exp_cost, exp_key) in zip(got, expected):
        assert cost == pytest.approx(exp_cost, rel=1e-9)
        assert (assignment[0], assignment[1]) == exp_key


def test_fd_encode_formula():
    """iff/xor over FD atoms round-trip through Tseitin correctly."""
    from modenexus.formula import iff

    cnf = fd.FDCnf()
    x = cnf.spec.add_var(3)  # domain {0,1,2}
    b = cnf.spec.add_var(2)
    atom_x2 = fd.FDAtom(x, frozenset((2,)))
    atom_b = fd.FDAtom(b, frozenset((1,)))
    fd.encode([iff(atom_b, atom_x2)], cnf)
    circuit = fd.compile_fd(cnf, smooth=True)
    # Models over (x, b, aux...): b=1 iff x=2 -> 3 combinations of (x,b),
    # aux vars determined; count projected to x,b should be 3.
    count = fd.model_count(circuit)
    assert count == 3


def test_fd_unsat_and_trivial():
    cnf = fd.FDCnf()
    v = cnf.spec.add_var(3)
    cnf.add_clause([(v, {0})])
    cnf.add_clause([(v, {1, 2})])
    circuit = fd.compile_fd(cnf, smooth=True)
    assert not fd.is_satisfiable(circuit)
    assert fd.model_count(circuit) == 0

    cnf2 = fd.FDCnf()
    cnf2.spec.add_var(4)
    circuit2 = fd.compile_fd(cnf2, smooth=True)
    assert fd.model_count(circuit2) == 4


def test_fd_set_literal_thresholds():
    """A 'quantized' style constraint: level in {0,1} (below threshold)."""
    cnf = fd.FDCnf()
    level = cnf.spec.add_var(5)
    cnf.add_clause([(level, {0, 1})])
    circuit = fd.compile_fd(cnf, smooth=True)
    assert fd.model_count(circuit) == 2



def _compile_with_stats(cnf, **kwargs):
    snapshots = []
    ctrl = fd.CompileControl(progress=snapshots.append)
    circuit = fd.compile_fd(cnf, control=ctrl, **kwargs)
    assert snapshots and snapshots[-1].complete
    return circuit, snapshots[-1]


def test_fd_detached_narrowed_variable_root_and_midtree():
    # 1. Root detached narrowed variable: single non-singleton unit clause.
    cnf1 = fd.FDCnf()
    v = cnf1.spec.add_var(4)
    cnf1.add_clause([(v, {0, 1})])
    c1, st1 = _compile_with_stats(cnf1, smooth=True)
    assert st1.decisions == 0
    assert c1.is_decomposable()
    assert c1.is_deterministic()
    assert c1.is_smooth()
    assert fd.model_count(c1) == 2
    got1 = {
        tuple(a[i] for i in range(cnf1.spec.num_vars))
        for _, a in fd.enumerate_models(c1, [0.0] * cnf1.spec.total)
    }
    assert got1 == {(0,), (1,)}

    # 2. Mid-tree detachment when branching on w=1 satisfies v's last clause.
    cnf2 = fd.FDCnf()
    v = cnf2.spec.add_var(4)
    w = cnf2.spec.add_var(2)
    cnf2.add_clause([(v, {0, 1})])
    cnf2.add_clause([(v, {0}), (w, {1})])
    c2, st2 = _compile_with_stats(cnf2, var_order=[w, v], smooth=True)
    assert st2.decisions == 1
    assert c2.is_decomposable()
    assert c2.is_deterministic()
    assert c2.is_smooth()
    assert fd.model_count(c2) == 3
    got2 = {
        (a[v], a[w])
        for _, a in fd.enumerate_models(c2, [0.0] * cnf2.spec.total)
    }
    assert got2 == set(cnf2.models()) == {(0, 0), (0, 1), (1, 1)}

    # Verify Marginal MAP works when detached variable is non-MAP or MAP.
    log_w = [0.0] * cnf2.spec.total
    map_w = list(fd.enumerate_map(c2, log_w, [w]))
    assert [(a[w], round(math.exp(-cost))) for cost, a in map_w] == [
        (1, 2),
        (0, 1),
    ]
    map_wv = list(fd.enumerate_map(c2, log_w, [w, v]))
    assert len(map_wv) == 3

    # 3. Detachment via falsified literal severing v from an active clause.
    cnf3 = fd.FDCnf()
    v = cnf3.spec.add_var(4)
    w = cnf3.spec.add_var(2)
    u = cnf3.spec.add_var(2)
    cnf3.add_clause([(v, {0, 1})])
    cnf3.add_clause([(v, {2, 3}), (w, {0}), (u, {1})])
    c3, st3 = _compile_with_stats(cnf3, smooth=True)
    assert st3.decisions == 1
    assert c3.is_decomposable()
    assert c3.is_deterministic()
    assert fd.model_count(c3) == 6
    got3 = {
        (a[v], a[w], a[u])
        for _, a in fd.enumerate_models(c3, [0.0] * cnf3.spec.total)
    }
    assert got3 == set(cnf3.models())


def test_fd_component_cache_narrowed_domain_no_collision():
    cnf = fd.FDCnf()
    z = cnf.spec.add_var(2)  # {0, 1}
    v = cnf.spec.add_var(3)  # {0, 1, 2}
    w = cnf.spec.add_var(2)  # {0, 1}
    # z=0 narrows v to {0, 1} (residual count 3); z=1 leaves v at {0, 1, 2} (residual count 4).
    cnf.add_clause([(z, {1}), (v, {0, 1})])
    cnf.add_clause([(v, {0}), (w, {1})])

    for order in ([z, v, w], [z, w, v]):
        circuit = fd.compile_fd(cnf, var_order=order, smooth=True)
        assert circuit.is_decomposable()
        assert circuit.is_deterministic()
        assert circuit.is_smooth()
        assert fd.model_count(circuit) == 7
        got = {
            (a[z], a[v], a[w])
            for _, a in fd.enumerate_models(circuit, [0.0] * cnf.spec.total)
        }
        assert got == set(cnf.models())


def test_fd_multistep_nonsingleton_fixpoint_zero_decisions():
    # Multi-step non-singleton narrowing chain: SAT with 0 search decisions.
    cnf = fd.FDCnf()
    x = cnf.spec.add_var(4)
    y = cnf.spec.add_var(4)
    z = cnf.spec.add_var(4)
    u = cnf.spec.add_var(4)
    cnf.add_clause([(x, {0, 1})])
    cnf.add_clause([(x, {2, 3}), (y, {1, 2})])  # narrows y -> {1, 2}
    cnf.add_clause([(y, {0, 1, 2}), (u, {0})])  # satisfied since D(y) <= {0,1,2}
    cnf.add_clause([(y, {0, 3}), (z, {2, 3})])  # narrows z -> {2, 3}
    cnf.add_clause([(z, {1, 2, 3})])  # subsumed unit clause

    circuit, stats = _compile_with_stats(cnf, smooth=True)
    assert stats.decisions == 0
    assert circuit.is_decomposable()
    assert circuit.is_deterministic()
    assert circuit.is_smooth()
    assert fd.model_count(circuit) == 32
    got = {
        (a[x], a[y], a[z], a[u])
        for _, a in fd.enumerate_models(circuit, [0.0] * cnf.spec.total)
    }
    assert got == set(cnf.models())

    # Mid-fixpoint empty clause () contradiction with 0 decisions.
    cnf_empty = cnf.copy()
    cnf_empty.add_clause([(y, {0}), (z, {0, 1})])
    c_empty, st_empty = _compile_with_stats(cnf_empty, smooth=True)
    assert st_empty.decisions == 0
    assert not fd.is_satisfiable(c_empty)
    assert fd.model_count(c_empty) == 0

    # Disjoint unit intersection contradiction with 0 decisions.
    cnf_disjoint = cnf.copy()
    cnf_disjoint.add_clause([(z, {0, 1})])
    c_disjoint, st_disjoint = _compile_with_stats(cnf_disjoint, smooth=True)
    assert st_disjoint.decisions == 0
    assert not fd.is_satisfiable(c_disjoint)
    assert fd.model_count(c_disjoint) == 0


def test_fd_raw_clause_normalization():
    cnf = fd.FDCnf()
    v = cnf.spec.add_var(3)
    w = cnf.spec.add_var(2)
    # Bypass add_clause: duplicate-variable literals, empty literal, and tautology.
    cnf.clauses.append(
        ((v, frozenset({0})), (v, frozenset({1})), (w, frozenset({0})))
    )
    cnf.clauses.append(((v, frozenset({0, 1})), (w, frozenset())))
    cnf.clauses.append(((v, frozenset({0, 1})), (v, frozenset({2}))))

    for heuristic in ("dynamic", "minfill", "dtree"):
        circuit, stats = _compile_with_stats(
            cnf, heuristic=heuristic, smooth=True
        )
        assert stats.decisions == 0
        assert fd.model_count(circuit) == 4
        got = {
            (a[v], a[w])
            for _, a in fd.enumerate_models(circuit, [0.0] * cnf.spec.total)
        }
        assert got == {(0, 0), (0, 1), (1, 0), (1, 1)}

    # Raw clause whose literals all normalize to empty -> UNSAT.
    cnf_unsat = fd.FDCnf()
    u = cnf_unsat.spec.add_var(3)
    cnf_unsat.clauses.append(((u, frozenset()), (u, frozenset({9}))))
    c_unsat = fd.compile_fd(cnf_unsat, smooth=True)
    assert not fd.is_satisfiable(c_unsat)
    assert fd.model_count(c_unsat) == 0

    with pytest.raises(ValueError, match="out of range"):
        cnf.add_clause([(-1, {0})])


@pytest.mark.parametrize("seed", range(15))
def test_fd_binary_equivalence_with_boolean_compiler(seed):
    import modenexus

    rng = random.Random(500 + seed)
    n = rng.randint(4, 6)
    bool_clauses = []
    fd_cnf = fd.FDCnf()
    for _ in range(n):
        fd_cnf.spec.add_var(2)

    # Include ternary clauses so compile_cnf uses DPLL rather than acyclic 2-CNF tree-DP.
    bool_clauses.append((1, 2, 3))
    fd_cnf.add_clause([(0, {1}), (1, {1}), (2, {1})])
    for _ in range(rng.randint(4, 10)):
        width = rng.choice((1, 2, 3, 3))
        vs = rng.sample(range(n), width)
        bc = []
        fc = []
        for v in vs:
            sign = rng.choice((False, True))
            bc.append((v + 1) if sign else -(v + 1))
            fc.append((v, {1} if sign else {0}))
        bool_clauses.append(tuple(bc))
        fd_cnf.add_clause(fc)

    order_zero = list(range(n))
    rng.shuffle(order_zero)
    order_one = [v + 1 for v in order_zero]

    b_snaps = []
    b_circ = modenexus.compile_cnf(
        modenexus.CNF(num_vars=n, clauses=bool_clauses),
        var_order=order_one,
        smooth=True,
        control=modenexus.CompileControl(progress=b_snaps.append),
    )
    f_circ, f_stats = _compile_with_stats(
        fd_cnf, var_order=order_zero, smooth=True
    )

    assert modenexus.model_count(b_circ) == fd.model_count(f_circ)
    assert b_snaps[-1].decisions == f_stats.decisions

    probs = {v + 1: rng.uniform(0.1, 0.9) for v in range(n)}
    b_weights = modenexus.weights_from_probs(n, probs)
    f_weights = []
    for v in range(n):
        p = probs[v + 1]
        f_weights.extend([1.0 - p, p])
    assert modenexus.wmc(b_circ, b_weights) == pytest.approx(
        fd.wmc(f_circ, f_weights), rel=1e-9
    )

    b_costs = modenexus.costs_from_probs(n, probs)
    f_costs = [-math.log(w) for w in f_weights]
    b_best, _ = modenexus.mpe(b_circ, b_costs)
    f_best, _ = fd.mpe(f_circ, f_costs)
    if math.isinf(b_best):
        assert math.isinf(f_best)
    else:
        assert b_best == pytest.approx(f_best, rel=1e-9)


@pytest.mark.parametrize("seed", range(40))
def test_fd_signed_cnf_differential_fuzzing(seed):
    rng = random.Random(1000 + seed)
    num_vars = rng.randint(4, 6)
    cnf = fd.FDCnf()
    sizes = [rng.choice((1, 2, 3, 4, 5)) for _ in range(num_vars)]
    for s in sizes:
        cnf.spec.add_var(s)

    num_clauses = rng.randint(3, 14)
    for _ in range(num_clauses):
        width = rng.choice((1, 1, 2, 2, 3))
        cvars = rng.sample(range(num_vars), min(width, num_vars))
        lits = []
        for v in cvars:
            if sizes[v] == 1:
                k = rng.choice((0, 1))
            else:
                k = rng.randint(1, sizes[v] - 1)
            lits.append((v, rng.sample(range(sizes[v]), k)))
        cnf.add_clause(lits)

    # Optional root domain restriction on 1-2 variables.
    for v in rng.sample(range(num_vars), rng.randint(0, 2)):
        if sizes[v] >= 2:
            k = rng.randint(1, sizes[v] - 1)
            cnf.add_clause([(v, rng.sample(range(sizes[v]), k))])

    mode = seed % 4
    if mode == 0:
        circuit = fd.compile_fd(cnf, heuristic="dynamic", smooth=True)
    elif mode == 1:
        circuit = fd.compile_fd(cnf, heuristic="minfill", smooth=True)
    elif mode == 2:
        circuit = fd.compile_fd(cnf, heuristic="dtree", smooth=True)
    else:
        perm = list(range(num_vars))
        rng.shuffle(perm)
        circuit = fd.compile_fd(cnf, var_order=perm, smooth=True)

    assert circuit.is_decomposable()
    assert circuit.is_deterministic()
    assert circuit.is_smooth()

    models = list(cnf.models())
    model_set = set(models)
    assert fd.model_count(circuit) == len(models)

    weights = random_fd_weights(rng, cnf.spec)
    expected_wmc = sum(model_weight(m, cnf.spec, weights) for m in models)
    assert fd.wmc(circuit, weights) == pytest.approx(expected_wmc, rel=1e-9)
    log_w = [math.log(w) for w in weights]
    if expected_wmc > 0:
        assert fd.log_wmc(circuit, log_w) == pytest.approx(
            math.log(expected_wmc), rel=1e-9
        )

    costs = [-lw for lw in log_w]
    enumerated = list(fd.enumerate_models(circuit, costs))
    assert len(enumerated) == len(models)
    enum_set = {
        tuple(a[v] for v in range(num_vars)) for _, a in enumerated
    }
    assert enum_set == model_set

    if models:
        expected_best = min(
            sum(costs[cnf.spec.mvlit(v, val)] for v, val in enumerate(m))
            for m in models
        )
        got_best, got_assign = fd.mpe(circuit, costs)
        assert got_best == pytest.approx(expected_best, rel=1e-9)
        assert tuple(got_assign[v] for v in range(num_vars)) in model_set
    else:
        assert fd.mpe(circuit, costs) == (math.inf, None)

    map_vars = rng.sample(range(num_vars), min(2, num_vars))
    map_circ = fd.compile_fd(cnf, var_order=map_vars, smooth=True)
    log_w = [math.log(w) for w in weights]
    mass = defaultdict(float)
    for m in models:
        mass[tuple(m[v] for v in map_vars)] += model_weight(
            m, cnf.spec, weights
        )
    expected_map = sorted((-math.log(v), k) for k, v in mass.items() if v > 0)
    got_map = list(fd.enumerate_map(map_circ, log_w, map_vars))
    assert len(got_map) == len(expected_map)
    for (c, a), (exp_c, exp_k) in zip(got_map, expected_map):
        assert c == pytest.approx(exp_c, rel=1e-9)
        assert tuple(a[v] for v in map_vars) == exp_k


def test_fd_conditioned_model_count_and_large_int_precision():
    rng = random.Random(202612)
    for _ in range(15):
        cnf = random_fd_cnf(rng, 5, 8)
        circuit = fd.compile_fd(cnf, smooth=True)
        models = list(cnf.models())

        ev = {
            0: rng.randrange(cnf.spec.sizes[0]),
            1: set(
                rng.sample(
                    range(cnf.spec.sizes[1]),
                    rng.randint(1, cnf.spec.sizes[1]),
                )
            ),
            2: range(0, cnf.spec.sizes[2], 2),
        }
        expected = sum(
            1
            for m in models
            if m[0] == ev[0] and m[1] in ev[1] and m[2] in ev[2]
        )
        got = fd.model_count(circuit, ev)
        assert type(got) is int
        assert got == expected
        assert fd.model_count(circuit, {}) == fd.model_count(circuit)
        assert fd.model_count(circuit, {0: set()}) == 0

    with pytest.raises(ValueError, match="out of range"):
        fd.model_count(circuit, {-1: 0})
    with pytest.raises(ValueError, match="out of range"):
        fd.model_count(circuit, {True: 0})
    with pytest.raises(ValueError, match="out of domain"):
        fd.model_count(circuit, {0: cnf.spec.sizes[0]})
    with pytest.raises(ValueError, match="out of domain"):
        fd.model_count(circuit, {0: [0, cnf.spec.sizes[0]]})
    with pytest.raises(ValueError, match="must be an int"):
        fd.model_count(circuit, {0: [True]})
    with pytest.raises(ValueError, match="int or iterable"):
        fd.model_count(circuit, {0: True})
    with pytest.raises(ValueError, match="int or iterable"):
        fd.model_count(circuit, {0: "0"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="mapping"):
        fd.model_count(circuit, [(0, 0)])  # type: ignore[arg-type]

    # > 2^53 exactness check: 31 radix-4 variables, clause requiring at least
    # one of v_1..v_30 != 0, conditioned on v_0 in {1, 2, 3}.
    big_cnf = fd.FDCnf()
    for _ in range(31):
        big_cnf.spec.add_var(4)
    big_cnf.add_clause([(v, {1, 2, 3}) for v in range(1, 31)])
    big_circ = fd.compile_fd(big_cnf, var_order=list(range(31)), smooth=True)

    exact = 3 * ((4 ** 30) - 1)
    assert exact > (1 << 61)
    got_big = fd.model_count(big_circ, {0: {1, 2, 3}})
    assert type(got_big) is int
    assert got_big == exact

    float_weights = [0.0, 1.0, 1.0, 1.0] + [1.0] * (30 * 4)
    assert int(fd.wmc(big_circ, float_weights)) != exact
