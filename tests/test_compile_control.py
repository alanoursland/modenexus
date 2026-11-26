from types import SimpleNamespace

import pytest

from modenexus import (
    CNF,
    CompilationBudgetExceeded,
    CompilationCancelled,
    CompileControl,
    Planner,
    SystemModel,
    compile_cnf,
    fd,
    iff,
    xor,
)
from modenexus import compile_control


def test_boolean_compile_reports_final_stats():
    snapshots = []
    circuit = compile_cnf(
        CNF(3, [(1, 2), (-1, 3)]),
        smooth=True,
        control=CompileControl(
            progress=snapshots.append, progress_interval=0.0
        ),
    )
    final = snapshots[-1]
    assert final.complete
    assert final.nodes == len(circuit)
    assert final.decisions > 0
    assert final.cache_entries > 0


def test_compile_can_be_cancelled_cooperatively():
    with pytest.raises(CompilationCancelled) as exc:
        compile_cnf(
            CNF(2, [(1, 2)]),
            control=CompileControl(cancel=lambda: True),
        )
    assert not exc.value.stats.complete
    assert exc.value.stats.nodes == 0


def test_fd_compile_honors_node_budget():
    cnf = fd.FDCnf()
    for _ in range(5):
        cnf.spec.add_var(3)
    cnf.add_clause((v, {0, 1}) for v in range(5))
    with pytest.raises(CompilationBudgetExceeded) as exc:
        fd.compile_fd(cnf, control=CompileControl(max_nodes=2))
    assert exc.value.stats.nodes > 2


def test_high_level_compilers_forward_controls():
    m = SystemModel()
    m.mode("mode", ("ok", "bad"), (0.9, 0.1))
    with pytest.raises(CompilationCancelled):
        m.compile(control=CompileControl(cancel=lambda: True))

    planner = Planner()
    planner.mode("mode", ("ok", "bad"))
    planner.transition("mode", "ok", "bad")
    with pytest.raises(CompilationCancelled):
        planner.compile(1, control=CompileControl(cancel=lambda: True))


def folded_xor_model(size):
    model = SystemModel()
    modes = [
        model.mode(f"v{i}", ("ok", "so", "sc"), (0.98, 0.01, 0.01))
        for i in range(size)
    ]
    flags = [model.bool(f"f{i}") for i in range(size)]
    for mode, flag in zip(modes, flags):
        model.add(iff(flag, mode != "sc"))
    parity = flags[0]
    for flag in flags[1:]:
        parity = xor(parity, flag)
    model.add(parity)
    return model


def test_cancel_during_formula_expansion_leaves_model_reusable(monkeypatch):
    model = folded_xor_model(24)
    initial_sizes = model.cnf.spec.sizes.copy()
    snapshots = []
    clauses_added = 0
    add_clause = fd.FDCnf.add_clause

    def count_clause(cnf, literals):
        nonlocal clauses_added
        add_clause(cnf, literals)
        clauses_added += 1

    monkeypatch.setattr(fd.FDCnf, "add_clause", count_clause)
    with pytest.raises(CompilationCancelled) as exc:
        model.compile(
            control=CompileControl(
                cancel=lambda: clauses_added >= 10,
                progress=snapshots.append,
                progress_interval=0,
            )
        )
    assert exc.value.stats.phase == "expand"
    assert exc.value.stats.nodes == 0
    assert not exc.value.stats.complete
    assert all(s.phase == "expand" and not s.complete for s in snapshots)
    assert len(snapshots) > 1
    assert model.cnf.spec.sizes == initial_sizes
    assert model.cnf.clauses == []

    snapshots.clear()
    retry = model.compile(
        control=CompileControl(
            progress=snapshots.append,
            progress_interval=0,
            cancel=lambda: len(snapshots) >= 5000
            and snapshots[-1].phase == "expand",
        )
    )
    fresh = folded_xor_model(24).compile()
    assert retry.circuit.spec.sizes == fresh.circuit.spec.sizes
    assert retry.log_evidence({}) == pytest.approx(fresh.log_evidence({}))
    assert model.cnf.spec.sizes == initial_sizes
    assert model.cnf.clauses == []
    assert snapshots[0].phase == "expand"
    assert snapshots[-1].phase == "compile"
    assert snapshots[-1].complete
    assert snapshots[-1].nodes == len(retry.circuit)


@pytest.mark.parametrize("limits", [{"timeout_seconds": 5}, {"deadline": 105}])
def test_formula_expansion_counts_toward_time_budget(monkeypatch, limits):
    model = folded_xor_model(8)
    clock = SimpleNamespace(now=100)
    monkeypatch.setattr(
        compile_control, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    add_clause = fd.FDCnf.add_clause

    def slow_clause(cnf, literals):
        add_clause(cnf, literals)
        clock.now += 1

    monkeypatch.setattr(fd.FDCnf, "add_clause", slow_clause)
    with pytest.raises(CompilationBudgetExceeded) as exc:
        model.compile(control=CompileControl(**limits))
    assert exc.value.stats.phase == "expand"
    assert exc.value.stats.elapsed_seconds == pytest.approx(5)
    assert not exc.value.stats.complete
