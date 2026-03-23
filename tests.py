import pytest
from pysat.solvers import Glucose3

from satbench import SATBench, SubmitParams, hidden_data, verify_assignment


TASKS = SATBench.list_tasks("train")

# Split tasks by satisfiability for targeted testing
SAT_TASKS = [t for t in TASKS if hidden_data[t["id"]]["satisfiable"]]
UNSAT_TASKS = [t for t in TASKS if not hidden_data[t["id"]]["satisfiable"]]


def solve_sat(clauses: list[list[int]], num_vars: int) -> list[int] | None:
    """Use Glucose3 SAT solver to find a satisfying assignment."""
    solver = Glucose3()
    for clause in clauses:
        solver.add_clause(clause)
    if solver.solve():
        model = solver.get_model()
        # model is a list of signed ints: positive = true, negative = false
        assignment = [0] * num_vars
        for lit in model:
            var_idx = abs(lit) - 1
            if var_idx < num_vars:
                assignment[var_idx] = 1 if lit > 0 else 0
        solver.delete()
        return assignment
    solver.delete()
    return None


# --- Gold answer tests (reward=1.0) ---


@pytest.mark.asyncio
@pytest.mark.parametrize("task", SAT_TASKS[:10], ids=lambda t: f"sat_{t['id']}")
async def test_gold_sat(task):
    """Submit a valid SAT assignment found by a solver → reward 1.0."""
    h = hidden_data[task["id"]]
    assignment = solve_sat(h["clauses"], h["num_vars"])
    assert assignment is not None, f"Solver failed on task {task['id']} marked as SAT"

    env = SATBench(task_spec=task)
    result = await env.submit(SubmitParams(answer="SAT", assignment=assignment))
    assert result.reward == 1.0, f"Expected reward=1.0, got {result.reward}. Metadata: {result.metadata}"


@pytest.mark.asyncio
@pytest.mark.parametrize("task", UNSAT_TASKS[:10], ids=lambda t: f"unsat_{t['id']}")
async def test_gold_unsat(task):
    """Submit UNSAT for an unsatisfiable instance → reward 1.0."""
    env = SATBench(task_spec=task)
    result = await env.submit(SubmitParams(answer="UNSAT"))
    assert result.reward == 1.0, f"Expected reward=1.0, got {result.reward}. Metadata: {result.metadata}"


# --- Expected failure tests (reward=0.0) ---


@pytest.mark.asyncio
@pytest.mark.parametrize("task", SAT_TASKS[:5], ids=lambda t: f"sat_{t['id']}")
async def test_xfail_wrong_label_on_sat(task):
    """Submit UNSAT for a satisfiable instance → reward 0.0."""
    env = SATBench(task_spec=task)
    result = await env.submit(SubmitParams(answer="UNSAT"))
    assert result.reward == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("task", UNSAT_TASKS[:5], ids=lambda t: f"unsat_{t['id']}")
async def test_xfail_wrong_label_on_unsat(task):
    """Submit SAT (with dummy assignment) for an unsatisfiable instance → reward 0.0."""
    h = hidden_data[task["id"]]
    dummy = [0] * h["num_vars"]
    env = SATBench(task_spec=task)
    result = await env.submit(SubmitParams(answer="SAT", assignment=dummy))
    assert result.reward == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("task", SAT_TASKS[:5], ids=lambda t: f"sat_{t['id']}")
async def test_xfail_bad_assignment(task):
    """Submit SAT with an all-zeros assignment on a SAT instance → reward 0.0 (unless trivially satisfied)."""
    h = hidden_data[task["id"]]
    # All-zeros: unlikely to satisfy the formula
    bad_assignment = [0] * h["num_vars"]
    # Only test if all-zeros doesn't accidentally satisfy
    if not verify_assignment(h["clauses"], bad_assignment):
        env = SATBench(task_spec=task)
        result = await env.submit(SubmitParams(answer="SAT", assignment=bad_assignment))
        assert result.reward == 0.0


@pytest.mark.asyncio
async def test_xfail_missing_assignment():
    """Submit SAT without an assignment on a SAT instance → reward 0.0."""
    task = SAT_TASKS[0]
    env = SATBench(task_spec=task)
    result = await env.submit(SubmitParams(answer="SAT"))
    assert result.reward == 0.0


@pytest.mark.asyncio
async def test_xfail_wrong_length():
    """Submit SAT with wrong-length assignment → reward 0.0."""
    task = SAT_TASKS[0]
    env = SATBench(task_spec=task)
    result = await env.submit(SubmitParams(answer="SAT", assignment=[1, 0]))
    assert result.reward == 0.0


@pytest.mark.asyncio
async def test_xfail_invalid_answer():
    """Submit an invalid answer string → reward 0.0."""
    task = SAT_TASKS[0]
    env = SATBench(task_spec=task)
    result = await env.submit(SubmitParams(answer="MAYBE"))
    assert result.reward == 0.0


# --- Verification logic tests ---


def test_verify_assignment_simple():
    """Test verify_assignment on a simple example."""
    # (x1 OR NOT x2) AND (NOT x1 OR x2)
    clauses = [[1, -2], [-1, 2]]
    # x1=1, x2=1 → clause1: 1 OR 0 = T, clause2: 0 OR 1 = T → SAT
    assert verify_assignment(clauses, [1, 1]) is True
    # x1=0, x2=0 → clause1: 0 OR 1 = T, clause2: 1 OR 0 = T → SAT
    assert verify_assignment(clauses, [0, 0]) is True
    # x1=1, x2=0 → clause1: 1 OR 1 = T, clause2: 0 OR 0 = F → UNSAT
    assert verify_assignment(clauses, [1, 0]) is False


def test_verify_assignment_single_literal():
    """Single literal clause."""
    # (x1) AND (NOT x1) → UNSAT for any assignment
    clauses = [[1], [-1]]
    assert verify_assignment(clauses, [0]) is False
    assert verify_assignment(clauses, [1]) is False


def test_solver_matches_ground_truth():
    """Verify that solver results match ground truth for first 50 tasks."""
    for task in TASKS[:50]:
        h = hidden_data[task["id"]]
        assignment = solve_sat(h["clauses"], h["num_vars"])
        if h["satisfiable"]:
            assert assignment is not None, f"Task {task['id']} is SAT but solver found no solution"
            assert verify_assignment(h["clauses"], assignment), f"Solver solution doesn't satisfy task {task['id']}"
        else:
            assert assignment is None, f"Task {task['id']} is UNSAT but solver found a solution"
