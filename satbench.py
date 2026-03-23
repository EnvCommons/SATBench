import os
from typing import Optional

import pandas as pd
from pydantic import BaseModel
from openreward.environments import Environment, JSONObject, Server, TextBlock, ToolOutput, tool


# --- CNF utilities (from SATBench repo: generators/cnf_utils.py) ---


def decode(var_id: int, dims: list[int]) -> tuple[int, ...]:
    """Decode a 1-based variable ID into its multi-dimensional index."""
    var_id -= 1
    out = []
    for d in reversed(dims):
        out.append(var_id % d)
        var_id //= d
    return tuple(reversed(out))


def encode(index: tuple[int, ...], dims: list[int]) -> int:
    """Encode a multi-dimensional index into a flat integer variable ID (1-based)."""
    flat = 0
    multiplier = 1
    for i in reversed(range(len(dims))):
        flat += index[i] * multiplier
        multiplier *= dims[i]
    return flat + 1


def verify_assignment(clauses: list[list[int]], assignment: list[int]) -> bool:
    """Verify that a 0/1 assignment satisfies all DIMACS-format clauses.

    Args:
        clauses: List of clauses, each a list of DIMACS-style integer literals.
            Positive literal i means variable i is true, negative means false.
        assignment: Flat list of 0/1 values. assignment[i] is the value of variable i+1.

    Returns:
        True if every clause has at least one satisfied literal.
    """
    for clause in clauses:
        satisfied = False
        for lit in clause:
            var_idx = abs(lit) - 1  # 0-based index into assignment
            if var_idx >= len(assignment):
                # Variable out of range — clause cannot be satisfied by this literal
                continue
            val = assignment[var_idx]
            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                satisfied = True
                break
        if not satisfied:
            return False
    return True


def build_variable_table(dims: list[int], num_vars: int) -> str:
    """Build a human-readable variable ordering table."""
    lines = []
    for var_id in range(1, num_vars + 1):
        idx = decode(var_id, dims)
        idx_str = ", ".join(str(i) for i in idx)
        lines.append(f"  Position {var_id - 1} → x({idx_str})")
    return "\n".join(lines)


# --- Data loading (module level) ---

if os.path.exists("/orwd_data"):
    _df = pd.read_parquet("/orwd_data/satbench.parquet")
else:
    _df = pd.read_parquet(os.path.join(os.path.dirname(__file__), "satbench.parquet"))

_records = _df.to_dict(orient="records")

# Convert numpy arrays to plain Python types and separate hidden grading data
tasks_data: list[JSONObject] = []
hidden_data: dict[str, dict] = {}

for i, rec in enumerate(_records):
    task_id = str(i)

    # Convert numpy arrays to Python lists
    dims = [int(d) for d in rec["dims"]]
    clauses = [[int(lit) for lit in clause] for clause in rec["clauses"]]
    conditions = [str(c) for c in rec["conditions"]]

    # Store hidden grading data
    hidden_data[task_id] = {
        "clauses": clauses,
        "satisfiable": bool(rec["satisfiable"]),
        "dims": dims,
        "num_vars": int(rec["num_vars"]),
    }

    # Build task spec (visible to agent)
    tasks_data.append({
        "id": task_id,
        "scenario": str(rec["scenario"]),
        "variable_mapping": str(rec["variable_mapping"]),
        "conditions": conditions,
        "question": str(rec["question"]),
        "readable": str(rec["readable"]),
        "num_vars": int(rec["num_vars"]),
        "num_clauses": int(rec["num_clauses"]),
        "dims": dims,
    })


# --- Tool parameter model ---


class SubmitParams(BaseModel, extra="forbid"):
    answer: str
    """Your determination: "SAT" if all conditions can be satisfied, "UNSAT" if not."""

    assignment: Optional[list[int]] = None
    """If SAT: a list of num_vars integers (each 0 or 1), where position i is the
    truth value of variable i+1. Required when answer is "SAT"."""


# --- Environment class ---


class SATBench(Environment):
    def __init__(self, task_spec: JSONObject, secrets: dict[str, str] = {}):
        super().__init__(task_spec)
        self.scenario = task_spec["scenario"]
        self.variable_mapping = task_spec["variable_mapping"]
        self.conditions = task_spec["conditions"]
        self.question = task_spec["question"]
        self.readable = task_spec["readable"]
        self.num_vars = task_spec["num_vars"]
        self.num_clauses = task_spec["num_clauses"]
        self.dims = task_spec["dims"]

        # Grading data (not exposed to agent)
        h = hidden_data[task_spec["id"]]
        self._clauses = h["clauses"]
        self._satisfiable = h["satisfiable"]

    @classmethod
    def list_splits(cls) -> list[str]:
        return ["train"]

    @classmethod
    def list_tasks(cls, split: str) -> list[JSONObject]:
        if split == "train":
            return tasks_data
        return []

    def get_prompt(self) -> list[TextBlock]:
        # Number the conditions
        numbered = "\n".join(self.conditions)

        # Variable ordering table
        var_table = build_variable_table(self.dims, self.num_vars)

        prompt = f"""You are solving a Boolean satisfiability puzzle. Determine whether all conditions can be satisfied simultaneously.

## Scenario
{self.scenario}

## Conditions
{numbered}

## Question
{self.question}

## Variable Information
{self.variable_mapping}

Formula in CNF notation:
{self.readable}

## Variable Ordering (for assignment)
{var_table}

## Instructions
Analyze the conditions carefully and step by step.
- All constraints come only from the Conditions section. The Scenario provides background only.
- All variables represent independent decisions unless explicitly linked in Conditions.

If satisfiable (SAT): use the `submit` tool with answer="SAT" and provide an assignment — a list of {self.num_vars} values (0=false, 1=true), where position i gives the truth value of variable i+1.
If unsatisfiable (UNSAT): use the `submit` tool with answer="UNSAT" (no assignment needed)."""

        return [TextBlock(type="text", text=prompt)]

    @tool
    async def submit(self, params: SubmitParams) -> ToolOutput:
        """Submit your SAT/UNSAT determination. For SAT, include a satisfying variable assignment."""
        answer = params.answer.strip().upper()

        if answer not in ("SAT", "UNSAT"):
            return ToolOutput(
                blocks=[TextBlock(type="text", text="Invalid answer. Must be 'SAT' or 'UNSAT'.")],
                metadata={"error": "invalid_answer"},
                reward=0.0,
                finished=True,
            )

        predicted_sat = answer == "SAT"
        ground_truth_sat = self._satisfiable

        # Case 1: Predicted UNSAT
        if not predicted_sat:
            if not ground_truth_sat:
                return ToolOutput(
                    blocks=[TextBlock(type="text", text="Correct! The conditions are unsatisfiable.")],
                    metadata={"correct": True, "predicted": "UNSAT", "ground_truth": "UNSAT"},
                    reward=1.0,
                    finished=True,
                )
            else:
                return ToolOutput(
                    blocks=[TextBlock(type="text", text="Incorrect. The conditions are actually satisfiable.")],
                    metadata={"correct": False, "predicted": "UNSAT", "ground_truth": "SAT"},
                    reward=0.0,
                    finished=True,
                )

        # Case 2: Predicted SAT — must verify assignment
        if not ground_truth_sat:
            return ToolOutput(
                blocks=[TextBlock(type="text", text="Incorrect. The conditions are actually unsatisfiable.")],
                metadata={"correct": False, "predicted": "SAT", "ground_truth": "UNSAT"},
                reward=0.0,
                finished=True,
            )

        # Ground truth is SAT and prediction is SAT — verify assignment
        if params.assignment is None:
            return ToolOutput(
                blocks=[TextBlock(type="text", text="You claimed SAT but did not provide an assignment. Please provide an assignment list.")],
                metadata={"error": "missing_assignment", "predicted": "SAT", "ground_truth": "SAT"},
                reward=0.0,
                finished=True,
            )

        assignment = params.assignment

        if len(assignment) != self.num_vars:
            return ToolOutput(
                blocks=[TextBlock(
                    type="text",
                    text=f"Assignment length mismatch: got {len(assignment)}, expected {self.num_vars}.",
                )],
                metadata={"error": "wrong_length", "predicted": "SAT", "ground_truth": "SAT"},
                reward=0.0,
                finished=True,
            )

        if not all(v in (0, 1) for v in assignment):
            return ToolOutput(
                blocks=[TextBlock(type="text", text="Assignment values must be 0 or 1.")],
                metadata={"error": "invalid_values", "predicted": "SAT", "ground_truth": "SAT"},
                reward=0.0,
                finished=True,
            )

        if verify_assignment(self._clauses, assignment):
            return ToolOutput(
                blocks=[TextBlock(type="text", text="Correct! Your assignment satisfies all conditions.")],
                metadata={"correct": True, "predicted": "SAT", "ground_truth": "SAT", "assignment_valid": True},
                reward=1.0,
                finished=True,
            )
        else:
            return ToolOutput(
                blocks=[TextBlock(type="text", text="Incorrect. Your assignment does not satisfy all conditions.")],
                metadata={"correct": False, "predicted": "SAT", "ground_truth": "SAT", "assignment_valid": False},
                reward=0.0,
                finished=True,
            )


if __name__ == "__main__":
    Server([SATBench]).run()
