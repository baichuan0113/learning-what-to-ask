"""Step 4 -- canonical simulator-side truth-table evaluation.

Stage 1 and Stage 2 must share exactly ONE truth-table implementation.  The
trusted implementation is Stage 1's ``circuit_hypotheses.eval_symbolic``
(section2.1/circuit), which was validated against all 300 official
``circuit_joint_lookup`` strings.  This module wraps it, pins the input order,
and adds the assertions required by the Stage-2 plan (section 6).

Conventions (unchanged from Stage 1):
    input row index      i = 4*x0 + 2*x1 + x2   (x0 is the most significant bit)
    per-circuit table    outputs on 000, 001, 010, 011, 100, 101, 110, 111
    joint table theta*   A[8 bits] | B[8 bits] | C[8 bits]   (circuit-major)
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
# Stage-1 model code lives next to this file (self-contained HPC bundle) or in the repo layout.
STAGE1_DIR = HERE if os.path.exists(os.path.join(HERE, "circuit_hypotheses.py")) else \
    os.path.abspath(os.path.join(HERE, "..", "..", "section2.1", "circuit"))
if STAGE1_DIR not in sys.path:
    sys.path.insert(0, STAGE1_DIR)

from circuit_hypotheses import N_CIRCUITS, N_INPUTS, N_ROWS, eval_symbolic  # noqa: E402

CIRCUIT_NAMES = ["A", "B", "C"]
INPUT_ORDER = [format(i, f"0{N_INPUTS}b") for i in range(N_ROWS)]  # '000' ... '111'
THETA_LEN = N_CIRCUITS * N_ROWS                                     # 24


def canonicalize_theta(s: str) -> str:
    """Normalise a joint lookup string to exactly one canonical 24-bit string."""
    s = "".join(str(s).split())
    if len(s) != THETA_LEN or (set(s) - {"0", "1"}):
        raise ValueError(f"not a canonical {THETA_LEN}-bit truth table: {s!r}")
    return s


def evaluate_circuit(expr: str) -> str:
    """8-bit truth table of one symbolic circuit, in INPUT_ORDER."""
    bits = eval_symbolic(expr)
    assert len(bits) == N_ROWS, (expr, bits)
    assert set(bits) <= {"0", "1"}, (expr, bits)
    return bits


def evaluate_truth_tables(circuits: Sequence[str]) -> Dict[str, str]:
    """{'A': 8 bits, 'B': 8 bits, 'C': 8 bits}."""
    assert len(circuits) == N_CIRCUITS, f"expected {N_CIRCUITS} circuits, got {len(circuits)}"
    return {name: evaluate_circuit(expr) for name, expr in zip(CIRCUIT_NAMES, circuits)}


def evaluate_joint_truth_table(circuits: Sequence[str]) -> str:
    """The canonical theta* = A_bits + B_bits + C_bits (plan section 6)."""
    tables = evaluate_truth_tables(circuits)
    A_bits, B_bits, C_bits = (tables[n] for n in CIRCUIT_NAMES)
    assert len(A_bits) == 8
    assert len(B_bits) == 8
    assert len(C_bits) == 8
    theta_star = A_bits + B_bits + C_bits
    assert len(theta_star) == 24
    assert set(theta_star) <= {"0", "1"}
    return theta_star
