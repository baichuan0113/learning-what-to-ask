"""Step 5 -- validate one synthetic episode (plan section 7).

``validate_episode`` runs every check in a fixed order and returns

    {"accepted": bool, "reason": first failing check or None,
     "hard_failure": bool, "checks": {check name: passed}}

Hard failures are generator / hypothesis-space bugs (malformed circuit, wrong
gate counts, constant circuit, non-reproducible evaluation, theta* not in
H_valid, ...) and must never be silently accepted; the bank builder raises on
them.  Soft rejections (official-test overlap) are counted and skipped.
Duplicate handling (section 7.7) lives in the bank builder because it needs
the running set of accepted episodes.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Dict, FrozenSet, Iterable, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
# Stage-1 model code lives next to this file (self-contained HPC bundle) or in the repo layout.
STAGE1_DIR = HERE if os.path.exists(os.path.join(HERE, "circuit_hypotheses.py")) else \
    os.path.abspath(os.path.join(HERE, "..", "..", "section2.1", "circuit"))
for p in (HERE, STAGE1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from circuit_hypotheses import N_CIRCUITS, N_INPUTS, build_hypothesis_space  # noqa: E402
from circuit_evaluator import (CIRCUIT_NAMES, THETA_LEN, canonicalize_theta,  # noqa: E402
                               evaluate_joint_truth_table, evaluate_truth_tables)
from circuit_generator import (INVENTORIES, MIN_BINARY_PER_CIRCUIT, PRIVATE_FIELDS,  # noqa: E402
                               inventory_tuple)

REQUIRED_FIELDS = ["episode_id", "generator_seed", "generator_version", "num_circuits",
                   "num_inputs", "components", "circuits_hidden", "theta_star",
                   "truth_tables_hidden", "private_fields"]
TOKEN_RE = re.compile(r"^(?:\(|\)|&|\||not|x\[\d\])$")
VAR_RE = re.compile(r"^x\[(\d)\]$")

CHECK_ORDER = ["schema", "dimensions", "inventory_allowed", "circuit_structure",
               "gate_inventory", "evaluation", "truth_table_length", "truth_table_symbols",
               "non_constant", "reproducible", "stored_tables_match",
               "hypothesis_pool_membership", "official_test_overlap", "private_fields_marked"]
SOFT_CHECKS = {"official_test_overlap"}


# ---------------------------------------------------------------------------
def get_hypothesis_pool(components: Dict[str, int]) -> FrozenSet[str]:
    """Stage-1 H_valid (functionally distinct 24-bit tables) for an inventory."""
    lookups, _ = build_hypothesis_space(inventory_tuple(components))
    return frozenset(lookups)


def circuit_structure(expr: str) -> dict:
    """Syntactic checks of one circuit string under the Stage-1 grammar."""
    tokens = expr.split()
    problems: List[str] = []
    depth = 0
    for tok in tokens:
        if not TOKEN_RE.match(tok):
            problems.append(f"bad token {tok!r}")
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
            if depth < 0:
                problems.append("unbalanced parentheses")
                break
    if depth != 0:
        problems.append("unbalanced parentheses")
    var_counts = [0] * N_INPUTS
    for tok in tokens:
        m = VAR_RE.match(tok)
        if m:
            b = int(m.group(1))
            if b >= N_INPUTS:
                problems.append(f"input index {b} out of range")
            else:
                var_counts[b] += 1
    if any(c != 1 for c in var_counts):
        problems.append(f"each input must be used exactly once, got {var_counts}")
    n_and, n_or, n_not = tokens.count("&"), tokens.count("|"), tokens.count("not")
    if n_and + n_or != N_INPUTS - 1:
        problems.append(f"expected {N_INPUTS - 1} binary gates, got {n_and + n_or}")
    if n_and + n_or < MIN_BINARY_PER_CIRCUIT:
        problems.append("fewer than ceil(log2(num_inputs)) AND+OR gates")
    return {"ok": not problems, "n_and": n_and, "n_or": n_or, "n_not": n_not,
            "var_counts": var_counts, "problems": problems}


# ---------------------------------------------------------------------------
def validate_episode(episode: dict, official_test_theta: Iterable[str],
                     hypothesis_pool: Optional[FrozenSet[str]] = None) -> dict:
    official_test_theta = set(official_test_theta)
    checks: Dict[str, bool] = {}
    notes: List[str] = []

    def result():
        failed = [c for c in CHECK_ORDER if c in checks and not checks[c]]
        reason = failed[0] if failed else None
        return {"accepted": not failed, "reason": reason,
                "hard_failure": any(c not in SOFT_CHECKS for c in failed),
                "checks": checks, "notes": notes}

    # 1. schema
    checks["schema"] = all(k in episode for k in REQUIRED_FIELDS)
    if not checks["schema"]:
        notes.append(f"missing fields: {[k for k in REQUIRED_FIELDS if k not in episode]}")
        return result()
    # 2. task dimensions (plan 4.1)
    checks["dimensions"] = (episode["num_circuits"] == N_CIRCUITS and episode["num_inputs"] == N_INPUTS
                            and len(episode["circuits_hidden"]) == N_CIRCUITS)
    # 3. inventory (plan 4.2)
    inv = inventory_tuple(episode["components"])
    checks["inventory_allowed"] = inv in INVENTORIES
    if not (checks["dimensions"] and checks["inventory_allowed"]):
        return result()
    # 4. per-circuit structure (plan 7.2)
    structs = [circuit_structure(e) for e in episode["circuits_hidden"]]
    checks["circuit_structure"] = all(s["ok"] for s in structs)
    for s in structs:
        notes.extend(s["problems"])
    # 5. gate inventory exact (plan 7.1)
    tot = (sum(s["n_and"] for s in structs), sum(s["n_or"] for s in structs),
           sum(s["n_not"] for s in structs))
    checks["gate_inventory"] = tot == inv
    if tot != inv:
        notes.append(f"gate counts {tot} != inventory {inv}")
    if not checks["circuit_structure"]:
        return result()
    # 6. evaluation (plan 6, 7.4)
    try:
        theta_1 = evaluate_joint_truth_table(episode["circuits_hidden"])
        theta_2 = evaluate_joint_truth_table(episode["circuits_hidden"])
        tables = evaluate_truth_tables(episode["circuits_hidden"])
        checks["evaluation"] = True
    except Exception as e:                                   # generator / evaluator exception
        checks["evaluation"] = False
        notes.append(f"evaluation error: {e!r}")
        return result()
    checks["truth_table_length"] = len(theta_1) == THETA_LEN and all(len(t) == 8 for t in tables.values())
    checks["truth_table_symbols"] = set(theta_1) <= {"0", "1"}
    # 7. non-constant circuits (plan 7.3)
    checks["non_constant"] = all(t not in ("00000000", "11111111") for t in tables.values())
    # 8. reproducibility + stored fields (plan 7.4)
    checks["reproducible"] = theta_1 == theta_2
    try:
        stored = canonicalize_theta(episode["theta_star"])
    except ValueError:
        stored = None
    checks["stored_tables_match"] = (stored == theta_1 and
                                     all(episode["truth_tables_hidden"].get(n) == tables[n]
                                         for n in CIRCUIT_NAMES))
    # 9. hypothesis-space membership (plan 7.5) -- generator / H_valid consistency
    pool = hypothesis_pool if hypothesis_pool is not None else get_hypothesis_pool(episode["components"])
    checks["hypothesis_pool_membership"] = theta_1 in pool
    # 10. official-test leakage (plan 7.6)
    checks["official_test_overlap"] = theta_1 not in official_test_theta
    # 11. hidden fields explicitly private
    checks["private_fields_marked"] = set(PRIVATE_FIELDS) <= set(episode["private_fields"])
    return result()
