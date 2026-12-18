"""Step 2 -- MTP-style synthetic circuit generator (teacher-independent).

The project had no generator code (Stage 1 only *enumerated* H_valid), so this
module implements the construction described in the MTP paper
(arXiv:2508.10142, Circuit Decoding) with the grammar Stage 1 inferred from all
900 published circuits:

* Fixed task dimensions: 3 circuits (A, B, C), 3 inputs (x0, x1, x2).
* Inventory allocation.  The published inventory (AND, OR, NOT totals) is
  distributed over the three circuits.  ``allocation="paper"`` (default) is the
  literal reading of the paper: every AND/OR gate goes to a uniformly random
  circuit, redrawn until every circuit has at least ceil(log2(num_inputs)) = 2
  binary gates (with 6 binary gates that means exactly 2 each), and every NOT
  goes to a uniformly random circuit.  ``allocation="pool_weighted"`` draws the
  ordered allocation with probability proportional to the number of joint
  truth tables it can realise, which is what uniform sampling over H_valid
  induces (the official test set is statistically consistent with that, see
  the dataset report).
* Layered construction inside a circuit.  Start from the signal list
  [x0, x1, x2].  While gates remain, pick one of the remaining gate *instances*
  uniformly at random: a binary gate takes two distinct signals (uniformly
  chosen, kept in list order), removes them and appends ``(s_i op s_j)``; a NOT
  takes one uniformly chosen signal, removes it and appends ``(not s)``.  All
  other signals are carried forward.  Every allocated gate is used, every
  input is used exactly once, and exactly one signal remains at the end.  NOTs
  can therefore land on a leaf, an inner node or the root, and can stack.
* Printing follows the dataset format exactly (``( x[1] & ( x[0] | x[2] ) )``,
  ``( not x[0] )``), so the Stage-1 evaluator/parser applies unchanged.

Determinism: ``generate_episode(inventory, seed)`` uses ``random.Random(seed)``
only, so the same (code version, seed) always yields the same episode.
"""

from __future__ import annotations

import math
import os
import random
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
# Stage-1 model code lives next to this file (self-contained HPC bundle) or in the repo layout.
STAGE1_DIR = HERE if os.path.exists(os.path.join(HERE, "circuit_hypotheses.py")) else \
    os.path.abspath(os.path.join(HERE, "..", "..", "section2.1", "circuit"))
for p in (HERE, STAGE1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from circuit_hypotheses import (FULL, N_CIRCUITS, N_INPUTS, circuit_functions,  # noqa: E402
                                gate_allocations, leaf_mask, mask_to_str)
from circuit_evaluator import (CIRCUIT_NAMES, evaluate_joint_truth_table,  # noqa: E402
                               evaluate_truth_tables)

GENERATOR_VERSION = "mtp_circuit_v1"
INVENTORIES: List[Tuple[int, int, int]] = [(3, 3, 0), (3, 3, 1), (1, 5, 2)]   # plan section 4.2
ALLOCATION_MODES = ("paper", "pool_weighted")
MIN_BINARY_PER_CIRCUIT = math.ceil(math.log2(N_INPUTS))                      # = 2
PRIVATE_FIELDS = ["circuits_hidden", "theta_star", "truth_tables_hidden",
                  "gate_allocation_hidden"]


def inventory_dict(inv: Sequence[int]) -> Dict[str, int]:
    return {"AND": int(inv[0]), "OR": int(inv[1]), "NOT": int(inv[2])}


def inventory_tuple(components: Dict[str, int]) -> Tuple[int, int, int]:
    return (int(components.get("AND", 0)), int(components.get("OR", 0)),
            int(components.get("NOT", 0)))


def inventory_label(inv: Sequence[int]) -> str:
    return f"{inv[0]}/{inv[1]}/{inv[2]}"


# ---------------------------------------------------------------------------
# circuit AST
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Node:
    kind: str                 # "leaf" | "not" | "and" | "or"
    mask: int                 # 8-bit truth table (bit i = output on input i)
    children: tuple = ()
    var: int = -1

    def to_str(self) -> str:
        if self.kind == "leaf":
            return f"x[{self.var}]"
        if self.kind == "not":
            return f"( not {self.children[0].to_str()} )"
        op = "&" if self.kind == "and" else "|"
        return f"( {self.children[0].to_str()} {op} {self.children[1].to_str()} )"


def generate_circuit(rng: random.Random, n_and: int, n_or: int, n_not: int) -> Node:
    """One circuit by the layered MTP construction (see module docstring)."""
    assert n_and + n_or == N_INPUTS - 1, "a circuit over 3 inputs needs exactly 2 binary gates"
    signals: List[Node] = [Node("leaf", leaf_mask(b), (), b) for b in range(N_INPUTS)]
    gates = ["and"] * n_and + ["or"] * n_or + ["not"] * n_not
    while gates:
        g = gates.pop(rng.randrange(len(gates)))            # uniform over remaining gate instances
        if g == "not":
            i = rng.randrange(len(signals))
            s = signals.pop(i)
            signals.append(Node("not", s.mask ^ FULL, (s,)))
        else:
            assert len(signals) >= 2
            i, j = sorted(rng.sample(range(len(signals)), 2))
            a, b = signals[i], signals[j]
            del signals[j]
            del signals[i]
            m = (a.mask & b.mask) if g == "and" else (a.mask | b.mask)
            signals.append(Node(g, m, (a, b)))
    assert len(signals) == 1, "all binary gates used -> exactly one output signal"
    return signals[0]


# ---------------------------------------------------------------------------
# inventory allocation across the three circuits
# ---------------------------------------------------------------------------
def allocate_gates(rng: random.Random, inventory: Tuple[int, int, int],
                   mode: str = "paper") -> Tuple[Tuple[int, int, int], ...]:
    """Ordered per-circuit (and, or, not) triples that use every gate."""
    A, O, N = inventory
    if mode == "paper":
        binary = ["and"] * A + ["or"] * O
        while True:                                          # rejection: >= 2 binary gates each
            assign = [rng.randrange(N_CIRCUITS) for _ in binary]
            if all(assign.count(c) >= MIN_BINARY_PER_CIRCUIT for c in range(N_CIRCUITS)):
                break
        nots = [rng.randrange(N_CIRCUITS) for _ in range(N)]
        return tuple((sum(1 for g, c in zip(binary, assign) if g == "and" and c == cc),
                      sum(1 for g, c in zip(binary, assign) if g == "or" and c == cc),
                      nots.count(cc)) for cc in range(N_CIRCUITS))
    if mode == "pool_weighted":
        allocs = gate_allocations(inventory)
        weights = [math.prod(len(circuit_functions(*t)) for t in a) for a in allocs]
        return rng.choices(allocs, weights=weights, k=1)[0]
    raise ValueError(f"unknown allocation mode {mode!r}; choose from {ALLOCATION_MODES}")


# ---------------------------------------------------------------------------
# one episode
# ---------------------------------------------------------------------------
def generate_episode(inventory: Tuple[int, int, int], seed: int, allocation: str = "paper",
                     episode_id: Optional[str] = None,
                     extra_meta: Optional[Dict] = None) -> dict:
    """Deterministic: (inventory, seed, allocation, code version) -> episode."""
    inventory = tuple(int(v) for v in inventory)
    if inventory not in INVENTORIES:
        raise ValueError(f"inventory {inventory} is not one of the benchmark inventories {INVENTORIES}")
    rng = random.Random(seed)
    alloc = allocate_gates(rng, inventory, allocation)
    roots = [generate_circuit(rng, *alloc[c]) for c in range(N_CIRCUITS)]
    circuits = [r.to_str() for r in roots]
    theta_star = evaluate_joint_truth_table(circuits)                 # canonical path
    ast_theta = "".join(mask_to_str(r.mask) for r in roots)            # independent path
    assert theta_star == ast_theta, "AST evaluation disagrees with the canonical evaluator"
    tables = evaluate_truth_tables(circuits)
    episode = {
        "episode_id": episode_id or f"circuit_syn_{seed:08d}",
        "generator_seed": int(seed),
        "generator_version": GENERATOR_VERSION,
        "allocation_mode": allocation,
        "num_circuits": N_CIRCUITS,
        "num_inputs": N_INPUTS,
        "components": inventory_dict(inventory),
        "circuits_hidden": circuits,
        "theta_star": theta_star,
        "truth_tables_hidden": {n: tables[n] for n in CIRCUIT_NAMES},
        "gate_allocation_hidden": [list(t) for t in alloc],
        "private_fields": list(PRIVATE_FIELDS),
    }
    if extra_meta:
        episode.update(extra_meta)
    return episode


def public_view(episode: dict) -> dict:
    """What a future student may see: everything except the private fields."""
    private = set(episode.get("private_fields", PRIVATE_FIELDS))
    return {k: v for k, v in episode.items() if k not in private}
