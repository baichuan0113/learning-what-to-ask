"""Hypothesis space for the MTP ``circuit_decoding`` task (Section 2.1).

Every dataset episode publishes a gate inventory (``components``: how many
AND / OR / NOT gates the three hidden circuits use in total) but hides the
circuits themselves.  The latent variable of the experiment is the *joint
24-bit truth table* theta = (tau_A, tau_B, tau_C); this module enumerates the
set H_valid of all joint truth tables that some circuit collection with the
published inventory can realise, exactly as the research plan prescribes
(sections 10-11, 40-43 of circuit_decoding_elbo_eig_experiment.md).

Circuit grammar (inferred from all 900 circuits in the dataset, see the
report): one circuit = a binary tree whose leaves are one copy each of
x[0], x[1], x[2] in any order (so exactly two binary gates per circuit),
each binary gate is AND or OR, and NOT gates may sit on any node (leaf,
inner node or root; stacking allowed).  Both tree shapes
``((a op b) op c)`` and ``(a op (b op c))`` occur.

Conventions: the truth-table row index is i = 4*x0 + 2*x1 + x2 (x0 is the
most significant bit), so ``circuit_joint_lookup[8*c + i]`` is the output of
circuit c on input i.  Actions are indexed a = 8*c + i in the same order.
"""

from __future__ import annotations

import functools
import itertools
import json
import os
import sys
from typing import Dict, FrozenSet, List, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

N_INPUTS = 3
N_CIRCUITS = 3
N_ROWS = 2 ** N_INPUTS                    # 8 inputs per circuit
N_ACTIONS = N_CIRCUITS * N_ROWS           # 24 (circuit, input) queries
FULL = (1 << N_ROWS) - 1                  # all-ones 8-bit mask
BINARY_GATES_PER_CIRCUIT = N_INPUTS - 1   # 2


# ---------------------------------------------------------------------------
# Truth tables as 8-bit masks (bit i = output on input i)
# ---------------------------------------------------------------------------
def leaf_mask(b: int) -> int:
    """Mask of input variable x_b (x0 = MSB of the row index)."""
    m = 0
    for i in range(N_ROWS):
        if (i >> (N_INPUTS - 1 - b)) & 1:
            m |= 1 << i
    return m


def mask_to_str(m: int) -> str:
    return "".join(str((m >> i) & 1) for i in range(N_ROWS))


def str_to_mask(s: str) -> int:
    return sum(int(ch) << i for i, ch in enumerate(s))


def eval_symbolic(expr: str) -> str:
    """Evaluate a dataset circuit string ('( x[1] & ( x[0] | x[2] ) )') to
    its 8-bit truth-table string (checklist: symbolic circuits must
    reproduce ``circuit_joint_lookup``)."""
    out = []
    for i in range(N_ROWS):
        x = [(i >> (N_INPUTS - 1 - b)) & 1 for b in range(N_INPUTS)]
        out.append(str(int(bool(eval(expr, {"__builtins__": {}}, {"x": x})))))
    return "".join(out)


# ---------------------------------------------------------------------------
# Single-circuit function sets
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def circuit_functions(n_and: int, n_or: int, n_not: int) -> FrozenSet[int]:
    """All 8-bit functions realisable by ONE circuit with exactly
    (n_and, n_or, n_not) gates under the grammar above."""
    assert n_and + n_or == BINARY_GATES_PER_CIRCUIT
    leaves = [leaf_mask(b) for b in range(N_INPUTS)]
    gate_seqs = set(itertools.permutations(["&"] * n_and + ["|"] * n_or))

    def app(op, x, y):
        return (x & y) if op == "&" else (x | y)

    def neg(v, k):
        return (v ^ FULL) if (k % 2) else v

    funcs = set()
    for perm in itertools.permutations(range(N_INPUTS)):
        L = [leaves[p] for p in perm]
        for ops in gate_seqs:
            # NOT placement: multiset of size n_not over the 5 nodes
            # (3 leaves, inner gate, root gate); stacking allowed.
            for place in itertools.combinations_with_replacement(range(5), n_not):
                cnt = [0] * 5
                for p in place:
                    cnt[p] += 1
                l = [neg(L[k], cnt[k]) for k in range(3)]
                # shape L: ((l0 op0 l1) op1 l2); shape R: (l0 op1 (l1 op0 l2))
                inner = neg(app(ops[0], l[0], l[1]), cnt[3])
                funcs.add(neg(app(ops[1], inner, l[2]), cnt[4]))
                inner = neg(app(ops[0], l[1], l[2]), cnt[3])
                funcs.add(neg(app(ops[1], l[0], inner), cnt[4]))
    return frozenset(funcs)


# ---------------------------------------------------------------------------
# Joint hypothesis space for a published inventory
# ---------------------------------------------------------------------------
def inventory_key(components: Dict[str, int]) -> Tuple[int, int, int]:
    return (int(components.get("AND", 0)), int(components.get("OR", 0)),
            int(components.get("NOT", 0)))


def gate_allocations(key: Tuple[int, int, int]) -> List[Tuple[Tuple[int, int, int], ...]]:
    """Ordered per-circuit (and, or, not) triples consistent with the totals."""
    A, O, N = key
    assert A + O == BINARY_GATES_PER_CIRCUIT * N_CIRCUITS, key
    allocs = []
    for ands in itertools.product(range(BINARY_GATES_PER_CIRCUIT + 1), repeat=N_CIRCUITS):
        if sum(ands) != A:
            continue
        for nots in itertools.product(range(N + 1), repeat=N_CIRCUITS):
            if sum(nots) != N:
                continue
            allocs.append(tuple((a, BINARY_GATES_PER_CIRCUIT - a, n)
                                for a, n in zip(ands, nots)))
    return allocs


@functools.lru_cache(maxsize=None)
def build_hypothesis_space(key: Tuple[int, int, int]):
    """Returns (lookups, predictions):
       lookups     list[str]  of K distinct 24-bit joint truth tables (sorted)
       predictions np.uint8   (K, 24) with predictions[k, 8*c + i] = output of
                              circuit c of hypothesis k on input i.
    Functionally equivalent circuit collections are merged (dedup on the
    joint table), so the categorical posterior never splits mass across
    syntactic variants of the same function."""
    joint = set()
    for alloc in gate_allocations(key):
        sets = [circuit_functions(*c) for c in alloc]
        joint.update(itertools.product(*sets))
    lookups = sorted("".join(mask_to_str(m) for m in combo) for combo in joint)
    pred = np.array([[int(ch) for ch in s] for s in lookups], dtype=np.uint8)
    return lookups, pred


# ---------------------------------------------------------------------------
# Dataset loading + validation
# ---------------------------------------------------------------------------
_MANIFEST_CANDIDATES = [
    os.path.join(HERE, "data", "circuit_decoding", "official_test_manifest.json"),      # HPC bundle
    os.path.join(HERE, "..", "..", "stage2", "circuit", "data", "circuit_decoding",
                 "official_test_manifest.json"),                                        # repo layout
]
_OFFICIAL_ROWS: List[dict] | None = None


def find_official_manifest() -> str:
    """Path of the frozen Stage-2 manifest (env MTP_OFFICIAL_MANIFEST wins)."""
    for p in [os.environ.get("MTP_OFFICIAL_MANIFEST", "")] + _MANIFEST_CANDIDATES:
        if p and os.path.exists(p):
            return os.path.abspath(p)
    raise FileNotFoundError("official_test_manifest.json not found; set MTP_OFFICIAL_MANIFEST "
                            "or run stage2/circuit/official_test_manifest.py (needs internet)")


def official_rows() -> List[dict]:
    """The 300 official circuit_decoding rows as HF-style dicts
    ({'key', 'controller': {...}}).  Source: the Hugging Face dataset when it is
    reachable and MTP_OFFLINE is unset; otherwise the frozen Stage-2 manifest,
    which carries the same fields.  Either way the rows are identical."""
    global _OFFICIAL_ROWS
    if _OFFICIAL_ROWS is not None:
        return _OFFICIAL_ROWS
    rows = None
    if not os.environ.get("MTP_OFFLINE"):
        try:
            from datasets import load_dataset
            ds = load_dataset("arianhosseini/mt_puzzles", "circuit_decoding")["test"]
            rows = [ds[i] for i in range(len(ds))]
        except Exception as e:                       # no package / no network / no cache
            print(f"[circuit_hypotheses] HF dataset unavailable ({type(e).__name__}); "
                  f"using the frozen official manifest", file=sys.stderr)
    if rows is None:
        with open(find_official_manifest()) as f:
            m = json.load(f)
        rows = [{"key": r["key"],
                 "controller": {"num_circuits": r.get("num_circuits", N_CIRCUITS),
                                "num_inputs": r.get("num_inputs", N_INPUTS),
                                "truth_table_length": r.get("truth_table_length", N_ACTIONS),
                                "avg_reveals": r.get("avg_reveals", float("nan")),
                                "components": r["components"],
                                "circuit_joint_lookup": r["theta_star"],
                                "circuits": r["circuits"]}} for r in m["rows"]]
    _OFFICIAL_ROWS = rows
    return rows


def load_episodes(limit: int | None = None) -> List[dict]:
    """All 300 circuit_decoding rows -> episode dicts.  Hidden information
    (theta_star / circuits) is kept only for the simulator + evaluator."""
    ds = official_rows()
    n = len(ds) if limit is None else min(limit, len(ds))
    episodes = []
    for i in range(n):
        row = ds[i]
        c = row["controller"]
        assert c["num_circuits"] == N_CIRCUITS and c["num_inputs"] == N_INPUTS
        key = inventory_key(c["components"])
        lookups, pred = build_hypothesis_space(key)
        truth = c["circuit_joint_lookup"]
        # checklist: symbolic circuits reproduce the published joint lookup
        assert "".join(eval_symbolic(e) for e in c["circuits"]) == truth, i
        # checklist: ground truth must be in the valid hypothesis pool
        idx = {s: k for k, s in enumerate(lookups)}
        if truth not in idx:
            raise RuntimeError(f"episode {i} (key {row['key']}): ground truth "
                               f"{truth} not in hypothesis pool {key}")
        episodes.append({
            "row_idx": i, "key": int(row["key"]), "inventory": key,
            "theta_star_idx": idx[truth],
            "theta_star": np.array([int(ch) for ch in truth], dtype=np.uint8),
            "avg_reveals": float(c["avg_reveals"]),
        })
    return episodes


if __name__ == "__main__":
    import time
    for key in [(3, 3, 0), (3, 3, 1), (1, 5, 2)]:
        t0 = time.time()
        lookups, pred = build_hypothesis_space(key)
        print(f"inventory AND={key[0]} OR={key[1]} NOT={key[2]}: K={len(lookups)} "
              f"joint hypotheses, {len(gate_allocations(key))} gate allocations "
              f"({time.time()-t0:.1f}s)")
        for alloc in sorted(set(itertools.chain.from_iterable(gate_allocations(key)))):
            print(f"    single-circuit functions with (and,or,not)={alloc}: "
                  f"{len(circuit_functions(*alloc))}")
    t0 = time.time()
    eps = load_episodes()
    print(f"\nloaded + validated {len(eps)} episodes in {time.time()-t0:.1f}s "
          f"(all ground truths found in their pools)")
    from collections import Counter
    print("episodes per inventory:", Counter(e["inventory"] for e in eps))


# ---------------------------------------------------------------------------
# Decoding truth tables back to gate expressions (inspection only)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def circuit_expressions(n_and: int, n_or: int, n_not: int) -> Dict[str, List[str]]:
    """{8-bit table string: [expression strings]} for one circuit with exactly
    (n_and, n_or, n_not) gates -- the same enumeration as circuit_functions,
    but keeping the symbolic form of every syntactic variant."""
    leaves = [leaf_mask(b) for b in range(N_INPUTS)]
    names = [f"x[{b}]" for b in range(N_INPUTS)]
    gate_seqs = set(itertools.permutations(["&"] * n_and + ["|"] * n_or))

    def app(op, x, y):
        return (x & y) if op == "&" else (x | y)

    def neg(v, k):
        return (v ^ FULL) if (k % 2) else v

    def sneg(s, k):
        for _ in range(k):
            s = f"( not {s} )"
        return s

    out: Dict[str, List[str]] = {}
    for perm in itertools.permutations(range(N_INPUTS)):
        L = [leaves[p] for p in perm]
        S = [names[p] for p in perm]
        for ops in gate_seqs:
            for place in itertools.combinations_with_replacement(range(5), n_not):
                cnt = [0] * 5
                for p in place:
                    cnt[p] += 1
                l = [neg(L[k], cnt[k]) for k in range(3)]
                s = [sneg(S[k], cnt[k]) for k in range(3)]
                for shape in ("L", "R"):
                    if shape == "L":
                        inner = neg(app(ops[0], l[0], l[1]), cnt[3])
                        root = neg(app(ops[1], inner, l[2]), cnt[4])
                        si = sneg(f"( {s[0]} {ops[0]} {s[1]} )", cnt[3])
                        sr = sneg(f"( {si} {ops[1]} {s[2]} )", cnt[4])
                    else:
                        inner = neg(app(ops[0], l[1], l[2]), cnt[3])
                        root = neg(app(ops[1], l[0], inner), cnt[4])
                        si = sneg(f"( {s[1]} {ops[0]} {s[2]} )", cnt[3])
                        sr = sneg(f"( {s[0]} {ops[1]} {si} )", cnt[4])
                    out.setdefault(mask_to_str(root), [])
                    if sr not in out[mask_to_str(root)]:
                        out[mask_to_str(root)].append(sr)
    return out


def decode_joint(lookup: str, key: Tuple[int, int, int]):
    """All (allocation, [expressions for A], [for B], [for C]) that realise a
    24-bit joint table under inventory `key`.  Empty list -> not in H_valid."""
    blocks = [lookup[8 * c: 8 * c + 8] for c in range(N_CIRCUITS)]
    found = []
    for alloc in gate_allocations(key):
        exprs = [circuit_expressions(*alloc[c]).get(blocks[c]) for c in range(N_CIRCUITS)]
        if all(exprs):
            found.append((alloc, exprs))
    return found
