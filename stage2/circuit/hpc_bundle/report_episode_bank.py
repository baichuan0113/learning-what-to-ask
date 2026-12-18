"""Dataset report for an episode bank (plan section 12) + distribution audit.

``build_report`` returns a JSON-serialisable dict with counts, per-inventory
statistics, leakage checks, structural / circuit validity counts, split sizes,
and an audit that compares the bank's gate-allocation and NOT-placement
statistics with the official 300 episodes and with the expectation under
uniform sampling over the Stage-1 pool H_valid.  ``render_markdown`` writes
the same content as ``dataset_report.md``.
"""

from __future__ import annotations

import math
import os
import re
import sys
from collections import Counter, defaultdict
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
# Stage-1 model code lives next to this file (self-contained HPC bundle) or in the repo layout.
STAGE1_DIR = HERE if os.path.exists(os.path.join(HERE, "circuit_hypotheses.py")) else \
    os.path.abspath(os.path.join(HERE, "..", "..", "section2.1", "circuit"))
for p in (HERE, STAGE1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from circuit_hypotheses import build_hypothesis_space, circuit_functions, gate_allocations  # noqa: E402
from circuit_generator import INVENTORIES, inventory_label, inventory_tuple  # noqa: E402
from validate_episode import CHECK_ORDER  # noqa: E402


# ---------------------------------------------------------------------------
# per-episode structural descriptors
# ---------------------------------------------------------------------------
def allocation_type(circuits: List[str]) -> str:
    return str(tuple(sorted((e.count("&"), e.count("|"), e.count("not")) for e in circuits)))


def shape(expr: str) -> str:
    return re.sub(r"x\[\d\]", "v", expr)


def not_targets(expr: str) -> Counter:
    c = Counter()
    for m in re.finditer(r"not (\S)", expr):
        c["leaf" if m.group(1) == "x" else "subtree"] += 1
    return c


def pool_expectation(inv) -> Dict[str, float]:
    """Allocation-type frequencies implied by uniform sampling over H_valid
    (raw product of per-circuit function counts, before dedup)."""
    raw = Counter()
    for a in gate_allocations(tuple(inv)):
        raw[str(tuple(sorted(a)))] += math.prod(len(circuit_functions(*t)) for t in a)
    tot = sum(raw.values())
    return {k: v / tot for k, v in raw.items()}


def distribution_audit(episodes: List[dict], manifest: dict) -> dict:
    audit = {}
    bank_by_inv = defaultdict(list)
    for e in episodes:
        bank_by_inv[inventory_label(inventory_tuple(e["components"]))].append(e["circuits_hidden"])
    off_by_inv = defaultdict(list)
    for row in manifest["rows"]:
        off_by_inv[inventory_label(inventory_tuple(row["components"]))].append(row["circuits"])
    for inv in INVENTORIES:
        lab = inventory_label(inv)
        bank, off = bank_by_inv.get(lab, []), off_by_inv.get(lab, [])
        exp = pool_expectation(inv)
        b_alloc = Counter(allocation_type(c) for c in bank)
        o_alloc = Counter(allocation_type(c) for c in off)
        types = sorted(set(exp) | set(b_alloc) | set(o_alloc), key=lambda t: -exp.get(t, 0))
        b_not, o_not = Counter(), Counter()
        for c in bank:
            for e in c:
                b_not.update(not_targets(e))
        for c in off:
            for e in c:
                o_not.update(not_targets(e))
        audit[lab] = {
            "n_bank": len(bank), "n_official": len(off),
            "allocation_types": [{"type": t,
                                  "bank": (b_alloc[t] / len(bank)) if bank else None,
                                  "official": (o_alloc[t] / len(off)) if off else None,
                                  "uniform_over_pool": exp.get(t, 0.0)} for t in types],
            "not_on_leaf_fraction": {
                "bank": (b_not["leaf"] / sum(b_not.values())) if sum(b_not.values()) else None,
                "official": (o_not["leaf"] / sum(o_not.values())) if sum(o_not.values()) else None},
            "distinct_shapes_bank": len({shape(e) for c in bank for e in c}),
            "distinct_shapes_official": len({shape(e) for c in off for e in c}),
        }
    return audit


# ---------------------------------------------------------------------------
def build_report(bank_name: str, config: dict, gen_stats: dict, splits: Dict[str, List[dict]],
                 validations: List[dict], manifest: dict) -> dict:
    episodes = [e for s in splits.values() for e in s]
    official = set(manifest["theta_stars"])

    per_inv = {}
    for inv in INVENTORIES:
        lab = inventory_label(inv)
        eps = [e for e in episodes if inventory_tuple(e["components"]) == inv]
        thetas = Counter(e["theta_star"] for e in eps)
        pool_size = len(build_hypothesis_space(inv)[0])
        off_in_inv = sum(1 for r in manifest["rows"] if inventory_tuple(r["components"]) == inv)
        per_inv[lab] = {
            "accepted_episodes": len(eps),
            "unique_theta": len(thetas),
            "duplicate_truth_table_episodes": len(eps) - len(thetas),
            "max_episodes_per_theta": max(thetas.values()) if thetas else 0,
            "fraction_of_bank": (len(eps) / len(episodes)) if episodes else 0.0,
            "pool_size_H_valid": pool_size,
            "official_tables_in_pool": off_in_inv,
            "max_unique_available": pool_size - off_in_inv,
            "generation": gen_stats["per_inventory"].get(lab, {}),
        }

    # leakage
    split_thetas = {s: {e["theta_star"] for e in eps} for s, eps in splits.items()}
    leakage = {"official_test_theta_overlap": len({e["theta_star"] for e in episodes} & official)}
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            leakage[f"{names[i]}/{names[j]}_theta_overlap"] = len(split_thetas[names[i]] & split_thetas[names[j]])

    # structural validity, aggregated over every validated candidate
    check_failures = {c: sum(1 for v in validations if v["checks"].get(c) is False) for c in CHECK_ORDER}
    structural = {
        "invalid_gate_inventory": check_failures["gate_inventory"],
        "invalid_truth_table_length": check_failures["truth_table_length"],
        "invalid_symbols": check_failures["truth_table_symbols"],
        "hypothesis_pool_membership_failures": check_failures["hypothesis_pool_membership"],
        "malformed_circuit_count": check_failures["circuit_structure"],
        "constant_circuit_rejections": check_failures["non_constant"],
        "non_reproducible_evaluations": check_failures["reproducible"] + check_failures["stored_tables_match"],
        "generator_exceptions": gen_stats["generator_exceptions"] + check_failures["evaluation"],
        "all_check_failure_counts": check_failures,
    }

    split_summary = {}
    for s, eps in splits.items():
        split_summary[s] = {
            "episodes": len(eps),
            "unique_theta": len(split_thetas[s]),
            "per_inventory_episodes": dict(Counter(inventory_label(inventory_tuple(e["components"])) for e in eps)),
            "per_inventory_unique_theta": {lab: len({e["theta_star"] for e in eps
                                                     if inventory_label(inventory_tuple(e["components"])) == lab})
                                           for lab in per_inv},
        }

    return {
        "bank_name": bank_name,
        "config": config,
        "counts": {
            "total_generated_candidates": gen_stats["candidates"],
            "accepted_episodes": len(episodes),
            "rejected_candidates": gen_stats["candidates"] - len(episodes),
            "rejection_reasons": dict(gen_stats["rejection_reasons"]),
            "unique_theta_total": len({e["theta_star"] for e in episodes}),
            "hard_failures": gen_stats["hard_failures"],
        },
        "per_inventory": per_inv,
        "leakage": leakage,
        "structural_validity": structural,
        "splits": split_summary,
        "distribution_audit": distribution_audit(episodes, manifest),
        "official_manifest": {"num_rows": manifest["num_rows"],
                              "unique_theta_count": manifest["unique_theta_count"],
                              "manifest_sha256": manifest["manifest_sha256"]},
    }


# ---------------------------------------------------------------------------
def _pct(x):
    return "–" if x is None else f"{100 * x:.1f} %"


def render_markdown(r: dict) -> str:
    L = []
    P = L.append
    cfg = r["config"]
    P(f"# Dataset report — episode bank `{r['bank_name']}`\n")
    P(f"Generated with `generate_episode_bank.py` (generator `{cfg['generator_version']}`, "
      f"allocation mode `{cfg['allocation']}`, base seed {cfg['seed']}, unique_theta = {cfg['unique_theta']}, "
      f"target {cfg['n_target']} episodes, inventory weights {cfg['inventory_weights']}, "
      f"split ratios {cfg['split_ratios']} with split seed {cfg['split_seed']}); "
      f"git commit `{cfg['created_with_git_commit']}`, Python {cfg['python_version']}; "
      f"official exclusion set sha256 `{r['official_manifest']['manifest_sha256'][:16]}…` "
      f"({r['official_manifest']['num_rows']} rows, {r['official_manifest']['unique_theta_count']} unique tables).\n")

    c = r["counts"]
    P("## Counts\n")
    P("| quantity | value |\n|---|---|")
    P(f"| total generated candidates | {c['total_generated_candidates']} |")
    P(f"| accepted episodes | {c['accepted_episodes']} |")
    P(f"| rejected candidates | {c['rejected_candidates']} |")
    for k, v in sorted(c["rejection_reasons"].items()):
        P(f"| &nbsp;&nbsp;rejected: {k} | {v} |")
    P(f"| unique theta* in bank | {c['unique_theta_total']} |")
    P(f"| hard failures (generator / pool mismatch) | {c['hard_failures']} |")

    P("\n## Per inventory (AND/OR/NOT)\n")
    P("| inventory | accepted | unique theta* | duplicate-table episodes | max episodes per theta* | fraction | \\|H_valid\\| | official tables | max unique available | candidates | rejected: official overlap | rejected: duplicate theta* | rejected: duplicate program |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for lab, d in r["per_inventory"].items():
        g = d["generation"]
        P(f"| {lab} | {d['accepted_episodes']} | {d['unique_theta']} | {d['duplicate_truth_table_episodes']} | "
          f"{d['max_episodes_per_theta']} | {_pct(d['fraction_of_bank'])} | {d['pool_size_H_valid']} | "
          f"{d['official_tables_in_pool']} | {d['max_unique_available']} | {g.get('candidates', 0)} | "
          f"{g.get('official_overlap_rejections', 0)} | {g.get('duplicate_theta_rejections', 0)} | "
          f"{g.get('duplicate_symbolic_rejections', 0)} |")
    short = {lab: d["generation"].get("shortfall", 0) for lab, d in r["per_inventory"].items()
             if d["generation"].get("shortfall", 0)}
    if short:
        stalled = [lab for lab, d in r["per_inventory"].items() if d["generation"].get("stalled")]
        P(f"\nShortfall against target, recorded rather than fabricated: {short}"
          + (f"; generation stalled (program space exhausted) for {stalled}" if stalled else ""))

    P("\n## Leakage\n")
    P("| check | overlap |\n|---|---|")
    for k, v in r["leakage"].items():
        P(f"| {k} | {v} |")

    s = r["structural_validity"]
    P("\n## Structural validity (over every validated candidate)\n")
    P("| check | count |\n|---|---|")
    for k in ["invalid_gate_inventory", "invalid_truth_table_length", "invalid_symbols",
              "hypothesis_pool_membership_failures", "malformed_circuit_count",
              "constant_circuit_rejections", "non_reproducible_evaluations", "generator_exceptions"]:
        P(f"| {k} | {s[k]} |")

    P("\n## Splits (assigned by theta*, stratified by inventory)\n")
    P("| split | episodes | unique theta* | episodes per inventory | unique theta* per inventory |")
    P("|---|---|---|---|---|")
    for name, d in r["splits"].items():
        P(f"| {name} | {d['episodes']} | {d['unique_theta']} | {d['per_inventory_episodes']} | {d['per_inventory_unique_theta']} |")

    P("\n## Distribution audit (bank vs. official test set vs. uniform over H_valid)\n")
    P("Allocation type = sorted per-circuit (AND, OR, NOT) triples. 'uniform over pool' is the frequency "
      "implied by drawing joint truth tables uniformly from H_valid; the official 300 are statistically "
      "consistent with that, so this column doubles as the benchmark's expected distribution.\n")
    for lab, a in r["distribution_audit"].items():
        P(f"**Inventory {lab}** (bank n = {a['n_bank']}, official n = {a['n_official']}; "
          f"NOT on a leaf: bank {_pct(a['not_on_leaf_fraction']['bank'])}, official {_pct(a['not_on_leaf_fraction']['official'])}; "
          f"distinct circuit shapes: bank {a['distinct_shapes_bank']}, official {a['distinct_shapes_official']})\n")
        P("| allocation type | bank | official | uniform over pool |\n|---|---|---|---|")
        for t in a["allocation_types"]:
            P(f"| {t['type']} | {_pct(t['bank'])} | {_pct(t['official'])} | {_pct(t['uniform_over_pool'])} |")
        P("")
    return "\n".join(L)
