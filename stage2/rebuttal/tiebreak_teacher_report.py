#!/usr/bin/env python
"""Teacher report for the deterministic tie-breaking experiment (circuit): old Exact-Bayes+EIG (random tie-break) vs new
(lowest-index tie-break) on the frozen training + validation episodes, plus the manipulation check (tie-set sizes under the
old teacher by exact replay; fraction of queries that differ).  CPU only.  Writes stage2/rebuttal/results/tiebreak_teacher_report.{json,md}.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

BUNDLE = "/path/to/REPO_ROOT/stage2/circuit/hpc_bundle"
sys.path.insert(0, BUNDLE)
import circuit_validation as cv  # noqa: E402

OLD = os.path.join(BUNDLE, "data/circuit_decoding/master_traces")
NEW = os.path.join(BUNDLE, "data/circuit_decoding/master_traces_tiebreak")
OUT = "/path/to/REPO_ROOT/stage2/rebuttal/results/tiebreak_teacher_report"
B = 18


def load(path):
    with open(path) as f:
        return {json.loads(l)["row_idx"]: json.loads(l) for l in f if l.strip()}


def ident_turn(r):
    nc = r["n_consistent_by_turn"]
    for t, n in enumerate(nc):
        if n == 1:
            return t
    return None


def replay_ties(r):
    """Tie-set size at each of the first 18 turns along THIS trace's own history (exact posterior), and the lowest tied index."""
    _, pred = cv.build_hypothesis_space(tuple(r["inventory"]))
    shadow = cv.ExactBayes(pred); avail = list(range(cv.N_ACTIONS)); sizes = []; lowest_ok = True
    for a, y in r["interactions"][:B]:
        av = np.array(avail); eig = shadow.eig_bits(av); tied = av[eig >= eig.max() - cv.TIE_TOL]
        sizes.append(int(len(tied))); lowest_ok &= int(a) == int(tied.min())
        shadow.observe(int(a), int(y)); avail.remove(int(a))
    return sizes, bool(lowest_ok)


def summarize(recs, name, replay=False):
    succ = np.mean([bool(r["success_at_18"]) for r in recs.values()])
    agree = np.mean([np.mean(r["oracle_agreement_by_query"][:B]) for r in recs.values()])
    regret = np.mean([np.mean(r["exact_eig_regret_bits_by_query"][:B]) for r in recs.values()])
    it = [ident_turn(r) for r in recs.values()]
    out = {"name": name, "episodes": len(recs), "success_at_18": float(succ), "eig_optimal_rate": float(agree), "mean_regret_bits": float(regret),
           "identified_within_18": float(np.mean([t is not None and t <= B for t in it])),
           "mean_turns_to_identification": float(np.mean([t for t in it if t is not None])) if any(t is not None for t in it) else None,
           "bit_accuracy_at_18": float(np.mean([r["bit_accuracy_at_18"] for r in recs.values()])),
           "leaked_mass_max": float(max(max(r["leaked_mass_by_turn"]) for r in recs.values())), "elbo_empty": all(r["elbo_by_query"] == [] for r in recs.values())}
    if replay:
        sizes = []; low_ok = []
        for r in recs.values():
            s, ok = replay_ties(r); sizes.append(s); low_ok.append(ok)
        S = np.array(sizes)
        out.update({"turns_with_tie": float((S > 1).mean()), "mean_tie_set_size_all_turns": float(S.mean()), "mean_tie_set_size_tied_turns": float(S[S > 1].mean()) if (S > 1).any() else 1.0,
                    "tie_set_size_by_turn": S.mean(0).round(2).tolist(), "episodes_with_any_tie": float((S > 1).any(1).mean()),
                    "lowest_index_rule_respected": float(np.mean(low_ok))})
    return out


def main():
    res = {}
    L = ["# Exact Bayes+EIG teacher: random vs lowest-index tie-breaking (frozen synthetic episodes)", ""]
    for split in ("train", "val"):
        old = load(os.path.join(OLD, split, "exact_bayes_eig.jsonl")); new = load(os.path.join(NEW, split, "exact_bayes_eig_lowidx.jsonl"))
        assert set(old) == set(new), "row mismatch"
        so = summarize(old, "old (random tie-break)", replay=True); sn = summarize(new, "new (lowest-index tie-break)", replay=True)
        # differences between traces
        diff_q = np.array([[a != b for (a, _), (b, _) in zip(old[i]["interactions"][:B], new[i]["interactions"][:B])] for i in old])
        same_ep = float(np.mean([old[i]["interactions"][:B] == new[i]["interactions"][:B] for i in old]))
        first_div = [next((t for t in range(B) if old[i]["interactions"][t][0] != new[i]["interactions"][t][0]), None) for i in old]
        res[split] = {"old": so, "new": sn, "queries_differ_fraction": float(diff_q.mean()), "queries_differ_by_turn": diff_q.mean(0).round(3).tolist(),
                      "episodes_identical": same_ep, "mean_first_divergence_turn": float(np.mean([t for t in first_div if t is not None])) if any(t is not None for t in first_div) else None,
                      "final_guess_equal": float(np.mean([old[i]["teacher_final_guess_at_18"] == new[i]["teacher_final_guess_at_18"] for i in old]))}
        L += [f"## {split} ({len(old)} episodes)", "", "| Teacher | Success@18 | EIG-optimal rate | Mean regret (bits) | Identified within 18 | Mean turns to identification | Bit acc@18 | Turns with >1 optimal query | Mean tie-set size (all / tied turns) | Lowest-index rule respected |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for s in (so, sn):
            L.append(f"| {s['name']} | {s['success_at_18']:.3f} | {s['eig_optimal_rate']:.3f} | {s['mean_regret_bits']:.2e} | {s['identified_within_18']:.3f} | {s['mean_turns_to_identification']:.2f} | {s['bit_accuracy_at_18']:.3f} | "
                     f"{s['turns_with_tie']:.3f} | {s['mean_tie_set_size_all_turns']:.2f} / {s['mean_tie_set_size_tied_turns']:.2f} | {s['lowest_index_rule_respected']:.3f} |")
        L += ["", f"Queries that differ between old and new traces (position-wise, 18 turns): {res[split]['queries_differ_fraction']:.3f}; episodes with identical query sequences: {same_ep:.3f}; "
                  f"mean first divergence turn: {res[split]['mean_first_divergence_turn']}; final guesses equal: {res[split]['final_guess_equal']:.3f}.",
              f"Tie-set size by turn (old teacher): {so['tie_set_size_by_turn']}", f"Queries differing by turn: {res[split]['queries_differ_by_turn']}", ""]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT + ".json", "w"), indent=1)
    open(OUT + ".md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
