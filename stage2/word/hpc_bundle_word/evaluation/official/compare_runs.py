"""Paired comparison of two conditions that live in DIFFERENT evaluation output directories (same rows, same evaluator
protocol family): e.g. the v2 job-1 student vs the v1 job-1 student on official rows 0-99.

    python evaluation/official/compare_runs.py --a <dir_a> --cond-a <condition> --b <dir_b> --cond-b <condition> \
        [--label "v2 vs v1"] [--out <markdown path>] [--samples 10000 --seed 0]

Rows are paired by row_sha256 (must be identical sets, same order); statistics = metrics.compare_pair (paired bootstrap on
attempts, Wilcoxon, exact McNemar on Success@3/5, cluster bootstrap over vocabularies).  Nothing in either directory is
modified (both may be immutable, finished runs).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
from metrics import aggregate, compare_pair  # noqa: E402


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load(dir_: str, cond: str):
    p = os.path.join(dir_ if os.path.isabs(dir_) else os.path.join(BUNDLE, dir_), cond, "trajectories.jsonl")
    if not os.path.exists(p):
        raise RuntimeError(f"STOP: missing {p} (finalize the condition first)")
    recs = sorted(read_jsonl(p), key=lambda r: r["row_idx"])
    return recs


def render(a_recs, b_recs, label, cond_a, cond_b, comp) -> str:
    oa, ob = aggregate(a_recs), aggregate(b_recs)
    d, cc = comp["bootstrap"]["attempts_diff_b_minus_a"], comp["bootstrap"]["attempts_diff_cluster_ci"]
    at = comp["attempts"]
    s3, s5 = comp["success"]["3"], comp["success"]["5"]

    def f(x, n=3):
        return "nan" if x != x else f"{x:.{n}f}"
    L = [f"# Paired comparison across runs: {label}", "",
         f"B = {cond_b} ({len(b_recs)} rows), A = {cond_a} ({len(a_recs)} rows); rows paired by row_sha256.", "",
         "| condition | mean attempts | median | S@1 | S@3 | S@5 | S@40 | invalid | repeat | candidates == exact | secret retained |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, o in ((cond_a + " (A)", oa), (cond_b + " (B)", ob)):
        s = o["success_at"]
        L.append(f"| {name} | {f(o['mean_attempts'])} | {f(o['median_attempts'], 0)} | {f(s['1'])} | {f(s['3'])} | {f(s['5'])} | {f(s['40'])} | {f(o['invalid_attempt_rate'])} | "
                 f"{f(o['repeated_guess_rate'])} | {f(o['candidates_equal_exact_rate'])} | {f(o['secret_in_candidates_rate'])} |")
    if ob.get("v2_turns"):
        L += ["", f"v2 diagnostics (B, {ob['v2_turns']} turns): format ok {f(ob['v2_format_ok_rate'])}, feedback line correct {f(ob['v2_feedback_line_correct_rate'])}, "
              f"check verdict accuracy {f(ob['v2_check_verdict_accuracy_mean'])}, reason exact {f(ob['v2_check_reason_exact_mean'])}, "
              f"check covers previous {f(ob['v2_check_covers_previous_rate'])}, ok-words == candidates {f(ob['v2_check_ok_equals_candidates_rate'])}"]
    L += ["", "| attempts diff (B − A) [95% CI] | cluster CI | B fewer / more / tie | Wilcoxon p | S@3 B only / A only | McNemar p (S@3) | S@5 B only / A only | McNemar p (S@5) |",
          "|---|---|---|---:|---|---:|---|---:|",
          f"| {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | [{cc['ci_low']:+.3f}, {cc['ci_high']:+.3f}] | {at['b_fewer']} / {at['b_more']} / {at['tie']} | "
          f"{at['wilcoxon']['p_value']:.3g} | {s3['counts']['b_only_correct']} / {s3['counts']['a_only_correct']} | {s3['mcnemar_exact']['p_value']:.3g} | "
          f"{s5['counts']['b_only_correct']} / {s5['counts']['a_only_correct']} | {s5['mcnemar_exact']['p_value']:.3g} |", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--cond-a", required=True, dest="cond_a")
    ap.add_argument("--b", required=True)
    ap.add_argument("--cond-b", required=True, dest="cond_b")
    ap.add_argument("--label", default="B vs A")
    ap.add_argument("--out", default=None)
    ap.add_argument("--samples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    a, b = load(args.a, args.cond_a), load(args.b, args.cond_b)
    if [r["row_sha256"] for r in a] != [r["row_sha256"] for r in b]:
        raise RuntimeError("STOP: the two runs did not evaluate the same rows in the same order")
    comp = compare_pair(a, b, args.samples, args.seed)
    text = render(a, b, args.label, args.cond_a, args.cond_b, comp)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text)
        with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
            json.dump({"label": args.label, "a": {"dir": args.a, "condition": args.cond_a}, "b": {"dir": args.b, "condition": args.cond_b},
                       "n_rows": len(a), "comparison": comp, "aggregate_a": aggregate(a), "aggregate_b": aggregate(b)}, f, indent=1)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
