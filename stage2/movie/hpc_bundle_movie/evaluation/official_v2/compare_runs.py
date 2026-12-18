"""Paired comparison of conditions that live in DIFFERENT evaluation output directories (same official rows, one
evaluator family): e.g. the official-1000 v2 students (eval_official1000_v2_seed0) vs the v1 students and the v1 base
evaluated on the same rows (eval_official1000_6cond_seed0).

    python evaluation/official_v2/compare_runs.py --a <dir_a> --b <dir_b> \
        --pair <cond_b> <cond_a> "<label>" [--pair ...] [--title "..."] [--out <markdown path>] [--samples 10000 --seed 0]

A = reference run (slot A), B = compared run (slot B); every --pair names one condition of B and one of A.  Rows are
paired by official_row_idx and must agree on official_row_sha256 and theta_star (metrics.pair_records raises
otherwise).  Statistics = compare_multi_conditions.compare_pair (exact McNemar on the discordant pairs, paired
bootstrap of the Success@10 / norm-rank / norm-regret differences, tied/untied breakdown), i.e. exactly what the
within-run paired_comparison.json uses.  Nothing in either directory is modified (both may be finished, immutable
runs); the markdown and its .json twin are written next to --out.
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
from compare_multi_conditions import ci_str, compare_pair, read_jsonl  # noqa: E402
from metrics import aggregate, bootstrap_ci  # noqa: E402


def resolve_dir(d: str) -> str:
    return d if os.path.isabs(d) else os.path.join(BUNDLE, d)


def load(dir_: str, cond: str):
    p = os.path.join(resolve_dir(dir_), cond, "trajectories.jsonl")
    if not os.path.exists(p):
        raise RuntimeError(f"STOP: missing {p} (finalize the condition first)")
    return sorted(read_jsonl(p), key=lambda r: r["official_row_idx"])


def fmt(x, nd=3):
    return "nan" if x is None or x != x else f"{x:.{nd}f}"


def dstr(b):
    return f"{b['mean']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]"


def condition_row(run_label: str, cond: str, recs, o: dict, nb: int, ns: int) -> str:
    s = bootstrap_ci([float(bool(r["success_at_10"])) for r in recs], nb, ns)
    return (f"| {run_label} | {cond} | {o.get('protocol') or 'v1'} | {ci_str(s)} | {fmt(o['top1_stage1'])} | {fmt(o['mean_norm_rank'])} | "
            f"{o['mtp_success_rate_pct']:.1f} | {fmt(o['mean_norm_regret'])} | {fmt(o['final_parse_rate'])} | {fmt(o['valid_question_rate'])} | "
            f"{fmt(o['repeated_question_rate'])} | {fmt(o['distinct_pairs_per_episode'], 2)} | {fmt(o['ref_eig_optimal_rate'])} | "
            f"{fmt(o['mean_ref_eig_regret_nats'])} | {fmt(o['ref_p_best_at_10'])} |")


def render(title: str, a_dir: str, b_dir: str, n_rows: int, results, conds, nb: int, ns: int) -> str:
    L = [f"# Paired comparison across runs: {title}", "",
         f"A = `{a_dir}` (reference slot), B = `{b_dir}` (compared slot); {n_rows} rows paired by official_row_idx "
         "(official_row_sha256 and theta_star verified for every pair).", "",
         "## Conditions", "",
         "| run | condition | protocol | Success@10 [95% CI] | top-1 (Stage-1) | norm rank | MTP success % | norm regret | final parse | valid Q | repeat | distinct pairs | ref-EIG optimal | ref-EIG regret (nats) | ref p(best) @10 |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (slot, cond), (recs, o) in conds.items():
        L.append(condition_row(slot, cond, recs, o, nb, ns))
    L += ["", "## Paired contrasts (B − A; same rows)", "",
          "| contrast | B | A | both correct | B only | A only | both wrong | McNemar p | ΔSuccess@10 [95% CI] | Δnorm rank [95% CI] | Δnorm regret [95% CI] |",
          "|---|---|---|---:|---:|---:|---:|---:|---|---|---|"]
    for r in results:
        c, bs = r["comparison"]["counts"], r["comparison"]["bootstrap"]
        L.append(f"| {r['label']} | {r['cond_b']} | {r['cond_a']} | {c['both_correct']} | {c['b_only_correct']} | {c['a_only_correct']} | "
                 f"{c['both_wrong']} | {r['comparison']['mcnemar_exact']['p_value']:.3g} | {dstr(bs['success_diff_b_minus_a'])} | "
                 f"{dstr(bs['norm_rank_diff_b_minus_a'])} | {dstr(bs['norm_regret_diff_b_minus_a'])} |")
    L += ["", "## By tied / untied optimum", "",
          "| contrast | optimum | N | B only | A only | McNemar p | ΔSuccess@10 | Δnorm rank |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        for g, t in r["comparison"]["by_tie_group"].items():
            cc = t["counts"]
            L.append(f"| {r['label']} | {g} | {cc['n']} | {cc['b_only_correct']} | {cc['a_only_correct']} | {t['mcnemar_exact']['p_value']:.3g} | "
                     f"{t['success_diff_b_minus_a']:+.3f} | {t['norm_rank_diff_b_minus_a']:+.3f} |")
    L += ["", f"Bootstrap: {nb} resamples, seed {ns}, percentile 95% CI; McNemar: exact two-sided binomial (scipy.stats.binomtest) on "
          "discordant pairs. Success@10 is tie-aware; norm rank = (rank − 1)/39 (an unparsed recommendation counts as norm rank 1.0); "
          "MTP success % = 100 (1 − norm rank); norm regret = (u_max − u_rec)/(u_max − u_min).", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="reference run directory (slot A)")
    ap.add_argument("--b", required=True, help="compared run directory (slot B)")
    ap.add_argument("--pair", nargs=3, action="append", required=True, metavar=("COND_B", "COND_A", "LABEL"))
    ap.add_argument("--title", default="B vs A")
    ap.add_argument("--out", default=None)
    ap.add_argument("--samples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    conds: dict = {}
    for cond_b, cond_a, _ in args.pair:
        for slot, dir_, cond in (("A", args.a, cond_a), ("B", args.b, cond_b)):
            if (slot, cond) not in conds:
                recs = load(dir_, cond)
                conds[(slot, cond)] = (recs, aggregate(recs))
    n_rows = {len(v[0]) for v in conds.values()}
    if len(n_rows) != 1:
        raise RuntimeError(f"STOP: the conditions do not have the same number of rows: {sorted(n_rows)}")
    results = []
    for cond_b, cond_a, label in args.pair:
        a_recs, b_recs = conds[("A", cond_a)][0], conds[("B", cond_b)][0]
        results.append({"label": label, "cond_a": cond_a, "cond_b": cond_b,
                        "comparison": compare_pair(a_recs, b_recs, args.samples, args.seed),
                        "aggregate_a": conds[("A", cond_a)][1], "aggregate_b": conds[("B", cond_b)][1]})
    text = render(args.title, args.a, args.b, n_rows.pop(), results, conds, args.samples, args.seed)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text)
        with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
            json.dump({"title": args.title, "a_dir": args.a, "b_dir": args.b, "n_rows": results[0]["comparison"]["n_pairs"],
                       "samples": args.samples, "seed": args.seed, "pairs": results}, f, indent=1)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
