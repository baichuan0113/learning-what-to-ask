"""Cross-run paired comparison on the official 300 rows: pair conditions of a finished v2 run with conditions of an
earlier finished run (e.g. Job E4: base and the three action-only students) by official_row_idx, verify identical rows
(theta_star), and compute exact McNemar + paired bootstrap for the requested pairs.  CPU only.

    python evaluation/official_v2/compare_runs.py --config <v2 yaml> --other-dir <E4 output dir> \
        --pairs "elbo_eig_v2_student:elbo_eig_student,elbo_eig_v2_student:base,..." [--other-display base=Base...]
Writes <output_dir>/paired_cross_run.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from compare_multi_conditions import compare_pair, read_jsonl  # noqa: E402
from loader_v2 import display_of, resolve  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--other-dir", required=True, dest="other_dir")
    ap.add_argument("--pairs", required=True, help="comma-separated b:a (b from this run, a from the other run)")
    ap.add_argument("--other-display", default="", dest="other_display", help="comma-separated cond=Display for the other run")
    args = ap.parse_args(argv)
    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    root = resolve(cfg["output_dir"])
    other = resolve(args.other_dir)
    if not os.path.exists(os.path.join(other, "overall_results.json")):
        raise RuntimeError(f"STOP: {other} is not a completed evaluation")
    disp = dict(x.split("=", 1) for x in args.other_display.split(",") if x)
    with open(os.path.join(other, "overall_results.json")) as f:
        o_overall = json.load(f)
    nb, ns = cfg["bootstrap"]["samples"], cfg["bootstrap"]["seed"]
    out, L = {}, [f"# Cross-run paired comparison: {cfg['experiment_name']} vs {o_overall.get('experiment_name')}", "",
                  "| B (this run) vs A (other run) | B Success@18 | A Success@18 | B only | A only | both | neither | McNemar p | Success diff (B − A) [95% CI] | Bit Acc diff [95% CI] |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for item in args.pairs.split(","):
        b, a = item.split(":")
        rb = read_jsonl(os.path.join(root, b, "trajectories.jsonl"))
        ra = read_jsonl(os.path.join(other, a, "trajectories.jsonl"))
        if len(rb) != len(ra):
            raise RuntimeError(f"STOP: {b} has {len(rb)} rows, {a} has {len(ra)}")
        assert all(r.get("rows_source", "official") == "official" for r in rb), "cross-run pairing is for the official rows"
        res = compare_pair(ra, rb, nb, ns)            # pair_records asserts identical theta_star per row idx
        res.update({"a": a, "b": b, "a_dir": other, "b_dir": root})
        out[f"{b}_vs_{a}"] = res
        c, d, e = res["counts"], res["bootstrap"]["success_diff_student_minus_base"], res["bootstrap"]["bit_accuracy_diff_student_minus_base"]
        sb = sum(bool(r["success_at_18"]) for r in rb) / len(rb)
        sa = sum(bool(r["success_at_18"]) for r in ra) / len(ra)
        L.append(f"| {display_of(cfg, b)} vs {disp.get(a, a)} | {sb:.3f} | {sa:.3f} | {c['b_only_correct']} | {c['a_only_correct']} | {c['both_correct']} | "
                 f"{c['both_wrong']} | {res['mcnemar_exact']['p_value']:.3g} | {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | "
                 f"{e['mean']:+.3f} [{e['ci_low']:+.3f}, {e['ci_high']:+.3f}] |")
    L += ["", f"Rows paired by official_row_idx with identical theta_star; bootstrap {nb} resamples, seed {ns}; McNemar exact two-sided.", ""]
    with open(os.path.join(root, "paired_cross_run.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(root, "paired_cross_run.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
