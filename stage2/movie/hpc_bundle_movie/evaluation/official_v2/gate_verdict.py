"""Gate verdict (v2 plan D10) on a finished v2 evaluation dir: for every (v2 condition, v1 counterpart) pair in
cfg['gate']['reference_pairs'] the paired Success@10 gain (bootstrap CI, McNemar p) and the v2 condition's
scores-consistency rate; PASS iff gain >= min_success_gain AND consistency >= min_scores_consistency for at least one
pair.  Writes <output_dir>/gate_report.md + gate_verdict.json.

    python evaluation/official_v2/gate_verdict.py --config <yaml>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_loader import display_of, protocol_of, resolve  # noqa: E402


def evaluate_gate(cfg: dict, overall: dict, comps: dict) -> dict:
    g = cfg["gate"]
    min_gain, min_cons = float(g["min_success_gain"]), float(g["min_scores_consistency"])
    pairs = []
    for b, a in g["reference_pairs"]:
        k = f"{b}_vs_{a}"
        v = comps["comparisons"].get(k) or comps["key_contrasts"].get(k)
        if v is None:
            raise RuntimeError(f"STOP: comparison {k} not found")
        ob, oa = overall["conditions"][b]["overall"], overall["conditions"][a]["overall"]
        d = v["bootstrap"]["success_diff_b_minus_a"]
        cons = ob.get("recommend_is_argmax_of_scores_rate")
        cons = None if cons is None or cons != cons else float(cons)
        ok_gain, ok_cons = d["mean"] >= min_gain, (cons is not None and cons >= min_cons)
        pairs.append({"v2": b, "v1": a, "v2_success": ob["success_at_10"], "v1_success": oa["success_at_10"],
                      "v2_mtp_success_rate_pct": ob.get("mtp_success_rate_pct"), "v1_mtp_success_rate_pct": oa.get("mtp_success_rate_pct"),
                      "gain_mean": d["mean"], "gain_ci": [d["ci_low"], d["ci_high"]], "mcnemar_p": v["mcnemar_exact"]["p_value"],
                      "scores_consistency": cons, "belief_ok_rate_questions": ob.get("belief_ok_rate_questions"),
                      "final_belief_ok_rate": ob.get("final_belief_ok_rate"), "scores_ok_rate": ob.get("scores_ok_rate"),
                      "mean_arithmetic_error": ob.get("mean_arithmetic_error"),
                      "belief_argmax_is_optimal_rate": ob.get("belief_argmax_is_optimal_rate"),
                      "gain_ok": bool(ok_gain), "consistency_ok": bool(ok_cons), "pass": bool(ok_gain and ok_cons)})
    return {"rule": {"min_success_gain": min_gain, "min_scores_consistency": min_cons,
                     "text": f"PASS iff paired Success@10 gain (v2 - v1) >= {min_gain} AND recommend == argmax(written scores) rate >= {min_cons}, for >= 1 pair"},
            "pairs": pairs, "verdict": "PASS" if any(p["pass"] for p in pairs) else "FAIL",
            "n_rows": overall["n_rows"], "rows": overall.get("rows")}


def render(cfg: dict, res: dict) -> str:
    L = [f"# Gate verdict — {cfg['experiment_name']}", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}; rows {res['rows']} (n = {res['n_rows']}).",
         "", res["rule"]["text"], "",
         "| v2 condition | v1 counterpart | v2 Success@10 | v1 Success@10 | MTP success rate % v2 / v1 | paired gain [95% CI] | McNemar p | belief parsed (Q turns) | final belief | scores parsed | recommend = argmax(scores) | argmax(belief · x) optimal | arithmetic error | gain ok | consistency ok | pass |",
         "|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    f = lambda x, d=3: "–" if x is None or x != x else f"{x:.{d}f}"                # noqa: E731
    for p in res["pairs"]:
        L.append(f"| {display_of(cfg, p['v2'])} | {display_of(cfg, p['v1'])} | {f(p['v2_success'])} | {f(p['v1_success'])} | {f(p['v2_mtp_success_rate_pct'], 1)} / {f(p['v1_mtp_success_rate_pct'], 1)} | "
                 f"{p['gain_mean']:+.3f} [{p['gain_ci'][0]:+.3f}, {p['gain_ci'][1]:+.3f}] | {p['mcnemar_p']:.3g} | {f(p['belief_ok_rate_questions'])} | "
                 f"{f(p['final_belief_ok_rate'])} | {f(p['scores_ok_rate'])} | {f(p['scores_consistency'])} | {f(p['belief_argmax_is_optimal_rate'])} | "
                 f"{f(p['mean_arithmetic_error'], 4)} | {p['gain_ok']} | {p['consistency_ok']} | {'PASS' if p['pass'] else 'FAIL'} |")
    L += ["", "```text", f"GATE {res['verdict']}", "```", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    root = resolve(cfg["output_dir"])
    with open(os.path.join(root, "overall_results.json")) as f:
        overall = json.load(f)
    with open(os.path.join(root, "paired_comparison.json")) as f:
        comps = json.load(f)
    res = evaluate_gate(cfg, overall, comps)
    with open(os.path.join(root, "gate_verdict.json"), "w") as f:
        json.dump(res, f, indent=1)
    txt = render(cfg, res)
    with open(os.path.join(root, "gate_report.md"), "w") as f:
        f.write(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
