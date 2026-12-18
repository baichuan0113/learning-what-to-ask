"""Pre-specified gate on a finished held-out synthetic evaluation (v2 belief-scratchpad students, 2026-09-19).

Rule (fixed before the run, cfg['gate']): for the PRIMARY pair [gate.primary, its action-only counterpart] (the other pairs
are evaluated with the same rule and reported, but do not block the benchmark run)
    (1) belief lines parse on >= min_belief_ok of the v2 condition's query turns,
    (2) the v2 condition's final guess parses on >= min_final_parse of episodes,
    (3) Success@18(v2) >= Success@18(action-only counterpart on the same rows) - max_success_drop.
PASS iff all three hold for the primary pair (the gate guards against a broken format or a degraded student; it does not
require a gain -- the action-only circuit student already reaches 0.92 on the benchmark).  Writes gate_report.md +
gate_verdict.json; exit 0 iff PASS.

    python evaluation/official_v2/gate_verdict.py --config <yaml>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from loader_v2 import display_of, resolve  # noqa: E402


def evaluate_gate(cfg: dict, overall: dict, comps: dict) -> dict:
    g = cfg["gate"]
    min_b, min_f, drop = float(g["min_belief_ok"]), float(g["min_final_parse"]), float(g["max_success_drop"])
    pairs = []
    for v2c, v1c in g["pairs"]:
        ov2, ov1 = overall["conditions"][v2c]["overall"], overall["conditions"][v1c]["overall"]
        k = f"{v2c}_vs_{v1c}"
        v = comps.get(k)
        d = v["bootstrap"]["success_diff_student_minus_base"] if v else None
        b_ok = float(ov2.get("belief_ok_rate_queries") or 0.0)
        f_ok = float(ov2.get("final_parse_success_rate") or 0.0)
        ok1, ok2, ok3 = b_ok >= min_b, f_ok >= min_f, ov2["success_at_18"] >= ov1["success_at_18"] - drop
        pairs.append({"v2": v2c, "v1": v1c, "v2_success": ov2["success_at_18"], "v1_success": ov1["success_at_18"],
                      "diff_mean": (d["mean"] if d else None), "diff_ci": ([d["ci_low"], d["ci_high"]] if d else None),
                      "mcnemar_p": (v["mcnemar_exact"]["p_value"] if v else None),
                      "belief_ok_rate_queries": b_ok, "final_parse_rate": f_ok,
                      "final_belief_ok_rate": ov2.get("final_belief_ok_rate"), "mean_final_belief_mae": ov2.get("mean_final_belief_mae"),
                      "guess_consistent_rate": ov2.get("guess_consistent_with_belief_rate"),
                      "belief_ok": ok1, "final_parse_ok": ok2, "success_ok": ok3, "pass": bool(ok1 and ok2 and ok3)})
    return {"rule": {"min_belief_ok": min_b, "min_final_parse": min_f, "max_success_drop": drop,
                     "text": f"PASS iff for the primary pair ({g.get('primary')} vs its action-only counterpart): belief parse rate on query turns >= {min_b}, "
                             f"final parse rate >= {min_f}, and Success@18(v2) >= Success@18(action-only) - {drop}; the other pairs are reported only"},
            "primary": g.get("primary"),
            "pairs": pairs, "verdict": ("PASS" if any(p["v2"] == g.get("primary") and p["pass"] for p in pairs) else "FAIL"),
            "n_rows": overall["n_rows"], "rows": overall.get("rows")}


def render(cfg: dict, res: dict) -> str:
    L = [f"# Gate verdict — {cfg['experiment_name']}", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}; rows {res['rows']} (n = {res['n_rows']}).",
         "", res["rule"]["text"], "",
         "| v2 condition | action-only counterpart | Success@18 v2 / v1 | paired diff [95% CI] | McNemar p | belief ok (Q) | final parse | final belief ok | belief MAE | guess = belief | pass |",
         "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    f = lambda x, d=3: "–" if x is None or x != x else f"{x:.{d}f}"                # noqa: E731
    for p in res["pairs"]:
        ci = f"{p['diff_mean']:+.3f} [{p['diff_ci'][0]:+.3f}, {p['diff_ci'][1]:+.3f}]" if p["diff_mean"] is not None else "–"
        L.append(f"| {display_of(cfg, p['v2'])} | {display_of(cfg, p['v1'])} | {f(p['v2_success'])} / {f(p['v1_success'])} | {ci} | "
                 f"{f(p['mcnemar_p'])} | {f(p['belief_ok_rate_queries'])} | {f(p['final_parse_rate'])} | {f(p['final_belief_ok_rate'])} | "
                 f"{f(p['mean_final_belief_mae'])} | {f(p['guess_consistent_rate'])} | {'PASS' if p['pass'] else 'FAIL'} |")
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
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
