"""Write <output_dir>/evaluation_report.md for an N-condition official-300 evaluation.

    python evaluation/report_multi_evaluation.py --config <yaml>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_loader import conditions_of, resolve, student_info  # noqa: E402


def load(path):
    with open(path) as f:
        return json.load(f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    conds = conditions_of(cfg)
    root = resolve(cfg["output_dir"])
    overall = load(os.path.join(root, "overall_results.json"))
    comps = load(os.path.join(root, "paired_comparison.json"))
    hashes = load(os.path.join(root, "frozen_input_hashes.json"))
    protocol = load(os.path.join(root, "evaluation_protocol.json"))
    with open(os.path.join(root, "results_table.md")) as f:
        table = f.read()
    metrics = {c: load(os.path.join(root, c, "metrics.json")) for c in conds}
    smoke = {}
    for c in conds:
        p = os.path.join(root, "smoke", c, "smoke_report.json")
        smoke[c] = load(p)["status"] if os.path.exists(p) else "not found"
    env = metrics["base"]["run_meta"]["environment"]
    d = cfg["decoding"]
    L = [f"# Official-300 evaluation report: {cfg['experiment_name']}", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}. Slurm job(s) "
         f"{sorted({str(metrics[c]['run_meta'].get('slurm_job_id')) for c in conds})} on {env.get('hostname')}; GPUs {env.get('gpus')}.",
         "",
         "Evaluation on the official 300 MTP Circuit Decoding instances under ONE frozen controlled prompt/evaluator "
         "for every condition (same rows, prompt hash, tokenizer, 18-query budget, greedy decoding, invalid/repeated-query "
         "policy, final scorer and exact-EIG diagnostics).", "",
         "## Inputs", "", "```text",
         f"official manifest      = {hashes['official_manifest_path']}",
         f"manifest file sha256   = {hashes['official_manifest_file_sha256']}",
         f"prompt template sha256 = {hashes['prompt_template_sha256']}",
         f"base model             = {hashes['base_model']}"]
    for c in conds:
        if c == "base":
            L.append(f"{c:<32} = no adapter")
        else:
            s = hashes["students"][c]
            L.append(f"{c:<32} = {s['adapter_path']}  (adapter sha256 {s['adapter_model_sha256'][:16]}…)")
    L += [f"decoding               = greedy (do_sample={d['do_sample']}, num_beams={d['num_beams']}), "
          f"query max_new_tokens={d['query_max_new_tokens']}, final max_new_tokens={d['final_max_new_tokens']}, "
          f"dtype={d['dtype']}, attn={d['attn_implementation']}",
          f"query budget           = {protocol['query_budget']} + 1 final guess",
          f"invalid query          = consumes turn, feedback '{protocol['invalid_query']['feedback']}', no bit, no retry",
          "repeated valid query   = consumes turn, same bit as before",
          "smoke tests            = " + ", ".join(f"{c}: {smoke[c]}" for c in conds),
          "```", "", "## Environment", "", "```text"]
    for k in ("python", "torch", "cuda", "transformers", "peft", "tokenizers", "scipy", "numpy"):
        L.append(f"{k:<13}= {env.get(k)}")
    L += ["```", "", "## Results", "", table.split("\n", 2)[2] if table.startswith("#") else table, "",
          "## Wall time", "", "```text"]
    for c in conds:
        L.append(f"{c:<32} {metrics[c]['wall_time_s_this_process'] / 60:.1f} min this process, "
                 f"{metrics[c]['mean_episode_wall_time_s']:.1f} s/episode")
    L += ["```", "", "## Per-turn exact-EIG curves (t = 1..18)", "", "```text"]
    for c in conds:
        o = overall["conditions"][c]["overall"]
        L.append(f"{c:<32} EIG-optimal rate: " + " ".join(f"{x:.2f}" for x in o["eig_optimal_rate_by_turn"]))
        L.append(f"{c:<32} EIG regret:       " + " ".join(f"{x:.2f}" for x in o["eig_regret_by_turn"]))
    L += ["```", "", "## Interpretation", "",
          "One trained student per condition, one training seed, deterministic greedy evaluation. "
          "Both orderings between distilled students are scientifically valid outcomes; no gate encodes an expected winner.", ""]
    for k, v in comps.items():
        dd = v["bootstrap"]["success_diff_student_minus_base"]
        a_name = overall["conditions"][v["a"]]["display"]
        b_name = overall["conditions"][v["b"]]["display"]
        verdict = ("B > A" if dd["ci_low"] > 0 else "B < A" if dd["ci_high"] < 0 else "no clear difference")
        L.append(f"- {b_name} (B) vs {a_name} (A): Success@18 {overall['conditions'][v['b']]['overall']['success_at_18']:.3f} vs "
                 f"{overall['conditions'][v['a']]['overall']['success_at_18']:.3f}; paired difference {dd['mean']:+.3f} "
                 f"[{dd['ci_low']:+.3f}, {dd['ci_high']:+.3f}]; McNemar p = {v['mcnemar_exact']['p_value']:.3g} -> {verdict} (paired 95% CI).")
    L += ["", "```text", "OFFICIAL EVALUATION COMPLETE. No official result was used for tuning.", "```", ""]
    with open(os.path.join(root, "evaluation_report.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
