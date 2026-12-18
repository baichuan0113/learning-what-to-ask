"""Write <output_dir>/evaluation_report.md from the finished artifacts (plan section 31).

    python evaluation/report_evaluation.py --config <yaml>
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

from model_loader import CONDITIONS, resolve  # noqa: E402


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
    root = resolve(cfg["output_dir"])
    overall = load(os.path.join(root, "overall_results.json"))
    paired = load(os.path.join(root, "paired_comparison.json"))
    hashes = load(os.path.join(root, "frozen_input_hashes.json"))
    protocol = load(os.path.join(root, "evaluation_protocol.json"))
    with open(os.path.join(root, "results_table.md")) as f:
        table = f.read()
    metrics = {c: load(os.path.join(root, c, "metrics.json")) for c in CONDITIONS}
    smoke = {}
    for c in CONDITIONS:
        p = os.path.join(root, "smoke", c, "smoke_report.json")
        smoke[c] = load(p)["status"] if os.path.exists(p) else "not found"
    env = metrics["base"]["run_meta"]["environment"]
    d = cfg["decoding"]
    b, s = overall["conditions"]["base"]["overall"], overall["conditions"]["elbo_eig_student"]["overall"]
    diff = paired["bootstrap"]["success_diff_student_minus_base"]
    L = [f"# Official-300 evaluation report: {cfg['experiment_name']}", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}. Slurm job "
         f"{metrics['base']['run_meta'].get('slurm_job_id')} on {env.get('hostname')}; GPUs {env.get('gpus')}.",
         "",
         "Evaluation on the official 300 MTP Circuit Decoding instances under the frozen controlled "
         "prompt/evaluator (upstream prompt equivalence not verified; see prompts/README.md).", "",
         "## Inputs", "", "```text",
         f"official manifest      = {hashes['official_manifest_path']}",
         f"manifest file sha256   = {hashes['official_manifest_file_sha256']}",
         f"prompt template sha256 = {hashes['prompt_template_sha256']}",
         f"base model             = {hashes['base_model']}",
         f"student adapter        = {hashes['student_adapter_path']}",
         f"adapter sha256         = {hashes['student_adapter_model_sha256']}",
         f"decoding               = greedy (do_sample={d['do_sample']}, num_beams={d['num_beams']}), "
         f"query max_new_tokens={d['query_max_new_tokens']}, final max_new_tokens={d['final_max_new_tokens']}, "
         f"dtype={d['dtype']}, attn={d['attn_implementation']}",
         f"query budget           = {protocol['query_budget']} + 1 final guess",
         f"invalid query          = consumes turn, feedback '{protocol['invalid_query']['feedback']}', no bit, no retry",
         f"repeated valid query   = consumes turn, same bit as before",
         f"smoke tests            = base: {smoke['base']}, student: {smoke['elbo_eig_student']}",
         "```", "",
         "## Environment", "", "```text"]
    for k in ("python", "torch", "cuda", "transformers", "peft", "tokenizers", "scipy", "numpy"):
        L.append(f"{k:<13}= {env.get(k)}")
    L += ["```", "", "## Results", "", table.split("\n", 2)[2] if table.startswith("#") else table, "",
          "## Wall time", "", "```text"]
    for c in CONDITIONS:
        L.append(f"{c:<18} {metrics[c]['wall_time_s_this_process'] / 60:.1f} min this process, "
                 f"{metrics[c]['mean_episode_wall_time_s']:.1f} s/episode")
    L += ["```", "", "## Per-turn exact-EIG curves (t = 1..18)", "", "```text"]
    for c in CONDITIONS:
        o = overall["conditions"][c]["overall"]
        L.append(f"{c} EIG-optimal rate: " + " ".join(f"{x:.2f}" for x in o["eig_optimal_rate_by_turn"]))
        L.append(f"{c} EIG regret:       " + " ".join(f"{x:.2f}" for x in o["eig_regret_by_turn"]))
    L += ["```", "", "## Interpretation", "",
          "One trained student, one training seed, deterministic greedy evaluation. "]
    if diff["ci_low"] > 0:
        L.append("The first ELBO+EIG-distilled student outperforms the untrained base model on the official Circuit "
                 "Decoding instances under the frozen controlled evaluator (paired 95% CI of the Success@18 "
                 "difference excludes 0). No claim about robustness across training seeds or about superiority "
                 "to other teacher conditions is made.")
    else:
        L.append("The paired 95% CI of the Success@18 difference includes 0: the student does not clearly beat "
                 "the base model on this run. Pause and diagnose before training further students.")
    L += ["", f"Success@18: base {b['success_at_18']:.3f} vs student {s['success_at_18']:.3f}; "
          f"paired difference {diff['mean']:.3f} [{diff['ci_low']:.3f}, {diff['ci_high']:.3f}]; "
          f"McNemar p = {paired['mcnemar_exact']['p_value']:.4g}.", "",
          "```text", "OFFICIAL EVALUATION COMPLETE. No official result was used for tuning.", "```", ""]
    with open(os.path.join(root, "evaluation_report.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
