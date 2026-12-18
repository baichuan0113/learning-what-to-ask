"""Write <output_dir>/evaluation_report.md for an N-condition Word Guess evaluation (port of the movie report writer).

    python evaluation/official/report_multi_evaluation.py --config <yaml>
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
from model_loader import conditions_of, resolve  # noqa: E402


def load(path):
    with open(path) as f:
        return json.load(f)


def verdict(d):
    return "B needs fewer attempts" if d["ci_high"] < 0 else "B needs more attempts" if d["ci_low"] > 0 else "no clear difference"


def render(cfg: dict, root: str) -> str:
    conds = conditions_of(cfg)
    overall = load(os.path.join(root, "overall_results.json"))
    comps = load(os.path.join(root, "paired_comparison.json"))
    hashes = load(os.path.join(root, "frozen_input_hashes.json"))
    protocol = load(os.path.join(root, "evaluation_protocol.json"))
    table = open(os.path.join(root, "results_table.md")).read()
    metrics = {c: load(os.path.join(root, c, "metrics.json")) for c in conds}
    smoke = {}
    for c in conds:
        p = os.path.join(root, "smoke", c, "smoke_report.json")
        smoke[c] = load(p)["status"] if os.path.exists(p) else "not found"
    env = metrics[conds[0]]["run_meta"]["environment"]
    d = cfg["decoding"]
    disp = {c: overall["conditions"][c]["display"] for c in conds}
    rows = cfg["rows"]
    L = [f"# Evaluation report ({rows['source']}, {cfg['expected_rows']} rows): {cfg['experiment_name']}", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}. Slurm job(s) {sorted({str(metrics[c]['run_meta'].get('slurm_job_id')) for c in conds})} on {env.get('hostname')}; GPUs {env.get('gpus')}.", "",
         f"Evaluation on {cfg['expected_rows']} {rows['source']} MTP Word Guess instances under ONE frozen evaluator for every condition (same rows, tokenizer, "
         "official instruction, 40-turn budget, greedy decoding, invalid/repeated-guess policy, scorer and shadow exact-posterior diagnostics).", "",
         "## Inputs", "", "```text", f"rows                   = {rows}", f"official manifest      = {hashes['official_manifest_path']}",
         f"manifest file sha256   = {hashes['official_manifest_file_sha256']}", f"prompt template sha256 = {hashes['prompt_template_sha256']}",
         f"base model             = {hashes['base_model']} (loaded from {hashes.get('base_model_ref')})"]
    for c in conds:
        if c not in hashes["students"]:
            L.append(f"{c:<28} = no adapter")
        else:
            s = hashes["students"][c]
            L.append(f"{c:<28} = {s['adapter_path']}  (adapter sha256 {s['adapter_model_sha256'][:16]}…)")
    L += [f"decoding               = greedy (do_sample={d['do_sample']}, num_beams={d['num_beams']}), max_new_tokens {d['max_new_tokens']}"
          + (f" (v2 conditions {d['max_new_tokens_v2']})" if d.get("max_new_tokens_v2") else "") + f", dtype={d['dtype']}, attn={d['attn_implementation']}",
          f"turn budget            = {protocol['max_turns']}", f"invalid attempt        = {protocol['invalid_attempt']}",
          f"repeated legal guess   = {protocol['repeated_legal_guess']}", "smoke tests            = " + ", ".join(f"{c}: {smoke[c]}" for c in conds), "```", "",
          "## Environment", "", "```text"]
    for k in ("python", "torch", "cuda", "transformers", "peft", "tokenizers", "scipy", "numpy"):
        L.append(f"{k:<13}= {env.get(k)}")
    L += ["```", "", "## Results", "", table.split("\n", 2)[2] if table.startswith("#") else table, "", "## Wall time", "", "```text"]
    for c in conds:
        m = metrics[c]
        L.append(f"{c:<28} {m['wall_time_s_this_process'] / 60:.1f} min of generation, {m['mean_episode_wall_time_s']:.1f} s/episode")
    L += ["```", "", "## Interpretation", "", "One trained student per condition, one training seed, deterministic greedy evaluation. Every ordering between "
          "distilled students is a scientifically valid outcome; no gate encodes an expected winner.", "", "### Key contrasts", ""]
    for k, v in comps["key_contrasts"].items():
        dd = v["bootstrap"]["attempts_diff_b_minus_a"]
        s3 = v["success"]["3"]
        L.append(f"- {v['label']}: {disp[v['b']]} (B) vs {disp[v['a']]} (A): mean attempts {overall['conditions'][v['b']]['overall']['mean_attempts']:.3f} vs "
                 f"{overall['conditions'][v['a']]['overall']['mean_attempts']:.3f}; paired difference {dd['mean']:+.3f} [{dd['ci_low']:+.3f}, {dd['ci_high']:+.3f}], Wilcoxon p = "
                 f"{v['attempts']['wilcoxon']['p_value']:.3g}; Success@3 {overall['conditions'][v['b']]['overall']['success_at']['3']:.3f} vs "
                 f"{overall['conditions'][v['a']]['overall']['success_at']['3']:.3f} (McNemar p = {s3['mcnemar_exact']['p_value']:.3g}) -> {verdict(dd)} (paired 95% CI).")
    L += ["", "### Scratchpad diagnostics", ""]
    for c in conds:
        o = overall["conditions"][c]["overall"]
        L.append(f"- {disp[c]}: candidates parsed on {o['candidates_parsed_rate']:.3f} of turns, equal to the exact consistent set {o['candidates_equal_exact_rate']:.3f} "
                 f"(Jaccard {o['candidates_jaccard_mean']:.3f}, secret retained {o['secret_in_candidates_rate']:.3f}); attempt in the exact set {o['attempt_in_exact_set_rate']:.3f}; "
                 f"exact-EIG optimal {o['exact_eig_optimal_rate']:.3f} (mean regret {o['mean_exact_eig_regret_nats']:.3f} nats); commit taken {o['commit_taken_rate']:.3f} "
                 f"of {o['commit_opportunities']} opportunities; invalid {o['invalid_attempt_rate']:.3f}, repeated {o['repeated_guess_rate']:.3f}.")
        if o.get("v2_turns"):
            L.append(f"  v2 letter scratchpad ({o['v2_turns']} turns): format ok {o['v2_format_ok_rate']:.3f}; feedback line correct {o['v2_feedback_line_correct_rate']:.3f}; "
                     f"check verdict accuracy {o['v2_check_verdict_accuracy_mean']:.3f} (reason exact {o['v2_check_reason_exact_mean']:.3f}); check covers the previous list "
                     f"{o['v2_check_covers_previous_rate']:.3f}; ok-words == written candidates {o['v2_check_ok_equals_candidates_rate']:.3f}.")
    L += ["", "```text", "EVALUATION COMPLETE. No official result was used for tuning.", "```", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    import yaml
    cfg = yaml.safe_load(open(args.config))
    root = resolve(cfg["output_dir"])
    text = render(cfg, root)
    with open(os.path.join(root, "evaluation_report.md"), "w") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
