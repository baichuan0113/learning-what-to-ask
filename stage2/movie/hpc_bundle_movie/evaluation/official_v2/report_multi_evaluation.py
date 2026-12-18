"""Write <output_dir>/evaluation_report.md for an N-condition official-1000 Movie Recommendation
evaluation (movie plan section 19; port of circuit evaluation/report_multi_evaluation.py).

    python evaluation/official_v2/report_multi_evaluation.py --config <yaml>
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

from model_loader import conditions_of, protocol_of, resolve  # noqa: E402


def load(path):
    with open(path) as f:
        return json.load(f)


def verdict(d):
    return "B > A" if d["ci_low"] > 0 else "B < A" if d["ci_high"] < 0 else "no clear difference"


def render(cfg: dict, root: str) -> str:
    conds = conditions_of(cfg)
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
    env = metrics[conds[0]]["run_meta"]["environment"]
    d = cfg["decoding"]
    dg = cfg["diagnostics"]
    disp = {c: overall["conditions"][c]["display"] for c in conds}
    rows = cfg["rows"]
    L = [f"# Evaluation report ({rows['source']}, {cfg['expected_rows']} rows): {cfg['experiment_name']}", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}. Slurm job(s) "
         f"{sorted({str(metrics[c]['run_meta'].get('slurm_job_id')) for c in conds})} on {env.get('hostname')}; GPUs {env.get('gpus')}.",
         "",
         f"Evaluation on {cfg['expected_rows']} {rows['source']} MTP Movie Recommendation instances under ONE frozen evaluator for every "
         "condition (same rows, tokenizer, 10-question budget, deterministic D1 user, greedy decoding, invalid/repeated-question policy, "
         "tie-aware scorer and reference-posterior EIG diagnostics).  Conditions carry a protocol: v1 = action-only (prompts/, budgets "
         "48/32), v2 = belief scratchpad (prompts_v2/, budgets 96/640; the tagged action after the scratchpad is parsed by the v1 parsers).", "",
         "## Inputs", "", "```text",
         f"rows                   = {rows}",
         f"official manifest      = {hashes['official_manifest_path']}",
         f"manifest file sha256   = {hashes['official_manifest_file_sha256']}",
         f"prompt template sha256 = {hashes['prompt_template_sha256']}",
         f"base model             = {hashes['base_model']}"]
    for c in conds:
        if c not in hashes["students"]:
            L.append(f"{c:<28} = no adapter (protocol {protocol_of(cfg, c)})")
        else:
            s = hashes["students"][c]
            L.append(f"{c:<28} = {s['adapter_path']}  (adapter sha256 {s['adapter_model_sha256'][:16]}…; protocol {protocol_of(cfg, c)})")
    L += [f"decoding               = greedy (do_sample={d['do_sample']}, num_beams={d['num_beams']}), budgets {d['budgets']}, "
          f"dtype={d['dtype']}, attn={d['attn_implementation']}",
          f"question budget        = {protocol['question_budget']} + 1 final recommendation",
          f"simulated user         = {protocol['user_model']} (D1), no_preference_eps = {protocol['no_preference_eps']}",
          f"invalid question       = consumes turn, feedback '{protocol['invalid_question']['feedback']}', no answer, no retry",
          "repeated question      = consumes turn, answered consistently, flagged",
          f"reference posterior    = {dg['n_particles']} grid particles, seed {dg['seed']}, tau {dg['tau']} (post hoc, never shown to the model)",
          "smoke tests            = " + ", ".join(f"{c}: {smoke[c]}" for c in conds),
          "```", "", "## Environment", "", "```text"]
    for k in ("python", "torch", "cuda", "transformers", "peft", "tokenizers", "scipy", "numpy"):
        L.append(f"{k:<13}= {env.get(k)}")
    L += ["```", "", "## Results", "", table.split("\n", 2)[2] if table.startswith("#") else table, "",
          "## Wall time", "", "```text"]
    for c in conds:
        m = metrics[c]
        L.append(f"{c:<28} {m['wall_time_s_this_process'] / 60:.1f} min this process, "
                 f"{m['mean_episode_wall_time_s']:.1f} s/episode (generation {m.get('mean_generation_wall_time_s', float('nan')):.1f} s, "
                 f"diagnostics {m.get('mean_diagnostics_wall_time_s', float('nan')):.1f} s)")
    L += ["```", "", "## Per-question reference-EIG curves (q = 1..10) and posterior mass of the true best (t = 0..10)", "", "```text"]
    for c in conds:
        o = overall["conditions"][c]["overall"]
        L.append(f"{c:<28} ref-EIG optimal rate: " + " ".join(f"{x:.2f}" for x in o["ref_eig_optimal_rate_by_query"]))
        L.append(f"{c:<28} ref-EIG regret nats:  " + " ".join(f"{x:.2f}" for x in o["ref_eig_regret_nats_by_query"]))
        L.append(f"{c:<28} p(best) by turn:      " + " ".join(f"{x:.2f}" for x in o["ref_p_best_by_turn"]))
    L += ["```", "", "## Interpretation", "",
          "One trained student per condition, one training seed, deterministic greedy evaluation. "
          "Every ordering between distilled students is a scientifically valid outcome; no gate encodes an expected winner.", "",
          "### Key contrasts (plan 18.4)", ""]
    for k, v in comps["key_contrasts"].items():
        dd = v["bootstrap"]["success_diff_b_minus_a"]
        rr = v["bootstrap"]["norm_rank_diff_b_minus_a"]
        L.append(f"- {v['label']}: {disp[v['b']]} (B) vs {disp[v['a']]} (A): Success@10 "
                 f"{overall['conditions'][v['b']]['overall']['success_at_10']:.3f} vs {overall['conditions'][v['a']]['overall']['success_at_10']:.3f}; "
                 f"paired difference {dd['mean']:+.3f} [{dd['ci_low']:+.3f}, {dd['ci_high']:+.3f}]; norm-rank difference "
                 f"{rr['mean']:+.3f} [{rr['ci_low']:+.3f}, {rr['ci_high']:+.3f}]; McNemar p = {v['mcnemar_exact']['p_value']:.3g} -> {verdict(dd)} (paired 95% CI).")
    L += ["", "### All pairs", ""]
    for k, v in comps["comparisons"].items():
        dd = v["bootstrap"]["success_diff_b_minus_a"]
        L.append(f"- {disp[v['b']]} (B) vs {disp[v['a']]} (A): Success@10 {overall['conditions'][v['b']]['overall']['success_at_10']:.3f} vs "
                 f"{overall['conditions'][v['a']]['overall']['success_at_10']:.3f}; paired difference {dd['mean']:+.3f} "
                 f"[{dd['ci_low']:+.3f}, {dd['ci_high']:+.3f}]; McNemar p = {v['mcnemar_exact']['p_value']:.3g} -> {verdict(dd)}.")
    if any(protocol_of(cfg, c) == "v2" for c in conds):
        L += ["", "### v2 scratchpad diagnostics", ""]
        for c in conds:
            if protocol_of(cfg, c) != "v2":
                continue
            o = overall["conditions"][c]["overall"]
            L.append(f"- {disp[c]}: belief parsed on {o['belief_ok_rate_questions']:.3f} of question turns, final belief {o['final_belief_ok_rate']:.3f}, "
                     f"scores line {o['scores_ok_rate']:.3f}; recommendation = argmax of its own scores {o['recommend_is_argmax_of_scores_rate']:.3f}; "
                     f"argmax of (written belief · x) optimal {o['belief_argmax_is_optimal_rate']:.3f}; mean arithmetic error {o['mean_arithmetic_error']:.4f}; "
                     f"final belief L2 to the reference posterior mean {o['mean_belief_l2_to_ref_final']:.3f} (to the truth {o['mean_belief_l2_to_truth_final']:.3f}; "
                     f"reference mean to the truth {o['mean_ref_mean_l2_to_truth_final']:.3f}).")
    L += ["", "```text", "EVALUATION COMPLETE. No official result was used for tuning.", "```", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    root = resolve(cfg["output_dir"])
    text = render(cfg, root)
    with open(os.path.join(root, "evaluation_report.md"), "w") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
