"""Write <output_dir>/evaluation_report.md for a finished v2 evaluation (inputs, protocol, results table, belief
diagnostics, smoke status, environment).

    python evaluation/official_v2/report_multi_evaluation.py --config <yaml>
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

from loader_v2 import conditions_of, display_of, protocol_of, resolve  # noqa: E402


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
    L = [f"# Evaluation report: {cfg['experiment_name']}", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}. Slurm job(s) {sorted({str(metrics[c]['run_meta'].get('slurm_job_id')) for c in conds})} "
         f"on {env.get('hostname')}; GPUs {env.get('gpus')}.", "",
         f"Rows: {json.dumps(hashes['rows'])}, N = {hashes['expected_rows']}. One evaluator for every condition (same rows, tokenizer, "
         "18-query budget, greedy decoding, invalid/repeated-query policy, final scorer, exact-EIG diagnostics); per-condition protocol "
         "v1 (frozen action-only) or v2 (belief scratchpad: a leading <belief> block is split off and never scored).", "",
         "## Inputs", "", "```text",
         f"official manifest sha256 = {hashes['official_manifest_file_sha256']}",
         f"synthetic_test sha256    = {hashes.get('synthetic_test_file_sha256')}",
         f"prompt templates         = {json.dumps({p: v['template_sha256'][:16] for p, v in hashes['prompts'].items()})}",
         f"base model               = {hashes['base_model']}",
         f"decoding                 = greedy, v1 budgets {d['query_max_new_tokens']}/{d['final_max_new_tokens']}, v2 budgets {json.dumps(d.get('budgets', {}).get('v2'))}",
         f"evaluator code sha256    = {json.dumps({k: v[:12] for k, v in hashes['code_sha256'].items()})}",
         f"frozen v1 evaluator      = {json.dumps({k: v[:12] for k, v in hashes['frozen_v1_evaluator_code_sha256'].items()})}",
         "```", "", "## Conditions", "", "| condition | display | protocol | adapter sha256 | smoke | s/episode |", "|---|---|---|---|---|---:|"]
    for c in conds:
        ad = hashes["students"].get(c, {}).get("adapter_model_sha256", "—")
        L.append(f"| {c} | {display_of(cfg, c)} | {protocol_of(cfg, c)} | {ad[:12]} | {smoke[c]} | {metrics[c]['mean_episode_wall_time_s']:.1f} |")
    L += ["", "## Results", "", table, "", "## Protocol", "", "```json", json.dumps(protocol.get("protocols", {}), indent=1), "```", ""]
    with open(os.path.join(root, "evaluation_report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {os.path.join(root, 'evaluation_report.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
