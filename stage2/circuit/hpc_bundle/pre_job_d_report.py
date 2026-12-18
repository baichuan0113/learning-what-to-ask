"""Assemble docs/stage2_circuit_pre_job_d_report.md (plan section 37) from the
QC / report / frozen-manifest JSON files.  Exit 1 if any controlled check fails.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from master_trace_schema import SFT_SPLITS, TEACHER_DISPLAY, TEACHERS  # noqa: E402


def _j(p):
    with open(p) as f:
        return json.load(f)


def _fmt(ms, d=3):
    return "n/a" if not ms or ms.get("mean") is None else f"{ms['mean']:.{d}f} ± {ms['sem']:.{d}f}"


def _pf(ok):
    return "PASS" if ok else "FAIL"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-dir", default=os.path.join(HERE, "data", "circuit_decoding", "master_traces"), dest="traces_dir")
    ap.add_argument("--sft-dir", default=os.path.join(HERE, "data", "circuit_decoding", "sft", "circuit_sft_v1"), dest="sft_dir")
    ap.add_argument("--frozen-manifest", default=os.path.join(HERE, "data", "circuit_decoding", "frozen", "circuit_pre_job_d_v1_manifest.json"), dest="frozen")
    ap.add_argument("--pytest-log", default=os.path.join(HERE, "logs", "pipeline_pytest.log"), dest="pytest_log")
    ap.add_argument("--out", default=os.path.join(HERE, "docs", "stage2_circuit_pre_job_d_report.md"))
    args = ap.parse_args(argv)

    mqc = _j(os.path.join(args.traces_dir, "reports", "master_trace_qc.json"))
    mrep = _j(os.path.join(args.traces_dir, "reports", "master_trace_report.json"))
    sug = _j(os.path.join(args.traces_dir, "reports", "inventory_sampling_suggestion.json"))
    sqc = _j(os.path.join(args.sft_dir, "sft_qc.json"))
    sst = _j(os.path.join(args.sft_dir, "sft_stats.json"))
    fz = _j(args.frozen)
    pytest_txt = open(args.pytest_log).read() if os.path.exists(args.pytest_log) else ""
    tests_ok = (" passed" in pytest_txt) and ("failed" not in pytest_txt) and ("error" not in pytest_txt.lower())
    tests_line = next((ln.strip() for ln in pytest_txt.splitlines()[::-1] if "passed" in ln), "pytest log missing")

    def chk(qc, needle):
        hits = [v for k, v in qc["checks"].items() if needle in k]
        return bool(hits) and all(v["status"] == "PASS" for v in hits)

    controlled = {
        "same Episode Bank": chk(sqc, "same active bank hash") and chk(mqc, "episode IDs == bank split"),
        "same split": chk(sqc, "same episode IDs (same order)") and chk(mqc, "paired episode IDs"),
        "same theta multiset": chk(sqc, "same theta_star multiset") and chk(mqc, "identical hidden environment"),
        "official overlap = 0": chk(mqc, "official test overlap == 0"),
        "hidden-state leakage = 0": sqc["status"] == "PASS" and not any("visible" in f for f in sqc["failures"]),
        "future-turn leakage = 0": sqc["status"] == "PASS" and not any("future" in f or "19-24" in f for f in sqc["failures"]),
        "trace-to-SFT fidelity": sqc["status"] == "PASS" and not any("!= trace" in f or "MAP@18" in f for f in sqc["failures"]),
        "all tests passing": tests_ok,
        "Master Trace QC": mqc["status"] == "PASS",
        "SFT QC": sqc["status"] == "PASS",
        "teacher ordering sanity": bool(mrep.get("ordering_ok")),
    }
    all_ok = all(controlled.values())
    ab, om = mrep["active_bank"], mrep["official_manifest"]
    L = ["# Stage 2 Circuit Decoding — Pre-Job-D readiness report\n",
         f"Generated: {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}  ",
         f"Overall status: **{'READY' if all_ok else 'NOT READY'}**\n",
         "## Environment source\n", "```text",
         f"execution root:        {fz['execution_root']}",
         f"active bank:           {ab['bank_dir']}  (bank_name={ab['bank_name']}, {ab['num_episodes']} episodes)",
         f"bank manifest hash:    {ab['bank_manifest_hash']}  (sha256 of bank_manifest.json)",
         f"official manifest hash:{om['official_manifest_file_sha256']}  (file) / {om['official_manifest_sha256_field']} (exclusion set)",
         f"MTP_OFFLINE status:    {os.environ.get('MTP_OFFLINE', '<unset>')} (all stages run with MTP_OFFLINE=1; frozen manifest used)",
         f"python:                {sys.version.split()[0]}",
         "```\n", "## Teacher source files (hpc_bundle, reused unchanged except the backward-compatible MAP capture)\n",
         "| file | sha256 |", "|---|---|"]
    for e in fz["teacher_source_files"]:
        L.append(f"| `{e['path']}` | `{e['sha256']}` |")
    L.append("\nPristine `circuit_validation.py` (before MAP capture) sha256 is recorded in "
             "`tests/golden/stage1_golden.json` (`source_sha256`); the regression test "
             "`tests/test_stage1_trace_capture_regression.py` verifies bit-identical outputs.\n")
    L.append("## Master Trace results (circuit_master_trace_v1)\n")
    L.append("| teacher | split | traces | Success@18 | Bit acc@18 | stable solve turn (24) | oracle agreement t<=18 | exact-EIG regret bits | path | sha256 | QC |")
    L.append("|---|---|---:|---|---|---|---|---|---|---|---|")
    for t in TEACHERS:
        for s in SFT_SPLITS:
            o = mrep["by_split"][s][t]["overall"]
            fe = fz["master_traces"][f"{s}/{t}"]
            L.append(f"| {TEACHER_DISPLAY[t]} | {s} | {o['episodes']} | {_fmt(o['success@18'])} | {_fmt(o['bit_acc@18'])} | "
                     f"{_fmt(o['stable_solve_turn_mean'], 2)} | {_fmt(o['oracle_agreement_t<=18'])} | "
                     f"{_fmt(o['exact_eig_regret_bits_t<=18'])} | `{fe['path']}` | `{fe['sha256'][:16]}…` | {mqc['status']} |")
    L.append(f"\nMaster Trace QC: **{mqc['status']}** ({mqc['n_checks']} checks). Ordering checks: "
             + "; ".join(f"{k}={'PASS' if v['ok'] else 'FAIL'}" for k, v in mrep["ordering_checks"].items()) + "\n")
    L.append("## SFT datasets (circuit_sft_v1)\n")
    L.append("| teacher | split | rows | query targets | final targets | chars/dialogue mean / p95 / max | messages | path | sha256 | QC |")
    L.append("|---|---|---:|---:|---:|---|---:|---|---|---|")
    for t in TEACHERS:
        for s in SFT_SPLITS:
            st = sst["teachers"][t][s]
            c = st["chars_per_dialogue"]
            fe = fz["sft"][f"{s}/{t}"]
            L.append(f"| {TEACHER_DISPLAY[t]} | {s} | {st['dialogues']} | {st['assistant_query_targets']} | {st['final_answer_targets']} | "
                     f"{c['mean']:.0f} / {c['p95']:.0f} / {c['max']:.0f} | {st['messages_per_dialogue']['mean']:.0f} | "
                     f"`{fe['path']}` | `{fe['sha256'][:16]}…` | {sqc['status']} |")
    toks = sst.get("tokenizers_used", [])
    L.append(f"\nToken statistics: {'computed for locally cached candidate tokenizers ' + str(toks) if toks else 'not computed'}; "
             f"intended student tokenizer: {sst['student_tokenizer_status']}. See `{os.path.relpath(os.path.join(args.sft_dir, 'report.md'), HERE)}`.\n")
    L.append("## Controlled checks\n", )
    L.append("```text")
    for k, v in controlled.items():
        L.append(f"{k + ':':<28} {_pf(v)}")
    L.append(f"tests: {tests_line}")
    L.append("```\n")
    L.append("## Prompt template\n")
    L.append(f"- Frozen canonical template (plan section 24, option 3): the exact upstream MTP `instruction.txt` / "
             f"`last_turn_prompt.txt` files were **not present** in the supplied bundle or parent repository, so one "
             f"canonical template was written from the documented protocol and frozen (see `prompts/README.md`).")
    L.append(f"- prompt-template sha256: `{fz['prompt_template_sha256']}`")
    for e in fz["prompts"]:
        L.append(f"- `{e['path']}`: `{e['sha256']}`")
    L.append("\n## Inventory sampling (NOT applied)\n")
    L.append("| inventory | train rows | natural p | suggested per-row weight |\n|---|---:|---:|---:|")
    for inv, c in sug["train_rows_per_inventory"].items():
        L.append(f"| {inv} | {c} | {sug['natural_probability'][inv]:.3f} | {sug['per_row_weight_for_equal_inventory_probability'][inv]:.3f} |")
    L.append(f"\nSource: `{os.path.relpath(os.path.join(args.traces_dir, 'reports', 'inventory_sampling_suggestion.json'), HERE)}` "
             "(applied = false). Natural-bank vs inventory-balanced sampling is an explicit Job-D decision.\n")
    L.append("## Scope guard\n")
    L.append("No Job-D A100 request, no student SFT started, no Job-D sbatch submitted, no LoRA/full fine-tuning, "
             "no student evaluated on the official 300-row set, official test manifest unmodified "
             f"(file sha256 `{om['official_manifest_file_sha256']}`). ROLLOUT_REPLICATES = 1 (s = 0); "
             "the rollout code accepts `--replicate s` for later multi-seed runs. Note: this cluster has no CPU partition "
             "and rejects jobs without a GPU request, so the CPU-only pipeline job carries `--gres=gpu:1` with "
             "CUDA_VISIBLE_DEVICES emptied (GPU allocated by scheduler policy, never used: "
             f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')!r}).\n")
    L.append("## Job-D-ready paths\n")
    L.append("```text")
    for t in TEACHERS:
        for s in SFT_SPLITS:
            L.append(f"{TEACHER_DISPLAY[t] + ' ' + s + ':':<26} {fz['job_d_ready_paths'][t][s]}")
        L.append("")
    L.append(f"prompt-template hash:      {fz['prompt_template_sha256']}")
    L.append(f"frozen manifest:           {os.path.abspath(args.frozen)}")
    L.append("```")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {args.out} -- status {'READY' if all_ok else 'NOT READY'}")
    for k, v in controlled.items():
        print(f"  {k:<28} {_pf(v)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
