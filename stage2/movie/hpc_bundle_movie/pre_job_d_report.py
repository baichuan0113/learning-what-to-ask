"""Assemble docs/stage2_movie_pre_job_d_report.md from the QC / report / regression / frozen-manifest JSON
files.  Exit 1 if any controlled check fails."""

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


def main(argv=None):
    d = os.path.join(HERE, "data", "movie_recommendation")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=os.path.join(d, "episode_bank_main"))
    ap.add_argument("--traces-dir", default=os.path.join(d, "master_traces"), dest="traces_dir")
    ap.add_argument("--sft-dir", default=os.path.join(d, "sft", "movie_sft_v1"), dest="sft_dir")
    ap.add_argument("--ref-dir", default=os.path.join(d, "teacher_reference"), dest="ref_dir")
    ap.add_argument("--frozen-manifest", default=os.path.join(d, "frozen", "movie_pre_job_d_v1_manifest.json"), dest="frozen")
    ap.add_argument("--pytest-log", default=os.path.join(HERE, "logs", "pipeline_pytest.log"), dest="pytest_log")
    ap.add_argument("--out", default=os.path.join(HERE, "docs", "stage2_movie_pre_job_d_report.md"))
    args = ap.parse_args(argv)
    brep = _j(os.path.join(args.bank, "dataset_report.json"))
    bval = _j(os.path.join(args.bank, "validation.json"))
    mqc = _j(os.path.join(args.traces_dir, "reports", "master_trace_qc.json"))
    mrep = _j(os.path.join(args.traces_dir, "reports", "master_trace_report.json"))
    sqc = _j(os.path.join(args.sft_dir, "sft_qc.json"))
    sst = _j(os.path.join(args.sft_dir, "sft_stats.json"))
    reg = _j(os.path.join(args.ref_dir, "stage1_regression.json"))
    fz = _j(args.frozen)
    pytest_txt = open(args.pytest_log).read() if os.path.exists(args.pytest_log) else ""
    tests_ok = (" passed" in pytest_txt) and ("failed" not in pytest_txt) and ("error" not in pytest_txt.lower())
    tests_line = next((ln.strip() for ln in pytest_txt.splitlines()[::-1] if "passed" in ln), "pytest log missing")
    over = sum(t["n_over_max_seq_length"] for per in sst["teachers"].values() for s in per.values() for t in s["tokens"].values())
    controlled = {
        "bank validated (schema/exclusions)": bval["status"] == "PASS",
        "bank matches official statistics": bool(brep["accepted"]) and bool(brep["gate_applied"]),
        "Stage-1 regression PASS": reg["status"] == "PASS",
        "Master Trace QC": mqc["status"] == "PASS",
        "teacher ordering sanity": bool(mrep.get("ordering_ok")),
        "SFT QC (format/fidelity/causality/leakage)": sqc["status"] == "PASS",
        "same episodes / prompt across teachers": all(v["status"] == "PASS" for k, v in sqc["checks"].items() if k.startswith("cross-teacher")),
        "0 dialogues over max_seq_length 4096": over == 0 and bool(sst["tokenizers_used"]),
        "all tests passing": tests_ok,
    }
    all_ok = all(controlled.values())
    ab, om = mrep["active_bank"], mrep["official_manifest"]
    L = ["# Stage 2 Movie Recommendation — Pre-Job-D readiness report\n",
         f"Generated: {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}  ",
         f"Overall status: **{'READY' if all_ok else 'NOT READY'}**\n", "## Environment source\n", "```text",
         f"execution root:        {fz['execution_root']}",
         f"active bank:           {ab['bank_dir']}  (bank_name={ab['bank_name']}, {ab['num_episodes']} episodes, {ab['num_unique_theta']} unique theta*)",
         f"bank manifest hash:    {ab['bank_manifest_hash']}",
         f"official manifest:     {om['official_manifest_file_sha256']} (file) / {om['official_manifest_sha256_field']} (manifest)",
         f"user model:            deterministic (paper protocol, D1); teacher tau 0.1 (D2); ELBO transform theta = 0.9*sigmoid(z) (10.1)",
         f"python:                {sys.version.split()[0]}", "```\n",
         "## Teacher source files (Stage-1 code reused unchanged + Stage-2 adapter/environment)\n", "| file | sha256 |", "|---|---|"]
    for e in fz["teacher_source_files"]:
        L.append(f"| `{e['path']}` | `{e['sha256']}` |")
    L.append("\n## Stage-1 regression (official 1 000 rows)\n")
    a = reg["parts"]["A_bit_exact_replay"]
    L.append("| teacher | exact trajectories (BT, 5 turns) | required exact | 10-turn top-1 ours vs Stage-1 | ok |")
    L.append("|---|---:|---|---|---|")
    b = reg["parts"].get("B_statistical_match", {})
    for t in TEACHERS:
        bt = b.get(t)
        b_txt = "n/a" if bt is None else "%.3f vs %.3f" % (bt["ours_top1"]["mean"], bt["stage1_top1"]["mean"])
        ok_txt = "PASS" if a[t]["ok"] and (bt is None or bt["ok"]) else "FAIL"
        L.append(f"| {TEACHER_DISPLAY[t]} | {a[t]['exact_trajectory_rate']:.2f} | {'yes' if a[t]['required_exact'] else 'no'} | {b_txt} | {ok_txt} |")
    c = reg["parts"].get("C_deterministic_reference", {})
    if c:
        L.append("\nStage-2 reference (deterministic user, official rows): " + "; ".join(
            f"{TEACHER_DISPLAY[t]} Success@10 {c[t]['success_at_10']['mean']:.3f}" for t in TEACHERS) + "\n")
    L.append("## Master Trace results (movie_master_trace_v1)\n")
    L.append("| teacher | split | traces | Success@10 | norm rank | ref-EIG optimal | ref-EIG regret | wall s/episode | sha256 | QC |")
    L.append("|---|---|---:|---|---|---|---|---|---|---|")
    for t in TEACHERS:
        for s in ("train", "val", "synthetic_test"):
            o = mrep["by_split"][s][t]["overall"]
            fe = fz["master_traces"][f"{s}/{t}"]
            L.append(f"| {TEACHER_DISPLAY[t]} | {s} | {o['episodes']} | {_fmt(o['success@10'])} | {_fmt(o['norm_rank@10'])} | "
                     f"{_fmt(o.get('ref_eig_optimal_rate'))} | {_fmt(o.get('ref_eig_regret_nats'))} | {_fmt(o['wall_time_s'], 1)} | `{fe['sha256'][:16]}…` | {mqc['status']} |")
    L.append(f"\nMaster Trace QC: **{mqc['status']}** ({mqc['n_checks']} checks). Ordering checks: "
             + "; ".join(f"{k}={'PASS' if v['ok'] else 'FAIL'}" for k, v in mrep["ordering_checks"].items()) + "\n")
    L.append("## SFT datasets (movie_sft_v1)\n")
    L.append("| teacher | split | rows | question targets | final targets | chars mean / max | tokens mean / max (Llama-3.1) | over 4096 | sha256 | QC |")
    L.append("|---|---|---:|---:|---:|---|---|---:|---|---|")
    for t in TEACHERS:
        for s in SFT_SPLITS:
            st = sst["teachers"][t][s]
            ch = st["chars_per_dialogue"]
            tk = next(iter(st["tokens"].values()), None)
            fe = fz["sft"][f"{s}/{t}"]
            tk_txt = "n/a" if tk is None else "%.0f / %.0f" % (tk["tokens_per_dialogue"]["mean"], tk["tokens_per_dialogue"]["max"])
            over_txt = "n/a" if tk is None else str(tk["n_over_max_seq_length"])
            L.append(f"| {TEACHER_DISPLAY[t]} | {s} | {st['dialogues']} | {st['assistant_question_targets']} | {st['final_answer_targets']} | "
                     f"{ch['mean']:.0f} / {ch['max']:.0f} | {tk_txt} | {over_txt} | `{fe['sha256'][:16]}…` | {sqc['status']} |")
    L.append("\n## Controlled checks\n```text")
    for k, v in controlled.items():
        L.append(f"{k + ':':<46} {'PASS' if v else 'FAIL'}")
    L.append(f"tests: {tests_line}")
    L.append("```\n")
    L.append("## Prompt template\n")
    L.append(f"- prompt-template sha256: `{fz['prompt_template_sha256']}` (see `prompts/README.md`)")
    for e in fz["prompts"]:
        L.append(f"- `{e['path']}`: `{e['sha256']}`")
    L.append("\n## Scope guard\n")
    L.append("No student training started, no student evaluated on the official rows, official manifest unmodified "
             f"(file sha256 `{om['official_manifest_file_sha256']}`); teacher reference runs on the official rows are not training. "
             "One rollout replicate (s = 0). The CPU-only job carries --gres=gpu:1 with CUDA_VISIBLE_DEVICES emptied "
             f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')!r}).\n")
    L.append("## Job-D-ready paths\n```text")
    for t in TEACHERS:
        for s in SFT_SPLITS:
            L.append(f"{TEACHER_DISPLAY[t] + ' ' + s + ':':<32} {fz['job_d_ready_paths'][t][s]}")
    L.append(f"prompt-template hash:            {fz['prompt_template_sha256']}")
    L.append(f"frozen manifest:                 {os.path.abspath(args.frozen)}")
    L.append("```")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {args.out} -- status {'READY' if all_ok else 'NOT READY'}")
    for k, v in controlled.items():
        print(f"  {k:<46} {'PASS' if v else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
