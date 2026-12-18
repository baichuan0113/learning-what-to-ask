"""Aggregate the read-out diagnostics into <output_dir>/report.md + results.json.

    python evaluation/diagnostics/readout_report.py --config evaluation/diagnostics/configs/readout_diagnostics.yaml

Tables: (1) official-run recap per condition, (2) teacher-prefix read-out per split / condition / prefix source with
the teacher's own success, the reference-posterior oracle and the agreement with the teacher, (3) attribute-swap
probe (same-title vs follows-attributes rates, success under the permuted instance), (4) the decomposition
own-Q/own-R -> own-Q/oracle-R -> teacher-Q/student-R -> teacher-Q/oracle-R -> teacher-Q/teacher-R, (5) findings.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from readout_probes import (OWN, OWN_RUN, E, TEACHER_DISPLAY, load_cfg, oracle_path, out_dir, read_jsonl,  # noqa: E402
                            resolve, student_info, write_json)


def _rate(xs) -> dict:
    xs = [float(bool(x)) for x in xs]
    n = len(xs)
    p = float(np.mean(xs)) if n else float("nan")
    return {"n": n, "mean": p, "sem": float(np.sqrt(p * (1 - p) / n)) if n else float("nan")}


def _mean(xs) -> float:
    xs = [float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def _f(x, d=3) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _pm(r: dict) -> str:
    return "–" if not r or r["n"] == 0 else f"{r['mean']:.3f} ± {r['sem']:.3f}"


def display_of(cfg: dict, cond: str) -> str:
    s = student_info(cfg["_official"], cond)
    return cfg["_official"].get("base_display", "Base") if s is None else s["display"]


def load_official_metrics(cfg: dict) -> Dict[str, dict]:
    out = {}
    for cond in E.conditions_of(cfg["_official"]):
        p = os.path.join(resolve(cfg["official_eval_output_dir"]), cond, "metrics.json")
        if os.path.exists(p):
            with open(p) as f:
                out[cond] = json.load(f)["overall"]
    return out


def load_prefix(cfg: dict) -> Dict[tuple, List[dict]]:
    out = {}
    for p in sorted(glob.glob(os.path.join(out_dir(cfg), "prefix", "*", "*.jsonl"))):
        for r in read_jsonl(p):
            out.setdefault((r["condition"], r["split"], r["prefix_source"]), []).append(r)
    return out


def load_swap(cfg: dict) -> Dict[tuple, List[dict]]:
    out = {}
    for p in sorted(glob.glob(os.path.join(out_dir(cfg), "swap", "*", "*.jsonl"))):
        for r in read_jsonl(p):
            out.setdefault((r["condition"], r["transcript_source"]), []).append(r)
    return out


def load_oracle(cfg: dict) -> Dict[str, dict]:
    out = {}
    for split in ("synthetic_test", "official"):
        p = oracle_path(cfg, split)
        if os.path.exists(p):
            with open(p) as f:
                out[split] = json.load(f)
    return out


def load_rollout_summary(cfg: dict) -> dict:
    p = os.path.join(out_dir(cfg), "teacher_rollouts", "summary.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def prefix_summary(recs: List[dict], oracle_split: Optional[dict]) -> dict:
    teacher = recs[0]["prefix_teacher"]
    rows = [r["row_idx"] for r in recs]
    orc = [oracle_split[str(k)][teacher] for k in rows] if oracle_split and all(
        str(k) in oracle_split and teacher in oracle_split[str(k)] for k in rows) else None
    return {"n": len(recs), "prefix_teacher": teacher,
            "student_success": _rate(r["success_at_10"] for r in recs),
            "teacher_success": _rate(r["teacher_success_at_10"] for r in recs),
            "oracle_success": _rate(o["oracle_success"] for o in orc) if orc else None,
            "p_best_final": _mean(o["p_best_final"] for o in orc) if orc else None,
            "p_best_prior": _mean(o["p_best_prior"] for o in orc) if orc else None,
            "agree_with_teacher": _rate(r["agree_with_teacher"] for r in recs),
            "agree_with_oracle": _rate(r["recommended_idx"] is not None and int(r["recommended_idx"]) == o["oracle_idx"]
                                       for r, o in zip(recs, orc)) if orc else None,
            "mean_norm_rank": _mean(r["norm_rank"] for r in recs),
            "final_parse_rate": _rate(r["final_parse_success"] for r in recs),
            "success_when_identified": _rate(r["success_at_10"] for r, o in zip(recs, orc) if o["p_best_final"] >= 0.5) if orc else None,
            "mean_prefix_repeats": _mean(r["prefix_repeats"] for r in recs)}


def swap_summary(recs: List[dict]) -> dict:
    ident = {r["row_idx"]: r for r in recs if r["variant"] == "identity"}
    perms = [r for r in recs if r["variant"] != "identity"]
    both = [r for r in perms if r["identity_recommended_idx"] is not None and r["recommended_idx"] is not None]
    rep = [r["reproduces_official_run"] for r in ident.values() if r.get("reproduces_official_run") is not None]
    return {"n_rows": len(ident), "n_perm_variants": len(perms),
            "identity_reproduces_official_run": _rate(rep) if rep else None,
            "identity_success": _rate(r["success_at_10"] for r in ident.values()),
            "swapped_success": _rate(r["success_at_10"] for r in perms),
            "identity_norm_rank": _mean(r["norm_rank"] for r in ident.values()),
            "swapped_norm_rank": _mean(r["norm_rank"] for r in perms),
            "same_title_rate": _rate(r["same_title_as_identity"] for r in both),
            "follows_attributes_rate": _rate(r["follows_attributes"] for r in both),
            "neither_rate": _rate((not r["same_title_as_identity"]) and (not r["follows_attributes"]) for r in both),
            "parse_rate_identity": _rate(r["final_parse_success"] for r in ident.values()),
            "parse_rate_swapped": _rate(r["final_parse_success"] for r in perms)}


def swap_verdict(s: dict) -> str:
    if not s or s["same_title_rate"]["n"] == 0:
        return "no data"
    st, fa = s["same_title_rate"]["mean"], s["follows_attributes_rate"]["mean"]
    if fa >= 0.5:
        return "attribute-driven (follows the numbers)"
    if st >= 0.5 and fa <= 0.1:
        return "title-driven (ignores the numbers)"
    if st <= 0.1 and fa <= 0.1:
        return "unstable (neither the title nor the attribute vector is kept)"
    return "mixed"


def build(cfg: dict, write: bool = True) -> dict:
    conds = E.conditions_of(cfg["_official"])
    official = load_official_metrics(cfg)
    prefix = load_prefix(cfg)
    swap = load_swap(cfg)
    oracle = load_oracle(cfg)
    roll = load_rollout_summary(cfg)
    res = {"experiment": cfg["experiment_name"], "conditions": conds, "official": official, "rollouts": roll,
           "prefix": {}, "swap": {}, "own_run_oracle": {}, "decomposition": {}, "findings": []}
    for key, recs in prefix.items():
        cond, split, src = key
        res["prefix"][f"{cond}|{split}|{src}"] = prefix_summary(recs, oracle.get(split))
    for key, recs in swap.items():
        cond, src = key
        res["swap"][f"{cond}|{src}"] = swap_summary(recs)
    off_orc = oracle.get("official") or {}
    for cond in conds:
        lab = OWN_RUN + ":" + cond
        vals = [v[lab] for v in off_orc.values() if lab in v]
        if vals:
            res["own_run_oracle"][cond] = {"n": len(vals), "oracle_success": _rate(v["oracle_success"] for v in vals),
                                          "p_best_final": _mean(v["p_best_final"] for v in vals)}
    # decomposition on the official rows (own teacher where it exists, else Particle-Bayes)
    for cond in conds:
        own = student_info(cfg["_official"], cond)
        src = OWN if own and own["teacher"] in cfg["bayesian_teachers"] else "particle_bayes_eig"
        p = res["prefix"].get(f"{cond}|official|{src}")
        d = {"prefix_source": src, "prefix_teacher": p["prefix_teacher"] if p else None,
             "own_q_own_r": official.get(cond, {}).get("success_at_10"),
             "own_q_oracle_r": (res["own_run_oracle"].get(cond) or {}).get("oracle_success", {}).get("mean"),
             "teacher_q_student_r": p["student_success"]["mean"] if p else None,
             "teacher_q_oracle_r": p["oracle_success"]["mean"] if p and p["oracle_success"] else None,
             "teacher_q_teacher_r": p["teacher_success"]["mean"] if p else None}
        res["decomposition"][cond] = d
    res["findings"] = findings(cfg, res)
    if write:
        write_json(os.path.join(out_dir(cfg), "results.json"), res)
        with open(os.path.join(out_dir(cfg), "report.md"), "w") as f:
            f.write(render(cfg, res))
    return res


def findings(cfg: dict, res: dict) -> List[str]:
    out = []
    for cond, d in res["decomposition"].items():
        if cond == "base" or d["teacher_q_student_r"] is None:
            continue
        name = display_of(cfg, cond)
        parts = []
        if d["own_q_own_r"] is not None:
            parts.append(f"own questions + own read-out {d['own_q_own_r']:.3f}")
        if d["own_q_oracle_r"] is not None:
            parts.append(f"own questions + oracle read-out {d['own_q_oracle_r']:.3f}")
        parts.append(f"{TEACHER_DISPLAY.get(d['prefix_teacher'], d['prefix_teacher'])} questions + student read-out {d['teacher_q_student_r']:.3f}")
        if d["teacher_q_oracle_r"] is not None:
            parts.append(f"same questions + oracle read-out {d['teacher_q_oracle_r']:.3f}")
        if d["teacher_q_teacher_r"] is not None:
            parts.append(f"teacher's own read-out {d['teacher_q_teacher_r']:.3f}")
        out.append(f"{name}: " + " -> ".join(parts) + ".")
        if d["teacher_q_oracle_r"] is not None and d["own_q_oracle_r"] is not None:
            q_loss = d["teacher_q_oracle_r"] - d["own_q_oracle_r"]
            r_loss = d["teacher_q_oracle_r"] - d["teacher_q_student_r"]
            out.append(f"  {name}: with the oracle read-out, the student's own questions cost {q_loss:+.3f} Success@10 versus the "
                       f"teacher's questions; with the teacher's questions, the student's read-out costs {r_loss:+.3f} versus the oracle.")
    for key, s in res["swap"].items():
        cond, src = key.split("|")
        if s["same_title_rate"]["n"]:
            out.append(f"{display_of(cfg, cond)} / {src}: attribute swap -> same title {s['same_title_rate']['mean']:.2f}, "
                       f"follows attributes {s['follows_attributes_rate']['mean']:.2f}, neither {s['neither_rate']['mean']:.2f} "
                       f"(chance for either ≈ 0.025): {swap_verdict(s)}.")
    return out


def render(cfg: dict, res: dict) -> str:
    conds = res["conditions"]
    L = [f"# Read-out diagnostics — {res['experiment']}\n",
         "D2 teacher-prefix read-out (the student only produces the final recommendation after a teacher's 10 questions) and "
         "D1 attribute-swap probe (unseen attribute rows permuted among unchanged titles). Same frozen base / adapters / greedy "
         "decoding as the official evaluation; oracle = posterior mode of the best unseen movie under the 200k-particle reference "
         "posterior (Bayes-optimal read-out for Success@10).\n"]
    if res["official"]:
        L += ["## 1. Official-1000 run (own questions, own read-out)\n",
              "| condition | Success@10 | norm rank | final parse | repeat rate | ref p(best)@10 | oracle read-out on the same transcripts |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for c in conds:
            o = res["official"].get(c, {})
            oo = res["own_run_oracle"].get(c)
            L.append(f"| {display_of(cfg, c)} | {_f(o.get('success_at_10'))} | {_f(o.get('mean_norm_rank'))} | "
                     f"{_f(o.get('final_parse_rate'))} | {_f(o.get('repeated_question_rate'))} | {_f(o.get('ref_p_best_at_10'))} | "
                     f"{_pm(oo['oracle_success']) if oo else '–'} |")
        L.append("")
    if res["rollouts"]:
        L += ["## 2. Bayesian teachers rolled out on the official rows (prefix sources)\n",
              "| teacher | rows | Success@10 | expected (M-A reference) | norm rank | repeat rate | s/row | status |", "|---|---:|---:|---:|---:|---:|---:|---|"]
        for t, s in res["rollouts"].items():
            L.append(f"| {TEACHER_DISPLAY.get(t, t)} | {s['rows']} | {s['success_at_10']:.3f} | {_f(s.get('expected_success_at_10'))} | "
                     f"{s['mean_norm_rank']:.3f} | {s['repeat_rate']:.3f} | {s['mean_wall_s']:.1f} | {s['status']} |")
        L.append("")
    for split, title in (("official", "official 1000 rows"), ("synthetic_test", "synthetic_test 400 rows")):
        keys = [k for k in res["prefix"] if k.split("|")[1] == split]
        if not keys:
            continue
        L += [f"## 3. Teacher-prefix read-out — {title}\n",
              "| condition | prefix | n | student Success@10 | teacher's own | oracle | p(best) after prefix | agree w/ teacher | agree w/ oracle | norm rank | success when identified (p(best) ≥ 0.5) | parse |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for c in conds:
            for src in cfg["prefix_sources"]:
                p = res["prefix"].get(f"{c}|{split}|{src}")
                if not p:
                    continue
                L.append(f"| {display_of(cfg, c)} | {src} = {TEACHER_DISPLAY.get(p['prefix_teacher'], p['prefix_teacher'])} | {p['n']} | "
                         f"{_pm(p['student_success'])} | {_f(p['teacher_success']['mean'])} | "
                         f"{_f(p['oracle_success']['mean']) if p['oracle_success'] else '–'} | {_f(p['p_best_final'])} | "
                         f"{_f(p['agree_with_teacher']['mean'])} | {_f(p['agree_with_oracle']['mean']) if p['agree_with_oracle'] else '–'} | "
                         f"{_f(p['mean_norm_rank'])} | {_pm(p['success_when_identified']) if p['success_when_identified'] else '–'} | "
                         f"{_f(p['final_parse_rate']['mean'])} |")
        L.append("")
    if res["swap"]:
        L += ["## 4. Attribute-swap probe — official rows, unseen attribute rows permuted among the titles\n",
              "| condition | transcript | rows | identity reproduces the official run | Success@10 identity → swapped | norm rank identity → swapped | same title | follows attributes | neither | parse (swapped) | verdict |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for c in conds:
            for src in cfg["swap"]["transcript_sources"]:
                s = res["swap"].get(f"{c}|{src}")
                if not s:
                    continue
                L.append(f"| {display_of(cfg, c)} | {src} | {s['n_rows']} | "
                         f"{_f(s['identity_reproduces_official_run']['mean'], 2) if s['identity_reproduces_official_run'] else 'n/a'} | "
                         f"{_f(s['identity_success']['mean'])} → {_f(s['swapped_success']['mean'])} | "
                         f"{_f(s['identity_norm_rank'])} → {_f(s['swapped_norm_rank'])} | {_pm(s['same_title_rate'])} | "
                         f"{_pm(s['follows_attributes_rate'])} | {_f(s['neither_rate']['mean'])} | {_f(s['parse_rate_swapped']['mean'])} | {swap_verdict(s)} |")
        L.append("")
    if res["decomposition"]:
        L += ["## 5. Decomposition on the official rows (Success@10)\n",
              "| student | prefix teacher | own Q + own R (official run) | own Q + oracle R | teacher Q + student R | teacher Q + oracle R | teacher Q + teacher R |",
              "|---|---|---:|---:|---:|---:|---:|"]
        for c in conds:
            d = res["decomposition"][c]
            L.append(f"| {display_of(cfg, c)} | {TEACHER_DISPLAY.get(d['prefix_teacher'], d['prefix_teacher']) if d['prefix_teacher'] else '–'} | "
                     f"{_f(d['own_q_own_r'])} | {_f(d['own_q_oracle_r'])} | {_f(d['teacher_q_student_r'])} | "
                     f"{_f(d['teacher_q_oracle_r'])} | {_f(d['teacher_q_teacher_r'])} |")
        L.append("")
    if res["findings"]:
        L += ["## 6. Findings (auto-generated)\n"] + [f"- {x}" for x in res["findings"]] + [""]
    L.append("READOUT DIAGNOSTICS REPORT COMPLETE\n")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)
    res = build(cfg, write=True)
    print(render(cfg, res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
