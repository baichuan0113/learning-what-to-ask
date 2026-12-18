"""Stage 3b FINAL report generator (plan sections 19, 26, 27; Phase 7): combines the three leave-one-task-out directions of the option-1
(joint policy + ranking) experiment into docs/final_stage3b_report.md — Table 0 (training), Table 1 (source validation manipulation check),
Table 2 (held-out criterion transfer), Table 3 (paired contrasts), Figure-1 data (held-out normalized regret by task x condition), the
shortcut / leakage diagnostics, the plan-section-27 case per direction, the cross-direction verdict (section 19), the letter-only pilot as
an appendix and the manifest hashes (section 25).  Directions whose results.json does not exist yet are reported as PENDING, so the report
can be regenerated at any time:

    python evaluation/final_report.py --out docs/final_stage3b_report.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3B = os.path.abspath(os.path.join(HERE, ".."))

# held-out task -> evaluation configs in order of preference (full bank first, pilot fallback) + the Slurm jobs that produce them
DIRECTIONS = [
    {"direction": "MW_to_C", "sources": "movie + word", "held_out": "circuit", "bank": "heldout_circuit",
     "configs": ["configs/eval/circuit_joint_rows300.yaml", "configs/eval/circuit_pilot_joint.yaml"],
     "jobs": "training 532120 soft / 532121 shuffled / 532122 hard; evaluation 532123 (rows 0-99) -> 532257 (rows 0-299)"},
    {"direction": "MC_to_W", "sources": "movie + circuit", "held_out": "word", "bank": "heldout_word",
     "configs": ["configs/eval/word_joint_rows400.yaml"],
     "jobs": "training 532251 soft / 532252 shuffled (failed at its final save on a HOME disk-quota error after 675/675 updates; adapter_final rebuilt from checkpoint-675); evaluation 532485 (rows 0-399; 532255 cancelled by the dependency)"},
    {"direction": "CW_to_M", "sources": "circuit + word", "held_out": "movie", "bank": "heldout_movie",
     "configs": ["configs/eval/movie_joint_rows1000.yaml"],
     "jobs": "training 532253 soft / 532254 shuffled; evaluation per condition x variant 532298-532307 (base, joint_soft) + 532272 / 532274 / 532275 + 532308 (summary; rows 0-999)"},
]
ROLE_NAMES = {"soft": ("joint_soft", "soft_eig", "soft_lr1e3_ep1"), "shuffled": ("joint_shuffled", "shuffled_eig"), "hard": ("joint_hard", "hard_eig"),
              "base": ("base",), "trackc": ("trackc_s3a", "trackc_s3b", "trackc_s3c"), "indomain": ("indomain_circuit", "indomain_word", "indomain_movie")}
ROLE_LABEL = {"base": "Base", "shuffled": "Shuffled-EIG (joint; control)", "hard": "Hard-EIG (joint)", "soft": "Soft-EIG (joint; primary)",
              "trackc": "Track C student (policy only)", "indomain": "Stage-2 in-domain student (ceiling)"}
ROLE_ORDER = ["base", "shuffled", "hard", "soft", "trackc", "indomain"]


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(STAGE3B, p)


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def roles_of(cfg):
    role = {}
    for c in cfg["conditions"]:
        for r, names in ROLE_NAMES.items():
            if c in names:
                role[r] = c
    return role


def load_direction(d):
    """First config whose results.json exists -> (cfg, results, config path); else None."""
    for c in d["configs"]:
        cfg = yaml.safe_load(open(resolve(c)))
        p = os.path.join(resolve(cfg["output_dir"]), "results.json")
        if os.path.exists(p):
            return cfg, json.load(open(p)), c, p
    return None


def random_choice_regret(bank_path, rows=None, tol=1e-3):
    """Expected normalized regret of a uniform-random choice on the contrast examples (reference line for Table 2 / Figure 1)."""
    tot, n = 0.0, 0
    with open(resolve(bank_path)) as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            if rows is not None and int(e.get("row_idx", 0)) >= rows:
                continue
            g = e["eig_raw"]
            gmax, gmin = max(g), min(g)
            if gmax - gmin < tol:
                continue
            tot += sum((gmax - x) / (gmax - gmin) for x in g) / len(g)
            n += 1
    return (tot / n) if n else None, n


def ci_below_zero(e, key="norm_regret"):
    return bool(e) and e[key]["ci"][1] < 0


def ci_above_zero(e, key="norm_regret"):
    return bool(e) and e[key]["ci"][0] > 0


def classify(cfg, R, bank):
    """Plan section 27, applied mechanically on normalized regret (95 % CI must exclude 0)."""
    role = roles_of(cfg)
    S, SH, H = role.get("soft"), role.get("shuffled"), role.get("hard")
    C = R["contrasts"].get(bank, {})
    source = [b for b, s in cfg["banks"].items() if not s.get("primary")]
    if not S or f"{S} - base" not in C:
        return "–", "no Soft-EIG result", {}
    src = {}
    for b in source:
        s_, b_ = R["banks"].get(b, {}).get(S), R["banks"].get(b, {}).get("base")
        if s_ and b_:
            src[b] = (s_["primary"]["norm_regret"], b_["primary"]["norm_regret"], max(s_["chosen_letter_shares"].values()))
    src_ok = bool(src) and all(v[0] < v[1] and v[2] < 0.9 for v in src.values())
    sb = ci_below_zero(C.get(f"{S} - base"))
    ss = ci_below_zero(C.get(f"{S} - {SH}")) if SH else None
    sh = ci_below_zero(C.get(f"{S} - {H}")) if H else None
    hb = ci_below_zero(C.get(f"{H} - base")) if H else None
    flags = {"src_ok": src_ok, "soft<base": sb, "soft<shuffled": ss, "soft<hard": sh, "hard<base": hb,
             "soft>base": ci_above_zero(C.get(f"{S} - base")), "soft>shuffled": ci_above_zero(C.get(f"{S} - {SH}")) if SH else None}
    if not src_ok:
        return "E", "source-task ranking not learned in-domain -> the held-out result is uninterpretable", flags
    if sb and ss:
        return ("A+B" if sh else "A"), "Soft-EIG beats Base AND Shuffled on the held-out task" + (" and Hard-EIG" if sh else "") + " -> evidence of EIG-criterion transfer", flags
    if sb and not ss:
        return "C", "Soft-EIG beats Base but not Shuffled" + (" (Hard-EIG beats Base too)" if hb else "") + " -> generic ranking / format training rather than EIG-specific transfer", flags
    neg = [n for n, w in (("Base", flags["soft>base"]), ("Shuffled", flags["soft>shuffled"])) if w]
    txt = "source ranking learned, held-out transfer null (Soft-EIG does not beat Base) -> the information-value criterion stays task-specific under two-source training"
    if neg:
        txt += "; NEGATIVE transfer: Soft-EIG is significantly worse than " + " and ".join(neg) + " on held-out regret"
    return "D", txt, flags


def training_rows(direction):
    rows = []
    for cond in ("soft", "shuffled", "hard"):
        p = os.path.join(STAGE3B, "outputs", "train", f"{direction}_joint_{cond}", "metrics.json")
        if not os.path.exists(p):
            rows.append((cond, None))
            continue
        m = json.load(open(p))
        fe = m.get("final_eval", {})
        sha = ""
        sp = os.path.join(os.path.dirname(p), "adapter_final_sha256.txt")
        if os.path.exists(sp):
            sha = open(sp).read().split()[0][:12]
        rows.append((cond, {"a": m["sources"]["a"]["task"], "b": m["sources"]["b"]["task"], "steps": m.get("global_steps"),
                            "runtime_min": (m.get("training_runtime_s") or 0) / 60, "best": os.path.basename(str(m.get("best_model_checkpoint", ""))),
                            "dlg_a": fe.get("eval_a_dlg_loss"), "dlg_b": fe.get("eval_b_dlg_loss"), "rank_a": fe.get("eval_a_rank_loss"), "rank_b": fe.get("eval_b_rank_loss"),
                            "top1_a": fe.get("eval_a_rank_hard_top1"), "top1_b": fe.get("eval_b_rank_hard_top1"),
                            "share_a": fe.get("eval_a_rank_choice_max_share"), "share_b": fe.get("eval_b_rank_choice_max_share"),
                            "job": m.get("slurm_job_id"), "sha": sha, "train_loss": (m.get("train_result") or {}).get("train_loss")}))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/final_stage3b_report.md")
    ap.add_argument("--title", default="Stage 3b final report — cross-task transfer of the EIG criterion (option 1: joint policy + ranking)")
    args = ap.parse_args(argv)
    loaded = {d["direction"]: load_direction(d) for d in DIRECTIONS}
    L = [f"# {args.title}", "",
         f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} by `evaluation/final_report.py`.  Plan: `stage3/stepbystep/stage3b_eig_criterion_transfer_implementation_plan.md` "
         "+ six amendments; option 1 (joint policy + ranking loss, deviation 10 in `docs/implementation_report.md`) chosen by the user on 2026-09-17 after the "
         "letter-only ranker stayed at the content-blind marginal in-domain (Case E; appendix A).  Metrics on the contrast examples (EIG spread >= 1e-3); Top-1 is "
         "tie-aware; normalized EIG regret = (g_max - g_chosen) / (g_max - g_min) is the primary cross-task metric (section 17.3); NDCG@8 on min-max EIG relevance; "
         "pairwise = fraction of candidate pairs (|dEIG| > tol) ordered like the EIG (tied logits count 0.5).  Paired contrasts: episode-clustered bootstrap "
         "(10,000 resamples, seed 0), 95 % percentile CI, two-sided bootstrap p.  One seed per condition.", ""]
    # ---- status + headline
    L += ["## 0. Status and headline", "", "| Direction (sources -> held-out) | Evaluation used | Status | Case (section 27) | Jobs |", "|---|---|---|---|---|"]
    cases = {}
    for d in DIRECTIONS:
        got = loaded[d["direction"]]
        if not got:
            L.append(f"| {d['direction']} ({d['sources']} -> {d['held_out']}) | – | PENDING | – | {d['jobs']} |")
            continue
        cfg, R, cpath, _ = got
        case, txt, flags = classify(cfg, R, d["bank"])
        cases[d["direction"]] = (case, txt, flags)
        rows = cfg["banks"][d["bank"]].get("rows", "all")
        L.append(f"| {d['direction']} ({d['sources']} -> {d['held_out']}) | `{cpath}` (rows < {rows}) | COMPLETE | **{case}** | {d['jobs']} |")
    n_pos = sum(1 for c in cases.values() if c[0].startswith("A"))
    n_done = len(cases)
    L += ["", f"Cross-direction rule (section 19): criterion transfer is claimed only if Soft-EIG beats Base AND Shuffled-EIG (95 % CI of both normalized-regret "
          f"differences below 0) in at least 2 of the 3 directions.  Directions with Case A so far: **{n_pos} of {n_done} evaluated** ({3 - n_done} pending).", ""]
    if n_done == 3:
        verdict = ("CRITERION TRANSFER: YES (>= 2 of 3 directions Case A)" if n_pos >= 2 else
                   ("SINGLE-DIRECTION positive only (1 of 3) — not claimed as generalization (section 19)" if n_pos == 1 else "CRITERION TRANSFER: NO in all three directions"))
        L += [f"**Verdict: {verdict}.**", ""]
        for dd in DIRECTIONS:
            c = cases[dd["direction"]]
            L.append(f"- {dd['direction']} -> {dd['held_out']}: Case {c[0]} — {c[1]}.")
        L.append("")
    else:
        for dd in DIRECTIONS:
            if dd["direction"] in cases:
                c = cases[dd["direction"]]
                L.append(f"- {dd['direction']} -> {dd['held_out']}: Case {c[0]} — {c[1]}.")
        L.append("")
    # ---- design recap
    L += ["## 1. Design recap", "",
          "- Conditions per direction (all Llama-3.1-8B-Instruct + LoRA r 32 / alpha 64, Stage-2 recipe, lr 2e-4 cosine, 3 epochs x 225 updates, 2 GPUs, seed 0): "
          "**Base** (no training); **joint Shuffled-EIG** (same compute, ranking targets permuted within each candidate set — the decisive control); **joint Hard-EIG** "
          "(MW -> C only: cross-entropy on a seeded random optimal candidate; never learns even in-domain, so it was dropped for the other two directions); "
          "**joint Soft-EIG** (primary: 8-way KL to softmax(EIG / tau)); plus two zero-ranking-training references, the **Track C** cross-task policy student "
          "(canonical interface, no ranking loss) and the **Stage-2 in-domain** ELBO+EIG student of the held-out task (ceiling of this ranking interface for a policy student).",
          "- Joint objective (deviation 10): per microbatch 0.5 (CE_dialogue_A + L_rank_A) + 0.5 (CE_dialogue_B + L_rank_B); dialogues = the canonical (Track C) 1,800-row "
          "Stage-3 subsets with the Stage-2 assistant-token loss; ranking examples = the Stage 3b source banks (train: 4 states x 1 set per dialogue, low-contrast sets excluded), "
          "drawn afresh per epoch; checkpoint = best balanced validation sum (100 val dialogues + the ranking val bank per source).  The held-out task is never read.",
          "- Held-out banks (evaluation only; section 15): official test rows, 4 states x 2 candidate sets per rollout, EIG-greedy and uniform-random history policies, "
          "K = 8 legal candidates, letters A-H randomized (hard-target positions balanced).  Circuit official-300 (4,800 examples, 1,140 low-contrast), word official-400 "
          "(6,138 / 4,392 low-contrast), movie official-1000 (16,000 / 0).", ""]
    # ---- Table 0 training
    L += ["## 2. Table 0 — joint training runs (validation at the selected checkpoint)", "",
          "| Direction | Condition | Slurm | updates | runtime min | best ckpt | dialogue CE A / B | rank loss A / B | rank Top-1 A / B (hard, val) | max letter share A / B | adapter sha256 |",
          "|---|---|---|---:|---:|---|---|---|---|---|---|"]
    for d in DIRECTIONS:
        for cond, m in training_rows(d["direction"]):
            if m is None:
                note = "not run (Hard-EIG dropped after MW_to_C: it never learns even in-domain)" if cond == "hard" and d["direction"] != "MW_to_C" else "PENDING"
                L.append(f"| {d['direction']} | {cond} | – | – | – | – | – | – | – | – | {note} |")
            else:
                L.append(f"| {d['direction']} | {cond} ({m['a']} / {m['b']}) | {m['job']} | {m['steps']} | {m['runtime_min']:.0f} | {m['best']} | {f3(m['dlg_a'])} / {f3(m['dlg_b'])} | "
                         f"{f3(m['rank_a'])} / {f3(m['rank_b'])} | {f3(m['top1_a'])} / {f3(m['top1_b'])} | {f3(m['share_a'])} / {f3(m['share_b'])} | {m['sha']} |")
    L += ["", "Rank loss = KL(softmax(EIG / tau) || model) for soft / shuffled (content-blind marginal ~0.33-0.36), CE for hard (ln 8 = 2.079 at chance).  "
          "`adapter_final` is the best-by-validation checkpoint (load_best_model_at_end).", ""]
    # ---- Table 1 source validation
    L += ["## 3. Table 1 — source validation manipulation check (section 20)", ""]
    for d in DIRECTIONS:
        got = loaded[d["direction"]]
        L.append(f"### {d['direction']} ({d['sources']} -> {d['held_out']})")
        L.append("")
        if not got:
            L += ["PENDING.", ""]
            continue
        cfg, R, _, _ = got
        role = roles_of(cfg)
        source = [b for b, s in cfg["banks"].items() if not s.get("primary")]
        L += ["| Model | " + " | ".join(f"{b}: norm regret ↓ / Top-1 ↑ / NDCG ↑ / pairwise ↑ / max letter share" for b in source) + " |", "|---|" + "---|" * len(source)]
        for r in ROLE_ORDER:
            c = role.get(r)
            if not c:
                continue
            cells = []
            for b in source:
                e = R["banks"].get(b, {}).get(c)
                cells.append("–" if not e else f"{f3(e['primary']['norm_regret'])} / {f3(e['primary']['top1'])} / {f3(e['primary']['ndcg'])} / {f3(e['primary']['pairwise'])} / {f3(max(e['chosen_letter_shares'].values()))}")
            L.append(f"| {ROLE_LABEL[r]} | " + " | ".join(cells) + " |")
        chance = {b: R["banks"].get(b, {}).get("base", {}).get("primary", {}).get("chance_top1") for b in source}
        L += ["", "Chance Top-1 (tied-optimal fraction): " + ", ".join(f"{b} {f3(v)}" for b, v in chance.items()) + ".  Requirement: Soft-EIG norm regret < Base on every source bank, "
              "non-degenerate letter distribution (max share < 0.9).  " + ("PASS" if cases[d['direction']][2].get("src_ok") else "FAIL") + " for the Soft arm.", ""]
    # ---- Table 2 held-out
    L += ["## 4. Table 2 — held-out EIG criterion transfer (section 26)", ""]
    fig = []
    for d in DIRECTIONS:
        got = loaded[d["direction"]]
        L.append(f"### Held-out {d['held_out']} ({d['direction']})")
        L.append("")
        if not got:
            L += ["PENDING.", ""]
            continue
        cfg, R, _, _ = got
        role = roles_of(cfg)
        b = d["bank"]
        spec = cfg["banks"][b]
        rr, nn = random_choice_regret(spec["path"], spec.get("rows"))
        L += ["| Model | n | Top-1 ↑ | norm regret ↓ | NDCG@8 ↑ | pairwise ↑ | raw EIG regret ↓ | EIG-history states: norm regret | random-history states: norm regret | max letter share |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        figrow = {"task": d["held_out"], "random": rr}
        for r in ROLE_ORDER:
            c = role.get(r)
            e = R["banks"].get(b, {}).get(c) if c else None
            if not e:
                continue
            p, bp = e["primary"], e["by_policy"]
            figrow[r] = p["norm_regret"]
            L.append(f"| {ROLE_LABEL[r]} | {p['n']} | {f3(p['top1'])} | {f3(p['norm_regret'])} | {f3(p['ndcg'])} | {f3(p['pairwise'])} | {p['raw_regret']:.4f} | "
                     f"{f3(bp.get('eig', {}).get('norm_regret'))} | {f3(bp.get('random', {}).get('norm_regret'))} | {f3(max(e['chosen_letter_shares'].values()))} |")
        base = R["banks"].get(b, {}).get("base")
        fig.append(figrow)
        L += ["", f"Bank `{spec['path']}` rows < {spec.get('rows', 'all')}; chance Top-1 {f3(base['primary']['chance_top1']) if base else 'n/a'}; uniform-random-choice norm regret "
              f"{f3(rr)} (pairwise 0.5); low-contrast sets excluded {base['n_low_contrast'] if base else 'n/a'}.", ""]
    # ---- Table 3 contrasts
    L += ["## 5. Table 3 — paired contrasts on the held-out banks (B − A; section 18)", ""]
    for d in DIRECTIONS:
        got = loaded[d["direction"]]
        L.append(f"### Held-out {d['held_out']} ({d['direction']})")
        L.append("")
        if not got:
            L += ["PENDING.", ""]
            continue
        cfg, R, _, _ = got
        C = R["contrasts"].get(d["bank"], {})
        L += ["| B − A | examples / episodes | Δ norm regret ↓ | Δ Top-1 ↑ | Δ NDCG ↑ | Δ pairwise ↑ |", "|---|---:|---|---|---|---|"]
        for name, e in C.items():
            f = lambda k: f"{e[k]['mean']:+.3f} [{e[k]['ci'][0]:+.3f}, {e[k]['ci'][1]:+.3f}] (p {e[k]['p']:.3g})"  # noqa: E731
            L.append(f"| {name} | {e['norm_regret']['n_examples']} / {e['norm_regret']['n_clusters']} | {f('norm_regret')} | {f('top1')} | {f('ndcg')} | {f('pairwise')} |")
        L.append("")
    # ---- Figure 1 data
    L += ["## 6. Figure 1 data — held-out normalized EIG regret by task x condition (lower is better; raw EIG is never pooled across tasks)", "",
          "| Held-out task | uniform random | Base | Shuffled-EIG (joint) | Hard-EIG (joint) | Soft-EIG (joint) | Track C policy student | Stage-2 in-domain student |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in fig:
        L.append(f"| {row['task']} | {f3(row.get('random'))} | {f3(row.get('base'))} | {f3(row.get('shuffled'))} | {f3(row.get('hard'))} | {f3(row.get('soft'))} | {f3(row.get('trackc'))} | {f3(row.get('indomain'))} |")
    for d in DIRECTIONS:
        if not loaded[d["direction"]]:
            L.append(f"| {d['held_out']} | PENDING | | | | | | |")
    L.append("")
    # ---- shortcut diagnostics
    L += ["## 7. Shortcut / leakage diagnostics on the held-out banks (section 21)", ""]
    for d in DIRECTIONS:
        got = loaded[d["direction"]]
        L.append(f"### Held-out {d['held_out']} ({d['direction']})")
        L.append("")
        if not got:
            L += ["PENDING.", ""]
            continue
        cfg, R, _, _ = got
        disp = {c: v.get("display", c) for c, v in cfg["conditions"].items()}
        L += ["| Model | variant | Top-1 | norm regret | NDCG | pairwise | note |", "|---|---|---:|---:|---:|---:|---|"]
        for c, vs in R.get("variants", {}).items():
            e0 = R["banks"].get(d["bank"], {}).get(c)
            if e0:
                p = e0["primary"]
                L.append(f"| {disp.get(c, c)} | none | {f3(p['top1'])} | {f3(p['norm_regret'])} | {f3(p['ndcg'])} | {f3(p['pairwise'])} | reference |")
            for v, e in vs.items():
                p = e["primary"]
                L.append(f"| {disp.get(c, c)} | {v} | {f3(p['top1'])} | {f3(p['norm_regret'])} | {f3(p['ndcg'])} | {f3(p['pairwise'])} | {e.get('note', '')} |")
        L += ["", "permuted: letters A-H re-assigned to the same payloads (a content-based ranker keeps its choice; 'same payload chosen' = agreement rate); no_task_name: task names "
              "replaced by generic descriptions; no_history: the dialogue history removed; anon_payload: candidate payloads replaced by anonymous ids (must collapse to chance).", ""]
    # ---- interpretation
    L += ["## 8. Interpretation (section 27 rules, applied mechanically; section 19 cross-direction rule)", ""]
    for d in DIRECTIONS:
        if d["direction"] not in cases:
            L.append(f"- {d['direction']} -> {d['held_out']}: PENDING.")
            continue
        case, txt, flags = cases[d["direction"]]
        fl = ", ".join(f"{k} {'yes' if v else ('no' if v is not None else 'n/a')}" for k, v in flags.items())
        L.append(f"- **{d['direction']} -> {d['held_out']}: Case {case}** — {txt}.  Checks: {fl}.")
    L += ["", "Reading guide: Case A = criterion transfer (Soft beats Base and Shuffled); B = Soft also beats Hard; C = generic ranking-format gain (beats Base, not "
          "Shuffled); D = source learned, held-out null; E = source not learned.  Section 28: a negative here does not contradict Stage 3a, and a positive ranking "
          "result would never be described as full policy transfer.", ""]
    # ---- appendix: letter-only pilot
    L += ["## Appendix A — letter-only ranking pilot (plan section 14 as written; MW -> C, circuit rows 0-99)", ""]
    for c, title in (("configs/eval/circuit_pilot.yaml", "3 epochs (`docs/pilot_report.md`)"), ("configs/eval/circuit_pilot_epoch1.yaml", "epoch 1 (`docs/pilot_report_epoch1.md`)"),
                     ("configs/eval/circuit_pilot_lrprobe.yaml", "lr 1e-3 probe, epoch 1 (`docs/pilot_report_lrprobe.md`)")):
        if not os.path.exists(resolve(c)):
            continue
        cfg = yaml.safe_load(open(resolve(c)))
        p = os.path.join(resolve(cfg["output_dir"]), "results.json")
        if not os.path.exists(p):
            continue
        R = json.load(open(p))
        role = roles_of(cfg)
        b = [bb for bb, s in cfg["banks"].items() if s.get("primary")][0]
        source = [bb for bb in cfg["banks"] if bb not in (b,) and "teacher" not in bb]
        case, txt, flags = classify(cfg, R, b)
        L += [f"**{title}** — Case {case}: {txt}.", "", "| Model | held-out circuit: Top-1 / norm regret / pairwise / max letter share | " +
              " | ".join(f"{s}: norm regret / Top-1 / max share" for s in source) + " |", "|---|---|" + "---|" * len(source)]
        for r in ("base", "shuffled", "hard", "soft"):
            cc = role.get(r)
            e = R["banks"].get(b, {}).get(cc) if cc else None
            if not e:
                continue
            p_ = e["primary"]
            cells = []
            for s in source:
                es = R["banks"].get(s, {}).get(cc)
                cells.append("–" if not es else f"{f3(es['primary']['norm_regret'])} / {f3(es['primary']['top1'])} / {f3(max(es['chosen_letter_shares'].values()))}")
            L.append(f"| {ROLE_LABEL[r].replace('(joint; ', '(letter-only; ').replace('(joint)', '(letter-only)')} | {f3(p_['top1'])} / {f3(p_['norm_regret'])} / {f3(p_['pairwise'])} / "
                     f"{f3(max(e['chosen_letter_shares'].values()))} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["The letter-only ranker (loss on the single candidate-letter token only) never left the content-blind marginal at lr 2e-4 or 1e-3 (train KL flat at ~0.33, one letter "
          "for ~100 % of validation examples), so its held-out numbers only reflect the removal of the base's letter-position habit; this motivated option 1.", ""]
    # ---- manifests
    L += ["## Appendix B — manifests (section 25)", ""]
    for name, p in (("circuit official-300 bank", "data/eval/circuit_official300/bank.manifest.json"), ("word official-400 bank", "data/eval/word_official400/bank.manifest.json"),
                    ("movie official-1000 bank", "data/eval/movie_official1000/bank.manifest.json")):
        if os.path.exists(resolve(p)):
            m = json.load(open(resolve(p)))
            L.append(f"- {name}: sha256 `{m.get('sha256', '')[:16]}…`, {m.get('n_examples')} examples ({m.get('n_low_contrast')} low-contrast), prompt template `{m.get('prompt_template_sha256', '')[:12]}…`, "
                     f"reference `{m.get('reference_method')}`, hard-target letter counts {m.get('hard_target_position_counts')}.")
    for d in DIRECTIONS:
        for cond, m in training_rows(d["direction"]):
            if m:
                L.append(f"- adapter {d['direction']}_joint_{cond}: `outputs/train/{d['direction']}_joint_{cond}/adapter_final` sha256 `{m['sha']}…` (Slurm {m['job']}); config `configs/train/{d['direction']}_joint_{cond}.yaml`.")
    L += ["- Source ranking datasets: `data/source/<task>/{train,val}.manifest.json`; training manifests: `outputs/train/<run>/metrics.json` (base model revision, candidate token ids, "
          "prompt hash, LoRA / optimizer config, seeds, data hashes); evaluation: `outputs/eval/<run>/results.json` + per-condition `<bank>/<condition>.jsonl` (stored logits).", "",
          "## Limits (amendment 6)", "",
          "This tests valuation among 8 given legal actions only (the candidate generator, legality and read-out are supplied); the free-form Stage 3a negative (repetition beyond "
          "the source horizon, no read-out) stands regardless; one seed per condition; the movie reference EIG is the frozen particle approximation, circuit and word are exact; "
          "the base's letter-position habit means 'beating the base' alone is not evidence — the Shuffled-EIG arm is the control that matters.", ""]
    os.makedirs(os.path.dirname(os.path.abspath(resolve(args.out))), exist_ok=True)
    open(resolve(args.out), "w").write("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
