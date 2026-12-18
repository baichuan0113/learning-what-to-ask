"""P0 pilot report (stage3 plan rev 2, section 4): gate G0, foreign-state behaviour and the single-source transfer matrix
(Table C).  Pure post-processing of the P0 evaluation directories + the Stage-2 in-domain official runs (diagonal); no model.

    python stage3/evaluation/p0_report.py [--out docs/p0_report.md] [--json docs/p0_report.json]

Gate G0 (plan section 4, fixed before P0 ran): for every Stage-2 student on every foreign task, the fraction of turns with a
parseable native action after `s3` stripping (circuit `<query>`, movie `<question>` pair, word `<attempt>`).  G0 passes iff all
six values are >= 0.90.  Incomplete pairs are reported with the rows done and the best value still reachable if every remaining
turn parsed; a pair whose bound is < 0.90 already fails.  Nothing is invented for missing rows."""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from oracle_metrics import per_episode  # noqa: E402
from prelim_table import BINARY, mcnemar_exact, paired_bootstrap, wilcoxon_p  # noqa: E402

STAGE3 = os.path.dirname(HERE)
STAGE2 = os.path.join(os.path.dirname(STAGE3), "stage2")
G0_THRESHOLD = 0.90
TASKS = ("circuit", "movie", "word")
ROW_KEY = {"circuit": "official_row_idx", "movie": "official_row_idx", "word": "row_idx"}
PARSE_KEY = {"circuit": "parsed_query", "movie": "parsed_titles", "word": "parsed_attempt"}
NATIVE_TAG = {"circuit": "query", "movie": "question", "word": "attempt"}
MAX_TURNS = {"circuit": 18, "movie": 10, "word": 40}
S3_BUDGET = {"circuit": "256 / 128", "movie": "256 / 640", "word": "1,024"}
N_ROWS = {"circuit": 300, "movie": 400, "word": 400}
SOURCES = ("circuit", "movie", "word")
SOURCE_DISPLAY = {"circuit": "Circuit ELBO+EIG (action-only)", "movie": "Movie ELBO+EIG v2", "word": "Word ELBO+EIG v2"}
# P0 runs: task -> (dir, base condition, {source: condition})
P0 = {"circuit": ("outputs/p0_circuit_official300_seed0", "base", {"movie": "movie_elbo_eig_v2_student", "word": "word_elbo_eig_v2_student"}),
      "movie": ("outputs/p0_movie_official400_seed0", "base_s3", {"circuit": "circuit_elbo_eig_student", "word": "word_elbo_eig_v2_student"}),
      "word": ("outputs/p0_word_official400_seed0", "base", {"circuit": "circuit_elbo_eig_student", "movie": "movie_elbo_eig_v2_student"})}
# Stage-2 in-domain official runs (diagonal of Table C): task -> (dir, in-domain ELBO+EIG condition, protocol note)
IN_DOMAIN = {"circuit": ("circuit/hpc_bundle/outputs/stage2_circuit/eval_official300_4cond_seed0", "elbo_eig_student", "v1, Slurm 523127"),
             "movie": ("movie/hpc_bundle_movie/outputs/stage2_movie/eval_official1000_v2_seed0", "elbo_eig_student_v2", "v2 prompt, Slurm 529988-529993, rows 0-399 of 1,000"),
             "word": ("word/hpc_bundle_word/outputs/stage2_word/eval_official400_5cond_seed0", "elbo_eig_student_v2", "v2, Slurm 530901")}
CELL = {"circuit": ("success_at_18", "bit_accuracy", "eig_regret", "eig_optimal_rate", "identified_at_18", "valid_rate", "repeat_rate"),
        "movie": ("success_at_10", "norm_rank", "ref_eig_regret", "ref_eig_optimal_rate", "ref_p_best_at_10", "valid_rate", "repeat_rate"),
        "word": ("mean_attempts", "success_at_3", "exact_eig_regret", "exact_eig_optimal", "isolated_by_3", "valid_rate", "repeat_rate")}
CELL_SHORT = {"circuit": "Success@18 / bit acc / EIG regret (bits) / EIG-optimal / identified@18 / valid-new / repeat",
              "movie": "Success@10 / norm rank / ref-EIG regret (nats) / ref-EIG-optimal / ref p_best@10 / valid / repeat",
              "word": "mean attempts / Success@3 / exact-EIG regret (nats) / exact-EIG-optimal / isolated-by-3 / valid / repeat"}


def load_records(task, run_dir, cond, n):
    """Per-episode records with row < n: episodes/row_*.json if present, else trajectories.jsonl."""
    out = {}
    ep = os.path.join(run_dir, cond, "episodes")
    if os.path.isdir(ep):
        for f in glob.glob(os.path.join(ep, "row_*.json")):
            try:
                r = json.load(open(f))
            except Exception:  # noqa: BLE001
                continue
            if r.get("model_condition") == cond and int(r[ROW_KEY[task]]) < n:
                out[int(r[ROW_KEY[task]])] = r
    else:
        tj = os.path.join(run_dir, cond, "trajectories.jsonl")
        if os.path.exists(tj):
            for line in open(tj):
                if line.strip():
                    r = json.loads(line)
                    if int(r[ROW_KEY[task]]) < n:
                        out[int(r[ROW_KEY[task]])] = r
    return out


def g0_stats(task, recs, n_rows):
    """Turn-level parse statistics of one (student, foreign task) pair."""
    n = parsed = valid = rep = trunc = foreign = unp_tr = unp_ok = 0
    newtok, fchars, tagsets, ftags = [], [], collections.Counter(), collections.Counter()
    fin_ok = fin_tr = fin_fo = 0
    for r in recs.values():
        for t in r["turns"]:
            n += 1
            p = t.get(PARSE_KEY[task]) is not None
            parsed += p
            valid += bool(t.get("valid")) and not bool(t.get("repeated"))
            rep += bool(t.get("valid")) and bool(t.get("repeated"))
            tr = bool(t.get("truncated"))
            trunc += tr
            foreign += bool(t.get("s3_had_foreign"))
            if not p:
                if tr:
                    unp_tr += 1
                else:
                    unp_ok += 1
                    tagsets[",".join(sorted(set(re.findall(r"<(\w+)>", t.get("raw_model_output", "") or ""))))] += 1
            newtok.append(int(t.get("new_tokens") or 0))
            fchars.append(int(t.get("s3_foreign_chars") or 0))
            for tg in t.get("s3_foreign_tags") or []:
                ftags[tg] += 1
        if task == "word":
            fin_ok += bool(r.get("solved"))
        else:
            fin_ok += bool(r.get("final_parse_success"))
            fin_tr += bool(r.get("final_truncated"))
            fin_fo += bool(r.get("final_s3_had_foreign"))
    if n == 0:
        return {"rows": 0, "n_rows": n_rows, "turns": 0, "parse_rate": None}
    newtok.sort()
    remaining = n_rows - len(recs)
    bound = (parsed + remaining * MAX_TURNS[task]) / (n + remaining * MAX_TURNS[task])
    return {"rows": len(recs), "n_rows": n_rows, "complete": len(recs) >= n_rows, "turns": n,
            "parse_rate": parsed / n, "parse_rate_upper_bound_if_rest_parses": bound,
            "valid_new_rate": valid / n, "repeat_rate": rep / n, "truncated_rate": trunc / n, "foreign_tag_turn_rate": foreign / n,
            "unparsed_truncated_rate": unp_tr / n, "unparsed_not_truncated_rate": unp_ok / n,
            "unparsed_not_truncated_tagsets": tagsets.most_common(4), "foreign_tags": dict(ftags),
            "new_tokens": {"median": newtok[len(newtok) // 2], "p90": newtok[int(0.9 * (len(newtok) - 1))], "max": newtok[-1], "mean": float(np.mean(newtok))},
            "foreign_chars_mean": float(np.mean(fchars)), "foreign_chars_max": int(max(fchars)),
            "final": {"ok_rate": fin_ok / len(recs), "truncated_rate": fin_tr / len(recs), "foreign_rate": fin_fo / len(recs)}}


def cell_summary(task, recs):
    eps = {i: per_episode(task, r) for i, r in recs.items()}
    keys = CELL[task]
    s = {k: (None if all(e.get(k) is None for e in eps.values()) else float(np.mean([e[k] for e in eps.values() if e.get(k) is not None]))) for k in keys}
    return s, eps


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def paired(task, eps, base_eps):
    common = sorted(set(eps) & set(base_eps))
    out = {"paired_rows": len(common)}
    if len(common) < 5:
        return out
    for k in CELL[task]:
        if any(eps[i].get(k) is None or base_eps[i].get(k) is None for i in common):
            continue
        diffs = [eps[i][k] - base_eps[i][k] for i in common]
        m, lo, hi = paired_bootstrap(diffs)
        if k in BINARY[task]:
            b_only = sum(1 for i in common if eps[i][k] > base_eps[i][k])
            a_only = sum(1 for i in common if eps[i][k] < base_eps[i][k])
            test = f"McNemar exact p = {mcnemar_exact(b_only, a_only):.1e} ({b_only} student only / {a_only} base only)"
        else:
            p = wilcoxon_p(diffs)
            test = "Wilcoxon p = " + ("n/a" if p is None else f"{p:.1e}")
        out[k] = {"diff": m, "ci": [lo, hi], "test": test}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage3", default=STAGE3)
    ap.add_argument("--stage2", default=STAGE2)
    ap.add_argument("--out", default=os.path.join(STAGE3, "docs", "p0_report.md"))
    ap.add_argument("--json", default=os.path.join(STAGE3, "docs", "p0_report.json"))
    args = ap.parse_args(argv)

    # ---- load everything -------------------------------------------------------------------------------------------
    p0_recs, base_recs, indom_recs = {}, {}, {}
    for task, (d, base_cond, conds) in P0.items():
        rd = os.path.join(args.stage3, d)
        base_recs[task] = load_records(task, rd, base_cond, N_ROWS[task])
        for src, cond in conds.items():
            p0_recs[(src, task)] = load_records(task, rd, cond, N_ROWS[task])
    for task, (d, cond, _) in IN_DOMAIN.items():
        indom_recs[task] = load_records(task, os.path.join(args.stage2, d), cond, N_ROWS[task])

    # ---- gate G0 ---------------------------------------------------------------------------------------------------
    g0 = {}
    for (src, task), recs in p0_recs.items():
        g0[f"{src}->{task}"] = g0_stats(task, recs, N_ROWS[task])
    base_g0 = {task: g0_stats(task, base_recs[task], N_ROWS[task]) for task in TASKS}
    verdicts = {}
    for pair, s in g0.items():
        if s["parse_rate"] is None:
            verdicts[pair] = "no rows yet"
        elif s["parse_rate"] >= G0_THRESHOLD:
            verdicts[pair] = "PASS" if s["complete"] else "pass so far (incomplete)"
        elif s["parse_rate_upper_bound_if_rest_parses"] < G0_THRESHOLD or s["complete"]:
            verdicts[pair] = "FAIL"
        else:
            verdicts[pair] = "fail so far (incomplete, could still pass)"
    n_fail = sum(v == "FAIL" for v in verdicts.values())
    all_complete = all(s.get("complete") for s in g0.values())
    if n_fail:
        g0_verdict = "FAIL" + ("" if all_complete else " (final: the failing pairs cannot reach 0.90; other pairs still running)")
    elif all_complete:
        g0_verdict = "PASS"
    else:
        g0_verdict = "PENDING (no pair fails yet; some pairs incomplete)"

    # ---- Table C: single-source transfer matrix ----------------------------------------------------------------------
    matrix, eps_cache = {}, {}
    for task in TASKS:
        s, eps = cell_summary(task, base_recs[task]) if base_recs[task] else ({}, {})
        matrix[("base", task)] = {"n": len(base_recs[task]), **s}
        eps_cache[("base", task)] = eps
        s, eps = cell_summary(task, indom_recs[task]) if indom_recs[task] else ({}, {})
        matrix[(task, task)] = {"n": len(indom_recs[task]), **s}
        eps_cache[(task, task)] = eps
    for (src, task), recs in p0_recs.items():
        s, eps = cell_summary(task, recs) if recs else ({}, {})
        matrix[(src, task)] = {"n": len(recs), **s}
        eps_cache[(src, task)] = eps
    pairs = {}
    for (src, task), recs in p0_recs.items():
        if recs and base_recs[task]:
            pairs[f"{src}->{task}"] = paired(task, eps_cache[(src, task)], eps_cache[("base", task)])

    # ---- markdown ---------------------------------------------------------------------------------------------------
    L = ["# Stage-3 P0 pilot report: gate G0 + single-source transfer matrix", "",
         "Zero-shot cross-evaluation of the three Stage-2 ELBO+EIG students under the `s3` protocol (plan rev 2, section 4). "
         "Generated by `stage3/evaluation/p0_report.py` from the P0 output directories; rows still missing are reported as such.", "",
         "## 1. Gate G0 (tag confound; pre-registered threshold 0.90 on every pair)", "",
         "G0 value = fraction of query turns whose output contains a parseable native action after `s3` stripping. "
         "`valid-new` = parsed, accepted by the environment and not a repeat; `truncated` = hit the s3 decoding budget "
         f"(circuit {S3_BUDGET['circuit']}, movie {S3_BUDGET['movie']}, word {S3_BUDGET['word']} new tokens); "
         "`foreign` = turns in which a foreign scratchpad tag was stripped; the last column names the tags found in the "
         "unparsed, non-truncated turns.", "",
         "| Student -> foreign task | rows | turns | **G0: native parse** | valid-new | repeat | truncated | foreign-tag turns | unparsed: truncated / other | tags in unparsed non-truncated turns | verdict |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for pair, s in g0.items():
        src, task = pair.split("->")
        if s["parse_rate"] is None:
            L.append(f"| {SOURCE_DISPLAY[src]} -> {task} | 0 / {s['n_rows']} | 0 | – | – | – | – | – | – | – | no rows yet |")
            continue
        rows = f"{s['rows']} / {s['n_rows']}" + ("" if s["complete"] else " (running)")
        bound = "" if s["complete"] else f" (<= {s['parse_rate_upper_bound_if_rest_parses']:.3f} reachable)"
        tags = "; ".join(f"{k or '(no tag)'} x{v}" for k, v in s["unparsed_not_truncated_tagsets"]) or "–"
        L.append(f"| {SOURCE_DISPLAY[src]} -> {task} | {rows} | {s['turns']:,} | **{s['parse_rate']:.3f}**{bound} | {s['valid_new_rate']:.3f} | {s['repeat_rate']:.3f} | "
                 f"{s['truncated_rate']:.3f} | {s['foreign_tag_turn_rate']:.3f} | {s['unparsed_truncated_rate']:.3f} / {s['unparsed_not_truncated_rate']:.3f} | {tags} | **{verdicts[pair]}** |")
    L += ["", "Base (same runs, s3 protocol, for reference; not part of G0): " + "; ".join(
        f"{task} parse {fmt(base_g0[task]['parse_rate'])} on {base_g0[task]['rows']} rows" for task in TASKS if base_g0[task]["parse_rate"] is not None), "",
        f"**G0 verdict: {g0_verdict}.** " + ("Failing pairs: " + ", ".join(p for p, v in verdicts.items() if v == "FAIL") + ". " if n_fail else "") +
        "Plan rev 2, section 4: PASS -> Track N for all of Stage 3; FAIL -> Track C (Appendix A, canonical outer interface), "
        "the failing pairs being the evidence for it.", "",
        "## 2. Foreign-state behaviour (plan section 4, item 3)", "",
        "| Student -> foreign task | new tokens / turn (median / p90 / max) | foreign chars / turn (mean / max) | foreign tags stripped | final answer: parsed / truncated / foreign |",
        "|---|---|---|---|---|"]
    for pair, s in g0.items():
        src, task = pair.split("->")
        if s["parse_rate"] is None:
            continue
        nt, fi = s["new_tokens"], s["final"]
        ftags = ", ".join(f"{k} x{v:,}" for k, v in sorted(s["foreign_tags"].items(), key=lambda kv: -kv[1])) or "none"
        final = f"{fi['ok_rate']:.3f} / {fi['truncated_rate']:.3f} / {fi['foreign_rate']:.3f}" if task != "word" else f"solved {fi['ok_rate']:.3f} / – / –"
        L.append(f"| {SOURCE_DISPLAY[src]} -> {task} | {nt['median']} / {nt['p90']} / {nt['max']} | {s['foreign_chars_mean']:.0f} / {s['foreign_chars_max']} | {ftags} | {final} |")
    L += ["", "## 3. Table C: single-source transfer matrix (rows = source student, columns = evaluated task; diagonal = Stage-2 in-domain student on the same rows)", ""]
    for task in TASKS:
        L.append(f"- {task}: {CELL_SHORT[task]}")
    L += ["", "| Source \\ evaluated on | circuit (official 300) | movie (official rows 0-399, v1 prompt) | word (official 400) |", "|---|---|---|---|"]

    def cell(src, task):
        m = matrix.get((src, task), {})
        if not m or m.get("n", 0) == 0:
            return "no rows yet"
        vals = " / ".join(fmt(m.get(k)) for k in CELL[task])
        note = "" if m["n"] >= N_ROWS[task] else f" ({m['n']} rows)"
        if src == task:
            note += f" [in-domain, {IN_DOMAIN[task][2]}]"
        return vals + note
    L.append("| Base Llama-3.1-8B-Instruct (s3, same run) | " + " | ".join(cell("base", t) for t in TASKS) + " |")
    for src in SOURCES:
        L.append(f"| {SOURCE_DISPLAY[src]} | " + " | ".join(cell(src, t) for t in TASKS) + " |")
    L += ["", "### Paired vs the base of the same run (same rows; bootstrap 95 % CI, 10,000 resamples; exact McNemar on binary metrics, Wilcoxon otherwise)", "",
          "| Student -> task | paired rows | metric | diff (student − base) [95 % CI] | test |", "|---|---:|---|---|---|"]
    for pair, st in pairs.items():
        src, task = pair.split("->")
        for k in CELL[task]:
            if k in st:
                v = st[k]
                L.append(f"| {SOURCE_DISPLAY[src]} -> {task} | {st['paired_rows']} | {k} | {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] | {v['test']} |")
    L += ["", "Limitations: one training seed per student; deterministic greedy decoding; the movie in-domain reference uses the v2 prompt while "
          "the P0 movie evaluation uses the v1 prompt; the word in-domain reference is the frozen v2 protocol (budget 1,024) and the P0 word "
          "base is the s3 protocol (same budget)."]
    text = "\n".join(L) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w").write(text)
    json.dump({"g0_threshold": G0_THRESHOLD, "g0": g0, "g0_base": base_g0, "g0_verdicts": verdicts, "g0_verdict": g0_verdict,
               "matrix": {f"{s}->{t}": v for (s, t), v in matrix.items()}, "paired_vs_base": pairs,
               "in_domain_runs": {t: {"dir": os.path.join(args.stage2, d), "condition": c, "note": n} for t, (d, c, n) in IN_DOMAIN.items()},
               "p0_runs": {t: {"dir": os.path.join(args.stage3, d), "base": b, "students": c} for t, (d, b, c) in P0.items()}},
              open(args.json, "w"), indent=1)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
