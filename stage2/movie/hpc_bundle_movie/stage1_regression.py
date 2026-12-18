"""Stage-1 regression + Stage-2 teacher reference on the official 1 000 rows (plan section 12.6).

Part A (port proof, Bradley-Terry user, 5 turns, first K rows): all four teachers must reproduce the Stage-1
  interaction logs of results_mtp_tau_5turns.json bit-exactly (same seeds, same code path, same RNG call
  order): identical trajectories, identical top-1 curves, posterior cosine within COS_TOL (float32 BLAS / Adam
  noise across machines is ~1e-7; an RNG-order bug shows up at ~1e-3, see Job M-A 523397).
Part B (numbers, Bradley-Terry user, 10 turns, all rows): final-turn top-1 of every teacher within
  ``--tol`` (0.015) of the Stage-1 values (results_mtp_tau.json; oracle row from results_mtp.json).
Part C (Stage-2 reference, deterministic user D1, 10 turns, all rows): the four teachers on the official
  rows; reference table for the summary (teachers are not trained, so this is not leakage).

    MTP_OFFLINE=1 OMP_NUM_THREADS=1 python stage1_regression.py --workers 32 \
        --out-dir data/movie_recommendation/teacher_reference
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from multiprocessing import Pool
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from master_trace_schema import TEACHER_DISPLAY, TEACHER_MODEL_MAP, TEACHERS, write_json  # noqa: E402
from movie_task import episode_from_row, load_official_manifest  # noqa: E402

STAGE1_10T = os.path.join(HERE, "results", "results_mtp_tau.json")
STAGE1_10T_ORACLE = os.path.join(HERE, "results", "results_mtp.json")
STAGE1_5T = os.path.join(HERE, "results", "results_mtp_tau_5turns.json")
EXACT_TEACHERS = list(TEACHERS)          # every teacher is a deterministic replay of Stage 1
COS_TOL = 1e-4


def _init():
    import torch
    torch.set_num_threads(1)


def _job(args):
    u, row, teacher, user_model, turns = args
    import torch
    torch.set_num_threads(1)
    from teacher_adapter import run_teacher_episode, stage1_chosen
    ep = episode_from_row(row, u)
    t0 = time.time()
    tr = run_teacher_episode(ep, teacher, seed=10_000 * u, user_model=user_model, turns=turns, diagnostics=False)
    return {"u": u, "teacher": teacher, "user_model": user_model, "turns": turns,
            "interactions": tr["interactions"], "chosen": stage1_chosen(tr["interactions"]),
            "metrics": {m: v for m, v in tr["metrics_by_turn"].items()}, "final": tr["final"],
            "rates": tr["rates"], "wall": time.time() - t0}


def run_grid(rows: List[dict], teachers: List[str], user_model: str, turns: int, workers: int, limit=None) -> Dict[str, list]:
    n = len(rows) if limit is None else min(limit, len(rows))
    jobs = [(u, rows[u], t, user_model, turns) for t in teachers for u in range(n)]
    out: Dict[str, list] = {t: [None] * n for t in teachers}
    t0, done = time.time(), 0
    with Pool(workers, initializer=_init) as pool:
        for r in pool.imap_unordered(_job, jobs, chunksize=4):
            out[r["teacher"]][r["u"]] = r
            done += 1
            if done % 200 == 0 or done == len(jobs):
                print(f"    {done}/{len(jobs)} ({done / (time.time() - t0):.1f}/s)", flush=True)
    return out


def _mean_sem(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sem": float(x.std() / np.sqrt(len(x))), "n": int(len(x))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--k-exact", type=int, default=50, dest="k_exact", help="rows for the bit-exact replay (part A)")
    ap.add_argument("--limit", type=int, default=None, help="rows for parts B/C (default all 1000)")
    ap.add_argument("--tol", type=float, default=0.015)
    ap.add_argument("--skip-b", action="store_true", dest="skip_b")
    ap.add_argument("--skip-c", action="store_true", dest="skip_c")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "data", "movie_recommendation", "teacher_reference"), dest="out_dir")
    args = ap.parse_args(argv)
    man = load_official_manifest()
    rows = man["rows"]
    s1_5 = json.load(open(STAGE1_5T))
    s1_10 = json.load(open(STAGE1_10T))
    s1_10o = json.load(open(STAGE1_10T_ORACLE))
    rep = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "official_manifest_sha256": man["manifest_sha256"], "official_manifest_file_sha256": man["_file_sha256"],
           "stage1_files": {"5turns": STAGE1_5T, "10turns": STAGE1_10T, "10turns_oracle": STAGE1_10T_ORACLE},
           "parts": {}}
    ok_all = True

    # ---------------- Part A: bit-exact replay (BT user, 5 turns, K rows)
    print(f"Part A: Bradley-Terry replay, 5 turns, {args.k_exact} rows, 4 teachers", flush=True)
    ga = run_grid(rows, TEACHERS, "bradley_terry", 5, args.workers, limit=args.k_exact)
    part_a = {}
    for t in TEACHERS:
        s1 = TEACHER_MODEL_MAP[t]
        exact = [ga[t][u]["chosen"] == s1_5["runs"][s1]["interactions"][u] for u in range(args.k_exact)]
        q1 = [ga[t][u]["chosen"][0] == s1_5["runs"][s1]["interactions"][u][0] for u in range(args.k_exact)]
        top1_eq = [ga[t][u]["metrics"]["top1"] == s1_5["runs"][s1]["top1"][u] for u in range(args.k_exact)]
        cos_max = max(max(abs(a - b) for a, b in zip(ga[t][u]["metrics"]["cos"], s1_5["runs"][s1]["cos"][u])) for u in range(args.k_exact))
        d = {"rows": args.k_exact, "exact_trajectory_rate": float(np.mean(exact)), "query1_agreement": float(np.mean(q1)),
             "top1_curve_equal_rate": float(np.mean(top1_eq)), "cos_max_abs_diff": cos_max,
             "required_exact": t in EXACT_TEACHERS}
        # bit-exact criterion = trajectories + top-1 curves + cos (a float32 posterior moment) within COS_TOL
        d["ok"] = (all(exact) and all(top1_eq) and cos_max < COS_TOL) if t in EXACT_TEACHERS else True
        ok_all &= d["ok"]
        part_a[t] = d
        print(f"  {t:18s} exact={d['exact_trajectory_rate']:.2f} q1={d['query1_agreement']:.2f} top1eq={d['top1_curve_equal_rate']:.2f} "
              f"cos_maxdiff={cos_max:.1e} -> {'PASS' if d['ok'] else 'FAIL'}{'' if d['required_exact'] else ' (informational)'}", flush=True)
    rep["parts"]["A_bit_exact_replay"] = part_a

    # ---------------- Part B: statistical match (BT user, 10 turns, all rows)
    if not args.skip_b:
        print("Part B: Bradley-Terry, 10 turns, all rows, top-1 vs Stage-1", flush=True)
        gb = run_grid(rows, TEACHERS, "bradley_terry", 10, args.workers, limit=args.limit)
        part_b = {}
        for t in TEACHERS:
            s1 = TEACHER_MODEL_MAP[t]
            src = s1_10o if s1 == "oracle" else s1_10
            n = len([x for x in gb[t] if x is not None])
            ours = _mean_sem([gb[t][u]["metrics"]["top1"][-1] for u in range(n)])
            ref = _mean_sem([src["runs"][s1]["top1"][u][-1] for u in range(n)])
            d = {"n": n, "ours_top1": ours, "stage1_top1": ref, "abs_diff": abs(ours["mean"] - ref["mean"]),
                 "tol": args.tol, "ok": abs(ours["mean"] - ref["mean"]) <= args.tol,
                 "ours_rank_true_best": _mean_sem([gb[t][u]["metrics"]["rank_true_best"][-1] for u in range(n)]),
                 "stage1_rank_true_best": _mean_sem([src["runs"][s1]["rank_true_best"][u][-1] for u in range(n)]),
                 "ours_cos": _mean_sem([gb[t][u]["metrics"]["cos"][-1] for u in range(n)]),
                 "stage1_cos": _mean_sem([src["runs"][s1]["cos"][u][-1] for u in range(n)]),
                 "wall_s_per_episode": float(np.mean([gb[t][u]["wall"] for u in range(n)]))}
            ok_all &= d["ok"]
            part_b[t] = d
            print(f"  {t:18s} top1 ours {ours['mean']:.3f}±{ours['sem']:.3f} vs Stage-1 {ref['mean']:.3f} -> {'PASS' if d['ok'] else 'FAIL'}", flush=True)
        rep["parts"]["B_statistical_match"] = part_b

    # ---------------- Part C: Stage-2 reference (deterministic user, 10 turns, all rows)
    if not args.skip_c:
        print("Part C: deterministic user (D1), 10 turns, all rows", flush=True)
        gc = run_grid(rows, TEACHERS, "deterministic", 10, args.workers, limit=args.limit)
        part_c = {}
        for t in TEACHERS:
            n = len([x for x in gc[t] if x is not None])
            fin = [gc[t][u]["final"] for u in range(n)]
            d = {"n": n, "success_at_10": _mean_sem([f["success"] for f in fin]),
                 "top1_stage1_at_10": _mean_sem([f["top1_stage1"] for f in fin]),
                 "norm_rank": _mean_sem([f["norm_rank"] for f in fin]), "norm_regret": _mean_sem([f["norm_regret"] for f in fin]),
                 "top1_by_turn": [float(np.mean([gc[t][u]["metrics"]["top1"][k] for u in range(n)])) for k in range(11)],
                 "rank_true_best": _mean_sem([gc[t][u]["metrics"]["rank_true_best"][-1] for u in range(n)]),
                 "ndcg5": _mean_sem([gc[t][u]["metrics"]["ndcg5"][-1] for u in range(n)]),
                 "cos": _mean_sem([gc[t][u]["metrics"]["cos"][-1] for u in range(n)]),
                 "no_preference_rate": float(np.mean([gc[t][u]["rates"]["no_preference_rate"] for u in range(n)])),
                 "repeated_question_rate": float(np.mean([gc[t][u]["rates"]["repeated_question_rate"] for u in range(n)])),
                 "wall_s_per_episode": float(np.mean([gc[t][u]["wall"] for u in range(n)]))}
            part_c[t] = d
            print(f"  {t:18s} Success@10 {d['success_at_10']['mean']:.3f}±{d['success_at_10']['sem']:.3f} "
                  f"norm_rank {d['norm_rank']['mean']:.3f} regret {d['norm_regret']['mean']:.3f} nopref {d['no_preference_rate']:.3f}", flush=True)
        rep["parts"]["C_deterministic_reference"] = part_c

    rep["status"] = "PASS" if ok_all else "FAIL"
    os.makedirs(args.out_dir, exist_ok=True)
    write_json(os.path.join(args.out_dir, "stage1_regression.json"), rep)
    L = ["# Stage-1 regression and Stage-2 teacher reference (official 1 000 rows)\n",
         f"Generated {rep['generated_utc']}; official manifest sha256 `{man['manifest_sha256']}`. Status **{rep['status']}**.\n",
         "## A. Bit-exact replay of the Stage-1 interaction logs (Bradley-Terry user, tau 0.1, 5 turns)\n",
         "| teacher | rows | exact trajectories | query-1 agreement | top1 curve equal | cos max diff | required | ok |", "|---|---:|---:|---:|---:|---:|---|---|"]
    for t, d in rep["parts"]["A_bit_exact_replay"].items():
        L.append(f"| {TEACHER_DISPLAY[t]} | {d['rows']} | {d['exact_trajectory_rate']:.2f} | {d['query1_agreement']:.2f} | {d['top1_curve_equal_rate']:.2f} | {d['cos_max_abs_diff']:.1e} | {'yes' if d['required_exact'] else 'no'} | {'PASS' if d['ok'] else 'FAIL'} |")
    L.append(f"\nAll four teachers must reproduce Stage 1 bit-exactly (same seeds, same code path, same RNG call order): identical "
             f"trajectories and top-1 curves, posterior cosine within {COS_TOL:.0e} (cross-machine float32 noise is ~1e-7).\n")
    if "B_statistical_match" in rep["parts"]:
        L += ["## B. Final-turn top-1, Bradley-Terry user, 10 turns, all rows (tolerance ±%.3f)\n" % args.tol,
              "| teacher | n | ours top-1 | Stage-1 top-1 | diff | ours rank | Stage-1 rank | ours cos | Stage-1 cos | ok |", "|---|---:|---|---|---:|---|---|---|---|---|"]
        for t, d in rep["parts"]["B_statistical_match"].items():
            L.append(f"| {TEACHER_DISPLAY[t]} | {d['n']} | {d['ours_top1']['mean']:.3f} ± {d['ours_top1']['sem']:.3f} | {d['stage1_top1']['mean']:.3f} | {d['abs_diff']:.3f} | "
                     f"{d['ours_rank_true_best']['mean']:.2f} | {d['stage1_rank_true_best']['mean']:.2f} | {d['ours_cos']['mean']:.3f} | {d['stage1_cos']['mean']:.3f} | {'PASS' if d['ok'] else 'FAIL'} |")
    if "C_deterministic_reference" in rep["parts"]:
        L += ["\n## C. Stage-2 reference: deterministic user (paper protocol), 10 questions, all rows\n",
              "| teacher | n | Success@10 (tie-aware) | top1 (Stage-1 def.) | norm rank | norm regret | rank of true best | NDCG@5 | cos | No-Pref rate | s/episode |", "|---|---:|---|---|---|---|---|---|---|---:|---:|"]
        for t, d in rep["parts"]["C_deterministic_reference"].items():
            L.append(f"| {TEACHER_DISPLAY[t]} | {d['n']} | {d['success_at_10']['mean']:.3f} ± {d['success_at_10']['sem']:.3f} | {d['top1_stage1_at_10']['mean']:.3f} | "
                     f"{d['norm_rank']['mean']:.3f} | {d['norm_regret']['mean']:.3f} | {d['rank_true_best']['mean']:.2f} | {d['ndcg5']['mean']:.3f} | {d['cos']['mean']:.3f} | {d['no_preference_rate']:.3f} | {d['wall_s_per_episode']:.2f} |")
        L.append("\nPer-turn top-1 (t = 0..10): " + "; ".join(f"{TEACHER_DISPLAY[t]}: " + "/".join(f"{v:.2f}" for v in d["top1_by_turn"]) for t, d in rep["parts"]["C_deterministic_reference"].items()) + "\n")
    with open(os.path.join(args.out_dir, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"Stage-1 regression: {rep['status']} -> {args.out_dir}/report.md")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
