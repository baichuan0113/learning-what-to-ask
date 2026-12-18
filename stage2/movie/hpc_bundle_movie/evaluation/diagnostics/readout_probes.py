"""Read-out diagnostics for the Stage-2 movie students (after Job M-E).

Two probes that separate "poor questions" from "poor final choice":

  D2  teacher-prefix read-out  the student is shown a TEACHER's 10 questions and the user's answers and produces
      only the final recommendation.  Prefix sources: the student's own teacher (synthetic_test master traces; on
      the official rows via CPU rollouts of the four Bayesian teachers) and the Particle-Bayes+EIG teacher.  Each
      row is compared with the teacher's own recommendation and with the reference-posterior ORACLE: the posterior
      mode of "best unseen movie" under the 200k-particle exact Bayes (Bayes-optimal for Success@10).
  D1  attribute-swap probe     same transcript (questions concern seen movies only), but the 40 unseen movies'
      attribute rows are permuted among the unchanged titles (a per-row derangement).  A model that reads the
      numbers follows the attribute vector to its new title; a model that picks by title keeps the title.  Scored
      under the permuted instance (the optimum moves with the attributes).

Parts (--part): teacher_rollouts (CPU pool) | oracle (CPU pool) | prefix (GPU, one condition) | swap (GPU, one
condition).  Every part is resumable (rows already in the output file are skipped).  Model, adapters and decoding
come from the frozen official evaluation config; the official evaluator's own generate / score functions are used.

    python evaluation/diagnostics/readout_probes.py --config evaluation/diagnostics/configs/readout_diagnostics.yaml \
        --part teacher_rollouts --workers 22
    ... --part oracle --workers 8
    ... --part prefix --condition elbo_eig_student --device cuda
    ... --part swap   --condition elbo_eig_student --device cuda
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from multiprocessing import Pool
from typing import Dict, List, Optional

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL = os.path.abspath(os.path.join(HERE, "..", "official"))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (HERE, OFFICIAL, BUNDLE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("MTP_OFFLINE", "1")

import evaluate_official_movie as E  # noqa: E402
from interactive_environment import (EXPECTED_ROWS, QUESTION_BUDGET, build_final_messages,  # noqa: E402
                                     load_official_episodes, make_environment, prompt_info, score_final, tie_group_of)
from master_trace_schema import (TEACHER_DISPLAY, load_raw_bank_split, read_jsonl, trace_path,  # noqa: E402
                                 write_json, write_jsonl_atomic)
from model_loader import (generate_greedy, has_adapter, load_model, load_tokenizer, resolve,  # noqa: E402
                          stop_token_ids, student_info)
from movie_task import N_UNSEEN, episode_from_row, load_official_manifest, normalize_title, optimal_unseen  # noqa: E402
from particle_eig_diagnostics import ReferencePosterior  # noqa: E402
from sft_format import answer_text, question_text  # noqa: E402

SCHEMA = "movie_readout_probe_v1"
OWN = "own_teacher"
OWN_RUN = "own_official_run"
TEACHER_70B = "llama31_70b_instruct"
FIN_KEYS = ("parsed_recommendation", "final_parse_success", "recommended_idx", "recommended_title", "success_at_10",
            "top1_stage1", "rank", "norm_rank", "norm_regret")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# config / data access
# ---------------------------------------------------------------------------
def load_cfg(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = os.path.abspath(path)
    cfg["_official"] = E.load_config(resolve(cfg["official_eval_config"]))
    return cfg


def out_dir(cfg: dict) -> str:
    return resolve(cfg["output_dir"])


def own_teacher_of(cfg: dict, condition: str) -> Optional[str]:
    s = student_info(cfg["_official"], condition)
    return s["teacher"] if s else None


def with_best(ep: dict) -> dict:
    best, umax = optimal_unseen(ep["u_unseen"])
    ep["best_unseen_idx"] = best
    ep["best_unseen_utility"] = umax
    ep["n_optimal"] = len(best)
    ep["tie_group"] = tie_group_of(len(best))
    return ep


def synthetic_episodes(cfg: dict) -> List[dict]:
    raw = load_raw_bank_split(resolve(cfg["bank_dir"]), cfg["synthetic_split"])
    return [with_best(episode_from_row(r, k)) for k, r in enumerate(raw)]


def official_raw_rows() -> List[dict]:
    return load_official_manifest(verify=True)["rows"]


def traces_dir_of(cfg: dict, teacher: str) -> str:
    return resolve(cfg["traces_70b_dir"] if teacher == TEACHER_70B else cfg["traces_dir"])


def traces_for(cfg: dict, split: str, teacher: str) -> Dict[int, dict]:
    path = trace_path(traces_dir_of(cfg, teacher), split, teacher)
    if not os.path.exists(path):
        raise RuntimeError(f"STOP: teacher trace missing: {path}")
    out = {}
    for r in read_jsonl(path):
        out[int(r["row_idx"])] = {"episode_id": r["episode_id"], "teacher": teacher, "interactions": r["interactions"],
                                  "teacher_recommendation_idx": int(r["teacher_recommendation_idx"]),
                                  "success_at_10": bool(r["success_at_10"])}
    return out


def rollout_path(cfg: dict, teacher: str) -> str:
    return os.path.join(out_dir(cfg), "teacher_rollouts", f"official_{teacher}.jsonl")


def rollouts_for(cfg: dict, teacher: str) -> Optional[Dict[int, dict]]:
    p = rollout_path(cfg, teacher)
    if not os.path.exists(p):
        return None
    return {int(r["row_idx"]): r for r in read_jsonl(p)}


def history_from_interactions(public: dict, interactions) -> List[tuple]:
    """[(assistant question text, user feedback)] exactly as the evaluator / SFT transcript renders them."""
    seen = [normalize_title(t) for t in public["seen_movies_names"]]
    hist = []
    for it in interactions:
        i, j, ans = it[0], it[1], it[2]
        if i is None or j is None:
            raise ValueError("teacher prefixes contain valid questions only")
        hist.append((question_text(seen[int(i)], seen[int(j)]), answer_text(ans)))
    if len(hist) != QUESTION_BUDGET:
        raise ValueError(f"prefix has {len(hist)} questions, expected {QUESTION_BUDGET}")
    return hist


def n_repeats(interactions) -> int:
    asked, n = set(), 0
    for it in interactions:
        u = (min(int(it[0]), int(it[1])), max(int(it[0]), int(it[1])))
        n += u in asked
        asked.add(u)
    return n


def interactions_from_turns(turns: List[dict]) -> List[list]:
    """Official-evaluation record turns -> [[i, j, answer] | [None, None, None]] (invalid turns carry None)."""
    return [[int(t["pair_idx"][0]), int(t["pair_idx"][1]), t["environment_answer"]] if t.get("valid") and t.get("pair_idx")
            else [None, None, None] for t in turns]


def load_own_official_transcripts(cfg: dict, condition: str) -> Dict[int, dict]:
    d = os.path.join(resolve(cfg["official_eval_output_dir"]), condition, "episodes")
    if not os.path.isdir(d):
        raise RuntimeError(f"STOP: official evaluation episodes missing for {condition}: {d}")
    out = {}
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(d, fn)) as f:
            r = json.load(f)
        if r.get("model_condition") != condition or len(r.get("turns", [])) != QUESTION_BUDGET:
            continue
        out[int(r["official_row_idx"])] = {"history": [(t["transcript_assistant_text"], t["feedback"]) for t in r["turns"]],
                                           "interactions": interactions_from_turns(r["turns"]),
                                           "recommended_idx": r.get("recommended_idx"),
                                           "success_at_10": bool(r.get("success_at_10"))}
    return out


# ---------------------------------------------------------------------------
# part: teacher rollouts on the official rows (CPU)
# ---------------------------------------------------------------------------
def _rollout_init():
    import torch
    torch.set_num_threads(1)


def _rollout_job(args):
    u, row, teacher, stride = args
    import torch
    torch.set_num_threads(1)
    from teacher_adapter import run_teacher_episode
    ep = episode_from_row(row, u)
    t0 = time.time()
    tr = run_teacher_episode(ep, teacher, seed=stride * u, user_model="deterministic", turns=QUESTION_BUDGET,
                             diagnostics=False)
    fin = tr["final"]
    return {"row_idx": int(u), "episode_id": ep["episode_id"], "teacher": teacher, "seed": stride * u,
            "interactions": tr["interactions"], "teacher_recommendation_idx": int(tr["recommendation_idx"]),
            "success_at_10": bool(fin["success"]), "rank": fin["rank"], "norm_rank": float(fin["norm_rank"]),
            "norm_regret": float(fin["norm_regret"]), "n_optimal": int(fin["n_optimal"]), "rates": tr["rates"],
            "wall_s": time.time() - t0}


def _rollout_summary(cfg: dict, teacher: str, recs: List[dict], n: int) -> dict:
    recs = [r for r in recs[:n] if r is not None]
    succ = float(np.mean([r["success_at_10"] for r in recs]))
    s = {"teacher": teacher, "rows": len(recs), "success_at_10": succ,
         "mean_norm_rank": float(np.mean([r["norm_rank"] for r in recs])),
         "repeat_rate": float(np.mean([r["rates"]["repeated_question_rate"] for r in recs])),
         "mean_wall_s": float(np.mean([r["wall_s"] for r in recs]))}
    pc = cfg["prefix_official"]
    exp = (pc.get("expected_teacher_success") or {}).get(teacher)
    if exp is not None and len(recs) == EXPECTED_ROWS:                 # the reference is the full official set
        s["expected_success_at_10"] = float(exp)
        s["abs_diff"] = abs(succ - float(exp))
        s["status"] = "PASS" if s["abs_diff"] <= float(pc.get("tolerance", 0.01)) else "FAIL"
    else:
        s["status"] = "SKIP (partial rows)" if len(recs) < EXPECTED_ROWS else "SKIP (no reference)"
    return s


def part_teacher_rollouts(cfg: dict, workers: int, limit: Optional[int] = None, teachers=None) -> dict:
    pc = cfg["prefix_official"]
    rows = official_raw_rows()
    n = min(int(pc["rows"]), len(rows)) if limit is None else min(limit, len(rows))
    teachers = list(teachers or cfg["bayesian_teachers"])
    summary = {}
    for teacher in teachers:
        path = rollout_path(cfg, teacher)
        if os.path.exists(path):
            recs = read_jsonl(path)
            if len(recs) >= n:
                log(f"{teacher}: {len(recs)} official rollouts exist -> skip")
                summary[teacher] = _rollout_summary(cfg, teacher, recs, n)
                continue
        jobs = [(u, rows[u], teacher, int(pc["rollout_seed_stride"])) for u in range(n)]
        log(f"{teacher}: rolling out {n} official rows (deterministic user) on {workers} workers")
        t0, done, out = time.time(), 0, [None] * n
        with Pool(workers, initializer=_rollout_init) as pool:
            for r in pool.imap_unordered(_rollout_job, jobs, chunksize=2):
                out[r["row_idx"]] = r
                done += 1
                if done % 100 == 0 or done == n:
                    log(f"  {teacher}: {done}/{n} ({(time.time() - t0) / done:.2f} s/row wall)")
        write_jsonl_atomic(path, out)
        summary[teacher] = _rollout_summary(cfg, teacher, out, n)
        log(f"  {teacher}: Success@10 {summary[teacher]['success_at_10']:.3f} ({summary[teacher]['status']})")
    write_json(os.path.join(out_dir(cfg), "teacher_rollouts", "summary.json"), summary)
    bad = [t for t, s in summary.items() if s.get("status") == "FAIL"]
    if bad:
        raise RuntimeError(f"STOP: teacher rollouts do not reproduce the reference Success@10: {bad} -> {summary}")
    return summary


# ---------------------------------------------------------------------------
# part: reference-posterior oracle (CPU)
# ---------------------------------------------------------------------------
def oracle_recommendation(ref: ReferencePosterior, interactions, best_set) -> dict:
    """Posterior mode of 'best unseen movie' after the interactions (Bayes-optimal for Success@10)."""
    ref.reset()
    p0 = ref.p_best(best_set)
    for it in interactions:
        i, j, a = it[0], it[1], it[2]
        if i is not None and j is not None:
            ref.update(int(i), int(j), a)
    mass = np.bincount(ref.best_unseen, weights=ref.w, minlength=N_UNSEEN)
    k = int(np.argmax(mass))
    return {"oracle_idx": k, "oracle_success": bool(k in {int(b) for b in best_set}), "oracle_mass": float(mass[k]),
            "p_best_prior": float(p0), "p_best_final": float(ref.p_best(best_set))}


def _oracle_job(args):
    row_idx, public, best_set, sources, ocfg = args
    ref = ReferencePosterior(public["seen_movies_attribute_scores"], public["unseen_movies_attribute_scores"],
                             int(ocfg["n_particles"]), int(ocfg["seed"]), float(ocfg["tau"]))
    return row_idx, {lab: oracle_recommendation(ref, inter, best_set) for lab, inter in sources.items()}


def oracle_path(cfg: dict, split: str) -> str:
    return os.path.join(out_dir(cfg), "oracle", f"{split}.json")


def _oracle_plans(cfg: dict):
    plans = []
    if cfg["prefix_synthetic"]["enabled"]:
        tr = {}
        for t in list(cfg["bayesian_teachers"]) + [TEACHER_70B]:
            if os.path.exists(trace_path(traces_dir_of(cfg, t), cfg["synthetic_split"], t)):
                tr[t] = traces_for(cfg, cfg["synthetic_split"], t)
        plans.append(("synthetic_test", synthetic_episodes(cfg)[: int(cfg["prefix_synthetic"]["rows"])], tr))
    if cfg["prefix_official"]["enabled"]:
        tr = {}
        for t in cfg["bayesian_teachers"]:
            r = rollouts_for(cfg, t)
            if r is not None:
                tr[t] = r
        for cond in E.conditions_of(cfg["_official"]):                  # the students' OWN official transcripts
            d = os.path.join(resolve(cfg["official_eval_output_dir"]), cond, "episodes")
            if os.path.isdir(d):
                tr[OWN_RUN + ":" + cond] = load_own_official_transcripts(cfg, cond)
        if tr:
            plans.append(("official", load_official_episodes()[: int(cfg["prefix_official"]["rows"])], tr))
        else:
            log("oracle: neither official rollouts nor official transcripts available -> official split skipped")
    return plans


def part_oracle(cfg: dict, workers: int, limit: Optional[int] = None) -> dict:
    ocfg = cfg["oracle"]
    results = {}
    for split, eps, tr in _oracle_plans(cfg):
        n = len(eps) if limit is None else min(limit, len(eps))
        path = oracle_path(cfg, split)
        old = {}
        if os.path.exists(path):
            with open(path) as f:
                old = json.load(f)
        jobs = []
        for ep in eps[:n]:
            k = ep["row_idx"]
            sources = {lab: lk[k]["interactions"] for lab, lk in tr.items()
                       if k in lk and lab not in (old.get(str(k)) or {})}
            if sources:
                jobs.append((k, ep["public"], ep["best_unseen_idx"], sources, ocfg))
        log(f"oracle {split}: {n} rows, {len(tr)} sources, {len(jobs)} rows to (re)compute")
        res = {str(k): dict(v) for k, v in old.items()}
        if jobs:
            t0, done = time.time(), 0
            with Pool(workers) as pool:
                for k, r in pool.imap_unordered(_oracle_job, jobs, chunksize=4):
                    res.setdefault(str(k), {}).update(r)
                    done += 1
                    if done % 100 == 0 or done == len(jobs):
                        log(f"  oracle {split}: {done}/{len(jobs)} ({(time.time() - t0) / done:.2f} s/row wall)")
        res = dict(sorted(res.items(), key=lambda kv: int(kv[0])))
        write_json(path, res)
        results[split] = res
    return results


# ---------------------------------------------------------------------------
# GPU generation stack (frozen official evaluator)
# ---------------------------------------------------------------------------
def _load_generation_stack(cfg: dict, condition: str, device: str):
    ocfg = cfg["_official"]
    prompts = prompt_info(resolve(ocfg["prompt_dir"]))["prompts"]
    tok = load_tokenizer(ocfg)
    log(f"loading {condition} on {device} ...")
    model = load_model(ocfg, condition, device)
    if has_adapter(model) != (condition != "base"):
        raise RuntimeError(f"STOP: adapter presence {has_adapter(model)} does not match condition {condition!r}")
    stop = stop_token_ids(model, tok)
    log(f"loaded; adapter={has_adapter(model)} stop_ids={stop}")
    return ocfg, prompts, tok, model, stop


def _load_done(path: str, key=("row_idx",)) -> dict:
    done = {}
    if os.path.exists(path):
        for r in read_jsonl(path):
            done[tuple(r[k] for k in key)] = r
    return done


def _append(path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        f.flush()


# ---------------------------------------------------------------------------
# part: teacher-prefix read-out (GPU)
# ---------------------------------------------------------------------------
def prefix_out_path(cfg: dict, condition: str, split: str, source: str) -> str:
    return os.path.join(out_dir(cfg), "prefix", condition, f"{split}__{source}.jsonl")


def plan_prefix_runs(cfg: dict, condition: str) -> List[dict]:
    own = own_teacher_of(cfg, condition)
    runs = []
    if cfg["prefix_synthetic"]["enabled"]:
        eps = None
        for src in cfg["prefix_sources"]:
            teacher = own if src == OWN else src
            if teacher is None or (src != OWN and teacher == own):     # base has no own teacher; own == source: once
                continue
            if eps is None:
                eps = synthetic_episodes(cfg)[: int(cfg["prefix_synthetic"]["rows"])]
            runs.append({"split": "synthetic_test", "episodes": eps, "source": src, "teacher": teacher,
                         "lookup": traces_for(cfg, cfg["synthetic_split"], teacher)})
    if cfg["prefix_official"]["enabled"]:
        eps = None
        for src in cfg["prefix_sources"]:
            teacher = own if src == OWN else src
            if teacher is None or (src != OWN and teacher == own) or teacher not in cfg["bayesian_teachers"]:
                continue                                                # no 70B rollouts on the official rows
            lookup = rollouts_for(cfg, teacher)
            if lookup is None:
                log(f"prefix official/{src}: rollouts of {teacher} not available yet -> skipped for now")
                continue
            if eps is None:
                eps = load_official_episodes()[: int(cfg["prefix_official"]["rows"])]
            runs.append({"split": "official", "episodes": eps, "source": src, "teacher": teacher, "lookup": lookup})
    return runs


def part_prefix(cfg: dict, condition: str, device: str, limit: Optional[int] = None) -> int:
    runs = plan_prefix_runs(cfg, condition)
    if not runs:
        log(f"prefix {condition}: nothing to run")
        return 0
    ocfg, prompts, tok, model, stop = _load_generation_stack(cfg, condition, device)
    dec = ocfg["decoding"]
    for run in runs:
        path = prefix_out_path(cfg, condition, run["split"], run["source"])
        done = _load_done(path)
        eps = run["episodes"] if limit is None else run["episodes"][:limit]
        todo = [ep for ep in eps if (ep["row_idx"],) not in done]
        log(f"prefix {condition} {run['split']}/{run['source']} (teacher {run['teacher']}): {len(eps)} rows, "
            f"{len(done)} done, {len(todo)} to run")
        t0 = time.time()
        for k, ep in enumerate(todo, 1):
            tr = run["lookup"].get(ep["row_idx"])
            if tr is None:
                raise RuntimeError(f"STOP: no {run['teacher']} prefix for row {ep['row_idx']}")
            if tr.get("episode_id") != ep["episode_id"]:
                raise RuntimeError(f"STOP: episode id mismatch row {ep['row_idx']}: {tr.get('episode_id')} vs {ep['episode_id']}")
            t1 = time.time()
            hist = history_from_interactions(ep["public"], tr["interactions"])
            msgs = build_final_messages(prompts, ep["public"], hist)
            g = generate_greedy(model, tok, msgs, int(dec["final_max_new_tokens"]), stop)
            fin = score_final(g["text"], make_environment(ep, ocfg))
            assert fin["n_optimal"] == ep["n_optimal"]
            t_idx = int(tr["teacher_recommendation_idx"])
            rec = {"schema_version": SCHEMA, "probe": "teacher_prefix", "condition": condition, "split": run["split"],
                   "prefix_source": run["source"], "prefix_teacher": run["teacher"], "row_idx": int(ep["row_idx"]),
                   "episode_id": ep["episode_id"], "n_optimal": int(ep["n_optimal"]), "tie_group": ep["tie_group"],
                   "prefix_repeats": n_repeats(tr["interactions"]), "teacher_recommendation_idx": t_idx,
                   "teacher_success_at_10": bool(tr["success_at_10"]),
                   "agree_with_teacher": bool(fin["recommended_idx"] is not None and int(fin["recommended_idx"]) == t_idx),
                   "raw_final_output": g["text"], "prompt_tokens": g["prompt_tokens"], "new_tokens": g["new_tokens"],
                   "truncated": g["truncated"], **{kk: fin[kk] for kk in FIN_KEYS}, "wall_s": time.time() - t1}
            _append(path, rec)
            if k % 50 == 0 or k == len(todo):
                n_ok = sum(bool(r["success_at_10"]) for r in read_jsonl(path))
                log(f"  {run['split']}/{run['source']} row {ep['row_idx']} ({k}/{len(todo)}, "
                    f"{(time.time() - t0) / k:.1f} s/row) | success so far {n_ok}/{len(done) + k}")
    return 0


# ---------------------------------------------------------------------------
# part: attribute-swap probe (GPU)
# ---------------------------------------------------------------------------
def derangement(n: int, seed: int) -> List[int]:
    rng = np.random.RandomState(seed)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return [int(x) for x in p]


def swapped_row(row: dict, perm: List[int]) -> dict:
    """Title k of the returned row carries the attribute vector of original unseen movie perm[k]."""
    r = copy.deepcopy(row)
    src = row["unseen_movies_attribute_scores"]
    r["unseen_movies_attribute_scores"] = [list(src[perm[k]]) for k in range(len(src))]
    return r


def swap_variants(cfg: dict, row_idx: int):
    return [("identity", None)] + [(f"perm{s}", derangement(N_UNSEEN, int(s) * 1_000_003 + int(row_idx)))
                                   for s in cfg["swap"]["permutation_seeds"]]


def swap_out_path(cfg: dict, condition: str, source: str) -> str:
    return os.path.join(out_dir(cfg), "swap", condition, f"{source}.jsonl")


def swap_sources(cfg: dict, condition: str) -> Dict[str, Dict[int, dict]]:
    out = {}
    for src in cfg["swap"]["transcript_sources"]:
        if src == OWN_RUN:
            t = load_own_official_transcripts(cfg, condition)
            out[src] = {k: {"history": v["history"], "official_recommended_idx": v["recommended_idx"]} for k, v in t.items()}
        else:
            lk = rollouts_for(cfg, src)
            if lk is None:
                raise RuntimeError(f"STOP: swap source {src} needs the official rollouts of that teacher")
            out[src] = {k: {"history": None, "interactions": v["interactions"], "official_recommended_idx": None}
                        for k, v in lk.items()}
    return out


def part_swap(cfg: dict, condition: str, device: str, limit: Optional[int] = None) -> int:
    rows_raw = official_raw_rows()
    n = int(cfg["swap"]["rows"]) if limit is None else min(int(cfg["swap"]["rows"]), limit)
    sources = swap_sources(cfg, condition)
    ocfg, prompts, tok, model, stop = _load_generation_stack(cfg, condition, device)
    dec = ocfg["decoding"]
    for src, lookup in sources.items():
        path = swap_out_path(cfg, condition, src)
        done = _load_done(path, key=("row_idx", "variant"))
        log(f"swap {condition} source {src}: {n} rows x {1 + len(cfg['swap']['permutation_seeds'])} variants, {len(done)} done")
        t0, n_gen = time.time(), 0
        for k in range(n):
            variants = swap_variants(cfg, k)
            if all((k, v) in done for v, _ in variants):
                continue
            entry = lookup.get(k)
            if entry is None:
                raise RuntimeError(f"STOP: no {src} transcript for official row {k}")
            base_ep = with_best(episode_from_row(rows_raw[k], k))
            hist = entry["history"] if entry.get("history") is not None \
                else history_from_interactions(base_ep["public"], entry["interactions"])
            ident = done.get((k, "identity"))
            for variant, perm in variants:
                if (k, variant) in done:
                    continue
                t1 = time.time()
                row = rows_raw[k] if perm is None else swapped_row(rows_raw[k], perm)
                ep = with_best(episode_from_row(row, k))
                msgs = build_final_messages(prompts, ep["public"], hist)         # questions concern seen movies only
                g = generate_greedy(model, tok, msgs, int(dec["final_max_new_tokens"]), stop)
                fin = score_final(g["text"], make_environment(ep, ocfg))
                rec = {"schema_version": SCHEMA, "probe": "attribute_swap", "condition": condition,
                       "transcript_source": src, "row_idx": int(k), "episode_id": base_ep["episode_id"],
                       "variant": variant, "perm": perm, "n_optimal": int(ep["n_optimal"]),
                       "best_unseen_idx": [int(b) for b in ep["best_unseen_idx"]],
                       "raw_final_output": g["text"], "prompt_tokens": g["prompt_tokens"], "new_tokens": g["new_tokens"],
                       "truncated": g["truncated"], **{kk: fin[kk] for kk in FIN_KEYS}, "wall_s": time.time() - t1}
                if perm is None:
                    off = entry.get("official_recommended_idx")
                    rec["official_recommended_idx"] = off
                    rec["reproduces_official_run"] = (off is not None and fin["recommended_idx"] == off) if src == OWN_RUN else None
                    ident = rec
                else:
                    p0 = ident["recommended_idx"] if ident else None
                    p1 = fin["recommended_idx"]
                    orig = rows_raw[k]["unseen_movies_attribute_scores"]
                    sw = row["unseen_movies_attribute_scores"]
                    rec["identity_recommended_idx"] = p0
                    rec["identity_success_at_10"] = bool(ident["success_at_10"]) if ident else None
                    rec["same_title_as_identity"] = bool(p0 is not None and p1 is not None and p0 == p1)
                    rec["follows_attributes"] = bool(p0 is not None and p1 is not None and list(sw[p1]) == list(orig[p0]))
                    rec["attribute_target_idx"] = int(perm.index(p0)) if p0 is not None else None
                _append(path, rec)
                n_gen += 1
            if (k + 1) % 25 == 0 or k + 1 == n:
                log(f"  {src}: row {k} done ({n_gen} generations, {(time.time() - t0) / max(n_gen, 1):.1f} s/gen)")
    return 0


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--part", required=True, choices=["teacher_rollouts", "oracle", "prefix", "swap"])
    ap.add_argument("--condition", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="debug only: first N rows")
    ap.add_argument("--teachers", nargs="*", default=None, help="teacher_rollouts only: subset of the Bayesian teachers")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)
    os.makedirs(out_dir(cfg), exist_ok=True)
    if args.part == "teacher_rollouts":
        part_teacher_rollouts(cfg, args.workers, args.limit, args.teachers)
        return 0
    if args.part == "oracle":
        part_oracle(cfg, args.workers, args.limit)
        return 0
    if args.condition is None or args.condition not in E.conditions_of(cfg["_official"]):
        raise RuntimeError(f"STOP: --condition must be one of {E.conditions_of(cfg['_official'])}")
    import torch
    torch.manual_seed(int(cfg["_official"]["decoding"]["seed"]))
    if args.part == "prefix":
        return part_prefix(cfg, args.condition, args.device, args.limit)
    return part_swap(cfg, args.condition, args.device, args.limit)


if __name__ == "__main__":
    sys.exit(main())
