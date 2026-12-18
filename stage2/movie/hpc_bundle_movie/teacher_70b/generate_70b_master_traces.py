"""Job T70 -- roll the 70B teacher over the frozen episode_bank_main train/val/synthetic_test rows and
write 70B Master Traces in the movie_master_trace_v1 layout (plan section 16).

    python teacher_70b/generate_70b_master_traces.py --config teacher_70b/configs/llama31_70b_instruct_teacher.yaml \
        --mode smoke                                  # 20 debug-bank episodes + QC (+ throughput benchmark on main-train rows)
    python teacher_70b/generate_70b_master_traces.py --config ... --mode full --split train --resume
    python teacher_70b/generate_70b_master_traces.py --config ... --mode full --split val --resume
    python teacher_70b/generate_70b_master_traces.py --config ... --mode full --split synthetic_test --resume

Turn-wise batching: every episode of a wave is at the same turn; one batched
generation per turn (10 question turns + 1 final recommendation), the environment
answers in between, so sequential dependence inside an episode is preserved while
independent episodes are decoded concurrently (vLLM continuous batching + prefix
caching: turn t+1 re-uses the KV cache of turn t's prompt when the wave fits).

Restartability: one wave = one atomic part file under ``<traces_dir>/parts/<split>/``;
``--resume`` skips complete parts; ``--shard-id/--num-shards`` let several jobs own
disjoint waves; the final file is a deterministic merge in bank row order, after
which the post-hoc reference-posterior EIG diagnostics are added (CPU pool).  Every
part records the teacher model/revision/seed, the prompt hash and the bank hash so a
resumed job cannot silently change the condition.

The teacher sees ONLY: the system instruction, the public configuration message
(attribute names, 20 seen + 40 unseen movies with scores), its own previous outputs
and the environment feedback -- exactly the student prompt.  theta_star lives in the
environment object; the particle-EIG diagnostics never influence generation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import (SCHEMA_VERSION, TEACHER_DISPLAY_NAME, gpu_snapshot, hf_snapshot_dir, load_config, log,  # noqa: E402
                    parts_dir, reports_dir, resolve, sha256_file, smoke_dir, smoke_trace_file, trace_file, utc_now)
from diagnose_70b_traces import add_diagnostics  # noqa: E402
from master_trace_schema import (BUDGET, SEED_STRIDE, STAGE1_METRICS, bank_info, load_raw_bank_split,  # noqa: E402
                                 read_jsonl, write_json, write_jsonl_atomic)
from movie_environment import MovieEnvironment  # noqa: E402
from movie_task import PUBLIC_FIELDS, episode_from_row, normalize_title, public_view  # noqa: E402
from sft_format import load_prompts  # noqa: E402
from structured_decoding import (classify_question, classify_recommendation, constraint_for_final,  # noqa: E402
                                 constraint_for_question, legal_question_map)
from teacher_backends import make_backend  # noqa: E402

METRICS_NOTE = ("LLM teacher: no per-turn belief exists.  metrics_by_turn holds null for t = 0..9 and, at t = 10, only the "
                "single-recommendation metrics (top1 = Stage-1 first-argmax agreement, regret = Stage-1 normalised regret of the "
                "recommended movie); ndcg5/ndcg10/rank_true_best/spearman/kendall/cos/pred_std need a full prediction vector "
                "and are null at every turn.  theta_hat_by_turn is a list of 11 nulls.")


# ---------------------------------------------------------------------------
class EpisodeState:
    """Hidden state (environment), public transcript and per-turn log of one episode."""

    def __init__(self, row_idx: int, raw_ep: dict, split: str, cfg: dict):
        self.row_idx, self.raw, self.split = int(row_idx), raw_ep, split
        self.ep = episode_from_row(raw_ep, row_idx)                 # torch tensors + raw-space utilities (PRIVATE)
        self.env = MovieEnvironment(self.ep, user_model=cfg["user_model"], no_preference_eps=float(cfg["no_preference_eps"]),
                                    budget=int(cfg["question_budget"]))
        self.public = public_view(raw_ep)
        self.seen = [normalize_title(t) for t in self.public["seen_movies_names"]]
        self.unseen = [normalize_title(t) for t in self.public["unseen_movies_names"]]
        self.dialogue: List[dict] = []                              # assistant / user messages after the configuration
        self.turns: List[dict] = []
        self.gen_seconds = 0.0

    def messages(self, prompts: dict, final: bool = False) -> List[dict]:
        from sft_format import config_message
        msgs = [{"role": "system", "content": prompts["instruction"]},
                {"role": "user", "content": config_message(self.public)}] + list(self.dialogue)
        if final:
            msgs.append({"role": "user", "content": prompts["last_turn"]})
        return msgs


def question_requests(prompts: dict, states: List[EpisodeState], dec: dict) -> List[dict]:
    return [{"messages": s.messages(prompts),
             "constraint": constraint_for_question(dec["question_constraint"], s.seen, s.env.asked_pairs),
             "max_tokens": int(dec["question_max_tokens"])} for s in states]


def final_requests(prompts: dict, states: List[EpisodeState], dec: dict) -> List[dict]:
    return [{"messages": s.messages(prompts, final=True),
             "constraint": constraint_for_final(dec["final_constraint"], s.unseen),
             "max_tokens": int(dec["final_max_tokens"])} for s in states]


def apply_question_output(s: EpisodeState, t: int, out: dict, latency_ms: float) -> None:
    text = out["text"]
    n_legal = len(legal_question_map(s.seen, s.env.asked_pairs))
    cls = classify_question(text, s.seen, s.env.asked_pairs)      # exact legal-set lookup, then the frozen strict parser
    h = s.env.ask_titles(cls["title_a"], cls["title_b"])           # the environment decides validity / repeat / answer
    s.dialogue.append({"role": "assistant", "content": text.strip()})
    s.dialogue.append({"role": "user", "content": h["feedback"]})
    s.turns.append({"turn": t, "raw_teacher_output": text, "title_a": h.get("title_a"), "title_b": h.get("title_b"),
                    "i": h["i"], "j": h["j"], "valid": bool(h["valid"]), "repeated": bool(h["repeated"]),
                    "answer": h["answer"], "feedback": h["feedback"], "in_legal_set": bool(cls["in_legal_set"]),
                    "raw_is_canonical": bool(cls["canonical"]), "n_legal_strings": n_legal,
                    "prompt_tokens": out["prompt_tokens"], "new_tokens": out["new_tokens"],
                    "finish_reason": out.get("finish_reason"), "generation_latency_ms": latency_ms})
    s.gen_seconds += latency_ms / 1000.0


def build_record(s: EpisodeState, final_out: dict, final_latency_ms: float, cfg: dict, bank: dict,
                 prompts: dict, wave_id: int, backend_info: dict) -> dict:
    b = int(cfg["question_budget"])
    assert len(s.turns) == b, len(s.turns)
    fin = classify_recommendation(final_out["text"], s.unseen)
    res = s.env.recommend_title(fin["title"])                       # scored by the frozen environment / movie_task
    s.gen_seconds += final_latency_ms / 1000.0
    hist = s.env.history
    dec, eng = cfg["decoding"], cfg["engine"]
    constraint_engine = eng.get("constraint_engine", "trie_logits_processor")
    rec_idx = res["rec_idx"]
    metrics = {m: [None] * (b + 1) for m in STAGE1_METRICS}
    metrics["top1"][b] = float(res["top1_stage1"])
    metrics["regret"][b] = float(res["norm_regret"])
    decoding = {"do_sample": dec["do_sample"], "temperature": float(dec["temperature"]), "seed": int(dec["seed"]),
                "question_constraint": dec["question_constraint"], "final_constraint": dec["final_constraint"],
                "constraint_engine": constraint_engine, "question_max_tokens": int(dec["question_max_tokens"]),
                "final_max_tokens": int(dec["final_max_tokens"]), "chat_template": dec.get("chat_template", "model_default")}
    rec = {
        "schema_version": SCHEMA_VERSION,
        "episode_id": s.raw["episode_id"], "row_idx": s.row_idx, "split": s.split,
        "bank_name": bank["bank_name"], "bank_dir": bank["bank_dirname"],
        "bank_manifest_hash": bank["bank_manifest_hash"], "bank_manifest_sha256_field": bank["bank_manifest_sha256_field"],
        "teacher": cfg["teacher_name"], "stage1_model_name": None,   # LLM teacher: no Stage-1 model
        "teacher_display": TEACHER_DISPLAY_NAME,
        "replicate_id": 0, "rollout_seed": SEED_STRIDE * s.row_idx,   # schema convention kept; greedy decoding ignores it
        "set_id": int(s.raw["set_id"]), "user_id": int(s.raw["user_id"]),
    }
    for k in PUBLIC_FIELDS:
        rec[k] = s.raw[k]
    rec.update({
        "theta_star": s.raw["theta_star"],                             # PRIVATE: scoring / QC only
        "best_unseen_idx": s.raw["best_unseen_idx"], "best_unseen_utility": s.raw["best_unseen_utility"],
        "question_budget": b, "user_model": cfg["user_model"], "tau_user": None,
        "no_preference_eps": float(cfg["no_preference_eps"]),
        "interactions": [[h["i"], h["j"], h["answer"]] for h in hist],
        "pair_utilities": [[h["u_i"], h["u_j"]] for h in hist],
        "valid_by_query": [bool(h["valid"]) for h in hist],
        "repeated_by_query": [bool(h["repeated"]) for h in hist],
        "teacher_recommendation_idx": rec_idx,
        "teacher_recommendation_title": res["rec_title"],
        "success_at_10": bool(res["success"]), "top1_stage1_at_10": bool(res["top1_stage1"]),
        "rank_at_10": res["rank"], "norm_rank_at_10": float(res["norm_rank"]), "norm_regret_at_10": float(res["norm_regret"]),
        "metrics_by_turn": metrics, "metrics_by_turn_note": METRICS_NOTE,
        "theta_hat_by_turn": [None] * (b + 1),
        "rates": s.env.rates(),
        "teacher_config": {"model": cfg["teacher_model"], "revision": cfg["teacher_revision"], "decoding": "greedy",
                           "temperature": float(dec["temperature"]), "seed": int(dec["seed"]),
                           "constraint": "legal_string_trie" if constraint_engine == "trie_logits_processor" else "none",
                           "constraint_engine": constraint_engine,
                           "question_constraint": dec["question_constraint"], "final_constraint": dec["final_constraint"],
                           "question_max_tokens": int(dec["question_max_tokens"]), "final_max_tokens": int(dec["final_max_tokens"]),
                           "chat_template": dec.get("chat_template", "model_default"),
                           "prompt_template_sha256": prompts["template_sha256"],
                           "engine": {k: v for k, v in backend_info.items() if k != "tokenizer"},
                           "belief": None, "note": "LLM teacher; legal-string constraint uses the public action grammar only"},
        "wall_time_s": float(s.gen_seconds),                          # amortised generation seconds of this episode
        # 70B-specific extras (all also usable by the QC)
        "teacher_model": cfg["teacher_model"], "teacher_revision": cfg["teacher_revision"], "teacher_seed": int(cfg["teacher_seed"]),
        "decoding": decoding, "prompt_template_sha256": prompts["template_sha256"],
        "turns": s.turns,
        "raw_outputs": [t["raw_teacher_output"] for t in s.turns] + [final_out["text"]],
        "raw_final_output": final_out["text"], "final_in_legal_set": bool(fin["in_legal_set"]),
        "final_parse_success": bool(res["final_parse_success"]),
        "final_prompt_tokens": final_out["prompt_tokens"], "final_new_tokens": final_out["new_tokens"],
        "final_finish_reason": final_out.get("finish_reason"), "final_generation_latency_ms": final_latency_ms,
        "n_invalid_questions": sum(1 for t in s.turns if not t["valid"]),
        "n_repeated_questions": sum(1 for t in s.turns if t["valid"] and t["repeated"]),
        "raw_outputs_canonical": bool(all(t["raw_is_canonical"] for t in s.turns) and fin["canonical"]),
        "total_generation_seconds": float(s.gen_seconds),
        "wave_id": int(wave_id), "generated_utc": utc_now(),
    })
    return rec


def run_wave(backend, prompts: dict, cfg: dict, bank: dict, states: List[EpisodeState], wave_id: int,
             timing: Optional[dict] = None) -> List[dict]:
    b = int(cfg["question_budget"])
    dec = cfg["decoding"]
    info = backend.info()
    turn_times = []
    for t in range(1, b + 1):
        reqs = question_requests(prompts, states, dec)
        t0 = time.time()
        outs = backend.generate(reqs)
        dt = time.time() - t0
        turn_times.append(dt)
        per_ms = 1000.0 * dt / len(states)                 # amortised per-episode latency of this batched turn
        for s, o in zip(states, outs):
            apply_question_output(s, t, o, per_ms)
    reqs = final_requests(prompts, states, dec)
    t0 = time.time()
    outs = backend.generate(reqs)
    dt = time.time() - t0
    turn_times.append(dt)
    per_ms = 1000.0 * dt / len(states)
    recs = [build_record(s, o, per_ms, cfg, bank, prompts, wave_id, info) for s, o in zip(states, outs)]
    if timing is not None:
        pt = int(sum(t["prompt_tokens"] for r in recs for t in r["turns"]) + sum(r["final_prompt_tokens"] for r in recs))
        nt = int(sum(t["new_tokens"] for r in recs for t in r["turns"]) + sum(r["final_new_tokens"] for r in recs))
        w = float(sum(turn_times))
        timing.update({"turn_seconds": turn_times, "wave_seconds": w, "episodes": len(recs), "prompt_tokens": pt, "new_tokens": nt,
                       "processed_tokens_per_second": (pt + nt) / max(w, 1e-9), "generated_tokens_per_second": nt / max(w, 1e-9),
                       "episodes_per_hour": 3600.0 * len(recs) / max(w, 1e-9)})
    return recs


# ---------------------------------------------------------------------------
def part_path(pdir: str, start: int, end: int) -> str:
    return os.path.join(pdir, f"part_{start:06d}_{end:06d}.jsonl")


def part_complete(path: str, expected: int, cfg: dict, bank: dict, prompt_hash: str) -> bool:
    """A part counts as complete only if it is full AND was produced under the identical condition."""
    if not os.path.exists(path):
        return False
    try:
        recs = read_jsonl(path)
    except Exception:
        return False
    if len(recs) != expected:
        return False
    ce = cfg["engine"].get("constraint_engine", "trie_logits_processor")
    for r in recs:
        d = r.get("decoding", {})
        if (r.get("schema_version") != SCHEMA_VERSION or r.get("teacher_model") != cfg["teacher_model"]
                or r.get("teacher_revision") != cfg["teacher_revision"] or r.get("teacher_seed") != int(cfg["teacher_seed"])
                or r.get("prompt_template_sha256") != prompt_hash or r.get("bank_manifest_hash") != bank["bank_manifest_hash"]
                or d.get("question_constraint") != cfg["decoding"]["question_constraint"]
                or d.get("final_constraint") != cfg["decoding"]["final_constraint"] or d.get("constraint_engine") != ce
                or r.get("user_model") != cfg["user_model"]):
            raise RuntimeError(f"STOP: existing part {path} was generated under a different teacher condition; "
                               f"refusing to mix (use a new traces_dir)")
    return True


def merge_parts(pdir: str, chunks, out: str, n_rows: int, diag: Optional[dict] = None, workers: int = 1) -> int:
    records: List[dict] = []
    for start, end in chunks:
        recs = read_jsonl(part_path(pdir, start, end))
        assert len(recs) == end - start, f"incomplete part {part_path(pdir, start, end)}"
        records.extend(recs)
    assert [r["row_idx"] for r in records] == list(range(n_rows)), "row order broken"
    if diag:
        t0 = time.time()
        n = add_diagnostics(records, int(diag["n_particles"]), int(diag["seed"]), float(diag["tau"]), workers=workers)
        log(f"  diagnostics added to {n} records ({time.time() - t0:.0f} s, {workers} workers)")
    return write_jsonl_atomic(out, records)


def frozen_inputs(cfg: dict, bank: dict, prompts: dict, check_bank: bool = True) -> dict:
    h = {"bank_manifest_sha256": bank["bank_manifest_hash"], "bank_dirname": bank["bank_dirname"],
         "prompt_template_sha256": prompts["template_sha256"], "prompt_instruction_sha256": prompts["instruction_sha256"],
         "prompt_last_turn_sha256": prompts["last_turn_sha256"], "teacher_model": cfg["teacher_model"],
         "teacher_revision": cfg["teacher_revision"], "teacher_snapshot_dir": hf_snapshot_dir(cfg["teacher_model"], cfg["teacher_revision"]),
         "config_sha256": cfg["_config_sha256"]}
    exp = cfg.get("expected_bank_manifest_sha256")
    if check_bank and exp and bank["bank_manifest_hash"] != exp:
        raise RuntimeError(f"STOP: bank manifest hash {bank['bank_manifest_hash']} != expected {exp} (config); re-pin if the bank was regenerated")
    if prompts["template_sha256"] != cfg["expected_prompt_template_sha256"]:
        raise RuntimeError("STOP: prompt template hash != expected (config)")
    return h


def append_run_meta(cfg: dict, split: str, meta: dict) -> None:
    p = os.path.join(reports_dir(cfg), f"run_meta_{split}.json")
    runs = []
    if os.path.exists(p):
        with open(p) as f:
            runs = json.load(f).get("runs", [])
    runs.append(meta)
    write_json(p, {"split": split, "runs": runs})


def diag_cfg(cfg: dict) -> dict:
    d = cfg.get("diagnostics", {})
    return {"n_particles": int(d.get("n_particles", 200_000)), "seed": int(d.get("seed", 0)), "tau": float(d.get("tau", 0.1)),
            "workers": int(d.get("workers", 1))}


# ---------------------------------------------------------------------------
def smoke_metrics(recs: List[dict]) -> dict:
    T = sum(len(r["turns"]) for r in recs)
    m = {"episodes": len(recs),
         "valid_question_rate": sum(1 for r in recs for t in r["turns"] if t["valid"]) / T,
         "invalid_question_rate": sum(1 for r in recs for t in r["turns"] if not t["valid"]) / T,
         "repeated_question_rate": sum(1 for r in recs for t in r["turns"] if t["valid"] and t["repeated"]) / T,
         "in_legal_set_rate": sum(1 for r in recs for t in r["turns"] if t["in_legal_set"]) / T,
         "final_parse_rate": float(np.mean([r["final_parse_success"] for r in recs])),
         "raw_outputs_canonical_rate": float(np.mean([r["raw_outputs_canonical"] for r in recs])),
         "success_at_10": float(np.mean([r["success_at_10"] for r in recs])),
         "norm_rank_at_10": float(np.mean([r["norm_rank_at_10"] for r in recs])),
         "norm_regret_at_10": float(np.mean([r["norm_regret_at_10"] for r in recs])),
         "no_preference_rate": float(np.mean([r["rates"]["no_preference_rate"] for r in recs])),
         "mean_prompt_tokens_per_turn": float(np.mean([t["prompt_tokens"] for r in recs for t in r["turns"]])),
         "mean_new_tokens_per_turn": float(np.mean([t["new_tokens"] for r in recs for t in r["turns"]]))}
    if all("diagnostics" in r for r in recs):
        m["ref_eig_optimal_rate"] = float(np.mean([x for r in recs for x in r["diagnostics"]["ref_eig_optimal_by_query"]]))
        m["ref_eig_regret_nats"] = float(np.mean([x for r in recs for x in r["diagnostics"]["ref_eig_regret_nats_by_query"]]))
        m["ref_p_best_at_10"] = float(np.mean([r["diagnostics"]["ref_p_best_by_turn"][-1] for r in recs]))
    return m


def run_smoke(args, cfg, backend, prompts, bank_main) -> int:
    from validate_70b_master_traces import validate_all
    sm = cfg["smoke"]
    dg = diag_cfg(cfg)
    diag_workers = int(args.diag_workers or min(dg["workers"], 8))
    dbank_dir = resolve(cfg["debug_bank"]) if sm.get("bank", "debug") == "debug" else resolve(cfg["bank"])
    dbank = bank_info(dbank_dir)
    sdir = smoke_dir(cfg)
    os.makedirs(sdir, exist_ok=True)
    W = int(args.wave_size or sm["wave_size"])
    n_total = sum(bank_main["splits"][s] for s in cfg["splits"])
    per_split, all_recs, wave_stats = {}, [], []
    t_start = time.time()
    for split in sm["splits"]:
        raw = load_raw_bank_split(dbank_dir, split)
        recs = []
        for w, s0 in enumerate(range(0, len(raw), W)):
            states = [EpisodeState(i, raw[i], split, cfg) for i in range(s0, min(s0 + W, len(raw)))]
            timing = {}
            recs += run_wave(backend, prompts, cfg, dbank, states, w, timing)
            wave_stats.append(timing)
        n = add_diagnostics(recs, dg["n_particles"] if not args.diag_particles else args.diag_particles, dg["seed"], dg["tau"],
                            workers=diag_workers)
        write_jsonl_atomic(smoke_trace_file(cfg, split), recs)
        per_split[split] = smoke_metrics(recs)
        all_recs += recs
        log(f"smoke {split}: {len(recs)} episodes, diagnostics {n}, invalid={per_split[split]['invalid_question_rate']:.3f} "
            f"repeat={per_split[split]['repeated_question_rate']:.3f} final_ok={per_split[split]['final_parse_rate']:.3f} "
            f"succ={per_split[split]['success_at_10']:.3f}")
    wall = time.time() - t_start
    # hard QC on the smoke traces (same checks as the full run; the debug bank is not pinned and has no Bayesian reference
    # traces, so the pairing check is skipped there -- the full run enforces it)
    smoke_on_debug = sm.get("bank", "debug") == "debug"
    qc = validate_all(cfg, traces_dir=sdir, bank_dir=dbank_dir, splits=list(sm["splits"]), expected_bank_hash=None,
                      allow_missing_reference=True, allow_missing_diagnostics=False,
                      diag_particles=args.diag_particles or dg["n_particles"], check_reference=not smoke_on_debug)
    write_json(os.path.join(sdir, "smoke_qc.json"), qc)
    log(f"smoke QC: {qc['status']} ({qc['n_checks']} checks, {qc['n_failed']} failed)")
    for f in qc["failures"]:
        log(f"  FAIL {f}")
    # throughput benchmark on the first bench_rows main-train rows (outputs stay under smoke/)
    bench, invariance = [], None
    bench_rows = int(sm.get("bench_rows", 0)) if args.bench_rows is None else int(args.bench_rows)
    if bench_rows > 0:
        raw = load_raw_bank_split(resolve(cfg["bank"]), "train")[:bench_rows]
        traj = {}
        for Wb in sm.get("bench_wave_sizes", [W]):
            Wb = int(Wb)
            recs, stats = [], []
            t0 = time.time()
            for w, s0 in enumerate(range(0, len(raw), Wb)):
                states = [EpisodeState(i, raw[i], "train", cfg) for i in range(s0, min(s0 + Wb, len(raw)))]
                timing = {}
                recs += run_wave(backend, prompts, cfg, bank_main, states, w, timing)
                stats.append(timing)
            bw = time.time() - t0
            m = smoke_metrics(recs)
            pt, nt = sum(t["prompt_tokens"] for t in stats), sum(t["new_tokens"] for t in stats)
            r = {"wave_size": Wb, "rows": len(recs), "wall_seconds": bw, "episodes_per_hour": 3600.0 * len(recs) / bw,
                 "seconds_per_episode": bw / len(recs), "processed_tokens_per_second": (pt + nt) / bw,
                 "generated_tokens_per_second": nt / bw, "prompt_tokens": pt, "new_tokens": nt,
                 "mean_batched_turn_seconds": float(np.mean([np.mean(t["turn_seconds"][:-1]) for t in stats])),
                 "estimated_full_hours": n_total / (3600.0 * len(recs) / bw), "gpu_memory_used_mib": [g["memory_used_mib"] for g in gpu_snapshot()],
                 "metrics": m}
            bench.append(r)
            traj[Wb] = recs
            write_jsonl_atomic(os.path.join(sdir, f"bench_wave{Wb}.jsonl"), recs)
            log(f"bench wave_size={Wb}: {bw:.0f}s, {r['episodes_per_hour']:.0f} ep/h, {r['processed_tokens_per_second']:.0f} tok/s processed, "
                f"{r['generated_tokens_per_second']:.0f} tok/s generated, est full {r['estimated_full_hours']:.2f} h, "
                f"invalid={m['invalid_question_rate']:.3f} succ={m['success_at_10']:.3f}")
        keys = sorted(traj)
        if len(keys) >= 2:
            same = [ra["interactions"] == rb["interactions"] and ra["raw_final_output"] == rb["raw_final_output"]
                    for ra, rb in zip(traj[keys[0]], traj[keys[-1]])]
            invariance = {"wave_sizes": [keys[0], keys[-1]], "identical_trajectories": int(sum(same)), "n": len(same)}
    hard = {"model_loaded": True, "qc_pass": qc["status"] == "PASS",
            "invalid_rate_ok": all(m["invalid_question_rate"] <= float(sm["max_invalid_rate"]) + 1e-12 for m in per_split.values()),
            "repeat_rate_ok": all(m["repeated_question_rate"] <= float(sm["max_repeat_rate"]) + 1e-12 for m in per_split.values()),
            "final_parse_ok": all(m["final_parse_rate"] == 1.0 for m in per_split.values()),
            "ten_turns": all(len(r["turns"]) == int(cfg["question_budget"]) for r in all_recs),
            "all_outputs_in_legal_set": all(t["in_legal_set"] for r in all_recs for t in r["turns"]) and all(r["final_in_legal_set"] for r in all_recs)
            if cfg["decoding"]["question_constraint"] == "choice" else True}
    status = "PASS" if all(hard.values()) else "FAIL"
    best = max(bench, key=lambda r: r["episodes_per_hour"]) if bench else None
    smoke_pt = sum(t["prompt_tokens"] for t in wave_stats)
    smoke_nt = sum(t["new_tokens"] for t in wave_stats)
    rep = {"status": status, "checks": hard, "generated_utc": utc_now(), "backend": backend.info(), "gpus": gpu_snapshot(),
           "smoke_bank": {k: v for k, v in dbank.items()}, "n_smoke_episodes": len(all_recs), "smoke_wave_size": W,
           "smoke_wall_seconds": wall, "smoke_processed_tokens_per_second": (smoke_pt + smoke_nt) / max(wall, 1e-9),
           "smoke_generated_tokens_per_second": smoke_nt / max(wall, 1e-9), "per_split": per_split, "qc": {k: qc[k] for k in ("status", "n_checks", "n_failed", "failures")},
           "n_full_episodes": n_total, "bench": bench, "batch_invariance": invariance,
           "recommended_wave_size": best["wave_size"] if best else int(cfg["rollout"]["episodes_per_wave"]),
           "estimated_full_hours": best["estimated_full_hours"] if best else None,
           "config_sha256": cfg["_config_sha256"], "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    write_json(os.path.join(sdir, "smoke_report.json"), rep)
    md = resolve(sm["report"])
    os.makedirs(os.path.dirname(md), exist_ok=True)
    L = [f"# 70B teacher smoke run — {cfg['teacher_model']} (Movie Recommendation)", "",
         f"Generated {rep['generated_utc']}; Slurm job {rep['slurm_job_id']}; status **{status}**.", "",
         "```text", f"backend         = {json.dumps({k: v for k, v in rep['backend'].items() if k != 'tokenizer'})}",
         f"GPUs            = {[g['name'] for g in rep['gpus']]}",
         f"model load      = {rep['backend'].get('load_seconds', float('nan')):.0f} s",
         f"smoke episodes  = {len(all_recs)} ({dbank['bank_dirname']}: {dict(dbank['splits'])}), wave size {W}, {wall:.0f} s, "
         f"{rep['smoke_processed_tokens_per_second']:.0f} tok/s processed",
         f"full rollout    = {n_total} episodes ({cfg['splits']})", "```", "",
         "| split | N | invalid | repeat | in legal set | final ok | Success@10 | norm rank | norm regret | ref-EIG optimal | ref-EIG regret | p_best@10 | prompt tok/turn |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for split, m in per_split.items():
        L.append(f"| {split} | {m['episodes']} | {m['invalid_question_rate']:.3f} | {m['repeated_question_rate']:.3f} | {m['in_legal_set_rate']:.3f} | "
                 f"{m['final_parse_rate']:.3f} | {m['success_at_10']:.3f} | {m['norm_rank_at_10']:.3f} | {m['norm_regret_at_10']:.3f} | "
                 f"{m.get('ref_eig_optimal_rate', float('nan')):.3f} | {m.get('ref_eig_regret_nats', float('nan')):.3f} | "
                 f"{m.get('ref_p_best_at_10', float('nan')):.3f} | {m['mean_prompt_tokens_per_turn']:.0f} |")
    L += ["", f"Smoke QC: **{qc['status']}** ({qc['n_checks']} checks, {qc['n_failed']} failed"
          + ("; Bayesian reference pairing skipped on the debug bank" if smoke_on_debug else "") + ")"] + [f"- FAIL {f}" for f in qc["failures"]]
    if bench:
        L += ["", f"## Throughput benchmark ({bench_rows} main-train rows)", "",
              "| wave size | wall s | ep/h | s/ep | proc tok/s | gen tok/s | turn s (batched) | est. full h | GPU mem MiB | invalid | Success@10 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
        for r in bench:
            L.append(f"| {r['wave_size']} | {r['wall_seconds']:.0f} | {r['episodes_per_hour']:.0f} | {r['seconds_per_episode']:.1f} | "
                     f"{r['processed_tokens_per_second']:.0f} | {r['generated_tokens_per_second']:.0f} | {r['mean_batched_turn_seconds']:.1f} | "
                     f"{r['estimated_full_hours']:.2f} | {[int(x) for x in r['gpu_memory_used_mib']]} | {r['metrics']['invalid_question_rate']:.3f} | "
                     f"{r['metrics']['success_at_10']:.3f} |")
        if invariance:
            L.append(f"\nBatch invariance (wave {invariance['wave_sizes']}): {invariance['identical_trajectories']}/{invariance['n']} identical trajectories.")
    L += ["", "```text"] + [f"{k:<32}= {v}" for k, v in hard.items()]
    L += [f"recommended wave size           = {rep['recommended_wave_size']}", "```", "",
          "Legal-string decoding: question turns are constrained to the not-yet-asked ordered pairs as full sentences, the final turn "
          "to the 40 `<recommend>TITLE</recommend>` strings (exact token-trie mask); invalid / repeat / final-parse rates are therefore "
          "expected to be exactly 0 / 0 / 1.  Post-hoc particle-EIG diagnostics never influence generation.", ""]
    with open(md, "w") as f:
        f.write("\n".join(L))
    log(f"SMOKE {status} -> {md}")
    return 0 if status == "PASS" else 2


# ---------------------------------------------------------------------------
def run_full(args, cfg, backend, prompts, bank) -> int:
    split = args.split
    raw = load_raw_bank_split(resolve(cfg["bank"]), split)
    if args.limit is not None:
        raw = raw[: args.limit]
    n = len(raw)
    W = int(args.wave_size or cfg["rollout"]["episodes_per_wave"])
    chunks = [(s, min(s + W, n)) for s in range(0, n, W)]
    pdir = parts_dir(cfg, split) if args.limit is None else os.path.join(smoke_dir(cfg), f"parts_limit{args.limit}_{split}")
    os.makedirs(pdir, exist_ok=True)
    mine = [c for k, c in enumerate(chunks) if k % args.num_shards == args.shard_id]
    ph = prompts["template_sha256"]
    log(f"[{split}] rows={n} waves={len(chunks)} wave_size={W} shard={args.shard_id}/{args.num_shards} mine={len(mine)}")
    meta = {"started_utc": utc_now(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "split": split,
            "shard_id": args.shard_id, "num_shards": args.num_shards, "wave_size": W, "limit": args.limit,
            "backend": backend.info(), "gpus": gpu_snapshot(), "frozen_inputs": frozen_inputs(cfg, bank, prompts),
            "waves_done_this_run": 0, "episodes_done_this_run": 0}
    if not args.merge_only:
        todo = [c for c in mine if not (args.resume and part_complete(part_path(pdir, *c), c[1] - c[0], cfg, bank, ph))]
        log(f"  waves to compute: {len(todo)} (skipped {len(mine) - len(todo)} complete)")
        t0, done, violations, pt_sum, nt_sum = time.time(), 0, 0, 0, 0
        total_todo = sum(e - s for s, e in todo)
        for k, (start, end) in enumerate(todo):
            if os.path.exists(part_path(pdir, start, end)) and not args.resume:
                raise RuntimeError(f"STOP: {part_path(pdir, start, end)} exists; pass --resume")
            states = [EpisodeState(i, raw[i], split, cfg) for i in range(start, end)]
            timing = {}
            recs = run_wave(backend, prompts, cfg, bank, states, k, timing)
            write_jsonl_atomic(part_path(pdir, start, end), recs)
            done += end - start
            pt_sum += timing["prompt_tokens"]
            nt_sum += timing["new_tokens"]
            rate = 3600.0 * done / (time.time() - t0)
            n_ok = sum(r["success_at_10"] for r in recs)
            # outputs outside the legal set (invalid / repeated question, malformed final) are never retried, only recorded
            # here and flagged by the Master Trace QC
            viol = sum(1 for r in recs for t in r["turns"] if (not t["valid"]) or t["repeated"]) + sum(1 for r in recs if not r["final_parse_success"])
            violations += viol
            log(f"  rows {start}-{end} done ({done}/{total_todo} this run, {rate:.0f} ep/h, {timing['wave_seconds']:.0f} s/wave, "
                f"{timing['processed_tokens_per_second']:.0f} tok/s proc, {timing['generated_tokens_per_second']:.0f} tok/s gen, "
                f"~{(total_todo - done) / max(rate, 1e-9) * 60:.1f} min left) | wave Success@10 {n_ok}/{len(recs)}"
                + (f" | CONSTRAINT VIOLATIONS {viol} (recorded, QC will flag)" if viol else ""))
        wall = time.time() - t0
        meta.update(waves_done_this_run=len(todo), episodes_done_this_run=done, wall_seconds=wall,
                    episodes_per_hour=(3600.0 * done / max(wall, 1e-9)) if done else None,
                    prompt_tokens_this_run=pt_sum, new_tokens_this_run=nt_sum,
                    processed_tokens_per_second=((pt_sum + nt_sum) / max(wall, 1e-9)) if done else None,
                    generated_tokens_per_second=(nt_sum / max(wall, 1e-9)) if done else None,
                    constraint_violations_this_run=violations)
    meta["finished_utc"] = utc_now()
    if args.limit is None:
        append_run_meta(cfg, split, meta)
    missing = [c for c in chunks if not part_complete(part_path(pdir, *c), c[1] - c[0], cfg, bank, ph)]
    if missing:
        log(f"  {len(missing)} wave(s) still missing (other shards / resume) -- not merging")
        return 0
    out = trace_file(cfg, split) if args.limit is None else os.path.join(smoke_dir(cfg), f"limit{args.limit}_{split}_{cfg['teacher_name']}.jsonl")
    dg = diag_cfg(cfg)
    if args.diag_particles:
        dg["n_particles"] = int(args.diag_particles)
    k = merge_parts(pdir, chunks, out, n, diag=None if args.no_diagnostics else dg,
                    workers=int(args.diag_workers or dg["workers"]))
    log(f"  merged {k} records -> {out} (sha256 {sha256_file(out)[:16]}...)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", default="full", choices=["smoke", "full"])
    ap.add_argument("--split", default="train", choices=["train", "val", "synthetic_test"])
    ap.add_argument("--backend", default="vllm", choices=["vllm", "mock"])
    ap.add_argument("--mock-policy", default="eig", dest="mock_policy")
    ap.add_argument("--mock-final", default="map", dest="mock_final")
    ap.add_argument("--wave-size", type=int, default=None, dest="wave_size")
    ap.add_argument("--limit", type=int, default=None, help="debug only: first N rows (output goes to smoke/)")
    ap.add_argument("--shard-id", type=int, default=0, dest="shard_id")
    ap.add_argument("--num-shards", type=int, default=1, dest="num_shards")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--merge-only", action="store_true", dest="merge_only")
    ap.add_argument("--no-diagnostics", action="store_true", dest="no_diagnostics", help="skip the post-hoc particle-EIG diagnostics at merge")
    ap.add_argument("--diag-workers", type=int, default=None, dest="diag_workers")
    ap.add_argument("--diag-particles", type=int, default=None, dest="diag_particles", help="override (tests only)")
    ap.add_argument("--bench-rows", type=int, default=None, dest="bench_rows", help="smoke: override smoke.bench_rows (0 = skip)")
    args = ap.parse_args(argv)
    assert 0 <= args.shard_id < args.num_shards
    cfg = load_config(args.config)
    bank = bank_info(resolve(cfg["bank"]))
    prompts = load_prompts()
    frozen_inputs(cfg, bank, prompts)                      # STOP early on any mismatch
    if args.backend == "vllm" and hf_snapshot_dir(cfg["teacher_model"], cfg["teacher_revision"]) is None:
        raise RuntimeError(f"STOP: {cfg['teacher_model']}@{cfg['teacher_revision']} is not in the local HF cache")
    backend = make_backend(cfg, "mock", policy=args.mock_policy, final=args.mock_final) if args.backend == "mock" \
        else make_backend(cfg, "vllm")
    log(f"backend ready: {json.dumps({k: v for k, v in backend.info().items() if k != 'tokenizer'})}")
    if args.mode == "smoke":
        return run_smoke(args, cfg, backend, prompts, bank)
    return run_full(args, cfg, backend, prompts, bank)


if __name__ == "__main__":
    sys.exit(main())
