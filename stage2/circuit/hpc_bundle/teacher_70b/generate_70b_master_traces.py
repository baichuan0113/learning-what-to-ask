"""Job T70 -- roll the 70B teacher over the frozen episode_bank_main train/val rows and
write 70B Master Traces (plan sections 8-17).

    python teacher_70b/generate_70b_master_traces.py --config teacher_70b/configs/llama31_70b_instruct_teacher.yaml \
        --mode smoke                                  # 24 train episodes, concurrency benchmark, smoke report
    python teacher_70b/generate_70b_master_traces.py --config ... --mode full --split train --resume
    python teacher_70b/generate_70b_master_traces.py --config ... --mode full --split val --resume

Turn-wise batching: every episode of a wave is at the same turn; one batched
generation per turn (18 query turns + 1 final guess), the environment answers
in between, so sequential dependence inside an episode is preserved while
independent episodes are decoded concurrently (vLLM continuous batching).

Restartability (section 16): one wave = one atomic part file under
``<traces_dir>/parts/<split>/``; ``--resume`` skips complete parts;
``--shard-id/--num-shards`` let several jobs own disjoint waves; the final
file is a deterministic merge in bank row order.  Every part records the
teacher model/revision/seed, the prompt hash and the bank hash so a resumed
job cannot silently change the condition.

The teacher sees ONLY: system instruction, public config (3 circuits, 3
inputs, gate inventory), its own previous outputs and the environment
feedback.  theta_star lives in the environment object; the exact-EIG tracker
is a post-hoc diagnostic that never influences generation.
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

from common import (INVENTORIES, SCHEMA_VERSION, components_of, gpu_snapshot,  # noqa: E402
                    hf_snapshot_dir, inventory_label, load_config, parts_dir, reports_dir, resolve,
                    sha256_file, trace_file, utc_now)
from bank_adapter import to_stage1_episode  # noqa: E402
from master_trace_schema import (bank_info, load_raw_bank_split, read_jsonl, write_json,  # noqa: E402
                                 write_jsonl_atomic)
from interactive_environment import (CircuitEnvironment, build_final_messages, build_query_messages,  # noqa: E402
                                     classify_query, environment_step, hypothesis_space, prompt_info,
                                     score_final)
from exact_eig_diagnostics import EIGTracker  # noqa: E402
from sft_format import action_to_query_text  # noqa: E402
from structured_decoding import constraint_for_final, constraint_for_query  # noqa: E402
from teacher_backends import make_backend  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
class EpisodeState:
    """Hidden state (environment), public history and post-hoc diagnostics of one episode."""

    def __init__(self, row_idx: int, raw_ep: dict, split: str):
        ep = to_stage1_episode(raw_ep, row_idx)
        self.row_idx, self.raw, self.split = row_idx, raw_ep, split
        self.inventory = [int(x) for x in ep["inventory"]]
        self.components = components_of(raw_ep)
        self.theta = ep["theta_star"]                      # ndarray, environment-private
        self.env = CircuitEnvironment(self.theta)
        self.tracker = EIGTracker(hypothesis_space(self.inventory)[1])
        self.asked: Dict[int, int] = {}
        self.history: List[tuple] = []
        self.turns: List[dict] = []
        self.identified: Dict[int, bool] = {}
        self.gen_seconds = 0.0


def query_requests(prompts, states: List[EpisodeState], dec: dict) -> List[dict]:
    return [{"messages": build_query_messages(prompts, s.components, s.history),
             "constraint": constraint_for_query(dec["query_constraint"], s.asked),
             "max_tokens": dec["query_max_tokens"]} for s in states]


def final_requests(prompts, states: List[EpisodeState], dec: dict) -> List[dict]:
    return [{"messages": build_final_messages(prompts, s.components, s.history),
             "constraint": constraint_for_final(dec["final_constraint"]),
             "max_tokens": dec["final_max_tokens"]} for s in states]


def apply_query_output(s: EpisodeState, t: int, out: dict, latency_ms: float) -> None:
    text = out["text"]
    cls = classify_query(text, s.asked)                    # frozen strict parser + repeat policy
    eig = s.tracker.score_turn(cls["action_id"], cls["valid"], cls["repeated"])
    y, feedback = environment_step(s.env, cls, s.asked)
    if cls["valid"] and not cls["repeated"]:
        s.tracker.observe(cls["action_id"], y)
    s.history.append((text.strip(), feedback))
    s.turns.append({"turn": t, "raw_teacher_output": text, "parsed_query": cls["parsed_query"],
                    "action_id": cls["action_id"], "valid": cls["valid"], "repeated": cls["repeated"],
                    "environment_answer": y, "feedback": feedback,
                    "raw_is_canonical": bool(cls["valid"] and text.strip() == action_to_query_text(cls["action_id"])),
                    "exact_selected_eig": eig["exact_selected_eig"], "exact_max_eig": eig["exact_max_eig"],
                    "eig_regret": eig["eig_regret"], "eig_optimal": eig["eig_optimal"],
                    "n_tied_optimal_actions": eig["n_tied_optimal_actions"],
                    "version_space_before": eig["version_space_before"],
                    "version_space_after": s.tracker.version_space_size,
                    "prompt_tokens": out["prompt_tokens"], "new_tokens": out["new_tokens"],
                    "finish_reason": out.get("finish_reason"), "generation_latency_ms": latency_ms})
    s.gen_seconds += latency_ms / 1000.0
    if t in (12, 18):
        s.identified[t] = s.tracker.version_space_size == 1


def build_record(s: EpisodeState, final_out: dict, final_latency_ms: float, cfg: dict, bank: dict,
                 prompts_info: dict, wave_id: int) -> dict:
    b = int(cfg["query_budget"])
    fin = score_final(final_out["text"], s.theta)
    s.gen_seconds += final_latency_ms / 1000.0
    interactions = [[int(t["action_id"]), int(t["environment_answer"])] for t in s.turns if t["valid"] and not t["repeated"]]
    dec = cfg["decoding"]
    return {
        "schema_version": SCHEMA_VERSION,
        "episode_id": s.raw["episode_id"], "row_idx": int(s.row_idx), "split": s.split,
        "bank_name": bank["bank_name"], "bank_dir": bank["bank_dirname"],
        "bank_manifest_hash": bank["bank_manifest_hash"],
        "bank_manifest_sha256_field": bank["bank_manifest_sha256_field"],
        "teacher": cfg["teacher_name"], "teacher_model": cfg["teacher_model"],
        "teacher_revision": cfg["teacher_revision"], "teacher_seed": int(cfg["teacher_seed"]),
        "decoding": {"do_sample": dec["do_sample"], "temperature": dec["temperature"], "seed": dec["seed"],
                     "query_constraint": dec["query_constraint"], "final_constraint": dec["final_constraint"],
                     "constraint_engine": cfg["engine"].get("constraint_engine", "xgrammar"),
                     "query_max_tokens": dec["query_max_tokens"], "final_max_tokens": dec["final_max_tokens"]},
        "prompt_template_sha256": prompts_info["template_sha256"],
        "inventory": s.inventory, "components": s.components,
        "theta_star": "".join(str(int(x)) for x in s.theta),          # PRIVATE: scoring only
        "circuits_hidden": list(s.raw["circuits_hidden"]),           # PRIVATE: QC pairing only
        "query_budget": b,
        "turns": s.turns,
        "interactions": interactions,                                  # valid, non-repeated (action, answer) in order
        "action_names": [t["parsed_query"] for t in s.turns if t["valid"] and not t["repeated"]],
        "n_invalid_queries": sum(1 for t in s.turns if not t["valid"]),
        "n_repeated_queries": sum(1 for t in s.turns if t["valid"] and t["repeated"]),
        "raw_outputs_canonical": all(t["raw_is_canonical"] for t in s.turns),
        "raw_final_output": final_out["text"],
        "final_prompt_tokens": final_out["prompt_tokens"], "final_new_tokens": final_out["new_tokens"],
        "final_finish_reason": final_out.get("finish_reason"), "final_generation_latency_ms": final_latency_ms,
        "teacher_final_guess_at_18": fin["parsed_final_guess"],
        "final_parse_success": fin["final_parse_success"],
        "success_at_18": fin["success_at_18"], "bit_accuracy_at_18": fin["bit_accuracy_at_18"],
        "identified_at_12": bool(s.identified.get(12, False)), "identified_at_18": bool(s.identified.get(18, False)),
        "version_space_size_final": s.tracker.version_space_size,
        "total_generation_seconds": s.gen_seconds,
        "wave_id": int(wave_id), "generated_utc": utc_now(),
    }


def run_wave(backend, prompts, prompts_info, cfg, bank, states: List[EpisodeState], wave_id: int,
             timing: Optional[dict] = None) -> List[dict]:
    b = int(cfg["query_budget"])
    dec = cfg["decoding"]
    turn_times = []
    for t in range(1, b + 1):
        reqs = query_requests(prompts, states, dec)
        t0 = time.time()
        outs = backend.generate(reqs)
        dt = time.time() - t0
        turn_times.append(dt)
        per_ms = 1000.0 * dt / len(states)                 # amortised per-episode latency of this batched turn
        for s, o in zip(states, outs):
            apply_query_output(s, t, o, per_ms)
    reqs = final_requests(prompts, states, dec)
    t0 = time.time()
    outs = backend.generate(reqs)
    dt = time.time() - t0
    turn_times.append(dt)
    per_ms = 1000.0 * dt / len(states)
    recs = [build_record(s, o, per_ms, cfg, bank, prompts_info, wave_id) for s, o in zip(states, outs)]
    if timing is not None:
        timing["turn_seconds"] = turn_times
        timing["wave_seconds"] = float(sum(turn_times))
        timing["prompt_tokens"] = int(sum(t["prompt_tokens"] for r in recs for t in r["turns"]) + sum(r["final_prompt_tokens"] for r in recs))
        timing["new_tokens"] = int(sum(t["new_tokens"] for r in recs for t in r["turns"]) + sum(r["final_new_tokens"] for r in recs))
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
    for r in recs:
        if (r.get("schema_version") != SCHEMA_VERSION or r.get("teacher_model") != cfg["teacher_model"]
                or r.get("teacher_revision") != cfg["teacher_revision"] or r.get("teacher_seed") != int(cfg["teacher_seed"])
                or r.get("prompt_template_sha256") != prompt_hash or r.get("bank_manifest_hash") != bank["bank_manifest_hash"]
                or r.get("decoding", {}).get("query_constraint") != cfg["decoding"]["query_constraint"]
                or r.get("decoding", {}).get("final_constraint") != cfg["decoding"]["final_constraint"]
                or r.get("decoding", {}).get("constraint_engine") != cfg["engine"].get("constraint_engine", "xgrammar")):
            raise RuntimeError(f"STOP: existing part {path} was generated under a different teacher condition; "
                               f"refusing to mix (use a new traces_dir)")
    return True


def merge_parts(pdir: str, chunks, out: str, n_rows: int) -> int:
    records: List[dict] = []
    for start, end in chunks:
        recs = read_jsonl(part_path(pdir, start, end))
        assert len(recs) == end - start, f"incomplete part {part_path(pdir, start, end)}"
        records.extend(recs)
    assert [r["row_idx"] for r in records] == list(range(n_rows)), "row order broken"
    return write_jsonl_atomic(out, records)


def frozen_inputs(cfg: dict, bank: dict, pinfo: dict) -> dict:
    h = {"bank_manifest_sha256": bank["bank_manifest_hash"], "prompt_template_sha256": pinfo["template_sha256"],
         "prompt_instruction_file_sha256": pinfo["instruction_file_sha256"],
         "prompt_last_turn_file_sha256": pinfo["last_turn_file_sha256"],
         "teacher_model": cfg["teacher_model"], "teacher_revision": cfg["teacher_revision"],
         "teacher_snapshot_dir": hf_snapshot_dir(cfg["teacher_model"], cfg["teacher_revision"]),
         "config_sha256": cfg["_config_sha256"]}
    if bank["bank_manifest_hash"] != cfg["expected_bank_manifest_sha256"]:
        raise RuntimeError("STOP: bank manifest hash != expected (config)")
    if pinfo["template_sha256"] != cfg["expected_prompt_template_sha256"]:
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


# ---------------------------------------------------------------------------
def pick_smoke_rows(raw: List[dict], per_inventory: int) -> List[int]:
    got = {inv: [] for inv in INVENTORIES}
    for i, r in enumerate(raw):
        lab = inventory_label([components_of(r)[k] for k in ("AND", "OR", "NOT")])
        if lab in got and len(got[lab]) < per_inventory:
            got[lab].append(i)
    return sorted(i for v in got.values() for i in v)


def smoke_metrics(recs: List[dict]) -> dict:
    T = sum(len(r["turns"]) for r in recs)
    return {"episodes": len(recs),
            "valid_query_rate": sum(1 for r in recs for t in r["turns"] if t["valid"] and not t["repeated"]) / T,
            "invalid_query_rate": sum(1 for r in recs for t in r["turns"] if not t["valid"]) / T,
            "repeated_query_rate": sum(1 for r in recs for t in r["turns"] if t["valid"] and t["repeated"]) / T,
            "final_parse_rate": float(np.mean([r["final_parse_success"] for r in recs])),
            "raw_outputs_canonical_rate": float(np.mean([r["raw_outputs_canonical"] for r in recs])),
            "success_at_18": float(np.mean([r["success_at_18"] for r in recs])),
            "bit_accuracy_at_18": float(np.mean([r["bit_accuracy_at_18"] for r in recs])),
            "eig_optimal_rate": float(np.mean([t["eig_optimal"] for r in recs for t in r["turns"]])),
            "mean_eig_regret": float(np.mean([t["eig_regret"] for r in recs for t in r["turns"]])),
            "identified_at_18_rate": float(np.mean([r["identified_at_18"] for r in recs])),
            "per_inventory_success": {inv: float(np.mean([r["success_at_18"] for r in recs if inventory_label(r["inventory"]) == inv]))
                                      for inv in INVENTORIES if any(inventory_label(r["inventory"]) == inv for r in recs)}}


def run_smoke(args, cfg, backend, prompts, pinfo, bank) -> int:
    sm = cfg["smoke"]
    raw = load_raw_bank_split(resolve(cfg["bank"]), "train")
    idx = pick_smoke_rows(raw, int(sm["episodes_per_inventory"]))
    n_total = sum(len(load_raw_bank_split(resolve(cfg["bank"]), s)) for s in cfg["splits"])
    sdir = os.path.join(resolve(cfg["traces_dir"]), "smoke")
    os.makedirs(sdir, exist_ok=True)
    log(f"smoke: {len(idx)} train episodes, inventories "
        f"{sorted({inventory_label(EpisodeState(i, raw[i], 'train').inventory) for i in idx})}")
    results, traj_by_wave = [], {}
    for W in sm["wave_sizes"]:
        W = int(W)
        recs, wave_stats = [], []
        t_start = time.time()
        for w, s0 in enumerate(range(0, len(idx), W)):
            states = [EpisodeState(i, raw[i], "train") for i in idx[s0:s0 + W]]
            timing = {}
            recs += run_wave(backend, prompts, pinfo, cfg, bank, states, w, timing)
            wave_stats.append(timing)
        wall = time.time() - t_start
        gpus = gpu_snapshot()
        m = smoke_metrics(recs)
        tokens = sum(t["prompt_tokens"] + t["new_tokens"] for t in wave_stats)
        new_tokens = sum(t["new_tokens"] for t in wave_stats)
        turn_lat = np.mean([np.mean(t["turn_seconds"][:-1]) for t in wave_stats])
        r = {"wave_size": W, "wall_seconds": wall, "episodes_per_hour": 3600.0 * len(recs) / wall,
             "seconds_per_episode": wall / len(recs), "generated_tokens_per_second": new_tokens / wall,
             "processed_tokens_per_second": tokens / wall, "mean_batched_turn_seconds": float(turn_lat),
             "mean_turn_latency_ms_per_episode": float(np.mean([t["generation_latency_ms"] for rr in recs for t in rr["turns"]])),
             "final_latency_ms_per_episode": float(np.mean([rr["final_generation_latency_ms"] for rr in recs])),
             "estimated_full_hours": n_total / (3600.0 * len(recs) / wall),
             "gpu_memory_used_mib": [g["memory_used_mib"] for g in gpus], "metrics": m}
        results.append(r)
        traj_by_wave[W] = recs
        write_jsonl_atomic(os.path.join(sdir, f"smoke_wave{W}.jsonl"), recs)
        log(f"smoke wave_size={W}: {wall:.0f}s, {r['episodes_per_hour']:.0f} ep/h, est full {r['estimated_full_hours']:.2f} h, "
            f"invalid={m['invalid_query_rate']:.3f} repeat={m['repeated_query_rate']:.3f} final_ok={m['final_parse_rate']:.3f} "
            f"succ={m['success_at_18']:.3f} regret={m['mean_eig_regret']:.3f}")
    keys = sorted(traj_by_wave)
    invariance = None
    if len(keys) >= 2:                                     # batch invariance of greedy decoding
        a, b_ = traj_by_wave[keys[0]], traj_by_wave[keys[-1]]
        same = [ra["interactions"] == rb["interactions"] and ra["raw_final_output"] == rb["raw_final_output"]
                for ra, rb in zip(a, b_)]
        invariance = {"wave_sizes": [keys[0], keys[-1]], "identical_trajectories": int(sum(same)), "n": len(same)}
    best = max(results, key=lambda r: r["episodes_per_hour"])
    hard = {"model_loaded": True,
            "invalid_rate_ok": all(r["metrics"]["invalid_query_rate"] <= float(sm["max_invalid_rate"]) + 1e-12 for r in results),
            "repeat_rate_ok": all(r["metrics"]["repeated_query_rate"] <= float(sm["max_repeat_rate"]) + 1e-12 for r in results),
            "final_parse_ok": all(r["metrics"]["final_parse_rate"] == 1.0 for r in results),
            "eighteen_turns": all(len(rr["turns"]) == int(cfg["query_budget"]) for rs in traj_by_wave.values() for rr in rs),
            "environment_answers_match_theta": all(t["environment_answer"] == int(rr["theta_star"][t["action_id"]])
                                                   for rs in traj_by_wave.values() for rr in rs for t in rr["turns"]
                                                   if t["valid"] and not t["repeated"])}
    status = "PASS" if all(hard.values()) else "FAIL"
    rep = {"status": status, "checks": hard, "generated_utc": utc_now(), "backend": backend.info(),
           "gpus": gpu_snapshot(), "n_smoke_episodes": len(idx), "smoke_row_indices": idx,
           "n_full_episodes": n_total, "results": results, "batch_invariance": invariance,
           "recommended_wave_size": best["wave_size"], "config_sha256": cfg["_config_sha256"],
           "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    write_json(os.path.join(sdir, "smoke_report.json"), rep)
    md = resolve(sm["report"])
    os.makedirs(os.path.dirname(md), exist_ok=True)
    L = [f"# 70B teacher smoke benchmark — {cfg['teacher_model']}", "",
         f"Generated {rep['generated_utc']}; Slurm job {rep['slurm_job_id']}; status **{status}**.", "",
         "```text", f"backend         = {json.dumps({k: v for k, v in rep['backend'].items() if k != 'tokenizer'})}",
         f"GPUs            = {[g['name'] for g in rep['gpus']]}",
         f"model load      = {rep['backend'].get('load_seconds', float('nan')):.0f} s",
         f"smoke episodes  = {len(idx)} train rows (all inventories), full rollout = {n_total} episodes", "```", "",
         "| wave size | wall s | ep/h | s/ep | gen tok/s | proc tok/s | turn ms/ep | est. full h | GPU mem MiB | invalid | repeat | final ok | Success@18 | EIG regret |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for r in results:
        m = r["metrics"]
        L.append(f"| {r['wave_size']} | {r['wall_seconds']:.0f} | {r['episodes_per_hour']:.0f} | {r['seconds_per_episode']:.1f} | "
                 f"{r['generated_tokens_per_second']:.0f} | {r['processed_tokens_per_second']:.0f} | {r['mean_turn_latency_ms_per_episode']:.0f} | "
                 f"{r['estimated_full_hours']:.2f} | {[int(x) for x in r['gpu_memory_used_mib']]} | {m['invalid_query_rate']:.3f} | "
                 f"{m['repeated_query_rate']:.3f} | {m['final_parse_rate']:.3f} | {m['success_at_18']:.3f} | {m['mean_eig_regret']:.3f} |")
    L += ["", "```text"] + [f"{k:<36}= {v}" for k, v in hard.items()]
    if invariance:
        L.append(f"batch invariance (wave {invariance['wave_sizes']}) = {invariance['identical_trajectories']}/{invariance['n']} identical trajectories")
    L += [f"recommended wave size               = {best['wave_size']}", "```", "",
          "Per-episode turn latency is the batched turn wall time divided by the number of active episodes (amortised).",
          "Structured decoding: query turns are constrained to the remaining legal query strings, the final turn to "
          "`<guess>` + 24 bits; invalid/repeat/final-parse rates are therefore expected to be exactly 0 / 0 / 1.", ""]
    with open(md, "w") as f:
        f.write("\n".join(L))
    log(f"SMOKE {status} -> {md}")
    return 0 if status == "PASS" else 2


# ---------------------------------------------------------------------------
def run_full(args, cfg, backend, prompts, pinfo, bank) -> int:
    split = args.split
    raw = load_raw_bank_split(resolve(cfg["bank"]), split)
    if args.limit is not None:
        raw = raw[: args.limit]
    n = len(raw)
    W = int(args.wave_size or cfg["rollout"]["episodes_per_wave"])
    chunks = [(s, min(s + W, n)) for s in range(0, n, W)]
    pdir = parts_dir(cfg, split) if args.limit is None else \
        os.path.join(resolve(cfg["traces_dir"]), "smoke", f"parts_limit{args.limit}_{split}")
    os.makedirs(pdir, exist_ok=True)
    mine = [c for k, c in enumerate(chunks) if k % args.num_shards == args.shard_id]
    ph = pinfo["template_sha256"]
    log(f"[{split}] rows={n} waves={len(chunks)} wave_size={W} shard={args.shard_id}/{args.num_shards} mine={len(mine)}")
    meta = {"started_utc": utc_now(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "split": split,
            "shard_id": args.shard_id, "num_shards": args.num_shards, "wave_size": W, "limit": args.limit,
            "backend": backend.info(), "gpus": gpu_snapshot(), "frozen_inputs": frozen_inputs(cfg, bank, pinfo),
            "waves_done_this_run": 0, "episodes_done_this_run": 0}
    if not args.merge_only:
        todo = [c for c in mine if not (args.resume and part_complete(part_path(pdir, *c), c[1] - c[0], cfg, bank, ph))]
        log(f"  waves to compute: {len(todo)} (skipped {len(mine) - len(todo)} complete)")
        t0, done, violations = time.time(), 0, 0
        total_todo = sum(e - s for s, e in todo)
        for k, (start, end) in enumerate(todo):
            if os.path.exists(part_path(pdir, start, end)) and not args.resume:
                raise RuntimeError(f"STOP: {part_path(pdir, start, end)} exists; pass --resume")
            states = [EpisodeState(i, raw[i], split) for i in range(start, end)]
            timing = {}
            recs = run_wave(backend, prompts, pinfo, cfg, bank, states, k, timing)
            write_jsonl_atomic(part_path(pdir, start, end), recs)
            done += end - start
            rate = 3600.0 * done / (time.time() - t0)
            n_ok = sum(r["success_at_18"] for r in recs)
            # outputs outside the constrained set (invalid / repeated query, malformed final) -- never retried, only
            # recorded here and flagged by the Master Trace QC (plan sections 10, 18)
            viol = sum(1 for r in recs for t in r["turns"] if (not t["valid"]) or t["repeated"]) + \
                sum(1 for r in recs if not r["final_parse_success"])
            violations += viol
            log(f"  rows {start}-{end} done ({done}/{total_todo} this run, {rate:.0f} ep/h, {timing['wave_seconds']:.0f} s/wave, "
                f"~{(total_todo - done) / max(rate, 1e-9) * 60:.1f} min left) | wave success {n_ok}/{len(recs)}"
                + (f" | CONSTRAINT VIOLATIONS {viol} (recorded, QC will flag)" if viol else ""))
        meta.update(waves_done_this_run=len(todo), episodes_done_this_run=done, wall_seconds=time.time() - t0,
                    episodes_per_hour=(3600.0 * done / max(time.time() - t0, 1e-9)) if done else None,
                    constraint_violations_this_run=violations)
    meta["finished_utc"] = utc_now()
    if args.limit is None:
        append_run_meta(cfg, split, meta)
    missing = [c for c in chunks if not part_complete(part_path(pdir, *c), c[1] - c[0], cfg, bank, ph)]
    if missing:
        log(f"  {len(missing)} wave(s) still missing (other shards / resume) -- not merging")
        return 0
    out = trace_file(cfg, split) if args.limit is None else \
        os.path.join(resolve(cfg["traces_dir"]), "smoke", f"limit{args.limit}_{split}_{cfg['teacher_name']}.jsonl")
    k = merge_parts(pdir, chunks, out, n)
    log(f"  merged {k} records -> {out} (sha256 {sha256_file(out)[:16]}...)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", default="full", choices=["smoke", "full"])
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--backend", default="vllm", choices=["vllm", "mock"])
    ap.add_argument("--mock-policy", default="eig", dest="mock_policy")
    ap.add_argument("--mock-final", default="map", dest="mock_final")
    ap.add_argument("--wave-size", type=int, default=None, dest="wave_size")
    ap.add_argument("--limit", type=int, default=None, help="debug only: first N rows (output goes to smoke/)")
    ap.add_argument("--shard-id", type=int, default=0, dest="shard_id")
    ap.add_argument("--num-shards", type=int, default=1, dest="num_shards")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--merge-only", action="store_true", dest="merge_only")
    args = ap.parse_args(argv)
    assert 0 <= args.shard_id < args.num_shards
    cfg = load_config(args.config)
    bank = bank_info(resolve(cfg["bank"]))
    pinfo = prompt_info(resolve(cfg["prompt_dir"]))
    prompts = pinfo["prompts"]
    frozen_inputs(cfg, bank, pinfo)                        # STOP early on any mismatch
    if args.backend == "vllm" and hf_snapshot_dir(cfg["teacher_model"], cfg["teacher_revision"]) is None:
        raise RuntimeError(f"STOP: {cfg['teacher_model']}@{cfg['teacher_revision']} is not in the local HF cache")
    backend = make_backend(cfg, "mock", policy=args.mock_policy, final=args.mock_final) if args.backend == "mock" \
        else make_backend(cfg, "vllm")
    log(f"backend ready: {json.dumps({k: v for k, v in backend.info().items() if k != 'tokenizer'})}")
    if args.mode == "smoke":
        return run_smoke(args, cfg, backend, prompts, pinfo, bank)
    return run_full(args, cfg, backend, prompts, pinfo, bank)


if __name__ == "__main__":
    sys.exit(main())
