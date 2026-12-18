"""Word Guess evaluator (plan D8; port of the movie evaluation/official_v2/evaluate_official_movie.py): run ONE condition
over the configured rows (official manifest or the synthetic_test bank split) with the 40-turn interactive protocol,
greedy decoding, the frozen invalid/repeat policy and the shadow exact-posterior diagnostics.

    python evaluation/official/evaluate_official_word.py --config <yaml> --condition base --mode smoke
    python evaluation/official/evaluate_official_word.py --config <yaml> --condition base --mode full [--shard K/N]
    python evaluation/official/evaluate_official_word.py --config <yaml> --condition base --mode finalize

Resumable: one atomic JSON per completed episode under <out>/<condition>/episodes/row_XXXX.json; a completed condition
(metrics.json) is immutable; a completed output dir (overall_results.json) is never touched again.  Code hashes of the
evaluator are recorded in frozen_input_hashes.json and must not change for an output dir that already has one.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from typing import Callable, Dict, List

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from interactive_environment import (EXPECTED_OFFICIAL_ROWS, PROTOCOL, SCHEMA_VERSION, LLMWordEnv, load_episodes,  # noqa: E402
                                     prompt_info_frozen, resolve, sha256_file)
from metrics import aggregate, bootstrap_ci, cluster_bootstrap_ci  # noqa: E402
from model_loader import (adapter_path, conditions_of, display_of, environment_versions, generate_greedy, has_adapter,  # noqa: E402
                          is_base, load_model, load_tokenizer, load_training_tokenizer, model_ref_of, protocol_of, same_tokenizer,
                          stop_token_ids, student_info, tokenizer_fingerprint)
from stage2_word_guess.common import MAX_TURNS  # noqa: E402
from stage2_word_guess.sft_format import INVALID_FEEDBACK, attempt_text, feedback_text, parse_attempt  # noqa: E402
from stage1_word_guess.feedback import wordle_feedback  # noqa: E402
from s3_protocol import make_word_env_s3, protocol_doc  # noqa: E402  (Stage-3 s3 protocol; v1/v2 paths untouched)
from c_protocol import make_word_env_c, protocol_doc as protocol_doc_c  # noqa: E402  (Stage-3 Track C canonical envelope)
from stage2_word_guess.common import prompt_info as prompt_info_path  # noqa: E402  (Track C: the canonical instruction file)

CODE_FILES = ("interactive_environment.py", "model_loader.py", "metrics.py", "evaluate_official_word.py", "compare_multi_conditions.py",
              "report_multi_evaluation.py", "s3_protocol.py", "c_protocol.py")
REUSED_FROZEN_CODE = ("stage2_word_guess/sft_format.py", "stage2_word_guess/sft_format_v2.py", "stage2_word_guess/common.py",
                      "stage2_word_guess/episode_bank.py", "stage1_word_guess/feedback.py", "stage1_word_guess/eig.py",
                      "prompts/word_guess_instruction.txt")


def budget_of(cfg: dict, protocol: str) -> int:
    """New tokens per turn: decoding.max_new_tokens (v1) / decoding.max_new_tokens_v2 (v2 letter-level scratchpad, ~700 tokens on turn 2)."""
    d = cfg["decoding"]
    if protocol == "v2":
        if "max_new_tokens_v2" not in d:
            raise RuntimeError("STOP: a protocol-v2 condition needs decoding.max_new_tokens_v2")
        return int(d["max_new_tokens_v2"])
    if protocol == "s3":
        if "max_new_tokens_s3" not in d:
            raise RuntimeError("STOP: a protocol-s3 condition needs decoding.max_new_tokens_s3")
        return int(d["max_new_tokens_s3"])
    if protocol == "c":
        if "max_new_tokens_c" not in d:
            raise RuntimeError("STOP: a protocol-c condition needs decoding.max_new_tokens_c")
        return int(d["max_new_tokens_c"])
    return int(d["max_new_tokens"])


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json_atomic(path: str, obj) -> None:
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=1)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = os.path.abspath(path)
    cfg["_config_sha256"] = sha256_file(path)
    rows, n_exp = cfg["rows"], int(cfg["expected_rows"])
    if rows["source"] == "official" and not (0 < n_exp <= EXPECTED_OFFICIAL_ROWS):
        raise RuntimeError(f"STOP: official rows require 1..{EXPECTED_OFFICIAL_ROWS} expected rows, got {n_exp}")
    if rows.get("limit") is not None and int(rows["limit"]) != n_exp:
        raise RuntimeError(f"STOP: rows.limit {rows['limit']} != expected_rows {n_exp}")
    if int(cfg["max_turns"]) != MAX_TURNS:
        raise RuntimeError(f"STOP: config max_turns {cfg['max_turns']} != {MAX_TURNS}")
    conditions_of(cfg)
    return cfg


def frozen_input_hashes(cfg: dict, pinfo: dict) -> dict:
    conds = conditions_of(cfg)
    students = {c: student_info(cfg, c) for c in conds if not is_base(cfg, c)}
    for c, s in students.items():
        for fn in ("adapter_model.safetensors", "adapter_config.json"):
            if not os.path.exists(os.path.join(s["adapter"], fn)):
                raise RuntimeError(f"STOP: adapter file missing for {c}: {os.path.join(s['adapter'], fn)}")
    h = {"official_manifest_path": resolve(cfg["official_manifest"]), "official_manifest_file_sha256": sha256_file(resolve(cfg["official_manifest"])),
         "rows": dict(cfg["rows"]), "expected_rows": int(cfg["expected_rows"]),
         "prompt": {"instruction_file_sha256": pinfo["instruction_file_sha256"], "template_sha256": pinfo["template_sha256"]},
         "prompt_template_sha256": pinfo["template_sha256"], "conditions": conds,
         "students": {c: {"adapter_path": s["adapter"], "adapter_model_sha256": sha256_file(os.path.join(s["adapter"], "adapter_model.safetensors")),
                          "adapter_config_sha256": sha256_file(os.path.join(s["adapter"], "adapter_config.json"))} for c, s in students.items()},
         "base_model": cfg["base_model"], "base_model_ref": model_ref_of(cfg), "max_turns": MAX_TURNS, "decoding": cfg["decoding"],
         "protocols": {c: protocol_of(cfg, c) for c in conds},
         "evaluation_config_sha256": cfg["_config_sha256"],
         "code_sha256": {f: sha256_file(os.path.join(HERE, f)) for f in CODE_FILES if os.path.exists(os.path.join(HERE, f))},
         "reused_frozen_code_sha256": {f: sha256_file(os.path.join(BUNDLE, f)) for f in REUSED_FROZEN_CODE}}
    if h["official_manifest_file_sha256"] != cfg["expected_manifest_file_sha256"]:
        raise RuntimeError("STOP: official manifest hash != expected (config)")
    if h["prompt_template_sha256"] != cfg["expected_prompt_template_sha256"]:
        raise RuntimeError("STOP: prompt template hash != expected (config)")
    return h


def write_or_check_frozen(path: str, obj: dict, label: str) -> None:
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != obj:
            raise RuntimeError(f"STOP: {label} at {path} differs from the current run; refusing to continue")
    else:
        write_json_atomic(path, obj)


def protocol_record(cfg: dict) -> dict:
    """The frozen PROTOCOL; plus the s3 entry when a condition runs under s3 (v1/v2-only configs write PROTOCOL unchanged)."""
    used = {protocol_of(cfg, c) for c in conditions_of(cfg)}
    if used & {"s3", "c"}:
        extra = {"v1": "candidates scratchpad / action-only (frozen)", "v2": "letter-level scratchpad (frozen)"}
        if "s3" in used:
            extra["s3"] = protocol_doc("word")
        if "c" in used:
            extra["c"] = protocol_doc_c("word")
        return dict(PROTOCOL, protocols=extra)
    return PROTOCOL


# ---------------------------------------------------------------------------
def run_episode(gen: Callable[[List[dict], int], dict], cfg: dict, prompts: dict, ep: dict, condition: str, protocol: str = "v1") -> dict:
    """gen(messages, max_new_tokens) -> {text, prompt_tokens, new_tokens, truncated}.  Interaction until solved or 40 turns."""
    t0 = time.time()
    env = (make_word_env_c(ep, MAX_TURNS) if protocol == "c" else
           make_word_env_s3(ep, MAX_TURNS) if protocol == "s3" else LLMWordEnv(ep, MAX_TURNS, protocol))
    budget = budget_of(cfg, protocol)
    while not env.solved and env.turns_used < MAX_TURNS:
        g = gen(env.messages(prompts), budget)
        rec = env.step(g["text"])
        rec.update(raw_model_output=g["text"], prompt_tokens=int(g["prompt_tokens"]), new_tokens=int(g["new_tokens"]), truncated=bool(g["truncated"]))
    res = env.result()
    return {"schema_version": SCHEMA_VERSION, "model_condition": condition, "protocol": protocol, "rows_source": ep["row_source"],
            "row_idx": int(ep["row_idx"]), "row_sha256": ep["row_sha256"], "episode_id": ep["episode_id"], "vocab_group_id": ep["vocab_group_id"],
            "max_turns": MAX_TURNS, **res, "secret_word": ep["secret_word"], "turns": env.turns, "wall_time_s": time.time() - t0}


def episode_path(cond_dir: str, row_idx: int) -> str:
    return os.path.join(cond_dir, "episodes", f"row_{row_idx:04d}.json")


def record_complete(r: dict, condition: str) -> bool:
    return (r.get("schema_version") == SCHEMA_VERSION and r.get("model_condition") == condition and "attempts" in r and "success_at" in r
            and len(r.get("turns", [])) >= 1 and (r["solved"] or len(r["turns"]) == MAX_TURNS))


def load_completed(cond_dir: str, condition: str) -> dict:
    done = {}
    d = os.path.join(cond_dir, "episodes")
    if not os.path.isdir(d):
        return done
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".json"):
            continue
        try:
            with open(os.path.join(d, fn)) as f:
                r = json.load(f)
            if record_complete(r, condition):
                done[r["row_idx"]] = r
        except Exception:  # noqa: BLE001
            pass
    return done


def training_tokenizer_fingerprint(cfg: dict, condition: str):
    conds = conditions_of(cfg)
    s = student_info(cfg, condition) or student_info(cfg, next(c for c in conds if not is_base(cfg, c)))
    return tokenizer_fingerprint(load_training_tokenizer(s["training_tokenizer"])), s["training_tokenizer"]


def smoke_checks(records: List[dict], condition: str, model, tok_train_fp, tok_fp, pinfo, cfg) -> dict:
    chk = {"model_loaded": model is not None, "adapter_presence_matches_condition": has_adapter(model) == (adapter_path(cfg, condition) is not None),
           "same_tokenizer_as_training": same_tokenizer(tok_fp, tok_train_fp),
           "same_prompt_hash": pinfo["template_sha256"] == cfg["expected_prompt_template_sha256"],
           "loop_terminates": all(r["solved"] or len(r["turns"]) == MAX_TURNS for r in records),
           "attempt_parser_roundtrip": all(parse_attempt(attempt_text(w)) == w for r in records for w in r["turns"][0]["exact_set_before"] and [records[0]["secret_word"]])}
    env_ok = score_ok = True
    for r in records:
        for t in r["turns"]:
            if t["valid"]:
                env_ok &= t["feedback_text"] == feedback_text(wordle_feedback(r["secret_word"], t["parsed_attempt"]))
            else:
                env_ok &= t["feedback_text"] == INVALID_FEEDBACK and t["feedback_code"] is None
        score_ok &= (r["attempts"] == len(r["turns"])) if r["solved"] else (r["attempts"] == MAX_TURNS and len(r["turns"]) == MAX_TURNS)
        score_ok &= all(bool(r["success_at"][str(k)]) == (r["solved"] and r["attempts"] <= k) for k in (1, 3, 5, 40))
    chk["environment_feedback_lookup"] = bool(env_ok)
    chk["scoring_consistent"] = bool(score_ok)
    chk["n_records"] = len(records)
    chk["any_valid_attempt"] = any(t["valid"] for r in records for t in r["turns"])
    chk["any_candidates_parsed"] = any(t["candidates_ok"] for r in records for t in r["turns"])
    chk["protocol"] = protocol_of(cfg, condition)
    chk["any_v2_check_parsed"] = any(bool(t.get("check_ok")) for r in records for t in r["turns"])
    hard = [k for k in chk if k not in ("n_records", "any_valid_attempt", "any_candidates_parsed", "protocol", "any_v2_check_parsed")]
    chk["status"] = "PASS" if all(bool(chk[k]) for k in hard) else "FAIL"
    return chk


def finalize_metrics(records: List[dict], cfg: dict, condition: str, run_meta: dict, wall_time_s: float) -> dict:
    m = {"overall": aggregate(records)}
    bs = cfg["bootstrap"]
    att = [float(r["attempts"]) for r in records]
    groups = [r["vocab_group_id"] for r in records]
    m["bootstrap"] = {"mean_attempts": bootstrap_ci(att, bs["samples"], bs["seed"]),
                      "mean_attempts_cluster": cluster_bootstrap_ci(att, groups, min(bs["samples"], 2000), bs["seed"]),
                      "success_at_3": bootstrap_ci([float(bool(r["success_at"]["3"])) for r in records], bs["samples"], bs["seed"]),
                      "success_at_5": bootstrap_ci([float(bool(r["success_at"]["5"])) for r in records], bs["samples"], bs["seed"])}
    m.update(condition=condition, display=display_of(cfg, condition), run_meta=run_meta, wall_time_s_this_process=float(wall_time_s),
             mean_episode_wall_time_s=float(np.mean([r["wall_time_s"] for r in records])))
    return m


def finalize_condition(cfg: dict, condition: str, cond_dir: str, n_expected: int) -> int:
    episodes = load_episodes(cfg)[:n_expected]
    done = load_completed(cond_dir, condition)
    missing = [e["row_idx"] for e in episodes if e["row_idx"] not in done]
    if missing:
        raise RuntimeError(f"STOP: finalize {condition}: {len(missing)} rows incomplete (first {missing[:5]}); re-run the shards")
    meta_path = os.path.join(cond_dir, "run_meta.json")
    if not os.path.exists(meta_path):
        raise RuntimeError(f"STOP: {meta_path} missing (no shard ran?)")
    with open(meta_path) as f:
        run_meta = json.load(f)
    run_meta["finalized_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run_meta["finalized_by_slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    write_json_atomic(meta_path, run_meta)
    records = [done[e["row_idx"]] for e in episodes]
    traj = os.path.join(cond_dir, "trajectories.jsonl")
    with open(traj + ".tmp", "w") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(traj + ".tmp", traj)
    m = finalize_metrics(records, cfg, condition, run_meta, float(sum(r["wall_time_s"] for r in records)))
    write_json_atomic(os.path.join(cond_dir, "metrics.json"), m)
    o = m["overall"]
    log(f"FINALIZED {condition}: {len(records)} rows, mean attempts {o['mean_attempts']:.3f}, Success@3 {o['success_at']['3']:.3f}, "
        f"Success@5 {o['success_at']['5']:.3f}, invalid {o['invalid_attempt_rate']:.3f}, repeat {o['repeated_guess_rate']:.3f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--mode", default="full", choices=["smoke", "full", "finalize"])
    ap.add_argument("--limit", type=int, default=None, help="debug only: first N rows")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard", default=None, help="K/N: run only rows with row_idx %% N == K (full mode); finalize afterwards")
    args = ap.parse_args(argv)
    shard = None
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        assert 0 <= k < n, args.shard
        shard = (k, n)
        if args.mode != "full":
            raise RuntimeError("STOP: --shard applies to --mode full only")
    cfg = load_config(args.config)
    if args.condition not in conditions_of(cfg):
        raise RuntimeError(f"STOP: condition {args.condition!r} not in {conditions_of(cfg)}")
    root = resolve(cfg["output_dir"])
    n_expected = int(cfg["expected_rows"])
    cond_dir = os.path.join(root, "smoke", args.condition) if args.mode == "smoke" else os.path.join(root, args.condition)
    if os.path.exists(os.path.join(root, "overall_results.json")):
        raise RuntimeError(f"STOP: {root} already holds a completed evaluation (overall_results.json); use a new dir")
    if args.mode in ("full", "finalize") and os.path.exists(os.path.join(cond_dir, "metrics.json")):
        raise RuntimeError(f"STOP: condition '{args.condition}' already completed in {cond_dir}; immutable")
    if args.mode == "finalize":
        return finalize_condition(cfg, args.condition, cond_dir, n_expected)
    os.makedirs(cond_dir, exist_ok=True)
    os.makedirs(os.path.join(root, "logs"), exist_ok=True)
    pinfo = prompt_info_frozen()
    if cfg.get("prompt_file_c"):                                   # Track C: the canonical instruction file (every condition under c)
        if not all(protocol_of(cfg, c) == "c" for c in conditions_of(cfg)):
            raise RuntimeError("STOP: prompt_file_c requires every condition under protocol c")
        pc = prompt_info_path(resolve(cfg["prompt_file_c"]))
        pinfo = {"prompts": {"text": pc["text"]}, "instruction_file_sha256": pc["instruction_file_sha256"], "template_sha256": pc["template_sha256"],
                 "instruction_path": pc["instruction_path"], "frozen_official_prompt": {k: v for k, v in prompt_info_frozen().items() if k != "prompts"}}
    elif any(protocol_of(cfg, c) == "c" for c in conditions_of(cfg)):
        raise RuntimeError("STOP: a protocol-c condition needs prompt_file_c (the canonical instruction)")
    prompts = pinfo["prompts"]
    hashes = frozen_input_hashes(cfg, pinfo)
    if args.mode == "full":
        write_or_check_frozen(os.path.join(root, "frozen_input_hashes.json"), hashes, "frozen_input_hashes")
        write_or_check_frozen(os.path.join(root, "evaluation_protocol.json"), protocol_record(cfg), "evaluation_protocol")
        cfg_copy = os.path.join(root, "evaluation_config.yaml")
        if not os.path.exists(cfg_copy):                                       # atomic copy (movie gate-1 lesson)
            fd, tmp = tempfile.mkstemp(prefix="evaluation_config.yaml.", suffix=".tmp", dir=root)
            with open(cfg["_config_path"]) as fi, os.fdopen(fd, "w") as fo:
                fo.write(fi.read())
            os.replace(tmp, cfg_copy)
        if sha256_file(cfg_copy) != cfg["_config_sha256"]:
            raise RuntimeError("STOP: evaluation_config.yaml in the output dir differs from --config")
    episodes = load_episodes(cfg)
    n_rows = cfg["smoke"]["rows_per_condition"] if args.mode == "smoke" else n_expected
    if args.limit is not None:
        n_rows = min(n_rows, args.limit)
    episodes = episodes[:n_rows]

    import torch
    torch.manual_seed(int(cfg["decoding"]["seed"]))
    tok = load_tokenizer(cfg)
    tok_fp = tokenizer_fingerprint(tok)
    tok_train_fp, tok_train_dir = training_tokenizer_fingerprint(cfg, args.condition)
    if not same_tokenizer(tok_fp, tok_train_fp):
        raise RuntimeError(f"STOP: evaluation tokenizer != training tokenizer ({tok_train_dir}) for {args.condition}")
    log(f"loading {args.condition} on {args.device} ...")
    model = load_model(cfg, args.condition, args.device)
    if has_adapter(model) != (not is_base(cfg, args.condition)):
        raise RuntimeError(f"STOP: adapter presence {has_adapter(model)} does not match condition {args.condition!r}")
    stop_ids = stop_token_ids(model, tok)
    log(f"loaded; adapter={has_adapter(model)} stop_ids={stop_ids} pad={tok.pad_token_id}")
    gen = lambda msgs, budget: generate_greedy(model, tok, msgs, budget, stop_ids)  # noqa: E731
    protocol = protocol_of(cfg, args.condition)
    run_meta = {"condition": args.condition, "display": display_of(cfg, args.condition), "mode": args.mode, "rows": dict(cfg["rows"]),
                "expected_rows": n_expected, "protocol": protocol, "max_new_tokens": budget_of(cfg, protocol), "device": args.device,
                "adapter_attached": has_adapter(model), "adapter_path": adapter_path(cfg, args.condition), "stop_token_ids": stop_ids,
                "tokenizer": tok_fp, "training_tokenizer": tok_train_fp, "training_tokenizer_dir": tok_train_dir, "decoding": cfg["decoding"],
                "max_turns": MAX_TURNS, "environment": environment_versions(), "code_sha256": hashes["code_sha256"],
                "reused_frozen_code_sha256": hashes["reused_frozen_code_sha256"], "base_model_ref": hashes["base_model_ref"],
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json_atomic(os.path.join(cond_dir, "run_meta.json"), run_meta)
    done = load_completed(cond_dir, args.condition)
    todo = [e for e in episodes if e["row_idx"] not in done and (shard is None or e["row_idx"] % shard[1] == shard[0])]
    log(f"{args.mode}{'' if shard is None else f' shard {shard[0]}/{shard[1]}'}: {len(episodes)} rows, {len(done)} already complete, {len(todo)} to run")
    t0 = time.time()
    for k, ep in enumerate(todo, 1):
        rec = run_episode(gen, cfg, prompts, ep, args.condition, protocol)
        write_json_atomic(episode_path(cond_dir, ep["row_idx"]), rec)
        done[ep["row_idx"]] = rec
        if k % 10 == 0 or k == len(todo) or args.mode == "smoke":
            rate = (time.time() - t0) / k
            solved = sum(bool(r["solved"]) for r in done.values())
            mean_att = float(np.mean([r["attempts"] for r in done.values()]))
            log(f"  row {ep['row_idx']} done ({k}/{len(todo)}, {rate:.1f}s/episode, ~{rate * (len(todo) - k) / 60:.1f} min left) | solved {solved}/{len(done)} "
                f"mean attempts {mean_att:.2f} | last: attempts={rec['attempts']} solved={rec['solved']} invalid={rec['n_invalid']} rep={rec['n_repeated']}")
    if shard is not None:
        log(f"shard {shard[0]}/{shard[1]} done ({len(todo)} rows this process); run --mode finalize after all shards")
        return 0
    records = [done[e["row_idx"]] for e in episodes]
    traj = os.path.join(cond_dir, "trajectories.jsonl")
    with open(traj + ".tmp", "w") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(traj + ".tmp", traj)
    if args.mode == "smoke":
        chk = smoke_checks(records, args.condition, model, tok_train_fp, tok_fp, pinfo, cfg)
        chk["wall_time_s"] = time.time() - t0
        chk["seconds_per_episode"] = float(np.mean([r["wall_time_s"] for r in records]))
        chk["mean_attempts"] = float(np.mean([r["attempts"] for r in records]))
        chk["projected_full_run_hours"] = chk["seconds_per_episode"] * n_expected / 3600
        write_json_atomic(os.path.join(cond_dir, "smoke_report.json"), chk)
        log(f"SMOKE {chk['status']}: " + json.dumps({k: v for k, v in chk.items() if k != 'status'}))
        return 0 if chk["status"] == "PASS" else 1
    if len(records) != n_expected:
        raise RuntimeError(f"STOP: {len(records)} completed rows != {n_expected}")
    m = finalize_metrics(records, cfg, args.condition, run_meta, time.time() - t0)
    write_json_atomic(os.path.join(cond_dir, "metrics.json"), m)
    o = m["overall"]
    log(f"DONE {args.condition}: mean attempts {o['mean_attempts']:.3f} Success@3 {o['success_at']['3']:.3f} Success@5 {o['success_at']['5']:.3f} "
        f"invalid {o['invalid_attempt_rate']:.3f} repeat {o['repeated_guess_rate']:.3f} cand-exact {o['candidates_equal_exact_rate']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
