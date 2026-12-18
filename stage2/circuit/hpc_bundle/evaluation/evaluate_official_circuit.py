"""Run ONE condition (base | any student declared in the config) over the frozen official 300 rows
with the 18-query interactive protocol, greedy decoding and exact-EIG
diagnostics (plan sections 5-14, 19, 24, 25).

    python evaluation/evaluate_official_circuit.py --config <yaml> --condition base --mode smoke
    python evaluation/evaluate_official_circuit.py --config <yaml> --condition base --mode full

Resumable: one atomic JSON per completed episode under
``<out>/<condition>/episodes/row_XXXXX.json``; finished rows are never
regenerated; the final ``trajectories.jsonl`` is a deterministic merge.
A completed condition (``metrics.json`` present) is immutable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from typing import List

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from interactive_environment import (EXPECTED_ROWS, PROTOCOL, QUERY_BUDGET, SCHEMA_VERSION,  # noqa: E402
                                     CircuitEnvironment, build_final_messages, build_query_messages,
                                     classify_query, environment_step, hypothesis_space,
                                     load_official_episodes, prompt_info, score_final, sha256_file)
from exact_eig_diagnostics import EIGTracker  # noqa: E402
from metrics import aggregate, bootstrap_ci, per_inventory  # noqa: E402
from model_loader import (CONDITIONS, adapter_path, budgets_of, conditions_of, environment_versions, generate_greedy,  # noqa: E402
                          has_adapter, load_model, load_tokenizer, protocol_of, resolve, stop_token_ids, student_info,
                          tokenizer_fingerprint)
from s3_protocol import classify_query_s3, protocol_doc, score_final_s3  # noqa: E402  (Stage-3 s3 protocol; the v1 path is untouched)
from c_protocol import classify_query_c, protocol_doc as protocol_doc_c, score_final_c  # noqa: E402  (Stage-3 Track C canonical envelope)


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
    return cfg


def frozen_input_hashes(cfg: dict, pinfo: dict) -> dict:
    conds = conditions_of(cfg)
    students = {c: student_info(cfg, c) for c in conds if c != "base"}
    first = next(iter(students.values()))
    adapter = first["adapter"]
    h = {
        "official_manifest_path": resolve(cfg["official_manifest"]),
        "official_manifest_file_sha256": sha256_file(resolve(cfg["official_manifest"])),
        "prompt_instruction_file_sha256": pinfo["instruction_file_sha256"],
        "prompt_last_turn_file_sha256": pinfo["last_turn_file_sha256"],
        "prompt_template_sha256": pinfo["template_sha256"],
        "conditions": conds,
        "student_adapter_path": adapter,
        "student_adapter_model_sha256": sha256_file(os.path.join(adapter, "adapter_model.safetensors")),
        "student_adapter_config_sha256": sha256_file(os.path.join(adapter, "adapter_config.json")),
        "students": {c: {"adapter_path": s["adapter"],
                         "adapter_model_sha256": sha256_file(os.path.join(s["adapter"], "adapter_model.safetensors")),
                         "adapter_config_sha256": sha256_file(os.path.join(s["adapter"], "adapter_config.json"))}
                     for c, s in students.items()},
        "base_model": cfg["base_model"],
        "condition_protocols": {c: protocol_of(cfg, c) for c in conds},
        "decoding": cfg["decoding"],
        "evaluation_config_sha256": cfg["_config_sha256"],
        "code_sha256": {f: sha256_file(os.path.join(HERE, f)) for f in
                        ("interactive_environment.py", "exact_eig_diagnostics.py", "model_loader.py",
                         "metrics.py", "evaluate_official_circuit.py", "compare_multi_conditions.py",
                         "report_multi_evaluation.py", "s3_protocol.py", "c_protocol.py") if os.path.exists(os.path.join(HERE, f))},
        "reused_frozen_code_sha256": {f: sha256_file(os.path.join(BUNDLE, f)) for f in
                                      ("sft_format.py", "circuit_hypotheses.py", "circuit_validation.py")},
    }
    if h["official_manifest_file_sha256"] != cfg["expected_manifest_file_sha256"]:
        raise RuntimeError("STOP: official manifest hash != expected (config)")
    if h["prompt_template_sha256"] != cfg["expected_prompt_template_sha256"]:
        raise RuntimeError("STOP: prompt template hash != expected (config)")
    return h


def write_or_check_frozen(path: str, obj: dict, label: str) -> None:
    """Write once; on resume the existing file must be identical (immutability)."""
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != obj:
            raise RuntimeError(f"STOP: {label} at {path} differs from the current run; refusing to continue")
    else:
        write_json_atomic(path, obj)


def protocol_record(cfg: dict) -> dict:
    """The frozen PROTOCOL; plus the s3 entry when a condition runs under s3 (v1-only configs write PROTOCOL unchanged)."""
    used = {protocol_of(cfg, c) for c in conditions_of(cfg)}
    if used & {"s3", "c"}:
        extra = {"v1": "the frozen Stage-2 behaviour (this PROTOCOL)"}
        if "s3" in used:
            extra["s3"] = protocol_doc("circuit")
        if "c" in used:
            extra["c"] = protocol_doc_c("circuit")
        return dict(PROTOCOL, protocols=extra)
    return PROTOCOL


# ---------------------------------------------------------------------------
def run_episode(model, tok, stop_ids, cfg, prompts, ep, condition) -> dict:
    t0 = time.time()
    protocol = protocol_of(cfg, condition)
    bud = budgets_of(cfg, condition)
    s3 = protocol == "s3"
    canon = protocol == "c"
    inv = [int(x) for x in ep["inventory"]]
    components = {"AND": inv[0], "OR": inv[1], "NOT": inv[2]}
    env = CircuitEnvironment(ep["theta_star"])
    _, pred = hypothesis_space(inv)
    tracker = EIGTracker(pred)
    asked = {}
    history: List[tuple] = []
    turns = []
    for t in range(1, QUERY_BUDGET + 1):
        msgs = build_query_messages(prompts, components, history)
        g = generate_greedy(model, tok, msgs, bud["query_max_new_tokens"], stop_ids)
        cls = classify_query_c(g["text"], asked) if canon else (classify_query_s3(g["text"], asked) if s3 else classify_query(g["text"], asked))
        eig = tracker.score_turn(cls["action_id"], cls["valid"], cls["repeated"])
        y, feedback = environment_step(env, cls, asked)
        if cls["valid"] and not cls["repeated"]:
            tracker.observe(cls["action_id"], y)
        history.append((g["text"].strip(), feedback))
        turns.append({"turn": t, "raw_model_output": g["text"], "parsed_query": cls["parsed_query"],
                      "action_id": cls["action_id"], "valid": cls["valid"], "repeated": cls["repeated"],
                      "lenient_query_found": cls["lenient_query_found"],
                      "environment_answer": y, "feedback": feedback,
                      "exact_selected_eig": eig["exact_selected_eig"], "exact_max_eig": eig["exact_max_eig"],
                      "eig_regret": eig["eig_regret"], "eig_optimal": eig["eig_optimal"],
                      "n_tied_optimal_actions": eig["n_tied_optimal_actions"],
                      "version_space_before": eig["version_space_before"],
                      "version_space_after": tracker.version_space_size,
                      "prompt_tokens": g["prompt_tokens"], "new_tokens": g["new_tokens"],
                      "truncated": g["truncated"],
                      **({k: cls[k] for k in ("s3_foreign_tags", "s3_foreign_chars", "s3_had_foreign")} if s3 else {}),
                      **({k: v for k, v in cls.items() if k.startswith("c_")} if canon else {})})
    msgs = build_final_messages(prompts, components, history)
    g = generate_greedy(model, tok, msgs, bud["final_max_new_tokens"], stop_ids)
    fin = score_final_c(g["text"], ep["theta_star"]) if canon else (score_final_s3(g["text"], ep["theta_star"]) if s3 else score_final(g["text"], ep["theta_star"]))
    rec = {"schema_version": SCHEMA_VERSION, "model_condition": condition, "protocol": protocol,
           "official_row_idx": int(ep["row_idx"]), "official_key": int(ep["key"]), "inventory": inv,
           "query_budget": QUERY_BUDGET, "turns": turns,
           "raw_final_output": g["text"], "final_prompt_tokens": g["prompt_tokens"],
           "final_new_tokens": g["new_tokens"], "final_truncated": g["truncated"],
           "parsed_final_guess": fin["parsed_final_guess"], "final_parse_success": fin["final_parse_success"],
           "lenient_guess_found": fin["lenient_guess_found"],
           **({"final_" + k: fin[k] for k in ("s3_foreign_tags", "s3_foreign_chars", "s3_had_foreign")} if s3 else {}),
           **({"final_" + k: v for k, v in fin.items() if k.startswith("c_")} if canon else {}),
           "theta_star": "".join(str(int(b)) for b in ep["theta_star"]),        # private artifact only
           "success_at_18": fin["success_at_18"], "bit_accuracy_at_18": fin["bit_accuracy_at_18"],
           "version_space_size_final": tracker.version_space_size,
           "wall_time_s": time.time() - t0}
    return rec


def episode_path(cond_dir: str, row_idx: int) -> str:
    return os.path.join(cond_dir, "episodes", f"row_{row_idx:05d}.json")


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
            if r.get("schema_version") == SCHEMA_VERSION and r.get("model_condition") == condition \
                    and len(r.get("turns", [])) == QUERY_BUDGET:
                done[r["official_row_idx"]] = r
        except Exception:
            pass                                       # partial/corrupt file -> regenerate that row
    return done


def smoke_checks(records: List[dict], condition: str, model, tok, tok_train_fp, tok_fp, pinfo, cfg) -> dict:
    from sft_format import action_to_query_text, parse_guess, parse_query
    chk = {}
    chk["model_loaded"] = model is not None
    chk["adapter_presence_matches_condition"] = has_adapter(model) == (adapter_path(cfg, condition) is not None)
    chk["same_tokenizer_as_training"] = (tok_fp["vocab_sha256"] == tok_train_fp["vocab_sha256"]
                                         and tok_fp["chat_template_sha256"] == tok_train_fp["chat_template_sha256"])
    chk["same_prompt_hash"] = pinfo["template_sha256"] == cfg["expected_prompt_template_sha256"]
    chk["eighteen_turn_loop"] = all(len(r["turns"]) == QUERY_BUDGET for r in records)
    chk["query_parser_roundtrip"] = all(parse_query(action_to_query_text(a)) == a for a in range(24))
    chk["final_parser"] = parse_guess("<guess>" + "01" * 12 + "</guess>") == "01" * 12
    ok = True
    for r in records:
        theta = [int(c) for c in r["theta_star"]]
        for t in r["turns"]:
            if t["valid"] and not t["repeated"]:
                ok &= t["environment_answer"] == theta[t["action_id"]]
            if not t["valid"]:
                ok &= t["environment_answer"] is None and t["feedback"] == "Invalid query."
    chk["environment_answer_lookup"] = bool(ok)
    chk["final_scorer_ran"] = all("success_at_18" in r and "bit_accuracy_at_18" in r for r in records)
    chk["eig_diagnostics_present"] = all(all(k in t for k in ("exact_selected_eig", "exact_max_eig", "eig_regret",
                                                                "eig_optimal")) for r in records for t in r["turns"])
    chk["n_records"] = len(records)
    chk["any_well_formed_query"] = any(t["valid"] for r in records for t in r["turns"])
    chk["any_well_formed_final"] = any(r["final_parse_success"] for r in records)
    hard = [k for k in chk if k not in ("n_records", "any_well_formed_query", "any_well_formed_final")]
    chk["status"] = "PASS" if all(bool(chk[k]) for k in hard) else "FAIL"
    return chk


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--condition", required=True, help="base or a student declared in the config")
    ap.add_argument("--mode", default="full", choices=["smoke", "full"])
    ap.add_argument("--limit", type=int, default=None, help="debug only: first N rows")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.condition not in conditions_of(cfg):
        raise RuntimeError(f"STOP: condition {args.condition!r} not in config conditions {conditions_of(cfg)}")
    root = resolve(cfg["output_dir"])
    cond_dir = os.path.join(root, "smoke", args.condition) if args.mode == "smoke" else os.path.join(root, args.condition)
    if os.path.exists(os.path.join(root, "overall_results.json")):
        raise RuntimeError(f"STOP: {root} already holds a completed evaluation (overall_results.json); use a new dir")
    if args.mode == "full" and os.path.exists(os.path.join(cond_dir, "metrics.json")):
        raise RuntimeError(f"STOP: condition '{args.condition}' already completed in {cond_dir}; immutable")
    os.makedirs(cond_dir, exist_ok=True)
    os.makedirs(os.path.join(root, "logs"), exist_ok=True)

    pinfo = prompt_info(resolve(cfg["prompt_dir"]))
    prompts = pinfo["prompts"]
    hashes = frozen_input_hashes(cfg, pinfo)
    if args.mode == "full":
        write_or_check_frozen(os.path.join(root, "frozen_input_hashes.json"), hashes, "frozen_input_hashes")
        write_or_check_frozen(os.path.join(root, "evaluation_protocol.json"), protocol_record(cfg), "evaluation_protocol")
        cfg_copy = os.path.join(root, "evaluation_config.yaml")
        if not os.path.exists(cfg_copy):
            with open(cfg["_config_path"]) as fi, open(cfg_copy, "w") as fo:
                fo.write(fi.read())
        elif sha256_file(cfg_copy) != cfg["_config_sha256"]:
            raise RuntimeError("STOP: evaluation_config.yaml in the output dir differs from --config")

    episodes = load_official_episodes(resolve(cfg["official_manifest"]))
    n_rows = cfg["smoke"]["rows_per_condition"] if args.mode == "smoke" else EXPECTED_ROWS
    if args.limit is not None:
        n_rows = min(n_rows, args.limit)
    episodes = episodes[:n_rows]

    import torch
    torch.manual_seed(int(cfg["decoding"]["seed"]))
    tok = load_tokenizer(cfg)
    tok_fp = tokenizer_fingerprint(tok)
    from transformers import AutoTokenizer
    _first_student = next(c for c in conditions_of(cfg) if c != "base")
    _tok_dir = (student_info(cfg, args.condition) or student_info(cfg, _first_student))["training_tokenizer"]
    tok_train_fp = tokenizer_fingerprint(AutoTokenizer.from_pretrained(_tok_dir))
    log(f"loading {args.condition} on {args.device} ...")
    model = load_model(cfg, args.condition, args.device)
    stop_ids = stop_token_ids(model, tok)
    log(f"loaded; adapter={has_adapter(model)} stop_ids={stop_ids} pad={tok.pad_token_id} "
        f"dtype={next(model.parameters()).dtype}")
    run_meta = {"condition": args.condition, "mode": args.mode, "device": args.device,
                "protocol": protocol_of(cfg, args.condition), "budgets": budgets_of(cfg, args.condition),
                "adapter_attached": has_adapter(model), "stop_token_ids": stop_ids,
                "tokenizer": tok_fp, "training_tokenizer": tok_train_fp,
                "decoding": cfg["decoding"], "environment": environment_versions(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json_atomic(os.path.join(cond_dir, "run_meta.json"), run_meta)

    done = load_completed(cond_dir, args.condition)
    todo = [e for e in episodes if e["row_idx"] not in done]
    log(f"{args.mode}: {len(episodes)} rows, {len(done)} already complete, {len(todo)} to run")
    t0 = time.time()
    for k, ep in enumerate(todo, 1):
        rec = run_episode(model, tok, stop_ids, cfg, prompts, ep, args.condition)
        write_json_atomic(episode_path(cond_dir, ep["row_idx"]), rec)
        done[ep["row_idx"]] = rec
        if k % 10 == 0 or k == len(todo) or args.mode == "smoke":
            rate = (time.time() - t0) / k
            n_ok = sum(bool(r["success_at_18"]) for r in done.values())
            log(f"  row {ep['row_idx']} done ({k}/{len(todo)}, {rate:.1f}s/episode, "
                f"~{rate * (len(todo) - k) / 60:.1f} min left) | success so far {n_ok}/{len(done)} "
                f"| last: valid={sum(t['valid'] for t in rec['turns'])}/18 final_ok={rec['final_parse_success']}")

    records = [done[e["row_idx"]] for e in episodes]
    assert [r["official_row_idx"] for r in records] == [e["row_idx"] for e in episodes]
    traj = os.path.join(cond_dir, "trajectories.jsonl")
    tmp = traj + ".tmp"
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, traj)

    if args.mode == "smoke":
        chk = smoke_checks(records, args.condition, model, tok, tok_train_fp, tok_fp, pinfo, cfg)
        chk["wall_time_s"] = time.time() - t0
        chk["seconds_per_episode"] = (time.time() - t0) / max(1, len(todo))
        write_json_atomic(os.path.join(cond_dir, "smoke_report.json"), chk)
        log(f"SMOKE {chk['status']}: " + json.dumps({k: v for k, v in chk.items() if k != 'status'}))
        return 0 if chk["status"] == "PASS" else 1

    if len(records) != EXPECTED_ROWS:
        raise RuntimeError(f"STOP: {len(records)} completed rows != {EXPECTED_ROWS}")
    m = per_inventory(records)
    m["bootstrap"] = {
        "success_at_18": bootstrap_ci([float(r["success_at_18"]) for r in records],
                                      cfg["bootstrap"]["samples"], cfg["bootstrap"]["seed"]),
        "bit_accuracy_at_18": bootstrap_ci([float(r["bit_accuracy_at_18"]) for r in records],
                                           cfg["bootstrap"]["samples"], cfg["bootstrap"]["seed"]),
    } if cfg["bootstrap"]["enabled"] else None
    m["condition"] = args.condition
    m["run_meta"] = run_meta
    m["wall_time_s_this_process"] = time.time() - t0
    m["mean_episode_wall_time_s"] = float(np.mean([r["wall_time_s"] for r in records]))
    write_json_atomic(os.path.join(cond_dir, "metrics.json"), m)
    o = m["overall"]
    log(f"DONE {args.condition}: Success@18={o['success_at_18']:.3f} BitAcc={o['bit_accuracy_at_18']:.3f} "
        f"final_parse={o['final_parse_success_rate']:.3f} valid={o['valid_query_rate']:.3f} "
        f"EIG-opt={o['eig_optimal_rate']:.3f} regret={o['mean_eig_regret']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
