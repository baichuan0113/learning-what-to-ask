"""v2 evaluator: run ONE condition (base | any declared student) over the official 300 rows OR a held-out synthetic split of
the episode bank, under per-condition protocols v1 (frozen action-only behaviour) or v2 (belief scratchpad), with the
18-query interactive protocol, greedy decoding, exact-EIG diagnostics and -- for v2 conditions -- belief diagnostics
against the exact posterior marginals.  Copy of evaluation/evaluate_official_circuit.py (2026-09-19); the frozen
interactive_environment.py is imported, never edited.

    python evaluation/official_v2/evaluate_official_circuit.py --config <yaml> --condition <c> --mode smoke
    python evaluation/official_v2/evaluate_official_circuit.py --config <yaml> --condition <c> --mode full [--shard k/n]
    python evaluation/official_v2/evaluate_official_circuit.py --config <yaml> --condition <c> --mode finalize

Rows: cfg['rows'] = {source: official} (the frozen manifest, exactly 300 rows) or {source: synthetic_test, bank_dir, limit}
(the first `limit` rows of the theta-disjoint held-out split; never trained on); cfg['expected_rows'] must match.
Resumable: one atomic JSON per completed episode under <out>/<condition>/episodes/row_XXXXX.json; a shard writes its
rows and exits; `finalize` merges the episodes into trajectories.jsonl + metrics.json (immutable once written).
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
EVAL_DIR = os.path.abspath(os.path.join(HERE, ".."))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (BUNDLE, EVAL_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from interactive_environment import (EXPECTED_ROWS, PROTOCOL, QUERY_BUDGET, SCHEMA_VERSION,  # noqa: E402  (frozen v1)
                                     CircuitEnvironment, build_final_messages, build_query_messages,
                                     classify_query, environment_step, hypothesis_space,
                                     load_official_episodes, prompt_info, score_final, sha256_file)
from exact_eig_diagnostics import EIGTracker  # noqa: E402  (frozen v1)
from metrics_v2 import aggregate, bootstrap_ci, per_inventory  # noqa: E402  (official_v2/metrics_v2.py)
from loader_v2 import (adapter_path, budgets_of, conditions_of, environment_versions, generate_greedy,  # noqa: E402
                          has_adapter, load_model, load_tokenizer, prompt_dir_of, protocol_of, resolve, stop_token_ids,
                          student_info, tokenizer_fingerprint)
from v2_protocol import classify_query_v2, protocol_doc, score_final_v2  # noqa: E402
from bank_adapter import load_bank_split  # noqa: E402

SCHEMA_VERSION_V2 = "circuit_llm_eval_v2"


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


def rows_spec(cfg: dict) -> dict:
    r = dict(cfg.get("rows") or {"source": "official"})
    assert r["source"] in ("official", "synthetic_test"), r
    return r


def load_episodes(cfg: dict) -> List[dict]:
    r = rows_spec(cfg)
    n_expected = int(cfg["expected_rows"])
    if r["source"] == "official":
        eps = load_official_episodes(resolve(cfg["official_manifest"]))      # always the complete frozen manifest (300 rows)
        assert EXPECTED_ROWS == len(eps)
        if r.get("stride") is not None:                                        # 2026-11-10: stratified subset row_idx % stride == 0
            stride = int(r["stride"])                                          # (the manifest is sorted by inventory: 100 rows each,
            eps = [e for e in eps if e["row_idx"] % stride == 0]              # so stride 3 gives 34/33/33 rows per inventory)
        else:
            limit = int(r.get("limit", len(eps)))                             # first-N official rows
            if not (0 < limit <= len(eps)):
                raise RuntimeError(f"STOP: rows.limit {r.get('limit')} must be in 1..{len(eps)}")
            eps = eps[:limit]
        if len(eps) != n_expected:
            raise RuntimeError(f"STOP: {len(eps)} official rows selected by {r}, expected_rows {n_expected}")
        assert len({e["row_idx"] for e in eps}) == len(eps)
        return eps
    eps = load_bank_split(resolve(r["bank_dir"]), "synthetic_test")
    limit = int(r.get("limit", len(eps)))
    eps = eps[:limit]
    if len(eps) != n_expected:
        raise RuntimeError(f"STOP: {len(eps)} synthetic_test rows loaded, expected {n_expected}")
    assert [e["row_idx"] for e in eps] == list(range(n_expected))
    return eps


def prompt_infos(cfg: dict) -> dict:
    used = {protocol_of(cfg, c) for c in conditions_of(cfg)}
    out = {}
    for p in sorted(used):
        pi = prompt_info(prompt_dir_of(cfg, p))
        if pi["template_sha256"] != cfg["expected_prompt_template_sha256"][p]:
            raise RuntimeError(f"STOP: prompt template hash for protocol {p} != expected (config)")
        out[p] = pi
    return out


def frozen_input_hashes(cfg: dict, pinfos: dict) -> dict:
    conds = conditions_of(cfg)
    students = {c: student_info(cfg, c) for c in conds if c != "base"}
    r = rows_spec(cfg)
    h = {"rows": r, "expected_rows": int(cfg["expected_rows"]),
         "official_manifest_path": resolve(cfg["official_manifest"]),
         "official_manifest_file_sha256": sha256_file(resolve(cfg["official_manifest"])),
         "bank_manifest_sha256": (sha256_file(os.path.join(resolve(r["bank_dir"]), "bank_manifest.json")) if r["source"] == "synthetic_test" else None),
         "synthetic_test_file_sha256": (sha256_file(os.path.join(resolve(r["bank_dir"]), "synthetic_test.jsonl")) if r["source"] == "synthetic_test" else None),
         "prompts": {p: {"instruction_file_sha256": pi["instruction_file_sha256"], "last_turn_file_sha256": pi["last_turn_file_sha256"],
                         "template_sha256": pi["template_sha256"]} for p, pi in pinfos.items()},
         "conditions": conds, "condition_protocols": {c: protocol_of(cfg, c) for c in conds},
         "students": {c: {"adapter_path": s["adapter"],
                          "adapter_model_sha256": sha256_file(os.path.join(s["adapter"], "adapter_model.safetensors")),
                          "adapter_config_sha256": sha256_file(os.path.join(s["adapter"], "adapter_config.json"))}
                      for c, s in students.items()},
         "base_model": cfg["base_model"], "decoding": cfg["decoding"], "evaluation_config_sha256": cfg["_config_sha256"],
         "code_sha256": {f: sha256_file(os.path.join(HERE, f)) for f in
                         ("evaluate_official_circuit.py", "loader_v2.py", "metrics_v2.py", "v2_protocol.py",
                          "compare_multi_conditions.py", "compare_runs.py", "report_multi_evaluation.py", "gate_verdict.py")
                         if os.path.exists(os.path.join(HERE, f))},
         "frozen_v1_evaluator_code_sha256": {f: sha256_file(os.path.join(EVAL_DIR, f)) for f in
                                             ("interactive_environment.py", "exact_eig_diagnostics.py", "metrics.py")},
         "reused_frozen_code_sha256": {f: sha256_file(os.path.join(BUNDLE, f)) for f in
                                       ("sft_format.py", "sft_format_v2.py", "circuit_hypotheses.py", "circuit_validation.py", "bank_adapter.py")}}
    if h["official_manifest_file_sha256"] != cfg["expected_manifest_file_sha256"]:
        raise RuntimeError("STOP: official manifest hash != expected (config)")
    return h


def write_or_check_frozen(path: str, obj: dict, label: str) -> None:
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != obj:
            # 2026-11-10: name the differing keys (a code_sha256 change = evaluator edited after this output dir was created;
            # record + accept it with stage2/rebuttal/accept_evaluator_code_update.py, never by hand)
            def _diff(a, b, pre=""):
                out = []
                for k in sorted(set(a) | set(b)):
                    va, vb = a.get(k, "<missing>"), b.get(k, "<missing>")
                    if isinstance(va, dict) and isinstance(vb, dict):
                        out += _diff(va, vb, f"{pre}{k}.")
                    elif va != vb:
                        out.append(f"{pre}{k}: stored={va!s:.16} current={vb!s:.16}")
                return out
            raise RuntimeError(f"STOP: {label} at {path} differs from the current run; refusing to continue. "
                               f"Differences: {'; '.join(_diff(old, obj)) or '<non-dict difference>'}")
    else:
        write_json_atomic(path, obj)


def protocol_record(cfg: dict) -> dict:
    used = {protocol_of(cfg, c) for c in conditions_of(cfg)}
    extra = {"v1": "the frozen Stage-2 behaviour (this PROTOCOL)"}
    if "v2" in used:
        extra["v2"] = protocol_doc()
    return dict(PROTOCOL, schema_version=SCHEMA_VERSION_V2, rows=rows_spec(cfg), protocols=extra)


# ---------------------------------------------------------------------------
def run_episode(model, tok, stop_ids, cfg, prompts, ep, condition) -> dict:
    t0 = time.time()
    protocol = protocol_of(cfg, condition)
    v2 = protocol == "v2"
    bud = budgets_of(cfg, condition)
    inv = [int(x) for x in ep["inventory"]]
    components = {"AND": inv[0], "OR": inv[1], "NOT": inv[2]}
    env = CircuitEnvironment(ep["theta_star"])
    _, pred = hypothesis_space(inv)
    tracker = EIGTracker(pred)
    predf = pred.astype(np.float64)
    asked = {}
    history: List[tuple] = []
    turns = []
    for t in range(1, QUERY_BUDGET + 1):
        msgs = build_query_messages(prompts, components, history)
        g = generate_greedy(model, tok, msgs, bud["query_max_new_tokens"], stop_ids)
        exact_marg = tracker.bayes.w @ predf if v2 else None            # exact posterior marginals BEFORE this query
        cls = classify_query_v2(g["text"], asked, exact_marg) if v2 else classify_query(g["text"], asked)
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
                      "prompt_tokens": g["prompt_tokens"], "new_tokens": g["new_tokens"], "truncated": g["truncated"],
                      **({k: cls[k] for k in ("belief_ok", "belief_present", "belief_values", "belief_mae_exact")} if v2 else {})})
    msgs = build_final_messages(prompts, components, history)
    g = generate_greedy(model, tok, msgs, bud["final_max_new_tokens"], stop_ids)
    exact_marg = tracker.bayes.w @ predf if v2 else None
    fin = score_final_v2(g["text"], ep["theta_star"], exact_marg) if v2 else score_final(g["text"], ep["theta_star"])
    rec = {"schema_version": SCHEMA_VERSION, "eval_schema": SCHEMA_VERSION_V2, "model_condition": condition, "protocol": protocol,
           "rows_source": rows_spec(cfg)["source"],
           "official_row_idx": int(ep["row_idx"]), "official_key": ep["key"], "inventory": inv,
           "query_budget": QUERY_BUDGET, "turns": turns,
           "raw_final_output": g["text"], "final_prompt_tokens": g["prompt_tokens"],
           "final_new_tokens": g["new_tokens"], "final_truncated": g["truncated"],
           "parsed_final_guess": fin["parsed_final_guess"], "final_parse_success": fin["final_parse_success"],
           "lenient_guess_found": fin["lenient_guess_found"],
           **({k: fin[k] for k in ("final_belief_ok", "final_belief_present", "final_belief_values", "final_belief_mae_exact",
                                    "guess_consistent_with_belief", "guess_belief_n_disagree", "guess_belief_n_undetermined")} if v2 else {}),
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
            pass
    return done


def smoke_checks(records: List[dict], condition: str, model, tok, tok_train_fp, tok_fp, pinfo, cfg) -> dict:
    from sft_format import action_to_query_text, parse_guess, parse_query
    protocol = protocol_of(cfg, condition)
    chk = {}
    chk["model_loaded"] = model is not None
    chk["adapter_presence_matches_condition"] = has_adapter(model) == (adapter_path(cfg, condition) is not None)
    chk["same_tokenizer_as_training"] = (tok_fp["vocab_sha256"] == tok_train_fp["vocab_sha256"]
                                         and tok_fp["chat_template_sha256"] == tok_train_fp["chat_template_sha256"])
    chk["same_prompt_hash"] = pinfo["template_sha256"] == cfg["expected_prompt_template_sha256"][protocol]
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
    chk["eig_diagnostics_present"] = all(all(k in t for k in ("exact_selected_eig", "exact_max_eig", "eig_regret", "eig_optimal"))
                                         for r in records for t in r["turns"])
    chk["protocol"] = protocol
    if protocol == "v2":
        chk["belief_fields_present"] = all("belief_ok" in t for r in records for t in r["turns"]) and all("final_belief_ok" in r for r in records)
        chk["any_belief_parsed"] = any(t.get("belief_ok") for r in records for t in r["turns"])
    chk["n_records"] = len(records)
    chk["any_well_formed_query"] = any(t["valid"] for r in records for t in r["turns"])
    chk["any_well_formed_final"] = any(r["final_parse_success"] for r in records)
    hard = [k for k in chk if k not in ("n_records", "any_well_formed_query", "any_well_formed_final", "protocol", "any_belief_parsed")]
    chk["status"] = "PASS" if all(bool(chk[k]) for k in hard) else "FAIL"
    return chk


def write_trajectories_and_metrics(cond_dir: str, condition: str, episodes: List[dict], cfg: dict, run_meta: dict, t0: float) -> dict:
    done = load_completed(cond_dir, condition)
    n_expected = int(cfg["expected_rows"])
    missing = [e["row_idx"] for e in episodes if e["row_idx"] not in done]
    if missing:
        raise RuntimeError(f"STOP: {len(missing)} rows not completed for {condition} (first {missing[:5]}); run the shards first")
    records = [done[e["row_idx"]] for e in episodes]
    if len(records) != n_expected:
        raise RuntimeError(f"STOP: {len(records)} completed rows != {n_expected}")
    traj = os.path.join(cond_dir, "trajectories.jsonl")
    tmp = traj + ".tmp"
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, traj)
    m = per_inventory(records)
    m["bootstrap"] = {"success_at_18": bootstrap_ci([float(r["success_at_18"]) for r in records], cfg["bootstrap"]["samples"], cfg["bootstrap"]["seed"]),
                      "bit_accuracy_at_18": bootstrap_ci([float(r["bit_accuracy_at_18"]) for r in records], cfg["bootstrap"]["samples"], cfg["bootstrap"]["seed"])
                      } if cfg["bootstrap"]["enabled"] else None
    m["condition"] = condition
    m["run_meta"] = run_meta
    m["wall_time_s_this_process"] = time.time() - t0
    m["mean_episode_wall_time_s"] = float(np.mean([r["wall_time_s"] for r in records]))
    write_json_atomic(os.path.join(cond_dir, "metrics.json"), m)
    o = m["overall"]
    log(f"DONE {condition}: Success@18={o['success_at_18']:.3f} BitAcc={o['bit_accuracy_at_18']:.3f} "
        f"final_parse={o['final_parse_success_rate']:.3f} valid={o['valid_query_rate']:.3f} "
        f"EIG-opt={o['eig_optimal_rate']:.3f} regret={o['mean_eig_regret']:.3f}"
        + (f" belief_ok={o.get('belief_ok_rate_queries', float('nan')):.3f} mae={o.get('mean_final_belief_mae', float('nan')):.3f}"
           f" consistent={o.get('guess_consistent_with_belief_rate', float('nan')):.3f}" if "belief_ok_rate_queries" in o else ""))
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--mode", default="full", choices=["smoke", "full", "finalize"])
    ap.add_argument("--shard", default=None, help="k/n: this process runs the selected rows at positions i %% n == k (full mode only)")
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
    if args.mode in ("full", "finalize") and os.path.exists(os.path.join(cond_dir, "metrics.json")):
        raise RuntimeError(f"STOP: condition '{args.condition}' already completed in {cond_dir}; immutable")
    os.makedirs(cond_dir, exist_ok=True)
    os.makedirs(os.path.join(root, "logs"), exist_ok=True)

    pinfos = prompt_infos(cfg)
    protocol = protocol_of(cfg, args.condition)
    prompts = pinfos[protocol]["prompts"]
    hashes = frozen_input_hashes(cfg, pinfos)
    if args.mode in ("full", "finalize"):
        write_or_check_frozen(os.path.join(root, "frozen_input_hashes.json"), hashes, "frozen_input_hashes")
        write_or_check_frozen(os.path.join(root, "evaluation_protocol.json"), protocol_record(cfg), "evaluation_protocol")
        cfg_copy = os.path.join(root, "evaluation_config.yaml")
        if not os.path.exists(cfg_copy):
            with open(cfg["_config_path"]) as fi, open(cfg_copy, "w") as fo:
                fo.write(fi.read())
        elif sha256_file(cfg_copy) != cfg["_config_sha256"]:
            raise RuntimeError("STOP: evaluation_config.yaml in the output dir differs from --config")

    episodes = load_episodes(cfg)
    n_rows = cfg["smoke"]["rows_per_condition"] if args.mode == "smoke" else int(cfg["expected_rows"])
    if args.limit is not None:
        n_rows = min(n_rows, args.limit)
    episodes = episodes[:n_rows]
    t0 = time.time()

    if args.mode == "finalize":
        rm_path = os.path.join(cond_dir, "run_meta.json")
        if not os.path.exists(rm_path):
            raise RuntimeError("STOP: run_meta.json missing (no full run happened for this condition)")
        with open(rm_path) as f:
            run_meta = json.load(f)
        write_trajectories_and_metrics(cond_dir, args.condition, episodes, cfg, run_meta, t0)
        return 0

    import torch
    torch.manual_seed(int(cfg["decoding"]["seed"]))
    tok = load_tokenizer(cfg)
    tok_fp = tokenizer_fingerprint(tok)
    from transformers import AutoTokenizer
    _first_student = next(c for c in conditions_of(cfg) if c != "base")
    _tok_dir = (student_info(cfg, args.condition) or student_info(cfg, _first_student))["training_tokenizer"]
    tok_train_fp = tokenizer_fingerprint(AutoTokenizer.from_pretrained(_tok_dir))
    if tok_fp["vocab_sha256"] != tok_train_fp["vocab_sha256"] or tok_fp["chat_template_sha256"] != tok_train_fp["chat_template_sha256"] \
            or tok_fp["pad_token_id"] != tok_train_fp["pad_token_id"] or tok_fp["eos_token_id"] != tok_train_fp["eos_token_id"]:
        raise RuntimeError(f"STOP: evaluation tokenizer != saved training tokenizer ({_tok_dir}): eval {tok_fp} vs training {tok_train_fp}")  # 2026-11-10: enforced in every mode
    log(f"loading {args.condition} ({protocol}) on {args.device} ...")
    model = load_model(cfg, args.condition, args.device)
    stop_ids = stop_token_ids(model, tok)
    log(f"loaded; adapter={has_adapter(model)} stop_ids={stop_ids} pad={tok.pad_token_id} dtype={next(model.parameters()).dtype}")
    run_meta = {"condition": args.condition, "mode": args.mode, "device": args.device, "rows": rows_spec(cfg),
                "expected_rows": int(cfg["expected_rows"]), "protocol": protocol, "budgets": budgets_of(cfg, args.condition),
                "prompt_dir": prompt_dir_of(cfg, protocol), "adapter_attached": has_adapter(model), "stop_token_ids": stop_ids,
                "tokenizer": tok_fp, "training_tokenizer": tok_train_fp, "decoding": cfg["decoding"],
                "environment": environment_versions(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rm_path = os.path.join(cond_dir, "run_meta.json")
    if args.mode == "smoke" or not os.path.exists(rm_path):
        write_json_atomic(rm_path, run_meta)

    done = load_completed(cond_dir, args.condition)
    if args.shard:        # 2026-11-10: shard by POSITION in the selected list (with rows.stride 3, row_idx % 6 hits only 2 of 6 shards)
        k, n = (int(x) for x in args.shard.split("/"))
        episodes_mine = [e for i, e in enumerate(episodes) if i % n == k]
    else:
        episodes_mine = episodes
    todo = [e for e in episodes_mine if e["row_idx"] not in done]
    log(f"{args.mode}{' shard ' + args.shard if args.shard else ''}: {len(episodes)} rows, {len(done)} already complete, {len(todo)} to run")
    for k, ep in enumerate(todo, 1):
        rec = run_episode(model, tok, stop_ids, cfg, prompts, ep, args.condition)
        write_json_atomic(episode_path(cond_dir, ep["row_idx"]), rec)
        done[ep["row_idx"]] = rec
        if k % 10 == 0 or k == len(todo) or args.mode == "smoke":
            rate = (time.time() - t0) / k
            n_ok = sum(bool(r["success_at_18"]) for r in done.values())
            log(f"  row {ep['row_idx']} done ({k}/{len(todo)}, {rate:.1f}s/episode, ~{rate * (len(todo) - k) / 60:.1f} min left) "
                f"| success so far {n_ok}/{len(done)} | last: valid={sum(t['valid'] for t in rec['turns'])}/18 final_ok={rec['final_parse_success']}")

    if args.mode == "smoke":
        records = [done[e["row_idx"]] for e in episodes]
        traj = os.path.join(cond_dir, "trajectories.jsonl")
        with open(traj + ".tmp", "w") as f:
            for r in records:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        os.replace(traj + ".tmp", traj)
        chk = smoke_checks(records, args.condition, model, tok, tok_train_fp, tok_fp, pinfos[protocol], cfg)
        chk["wall_time_s"] = time.time() - t0
        chk["seconds_per_episode"] = (time.time() - t0) / max(1, len(todo))
        write_json_atomic(os.path.join(cond_dir, "smoke_report.json"), chk)
        log(f"SMOKE {chk['status']}: " + json.dumps({k: v for k, v in chk.items() if k != 'status'}))
        return 0 if chk["status"] == "PASS" else 1

    if args.shard:
        log(f"shard {args.shard} complete ({len(done)} rows on disk); run --mode finalize after all shards")
        return 0
    write_trajectories_and_metrics(cond_dir, args.condition, episodes, cfg, run_meta, t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
