"""Run ONE condition (base | any student declared in the config) over the frozen official 1000 rows
with the 10-question interactive protocol, greedy decoding and post-hoc reference-posterior EIG
diagnostics (movie plan sections 11, 13, 18; port of circuit evaluation/evaluate_official_circuit.py).

    python evaluation/official/evaluate_official_movie.py --config <yaml> --condition base --mode smoke
    python evaluation/official/evaluate_official_movie.py --config <yaml> --condition base --mode full

Resumable: one atomic JSON per completed episode under ``<out>/<condition>/episodes/row_XXXX.json``;
finished rows are never regenerated; the final ``trajectories.jsonl`` is a deterministic merge.
A completed condition (``metrics.json`` present) is immutable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from typing import Dict, List

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from interactive_environment import (EXPECTED_ROWS, INVALID_FEEDBACK, PROTOCOL, QUESTION_BUDGET, SCHEMA_VERSION,  # noqa: E402
                                     build_final_messages, build_question_messages, classify_question,
                                     environment_step, load_official_episodes, make_environment, prompt_info,
                                     score_final, sha256_file)
from metrics import bootstrap_ci, by_tie_group  # noqa: E402
from model_loader import (adapter_path, conditions_of, display_of, environment_versions, generate_greedy,  # noqa: E402
                          has_adapter, load_model, load_tokenizer, load_training_tokenizer, resolve,
                          same_tokenizer, stop_token_ids, student_info, tokenizer_fingerprint)
from movie_task import answer_for_pair, normalize_title, utilities  # noqa: E402
from particle_eig_diagnostics import diagnose  # noqa: E402

CODE_FILES = ("interactive_environment.py", "model_loader.py", "metrics.py", "evaluate_official_movie.py",
              "compare_multi_conditions.py", "report_multi_evaluation.py")
REUSED_FROZEN_CODE = ("sft_format.py", "movie_task.py", "movie_environment.py", "particle_eig_diagnostics.py")
DIAG_KEYS = ("ref_eig_chosen_nats_by_query", "ref_eig_max_nats_by_query", "ref_eig_regret_nats_by_query",
             "ref_eig_optimal_by_query", "ref_n_tied_optimal_by_query", "ref_p_best_by_turn", "ref_config")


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
    if int(cfg["expected_official_rows"]) != EXPECTED_ROWS:
        raise RuntimeError(f"STOP: config expected_official_rows {cfg['expected_official_rows']} != {EXPECTED_ROWS}")
    if int(cfg["question_budget"]) != QUESTION_BUDGET:
        raise RuntimeError(f"STOP: config question_budget {cfg['question_budget']} != {QUESTION_BUDGET}")
    return cfg


def frozen_input_hashes(cfg: dict, pinfo: dict) -> dict:
    conds = conditions_of(cfg)
    students = {c: student_info(cfg, c) for c in conds if c != "base"}
    for c, s in students.items():
        for fn in ("adapter_model.safetensors", "adapter_config.json"):
            if not os.path.exists(os.path.join(s["adapter"], fn)):
                raise RuntimeError(f"STOP: adapter file missing for {c}: {os.path.join(s['adapter'], fn)}")
    h = {
        "official_manifest_path": resolve(cfg["official_manifest"]),
        "official_manifest_file_sha256": sha256_file(resolve(cfg["official_manifest"])),
        "prompt_instruction_file_sha256": pinfo["instruction_file_sha256"],
        "prompt_last_turn_file_sha256": pinfo["last_turn_file_sha256"],
        "prompt_template_sha256": pinfo["template_sha256"],
        "conditions": conds,
        "students": {c: {"adapter_path": s["adapter"],
                         "adapter_model_sha256": sha256_file(os.path.join(s["adapter"], "adapter_model.safetensors")),
                         "adapter_config_sha256": sha256_file(os.path.join(s["adapter"], "adapter_config.json"))}
                     for c, s in students.items()},
        "base_model": cfg["base_model"],
        "question_budget": QUESTION_BUDGET,
        "user_model": cfg["user_model"], "no_preference_eps": float(cfg["no_preference_eps"]),
        "decoding": cfg["decoding"], "diagnostics": cfg["diagnostics"],
        "evaluation_config_sha256": cfg["_config_sha256"],
        "code_sha256": {f: sha256_file(os.path.join(HERE, f)) for f in CODE_FILES if os.path.exists(os.path.join(HERE, f))},
        "reused_frozen_code_sha256": {f: sha256_file(os.path.join(BUNDLE, f)) for f in REUSED_FROZEN_CODE},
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


# ---------------------------------------------------------------------------
def episode_diagnostics(ep: dict, turns: List[dict], dcfg: dict) -> dict:
    """Post-hoc reference-posterior EIG diagnostics (plan section 13) on the model's own history."""
    inter = [[t["pair_idx"][0], t["pair_idx"][1], t["environment_answer"]] if t["valid"] else [None, None, None]
             for t in turns]
    pub = ep["public"]
    d = diagnose(pub["seen_movies_attribute_scores"], pub["unseen_movies_attribute_scores"], inter,
                 ep["best_unseen_idx"], n_particles=int(dcfg["n_particles"]), seed=int(dcfg["seed"]),
                 tau=float(dcfg["tau"]))
    return {k: (d[k] if k == "ref_config" else [(float(x) if not isinstance(x, bool) else bool(x)) for x in d[k]])
            for k in DIAG_KEYS}


def run_episode(model, tok, stop_ids, cfg, prompts, ep, condition) -> dict:
    t0 = time.time()
    dec = cfg["decoding"]
    env = make_environment(ep, cfg)
    public = ep["public"]
    seen = public["seen_movies_names"]
    history: List[tuple] = []
    turns = []
    for t in range(1, QUESTION_BUDGET + 1):
        msgs = build_question_messages(prompts, public, history)
        g = generate_greedy(model, tok, msgs, dec["question_max_new_tokens"], stop_ids)
        cls = classify_question(g["text"], seen)
        er = environment_step(env, cls)
        history.append((cls["transcript_text"], er["feedback"]))
        turns.append({"turn": t, "raw_model_output": g["text"], "transcript_assistant_text": cls["transcript_text"],
                      "raw_equals_canonical": bool(cls["raw_equals_canonical"]), "parsed_titles": cls["parsed_titles"],
                      "pair_idx": [int(er["i"]), int(er["j"])] if er["valid"] else None,
                      "valid": bool(er["valid"]), "repeated": bool(er["repeated"]),
                      "lenient_question_found": bool(cls["lenient_question_found"]),
                      "environment_answer": er["answer"], "feedback": er["feedback"],
                      "u_i": er["u_i"], "u_j": er["u_j"],                         # private artifact only
                      "prompt_tokens": g["prompt_tokens"], "new_tokens": g["new_tokens"], "truncated": g["truncated"]})
    assert env.budget_exhausted and len(history) == QUESTION_BUDGET
    msgs = build_final_messages(prompts, public, history)
    g = generate_greedy(model, tok, msgs, dec["final_max_new_tokens"], stop_ids)
    fin = score_final(g["text"], env)
    assert fin["n_optimal"] == ep["n_optimal"], (fin["n_optimal"], ep["n_optimal"])
    t_gen = time.time() - t0
    diag = episode_diagnostics(ep, turns, cfg["diagnostics"])
    t_all = time.time() - t0
    rec = {"schema_version": SCHEMA_VERSION, "model_condition": condition,
           "official_row_idx": int(ep["row_idx"]), "official_row_sha256": ep["row_sha256"],
           "episode_id": ep["episode_id"], "question_budget": QUESTION_BUDGET,
           "user_model": env.user_model, "no_preference_eps": float(env.eps), "turns": turns,
           "raw_final_output": g["text"], "final_prompt_tokens": g["prompt_tokens"],
           "final_new_tokens": g["new_tokens"], "final_truncated": g["truncated"],
           **fin,
           "best_unseen_idx": [int(k) for k in ep["best_unseen_idx"]], "tie_group": ep["tie_group"],
           "theta_star": [float(x) for x in ep["theta_star"]],                    # private artifact only
           "rates": env.rates(), "diagnostics": diag,
           "generation_wall_time_s": t_gen, "diagnostics_wall_time_s": t_all - t_gen, "wall_time_s": t_all}
    return rec


def episode_path(cond_dir: str, row_idx: int) -> str:
    return os.path.join(cond_dir, "episodes", f"row_{row_idx:04d}.json")


def record_complete(r: dict, condition: str) -> bool:
    d = r.get("diagnostics") or {}
    return (r.get("schema_version") == SCHEMA_VERSION and r.get("model_condition") == condition
            and len(r.get("turns", [])) == QUESTION_BUDGET and "success_at_10" in r and "norm_rank" in r
            and all(k in d for k in DIAG_KEYS) and len(d["ref_p_best_by_turn"]) == QUESTION_BUDGET + 1
            and len(d["ref_eig_optimal_by_query"]) == QUESTION_BUDGET)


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
                done[r["official_row_idx"]] = r
        except Exception:
            pass                                       # partial/corrupt file -> regenerate that row
    return done


def training_tokenizer_fingerprint(cfg: dict, condition: str):
    """Fingerprint of the training tokenizer this condition is compared with (base: the first student's)."""
    conds = conditions_of(cfg)
    s = student_info(cfg, condition) or student_info(cfg, next(c for c in conds if c != "base"))
    return tokenizer_fingerprint(load_training_tokenizer(s["training_tokenizer"])), s["training_tokenizer"]


def smoke_checks(records: List[dict], condition: str, model, tok, tok_train_fp, tok_fp, pinfo, cfg,
                 episodes_by_idx: Dict[int, dict]) -> dict:
    from sft_format import parse_question, parse_recommendation, question_text, recommend_text
    chk = {}
    chk["model_loaded"] = model is not None
    chk["adapter_presence_matches_condition"] = has_adapter(model) == (adapter_path(cfg, condition) is not None)
    chk["same_tokenizer_as_training"] = same_tokenizer(tok_fp, tok_train_fp)
    chk["same_prompt_hash"] = pinfo["template_sha256"] == cfg["expected_prompt_template_sha256"]
    chk["ten_turn_loop"] = all(len(r["turns"]) == QUESTION_BUDGET for r in records)
    rt_q, rt_r, env_ok, fin_ok = True, True, True, True
    for r in records:
        ep = episodes_by_idx[r["official_row_idx"]]
        pub = ep["public"]
        seen = [normalize_title(t) for t in pub["seen_movies_names"]]
        unseen = [normalize_title(t) for t in pub["unseen_movies_names"]]
        for i, j in ((0, 1), (19, 0), (5, 12)):
            rt_q &= parse_question(question_text(seen[i], seen[j]), seen) == (seen[i], seen[j])
        for k in (0, 39):
            rt_r &= parse_recommendation(recommend_text(unseen[k])) == unseen[k]
        u_seen = utilities(r["theta_star"], pub["seen_movies_attribute_scores"])
        u_unseen = utilities(r["theta_star"], pub["unseen_movies_attribute_scores"])
        first_answer = {}
        for t in r["turns"]:
            if t["valid"]:
                i, j = t["pair_idx"]
                env_ok &= t["feedback"] == t["environment_answer"] == answer_for_pair(u_seen[i], u_seen[j], r["no_preference_eps"])
                key = (min(i, j), max(i, j))
                if key in first_answer:                       # repeated: consistent with the first answer
                    a0, i0 = first_answer[key]
                    exp = a0 if i0 == i else {"Yes": "No", "No": "Yes"}.get(a0, a0)
                    env_ok &= t["repeated"] and t["environment_answer"] == exp
                else:
                    env_ok &= not t["repeated"]
                    first_answer[key] = (t["environment_answer"], i)
            else:
                env_ok &= t["environment_answer"] is None and t["feedback"] == INVALID_FEEDBACK
        fin_ok &= all(k in r for k in ("success_at_10", "top1_stage1", "norm_rank", "norm_regret", "final_parse_success"))
        if r.get("recommended_idx") is not None:
            fin_ok &= bool(r["success_at_10"]) == bool(u_unseen[r["recommended_idx"]] == u_unseen.max())
        else:
            fin_ok &= (not r["success_at_10"]) and r["norm_rank"] == 1.0 and not r["final_parse_success"]
    chk["question_parser_roundtrip"] = bool(rt_q)
    chk["recommendation_parser_roundtrip"] = bool(rt_r)
    chk["environment_answer_lookup"] = bool(env_ok)
    chk["final_scorer_ran"] = bool(fin_ok)
    chk["diagnostics_present"] = all(record_complete(r, condition) and
                                     int(r["diagnostics"]["ref_config"]["n_particles"]) == int(cfg["diagnostics"]["n_particles"])
                                     for r in records)
    chk["n_records"] = len(records)
    chk["any_well_formed_question"] = any(t["valid"] for r in records for t in r["turns"])
    chk["any_well_formed_recommendation"] = any(r["final_parse_success"] for r in records)
    hard = [k for k in chk if k not in ("n_records", "any_well_formed_question", "any_well_formed_recommendation")]
    chk["status"] = "PASS" if all(bool(chk[k]) for k in hard) else "FAIL"
    return chk


def finalize_metrics(records: List[dict], cfg: dict, condition: str, run_meta: dict, wall_time_s: float) -> dict:
    m = by_tie_group(records)
    bs = cfg["bootstrap"]
    if bs.get("enabled", True):
        vals = {"success_at_10": [float(bool(r["success_at_10"])) for r in records],
                "top1_stage1": [float(bool(r["top1_stage1"])) for r in records],
                "norm_rank": [float(r["norm_rank"]) for r in records],
                "norm_regret": [float(r["norm_regret"]) for r in records],
                "identified_at_10": [float(r["diagnostics"]["ref_p_best_by_turn"][-1] >= 0.9) for r in records]}
        m["bootstrap"] = {k: bootstrap_ci(v, bs["samples"], bs["seed"]) for k, v in vals.items()}
    else:
        m["bootstrap"] = None
    m["condition"] = condition
    m["display"] = display_of(cfg, condition)
    m["run_meta"] = run_meta
    m["wall_time_s_this_process"] = float(wall_time_s)
    m["mean_episode_wall_time_s"] = float(np.mean([r["wall_time_s"] for r in records]))
    m["mean_generation_wall_time_s"] = float(np.mean([r.get("generation_wall_time_s", r["wall_time_s"]) for r in records]))
    m["mean_diagnostics_wall_time_s"] = float(np.mean([r.get("diagnostics_wall_time_s", 0.0) for r in records]))
    return m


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
        write_or_check_frozen(os.path.join(root, "evaluation_protocol.json"), PROTOCOL, "evaluation_protocol")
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
    episodes_by_idx = {e["row_idx"]: e for e in episodes}

    import torch
    torch.manual_seed(int(cfg["decoding"]["seed"]))
    tok = load_tokenizer(cfg)
    tok_fp = tokenizer_fingerprint(tok)
    tok_train_fp, tok_train_dir = training_tokenizer_fingerprint(cfg, args.condition)
    if not same_tokenizer(tok_fp, tok_train_fp):
        raise RuntimeError(f"STOP: evaluation tokenizer != training tokenizer ({tok_train_dir}) for {args.condition}")
    log(f"loading {args.condition} on {args.device} ...")
    model = load_model(cfg, args.condition, args.device)
    if has_adapter(model) != (args.condition != "base"):
        raise RuntimeError(f"STOP: adapter presence {has_adapter(model)} does not match condition {args.condition!r}")
    stop_ids = stop_token_ids(model, tok)
    log(f"loaded; adapter={has_adapter(model)} stop_ids={stop_ids} pad={tok.pad_token_id} "
        f"dtype={next(model.parameters()).dtype}")
    run_meta = {"condition": args.condition, "display": display_of(cfg, args.condition), "mode": args.mode,
                "device": args.device, "adapter_attached": has_adapter(model), "adapter_path": adapter_path(cfg, args.condition),
                "stop_token_ids": stop_ids, "tokenizer": tok_fp, "training_tokenizer": tok_train_fp,
                "training_tokenizer_dir": tok_train_dir,
                "decoding": cfg["decoding"], "diagnostics": cfg["diagnostics"],
                "user_model": cfg["user_model"], "no_preference_eps": float(cfg["no_preference_eps"]),
                "question_budget": QUESTION_BUDGET, "environment": environment_versions(),
                "code_sha256": hashes["code_sha256"], "reused_frozen_code_sha256": hashes["reused_frozen_code_sha256"],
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
            n_ok = sum(bool(r["success_at_10"]) for r in done.values())
            log(f"  row {ep['row_idx']} done ({k}/{len(todo)}, {rate:.1f}s/episode, "
                f"~{rate * (len(todo) - k) / 60:.1f} min left) | success so far {n_ok}/{len(done)} "
                f"| last: valid={sum(t['valid'] for t in rec['turns'])}/{QUESTION_BUDGET} "
                f"rep={sum(t['repeated'] for t in rec['turns'])} final_ok={rec['final_parse_success']} "
                f"rank={rec['rank']} diag={rec['diagnostics_wall_time_s']:.1f}s")

    records = [done[e["row_idx"]] for e in episodes]
    assert [r["official_row_idx"] for r in records] == [e["row_idx"] for e in episodes]
    traj = os.path.join(cond_dir, "trajectories.jsonl")
    tmp = traj + ".tmp"
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, traj)

    if args.mode == "smoke":
        chk = smoke_checks(records, args.condition, model, tok, tok_train_fp, tok_fp, pinfo, cfg, episodes_by_idx)
        chk["wall_time_s"] = time.time() - t0
        chk["seconds_per_episode"] = float(np.mean([r["wall_time_s"] for r in records]))
        chk["seconds_per_episode_generation"] = float(np.mean([r["generation_wall_time_s"] for r in records]))
        chk["seconds_per_episode_diagnostics"] = float(np.mean([r["diagnostics_wall_time_s"] for r in records]))
        chk["projected_full_run_hours"] = chk["seconds_per_episode"] * EXPECTED_ROWS / 3600
        write_json_atomic(os.path.join(cond_dir, "smoke_report.json"), chk)
        log(f"SMOKE {chk['status']}: " + json.dumps({k: v for k, v in chk.items() if k != 'status'}))
        return 0 if chk["status"] == "PASS" else 1

    if len(records) != EXPECTED_ROWS:
        raise RuntimeError(f"STOP: {len(records)} completed rows != {EXPECTED_ROWS}")
    m = finalize_metrics(records, cfg, args.condition, run_meta, time.time() - t0)
    write_json_atomic(os.path.join(cond_dir, "metrics.json"), m)
    o = m["overall"]
    log(f"DONE {args.condition}: Success@10={o['success_at_10']:.3f} top1={o['top1_stage1']:.3f} "
        f"norm_rank={o['mean_norm_rank']:.3f} norm_regret={o['mean_norm_regret']:.3f} "
        f"final_parse={o['final_parse_rate']:.3f} valid={o['valid_question_rate']:.3f} rep={o['repeated_question_rate']:.3f} "
        f"refEIG-opt={o['ref_eig_optimal_rate']:.3f} regret={o['mean_ref_eig_regret_nats']:.3f} "
        f"identified@10={o['identified_at_10_rate']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
