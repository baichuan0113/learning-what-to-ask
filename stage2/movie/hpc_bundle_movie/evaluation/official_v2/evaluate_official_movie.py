"""v2 evaluator: run ONE condition over the configured rows (official manifest or a frozen bank split such as
synthetic_test) with the 10-question interactive protocol, greedy decoding, the frozen reference-posterior EIG
diagnostics and -- for v2-protocol conditions -- belief-tracking diagnostics.  Each condition carries its protocol
("v1" action-only with prompts/ and budgets 48/32; "v2" belief scratchpad with prompts_v2/ and budgets 96/640).
Copied from evaluation/official/evaluate_official_movie.py (frozen); rows, user, scorer and diagnostics are identical.

    python evaluation/official_v2/evaluate_official_movie.py --config <yaml> --condition base_v2 --mode smoke
    python evaluation/official_v2/evaluate_official_movie.py --config <yaml> --condition base_v2 --mode full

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
from typing import Dict, List, Optional

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from interactive_environment import (EXPECTED_OFFICIAL_ROWS, INVALID_FEEDBACK, PROTOCOL, QUESTION_BUDGET,  # noqa: E402
                                     SCHEMA_VERSION, belief_errors, build_final_messages, build_question_messages,
                                     classify_question, environment_step, load_episodes, make_environment, prompt_info,
                                     reference_belief_by_turn, score_final, sha256_file)
from metrics import bootstrap_ci, by_tie_group  # noqa: E402
from model_loader import (adapter_path, budgets_of, conditions_of, display_of, environment_versions,  # noqa: E402
                          generate_greedy, has_adapter, is_base, load_model, load_tokenizer, load_training_tokenizer,
                          prompt_dir_of, protocol_of, resolve, same_tokenizer, stop_token_ids, student_info,
                          tokenizer_fingerprint)
from movie_task import answer_for_pair, normalize_title, utilities  # noqa: E402
from particle_eig_diagnostics import ReferencePosterior, diagnose  # noqa: E402
from s3_protocol import classify_question_s3, protocol_doc, score_final_movie_s3  # noqa: E402  (Stage-3 s3 protocol; v1/v2 paths untouched)
from c_protocol import classify_question_c, protocol_doc as protocol_doc_c, score_final_movie_c  # noqa: E402  (Stage-3 Track C canonical envelope)

CODE_FILES = ("interactive_environment.py", "model_loader.py", "metrics.py", "evaluate_official_movie.py",
              "compare_multi_conditions.py", "report_multi_evaluation.py", "gate_verdict.py", "s3_protocol.py", "c_protocol.py")
REUSED_FROZEN_CODE = ("sft_format.py", "sft_format_v2.py", "movie_task.py", "movie_environment.py", "particle_eig_diagnostics.py")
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
    rows = cfg["rows"]
    n_exp = int(cfg["expected_rows"])
    if rows["source"] == "official" and not (0 < n_exp <= EXPECTED_OFFICIAL_ROWS):
        raise RuntimeError(f"STOP: official rows require 1..{EXPECTED_OFFICIAL_ROWS} expected rows, got {n_exp}")
    if rows["source"] == "official" and n_exp != EXPECTED_OFFICIAL_ROWS and int(rows.get("limit") or 0) != n_exp:
        raise RuntimeError("STOP: an official subset (Stage 3: the first N official rows) must declare rows.limit == expected_rows")
    if rows.get("limit") is not None and int(rows["limit"]) != n_exp:
        raise RuntimeError(f"STOP: rows.limit {rows['limit']} != expected_rows {n_exp}")
    if int(cfg["question_budget"]) != QUESTION_BUDGET:
        raise RuntimeError(f"STOP: config question_budget {cfg['question_budget']} != {QUESTION_BUDGET}")
    conditions_of(cfg)
    return cfg


def prompt_infos(cfg: dict) -> Dict[str, dict]:
    """{protocol: prompt_info} for every protocol used by a condition; hashes must equal the pinned ones."""
    out = {}
    for c in conditions_of(cfg):
        p = protocol_of(cfg, c)
        if p not in out:
            out[p] = prompt_info(prompt_dir_of(cfg, c))
            want = cfg["expected_prompt_template_sha256"][p]
            if out[p]["template_sha256"] != want:
                raise RuntimeError(f"STOP: prompt template hash for protocol {p} != expected (config)")
    return out


def frozen_input_hashes(cfg: dict, pinfos: Dict[str, dict]) -> dict:
    conds = conditions_of(cfg)
    students = {c: student_info(cfg, c) for c in conds if not is_base(cfg, c)}
    for c, s in students.items():
        for fn in ("adapter_model.safetensors", "adapter_config.json"):
            if not os.path.exists(os.path.join(s["adapter"], fn)):
                raise RuntimeError(f"STOP: adapter file missing for {c}: {os.path.join(s['adapter'], fn)}")
    h = {
        "official_manifest_path": resolve(cfg["official_manifest"]),
        "official_manifest_file_sha256": sha256_file(resolve(cfg["official_manifest"])),
        "rows": dict(cfg["rows"]), "expected_rows": int(cfg["expected_rows"]),
        "prompts": {p: {"instruction_file_sha256": pi["instruction_file_sha256"], "last_turn_file_sha256": pi["last_turn_file_sha256"],
                        "template_sha256": pi["template_sha256"]} for p, pi in pinfos.items()},
        "prompt_template_sha256": {p: pi["template_sha256"] for p, pi in pinfos.items()},
        "condition_protocols": {c: protocol_of(cfg, c) for c in conds},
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
    for p, hh in h["prompt_template_sha256"].items():
        if hh != cfg["expected_prompt_template_sha256"][p]:
            raise RuntimeError(f"STOP: prompt template hash ({p}) != expected (config)")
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
    """The frozen PROTOCOL; plus the s3 entry when a condition runs under s3 (v1/v2-only configs write PROTOCOL unchanged)."""
    used = {protocol_of(cfg, c) for c in conditions_of(cfg)}
    if used & {"s3", "c"}:
        p = dict(PROTOCOL)
        extra = {}
        if "s3" in used:
            extra["s3"] = protocol_doc("movie")
        if "c" in used:
            extra["c"] = protocol_doc_c("movie")
        p["protocols"] = dict(PROTOCOL["protocols"], **extra)
        return p
    return PROTOCOL


# ---------------------------------------------------------------------------
def episode_diagnostics(ep: dict, turns: List[dict], dcfg: dict, protocol: str = "v1",
                        beliefs: Optional[List[Optional[List[float]]]] = None) -> dict:
    """Post-hoc reference-posterior EIG diagnostics (plan section 13) on the model's own history; for v2 additionally
    the reference posterior mean per turn and the written belief's distance to it / to the truth."""
    inter = [[t["pair_idx"][0], t["pair_idx"][1], t["environment_answer"]] if t["valid"] else [None, None, None]
             for t in turns]
    pub = ep["public"]
    ref = ReferencePosterior(pub["seen_movies_attribute_scores"], pub["unseen_movies_attribute_scores"],
                             int(dcfg["n_particles"]), int(dcfg["seed"]), float(dcfg["tau"]))
    d = diagnose(pub["seen_movies_attribute_scores"], pub["unseen_movies_attribute_scores"], inter,
                 ep["best_unseen_idx"], n_particles=int(dcfg["n_particles"]), seed=int(dcfg["seed"]),
                 tau=float(dcfg["tau"]), ref=ref)
    out = {k: (d[k] if k == "ref_config" else [(float(x) if not isinstance(x, bool) else bool(x)) for x in d[k]])
           for k in DIAG_KEYS}
    if protocol == "v2" and dcfg.get("belief_tracking", True):
        means = reference_belief_by_turn(pub, inter, int(dcfg["n_particles"]), int(dcfg["seed"]), float(dcfg["tau"]), ref=ref)
        bl = list(beliefs or [None] * (QUESTION_BUDGET + 1))
        out["ref_mean_by_turn"] = [[round(x, 5) for x in m] for m in means]
        out["belief_by_turn"] = bl
        out.update(belief_errors(bl, means, ep["theta_star"]))
    return out


def run_episode(model, tok, stop_ids, cfg, prompts, ep, condition) -> dict:
    t0 = time.time()
    protocol = protocol_of(cfg, condition)
    bud = budgets_of(cfg, condition)
    env = make_environment(ep, cfg)
    public = ep["public"]
    seen = public["seen_movies_names"]
    history: List[tuple] = []
    turns = []
    for t in range(1, QUESTION_BUDGET + 1):
        msgs = build_question_messages(prompts, public, history)
        g = generate_greedy(model, tok, msgs, bud["question_max_new_tokens"], stop_ids)
        cls = (classify_question_c(g["text"], seen) if protocol == "c" else
               classify_question_s3(g["text"], seen) if protocol == "s3" else classify_question(g["text"], seen, protocol))
        er = environment_step(env, cls)
        history.append((cls["transcript_text"], er["feedback"]))
        turns.append({"turn": t, "raw_model_output": g["text"], "transcript_assistant_text": cls["transcript_text"],
                      "raw_equals_canonical": bool(cls["raw_equals_canonical"]), "parsed_titles": cls["parsed_titles"],
                      "pair_idx": [int(er["i"]), int(er["j"])] if er["valid"] else None,
                      "valid": bool(er["valid"]), "repeated": bool(er["repeated"]),
                      "lenient_question_found": bool(cls["lenient_question_found"]),
                      "environment_answer": er["answer"], "feedback": er["feedback"],
                      "u_i": er["u_i"], "u_j": er["u_j"],                         # private artifact only
                      "belief": cls.get("belief"), "belief_ok": bool(cls.get("belief_ok")),
                      "prompt_tokens": g["prompt_tokens"], "new_tokens": g["new_tokens"], "truncated": g["truncated"],
                      **({k: cls[k] for k in ("s3_foreign_tags", "s3_foreign_chars", "s3_had_foreign")} if protocol == "s3" else {}),
                      **({k: v for k, v in cls.items() if k.startswith("c_")} if protocol == "c" else {})})
    assert env.budget_exhausted and len(history) == QUESTION_BUDGET
    msgs = build_final_messages(prompts, public, history)
    g = generate_greedy(model, tok, msgs, bud["final_max_new_tokens"], stop_ids)
    if protocol == "c":
        fin = score_final_movie_c(g["text"], env)
        fin = {("final_" + k if k.startswith("c_") else k): v for k, v in fin.items()}
    elif protocol == "s3":
        fin = score_final_movie_s3(g["text"], env)
        fin = {("final_" + k if k.startswith("s3_") else k): v for k, v in fin.items()}
    else:
        fin = score_final(g["text"], env, protocol)
    assert fin["n_optimal"] == ep["n_optimal"], (fin["n_optimal"], ep["n_optimal"])
    t_gen = time.time() - t0
    beliefs = [t["belief"] for t in turns] + [fin["final_belief"]]
    diag = episode_diagnostics(ep, turns, cfg["diagnostics"], ("v2" if protocol in ("s3", "c") else protocol), beliefs)
    t_all = time.time() - t0
    rec = {"schema_version": SCHEMA_VERSION, "model_condition": condition, "protocol": protocol,
           "rows_source": ep.get("row_source", cfg["rows"]["source"]),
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
    """Fingerprint of the training tokenizer this condition is compared with (base-like: the first student's)."""
    conds = conditions_of(cfg)
    s = student_info(cfg, condition) or student_info(cfg, next(c for c in conds if not is_base(cfg, c)))
    return tokenizer_fingerprint(load_training_tokenizer(s["training_tokenizer"])), s["training_tokenizer"]


def smoke_checks(records: List[dict], condition: str, model, tok, tok_train_fp, tok_fp, pinfo, cfg,
                 episodes_by_idx: Dict[int, dict]) -> dict:
    from sft_format import parse_question, parse_recommendation, question_text, recommend_text
    chk = {}
    chk["model_loaded"] = model is not None
    chk["adapter_presence_matches_condition"] = has_adapter(model) == (adapter_path(cfg, condition) is not None)
    chk["same_tokenizer_as_training"] = same_tokenizer(tok_fp, tok_train_fp)
    chk["same_prompt_hash"] = pinfo["template_sha256"] == cfg["expected_prompt_template_sha256"][protocol_of(cfg, condition)]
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
    chk["protocol"] = protocol_of(cfg, condition)
    if chk["protocol"] == "v2":
        chk["scratchpad_fields_present"] = all("final_belief_ok" in r and "scores_ok" in r and "belief_by_turn" in r["diagnostics"] for r in records)
        chk["any_belief_parsed"] = any(t.get("belief_ok") for r in records for t in r["turns"]) or any(r.get("final_belief_ok") for r in records)
        chk["any_scores_parsed"] = any(r.get("scores_ok") for r in records)
    hard = [k for k in chk if k not in ("n_records", "any_well_formed_question", "any_well_formed_recommendation",
                                        "protocol", "any_belief_parsed", "any_scores_parsed")]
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


def finalize_condition(cfg: dict, condition: str, cond_dir: str, n_expected: int) -> int:
    """Merge the completed episode files of a (sharded) full run: trajectories.jsonl + metrics.json (no model)."""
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
    tmp = traj + ".tmp"
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, traj)
    m = finalize_metrics(records, cfg, condition, run_meta, float(sum(r["wall_time_s"] for r in records)))
    write_json_atomic(os.path.join(cond_dir, "metrics.json"), m)
    o = m["overall"]
    log(f"FINALIZED {condition}: {len(records)} rows, Success@10={o['success_at_10']:.3f} norm_rank={o['mean_norm_rank']:.3f} "
        f"final_parse={o['final_parse_rate']:.3f} valid={o['valid_question_rate']:.3f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--condition", required=True, help="base or a student declared in the config")
    ap.add_argument("--mode", default="full", choices=["smoke", "full", "finalize"],
                    help="finalize: no model; merge the completed episode files of a sharded full run into trajectories.jsonl + metrics.json")
    ap.add_argument("--limit", type=int, default=None, help="debug only: first N rows")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard", default=None, help="K/N: this process runs only the rows with row_idx %% N == K (full mode; "
                                                  "several shards of one condition run in parallel on their own GPUs); finalize afterwards")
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
        raise RuntimeError(f"STOP: condition {args.condition!r} not in config conditions {conditions_of(cfg)}")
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

    pinfos = prompt_infos(cfg)
    pinfo = pinfos[protocol_of(cfg, args.condition)]
    prompts = pinfo["prompts"]
    hashes = frozen_input_hashes(cfg, pinfos)
    if args.mode == "full":
        write_or_check_frozen(os.path.join(root, "frozen_input_hashes.json"), hashes, "frozen_input_hashes")
        write_or_check_frozen(os.path.join(root, "evaluation_protocol.json"), protocol_record(cfg), "evaluation_protocol")
        cfg_copy = os.path.join(root, "evaluation_config.yaml")
        if not os.path.exists(cfg_copy):                      # atomic copy: concurrent shards never see a partial file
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
    if has_adapter(model) != (not is_base(cfg, args.condition)):
        raise RuntimeError(f"STOP: adapter presence {has_adapter(model)} does not match condition {args.condition!r}")
    stop_ids = stop_token_ids(model, tok)
    log(f"loaded; adapter={has_adapter(model)} stop_ids={stop_ids} pad={tok.pad_token_id} "
        f"dtype={next(model.parameters()).dtype}")
    run_meta = {"condition": args.condition, "display": display_of(cfg, args.condition), "mode": args.mode,
                "protocol": protocol_of(cfg, args.condition), "rows": dict(cfg["rows"]), "expected_rows": n_expected,
                "budgets": budgets_of(cfg, args.condition), "prompt_dir": prompt_dir_of(cfg, args.condition),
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
    todo = [e for e in episodes if e["row_idx"] not in done and (shard is None or e["row_idx"] % shard[1] == shard[0])]
    log(f"{args.mode}{'' if shard is None else f' shard {shard[0]}/{shard[1]}'}: {len(episodes)} rows, {len(done)} already complete, {len(todo)} to run")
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

    if shard is not None:
        log(f"shard {shard[0]}/{shard[1]} done ({len(todo)} rows this process); run --mode finalize after all shards")
        return 0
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
        chk["projected_full_run_hours"] = chk["seconds_per_episode"] * n_expected / 3600
        write_json_atomic(os.path.join(cond_dir, "smoke_report.json"), chk)
        log(f"SMOKE {chk['status']}: " + json.dumps({k: v for k, v in chk.items() if k != 'status'}))
        return 0 if chk["status"] == "PASS" else 1

    if len(records) != n_expected:
        raise RuntimeError(f"STOP: {len(records)} completed rows != {n_expected}")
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
