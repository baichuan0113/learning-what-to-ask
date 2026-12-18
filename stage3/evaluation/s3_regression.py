"""CPU regression of the s3 protocol on the stored Stage-2 outputs (stage3 plan rev 2, section 14, "s3 protocol QC"):
every raw model output of every completed Stage-2 evaluation is replayed through the s3 parser of its task and the
parsed action / validity must equal what the frozen v1/v2 parser recorded.  Stage-2 outputs contain native tags only,
so s3 (which removes foreign tags) must be an identity on them.  No model, no GPU.

    python stage3/evaluation/s3_regression.py [--task circuit|movie|word ...] [--report stage3/docs/s3_regression.md]

Also checks that the s3_protocol.py copy inside each evaluator directory is byte-identical to the reference."""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib
import json
import os
import sys
import time

STAGE2 = "/path/to/REPO_ROOT/stage2"
STAGE3 = "/path/to/REPO_ROOT/stage3"
REFERENCE = os.path.join(STAGE3, "evaluation", "s3_protocol", "s3_protocol.py")
EVAL_DIRS = {"circuit": os.path.join(STAGE2, "circuit", "hpc_bundle", "evaluation"),
             "movie": os.path.join(STAGE2, "movie", "hpc_bundle_movie", "evaluation", "official_v2"),
             "word": os.path.join(STAGE2, "word", "hpc_bundle_word", "evaluation", "official")}
BUNDLES = {"circuit": os.path.join(STAGE2, "circuit", "hpc_bundle"), "movie": os.path.join(STAGE2, "movie", "hpc_bundle_movie"),
           "word": os.path.join(STAGE2, "word", "hpc_bundle_word")}
RUNS = {"circuit": ["outputs/stage2_circuit/eval_official300_4cond_seed0", "outputs/stage2_circuit/eval_official300_base_elboeig_70bdistill_seed0"],
        "movie": ["outputs/stage2_movie/eval_official1000_6cond_seed0", "outputs/stage2_movie/eval_official1000_v2_seed0"],
        "word": ["outputs/stage2_word/eval_prelim_official100_5cond_seed0", "outputs/stage2_word/eval_official400_5cond_seed0"]}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def load_task_modules(task):
    """Import the evaluator's interactive_environment + s3_protocol under fresh names (the three evaluators share module names)."""
    for name in ("interactive_environment", "s3_protocol", "model_loader", "sft_format", "sft_format_v2", "metrics"):
        sys.modules.pop(name, None)
    sys.path[:0] = [EVAL_DIRS[task], BUNDLES[task]]
    os.environ["MTP_OFFLINE"] = "1"
    ie = importlib.import_module("interactive_environment")
    s3 = importlib.import_module("s3_protocol")
    assert ie.__file__.startswith(EVAL_DIRS[task]) and s3.__file__.startswith(EVAL_DIRS[task]), (ie.__file__, s3.__file__)
    return ie, s3


def episodes_of(task, run_dir):
    return sorted(glob.glob(os.path.join(run_dir, "*", "episodes", "row_*.json")))


def check_circuit(ie, s3, rec, stats):
    asked = {}
    for t in rec["turns"]:
        cls = s3.classify_query_s3(t["raw_model_output"], asked)
        same = (cls["valid"] == t["valid"]) and (cls["parsed_query"] == t["parsed_query"]) and (cls["action_id"] == t["action_id"])
        stats["turns"] += 1
        stats["foreign_seen"] += int(cls["s3_had_foreign"])
        if not same:
            stats["mismatch"] += 1
            stats["examples"].append((rec["model_condition"], rec["official_row_idx"], t["turn"], t["raw_model_output"][:120]))
        if cls["valid"] and cls["action_id"] not in asked:
            asked[cls["action_id"]] = t["environment_answer"]
    import numpy as np
    theta = np.array([int(c) for c in rec["theta_star"]], dtype=np.uint8)
    fin = s3.score_final_s3(rec["raw_final_output"], theta)
    stats["finals"] += 1
    if not (fin["final_parse_success"] == rec["final_parse_success"] and fin["parsed_final_guess"] == rec["parsed_final_guess"]
            and bool(fin["success_at_18"]) == bool(rec["success_at_18"])):
        stats["mismatch"] += 1
        stats["examples"].append((rec["model_condition"], rec["official_row_idx"], "final", rec["raw_final_output"][:120]))


def check_movie(ie, s3, rec, stats, ep):
    seen = ep["public"]["seen_movies_names"]
    for t in rec["turns"]:
        cls = s3.classify_question_s3(t["raw_model_output"], seen)
        same = (cls["valid"] == t["valid"]) and (cls["parsed_titles"] == t["parsed_titles"])
        stats["turns"] += 1
        stats["foreign_seen"] += int(cls["s3_had_foreign"])
        if not same:
            stats["mismatch"] += 1
            stats["examples"].append((rec["model_condition"], rec["official_row_idx"], t["turn"], t["raw_model_output"][:120]))
    env = ie.make_environment(ep, {})
    fin = s3.score_final_movie_s3(rec["raw_final_output"], env)
    stats["finals"] += 1
    if not (fin["final_parse_success"] == rec["final_parse_success"] and fin["parsed_recommendation"] == rec["parsed_recommendation"]
            and bool(fin["success_at_10"]) == bool(rec["success_at_10"])):
        stats["mismatch"] += 1
        stats["examples"].append((rec["model_condition"], rec["official_row_idx"], "final", rec["raw_final_output"][:120]))


def check_word(ie, s3, rec, stats, ep):
    env = s3.make_word_env_s3(ep, rec["max_turns"])
    for t in rec["turns"]:
        cls = env.classify(t["raw_model_output"])
        same = (cls["valid"] == t["valid"]) and (cls["parsed_attempt"] == t["parsed_attempt"])
        stats["turns"] += 1
        stats["foreign_seen"] += int(cls["s3_had_foreign"])
        if not same:
            stats["mismatch"] += 1
            stats["examples"].append((rec["model_condition"], rec["row_idx"], t["turn"], t["raw_model_output"][:120]))
        env.step(t["raw_model_output"])                                   # keep the env's guessed/history in sync
        if env.solved:
            break


def run(task):
    ie, s3 = load_task_modules(task)
    stats = {"task": task, "records": 0, "turns": 0, "finals": 0, "mismatch": 0, "foreign_seen": 0, "examples": [], "runs": []}
    eps = None
    if task == "movie":
        eps = {e["row_idx"]: e for e in ie.load_official_episodes(os.path.join(BUNDLES[task], "data", "movie_recommendation", "official_test_manifest.json"))}
    if task == "word":
        eps = {e["row_idx"]: e for e in ie.load_official_episodes()}
    for rd in RUNS[task]:
        run_dir = os.path.join(BUNDLES[task], rd)
        files = episodes_of(task, run_dir)
        if not files:
            stats["runs"].append((rd, 0))
            continue
        n0 = stats["records"]
        for f in files:
            rec = json.load(open(f))
            if task == "circuit":
                if len(rec.get("turns", [])) != 18 or "raw_final_output" not in rec:
                    continue
                check_circuit(ie, s3, rec, stats)
            elif task == "movie":
                if len(rec.get("turns", [])) != 10 or "raw_final_output" not in rec:
                    continue
                check_movie(ie, s3, rec, stats, eps[rec["official_row_idx"]])
            else:
                if rec.get("rows_source") != "official" or "turns" not in rec:
                    continue
                check_word(ie, s3, rec, stats, eps[rec["row_idx"]])
            stats["records"] += 1
        stats["runs"].append((rd, stats["records"] - n0))
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", nargs="*", default=["circuit", "movie", "word"])
    ap.add_argument("--report", default=os.path.join(STAGE3, "docs", "s3_regression.md"))
    args = ap.parse_args(argv)
    L = [f"# s3 protocol regression on the stored Stage-2 outputs", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename}", "",
         "| Task | Copy identical to the reference | Runs replayed | Records | Turns | Finals | Foreign tags seen | Mismatches |", "|---|---|---|---:|---:|---:|---:|---:|"]
    ok_all = True
    ref = sha256_file(REFERENCE)
    for task in args.task:
        copy = os.path.join(EVAL_DIRS[task], "s3_protocol.py")
        ident = os.path.exists(copy) and sha256_file(copy) == ref
        if not ident:
            L.append(f"| {task} | NO ({copy}) | – | – | – | – | – | – |")
            ok_all = False
            continue
        t0 = time.time()
        st = run(task)
        ok = st["mismatch"] == 0 and st["records"] > 0
        ok_all &= ok
        runs = "; ".join(f"{os.path.basename(r)}: {n}" for r, n in st["runs"])
        L.append(f"| {task} | yes | {runs} | {st['records']} | {st['turns']} | {st['finals']} | {st['foreign_seen']} | {st['mismatch']} ({time.time() - t0:.0f} s) |")
        for ex in st["examples"][:10]:
            L.append(f"|  | mismatch | {ex[0]} row {ex[1]} turn {ex[2]} | `{ex[3]!r}` | | | | |")
        print(f"{task}: {st['records']} records, {st['turns']} turns, {st['finals']} finals, foreign {st['foreign_seen']}, mismatches {st['mismatch']}", flush=True)
    L += ["", "```text", "S3 REGRESSION PASS" if ok_all else "S3 REGRESSION FAIL", "```", ""]
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w") as f:
        f.write("\n".join(L))
    print("\n".join(L[-4:]))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
