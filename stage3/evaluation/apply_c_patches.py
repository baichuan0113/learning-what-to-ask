"""Additive edits of the (s3-patched) Stage-2 evaluator drivers / model loaders for the Track C protocol ``c`` (stage3 plan
rev 2, Appendix A).  Exact-match replacements, each required to occur exactly once; idempotent.  Backups *.bak_pre_c_20260916.
    python stage3/evaluation/apply_c_patches.py circuit|movie|word [--dry-run]
The frozen interactive_environment.py files and the v1/v2/s3 code paths are never touched."""
import os
import shutil
import sys

ROOT = "/path/to/REPO_ROOT/stage2"
C_IMPORT_C = "from c_protocol import classify_query_c, protocol_doc as protocol_doc_c, score_final_c  # noqa: E402  (Stage-3 Track C canonical envelope)\n"
C_IMPORT_M = "from c_protocol import classify_question_c, protocol_doc as protocol_doc_c, score_final_movie_c  # noqa: E402  (Stage-3 Track C canonical envelope)\n"
C_IMPORT_W = "from c_protocol import make_word_env_c, protocol_doc as protocol_doc_c  # noqa: E402  (Stage-3 Track C canonical envelope)\n"

PATCHES = {
 "circuit": [
  (f"{ROOT}/circuit/hpc_bundle/evaluation/model_loader.py", [
   ('PROTOCOLS = ("v1", "s3")   # v1 = the frozen Stage-2 behaviour; s3 = the Stage-3 cross-task protocol (evaluation/s3_protocol.py)\n',
    'PROTOCOLS = ("v1", "s3", "c")   # v1 = the frozen Stage-2 behaviour; s3 = the Stage-3 cross-task protocol (evaluation/s3_protocol.py); c = Track C canonical envelope (evaluation/c_protocol.py)\n'),
  ]),
  (f"{ROOT}/circuit/hpc_bundle/evaluation/evaluate_official_circuit.py", [
   ('from s3_protocol import classify_query_s3, protocol_doc, score_final_s3  # noqa: E402  (Stage-3 s3 protocol; the v1 path is untouched)\n',
    'from s3_protocol import classify_query_s3, protocol_doc, score_final_s3  # noqa: E402  (Stage-3 s3 protocol; the v1 path is untouched)\n' + C_IMPORT_C),
   ('                         "report_multi_evaluation.py", "s3_protocol.py") if os.path.exists(os.path.join(HERE, f))},\n',
    '                         "report_multi_evaluation.py", "s3_protocol.py", "c_protocol.py") if os.path.exists(os.path.join(HERE, f))},\n'),
   ('    if any(protocol_of(cfg, c) == "s3" for c in conditions_of(cfg)):\n'
    '        return dict(PROTOCOL, protocols={"v1": "the frozen Stage-2 behaviour (this PROTOCOL)", "s3": protocol_doc("circuit")})\n'
    '    return PROTOCOL\n',
    '    used = {protocol_of(cfg, c) for c in conditions_of(cfg)}\n'
    '    if used & {"s3", "c"}:\n'
    '        extra = {"v1": "the frozen Stage-2 behaviour (this PROTOCOL)"}\n'
    '        if "s3" in used:\n'
    '            extra["s3"] = protocol_doc("circuit")\n'
    '        if "c" in used:\n'
    '            extra["c"] = protocol_doc_c("circuit")\n'
    '        return dict(PROTOCOL, protocols=extra)\n'
    '    return PROTOCOL\n'),
   ('    s3 = protocol == "s3"\n    inv = [int(x) for x in ep["inventory"]]\n',
    '    s3 = protocol == "s3"\n    canon = protocol == "c"\n    inv = [int(x) for x in ep["inventory"]]\n'),
   ('        cls = classify_query_s3(g["text"], asked) if s3 else classify_query(g["text"], asked)\n',
    '        cls = classify_query_c(g["text"], asked) if canon else (classify_query_s3(g["text"], asked) if s3 else classify_query(g["text"], asked))\n'),
   ('                      **({k: cls[k] for k in ("s3_foreign_tags", "s3_foreign_chars", "s3_had_foreign")} if s3 else {})})\n',
    '                      **({k: cls[k] for k in ("s3_foreign_tags", "s3_foreign_chars", "s3_had_foreign")} if s3 else {}),\n'
    '                      **({k: v for k, v in cls.items() if k.startswith("c_")} if canon else {})})\n'),
   ('    fin = score_final_s3(g["text"], ep["theta_star"]) if s3 else score_final(g["text"], ep["theta_star"])\n',
    '    fin = score_final_c(g["text"], ep["theta_star"]) if canon else (score_final_s3(g["text"], ep["theta_star"]) if s3 else score_final(g["text"], ep["theta_star"]))\n'),
   ('           **({"final_" + k: fin[k] for k in ("s3_foreign_tags", "s3_foreign_chars", "s3_had_foreign")} if s3 else {}),\n',
    '           **({"final_" + k: fin[k] for k in ("s3_foreign_tags", "s3_foreign_chars", "s3_had_foreign")} if s3 else {}),\n'
    '           **({"final_" + k: v for k, v in fin.items() if k.startswith("c_")} if canon else {}),\n'),
  ]),
 ],
 "movie": [
  (f"{ROOT}/movie/hpc_bundle_movie/evaluation/official_v2/model_loader.py", [
   ('PROTOCOLS = ("v1", "v2", "s3")   # s3 = the Stage-3 cross-task protocol (s3_protocol.py): foreign scratchpad tags stripped, v2 path, v1 prompt\n',
    'PROTOCOLS = ("v1", "v2", "s3", "c")   # s3 = the Stage-3 cross-task protocol (s3_protocol.py): foreign scratchpad tags stripped, v2 path, v1 prompt; c = Track C canonical envelope (c_protocol.py)\n'),
  ]),
  (f"{ROOT}/movie/hpc_bundle_movie/evaluation/official_v2/evaluate_official_movie.py", [
   ('from s3_protocol import classify_question_s3, protocol_doc, score_final_movie_s3  # noqa: E402  (Stage-3 s3 protocol; v1/v2 paths untouched)\n',
    'from s3_protocol import classify_question_s3, protocol_doc, score_final_movie_s3  # noqa: E402  (Stage-3 s3 protocol; v1/v2 paths untouched)\n' + C_IMPORT_M),
   ('              "compare_multi_conditions.py", "report_multi_evaluation.py", "gate_verdict.py", "s3_protocol.py")\n',
    '              "compare_multi_conditions.py", "report_multi_evaluation.py", "gate_verdict.py", "s3_protocol.py", "c_protocol.py")\n'),
   ('    if any(protocol_of(cfg, c) == "s3" for c in conditions_of(cfg)):\n'
    '        p = dict(PROTOCOL)\n'
    '        p["protocols"] = dict(PROTOCOL["protocols"], s3=protocol_doc("movie"))\n'
    '        return p\n'
    '    return PROTOCOL\n',
    '    used = {protocol_of(cfg, c) for c in conditions_of(cfg)}\n'
    '    if used & {"s3", "c"}:\n'
    '        p = dict(PROTOCOL)\n'
    '        extra = {}\n'
    '        if "s3" in used:\n'
    '            extra["s3"] = protocol_doc("movie")\n'
    '        if "c" in used:\n'
    '            extra["c"] = protocol_doc_c("movie")\n'
    '        p["protocols"] = dict(PROTOCOL["protocols"], **extra)\n'
    '        return p\n'
    '    return PROTOCOL\n'),
   ('        cls = classify_question_s3(g["text"], seen) if protocol == "s3" else classify_question(g["text"], seen, protocol)\n',
    '        cls = (classify_question_c(g["text"], seen) if protocol == "c" else\n'
    '               classify_question_s3(g["text"], seen) if protocol == "s3" else classify_question(g["text"], seen, protocol))\n'),
   ('                      **({k: cls[k] for k in ("s3_foreign_tags", "s3_foreign_chars", "s3_had_foreign")} if protocol == "s3" else {})})\n',
    '                      **({k: cls[k] for k in ("s3_foreign_tags", "s3_foreign_chars", "s3_had_foreign")} if protocol == "s3" else {}),\n'
    '                      **({k: v for k, v in cls.items() if k.startswith("c_")} if protocol == "c" else {})})\n'),
   ('    if protocol == "s3":\n'
    '        fin = score_final_movie_s3(g["text"], env)\n'
    '        fin = {("final_" + k if k.startswith("s3_") else k): v for k, v in fin.items()}\n'
    '    else:\n'
    '        fin = score_final(g["text"], env, protocol)\n',
    '    if protocol == "c":\n'
    '        fin = score_final_movie_c(g["text"], env)\n'
    '        fin = {("final_" + k if k.startswith("c_") else k): v for k, v in fin.items()}\n'
    '    elif protocol == "s3":\n'
    '        fin = score_final_movie_s3(g["text"], env)\n'
    '        fin = {("final_" + k if k.startswith("s3_") else k): v for k, v in fin.items()}\n'
    '    else:\n'
    '        fin = score_final(g["text"], env, protocol)\n'),
   ('    diag = episode_diagnostics(ep, turns, cfg["diagnostics"], ("v2" if protocol == "s3" else protocol), beliefs)\n',
    '    diag = episode_diagnostics(ep, turns, cfg["diagnostics"], ("v2" if protocol in ("s3", "c") else protocol), beliefs)\n'),
  ]),
 ],
 "word": [
  (f"{ROOT}/word/hpc_bundle_word/evaluation/official/model_loader.py", [
   ('PROTOCOLS = ("v1", "v2", "s3")   # s3 = the Stage-3 cross-task protocol (s3_protocol.py): foreign scratchpad tags stripped, v2 path\n',
    'PROTOCOLS = ("v1", "v2", "s3", "c")   # s3 = the Stage-3 cross-task protocol (s3_protocol.py): foreign scratchpad tags stripped, v2 path; c = Track C canonical envelope (c_protocol.py)\n'),
  ]),
  (f"{ROOT}/word/hpc_bundle_word/evaluation/official/evaluate_official_word.py", [
   ('from s3_protocol import make_word_env_s3, protocol_doc  # noqa: E402  (Stage-3 s3 protocol; v1/v2 paths untouched)\n',
    'from s3_protocol import make_word_env_s3, protocol_doc  # noqa: E402  (Stage-3 s3 protocol; v1/v2 paths untouched)\n' + C_IMPORT_W +
    'from stage2_word_guess.common import prompt_info as prompt_info_path  # noqa: E402  (Track C: the canonical instruction file)\n'),
   ('CODE_FILES = ("interactive_environment.py", "model_loader.py", "metrics.py", "evaluate_official_word.py", "compare_multi_conditions.py",\n'
    '              "report_multi_evaluation.py", "s3_protocol.py")\n',
    'CODE_FILES = ("interactive_environment.py", "model_loader.py", "metrics.py", "evaluate_official_word.py", "compare_multi_conditions.py",\n'
    '              "report_multi_evaluation.py", "s3_protocol.py", "c_protocol.py")\n'),
   ('    if protocol == "s3":\n        if "max_new_tokens_s3" not in d:\n'
    '            raise RuntimeError("STOP: a protocol-s3 condition needs decoding.max_new_tokens_s3")\n        return int(d["max_new_tokens_s3"])\n',
    '    if protocol == "s3":\n        if "max_new_tokens_s3" not in d:\n'
    '            raise RuntimeError("STOP: a protocol-s3 condition needs decoding.max_new_tokens_s3")\n        return int(d["max_new_tokens_s3"])\n'
    '    if protocol == "c":\n        if "max_new_tokens_c" not in d:\n'
    '            raise RuntimeError("STOP: a protocol-c condition needs decoding.max_new_tokens_c")\n        return int(d["max_new_tokens_c"])\n'),
   ('    if any(protocol_of(cfg, c) == "s3" for c in conditions_of(cfg)):\n'
    '        return dict(PROTOCOL, protocols={"v1": "candidates scratchpad / action-only (frozen)", "v2": "letter-level scratchpad (frozen)",\n'
    '                                         "s3": protocol_doc("word")})\n'
    '    return PROTOCOL\n',
    '    used = {protocol_of(cfg, c) for c in conditions_of(cfg)}\n'
    '    if used & {"s3", "c"}:\n'
    '        extra = {"v1": "candidates scratchpad / action-only (frozen)", "v2": "letter-level scratchpad (frozen)"}\n'
    '        if "s3" in used:\n'
    '            extra["s3"] = protocol_doc("word")\n'
    '        if "c" in used:\n'
    '            extra["c"] = protocol_doc_c("word")\n'
    '        return dict(PROTOCOL, protocols=extra)\n'
    '    return PROTOCOL\n'),
   ('    env = make_word_env_s3(ep, MAX_TURNS) if protocol == "s3" else LLMWordEnv(ep, MAX_TURNS, protocol)\n',
    '    env = (make_word_env_c(ep, MAX_TURNS) if protocol == "c" else\n'
    '           make_word_env_s3(ep, MAX_TURNS) if protocol == "s3" else LLMWordEnv(ep, MAX_TURNS, protocol))\n'),
   ('    pinfo = prompt_info_frozen()\n    prompts = pinfo["prompts"]\n    hashes = frozen_input_hashes(cfg, pinfo)\n',
    '    pinfo = prompt_info_frozen()\n'
    '    if cfg.get("prompt_file_c"):                                   # Track C: the canonical instruction file (every condition under c)\n'
    '        if not all(protocol_of(cfg, c) == "c" for c in conditions_of(cfg)):\n'
    '            raise RuntimeError("STOP: prompt_file_c requires every condition under protocol c")\n'
    '        pc = prompt_info_path(resolve(cfg["prompt_file_c"]))\n'
    '        pinfo = {"prompts": {"text": pc["text"]}, "instruction_file_sha256": pc["instruction_file_sha256"], "template_sha256": pc["template_sha256"],\n'
    '                 "instruction_path": pc["instruction_path"], "frozen_official_prompt": {k: v for k, v in prompt_info_frozen().items() if k != "prompts"}}\n'
    '    elif any(protocol_of(cfg, c) == "c" for c in conditions_of(cfg)):\n'
    '        raise RuntimeError("STOP: a protocol-c condition needs prompt_file_c (the canonical instruction)")\n'
    '    prompts = pinfo["prompts"]\n    hashes = frozen_input_hashes(cfg, pinfo)\n'),
  ]),
 ],
}
EVAL_DIRS = {"circuit": f"{ROOT}/circuit/hpc_bundle/evaluation", "movie": f"{ROOT}/movie/hpc_bundle_movie/evaluation/official_v2",
             "word": f"{ROOT}/word/hpc_bundle_word/evaluation/official"}
REFERENCE = "/path/to/REPO_ROOT/stage3/evaluation/c_protocol/c_protocol.py"


def apply(task: str, dry: bool = False) -> int:
    n_applied = 0
    for path, edits in PATCHES[task]:
        src = open(path).read()
        changed = False
        for old, new in edits:
            if src.count(new) == 1:
                continue                                      # already applied
            k = src.count(old)
            if k != 1:
                raise SystemExit(f"STOP: {path}: expected exactly one occurrence, found {k}:\n{old[:160]!r}")
            src = src.replace(old, new)
            assert src.count(new) == 1, (path, new[:120])
            n_applied += 1
            changed = True
        if changed and not dry:
            bak = path + ".bak_pre_c_20260916"
            if not os.path.exists(bak):
                shutil.copy2(path, bak)
            with open(path, "w") as f:
                f.write(src)
        print(f"{'would patch' if dry else 'patched'} {path}: {len(edits)} edits ({n_applied} applied so far)")
    dst = os.path.join(EVAL_DIRS[task], "c_protocol.py")
    if not dry and (not os.path.exists(dst) or open(dst, "rb").read() != open(REFERENCE, "rb").read()):
        shutil.copy2(REFERENCE, dst)
        print(f"copied c_protocol.py -> {dst}")
    return n_applied


if __name__ == "__main__":
    task = sys.argv[1]
    dry = "--dry-run" in sys.argv
    n = apply(task, dry)
    print(f"{task}: {n} edits {'pending' if dry else 'applied'}")
