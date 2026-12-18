"""Additive edits of the Stage-2 evaluator drivers / model loaders for the s3 protocol (stage3 plan rev 2, D4).
Exact-match replacements, each required to occur exactly once; idempotent (a second run finds nothing to do).
    python stage3/evaluation/apply_s3_patches.py circuit|movie|word
The frozen interactive_environment.py files are never touched."""
import os
import sys

ROOT = "/path/to/REPO_ROOT/stage2"
S3_IMPORT_C = "from s3_protocol import classify_query_s3, protocol_doc, score_final_s3  # noqa: E402  (Stage-3 s3 protocol; the v1 path is untouched)\n"
S3_IMPORT_M = "from s3_protocol import classify_question_s3, protocol_doc, score_final_movie_s3  # noqa: E402  (Stage-3 s3 protocol; v1/v2 paths untouched)\n"
S3_IMPORT_W = "from s3_protocol import make_word_env_s3, protocol_doc  # noqa: E402  (Stage-3 s3 protocol; v1/v2 paths untouched)\n"

PATCHES = {
 "circuit": [
  (f"{ROOT}/circuit/hpc_bundle/evaluation/model_loader.py", [
   ('PAD_TOKEN = "<|finetune_right_pad_id|>"          # same as Job D1 training\n',
    'PAD_TOKEN = "<|finetune_right_pad_id|>"          # same as Job D1 training\n'
    'PROTOCOLS = ("v1", "s3")   # v1 = the frozen Stage-2 behaviour; s3 = the Stage-3 cross-task protocol (evaluation/s3_protocol.py)\n'),
   ('    conds = list(cfg.get("conditions", DEFAULT_CONDITIONS))\n    assert conds and conds[0] == "base" and len(set(conds)) == len(conds), conds\n    return conds\n',
    '    conds = list(cfg.get("conditions", DEFAULT_CONDITIONS))\n    assert conds and conds[0] == "base" and len(set(conds)) == len(conds), conds\n'
    '    protos = cfg.get("condition_protocols") or {}\n'
    '    assert all(c in conds for c in protos), f"condition_protocols names undeclared conditions: {[c for c in protos if c not in conds]}"\n'
    '    assert all(str(p) in PROTOCOLS for p in protos.values()), f"unknown protocol in condition_protocols: {protos}"\n'
    '    return conds\n'),
   ('def adapter_path(cfg: dict, condition: str) -> Optional[str]:\n    s = student_info(cfg, condition)\n    return None if s is None else s["adapter"]\n',
    'def adapter_path(cfg: dict, condition: str) -> Optional[str]:\n    s = student_info(cfg, condition)\n    return None if s is None else s["adapter"]\n\n\n'
    'def protocol_of(cfg: dict, condition: str) -> str:\n'
    '    """cfg[\'condition_protocols\'][condition]; default \'v1\' = byte-identical to the frozen evaluator (Stage 3: \'s3\')."""\n'
    '    p = str((cfg.get("condition_protocols") or {}).get(condition, "v1"))\n'
    '    if p not in PROTOCOLS:\n'
    '        raise KeyError(f"condition {condition!r}: unknown protocol {p!r} (expected one of {PROTOCOLS})")\n'
    '    return p\n\n\n'
    'def budgets_of(cfg: dict, condition: str) -> dict:\n'
    '    """v1: decoding.query_max_new_tokens / final_max_new_tokens (frozen); s3: decoding.budgets.s3.{query,final}_max_new_tokens."""\n'
    '    d = cfg["decoding"]\n'
    '    p = protocol_of(cfg, condition)\n'
    '    if p == "v1":\n'
    '        return {"query_max_new_tokens": int(d["query_max_new_tokens"]), "final_max_new_tokens": int(d["final_max_new_tokens"])}\n'
    '    b = d["budgets"][p]\n'
    '    return {"query_max_new_tokens": int(b["query_max_new_tokens"]), "final_max_new_tokens": int(b["final_max_new_tokens"])}\n'),
  ]),
  (f"{ROOT}/circuit/hpc_bundle/evaluation/evaluate_official_circuit.py", [
   ('from model_loader import (CONDITIONS, adapter_path, conditions_of, environment_versions, generate_greedy,  # noqa: E402\n'
    '                          has_adapter, load_model, load_tokenizer, resolve, stop_token_ids, student_info,\n'
    '                          tokenizer_fingerprint)\n',
    'from model_loader import (CONDITIONS, adapter_path, budgets_of, conditions_of, environment_versions, generate_greedy,  # noqa: E402\n'
    '                          has_adapter, load_model, load_tokenizer, protocol_of, resolve, stop_token_ids, student_info,\n'
    '                          tokenizer_fingerprint)\n' + S3_IMPORT_C),
   ('        "base_model": cfg["base_model"],\n        "evaluation_config_sha256": cfg["_config_sha256"],\n        "code_sha256": {f: sha256_file(os.path.join(HERE, f)) for f in\n'
    '                        ("interactive_environment.py", "exact_eig_diagnostics.py", "model_loader.py",\n'
    '                         "metrics.py", "evaluate_official_circuit.py", "compare_multi_conditions.py",\n'
    '                         "report_multi_evaluation.py") if os.path.exists(os.path.join(HERE, f))},\n',
    '        "base_model": cfg["base_model"],\n        "condition_protocols": {c: protocol_of(cfg, c) for c in conds},\n        "decoding": cfg["decoding"],\n'
    '        "evaluation_config_sha256": cfg["_config_sha256"],\n        "code_sha256": {f: sha256_file(os.path.join(HERE, f)) for f in\n'
    '                        ("interactive_environment.py", "exact_eig_diagnostics.py", "model_loader.py",\n'
    '                         "metrics.py", "evaluate_official_circuit.py", "compare_multi_conditions.py",\n'
    '                         "report_multi_evaluation.py", "s3_protocol.py") if os.path.exists(os.path.join(HERE, f))},\n'),
   ('    else:\n        write_json_atomic(path, obj)\n\n\n# ---------------------------------------------------------------------------\ndef run_episode(',
    '    else:\n        write_json_atomic(path, obj)\n\n\n'
    'def protocol_record(cfg: dict) -> dict:\n'
    '    """The frozen PROTOCOL; plus the s3 entry when a condition runs under s3 (v1-only configs write PROTOCOL unchanged)."""\n'
    '    if any(protocol_of(cfg, c) == "s3" for c in conditions_of(cfg)):\n'
    '        return dict(PROTOCOL, protocols={"v1": "the frozen Stage-2 behaviour (this PROTOCOL)", "s3": protocol_doc("circuit")})\n'
    '    return PROTOCOL\n\n\n# ---------------------------------------------------------------------------\ndef run_episode('),
   ('    t0 = time.time()\n    dec = cfg["decoding"]\n    inv = [int(x) for x in ep["inventory"]]\n',
    '    t0 = time.time()\n    protocol = protocol_of(cfg, condition)\n    bud = budgets_of(cfg, condition)\n    s3 = protocol == "s3"\n    inv = [int(x) for x in ep["inventory"]]\n'),
   ('        g = generate_greedy(model, tok, msgs, dec["query_max_new_tokens"], stop_ids)\n        cls = classify_query(g["text"], asked)\n',
    '        g = generate_greedy(model, tok, msgs, bud["query_max_new_tokens"], stop_ids)\n        cls = classify_query_s3(g["text"], asked) if s3 else classify_query(g["text"], asked)\n'),
   ('                      "prompt_tokens": g["prompt_tokens"], "new_tokens": g["new_tokens"],\n                      "truncated": g["truncated"]})\n',
    '                      "prompt_tokens": g["prompt_tokens"], "new_tokens": g["new_tokens"],\n                      "truncated": g["truncated"],\n'
    '                      **({k: cls[k] for k in ("s3_foreign_tags", "s3_foreign_chars", "s3_had_foreign")} if s3 else {})})\n'),
   ('    g = generate_greedy(model, tok, msgs, dec["final_max_new_tokens"], stop_ids)\n    fin = score_final(g["text"], ep["theta_star"])\n',
    '    g = generate_greedy(model, tok, msgs, bud["final_max_new_tokens"], stop_ids)\n    fin = score_final_s3(g["text"], ep["theta_star"]) if s3 else score_final(g["text"], ep["theta_star"])\n'),
   ('    rec = {"schema_version": SCHEMA_VERSION, "model_condition": condition,\n           "official_row_idx": int(ep["row_idx"]),',
    '    rec = {"schema_version": SCHEMA_VERSION, "model_condition": condition, "protocol": protocol,\n           "official_row_idx": int(ep["row_idx"]),'),
   ('           "lenient_guess_found": fin["lenient_guess_found"],\n',
    '           "lenient_guess_found": fin["lenient_guess_found"],\n'
    '           **({"final_" + k: fin[k] for k in ("s3_foreign_tags", "s3_foreign_chars", "s3_had_foreign")} if s3 else {}),\n'),
   ('        write_or_check_frozen(os.path.join(root, "evaluation_protocol.json"), PROTOCOL, "evaluation_protocol")\n',
    '        write_or_check_frozen(os.path.join(root, "evaluation_protocol.json"), protocol_record(cfg), "evaluation_protocol")\n'),
   ('    run_meta = {"condition": args.condition, "mode": args.mode, "device": args.device,\n',
    '    run_meta = {"condition": args.condition, "mode": args.mode, "device": args.device,\n'
    '                "protocol": protocol_of(cfg, args.condition), "budgets": budgets_of(cfg, args.condition),\n'),
  ]),
 ],
 "movie": [
  (f"{ROOT}/movie/hpc_bundle_movie/evaluation/official_v2/model_loader.py", [
   ('PROTOCOLS = ("v1", "v2")\n',
    'PROTOCOLS = ("v1", "v2", "s3")   # s3 = the Stage-3 cross-task protocol (s3_protocol.py): foreign scratchpad tags stripped, v2 path, v1 prompt\n'),
  ]),
  (f"{ROOT}/movie/hpc_bundle_movie/evaluation/official_v2/evaluate_official_movie.py", [
   ('from particle_eig_diagnostics import ReferencePosterior, diagnose  # noqa: E402\n',
    'from particle_eig_diagnostics import ReferencePosterior, diagnose  # noqa: E402\n' + S3_IMPORT_M),
   ('CODE_FILES = ("interactive_environment.py", "model_loader.py", "metrics.py", "evaluate_official_movie.py",\n'
    '              "compare_multi_conditions.py", "report_multi_evaluation.py", "gate_verdict.py")\n',
    'CODE_FILES = ("interactive_environment.py", "model_loader.py", "metrics.py", "evaluate_official_movie.py",\n'
    '              "compare_multi_conditions.py", "report_multi_evaluation.py", "gate_verdict.py", "s3_protocol.py")\n'),
   ('    if rows["source"] == "official" and n_exp != EXPECTED_OFFICIAL_ROWS:\n'
    '        raise RuntimeError(f"STOP: official rows require expected_rows {EXPECTED_OFFICIAL_ROWS}, got {n_exp}")\n',
    '    if rows["source"] == "official" and not (0 < n_exp <= EXPECTED_OFFICIAL_ROWS):\n'
    '        raise RuntimeError(f"STOP: official rows require 1..{EXPECTED_OFFICIAL_ROWS} expected rows, got {n_exp}")\n'
    '    if rows["source"] == "official" and n_exp != EXPECTED_OFFICIAL_ROWS and int(rows.get("limit") or 0) != n_exp:\n'
    '        raise RuntimeError("STOP: an official subset (Stage 3: the first N official rows) must declare rows.limit == expected_rows")\n'),
   ('    else:\n        write_json_atomic(path, obj)\n\n\n# ---------------------------------------------------------------------------\ndef episode_diagnostics(',
    '    else:\n        write_json_atomic(path, obj)\n\n\n'
    'def protocol_record(cfg: dict) -> dict:\n'
    '    """The frozen PROTOCOL; plus the s3 entry when a condition runs under s3 (v1/v2-only configs write PROTOCOL unchanged)."""\n'
    '    if any(protocol_of(cfg, c) == "s3" for c in conditions_of(cfg)):\n'
    '        p = dict(PROTOCOL)\n'
    '        p["protocols"] = dict(PROTOCOL["protocols"], s3=protocol_doc("movie"))\n'
    '        return p\n'
    '    return PROTOCOL\n\n\n# ---------------------------------------------------------------------------\ndef episode_diagnostics('),
   ('        cls = classify_question(g["text"], seen, protocol)\n',
    '        cls = classify_question_s3(g["text"], seen) if protocol == "s3" else classify_question(g["text"], seen, protocol)\n'),
   ('                      "prompt_tokens": g["prompt_tokens"], "new_tokens": g["new_tokens"], "truncated": g["truncated"]})\n',
    '                      "prompt_tokens": g["prompt_tokens"], "new_tokens": g["new_tokens"], "truncated": g["truncated"],\n'
    '                      **({k: cls[k] for k in ("s3_foreign_tags", "s3_foreign_chars", "s3_had_foreign")} if protocol == "s3" else {})})\n'),
   ('    fin = score_final(g["text"], env, protocol)\n',
    '    if protocol == "s3":\n'
    '        fin = score_final_movie_s3(g["text"], env)\n'
    '        fin = {("final_" + k if k.startswith("s3_") else k): v for k, v in fin.items()}\n'
    '    else:\n'
    '        fin = score_final(g["text"], env, protocol)\n'),
   ('    diag = episode_diagnostics(ep, turns, cfg["diagnostics"], protocol, beliefs)\n',
    '    diag = episode_diagnostics(ep, turns, cfg["diagnostics"], ("v2" if protocol == "s3" else protocol), beliefs)\n'),
   ('        write_or_check_frozen(os.path.join(root, "evaluation_protocol.json"), PROTOCOL, "evaluation_protocol")\n',
    '        write_or_check_frozen(os.path.join(root, "evaluation_protocol.json"), protocol_record(cfg), "evaluation_protocol")\n'),
  ]),
 ],
 "word": [
  (f"{ROOT}/word/hpc_bundle_word/evaluation/official/model_loader.py", [
   ('PROTOCOLS = ("v1", "v2")\n',
    'PROTOCOLS = ("v1", "v2", "s3")   # s3 = the Stage-3 cross-task protocol (s3_protocol.py): foreign scratchpad tags stripped, v2 path\n'),
   ('def protocol_of(cfg: dict, condition: str) -> str:\n'
    '    """\'v1\' (candidates scratchpad / action-only / base) or \'v2\' (letter-level scratchpad: feedback + check + spelled candidates)."""\n'
    '    return "v1" if is_base(cfg, condition) else student_info(cfg, condition)["protocol"]\n',
    'def protocol_of(cfg: dict, condition: str) -> str:\n'
    '    """\'v1\' (candidates scratchpad / action-only / base) or \'v2\' (letter-level scratchpad: feedback + check + spelled candidates);\n'
    '    a base-like condition uses cfg[\'base_protocol\'] (default \'v1\'; Stage 3 sets \'s3\')."""\n'
    '    if is_base(cfg, condition):\n'
    '        p = str(cfg.get("base_protocol", "v1"))\n'
    '        assert p in PROTOCOLS, f"base_protocol {p!r} not in {PROTOCOLS}"\n'
    '        return p\n'
    '    return student_info(cfg, condition)["protocol"]\n'),
  ]),
  (f"{ROOT}/word/hpc_bundle_word/evaluation/official/evaluate_official_word.py", [
   ('from stage1_word_guess.feedback import wordle_feedback  # noqa: E402\n',
    'from stage1_word_guess.feedback import wordle_feedback  # noqa: E402\n' + S3_IMPORT_W),
   ('CODE_FILES = ("interactive_environment.py", "model_loader.py", "metrics.py", "evaluate_official_word.py", "compare_multi_conditions.py",\n'
    '              "report_multi_evaluation.py")\n',
    'CODE_FILES = ("interactive_environment.py", "model_loader.py", "metrics.py", "evaluate_official_word.py", "compare_multi_conditions.py",\n'
    '              "report_multi_evaluation.py", "s3_protocol.py")\n'),
   ('    d = cfg["decoding"]\n    if protocol == "v2":\n        if "max_new_tokens_v2" not in d:\n'
    '            raise RuntimeError("STOP: a protocol-v2 condition needs decoding.max_new_tokens_v2")\n        return int(d["max_new_tokens_v2"])\n    return int(d["max_new_tokens"])\n',
    '    d = cfg["decoding"]\n    if protocol == "v2":\n        if "max_new_tokens_v2" not in d:\n'
    '            raise RuntimeError("STOP: a protocol-v2 condition needs decoding.max_new_tokens_v2")\n        return int(d["max_new_tokens_v2"])\n'
    '    if protocol == "s3":\n        if "max_new_tokens_s3" not in d:\n'
    '            raise RuntimeError("STOP: a protocol-s3 condition needs decoding.max_new_tokens_s3")\n        return int(d["max_new_tokens_s3"])\n'
    '    return int(d["max_new_tokens"])\n'),
   ('    else:\n        write_json_atomic(path, obj)\n\n\n# ---------------------------------------------------------------------------\ndef run_episode(',
    '    else:\n        write_json_atomic(path, obj)\n\n\n'
    'def protocol_record(cfg: dict) -> dict:\n'
    '    """The frozen PROTOCOL; plus the s3 entry when a condition runs under s3 (v1/v2-only configs write PROTOCOL unchanged)."""\n'
    '    if any(protocol_of(cfg, c) == "s3" for c in conditions_of(cfg)):\n'
    '        return dict(PROTOCOL, protocols={"v1": "candidates scratchpad / action-only (frozen)", "v2": "letter-level scratchpad (frozen)",\n'
    '                                         "s3": protocol_doc("word")})\n'
    '    return PROTOCOL\n\n\n# ---------------------------------------------------------------------------\ndef run_episode('),
   ('    env = LLMWordEnv(ep, MAX_TURNS, protocol)\n',
    '    env = make_word_env_s3(ep, MAX_TURNS) if protocol == "s3" else LLMWordEnv(ep, MAX_TURNS, protocol)\n'),
   ('        write_or_check_frozen(os.path.join(root, "evaluation_protocol.json"), PROTOCOL, "evaluation_protocol")\n',
    '        write_or_check_frozen(os.path.join(root, "evaluation_protocol.json"), protocol_record(cfg), "evaluation_protocol")\n'),
  ]),
 ],
}


def apply(task: str, dry: bool = False) -> int:
    n_applied = 0
    for path, edits in PATCHES[task]:
        src = open(path).read()
        for old, new in edits:
            if src.count(new) == 1:
                continue                                      # already applied (the new text may contain the old text)
            k = src.count(old)
            if k != 1:
                raise SystemExit(f"STOP: {path}: expected exactly one occurrence, found {k}:\n{old[:160]!r}")
            src = src.replace(old, new)
            assert src.count(new) == 1, (path, new[:120])
            n_applied += 1
        if not dry:
            with open(path, "w") as f:
                f.write(src)
        print(f"{'would patch' if dry else 'patched'} {path}: {len(edits)} edits ({n_applied} applied so far)")
    return n_applied


if __name__ == "__main__":
    task = sys.argv[1]
    dry = "--dry-run" in sys.argv
    n = apply(task, dry)
    print(f"{task}: {n} edits {'pending' if dry else 'applied'}")
