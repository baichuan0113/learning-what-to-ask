"""Reuse of completed official-300 conditions from an earlier run of the SAME frozen evaluator
(base-vs-ELBO+EIG plan section 28: reuse valid artifacts produced under the same evaluator/config hash).

    python eval_4cond/reuse_conditions.py --config evaluation/configs/official300_4cond.yaml --mode verify
    python eval_4cond/reuse_conditions.py --config ... --mode copy         [--report <json>]
    python eval_4cond/reuse_conditions.py --config ... --mode smoke-check  [--report <json>]

verify      every reuse condition of the source run is complete, was produced by byte-identical evaluator code, used the
            same official rows / prompt / base model / adapter weights / decoding config, is internally consistent
            (metrics.json == recomputed from the 300 episode files == trajectories.jsonl) and, when a cross-check run is
            configured, is row-for-row identical to it (every model output and scored field).
copy        verify, then copy <cond>/{episodes/, trajectories.jsonl, run_meta.json, metrics.json} into the new output dir
            and write <cond>/reuse_manifest.json (provenance + sha256 of every copied file).  Idempotent: an existing
            copy must be byte-identical to the source.  Never touches the source run.
smoke-check compare the fresh in-job smoke rows (<out>/smoke/<cond>/trajectories.jsonl) with the reused episodes of the
            same official rows: every model output and every scored field must be identical (deterministic greedy).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
EVAL = os.path.join(BUNDLE, "evaluation")
for p in (HERE, BUNDLE, EVAL):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MTP_OFFLINE", "1")

import yaml  # noqa: E402

from interactive_environment import EXPECTED_ROWS, QUERY_BUDGET, SCHEMA_VERSION, sha256_file  # noqa: E402
from metrics import INVENTORIES, per_inventory  # noqa: E402
from model_loader import resolve, student_info  # noqa: E402

REUSE_SCHEMA = "circuit_llm_eval_reuse_v1"
CODE_FILES = ("interactive_environment.py", "exact_eig_diagnostics.py", "model_loader.py", "metrics.py",
              "evaluate_official_circuit.py", "compare_multi_conditions.py", "report_multi_evaluation.py")
FROZEN_CODE = ("sft_format.py", "circuit_hypotheses.py", "circuit_validation.py")
COPIED_FILES = ("trajectories.jsonl", "run_meta.json", "metrics.json")       # metrics.json last = completion marker
# fields compared row for row (model outputs + every scored quantity); CORE_* must exist in both records
TURN_FIELDS = ("raw_model_output", "parsed_query", "action_id", "valid", "repeated", "environment_answer", "feedback",
               "exact_selected_eig", "exact_max_eig", "eig_regret", "eig_optimal", "n_tied_optimal_actions",
               "version_space_before", "version_space_after", "prompt_tokens", "new_tokens", "truncated")
CORE_TURN_FIELDS = ("raw_model_output", "parsed_query", "action_id", "valid", "repeated", "environment_answer")
FINAL_FIELDS = ("official_row_idx", "inventory", "theta_star", "raw_final_output", "parsed_final_guess",
                "final_parse_success", "success_at_18", "bit_accuracy_at_18", "version_space_size_final",
                "final_prompt_tokens", "final_new_tokens", "final_truncated")
CORE_FINAL_FIELDS = ("official_row_idx", "theta_star", "raw_final_output", "success_at_18", "bit_accuracy_at_18")


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def read_jsonl(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def current_code_hashes() -> dict:
    return {"code_sha256": {f: sha256_file(os.path.join(EVAL, f)) for f in CODE_FILES},
            "reused_frozen_code_sha256": {f: sha256_file(os.path.join(BUNDLE, f)) for f in FROZEN_CODE}}


def reuse_spec(cfg: dict) -> dict:
    r = cfg.get("reuse") or {}
    return {"source_dir": resolve(r["source_dir"]) if r.get("source_dir") else None,
            "conditions": list(r.get("conditions") or []),
            "cross_check_dir": resolve(r["cross_check_dir"]) if r.get("cross_check_dir") else None}


def load_episode_records(cond_dir: str, cond: str):
    """All episode files of one condition, validated and sorted by official row; raises on any invalid file."""
    d = os.path.join(cond_dir, "episodes")
    if not os.path.isdir(d):
        raise RuntimeError(f"no episodes dir in {cond_dir}")
    recs = []
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".json"):
            continue
        r = load_json(os.path.join(d, fn))
        if not (isinstance(r, dict) and r.get("schema_version") == SCHEMA_VERSION and r.get("model_condition") == cond
                and len(r.get("turns", [])) == QUERY_BUDGET):
            raise RuntimeError(f"invalid episode file {fn} in {cond_dir}")
        recs.append(r)
    recs.sort(key=lambda r: r["official_row_idx"])
    return recs


def first_difference(a: dict, b: dict):
    """None if the two records agree on every model output / scored field present in both, else a label."""
    row = a.get("official_row_idx")
    for f in FINAL_FIELDS:
        if f in a and f in b:
            if a[f] != b[f]:
                return f"row {row}: {f}"
        elif f in CORE_FINAL_FIELDS:
            return f"row {row}: {f} missing"
    ta, tb = a.get("turns", []), b.get("turns", [])
    if len(ta) != len(tb):
        return f"row {row}: n_turns {len(ta)} vs {len(tb)}"
    for t, (x, y) in enumerate(zip(ta, tb), 1):
        for f in TURN_FIELDS:
            if f in x and f in y:
                if x[f] != y[f]:
                    return f"row {row}: turn {t} {f}"
            elif f in CORE_TURN_FIELDS:
                return f"row {row}: turn {t} {f} missing"
    return None


def rows_identical(a_recs, b_recs):
    """(all identical?, list of first differences) for two row-sorted record lists."""
    if [r["official_row_idx"] for r in a_recs] != [r["official_row_idx"] for r in b_recs]:
        return False, ["row id sets differ"]
    diffs = [d for d in (first_difference(a, b) for a, b in zip(a_recs, b_recs)) if d]
    return not diffs, diffs


def verify_source(cfg: dict, cond: str, src_root: str | None = None, cross_root: str | None = None) -> dict:
    """name -> {ok, detail}; the condition may be reused iff every entry is ok."""
    spec = reuse_spec(cfg)
    src_root = src_root or spec["source_dir"]
    cross_root = spec["cross_check_dir"] if cross_root is None else (cross_root or None)
    C = {}

    def check(name, ok, detail=""):
        C[name] = {"ok": bool(ok), "detail": str(detail)}

    check("source run complete (overall_results.json)", os.path.exists(os.path.join(src_root, "overall_results.json")), src_root)
    h = load_json(os.path.join(src_root, "frozen_input_hashes.json"), {}) or {}
    check("same official manifest hash", h.get("official_manifest_file_sha256") == cfg["expected_manifest_file_sha256"],
          str(h.get("official_manifest_file_sha256"))[:16])
    check("same prompt template hash", h.get("prompt_template_sha256") == cfg["expected_prompt_template_sha256"],
          str(h.get("prompt_template_sha256"))[:16])
    check("same base model", h.get("base_model") == cfg["base_model"], str(h.get("base_model")))
    cur = current_code_hashes()
    diff = sorted(f for f in CODE_FILES if (h.get("code_sha256") or {}).get(f) != cur["code_sha256"][f])
    check("byte-identical evaluator code (7 files)", not diff, "all equal" if not diff else "differs: " + ", ".join(diff))
    diff = sorted(f for f in FROZEN_CODE if (h.get("reused_frozen_code_sha256") or {}).get(f) != cur["reused_frozen_code_sha256"][f])
    check("byte-identical frozen parser / hypothesis code", not diff, "all equal" if not diff else "differs: " + ", ".join(diff))
    if cond == "base":
        check("base carries no adapter (source and this config)", cond not in (h.get("students") or {}) and student_info(cfg, cond) is None)
    else:
        s = student_info(cfg, cond)
        sha_m = sha256_file(os.path.join(s["adapter"], "adapter_model.safetensors"))
        sha_c = sha256_file(os.path.join(s["adapter"], "adapter_config.json"))
        hs = (h.get("students") or {}).get(cond) or {}
        check("same adapter weights (sha256)", hs.get("adapter_model_sha256") == sha_m, f"{sha_m[:16]}… vs source {str(hs.get('adapter_model_sha256'))[:16]}…")
        check("same adapter config (sha256)", hs.get("adapter_config_sha256") == sha_c, sha_c[:16])
    cd = os.path.join(src_root, cond)
    rm = load_json(os.path.join(cd, "run_meta.json"), {}) or {}
    check("source run_meta: this condition, full mode", rm.get("condition") == cond and rm.get("mode") == "full",
          f"condition={rm.get('condition')} mode={rm.get('mode')} slurm={rm.get('slurm_job_id')}")
    check("same decoding config", rm.get("decoding") == cfg["decoding"], json.dumps(rm.get("decoding"), sort_keys=True)[:120])
    check("adapter attached iff student", rm.get("adapter_attached") == (cond != "base"), str(rm.get("adapter_attached")))
    recs = None
    try:
        recs = load_episode_records(cd, cond)
        ok = [r["official_row_idx"] for r in recs] == list(range(EXPECTED_ROWS))
        check(f"{EXPECTED_ROWS} valid episode files (rows 0..{EXPECTED_ROWS - 1})", ok, f"{len(recs)} files")
        if not ok:
            recs = None
    except Exception as e:
        check(f"{EXPECTED_ROWS} valid episode files (rows 0..{EXPECTED_ROWS - 1})", False, repr(e))
    traj = read_jsonl(os.path.join(cd, "trajectories.jsonl"))
    if recs is not None and traj is not None:
        traj_sorted = sorted(traj, key=lambda r: r["official_row_idx"])
        check("trajectories.jsonl == episode files", traj_sorted == recs, f"{len(traj)} rows")
    else:
        check("trajectories.jsonl == episode files", False, "missing")
    m = load_json(os.path.join(cd, "metrics.json"), {}) or {}
    if recs is not None:
        pi = per_inventory(recs)
        same = m.get("overall") == pi["overall"] and all(m.get(inv) == pi.get(inv) for inv in INVENTORIES)
        check("metrics.json == recomputed from the episode files (overall + per inventory)", same,
              f"Success@18 {m.get('overall', {}).get('success_at_18')} BitAcc {round(m.get('overall', {}).get('bit_accuracy_at_18', -1), 4)}")
    else:
        check("metrics.json == recomputed from the episode files (overall + per inventory)", False, "no records")
    if cross_root:
        xd = os.path.join(cross_root, cond)
        xm = load_json(os.path.join(xd, "metrics.json"), {}) or {}
        check("cross-check run: same overall metrics", bool(m) and xm.get("overall") == m.get("overall"),
              f"{cross_root} (slurm {(xm.get('run_meta') or {}).get('slurm_job_id')})")
        xt = read_jsonl(os.path.join(xd, "trajectories.jsonl"))
        if recs is not None and xt:
            ident, diffs = rows_identical(recs, sorted(xt, key=lambda r: r["official_row_idx"]))
            check("cross-check run: row-for-row identical model outputs and scores", ident,
                  "all 300 rows identical" if ident else "; ".join(diffs[:5]))
        else:
            check("cross-check run: row-for-row identical model outputs and scores", False, "missing trajectories")
    return C


def all_ok(checks: dict) -> bool:
    return all(v["ok"] for v in checks.values())


def copy_condition(cfg: dict, cond: str, dst_root: str | None = None, src_root: str | None = None, checks: dict | None = None) -> dict:
    """Copy one verified condition into the new output dir; idempotent; returns the reuse manifest."""
    spec = reuse_spec(cfg)
    src_root = src_root or spec["source_dir"]
    dst_root = dst_root or resolve(cfg["output_dir"])
    src, dst = os.path.join(src_root, cond), os.path.join(dst_root, cond)
    ep_files = sorted(f for f in os.listdir(os.path.join(src, "episodes")) if f.endswith(".json"))
    rel = [os.path.join("episodes", f) for f in ep_files] + list(COPIED_FILES)
    man_path = os.path.join(dst, "reuse_manifest.json")
    if os.path.exists(os.path.join(dst, "metrics.json")):
        bad = [f for f in rel if not os.path.exists(os.path.join(dst, f)) or sha256_file(os.path.join(dst, f)) != sha256_file(os.path.join(src, f))]
        if bad or not os.path.exists(man_path):
            raise RuntimeError(f"STOP: {dst} holds a completed condition that is NOT a byte-identical reuse copy of {src}: {bad[:3]}")
        return load_json(man_path)
    if os.path.isdir(dst) and any(fn != "episodes" or os.listdir(os.path.join(dst, "episodes")) for fn in os.listdir(dst)):
        raise RuntimeError(f"STOP: {dst} exists with partial content that is not a reuse copy; refusing to overwrite")
    os.makedirs(os.path.join(dst, "episodes"), exist_ok=True)
    copied = {}
    for f in rel:                                        # metrics.json is copied last (completion marker)
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
        copied[f] = sha256_file(os.path.join(dst, f))
    rm = load_json(os.path.join(src, "run_meta.json"), {}) or {}
    manifest = {"schema_version": REUSE_SCHEMA, "condition": cond, "source_dir": src_root,
                "source_slurm_job_id": rm.get("slurm_job_id"), "source_started_utc": rm.get("started_utc"),
                "source_hostname": (rm.get("environment") or {}).get("hostname"),
                "cross_check_dir": spec["cross_check_dir"], "copied_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "copied_by_slurm_job_id": os.environ.get("SLURM_JOB_ID"), "n_files": len(copied), "copied_files_sha256": copied,
                "evaluator_code_sha256": current_code_hashes(), "verification": checks or {},
                "note": "episodes generated by the source run under byte-identical evaluator code; no model was re-run for this condition"}
    with open(man_path + ".tmp", "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(man_path + ".tmp", man_path)
    return manifest


def smoke_check(cfg: dict, cond: str, dst_root: str | None = None) -> dict:
    """Fresh smoke rows (<out>/smoke/<cond>/trajectories.jsonl) must equal the reused episodes of the same rows."""
    dst_root = dst_root or resolve(cfg["output_dir"])
    smoke = read_jsonl(os.path.join(dst_root, "smoke", cond, "trajectories.jsonl"))
    res = {"condition": cond, "n_smoke_rows": 0, "n_identical": 0, "mismatches": [], "status": "FAIL",
           "fields_compared": {"final": list(FINAL_FIELDS), "turn": list(TURN_FIELDS)},
           "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    if not smoke:
        res["mismatches"] = ["no smoke trajectories"]
    else:
        try:
            reused = {r["official_row_idx"]: r for r in load_episode_records(os.path.join(dst_root, cond), cond)}
        except Exception as e:
            reused, res["mismatches"] = {}, [repr(e)]
        res["n_smoke_rows"] = len(smoke)
        for s in smoke:
            r = reused.get(s["official_row_idx"])
            d = first_difference(s, r) if r is not None else f"row {s['official_row_idx']}: no reused episode"
            if d:
                res["mismatches"].append(d)
            else:
                res["n_identical"] += 1
        res["status"] = "PASS" if res["n_smoke_rows"] and not res["mismatches"] else "FAIL"
    if os.path.isdir(os.path.join(dst_root, cond)):
        with open(os.path.join(dst_root, cond, "reuse_smoke_check.json"), "w") as f:
            json.dump(res, f, indent=1)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", required=True, choices=["verify", "copy", "smoke-check"])
    ap.add_argument("--condition", default=None, help="one reuse condition (default: all listed under reuse.conditions)")
    ap.add_argument("--report", default=None, help="write the per-condition results as JSON")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    spec = reuse_spec(cfg)
    conds = [args.condition] if args.condition else spec["conditions"]
    if not conds or not spec["source_dir"]:
        print("nothing to reuse (no reuse block in the config)")
        return 0
    out, failed = {}, []
    for c in conds:
        if args.mode in ("verify", "copy"):
            checks = verify_source(cfg, c)
            for k, v in checks.items():
                print(f"[{'PASS' if v['ok'] else 'FAIL'}] {c}: {k} -- {v['detail']}")
            out[c] = {"verification": checks}
            if not all_ok(checks):
                failed.append(c)
                continue
            if args.mode == "copy":
                man = copy_condition(cfg, c, checks=checks)
                out[c]["reuse_manifest"] = {k: v for k, v in man.items() if k != "copied_files_sha256"}
                print(f"[COPY] {c}: {man['n_files']} files from {man['source_dir']} (source slurm {man['source_slurm_job_id']})")
        else:
            res = smoke_check(cfg, c)
            out[c] = res
            print(f"[{res['status']}] {c}: {res['n_identical']}/{res['n_smoke_rows']} fresh smoke rows identical to the reused rows"
                  + ("" if not res["mismatches"] else " -- " + "; ".join(res["mismatches"][:5])))
            if res["status"] != "PASS":
                failed.append(c)
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w") as f:
            json.dump({"mode": args.mode, "config": os.path.abspath(args.config), "results": out, "failed": failed}, f, indent=1)
    print(("OK" if not failed else "FAILED: " + ", ".join(failed)) + f" ({args.mode})")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
