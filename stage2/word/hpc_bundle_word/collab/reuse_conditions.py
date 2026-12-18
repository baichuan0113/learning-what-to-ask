"""Reuse the finished job-2 evaluation of the conditions that a job-3 config lists again: verify the source run, copy its
per-episode outputs into the new output dir (make_tasks then skips those conditions and compare_multi_conditions pairs every
condition on the same rows), and check that the new run's smoke rows reproduce the reused episodes bit-exactly.

    python collab/reuse_conditions.py --config evaluation/official/configs/official400_7cond.yaml --mode verify
    python collab/reuse_conditions.py --config <yaml> --mode copy          # verifies first; idempotent (byte-identical files are fine)
    python collab/reuse_conditions.py --config <yaml> --mode smoke-check   # after the smoke phase of the new run

The config's `reuse:` block names the source dir and the reused conditions (every other top-level key is the evaluator's).
verify (hard unless noted):
  * source dir complete (overall_results.json + frozen_input_hashes.json); the new output dir holds no overall_results.json;
  * rows spec / expected_rows / official manifest hash / prompt template hash / base model / decoding block / max_turns equal
    between the source run and the new config; the reused frozen code (sft_format, common, feedback, eig, prompt, ...) and the
    environment + scorer files (interactive_environment.py, metrics.py) unchanged since the source run; other evaluator code files
    that changed (Stage-3 s3/c protocol additions, v1/v2 paths untouched) -> WARN recorded in the reuse manifest;
  * per condition: run_meta.mode == "full", .condition == cond, .protocol == the new config's protocol; metrics.json present
    (finalized); trajectories.jsonl row_idx == range(N), row_sha256 == the rows the new config resolves, model_condition and
    protocol per record, every record complete (evaluate_official_word.record_complete); episodes/row_0000..row_{N-1}.json present,
    parseable and equal to the trajectory record; the adapter sha256s recorded in the source frozen_input_hashes.json equal the
    current sha256 of the adapter files the new config points to (the base has none).
copy: episodes/, trajectories.jsonl, run_meta.json, metrics.json (last) -> <output_dir>/<cond>/ + <cond>/reuse_manifest.json
  (source, files + sha256s, timestamp).  Existing byte-identical files are fine; anything else STOPs.
smoke-check: <output_dir>/smoke/<cond>/trajectories.jsonl (rows 0..rows_per_condition-1) vs the reused episodes of the same
  row_idx on per-turn raw_model_output / parsed_attempt / valid / feedback_text and on attempts / solved / number of turns; the
  result goes to <output_dir>/<cond>/reuse_smoke_check.json; any mismatch -> exit 1 (greedy decoding on the same GPU class
  reproduced the job-2 rows bit-exactly, so a mismatch means the reuse is invalid).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
EVAL_DIR = os.path.join(BUNDLE, "evaluation", "official")
for p in (EVAL_DIR, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
from evaluate_official_word import record_complete  # noqa: E402  (the evaluator's own completeness predicate)
from interactive_environment import load_episodes, prompt_info_frozen, resolve, sha256_file  # noqa: E402
from model_loader import conditions_of, is_base, protocol_of, student_info  # noqa: E402
from stage2_word_guess.common import MAX_TURNS, copy_file_atomic, relpath, write_json_atomic  # noqa: E402

REUSE_SCHEMA = "word_eval_reuse_v1"
HARD_CODE_FILES = ("interactive_environment.py", "metrics.py")        # environment + scorer: must be unchanged since the source run
COND_FILES = ("trajectories.jsonl", "run_meta.json", "metrics.json")   # copied after episodes/, metrics.json last
TURN_FIELDS = ("raw_model_output", "parsed_attempt", "valid", "feedback_text")
EPISODE_FIELDS = ("attempts", "solved")
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")


def log(msg: str) -> None:
    print(f"[reuse {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def episode_file(cond_dir: str, row_idx: int) -> str:
    return os.path.join(cond_dir, "episodes", f"row_{row_idx:04d}.json")


def read_jsonl(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def reuse_spec(cfg: dict) -> Tuple[str, List[str]]:
    r = cfg.get("reuse")
    if not r or "source_dir" not in r or not r.get("conditions"):
        raise RuntimeError("STOP: the config has no `reuse:` block with source_dir + conditions")
    conds = list(r["conditions"])
    all_conds = conditions_of(cfg)
    unknown = [c for c in conds if c not in all_conds]
    if unknown or len(set(conds)) != len(conds):
        raise RuntimeError(f"STOP: reuse.conditions {conds} must be distinct conditions of the config {all_conds}")
    return resolve(r["source_dir"]), conds


class Checks:
    def __init__(self):
        self.rows: List[Tuple[str, bool, str, bool]] = []
        self.hard_fail: List[str] = []
        self.warn: List[str] = []

    def add(self, name: str, ok: bool, detail: str = "", hard: bool = True) -> None:
        self.rows.append((name, bool(ok), str(detail), hard))
        tag = "PASS" if ok else ("FAIL" if hard else "WARN")
        if not ok:
            (self.hard_fail if hard else self.warn).append(name)
        print(f"  [{tag}] {name}: {detail}", flush=True)

    @property
    def ok(self) -> bool:
        return not self.hard_fail


def verify(cfg: dict) -> Tuple[bool, dict]:
    """Every check of the module docstring; returns (ok, report) and prints one line per check."""
    C = Checks()
    src, conds = reuse_spec(cfg)
    new_out = resolve(cfg["output_dir"])
    N = int(cfg["expected_rows"])
    log(f"verify: {len(conds)} conditions from {relpath(src)} -> {relpath(new_out)}")
    for fn in ("overall_results.json", "frozen_input_hashes.json"):
        C.add(f"source complete: {fn}", os.path.exists(os.path.join(src, fn)), relpath(os.path.join(src, fn)))
    C.add("new output dir not completed", not os.path.exists(os.path.join(new_out, "overall_results.json")), relpath(new_out))
    if C.hard_fail:
        return False, {"checks": C.rows, "hard_fail": C.hard_fail, "warn": C.warn}
    srch = json.load(open(os.path.join(src, "frozen_input_hashes.json")))
    # ---- run-level equality between the source run and the new config
    C.add("rows spec equal", srch.get("rows") == dict(cfg["rows"]) and int(srch.get("expected_rows", -1)) == N, f"{cfg['rows']} / {N} rows")
    man_now = sha256_file(resolve(cfg["official_manifest"]))
    C.add("official manifest hash equal", srch.get("official_manifest_file_sha256") == cfg["expected_manifest_file_sha256"] == man_now, man_now[:16])
    tpl = prompt_info_frozen()["template_sha256"]
    C.add("prompt template hash equal", srch.get("prompt_template_sha256") == cfg["expected_prompt_template_sha256"] == tpl, tpl[:16])
    C.add("base model equal", srch.get("base_model") == cfg["base_model"], str(cfg["base_model"]))
    C.add("decoding block equal", srch.get("decoding") == cfg["decoding"], json.dumps(cfg["decoding"], sort_keys=True)[:120] + "...")
    C.add("max_turns equal", int(srch.get("max_turns", -1)) == int(cfg["max_turns"]) == MAX_TURNS, str(MAX_TURNS))
    changed = [f for f, d in srch.get("reused_frozen_code_sha256", {}).items() if not os.path.exists(os.path.join(BUNDLE, f)) or sha256_file(os.path.join(BUNDLE, f)) != d]
    C.add("reused frozen code unchanged (sft_format, common, feedback, eig, prompt, ...)", not changed, f"{len(srch.get('reused_frozen_code_sha256', {}))} files" if not changed else f"CHANGED {changed}")
    code_changed = [f for f, d in srch.get("code_sha256", {}).items() if not os.path.exists(os.path.join(EVAL_DIR, f)) or sha256_file(os.path.join(EVAL_DIR, f)) != d]
    hard_changed = [f for f in code_changed if f in HARD_CODE_FILES]
    C.add("environment + scorer code unchanged (interactive_environment.py, metrics.py)", not hard_changed, "unchanged" if not hard_changed else f"CHANGED {hard_changed}")
    soft_changed = [f for f in code_changed if f not in HARD_CODE_FILES]
    C.add("other evaluator code unchanged since the source run", not soft_changed,
          "unchanged" if not soft_changed else f"changed since the source run: {soft_changed} (Stage-3 protocol additions; smoke-check is the empirical guard)", hard=False)
    src_conds = list(srch.get("conditions", []))
    C.add("source run lists every reused condition", all(c in src_conds for c in conds), f"source {src_conds}")
    # ---- per condition
    episodes = load_episodes(cfg)
    assert len(episodes) == N
    adapters: Dict[str, dict] = {}
    for c in conds:
        proto = protocol_of(cfg, c)
        cdir = os.path.join(src, c)
        C.add(f"{c}: source protocol equal", srch.get("protocols", {}).get(c) == proto, proto)
        meta_p, metrics_p, traj_p = (os.path.join(cdir, fn) for fn in COND_FILES[1:] + COND_FILES[:1])
        if not (os.path.exists(meta_p) and os.path.exists(metrics_p) and os.path.exists(traj_p)):
            C.add(f"{c}: run_meta.json, metrics.json, trajectories.jsonl present", False, relpath(cdir))
            continue
        meta = json.load(open(meta_p))
        C.add(f"{c}: run_meta mode full / condition / protocol / rows", meta.get("mode") == "full" and meta.get("condition") == c and meta.get("protocol") == proto
              and meta.get("rows") == dict(cfg["rows"]) and int(meta.get("expected_rows", -1)) == N,
              f"mode={meta.get('mode')} condition={meta.get('condition')} protocol={meta.get('protocol')} slurm {meta.get('slurm_job_id')} started {meta.get('started_utc')}")
        metrics = json.load(open(metrics_p))
        C.add(f"{c}: metrics.json finalized for {N} rows", metrics.get("condition") == c and int(metrics.get("overall", {}).get("n_episodes", -1)) == N,
              f"mean attempts {metrics.get('overall', {}).get('mean_attempts')}")
        traj = sorted(read_jsonl(traj_p), key=lambda r: r["row_idx"])
        idx_ok = [r["row_idx"] for r in traj] == list(range(N))
        C.add(f"{c}: trajectories.jsonl row_idx == range({N})", idx_ok, f"{len(traj)} records")
        if idx_ok:
            C.add(f"{c}: trajectory rows == the rows this config resolves (row_sha256)", all(r["row_sha256"] == e["row_sha256"] for r, e in zip(traj, episodes)), "row_sha256 pairing")
            C.add(f"{c}: every trajectory record complete, condition and protocol", all(record_complete(r, c) and r.get("protocol") == proto for r in traj), "record_complete + protocol")
            bad_eps = []
            for r, e in zip(traj, episodes):
                p = episode_file(cdir, e["row_idx"])
                try:
                    with open(p) as f:
                        rec = json.load(f)
                    if rec != r:
                        bad_eps.append(f"row_{e['row_idx']:04d} != trajectory record")
                except Exception as ex:  # noqa: BLE001
                    bad_eps.append(f"row_{e['row_idx']:04d}: {ex!r}")
            C.add(f"{c}: episodes/row_0000..row_{N - 1:04d}.json present, parseable, equal to the trajectory", not bad_eps, f"{N} files" if not bad_eps else f"{bad_eps[:3]} ({len(bad_eps)} total)")
        if is_base(cfg, c):
            C.add(f"{c}: base condition (no adapter) in source and new config", c not in srch.get("students", {}) and meta.get("adapter_attached") is False, "no adapter")
            continue
        s = student_info(cfg, c)
        rec = srch.get("students", {}).get(c)
        present = all(os.path.exists(os.path.join(s["adapter"], fn)) for fn in ADAPTER_FILES)
        if rec is None or not present:
            C.add(f"{c}: adapter sha256 equals the source run's adapter", False, f"source record {'present' if rec else 'MISSING'}; adapter files {'present' if present else 'MISSING'} at {relpath(s['adapter'])}")
            continue
        now = {fn: sha256_file(os.path.join(s["adapter"], fn)) for fn in ADAPTER_FILES}
        same = now["adapter_model.safetensors"] == rec.get("adapter_model_sha256") and now["adapter_config.json"] == rec.get("adapter_config_sha256")
        C.add(f"{c}: adapter sha256 equals the source run's adapter", same, f"{now['adapter_model.safetensors'][:16]}... at {relpath(s['adapter'])}")
        C.add(f"{c}: adapter path equals the source run's path", os.path.realpath(s["adapter"]) == os.path.realpath(rec.get("adapter_path", "")),
              rec.get("adapter_path", ""), hard=False)
        adapters[c] = {"adapter_path": s["adapter"], **{f"{'adapter_model' if fn.endswith('.safetensors') else 'adapter_config'}_sha256": h for fn, h in now.items()}}
    report = {"schema_version": REUSE_SCHEMA, "source_dir": relpath(src), "output_dir": relpath(new_out), "conditions": conds, "n_rows": N,
              "source_frozen_input_hashes_sha256": sha256_file(os.path.join(src, "frozen_input_hashes.json")),
              "source_overall_results_sha256": sha256_file(os.path.join(src, "overall_results.json")),
              "evaluator_code_changed_since_source": code_changed, "adapters": adapters,
              "checks": [{"name": n, "status": "PASS" if ok else ("FAIL" if hard else "WARN"), "detail": d} for n, ok, d, hard in C.rows],
              "hard_fail": C.hard_fail, "warn": C.warn}
    log(("REUSE VERIFY OK" if C.ok else "STOP: REUSE VERIFY FAILED") + f": {len(conds)} conditions, {len(C.hard_fail)} hard failures, {len(C.warn)} warnings")
    return C.ok, report


def copy(cfg: dict) -> int:
    ok, report = verify(cfg)
    if not ok:
        return 1
    src, conds = reuse_spec(cfg)
    new_out = resolve(cfg["output_dir"])
    N = int(cfg["expected_rows"])
    for c in conds:
        sdir, ddir = os.path.join(src, c), os.path.join(new_out, c)
        rels = [os.path.join("episodes", f"row_{i:04d}.json") for i in range(N)] + list(COND_FILES)
        conflicts, copied, identical, files = [], 0, 0, {}
        for rel in rels:
            sp, dp = os.path.join(sdir, rel), os.path.join(ddir, rel)
            h = sha256_file(sp)
            files[rel] = h
            if os.path.exists(dp):
                if sha256_file(dp) == h:
                    identical += 1
                    continue
                conflicts.append(rel)
        if conflicts:
            raise RuntimeError(f"STOP: {relpath(ddir)} already holds {len(conflicts)} file(s) that differ from the source (first {conflicts[:3]}); "
                               "the new output dir must not mix a fresh run with reused episodes")
        for rel in rels:                                   # episodes first, metrics.json last (a partial copy has no metrics.json)
            dp = os.path.join(ddir, rel)
            if not os.path.exists(dp):
                copy_file_atomic(os.path.join(sdir, rel), dp)
                copied += 1
        man = {"schema_version": REUSE_SCHEMA, "condition": c, "source_dir": relpath(sdir), "target_dir": relpath(ddir), "n_rows": N,
               "n_files": len(files), "files_copied_now": copied, "files_already_identical": identical, "files": files,
               "adapter": report["adapters"].get(c), "source_frozen_input_hashes_sha256": report["source_frozen_input_hashes_sha256"],
               "source_overall_results_sha256": report["source_overall_results_sha256"],
               "evaluator_code_changed_since_source": report["evaluator_code_changed_since_source"], "verify_warnings": report["warn"],
               "copied_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "hostname": os.uname().nodename}
        write_json_atomic(os.path.join(ddir, "reuse_manifest.json"), man)
        log(f"copy {c}: {copied} files copied, {identical} already identical -> {relpath(ddir)}")
    log(f"REUSE COPY OK: {len(conds)} conditions -> {relpath(new_out)}")
    return 0


def _short(x, n: int = 80) -> str:
    s = repr(x)
    return s if len(s) <= n else s[:n] + "..."


def smoke_check(cfg: dict) -> int:
    src, conds = reuse_spec(cfg)
    new_out = resolve(cfg["output_dir"])
    n_smoke = int(cfg["smoke"]["rows_per_condition"])
    any_fail = False
    for c in conds:
        traj_p = os.path.join(new_out, "smoke", c, "trajectories.jsonl")
        res = {"schema_version": REUSE_SCHEMA, "condition": c, "smoke_trajectories": relpath(traj_p), "reference_dir": relpath(os.path.join(src, c)),
               "turn_fields": list(TURN_FIELDS), "episode_fields": list(EPISODE_FIELDS), "rows_compared": [], "mismatches": [],
               "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        if not os.path.exists(traj_p):
            res["mismatches"].append(f"missing {relpath(traj_p)} (smoke phase not run for {c})")
        else:
            smoke = sorted(read_jsonl(traj_p), key=lambda r: r["row_idx"])
            if len(smoke) < n_smoke:
                res["mismatches"].append(f"{len(smoke)} smoke records, expected {n_smoke}")
            for s in smoke:
                i = int(s["row_idx"])
                res["rows_compared"].append(i)
                ref_p = episode_file(os.path.join(src, c), i)
                if not os.path.exists(ref_p):
                    res["mismatches"].append(f"row {i}: reference episode missing ({relpath(ref_p)})")
                    continue
                ref = json.load(open(ref_p))
                for k in EPISODE_FIELDS:
                    if s.get(k) != ref.get(k):
                        res["mismatches"].append(f"row {i}: {k} smoke={_short(s.get(k))} reused={_short(ref.get(k))}")
                if len(s.get("turns", [])) != len(ref.get("turns", [])):
                    res["mismatches"].append(f"row {i}: {len(s.get('turns', []))} smoke turns vs {len(ref.get('turns', []))} reused turns")
                for ts, tr in zip(s.get("turns", []), ref.get("turns", [])):
                    for k in TURN_FIELDS:
                        if ts.get(k) != tr.get(k):
                            res["mismatches"].append(f"row {i} turn {ts.get('turn')}: {k} smoke={_short(ts.get(k))} reused={_short(tr.get(k))}")
        res["status"] = "PASS" if not res["mismatches"] else "FAIL"
        any_fail |= res["status"] != "PASS"
        write_json_atomic(os.path.join(new_out, c, "reuse_smoke_check.json"), res)
        log(f"smoke-check {c}: {res['status']} rows {res['rows_compared']}" + ("" if not res["mismatches"] else f"; {len(res['mismatches'])} mismatches, first: {res['mismatches'][0]}"))
    log("REUSE SMOKE-CHECK OK: the new run reproduces the reused episodes on the smoke rows" if not any_fail
        else "STOP: REUSE SMOKE-CHECK FAILED -- the new run does not reproduce the reused episodes; the reuse is invalid")
    return 1 if any_fail else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", required=True, choices=["verify", "copy", "smoke-check"])
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    if args.mode == "verify":
        ok, report = verify(cfg)
        out = resolve(cfg["output_dir"])
        if os.path.isdir(out) and not os.path.exists(os.path.join(out, "overall_results.json")):   # in-job: the sbatch created <out>/logs
            write_json_atomic(os.path.join(out, "logs", "reuse_verify.json"), report)
        return 0 if ok else 1
    if args.mode == "copy":
        return copy(cfg)
    return smoke_check(cfg)


if __name__ == "__main__":
    sys.exit(main())
