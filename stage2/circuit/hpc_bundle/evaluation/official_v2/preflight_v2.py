"""Preflight of a v2 evaluation config (gate on synthetic rows or the official 300): frozen lists verify, manifest / prompt
hashes, rows spec, adapters + hash files + COMPLETE training reports, v1/v2 consistency of each student's training config,
decoding budgets, base model cached, output dir new.  Writes a markdown report; exit 0 iff READY.

    python evaluation/official_v2/preflight_v2.py --config <yaml> --report <md> [--allow-pending-adapters] [--allow-partial-smoke]
        [--require-gate-pass <gate output dir>]
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (BUNDLE, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from loader_v2 import budgets_of, conditions_of, prompt_dir_of, protocol_of, resolve, sha256_file, student_info  # noqa: E402


class Pre:
    def __init__(self):
        self.rows, self.hard_fail = [], False

    def add(self, name, ok, detail="", hard=True):
        self.rows.append((name, bool(ok), str(detail)))
        if hard and not ok:
            self.hard_fail = True
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def verify_list(path: str) -> dict:
    bad, n = [], 0
    if not os.path.exists(path):
        return {"n": 0, "bad": [f"<missing list {path}>"]}
    for line in open(path):
        if not line.strip():
            continue
        d, rel = line.rstrip("\n").split("  ", 1)
        n += 1
        p = rel if os.path.isabs(rel) else os.path.join(BUNDLE, rel)
        if not os.path.exists(p) or sha256_file(p) != d:
            bad.append(rel)
    return {"n": n, "bad": bad}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--allow-pending-adapters", action="store_true", dest="allow_pending")
    ap.add_argument("--allow-partial-smoke", action="store_true", dest="allow_partial_smoke")
    ap.add_argument("--require-gate-pass", default=None, dest="gate_dir")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    P = Pre()
    print(f"preflight (v2 evaluator) for {cfg['experiment_name']}", flush=True)
    conds = conditions_of(cfg)
    for lst in cfg["frozen_sha256_lists"]:
        v = verify_list(resolve(lst))
        P.add(f"Frozen list verifies: {os.path.basename(lst)}", not v["bad"], f"{v['n']} files" if not v["bad"] else f"MISMATCH {v['bad'][:4]}")
    P.add("Official manifest hash", sha256_file(resolve(cfg["official_manifest"])) == cfg["expected_manifest_file_sha256"], cfg["official_manifest"])
    from interactive_environment import prompt_info  # noqa: E402  (frozen v1 module in evaluation/)
    used = sorted({protocol_of(cfg, c) for c in conds})
    for p in used:
        pi = prompt_info(prompt_dir_of(cfg, p))
        P.add(f"Prompt template hash ({p})", pi["template_sha256"] == cfg["expected_prompt_template_sha256"][p], pi["template_sha256"][:16])
    r = cfg.get("rows", {"source": "official"})
    n_expected = int(cfg["expected_rows"])
    if r["source"] == "official":
        if r.get("stride") is not None:
            n_sel = len([i for i in range(300) if i % int(r["stride"]) == 0])
            P.add("Rows: official stratified subset (row_idx % stride == 0; 100 rows per inventory in the manifest)", n_expected == n_sel,
                  f"expected_rows={n_expected} stride={r['stride']} -> {n_sel} rows")
        else:
            lim = int(r.get("limit", 300))
            P.add("Rows: official (complete 300 or a declared first-N subset)", n_expected == lim and 0 < lim <= 300 and (lim == 300 or r.get("limit") is not None),
                  f"expected_rows={n_expected} limit={r.get('limit', 'none')}")
    else:
        st = os.path.join(resolve(r["bank_dir"]), "synthetic_test.jsonl")
        n_avail = sum(1 for l in open(st) if l.strip()) if os.path.exists(st) else 0
        P.add("Rows: synthetic_test subset", os.path.exists(st) and int(r.get("limit", n_avail)) == n_expected <= n_avail,
              f"{st}: {n_avail} rows available, limit {r.get('limit')} = expected {n_expected}")
        P.add("Gate rule present (pre-specified)", "gate" in cfg and cfg["gate"].get("primary") in conds, json.dumps(cfg.get("gate", {}).get("pairs")))
    d = cfg["decoding"]
    P.add("Decoding: greedy, batch 1", d["do_sample"] is False and d["num_beams"] == 1 and d["batch_size"] == 1, json.dumps({k: d[k] for k in ("do_sample", "num_beams", "batch_size", "dtype")}))
    for c in conds:
        try:
            b = budgets_of(cfg, c)
            P.add(f"Budgets for {c} ({protocol_of(cfg, c)})", b["query_max_new_tokens"] > 0 and b["final_max_new_tokens"] > 0, json.dumps(b))
        except Exception as e:  # noqa: BLE001
            P.add(f"Budgets for {c}", False, repr(e))
    try:
        from transformers import AutoConfig
        AutoConfig.from_pretrained(cfg["base_model"], local_files_only=True)
        P.add("Base model cached locally", True, cfg["base_model"])
    except Exception as e:  # noqa: BLE001
        P.add("Base model cached locally", False, repr(e))
    for c in conds:
        s = student_info(cfg, c)
        if s is None:
            continue
        proto = protocol_of(cfg, c)
        ad = s["adapter"]
        exists = os.path.exists(os.path.join(ad, "adapter_model.safetensors")) and os.path.exists(os.path.join(ad, "adapter_config.json"))
        if not exists and args.allow_pending:
            P.add(f"Adapter pending (allowed): {c}", True, ad, hard=False)
            continue
        P.add(f"Adapter files exist: {c}", exists, ad)
        if not exists:
            continue
        out_dir = os.path.dirname(ad.rstrip("/"))
        hf = os.path.join(out_dir, "adapter_final_sha256.txt")
        if os.path.exists(hf):
            v = verify_list(hf)
            P.add(f"Adapter hash file verifies: {c}", not v["bad"], hf)
        else:
            P.add(f"Adapter hash file exists: {c}", False, hf)
        rep = s["training_report"]
        txt = open(rep).read() if os.path.exists(rep) else ""
        P.add(f"Training report COMPLETE: {c}", "TRAINING COMPLETE" in txt, rep)
        smoke_ok = "format smoke-test    = PASS" in txt or (args.allow_partial_smoke and "format smoke-test    = PARTIAL" in txt)
        P.add(f"Training smoke PASS: {c}", smoke_ok, "PASS" if "= PASS" in txt else ("PARTIAL (allowed)" if smoke_ok else "not PASS"))
        P.add(f"Training tokenizer dir: {c}", os.path.isdir(s["training_tokenizer"]), s["training_tokenizer"])
        tc = os.path.join(out_dir, "config.yaml")
        if os.path.exists(tc):
            t = yaml.safe_load(open(tc))
            want_v2 = proto == "v2"
            # 2026-11-12: a config may declare extra v2-format dataset dirs (e.g. the token-matched uninformative-belief control,
            # circuit_sft_v2_control_uninfbelief); they must still be covered by a frozen list (checked below)
            v2_dirs = ["/circuit_sft_v2/"] + list(cfg.get("accepted_v2_dataset_dirs") or [])
            is_v2 = t.get("variant") == "v2" and any(d in t["train_file"] for d in v2_dirs)
            P.add(f"Student trained on the {proto} dataset: {c}", is_v2 == want_v2, f"variant={t.get('variant')} train_file={t['train_file']}")
            mj = os.path.join(out_dir, "metrics.json")
            if os.path.exists(mj):
                fz = json.load(open(mj)).get("frozen", {})
                listed = False
                for lst in cfg["frozen_sha256_lists"]:
                    if os.path.exists(resolve(lst)):
                        listed |= fz.get("train_file_sha256", "x") in open(resolve(lst)).read()
                P.add(f"Student's training data hash is in a frozen list: {c}", listed, fz.get("train_file_sha256", "")[:16])
    root = resolve(cfg["output_dir"])
    P.add("Output dir has no completed evaluation", not os.path.exists(os.path.join(root, "overall_results.json")), root)
    if args.gate_dir:
        gv = os.path.join(resolve(args.gate_dir), "gate_verdict.json")
        ok = os.path.exists(gv) and json.load(open(gv)).get("verdict") == "PASS"
        P.add("Held-out synthetic gate PASSED before the benchmark run", ok, gv)
    ready = not P.hard_fail
    lines = [f"# v2 evaluation preflight — {cfg['experiment_name']}", "",
             f"Generated {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} on {os.uname().nodename}", "", "```text"]
    lines += [f"{n + ':':<60} {'PASS' if ok else 'FAIL'}   {det}" for n, ok, det in P.rows]
    lines += ["```", "", "**READY FOR SBATCH**" if ready else "**NOT READY**"]
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(("READY FOR SBATCH" if ready else "NOT READY") + f" -> {args.report}", flush=True)
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
