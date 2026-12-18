"""Job D1 preflight (plan sections 26-27): every check possible without an A100.
Writes training/elbo_eig_job_d1_preflight_report.md (+ .json); exit 0 only if
READY FOR MANUAL SBATCH.  Also run inside the job before torchrun.

    python training/validate_training_setup.py --config training/configs/elbo_eig_llama31_8b_lora_seed0.yaml \
        --slurm-script /path/to/REPO_ROOT/scripts/stage2_circuit_train_elbo_eig_llama31_8b.sbatch
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import traceback

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)

from assistant_masking import build_input_and_labels, check_mask, supervised_text  # noqa: E402
from dataset import length_stats, load_sft_rows, sha256_file, tokenize_rows  # noqa: E402


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(BUNDLE, p)


class Pre:
    def __init__(self):
        self.rows = []
        self.hard_fail = False
        self.info = {}

    def add(self, name, ok, detail="", hard=True):
        self.rows.append((name, bool(ok), str(detail)))
        if hard and not ok:
            self.hard_fail = True
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--slurm-script", default=None, dest="slurm")
    ap.add_argument("--report", default=os.path.join(HERE, "elbo_eig_job_d1_preflight_report.md"))
    ap.add_argument("--full-scan", action="store_true", default=True)
    args = ap.parse_args(argv)
    P = Pre()
    cfg = yaml.safe_load(open(args.config))
    print(f"preflight for {cfg['experiment_name']}", flush=True)

    # 1. frozen hashes
    try:
        bad, n = [], 0
        for line in open(resolve(cfg["frozen_sha256"])):
            d, rel = line.strip().split("  ", 1)
            n += 1
            if sha256_file(os.path.join(BUNDLE, rel)) != d:
                bad.append(rel)
        man = json.load(open(resolve(cfg["frozen_manifest"])))
        P.info["prompt_template_sha256"] = man["prompt_template_sha256"]
        P.add("Frozen input hashes", not bad, f"{n} files verified" if not bad else f"MISMATCH {bad}")
    except Exception as e:
        P.add("Frozen input hashes", False, repr(e))
    # 2. dataset paths / counts / teacher-only
    tf, vf = resolve(cfg["train_file"]), resolve(cfg["val_file"])
    P.add("Dataset paths exist", os.path.exists(tf) and os.path.exists(vf), f"{cfg['train_file']}, {cfg['val_file']}")
    P.add("Config uses the configured teacher only", cfg["teacher"] in cfg["train_file"] and cfg["teacher"] in cfg["val_file"]
          and "official" not in cfg["train_file"] + cfg["val_file"], f"teacher={cfg['teacher']}")
    P.add("inventory_rebalancing is false", cfg["inventory_rebalancing"] is False, str(cfg["inventory_rebalancing"]))
    P.add("packing is false", cfg["packing"] is False, str(cfg["packing"]))
    P.add("training seed = data seed (0 = the frozen D1 recipe; other values = seed replicates, 2026-11-10)",
          cfg["training_seed"] == cfg["data_seed"], f"seed={cfg['training_seed']} data_seed={cfg['data_seed']}")
    try:
        train_rows, val_rows = load_sft_rows(tf), load_sft_rows(vf)
        P.info.update(train_rows=len(train_rows), val_rows=len(val_rows))
        P.add("Train rows", len(train_rows) == cfg["expected_train_rows"], f"{len(train_rows)} (expected {cfg['expected_train_rows']})")
        P.add("Val rows", len(val_rows) == cfg["expected_val_rows"], f"{len(val_rows)} (expected {cfg['expected_val_rows']})")
    except Exception as e:
        train_rows = val_rows = []
        P.add("JSONL loading", False, repr(e))
    # 3. model / tokenizer local
    tok = None
    try:
        from transformers import AutoConfig, AutoTokenizer
        from huggingface_hub import try_to_load_from_cache
        mcfg = AutoConfig.from_pretrained(cfg["model_name_or_path"], local_files_only=True)
        idx = try_to_load_from_cache(cfg["model_name_or_path"], "model.safetensors.index.json")
        shards = json.load(open(idx))["weight_map"].values() if isinstance(idx, str) else []
        missing = [s for s in set(shards) if not isinstance(try_to_load_from_cache(cfg["model_name_or_path"], s), str)]
        P.add("Model checkpoint locally accessible", isinstance(idx, str) and not missing,
              f"{cfg['model_name_or_path']}: {len(set(shards))} safetensors shards cached" if not missing else f"missing {missing}")
        tok = AutoTokenizer.from_pretrained(cfg["model_name_or_path"], local_files_only=True)
        from backbones import configure_tokenizer, self_check, template_family
        configure_tokenizer(tok, cfg.get("chat_template", "model_default"), cfg["pad_token"], padding_side="right")
        P.add("Tokenizer", tok.pad_token_id is not None and tok.pad_token_id != tok.eos_token_id,
              f"{type(tok).__name__}, vocab {len(tok)}, pad={tok.pad_token} (id {tok.pad_token_id}), eos={tok.eos_token} (id {tok.eos_token_id}), "
              f"chat_template={cfg.get('chat_template', 'model_default')} ({template_family(tok)})")
        P.info["model_type"] = mcfg.model_type
    except Exception as e:
        P.add("Model checkpoint locally accessible", False, repr(e))
    # 4. token-length scan + masking
    if tok is not None and train_rows:
        try:
            ft = tokenize_rows(tok, train_rows, "scan train", cfg["supervise_eot"])
            fv = tokenize_rows(tok, val_rows, "scan val", cfg["supervise_eot"])
            st, sv = length_stats(ft), length_stats(fv)
            P.info.update(train_len=st, val_len=sv)
            msl = cfg["max_seq_length"]
            n_trunc = sum(len(f["input_ids"]) > msl for f in ft + fv)
            P.add("Sequence-length scan", True, f"train min/mean/p50/p90/p95/p99/max = {st['min']}/{st['mean']:.1f}/{st['p50']:.0f}/{st['p90']:.0f}/{st['p95']:.0f}/{st['p99']:.0f}/{st['max']}; "
                  f"val max = {sv['max']}")
            P.add("Chosen max_seq_length", msl >= max(st["max"], sv["max"]), f"{msl}")
            P.add("Examples truncated", n_trunc == 0, f"{n_trunc}")
            checks_all = {}
            examples = []
            for r in list(train_rows[:3]) + list(val_rows[:2]):
                f = build_input_and_labels(tok, r["messages"], cfg["supervise_eot"])
                c = check_mask(tok, r["messages"], f)
                for k, v in c.items():
                    checks_all[k] = checks_all.get(k, True) and v
                sup = supervised_text(tok, f["input_ids"], f["labels"])
                examples.append({"episode_id": r["episode_id"], "n_tokens": len(f["input_ids"]),
                                 "n_supervised": sum(l != -100 for l in f["labels"]), "supervised_spans": sup})
            P.info["mask_examples"] = examples
            P.add("Assistant-only masking", all(checks_all.values()), ", ".join(f"{k}={v}" for k, v in checks_all.items()))
        except Exception as e:
            traceback.print_exc()
            P.add("Sequence-length scan / masking", False, repr(e))
    # 4b. chat-template invariants shared by training and inference (prefix property, generation prompt == assistant header)
    if tok is not None and train_rows:
        try:
            sc = {}
            for r in list(train_rows[:3]) + list(val_rows[:2]):
                sc = self_check(tok, r["messages"])
            P.add("Chat template: training rendering == inference prompt per turn", True, ", ".join(f"{k}={v}" for k, v in sc.items()))
        except Exception as e:
            P.add("Chat template: training rendering == inference prompt per turn", False, repr(e))
    # 5. LoRA target modules on a meta-device model (no weights loaded)
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
        mcfg = AutoConfig.from_pretrained(cfg["model_name_or_path"], local_files_only=True)
        with torch.device("meta"):
            m = AutoModelForCausalLM.from_config(mcfg)
        names = {n.split(".")[-1] for n, _ in m.named_modules()}
        missing = [t for t in cfg["lora"]["target_modules"] if t not in names]
        per_layer = {t: sum(1 for n, _ in m.named_modules() if n.endswith("." + t)) for t in cfg["lora"]["target_modules"]}
        P.add("LoRA target modules validated", not missing, f"{per_layer} (layers={mcfg.num_hidden_layers})" if not missing else f"missing {missing}")
        P.info["total_params_meta"] = sum(p.numel() for p in m.parameters())
    except Exception as e:
        P.add("LoRA target modules validated", False, repr(e))
    # 6. config + slurm script + output dir
    P.add("Training config saved", os.path.exists(args.config), args.config)
    if args.slurm:
        txt = open(args.slurm).read() if os.path.exists(args.slurm) else ""
        P.add("Slurm script saved", bool(txt), args.slurm)
        P.add("Slurm script requests 2 GPUs", "--gres=gpu:2" in txt, "--gres=gpu:2")
        P.add("Slurm script has no official evaluation", bool(txt) and "official_test_manifest" not in txt
              and "circuit_validation.py" not in txt and "official_rows" not in txt, "no official-test references")
    out = resolve(cfg["output_dir"])
    done = os.path.exists(os.path.join(out, "adapter_final")) or os.path.exists(os.path.join(out, "metrics.json"))
    P.add("Output directory is unique (no completed run)", not done, out)
    # 7. training package imports
    try:
        import torch, transformers, peft, accelerate  # noqa
        P.add("Training packages import", True, f"torch {torch.__version__} (cuda {torch.version.cuda}), transformers {transformers.__version__}, peft {peft.__version__}, accelerate {accelerate.__version__}")
        P.info["gpu_visible_now"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception as e:
        P.add("Training packages import", False, repr(e))

    ready = not P.hard_fail
    lines = [f"# Job D1 preflight report — {cfg['experiment_name']}\n",
             f"Generated: {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} on {os.uname().nodename} "
             f"(python {sys.executable})\n", "```text"]
    for name, ok, det in P.rows:
        lines.append(f"{name + ':':<48} {'PASS' if ok else 'FAIL'}   {det}")
    if "train_len" in P.info:
        st = P.info["train_len"]
        lines += ["", f"Mean sequence length:      {st['mean']:.1f}", f"P99 sequence length:       {st['p99']:.0f}",
                  f"Max sequence length:       {max(st['max'], P.info['val_len']['max'])}",
                  f"Chosen max_seq_length:     {cfg['max_seq_length']}",
                  f"Supervised train tokens:   {st['supervised_tokens_total']:,} ({st['supervised_tokens_mean']:.0f}/dialogue)"]
    lines += ["```\n", "## Decoded supervised spans (first examples)\n"]
    for ex in P.info.get("mask_examples", [])[:3]:
        lines.append(f"- `{ex['episode_id']}` ({ex['n_tokens']} tokens, {ex['n_supervised']} supervised): "
                     + " | ".join(f"`{s}`" for s in ex["supervised_spans"][:3]) + " … " + f"`{ex['supervised_spans'][-1]}`")
    lines += ["", f"Prompt template sha256: `{P.info.get('prompt_template_sha256', '')}`", "",
              "**READY FOR MANUAL SBATCH**" if ready else "**NOT READY**"]
    with open(args.report, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(args.report.replace(".md", ".json"), "w") as f:
        json.dump({"ready": ready, "checks": P.rows, "info": {k: v for k, v in P.info.items()}}, f, indent=1)
    print(("READY FOR MANUAL SBATCH" if ready else "NOT READY") + f" -> {args.report}", flush=True)
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
