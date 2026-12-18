"""Job M-D preflight (plan sections 17, 21): every check possible without an A100.
Writes training/<teacher>_preflight_report.md (+ .json); exit 0 only if READY FOR SBATCH.
Also run inside the job before torchrun.

    python training/validate_training_setup.py --config training/configs/elbo_eig_llama31_8b_lora_seed0.yaml

Ported from stage2/circuit/hpc_bundle/training/validate_training_setup.py.  Additions for the movie
task: the frozen hash list must COVER the train/val files; the config may differ from the ELBO+EIG
anchor only in experiment_name / teacher / train_file / val_file / output_dir (the 70B-distilled
student additionally frozen_manifest / frozen_sha256 -- the circuit S70 rule); max_seq_length must be
4096 with a global batch of 16 (per-device x accum x GPUs, so the per-device 1 x accum 8 fallback of
plan section 17 passes); the prompt hash carried by every SFT row must equal the frozen one and the
live prompts/; the sbatch script must be the ~/paper_distilliation/scripts/ symlink; verdict strings
'READY FOR SBATCH' / 'NOT READY' (the agent is authorised to submit).

2026-11-10 (rebuttal: second student backbone + seed replicates): the tokenizer goes through backbones.configure_tokenizer
and the template family is reported; a chat-template self-check (training rendering == per-turn inference prompt) runs on
3 train + 2 val rows; 'training seed = 0' became 'training_seed == data_seed'; the recipe pins the (model, chat_template,
pad_token) triple to a declared backbone (BACKBONES) instead of the Llama literals; versus the ELBO+EIG anchor a config may
additionally differ in the backbone keys (and max_seq_length / post_training, which scale with the tokenizer) when its
backbone differs from the anchor's, and in training_seed / data_seed when its seed differs; the required max_seq_length
is per (backbone, protocol) (REQUIRED_MAX_SEQ_LENGTH_BY_BACKBONE, default = the Llama values).  The frozen Llama-3.1-8B
seed-0 configs validate exactly as before (same check names, same default report / sbatch names).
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
from dataset import EXPECTED_MESSAGES, length_stats, load_sft_rows, sha256_file, tokenize_rows  # noqa: E402

ANCHOR_CONFIG = os.path.join(HERE, "configs", "elbo_eig_llama31_8b_lora_seed0.yaml")
ALLOWED_CONFIG_DIFF = {"experiment_name", "teacher", "train_file", "val_file", "output_dir"}
ALLOWED_CONFIG_DIFF_70B = ALLOWED_CONFIG_DIFF | {"frozen_manifest", "frozen_sha256"}
# v2 (belief scratchpad, v2 plan D6): same recipe; only the data/protocol keys may differ from the v1 ELBO+EIG anchor
ALLOWED_CONFIG_DIFF_V2 = ALLOWED_CONFIG_DIFF | {"frozen_manifest", "frozen_sha256", "max_seq_length", "protocol",
                                                "post_training", "expected_train_rows", "expected_val_rows"}
TEACHER_70B = "llama31_70b_instruct"
SCRIPTS_DIR = "/path/to/REPO_ROOT/scripts"
REQUIRED_MAX_SEQ_LENGTH = 4096
REQUIRED_MAX_SEQ_LENGTH_BY_PROTOCOL = {"v1": 4096, "v2": 6144}
# 2026-11-10 student backbones: model_name_or_path -> sbatch/report tag + the chat_template / pad_token the config must declare
DEFAULT_BACKBONE = "meta-llama/Llama-3.1-8B-Instruct"
BACKBONES = {
    "meta-llama/Llama-3.1-8B-Instruct": {"tag": "llama31_8b", "chat_template": "model_default", "pad_token": "<|finetune_right_pad_id|>"},
    "meta-llama/Llama-3.2-3B-Instruct": {"tag": "llama32_3b", "chat_template": "llama31_fixed_date", "pad_token": "<|finetune_right_pad_id|>"},  # backbones.py: 3.1 template, fixed date
    "Qwen/Qwen3-8B": {"tag": "qwen3_8b", "chat_template": "qwen3_nothink_chatml", "pad_token": "<|endoftext|>"},
}
# required max_seq_length per backbone and protocol when it differs from the Llama values above (measured on the frozen
# ELBO+EIG train+val with the backbone's tokenizer, see the 2026-11-10 port report); missing entries fall back to the Llama values
REQUIRED_MAX_SEQ_LENGTH_BY_BACKBONE = {
    "Qwen/Qwen3-8B": {"v1": 4096, "v2": 6144},
}
ALLOWED_CONFIG_DIFF_BACKBONE = {"model_name_or_path", "chat_template", "pad_token", "max_seq_length", "post_training"}
ALLOWED_CONFIG_DIFF_SEED = {"training_seed", "data_seed"}
REQUIRED_GLOBAL_BATCH = 16
OFFICIAL_MARKERS = ("official_test_manifest", "evaluate_official_movie", "official_rows", "official1000", "official_1000")
READY_TEXT, NOT_READY_TEXT = "READY FOR SBATCH", "NOT READY"


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(BUNDLE, p)


def protocol_of(cfg: dict) -> str:
    return str(cfg.get("protocol", "v1"))


def backbone_of(cfg: dict) -> str:
    return str(cfg.get("model_name_or_path", DEFAULT_BACKBONE))


def backbone_tag(cfg: dict) -> str:
    return BACKBONES.get(backbone_of(cfg), {}).get("tag", "unknown_backbone")


def required_max_seq_length(cfg: dict) -> int:
    proto = protocol_of(cfg)
    return int(REQUIRED_MAX_SEQ_LENGTH_BY_BACKBONE.get(backbone_of(cfg), {}).get(proto, REQUIRED_MAX_SEQ_LENGTH_BY_PROTOCOL[proto]))


def run_suffix(cfg: dict) -> str:
    """'' for the frozen Llama-3.1-8B seed-0 runs (all names unchanged); '_<backbone tag>_seed<k>' otherwise (2026-11-10)."""
    seed = int(cfg.get("training_seed", 0))
    if backbone_of(cfg) == DEFAULT_BACKBONE and seed == 0:
        return ""
    return f"_{backbone_tag(cfg)}_seed{seed}"


def allowed_diff_for(cfg: dict, anchor: dict = None) -> set:
    """Keys in which ``cfg`` may differ from the ELBO+EIG anchor.  Without ``anchor`` (the frozen Stage-2 rule): the data /
    protocol keys only.  With ``anchor`` (2026-11-10): additionally the backbone keys when the backbone differs from the
    anchor's, and the seed keys when the seed differs (seed replicates; training_seed == data_seed is checked separately)."""
    if protocol_of(cfg) == "v2":
        allowed = ALLOWED_CONFIG_DIFF_V2
    else:
        allowed = ALLOWED_CONFIG_DIFF_70B if cfg.get("teacher") == TEACHER_70B else ALLOWED_CONFIG_DIFF
    if anchor is not None:
        if backbone_of(cfg) != backbone_of(anchor):
            allowed = allowed | ALLOWED_CONFIG_DIFF_BACKBONE
        if (cfg.get("training_seed"), cfg.get("data_seed")) != (anchor.get("training_seed"), anchor.get("data_seed")):
            allowed = allowed | ALLOWED_CONFIG_DIFF_SEED
    return allowed


def config_diff(anchor: dict, cfg: dict) -> set:
    return {k for k in set(anchor) | set(cfg) if anchor.get(k) != cfg.get(k)}


def sbatch_name_for(cfg: dict) -> str:
    v2 = "_v2" if protocol_of(cfg) == "v2" else ""
    if run_suffix(cfg) == "":
        return f"stage2_movie_train_{cfg['teacher']}{v2}_llama31_8b.sbatch"
    return f"stage2_movie_train_{cfg['teacher']}{v2}{run_suffix(cfg)}.sbatch"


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
    ap.add_argument("--anchor-config", default=ANCHOR_CONFIG, dest="anchor",
                    help="the frozen ELBO+EIG recipe every other config must equal up to the allowed keys")
    ap.add_argument("--slurm-script", default=None, dest="slurm",
                    help=f"default: {SCRIPTS_DIR}/stage2_movie_train_<teacher>_llama31_8b.sbatch")
    ap.add_argument("--report", default=None, help="default: training/<teacher>_preflight_report.md")
    args = ap.parse_args(argv)
    P = Pre()
    cfg = yaml.safe_load(open(args.config))
    report = args.report or os.path.join(HERE, f"{cfg['teacher']}{run_suffix(cfg)}_preflight_report.md")
    slurm = args.slurm or os.path.join(SCRIPTS_DIR, sbatch_name_for(cfg))
    print(f"preflight for {cfg['experiment_name']}", flush=True)

    # 1. frozen hashes (+ coverage of the train/val files)
    try:
        bad, n, listed = [], 0, set()
        for line in open(resolve(cfg["frozen_sha256"])):
            d, rel = line.strip().split("  ", 1)
            n += 1
            listed.add(rel)
            if sha256_file(os.path.join(BUNDLE, rel)) != d:
                bad.append(rel)
        man = json.load(open(resolve(cfg["frozen_manifest"])))
        P.info["prompt_template_sha256"] = man["prompt_template_sha256"]
        P.add("Frozen input hashes", not bad, f"{n} files verified" if not bad else f"MISMATCH {bad}")
        uncovered = [p for p in (cfg["train_file"], cfg["val_file"]) if p not in listed]
        P.add("Frozen list covers train/val files", not uncovered,
              "train.jsonl, val.jsonl listed" if not uncovered else f"NOT LISTED {uncovered}")
    except Exception as e:
        P.add("Frozen input hashes", False, repr(e))
    # 2. dataset paths / counts / teacher-only
    tf, vf = resolve(cfg["train_file"]), resolve(cfg["val_file"])
    P.add("Dataset paths exist", os.path.exists(tf) and os.path.exists(vf), f"{cfg['train_file']}, {cfg['val_file']}")
    P.add("Config uses the configured teacher only", cfg["teacher"] in cfg["train_file"] and cfg["teacher"] in cfg["val_file"]
          and "official" not in cfg["train_file"] + cfg["val_file"], f"teacher={cfg['teacher']}")
    P.add("inventory_rebalancing is false", cfg["inventory_rebalancing"] is False, str(cfg["inventory_rebalancing"]))
    P.add("packing is false", cfg["packing"] is False, str(cfg["packing"]))
    P.add("training seed = data seed (0 = the frozen M-D recipe; other values = seed replicates, 2026-11-10)",
          cfg["training_seed"] == cfg["data_seed"], f"seed={cfg['training_seed']} data_seed={cfg['data_seed']}")
    try:
        train_rows, val_rows = load_sft_rows(tf), load_sft_rows(vf)
        P.info.update(train_rows=len(train_rows), val_rows=len(val_rows))
        P.add("Train rows", len(train_rows) == cfg["expected_train_rows"], f"{len(train_rows)} (expected {cfg['expected_train_rows']})")
        P.add("Val rows", len(val_rows) == cfg["expected_val_rows"], f"{len(val_rows)} (expected {cfg['expected_val_rows']})")
        P.add("Rows are teacher/split-consistent",
              all(r["teacher"] == cfg["teacher"] and r["split"] == "train" for r in train_rows)
              and all(r["teacher"] == cfg["teacher"] and r["split"] == "val" for r in val_rows),
              f"{EXPECTED_MESSAGES} messages per dialogue")
        hashes = {r.get("prompt_template_sha256") for r in train_rows + val_rows}
        try:
            if protocol_of(cfg) == "v2":
                from sft_format_v2 import load_prompts_v2
                live = load_prompts_v2()["template_sha256"]
            else:
                from sft_format import load_prompts
                live = load_prompts()["template_sha256"]
        except Exception as e:  # pragma: no cover
            live = f"unavailable ({e!r})"
        want_schema = "movie_sft_v2" if protocol_of(cfg) == "v2" else "movie_sft_v1"
        P.add(f"SFT rows carry the {want_schema} schema (protocol {protocol_of(cfg)})",
              all(r.get("schema_version") == want_schema for r in train_rows + val_rows), want_schema)
        frozen_hash = P.info.get("prompt_template_sha256")
        P.add("Prompt template hash consistent", len(hashes) == 1 and hashes == {frozen_hash} == {live},
              f"rows={sorted(h[:16] + '...' if h else str(h) for h in hashes)} frozen={str(frozen_hash)[:16]}... live prompts/={str(live)[:16]}...")
    except Exception as e:
        train_rows = val_rows = []
        P.add("JSONL loading", False, repr(e))
    # 3. recipe identity vs the ELBO+EIG anchor + the frozen numeric recipe
    try:
        anchor = yaml.safe_load(open(args.anchor))
        diff = config_diff(anchor, cfg)
        allowed = allowed_diff_for(cfg, anchor)
        axes = [ax for ax, on in (("backbone", backbone_of(cfg) != backbone_of(anchor)),
                                  ("seed", (cfg.get("training_seed"), cfg.get("data_seed")) != (anchor.get("training_seed"), anchor.get("data_seed")))) if on]
        P.add("Config differs from the ELBO+EIG anchor only in the allowed keys", diff <= allowed,
              f"diff={sorted(diff)} allowed={sorted(allowed)} anchor={os.path.relpath(args.anchor, BUNDLE)}"
              + (f" (opened axes: {', '.join(axes)})" if axes else ""))
    except Exception as e:
        P.add("Config differs from the ELBO+EIG anchor only in the allowed keys", False, repr(e))
    tr = cfg["training"]
    gb = int(tr["per_device_train_batch_size"]) * int(tr["gradient_accumulation_steps"]) * int(cfg["expected_num_gpus"])
    req_msl = required_max_seq_length(cfg)
    P.add(f"max_seq_length = {req_msl} (D8 / v2 D6, protocol {protocol_of(cfg)}, backbone {backbone_tag(cfg)})", int(cfg["max_seq_length"]) == req_msl, str(cfg["max_seq_length"]))
    P.add("Global batch = 16 dialogues/update", gb == REQUIRED_GLOBAL_BATCH,
          f"{cfg['expected_num_gpus']} GPUs x {tr['per_device_train_batch_size']} x {tr['gradient_accumulation_steps']} = {gb}")
    P.add("Recipe constants", cfg["lora"] == {"r": 32, "alpha": 64, "dropout": 0.05, "bias": "none",
                                               "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
          and tr["num_train_epochs"] == 3 and float(tr["learning_rate"]) == 2e-4 and tr["lr_scheduler_type"] == "cosine"
          and float(tr["warmup_ratio"]) == 0.03 and float(tr["weight_decay"]) == 0.01 and float(tr["max_grad_norm"]) == 1.0
          and tr["bf16"] is True and cfg["gradient_checkpointing"] is True and tr["eval_strategy"] == "epoch"
          and tr["metric_for_best_model"] == "eval_loss" and tr["load_best_model_at_end"] is True
          and cfg["supervise_eot"] is True and cfg["local_files_only"] is True
          and backbone_of(cfg) in BACKBONES                                   # 2026-11-10: declared backbone instead of the Llama literals
          and cfg.get("chat_template", "model_default") == BACKBONES[backbone_of(cfg)]["chat_template"]
          and cfg["pad_token"] == BACKBONES[backbone_of(cfg)]["pad_token"],
          "LoRA r32/a64/d0.05 on q,k,v,o,gate,up,down; 3 epochs; lr 2e-4 cosine; warmup 0.03; wd 0.01; grad-norm 1; bf16; ckpt; best by eval_loss; "
          f"backbone {backbone_of(cfg)} ({backbone_tag(cfg)}: chat_template {cfg.get('chat_template', 'model_default')}, pad {cfg['pad_token']})")
    # 4. model / tokenizer local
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
    # 5. token-length scan of EVERY dialogue + masking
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
            P.add("Examples truncated", n_trunc == 0, f"{n_trunc} of {len(ft) + len(fv)} over {msl}")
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
    # 5b. chat-template invariants shared by training and inference (prefix property, generation prompt == assistant header)
    if tok is not None and train_rows:
        try:
            sc = {}
            for r in list(train_rows[:3]) + list(val_rows[:2]):
                sc = self_check(tok, r["messages"])
            P.add("Chat template: training rendering == inference prompt per turn", True, ", ".join(f"{k}={v}" for k, v in sc.items()))
        except Exception as e:
            P.add("Chat template: training rendering == inference prompt per turn", False, repr(e))
    # 6. LoRA target modules on a meta-device model (no weights loaded)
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
    # 7. config + slurm script + output dir
    P.add("Training config saved", os.path.exists(args.config), args.config)
    txt = open(slurm).read() if os.path.exists(slurm) else ""
    P.add("Slurm script saved (symlink in ~/paper_distilliation/scripts)", bool(txt) and os.path.islink(slurm)
          and os.path.exists(os.path.realpath(slurm)), f"{slurm} -> {os.path.realpath(slurm) if os.path.islink(slurm) else 'not a symlink'}")
    P.add("Slurm script requests 2 GPUs and the batch partition", "--gres=gpu:2" in txt and "--partition=batch" in txt
          and "--nproc_per_node=2" in txt, "--gres=gpu:2, --partition=batch, torchrun --nproc_per_node=2")
    P.add("Slurm script trains this config", bool(txt) and os.path.basename(args.config) in txt, os.path.basename(args.config))
    P.add("Slurm script has no official evaluation", bool(txt) and not any(mk in txt for mk in OFFICIAL_MARKERS),
          "no official-test references")
    out = resolve(cfg["output_dir"])
    done = os.path.exists(os.path.join(out, "adapter_final")) or os.path.exists(os.path.join(out, "metrics.json"))
    P.add("Output directory is unique (no completed run)", not done, out)
    # 8. training package imports
    try:
        import torch, transformers, peft, accelerate  # noqa
        P.add("Training packages import", True, f"torch {torch.__version__} (cuda {torch.version.cuda}), transformers {transformers.__version__}, peft {peft.__version__}, accelerate {accelerate.__version__}")
        P.info["gpu_visible_now"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception as e:
        P.add("Training packages import", False, repr(e))

    ready = not P.hard_fail
    lines = [f"# Job M-D preflight report — {cfg['experiment_name']}\n",
             f"Generated: {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} on {os.uname().nodename} "
             f"(python {sys.executable})\n", "```text"]
    for name, ok, det in P.rows:
        lines.append(f"{name + ':':<64} {'PASS' if ok else 'FAIL'}   {det}")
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
              f"**{READY_TEXT}**" if ready else f"**{NOT_READY_TEXT}**"]
    with open(report, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(report[:-3] + ".json" if report.endswith(".md") else report + ".json", "w") as f:
        json.dump({"ready": ready, "checks": P.rows, "info": {k: v for k, v in P.info.items()}}, f, indent=1)
    print((READY_TEXT if ready else NOT_READY_TEXT) + f" -> {report}", flush=True)
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
