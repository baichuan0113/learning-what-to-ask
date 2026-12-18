"""Job W-D preflight (word plan D7; port of the movie validate_training_setup.py): every check possible without a GPU.
Writes training/<dataset>_preflight_report.md (+ .json); exit 0 only if READY FOR SBATCH.  Also run inside the job.

    python training/validate_training_setup.py --config training/configs/elbo_eig_llama31_8b_lora_seed0.yaml

Checks: frozen hash list verifies and COVERS the train/val files; the config differs from the ELBO+EIG anchor only in
experiment_name / teacher / dataset / variant / train_file / val_file / output_dir; max_seq_length 2048 with a global
batch of 16; the prompt hash carried by every SFT row equals the frozen one and the live prompts/; the base checkpoint
is accessible (MTP_BASE_MODEL directory or the local HF cache); token-length scan of every dialogue (0 truncation);
assistant-only masking; LoRA target modules; output directory unique.  Verdict: READY FOR SBATCH / NOT READY.

2026-11-10 (rebuttal, second student backbone + seed replicates): the seed check is training_seed == data_seed (0 = the paper's
runs); the tokenizer goes through backbones.configure_tokenizer and the report names the template family; a known backbone
combination (model_name_or_path / chat_template / pad_token) is required; backbones.self_check verifies on 3 train + 2 val rows
that the training rendering equals the per-turn inference prompt; MTP_BASE_MODEL must be unset or equal to model_name_or_path
(or MTP_ALLOW_BASE_MODEL_OVERRIDE=1), because collab/cluster_config.sh exports a Llama default for it.
"""

from __future__ import annotations

import argparse
import datetime
import glob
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
from stage2_word_guess.common import base_model_is_local_dir  # noqa: E402
from backbones import configure_tokenizer, self_check, template_family  # noqa: E402  (2026-11-10 second backbone)
from base_model_guard import base_model_guard_status  # noqa: E402  (guarded MTP_BASE_MODEL override)

ANCHOR_CONFIG = os.path.join(HERE, "configs", "elbo_eig_llama31_8b_lora_seed0.yaml")
ALLOWED_CONFIG_DIFF = {"experiment_name", "teacher", "dataset", "variant", "train_file", "val_file", "output_dir",
                       "frozen_manifest", "frozen_sha256", "post_training", "max_seq_length",   # these four differ ONLY for v2 configs (checked below)
                       "model_name_or_path", "chat_template", "pad_token", "training_seed", "data_seed"}   # 2026-11-10 rebuttal: second backbone + seed replicates (checked below)
# Allowed (model_name_or_path substring, chat_template, pad_token) triples, one per backbone of stage2/rebuttal/make_configs.py BACKBONES;
# a config passes when ANY triple matches (known_backbone below).  Llama-3.2-3B uses the fixed-date Llama-3.1 template (see backbones.py).
KNOWN_BACKBONES = [("meta-llama/Llama-3.1-8B-Instruct", "model_default", "<|finetune_right_pad_id|>"),      # the paper's student
                   ("Qwen/Qwen3-8B", "qwen3_nothink_chatml", "<|endoftext|>"),
                   ("meta-llama/Llama-3.2-3B-Instruct", "llama31_fixed_date", "<|finetune_right_pad_id|>")]
REQUIRED_MAX_SEQ_LENGTH = 2048                 # v1 (candidates scratchpad / action-only): dialogues < 1 200 tokens
REQUIRED_MAX_SEQ_LENGTH_V2 = 4096              # v2 (letter-level scratchpad): ELBO+Random dialogues reach ~2 200 tokens
V2_VARIANT = "scratchpad_v2"
SMOKE_MAX_NEW_TOKENS = {"v1": 256, "v2": 1024}


def required_max_seq_length(cfg: dict) -> int:
    return REQUIRED_MAX_SEQ_LENGTH_V2 if cfg.get("variant", "scratchpad") == V2_VARIANT else REQUIRED_MAX_SEQ_LENGTH
REQUIRED_GLOBAL_BATCH = 16
OFFICIAL_MARKERS = ("official_test_manifest", "evaluate_official_word", "official400", "official_400")
READY_TEXT, NOT_READY_TEXT = "READY FOR SBATCH", "NOT READY"


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(BUNDLE, p)


def config_diff(anchor: dict, cfg: dict) -> set:
    return {k for k in set(anchor) | set(cfg) if anchor.get(k) != cfg.get(k)}


def known_backbone(cfg: dict) -> bool:
    """True iff (model_name_or_path, chat_template, pad_token) matches one KNOWN_BACKBONES triple (also used by the pytest suite)."""
    ct, pad = cfg.get("chat_template", "model_default"), cfg["pad_token"]
    return any(m in str(cfg["model_name_or_path"]) and (ct, pad) == (t, p) for m, t, p in KNOWN_BACKBONES)


def hf_cached_shards(model_id: str):
    """(index found, missing shards) for a HF-cache model id; local directories are checked directly."""
    if base_model_is_local_dir(model_id):
        shards = glob.glob(os.path.join(model_id, "*.safetensors"))
        return bool(shards), [], f"local directory with {len(shards)} safetensors shards"
    from huggingface_hub import try_to_load_from_cache
    idx = try_to_load_from_cache(model_id, "model.safetensors.index.json")
    if not isinstance(idx, str):
        return False, [], "not in the local HF cache (set MTP_BASE_MODEL to a local checkpoint directory or download once)"
    shards = set(json.load(open(idx))["weight_map"].values())
    missing = [s for s in shards if not isinstance(try_to_load_from_cache(model_id, s), str)]
    return True, missing, f"{len(shards)} safetensors shards cached"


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
    ap.add_argument("--anchor-config", default=ANCHOR_CONFIG, dest="anchor")
    ap.add_argument("--report", default=None, help="default: training/<dataset>_preflight_report.md")
    args = ap.parse_args(argv)
    P = Pre()
    cfg = yaml.safe_load(open(args.config))
    dataset = cfg.get("dataset", cfg["teacher"])
    report = args.report or os.path.join(HERE, f"{dataset}_preflight_report.md")
    print(f"preflight for {cfg['experiment_name']}", flush=True)
    # 1. frozen hashes (+ coverage)
    try:
        bad, n, listed = [], 0, set()
        for line in open(resolve(cfg["frozen_sha256"])):
            if not line.strip():
                continue
            d, rel = line.rstrip("\n").split("  ", 1)
            n += 1
            listed.add(rel)
            if sha256_file(os.path.join(BUNDLE, rel)) != d:
                bad.append(rel)
        man = json.load(open(resolve(cfg["frozen_manifest"])))
        P.info["prompt_template_sha256"] = man["prompt_template_sha256"]
        P.add("Frozen input hashes", not bad, f"{n} files verified" if not bad else f"MISMATCH {bad[:5]}")
        uncovered = [p for p in (cfg["train_file"], cfg["val_file"]) if p not in listed]
        P.add("Frozen list covers train/val files", not uncovered, "train.jsonl, val.jsonl listed" if not uncovered else f"NOT LISTED {uncovered}")
    except Exception as e:  # noqa: BLE001
        P.add("Frozen input hashes", False, repr(e))
    # 2. dataset paths / counts / teacher-only
    tf, vf = resolve(cfg["train_file"]), resolve(cfg["val_file"])
    P.add("Dataset paths exist", os.path.exists(tf) and os.path.exists(vf), f"{cfg['train_file']}, {cfg['val_file']}")
    P.add("Config uses the configured teacher/dataset only", cfg["teacher"] in cfg["train_file"] and cfg["teacher"] in cfg["val_file"]
          and f"/{dataset}/" in cfg["train_file"] and "official" not in cfg["train_file"] + cfg["val_file"], f"teacher={cfg['teacher']} dataset={dataset}")
    variant0 = cfg.get("variant", "scratchpad")
    is_v2 = variant0 == V2_VARIANT
    smoke_mx = int(cfg["post_training"]["max_new_tokens"])
    P.add("Variant, frozen list, dataset dir and smoke budget consistent (v1: word_sft_v1 / word_pre_job_d_v1 / 256; v2: word_sft_v2 / word_sft_v2 / >= 1024)",
          (is_v2 and "/word_sft_v2/" in cfg["train_file"] and "word_sft_v2" in cfg["frozen_sha256"] and "word_sft_v2" in cfg["frozen_manifest"]
           and smoke_mx >= SMOKE_MAX_NEW_TOKENS["v2"])
          or (not is_v2 and "/word_sft_v1/" in cfg["train_file"] and "word_pre_job_d_v1" in cfg["frozen_sha256"] and "word_pre_job_d_v1" in cfg["frozen_manifest"]
              and smoke_mx == SMOKE_MAX_NEW_TOKENS["v1"]),
          f"variant={variant0} train_file={cfg['train_file']} frozen={cfg['frozen_sha256']} smoke max_new_tokens={smoke_mx}")
    P.add("inventory_rebalancing is false", cfg["inventory_rebalancing"] is False, str(cfg["inventory_rebalancing"]))
    P.add("packing is false", cfg["packing"] is False, str(cfg["packing"]))
    P.add("training seed = data seed (0 = the paper's frozen recipe; other values = seed replicates, 2026-11-10)",
          cfg["training_seed"] == cfg["data_seed"], f"seed={cfg['training_seed']} data_seed={cfg['data_seed']}")
    train_rows = val_rows = []
    try:
        train_rows, val_rows = load_sft_rows(tf), load_sft_rows(vf)
        P.info.update(train_rows=len(train_rows), val_rows=len(val_rows))
        P.add("Train rows", len(train_rows) == cfg["expected_train_rows"], f"{len(train_rows)} (expected {cfg['expected_train_rows']})")
        P.add("Val rows", len(val_rows) == cfg["expected_val_rows"], f"{len(val_rows)} (expected {cfg['expected_val_rows']})")
        variant = cfg.get("variant", "scratchpad")
        P.add("Rows are teacher/split/variant-consistent",
              all(r["teacher"] == cfg["teacher"] and r["split"] == "train" and r["variant"] == variant for r in train_rows)
              and all(r["teacher"] == cfg["teacher"] and r["split"] == "val" and r["variant"] == variant for r in val_rows),
              f"variant {variant}; messages per dialogue 2 x attempts")
        hashes = {r.get("prompt_template_sha256") for r in train_rows + val_rows}
        from stage2_word_guess.sft_format import template_info
        live = template_info()["template_sha256"]
        frozen_hash = P.info.get("prompt_template_sha256")
        P.add("Prompt template hash consistent", len(hashes) == 1 and hashes == {frozen_hash} == {live},
              f"rows={sorted(str(h)[:16] for h in hashes)} frozen={str(frozen_hash)[:16]} live prompts/={live[:16]}")
    except Exception as e:  # noqa: BLE001
        P.add("JSONL loading", False, repr(e))
    # 3. recipe identity vs the anchor + frozen numeric recipe
    try:
        anchor = yaml.safe_load(open(args.anchor))
        diff = config_diff(anchor, cfg)
        P.add("Config differs from the ELBO+EIG anchor only in the allowed keys", diff <= ALLOWED_CONFIG_DIFF,
              f"diff={sorted(diff)} allowed={sorted(ALLOWED_CONFIG_DIFF)}")
    except Exception as e:  # noqa: BLE001
        P.add("Config differs from the ELBO+EIG anchor only in the allowed keys", False, repr(e))
    tr = cfg["training"]
    gb = int(tr["per_device_train_batch_size"]) * int(tr["gradient_accumulation_steps"]) * int(cfg["expected_num_gpus"])
    P.add(f"max_seq_length = {required_max_seq_length(cfg)} (D7; 4096 for the v2 letter-level scratchpad)", int(cfg["max_seq_length"]) == required_max_seq_length(cfg), str(cfg["max_seq_length"]))
    P.add("Global batch = 16 dialogues/update", gb == REQUIRED_GLOBAL_BATCH, f"{cfg['expected_num_gpus']} GPUs x {tr['per_device_train_batch_size']} x {tr['gradient_accumulation_steps']} = {gb}")
    P.add("Recipe constants", cfg["lora"] == {"r": 32, "alpha": 64, "dropout": 0.05, "bias": "none",
                                               "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
          and tr["num_train_epochs"] == 3 and float(tr["learning_rate"]) == 2e-4 and tr["lr_scheduler_type"] == "cosine"
          and float(tr["warmup_ratio"]) == 0.03 and float(tr["weight_decay"]) == 0.01 and float(tr["max_grad_norm"]) == 1.0
          and tr["bf16"] is True and cfg["gradient_checkpointing"] is True and tr["eval_strategy"] == "epoch"
          and tr["metric_for_best_model"] == "eval_loss" and tr["load_best_model_at_end"] is True
          and cfg["supervise_eot"] is True and cfg["local_files_only"] is True,
          "LoRA r32/a64/d0.05 on q,k,v,o,gate,up,down; 3 epochs; lr 2e-4 cosine; warmup 0.03; wd 0.01; grad-norm 1; bf16; ckpt; best by eval_loss")
    P.add("Backbone: model_name_or_path / chat_template / pad_token is a known combination (Llama-3.1-8B: model_default + <|finetune_right_pad_id|>; "
          "Qwen3-8B: qwen3_nothink_chatml + <|endoftext|>; Llama-3.2-3B: llama31_fixed_date + <|finetune_right_pad_id|>)",
          known_backbone(cfg),
          f"model={cfg['model_name_or_path']} chat_template={cfg.get('chat_template', 'model_default')} pad_token={cfg['pad_token']}")
    # 4. model / tokenizer
    tok = None
    ok_env, det_env, model_ref = base_model_guard_status(cfg["model_name_or_path"])
    P.add("MTP_BASE_MODEL consistent with model_name_or_path (unset, equal, or MTP_ALLOW_BASE_MODEL_OVERRIDE=1)", ok_env, det_env)
    try:
        from transformers import AutoConfig, AutoTokenizer
        found, missing, det = hf_cached_shards(model_ref)
        P.add("Model checkpoint locally accessible", found and not missing, f"{model_ref}: {det}" + (f"; missing {missing}" if missing else ""))
        mcfg = AutoConfig.from_pretrained(model_ref, local_files_only=True)
        tok = AutoTokenizer.from_pretrained(model_ref, local_files_only=True)
        configure_tokenizer(tok, cfg.get("chat_template", "model_default"), cfg["pad_token"], padding_side="right")
        P.add("Tokenizer", tok.pad_token_id is not None and tok.pad_token_id != tok.eos_token_id,
              f"{type(tok).__name__}, vocab {len(tok)}, pad={tok.pad_token} (id {tok.pad_token_id}), eos={tok.eos_token} (id {tok.eos_token_id}), "
              f"chat_template={cfg.get('chat_template', 'model_default')} ({template_family(tok)})")
        P.info["model_type"] = mcfg.model_type
        P.info["base_model_ref"] = model_ref
    except Exception as e:  # noqa: BLE001
        P.add("Model checkpoint locally accessible", False, f"{model_ref}: {e!r}")
    # 5. token-length scan + masking
    if tok is not None and train_rows:
        try:
            ft = tokenize_rows(tok, train_rows, "scan train", cfg["supervise_eot"])
            fv = tokenize_rows(tok, val_rows, "scan val", cfg["supervise_eot"])
            st, sv = length_stats(ft), length_stats(fv)
            P.info.update(train_len=st, val_len=sv)
            msl = cfg["max_seq_length"]
            n_trunc = sum(len(f["input_ids"]) > msl for f in ft + fv)
            P.add("Sequence-length scan", True, f"train min/mean/p50/p90/p95/p99/max = {st['min']}/{st['mean']:.1f}/{st['p50']:.0f}/{st['p90']:.0f}/{st['p95']:.0f}/{st['p99']:.0f}/{st['max']}; val max = {sv['max']}")
            P.add("Chosen max_seq_length", msl >= max(st["max"], sv["max"]), f"{msl}")
            P.add("Examples truncated", n_trunc == 0, f"{n_trunc} of {len(ft) + len(fv)} over {msl}")
            checks_all, examples = {}, []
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
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            P.add("Sequence-length scan / masking", False, repr(e))
    # 5b. chat-template invariants shared by training and inference (prefix property, generation prompt == every assistant header)
    if tok is not None and train_rows:
        try:
            sc = {}
            for r in list(train_rows[:3]) + list(val_rows[:2]):
                sc = self_check(tok, r["messages"])
            P.add("Chat template: training rendering == inference prompt per turn", True, ", ".join(f"{k}={v}" for k, v in sc.items()))
        except Exception as e:  # noqa: BLE001
            P.add("Chat template: training rendering == inference prompt per turn", False, repr(e))
    # 6. LoRA modules on a meta-device model
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
        mcfg = AutoConfig.from_pretrained(model_ref, local_files_only=True)
        with torch.device("meta"):
            m = AutoModelForCausalLM.from_config(mcfg)
        names = {n.split(".")[-1] for n, _ in m.named_modules()}
        missing = [t for t in cfg["lora"]["target_modules"] if t not in names]
        per_layer = {t: sum(1 for n, _ in m.named_modules() if n.endswith("." + t)) for t in cfg["lora"]["target_modules"]}
        P.add("LoRA target modules validated", not missing, f"{per_layer} (layers={mcfg.num_hidden_layers})" if not missing else f"missing {missing}")
    except Exception as e:  # noqa: BLE001
        P.add("LoRA target modules validated", False, repr(e))
    # 7. config + output dir
    P.add("Training config saved", os.path.exists(args.config), args.config)
    P.add("Config has no official evaluation references", not any(mk in open(args.config).read() for mk in OFFICIAL_MARKERS), "no official-test references")
    out = resolve(cfg["output_dir"])
    done = os.path.exists(os.path.join(out, "adapter_final")) or os.path.exists(os.path.join(out, "metrics.json"))
    P.add("Output directory is unique (no completed run)", not done, out)
    try:
        import torch, transformers, peft, accelerate  # noqa
        P.add("Training packages import", True, f"torch {torch.__version__} (cuda {torch.version.cuda}), transformers {transformers.__version__}, peft {peft.__version__}, accelerate {accelerate.__version__}")
    except Exception as e:  # noqa: BLE001
        P.add("Training packages import", False, repr(e))
    ready = not P.hard_fail
    lines = [f"# Job W-D preflight report — {cfg['experiment_name']}\n",
             f"Generated: {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} on {os.uname().nodename} (python {sys.executable})\n", "```text"]
    for name, ok, det in P.rows:
        lines.append(f"{name + ':':<64} {'PASS' if ok else 'FAIL'}   {det}")
    if "train_len" in P.info:
        st = P.info["train_len"]
        lines += ["", f"Mean sequence length:      {st['mean']:.1f}", f"P99 sequence length:       {st['p99']:.0f}",
                  f"Max sequence length:       {max(st['max'], P.info['val_len']['max'])}", f"Chosen max_seq_length:     {cfg['max_seq_length']}",
                  f"Supervised train tokens:   {st['supervised_tokens_total']:,} ({st['supervised_tokens_mean']:.0f}/dialogue)"]
    lines += ["```\n", "## Decoded supervised spans (first examples)\n"]
    for ex in P.info.get("mask_examples", [])[:3]:
        lines.append(f"- `{ex['episode_id']}` ({ex['n_tokens']} tokens, {ex['n_supervised']} supervised): " + " | ".join(f"`{s}`" for s in ex["supervised_spans"][:2]) + " … " + f"`{ex['supervised_spans'][-1]}`")
    lines += ["", f"Prompt template sha256: `{P.info.get('prompt_template_sha256', '')}`", "", f"**{READY_TEXT}**" if ready else f"**{NOT_READY_TEXT}**"]
    with open(report, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(report[:-3] + ".json" if report.endswith(".md") else report + ".json", "w") as f:
        json.dump({"ready": ready, "checks": P.rows, "info": P.info}, f, indent=1)
    print((READY_TEXT if ready else NOT_READY_TEXT) + f" -> {report}", flush=True)
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
