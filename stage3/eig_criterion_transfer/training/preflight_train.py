"""Stage 3b training preflight (CPU): data files + hashes, held-out task absent, candidate tokens, token-length scan (0 truncation),
recipe = Stage-2 anchor, output dir unique.  READY FOR SBATCH / NOT READY.

    python training/preflight_train.py --config configs/train/MW_to_C_soft.yaml [--skip-scan]"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE3B = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, os.path.join(STAGE3B, "build")):
    if p not in sys.path:
        sys.path.insert(0, p)
from ranking_data import PAD_TOKEN, candidate_token_ids, length_stats, load_examples, sha256_file, tokenize_examples  # noqa: E402

ANCHOR = "/path/to/REPO_ROOT/stage3/training/configs/movie_word_to_circuit.yaml"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--skip-scan", action="store_true", dest="skip_scan")
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    resolve = lambda p: p if os.path.isabs(p) else os.path.join(STAGE3B, p)  # noqa: E731
    R, hard = {}, []

    def check(name, ok, detail="", soft=False):
        R[name] = {"status": "PASS" if ok else ("WARN" if soft else "FAIL"), "detail": str(detail).replace("|", "/")}
        if not ok and not soft:
            hard.append(name)

    ho = cfg["held_out_task"]
    check("Direction / condition / held-out declared", cfg["condition"] in ("soft", "hard", "shuffled", "teacher") and ho in ("circuit", "movie", "word"),
          f"{cfg['direction']} {cfg['condition']} -> held out {ho}")
    srcs = {}
    for k in ("a", "b"):
        s = cfg["sources"][k]
        ok = all(os.path.exists(resolve(s[x])) for x in ("train", "val")) and s["task"] != ho
        man = resolve(os.path.splitext(s["train"])[0] + ".manifest.json")
        mok = os.path.exists(man) and json.load(open(man))["sha256"] == (sha256_file(resolve(s["train"])) if ok else None)
        check(f"Source {k} ({s['task']}): files exist, train file == its manifest sha256, not the held-out task", ok and mok,
              f"{s['train']} ({'manifest ok' if mok else 'manifest mismatch'})")
        if ok:
            srcs[k] = s
        if cfg["condition"] == "teacher":
            check(f"Source {k}: teacher_in_set variant", "teacher" in os.path.basename(s["train"]) and "teacher" in os.path.basename(s["val"]), s["train"])
        else:
            check(f"Source {k}: random_set variant", "teacher" not in os.path.basename(s["train"]), s["train"])
    check("Held-out task appears in no data path", all(ho not in os.path.basename(resolve(s[x])) for s in srcs.values() for x in ("train", "val")))
    anchor = yaml.safe_load(open(ANCHOR))
    diff = [k for k in ("lora", "optimizer") if anchor.get(k) != cfg.get(k)] + [f"training.{k}" for k in ("num_train_epochs", "learning_rate", "weight_decay", "lr_scheduler_type", "warmup_ratio", "gradient_accumulation_steps", "max_grad_norm") if anchor["training"].get(k) != cfg["training"].get(k)]
    check("Recipe equals the Stage-2 anchor (LoRA r32/a64/0.05, 3 epochs, lr 2e-4 cosine, warmup 0.03, AdamW fused wd 0.01, GA 4)", not diff, (diff or "identical") if not cfg.get("probe") else f"declared PROBE (source-validation hyperparameter selection): {diff}", soft=bool(cfg.get("probe")))
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.environ.get("MTP_BASE_MODEL", "").strip() or cfg["model_name_or_path"], local_files_only=True)
        tok.pad_token = PAD_TOKEN
        ids = candidate_token_ids(tok)
        check("Candidate letters A-H are single prefix-stable tokens after the assistant header", True, ids)
        if not args.skip_scan and len(srcs) == 2:
            for k, s in srcs.items():
                for split in ("train", "val"):
                    rows = load_examples(resolve(s[split]), cfg.get("drop_low_contrast", True))
                    st = length_stats(tokenize_examples(tok, rows, cfg["condition"], int(cfg["training_seed"]), s["task"]))
                    check(f"Token scan {s['task']} {split}: {st['n']} examples (after dropping low-contrast), tokens mean/p95/max {st['mean']:.0f}/{st['p95']:.0f}/{st['max']} <= {cfg['max_seq_length']}",
                          st["max"] <= int(cfg["max_seq_length"]) and st["n"] > 0, "")
    except Exception as e:  # noqa: BLE001
        check("Tokenizer / token scan", False, repr(e))
    root = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub", "models--" + cfg["model_name_or_path"].replace("/", "--"), "snapshots")
    check("Base checkpoint available locally", any(os.path.exists(os.path.join(s, "config.json")) for s in glob.glob(os.path.join(root, "*"))), root)
    out = resolve(cfg["output_dir"])
    check("Output directory unique", not (os.path.exists(os.path.join(out, "adapter_final")) or os.path.exists(os.path.join(out, "metrics.json"))), out)
    ready = not hard
    L = [f"# Stage 3b training preflight: {cfg['experiment_name']}", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} on {os.uname().nodename}", "",
         "| Check | Status | Detail |", "|---|---|---|"] + [f"| {k} | {v['status']} | {v['detail']} |" for k, v in R.items()]
    L += ["", "```text", "READY FOR SBATCH" if ready else "NOT READY: " + ", ".join(hard), "```", ""]
    rep = args.report or os.path.join(STAGE3B, "docs", f"{cfg['experiment_name']}_train_preflight.md")
    os.makedirs(os.path.dirname(rep), exist_ok=True)
    open(rep, "w").write("\n".join(L))
    print("\n".join(L))
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
