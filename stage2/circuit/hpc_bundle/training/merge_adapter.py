"""Optional: merge a saved LoRA adapter into the base model for later evaluation.
NOT run automatically (storage policy; adapter + base model id is the frozen artifact).

    python training/merge_adapter.py --config <yaml> --out <dir>
"""
import argparse
import os
import sys

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    out_dir = cfg["output_dir"] if os.path.isabs(cfg["output_dir"]) else os.path.join(BUNDLE, cfg["output_dir"])
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(cfg["model_name_or_path"], dtype=torch.bfloat16, local_files_only=True)
    model = PeftModel.from_pretrained(base, os.path.join(out_dir, "adapter_final")).merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(os.path.join(out_dir, "tokenizer")).save_pretrained(a.out)
    print(f"merged model -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
