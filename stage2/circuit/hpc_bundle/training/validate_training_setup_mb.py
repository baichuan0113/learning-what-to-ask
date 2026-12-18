"""Multi-backbone training preflight (rebuttal 2026-11-10) = training/validate_training_setup.py with training/backbone_patches.py
applied first (and, for --variant v2, the frozen v2 patches of train_sft_v2.py), so the masking / truncation / template checks
run with the backbone's chat template and pad token exactly as train_sft_mb.py will.

    python training/validate_training_setup_mb.py --variant v1|v2 --config <yaml> --slurm-script <sbatch> --report <md>
"""

from __future__ import annotations

import argparse
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["v1", "v2"])
    ap.add_argument("--config", required=True)
    args, rest = ap.parse_known_args(argv)
    cfg = yaml.safe_load(open(args.config))
    import backbone_patches
    print(f"backbone patches applied: {backbone_patches.apply(cfg)}", flush=True)
    if args.variant == "v2":
        import train_sft_v2  # noqa: F401  (frozen; v2 schema + final-turn check)
    import validate_training_setup
    return validate_training_setup.main(["--config", args.config] + rest)


if __name__ == "__main__":
    sys.exit(main())
