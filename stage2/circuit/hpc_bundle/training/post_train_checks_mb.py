"""Multi-backbone post-training checks (rebuttal 2026-11-10) = the frozen training/post_train_checks.py (v1) or
training/post_train_checks_v2.py (v2) with training/backbone_patches.py applied first, so the forward-pass loss row is masked with
the backbone's template.  Generation itself already uses the SAVED training tokenizer (template + pad persisted by
save_pretrained), so the smoke test is unchanged.

    python training/post_train_checks_mb.py --variant v1|v2 --config <yaml>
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
        import post_train_checks_v2 as mod
    else:
        import post_train_checks as mod
    return mod.main(["--config", args.config] + rest)


if __name__ == "__main__":
    sys.exit(main())
