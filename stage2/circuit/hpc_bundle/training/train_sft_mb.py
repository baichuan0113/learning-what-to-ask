"""Multi-backbone entry point for circuit student training (rebuttal 2026-11-10): the frozen trainer, unchanged, with
training/backbone_patches.py applied first (family-aware masking + chat template / pad token from the config).

    torchrun --standalone --nproc_per_node=2 training/train_sft_mb.py --variant v1 --config training/configs/<cfg>.yaml
    torchrun --standalone --nproc_per_node=2 training/train_sft_mb.py --variant v2 --config training/configs/<cfg>.yaml

--variant v2 imports train_sft_v2 (the frozen v2 wrapper: circuit_sft_v2 schema + belief-aware final-turn check) AFTER the
backbone patches, so its captured ``_check_mask_v1`` is already the family-aware check.
"""

from __future__ import annotations

import argparse
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["v1", "v2"])
    ap.add_argument("--config", required=True)
    args, rest = ap.parse_known_args(argv)
    cfg = yaml.safe_load(open(args.config))
    import backbone_patches
    applied = backbone_patches.apply(cfg)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"backbone patches applied: {applied}", flush=True)
    if args.variant == "v2":
        import train_sft_v2  # noqa: F401  (frozen; applies the v2 patches on import)
        assert cfg.get("variant") == "v2", "a v2 run needs a v2 config"
    else:
        assert cfg.get("variant", "v1") != "v2", "a v1 run needs a v1 (action-only) config"
    import train_sft
    rc = train_sft.main(["--config", args.config] + rest)
    if rc == 0:
        backbone_patches.augment_metrics(cfg, train_sft.resolve)
    return rc


if __name__ == "__main__":
    sys.exit(main())
