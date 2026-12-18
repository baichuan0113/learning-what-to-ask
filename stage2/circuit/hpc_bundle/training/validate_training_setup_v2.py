"""Preflight for a v2 (belief-scratchpad) training config = the v1 preflight (training/validate_training_setup.py)
run with the v2 loader/masking patches of train_sft_v2.py applied first.

    python training/validate_training_setup_v2.py --config training/configs/elbo_eig_v2_llama31_8b_lora_seed0.yaml \
        --slurm-script <sbatch> --report <md>
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import train_sft_v2  # noqa: E402,F401  (applies the patches at import time, before validate_training_setup binds check_mask)
import validate_training_setup  # noqa: E402

if __name__ == "__main__":
    sys.exit(validate_training_setup.main())
