"""Save a deterministic golden output of the *pristine* Stage-1 ``run_episode``
(plan section 11.3).  Run once BEFORE ``circuit_validation.py`` is modified:

    MTP_OFFLINE=1 python tests/golden/make_stage1_golden.py

The regression test ``tests/test_stage1_trace_capture_regression.py`` then
checks that ``run_episode(..., capture_maps=False)`` still reproduces every
field of this file bit-for-bit, and that ``capture_maps=True`` only *adds*
fields.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, BUNDLE)

import torch  # noqa: E402

from bank_adapter import load_bank_split  # noqa: E402
from circuit_validation import MODELS, run_episode  # noqa: E402

GOLDEN_PATH = os.path.join(HERE, "stage1_golden.json")
# (bank, split, row_idx, seed offset s): covers all three inventories
CASES = [
    ("episode_bank_debug", "train", 0, 0),
    ("episode_bank_debug", "train", 1, 0),
    ("episode_bank_debug", "train", 2, 3),
    ("episode_bank_main", "train", 0, 0),
    ("episode_bank_main", "train", 300, 0),
    ("episode_bank_main", "val", 5, 1),
]


def main():
    torch.set_num_threads(1)
    out = {"cases": [], "source_sha256": hashlib.sha256(
        open(os.path.join(BUNDLE, "circuit_validation.py"), "rb").read()).hexdigest()}
    for bank, split, row, s in CASES:
        ep = load_bank_split(os.path.join(BUNDLE, "data", "circuit_decoding", bank), split)[row]
        assert ep["row_idx"] == row
        for m in MODELS:
            seed = 10_000 * row + s
            traj = run_episode(ep, m, seed=seed)
            out["cases"].append({"bank": bank, "split": split, "row_idx": row, "s": s,
                                 "seed": seed, "model": m, "episode_id": ep["key"],
                                 "inventory": list(ep["inventory"]), "traj": traj})
    with open(GOLDEN_PATH, "w") as f:
        json.dump(out, f)
    print(f"wrote {GOLDEN_PATH}: {len(out['cases'])} cases, "
          f"pristine circuit_validation.py sha256={out['source_sha256']}")


if __name__ == "__main__":
    main()
