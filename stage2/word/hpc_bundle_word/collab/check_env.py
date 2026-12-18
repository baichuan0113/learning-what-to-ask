"""Environment check for the collaborator's cluster (login node or inside the job): python packages, GPUs, base model.

    python collab/check_env.py            # exit 0 iff everything needed is present
"""

from __future__ import annotations

import glob
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, BUNDLE)
from stage2_word_guess.common import DEFAULT_BASE_MODEL, base_model_is_local_dir, base_model_ref  # noqa: E402

REQUIRED = {"torch": "2.8.0", "transformers": "4.57.1", "peft": "0.17.1", "accelerate": "1.10.1", "numpy": None, "scipy": None,
            "yaml": None, "tqdm": None, "safetensors": None, "pytest": None, "huggingface_hub": None}


def main() -> int:
    ok = True
    print(f"python {sys.version.split()[0]} ({sys.executable})")
    for mod, want in REQUIRED.items():
        try:
            m = importlib.import_module(mod)
            v = getattr(m, "__version__", "?")
            flag = "" if (want is None or v == want) else f"   (pinned {want}; other versions may work but are untested)"
            print(f"  {mod:<18} {v}{flag}")
        except Exception as e:  # noqa: BLE001
            print(f"  {mod:<18} MISSING ({e!r})")
            ok = False
    try:
        import torch
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        print(f"  cuda available {torch.cuda.is_available()}, {n} GPU(s)" + (f": {[torch.cuda.get_device_name(i) for i in range(n)]}" if n else ""))
        if n:
            print(f"  bf16 supported {torch.cuda.is_bf16_supported()}")
    except Exception as e:  # noqa: BLE001
        print(f"  torch cuda check failed: {e!r}")
    ref = base_model_ref(DEFAULT_BASE_MODEL)
    if base_model_is_local_dir(ref):
        shards = glob.glob(os.path.join(ref, "*.safetensors"))
        print(f"  base model: local directory {ref} ({len(shards)} safetensors shards)")
        ok &= bool(shards) and os.path.exists(os.path.join(ref, "tokenizer_config.json"))
    else:
        root = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub", "models--" + ref.replace("/", "--"), "snapshots")
        snaps = [s for s in glob.glob(os.path.join(root, "*")) if glob.glob(os.path.join(s, "*.safetensors"))]
        print(f"  base model: HF id {ref} -> {'cached at ' + snaps[0] if snaps else 'NOT in the local cache (set MTP_BASE_MODEL or run collab/download_model.sh)'}")
        ok &= bool(snaps)
    print("ENV OK" if ok else "ENV NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
