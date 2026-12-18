import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE2_DIR = os.path.abspath(os.path.join(HERE, ".."))
STAGE1_DIR = STAGE2_DIR if os.path.exists(os.path.join(STAGE2_DIR, "circuit_hypotheses.py")) else \
    os.path.abspath(os.path.join(HERE, "..", "..", "..", "section2.1", "circuit"))
for p in (STAGE2_DIR, STAGE1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture(scope="session")
def official_manifest():
    """Frozen official test set: the on-disk manifest when present (works
    offline), otherwise built in memory from the HF dataset."""
    from official_test_manifest import MANIFEST_PATH, build_manifest, load_manifest
    if os.path.exists(MANIFEST_PATH):
        return load_manifest(MANIFEST_PATH)
    return build_manifest()


@pytest.fixture(scope="session")
def official_theta(official_manifest):
    return frozenset(official_manifest["theta_stars"])


# ---------------------------------------------------------------------------
# Stage-2 pre-Job-D fixtures: a tiny paired Master Trace set + compiled SFT set
# built from the first rows of the debug bank (all three teachers, train + val).
# ---------------------------------------------------------------------------
SMALL_N = {"train": 4, "val": 3}
DEBUG_BANK = os.path.join(STAGE2_DIR, "data", "circuit_decoding", "episode_bank_debug")


@pytest.fixture(scope="session")
def small_bank(tmp_path_factory):
    """A miniature frozen bank (first rows of episode_bank_debug) so that
    trace/bank consistency checks are exact."""
    import json
    import shutil
    d = tmp_path_factory.mktemp("bank_small")
    shutil.copy(os.path.join(DEBUG_BANK, "bank_manifest.json"), d / "bank_manifest.json")
    for split, n in SMALL_N.items():
        with open(os.path.join(DEBUG_BANK, f"{split}.jsonl")) as f:
            rows = [json.loads(l) for l in f if l.strip()][:n]
        with open(d / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return str(d)


@pytest.fixture(scope="session")
def small_traces(tmp_path_factory, small_bank):
    import torch
    torch.set_num_threads(1)
    from generate_master_traces import rollout_rows
    from master_trace_schema import TEACHERS, bank_info, load_raw_bank_split, trace_path, write_jsonl_atomic
    d = str(tmp_path_factory.mktemp("traces_small"))
    bank = bank_info(small_bank)
    for split in SMALL_N:
        raw = load_raw_bank_split(small_bank, split)
        for t in TEACHERS:
            recs = rollout_rows(raw, split, bank, t, 0, workers=1)
            write_jsonl_atomic(trace_path(d, split, t), recs)
    return d


@pytest.fixture(scope="session")
def small_sft(tmp_path_factory, small_traces):
    from compile_sft_dataset import main as compile_main
    d = str(tmp_path_factory.mktemp("sft_small") / "circuit_sft_v1")
    assert compile_main(["--traces-dir", small_traces, "--out-dir", d]) == 0
    return d
