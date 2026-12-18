import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
if BUNDLE not in sys.path:
    sys.path.insert(0, BUNDLE)
os.environ.setdefault("MTP_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

DEBUG_BANK = os.path.join(BUNDLE, "data", "movie_recommendation", "episode_bank_debug")
SMALL_N = {"train": 3, "val": 2}
TEST_DIAG_PARTICLES = 20_000


@pytest.fixture(scope="session")
def official_manifest():
    from movie_task import load_official_manifest
    return load_official_manifest()


@pytest.fixture(scope="session")
def exclusions(official_manifest):
    from movie_task import official_exclusions
    return official_exclusions(official_manifest)


@pytest.fixture(scope="session")
def small_bank(tmp_path_factory):
    """A miniature frozen bank (first rows of episode_bank_debug) so trace/bank checks are exact."""
    d = tmp_path_factory.mktemp("bank_small")
    with open(os.path.join(DEBUG_BANK, "bank_manifest.json")) as f:
        m = json.load(f)
    for split, n in SMALL_N.items():
        with open(os.path.join(DEBUG_BANK, f"{split}.jsonl")) as f:
            rows = [json.loads(l) for l in f if l.strip()][:n]
        with open(d / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        m["splits"][split]["rows"] = len(rows)
    with open(os.path.join(DEBUG_BANK, "synthetic_test.jsonl")) as f:
        rows = [json.loads(l) for l in f if l.strip()][:1]
    with open(d / "synthetic_test.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    m["splits"]["synthetic_test"]["rows"] = 1
    with open(d / "bank_manifest.json", "w") as f:
        json.dump(m, f, indent=1)
    shutil.copy(os.path.join(DEBUG_BANK, "title_vocabulary.json"), d / "title_vocabulary.json")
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
        recs = rollout_rows(raw, split, bank, TEACHERS, 0, workers=1, opts={"diag_particles": TEST_DIAG_PARTICLES})
        for t in TEACHERS:
            write_jsonl_atomic(trace_path(d, split, t), recs[t])
    return d


@pytest.fixture(scope="session")
def small_sft(tmp_path_factory, small_traces):
    from compile_sft_dataset import main as compile_main
    d = str(tmp_path_factory.mktemp("sft_small") / "movie_sft_v1")
    assert compile_main(["--traces-dir", small_traces, "--out-dir", d]) == 0
    return d
