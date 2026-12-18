"""Fixtures for the 70B Movie Recommendation teacher tests (CPU only, mock teacher; plan section 21).

Everything runs on a MINIATURE bank (the first rows of episode_bank_debug, copied to a temp dir with its own
manifest hash) so the tests never touch the frozen main bank / traces and can run before Job M-A has finished.
The Bayesian reference (ELBO+EIG traces + frozen-compiler SFT) for those rows is generated with the frozen
Stage-2 modules; the 70B side is exercised with ``teacher_backends.MockTeacher``.
"""
import copy
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
T70 = os.path.abspath(os.path.join(HERE, ".."))
BUNDLE = os.path.abspath(os.path.join(T70, ".."))
for p in (T70, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MTP_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

DEBUG_BANK = os.path.join(BUNDLE, "data", "movie_recommendation", "episode_bank_debug")
SMALL_N = {"train": 3, "val": 2, "synthetic_test": 1}
TEST_PARTICLES = 20_000            # reference-posterior particles in the tests (200 000 in the jobs)


def mock_teacher(**kw):
    """MockTeacher sharing the test reference posterior (same particles / seed as the diagnostics)."""
    from teacher_backends import MockTeacher
    kw.setdefault("n_particles", TEST_PARTICLES)
    kw.setdefault("seed", 0)
    return MockTeacher(**kw)


def dump_cfg(cfg: dict, path) -> str:
    import yaml
    with open(path, "w") as f:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, f)
    return str(path)


@pytest.fixture(scope="session")
def cfg():
    from common import DEFAULT_CONFIG, load_config
    return load_config(DEFAULT_CONFIG)


@pytest.fixture(scope="session")
def prompts():
    from sft_format import load_prompts
    return load_prompts()


@pytest.fixture(scope="session")
def small_bank(tmp_path_factory):
    d = tmp_path_factory.mktemp("bank_small")
    with open(os.path.join(DEBUG_BANK, "bank_manifest.json")) as f:
        m = json.load(f)
    for split, n in SMALL_N.items():
        with open(os.path.join(DEBUG_BANK, f"{split}.jsonl")) as f:
            rows = [json.loads(l) for l in f if l.strip()][:n]
        assert len(rows) == n, (split, len(rows))
        with open(d / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        m["splits"][split]["rows"] = len(rows)
    with open(d / "bank_manifest.json", "w") as f:
        json.dump(m, f, indent=1)
    shutil.copy(os.path.join(DEBUG_BANK, "title_vocabulary.json"), d / "title_vocabulary.json")
    return str(d)


@pytest.fixture(scope="session")
def small_ref(tmp_path_factory, small_bank):
    """ELBO+EIG reference traces (all three splits) + frozen-compiler SFT (train/val) on the small bank."""
    import torch
    torch.set_num_threads(1)
    from compile_sft_dataset import main as compile_main
    from generate_master_traces import rollout_rows
    from master_trace_schema import bank_info, load_raw_bank_split, trace_path, write_jsonl_atomic
    root = tmp_path_factory.mktemp("ref")
    traces, sft = str(root / "master_traces"), str(root / "sft" / "movie_sft_v1")
    bank = bank_info(small_bank)
    for split in SMALL_N:
        raw = load_raw_bank_split(small_bank, split)
        recs = rollout_rows(raw, split, bank, ["elbo_eig"], 0, workers=1, opts={"diag_particles": TEST_PARTICLES})
        write_jsonl_atomic(trace_path(traces, split, "elbo_eig"), recs["elbo_eig"])
    assert compile_main(["--traces-dir", traces, "--out-dir", sft, "--teachers", "elbo_eig"]) == 0
    return {"traces": traces, "sft": sft}


@pytest.fixture(scope="session")
def mini_cfg(tmp_path_factory, cfg, small_bank, small_ref):
    """The real teacher config re-pointed at the miniature bank / reference and a temp output tree."""
    from master_trace_schema import bank_info
    root = tmp_path_factory.mktemp("t70")
    c = copy.deepcopy(cfg)
    c["bank"] = small_bank
    c["debug_bank"] = small_bank
    c["expected_bank_manifest_sha256"] = bank_info(small_bank)["bank_manifest_hash"]
    c["reference_traces_dir"] = small_ref["traces"]
    c["reference_sft_dir"] = small_ref["sft"]
    c["reference_teachers"] = ["elbo_eig"]
    c["traces_dir"], c["sft_dir"], c["frozen_dir"] = str(root / "traces"), str(root / "sft"), str(root / "frozen")
    c["diagnostics"] = {"n_particles": TEST_PARTICLES, "seed": 0, "tau": 0.1, "workers": 1}
    c["smoke"] = dict(c["smoke"], bank="debug", splits=["train", "val"], wave_size=2, bench_rows=0,
                      report=str(root / "smoke_report.md"))
    c["_n"] = dict(SMALL_N)
    return c


@pytest.fixture(scope="session")
def bank(mini_cfg):
    from master_trace_schema import bank_info
    return bank_info(mini_cfg["bank"])


@pytest.fixture(scope="session")
def raw_train(mini_cfg):
    from master_trace_schema import load_raw_bank_split
    return load_raw_bank_split(mini_cfg["bank"], "train")


@pytest.fixture(scope="session")
def mock_records(mini_cfg, bank, prompts, raw_train):
    """The small train split rolled out by the EIG mock teacher, with the post-hoc diagnostics attached."""
    from diagnose_70b_traces import add_diagnostics
    from generate_70b_master_traces import EpisodeState, run_wave
    states = [EpisodeState(i, raw_train[i], "train", mini_cfg) for i in range(len(raw_train))]
    recs = run_wave(mock_teacher(policy="eig", final="map"), prompts, mini_cfg, bank, states, 0)
    add_diagnostics(recs, TEST_PARTICLES, 0, 0.1, workers=1)
    return recs
