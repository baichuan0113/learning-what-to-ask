import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
T70 = os.path.abspath(os.path.join(HERE, ".."))
BUNDLE = os.path.abspath(os.path.join(T70, ".."))
for p in (T70, BUNDLE, os.path.join(BUNDLE, "evaluation")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["MTP_OFFLINE"] = "1"


@pytest.fixture(scope="session")
def cfg():
    from common import DEFAULT_CONFIG, load_config
    return load_config(DEFAULT_CONFIG)


@pytest.fixture(scope="session")
def bank(cfg):
    from common import resolve
    from master_trace_schema import bank_info
    return bank_info(resolve(cfg["bank"]))


@pytest.fixture(scope="session")
def pinfo(cfg):
    from common import resolve
    from interactive_environment import prompt_info
    return prompt_info(resolve(cfg["prompt_dir"]))


@pytest.fixture(scope="session")
def raw_train(cfg):
    from common import resolve
    from master_trace_schema import load_raw_bank_split
    return load_raw_bank_split(resolve(cfg["bank"]), "train")


@pytest.fixture(scope="session")
def mock_records(cfg, bank, pinfo, raw_train):
    """6 train episodes rolled out with the exact-EIG mock teacher (CPU)."""
    from generate_70b_master_traces import EpisodeState, run_wave
    from teacher_backends import MockTeacher
    states = [EpisodeState(i, raw_train[i], "train") for i in range(6)]
    return run_wave(MockTeacher(policy="eig", final="map"), pinfo["prompts"], pinfo, cfg, bank, states, 0)
