"""CPU tests for the official-1000 Movie Recommendation evaluator (mock model, no GPU, MTP_OFFLINE=1).

    cd hpc_bundle_movie && MTP_OFFLINE=1 python -m pytest evaluation/official/tests -q -p no:cacheprovider
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL = os.path.abspath(os.path.join(HERE, ".."))
BUNDLE = os.path.abspath(os.path.join(OFFICIAL, "..", ".."))
for p in (HERE, OFFICIAL, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["MTP_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")

CONFIG_PATH = os.path.join(OFFICIAL, "configs", "official1000_6cond.yaml")
TEST_PARTICLES = 2000            # reference posterior size for tests (200 000 in the real config)


@pytest.fixture(scope="session")
def cfg():
    import yaml
    with open(CONFIG_PATH) as f:
        c = yaml.safe_load(f)
    c["_config_path"] = CONFIG_PATH
    return c


@pytest.fixture(scope="session")
def all_episodes(cfg):
    from interactive_environment import load_official_episodes
    return load_official_episodes(os.path.join(BUNDLE, cfg["official_manifest"]))


@pytest.fixture(scope="session")
def episodes(all_episodes):
    return all_episodes[:3]


@pytest.fixture(scope="session")
def prompts(cfg):
    from interactive_environment import prompt_info
    return prompt_info(os.path.join(BUNDLE, cfg["prompt_dir"]))


@pytest.fixture(scope="session")
def test_cfg(cfg):
    """A test copy of the config: small reference posterior; everything else frozen as in the real config."""
    c = dict(cfg)
    c["diagnostics"] = dict(cfg["diagnostics"], n_particles=TEST_PARTICLES)
    return c
