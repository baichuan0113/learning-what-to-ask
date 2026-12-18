"""CPU tests for the v2 evaluator (mock model, no GPU, MTP_OFFLINE=1).  Run ALONE (module names collide with the
frozen v1 test suite in evaluation/official/tests):

    cd hpc_bundle_movie && MTP_OFFLINE=1 python -m pytest evaluation/official_v2/tests -q -p no:cacheprovider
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

# cache the v2 modules under their names before any test can put another directory in front of sys.path
import interactive_environment, model_loader, metrics, evaluate_official_movie, compare_multi_conditions  # noqa: E402,F401
import report_multi_evaluation, gate_verdict, preflight_v2  # noqa: E402,F401
assert evaluate_official_movie.__file__.startswith(OFFICIAL), evaluate_official_movie.__file__

CONFIG_PATH = os.path.join(OFFICIAL, "configs", "gate1_synthetic200.yaml")
TEST_PARTICLES = 2000            # reference posterior size for tests (200 000 in the real config)
TEST_ROWS = 3


@pytest.fixture(scope="session")
def cfg():
    import yaml
    with open(CONFIG_PATH) as f:
        c = yaml.safe_load(f)
    c["_config_path"] = CONFIG_PATH
    return c


@pytest.fixture(scope="session")
def test_cfg(cfg):
    """A test copy of the gate config: 3 synthetic rows, small reference posterior; everything else as in the real config."""
    c = dict(cfg)
    c["rows"] = dict(cfg["rows"], limit=TEST_ROWS)
    c["expected_rows"] = TEST_ROWS
    c["diagnostics"] = dict(cfg["diagnostics"], n_particles=TEST_PARTICLES)
    return c


@pytest.fixture(scope="session")
def episodes(test_cfg):
    from interactive_environment import load_episodes
    return load_episodes(test_cfg)


@pytest.fixture(scope="session")
def prompts(cfg):
    """{protocol: prompt_info}."""
    from interactive_environment import prompt_info
    from model_loader import resolve
    return {p: prompt_info(resolve(d)) for p, d in cfg["prompt_dirs"].items()}
