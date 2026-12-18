import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
E4 = os.path.abspath(os.path.join(HERE, ".."))
BUNDLE = os.path.abspath(os.path.join(E4, ".."))
EVAL = os.path.join(BUNDLE, "evaluation")
for p in (E4, EVAL, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["MTP_OFFLINE"] = "1"

CONFIG4 = os.path.join(EVAL, "configs", "official300_4cond.yaml")
CONFIG_E70 = os.path.join(EVAL, "configs", "official300_base_elboeig_70bdistill.yaml")


@pytest.fixture(scope="session")
def cfg4():
    import yaml
    with open(CONFIG4) as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def e70_root(cfg4):
    from model_loader import resolve
    root = resolve(cfg4["reuse"]["source_dir"])
    if not os.path.exists(os.path.join(root, "overall_results.json")):
        pytest.skip("E70 source run not present")
    return root
