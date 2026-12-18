"""Path setup + the official evaluator's mock model / tokenizer for the read-out diagnostics tests."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DIAG = os.path.abspath(os.path.join(HERE, ".."))
OFFICIAL = os.path.abspath(os.path.join(DIAG, "..", "official"))
OFFICIAL_TESTS = os.path.join(OFFICIAL, "tests")
BUNDLE = os.path.abspath(os.path.join(DIAG, "..", ".."))
for p in (DIAG, OFFICIAL, OFFICIAL_TESTS, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["MTP_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")

from helpers import MockModel, MockTokenizer  # noqa: E402,F401  (evaluation/official/tests/helpers.py)

CONFIG_PATH = os.path.join(DIAG, "configs", "readout_diagnostics.yaml")
