import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.abspath(os.path.join(HERE, ".."))
BUNDLE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (TRAINING, BUNDLE):
    if p not in sys.path:
        sys.path.insert(0, p)
