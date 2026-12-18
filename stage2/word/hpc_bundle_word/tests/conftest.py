import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.abspath(os.path.join(HERE, ".."))
for p in (BUNDLE, os.path.join(BUNDLE, "stage2_word_guess")):
    if p not in sys.path:
        sys.path.insert(0, p)
