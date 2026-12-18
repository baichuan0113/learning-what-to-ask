"""Kept only as a name-compatible shim: the v2 preflight lives in preflight_v2.py."""
import sys

from preflight_v2 import main

if __name__ == "__main__":
    sys.exit(main())
