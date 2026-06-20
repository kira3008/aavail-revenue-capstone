#!/usr/bin/env python3
"""
run_tests.py — run the ENTIRE unit-test suite with one command:

    python run_tests.py

It (1) generates the demo data if missing, (2) trains the test-mode models once
so the API/model tests have something to load, then (3) discovers and runs every
test in ``unittests/``. Exit code is non-zero if anything fails (CI friendly).
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main():
    from unittests.fixtures import ensure_test_models
    print(">> preparing data and test models ...")
    ensure_test_models()

    print(">> running unit tests ...\n")
    loader = unittest.TestLoader()
    suite = loader.discover(os.path.join(ROOT, "unittests"),
                            pattern="*Tests.py", top_level_dir=ROOT)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
