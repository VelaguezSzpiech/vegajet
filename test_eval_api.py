# SPDX-License-Identifier: AGPL-3.0-only
"""Discovery adapter for the repository root.

``tests/`` is intentionally not a Python package (the C++ tests live there
too), so ``python3 -m unittest discover`` at the root would otherwise find no
tests. This module delegates to the two CPU test files in ``tests/``. Targeted
runs keep working with ``-s tests -p ...``; ctest calls those directly.
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, "tests")
if TESTS not in sys.path:
    sys.path.insert(0, TESTS)


def load_tests(loader, standard_tests, pattern):
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromName("test_vj_eval"))
    suite.addTests(loader.loadTestsFromName("test_eval_client"))
    return suite
