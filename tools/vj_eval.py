#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Repository-local wrapper so ``python3 tools/vj_eval.py`` matches ``python3 -m eval.vj_eval``."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.vj_eval import main  # noqa: E402

raise SystemExit(main())
