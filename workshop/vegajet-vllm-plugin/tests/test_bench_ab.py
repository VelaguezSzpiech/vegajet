# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for C6 matched A/B/A benchmark comparator logic."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("bench_ab", ROOT / "scripts" / "bench_ab.py")
bench_ab = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(bench_ab)


def test_aba_accelerated_vs_functional_vs_drift() -> None:
    # >1% gain vs both controls with low drift -> ACCELERATED
    r1 = bench_ab.evaluate_aba([100.0, 100.2], [103.5, 103.7], [99.9, 100.1])
    assert r1["verdict"] == "ACCELERATED"

    # Neutral (<1% gain) -> FUNCTIONAL_ONLY (never labeled accelerated)
    r2 = bench_ab.evaluate_aba([100.0, 100.2], [100.5, 100.6], [100.1, 100.0])
    assert r2["verdict"] == "FUNCTIONAL_ONLY"

    # High drift (>2% between A1 and A2) -> INCONCLUSIVE_DRIFT
    r3 = bench_ab.evaluate_aba([100.0, 100.0], [105.0, 105.0], [103.0, 103.0])
    assert r3["verdict"] == "INCONCLUSIVE_DRIFT"
