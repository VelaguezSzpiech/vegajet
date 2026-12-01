#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""tools/rig_queue.sh environment contract: the job sees the locked cards through the engine's own
selector (VJ_GPU_DEVICES) for a card subset, keeps VEGAJET_CARD_MASK for the tools that read the lock
list, never overrides a caller's VJ_GPU_DEVICES, and leaves VJ_GPU_DEVICES unset for a --rig window so
`vegajet bench --tp N` still pins itself to the first N cards.

Everything runs with RIG_LOCK_DIR / RIG_RESULTS pointed at a temporary directory: the lock files are
ordinary files, no device node is opened.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL = REPO_ROOT / "tools" / "rig_queue.sh"

# Prints exactly what the job inherited, as JSON, and exits 0.
DUMP = "import json, os; print(json.dumps({k: os.environ.get(k) for k in " \
       "('VJ_GPU_DEVICES', 'VEGAJET_CARD_MASK')}))"


class TestRigQueueEnv(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="test-rig-queue-")
        self.base = Path(self._td.name)
        self.env = {k: v for k, v in os.environ.items() if k not in ("VJ_GPU_DEVICES", "VEGAJET_CARD_MASK")}
        self.env.update({
            "RIG_LOCK_DIR": str(self.base / "locks"),
            "RIG_RESULTS": str(self.base / "results"),
            "RIG_N_CARDS": "4",
        })

    def tearDown(self) -> None:
        self._td.cleanup()

    def _run(self, args: list[str], extra_env: dict[str, str] | None = None) -> dict:
        env = dict(self.env)
        if extra_env:
            env.update(extra_env)
        cp = subprocess.run(["bash", str(TOOL), *args, "--", sys.executable, "-c", DUMP],
                            env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        return json.loads(cp.stdout)

    def test_card_subset_exports_both_selectors(self) -> None:
        self.assertEqual(self._run(["--cards", "1,2"]), {"VJ_GPU_DEVICES": "1,2", "VEGAJET_CARD_MASK": "1,2"})
        self.assertEqual(self._run(["--cards", "3"]), {"VJ_GPU_DEVICES": "3", "VEGAJET_CARD_MASK": "3"})

    def test_caller_selection_is_never_overridden(self) -> None:
        got = self._run(["--cards", "1,2"], {"VJ_GPU_DEVICES": "0,3"})
        self.assertEqual(got, {"VJ_GPU_DEVICES": "0,3", "VEGAJET_CARD_MASK": "1,2"})

    def test_whole_rig_window_leaves_selection_unset(self) -> None:
        # --rig takes every card but must not pin the engine: `bench --tp N` picks the first N itself.
        self.assertEqual(self._run(["--rig"]), {"VJ_GPU_DEVICES": None, "VEGAJET_CARD_MASK": "0,1,2,3"})
        # The serialized record still names the locked cards.
        lines = (self.base / "results").glob("*.jsonl")
        rows = [json.loads(line) for path in lines for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["cards"] for row in rows], ["0,1,2,3"])

    def test_an_out_of_range_card_is_refused_before_locking(self) -> None:
        env = dict(self.env)
        cp = subprocess.run(["bash", str(TOOL), "--cards", "9", "--", sys.executable, "-c", DUMP],
                            env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(cp.returncode, 2, cp.stderr)
        self.assertIn("bad card", cp.stderr)


if __name__ == "__main__":
    unittest.main()
