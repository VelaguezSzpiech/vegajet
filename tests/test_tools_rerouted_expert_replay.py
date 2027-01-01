# SPDX-License-Identifier: AGPL-3.0-only
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rerouted_expert_replay as replay


class Capture:
    def __init__(self, rows):
        self.text = "".join(json.dumps(row) + "\n" for row in rows)

    def open(self, *args, **kwargs):
        return io.BytesIO(self.text.encode()) if args and args[0] == "rb" else io.StringIO(self.text)


def row(split, batch, ids, values, gates=None, token_weight=1):
    return {"split": split, "batch": batch, "token_weight": token_weight,
            "candidates": [{"expert": e, "gate": g, "output": [v]}
                           for e, v, g in zip(ids, values, gates or [1] * len(ids))]}


def swap_fixture():
    out = []
    for split in ("calibration", "heldout"):
        out.extend([row(split, "step0", [0, 2, 1, 3], [1, 1, 0, 0]),
                    row(split, "step0", [1, 2, 0, 3], [1, 0, 1, 0]),
                    row(split, "step0", [2, 3, 0, 1], [10, 0, 0, 0]),
                    row(split, "step0", [3, 2, 1, 0], [10, 10, 0, 0])])
    return Capture(out)


class Replay(unittest.TestCase):
    def test_exact_swap_beats_baseline_and_union(self):
        result = replay.replay(swap_fixture(), 4, 1, [25])
        item = result["results"][0]
        self.assertEqual(item["baseline_keep"], [0, 2, 3])
        self.assertEqual(item["refined_keep"], [1, 2, 3])
        self.assertEqual(item["accepted_swaps"], [{"removed": 0, "restored": 1}])
        self.assertGreater(item["baseline"]["heldout"]["relative_l2"], 0)
        self.assertEqual(item["refined"]["heldout"]["relative_l2"], 0)
        self.assertEqual(item["refined"]["heldout"]["reference_union_max"], 4)
        self.assertEqual(item["refined"]["heldout"]["candidate_union_max"], 3)

    def test_pin_and_existing_keep(self):
        result = replay.replay(swap_fixture(), 4, 1, [25], pins=[0])
        self.assertIn(0, result["results"][0]["refined_keep"])
        with self.assertRaises(ValueError):
            replay.replay(swap_fixture(), 4, 1, [25], pins=[0], initial_keep=[1, 2, 3])
        result = replay.replay(swap_fixture(), 4, 1, [30], initial_keep=[1, 2, 3])
        self.assertEqual(result["initial_count"], 3)
        self.assertEqual(result["initial"]["heldout"]["relative_l2"], 0)

    def test_exact_gate_renormalization(self):
        capture = Capture([row(split, 1, [0, 1, 2], [4, 0, 4], [3, 1, 1])
                           for split in ("calibration", "heldout")])
        # Reference 3, new output 4, relative L2 = 1/3.
        result = replay.evaluate(capture, 3, 2, [{0, 2}])[0]
        self.assertAlmostEqual(result["heldout"]["relative_l2"], 1 / 3)

    def test_incomplete_capture_never_reports_quality_or_union(self):
        capture = Capture([row(split, "b", [0, 1], [3, 1])
                           for split in ("calibration", "heldout")])
        result = replay.evaluate(capture, 4, 2, [{1, 2, 3}])[0]["heldout"]
        self.assertFalse(result["complete"])
        self.assertEqual(result["unsupported_rows"], 1)
        self.assertIsNone(result["relative_l2"])
        self.assertIsNone(result["candidate_union_max"])

    def test_selection_does_not_consult_heldout(self):
        capture = swap_fixture()
        altered = [json.loads(line) for line in capture.text.splitlines()]
        for item in altered:
            if item["split"] == "heldout":
                for c in item["candidates"]:
                    c["output"] = [c["expert"] * 100 + 1]
        a = replay.replay(capture, 4, 1, [25])["results"][0]
        b = replay.replay(Capture(altered), 4, 1, [25])["results"][0]
        self.assertEqual(a["refined_keep"], b["refined_keep"])
        self.assertNotEqual(a["refined"]["heldout"], b["refined"]["heldout"])

    def test_cli_default_conservative_sweep(self):
        capture = Capture([row(split, "step0", [i] + [e for e in range(10) if e != i],
                               [1] * 10) for split in ("calibration", "heldout") for i in range(10)])
        stdout = io.StringIO()
        with patch.object(Path, "open", side_effect=capture.open), contextlib.redirect_stdout(stdout):
            rc = replay.main(["capture.jsonl", "--expert-count", "10", "--top-k", "1"])
        self.assertEqual(rc, 0)
        data = json.loads(stdout.getvalue())
        self.assertEqual([x["actual_drop_count"] for x in data["results"]], [1, 2, 3])
        self.assertEqual([x["refined"]["heldout"]["candidate_union_max"] for x in data["results"]], [9, 8, 7])
        self.assertEqual([x["refined"]["heldout"]["relative_l2"] for x in data["results"]], [0, 0, 0])
        self.assertEqual(len(data["capture_sha256"]), 64)

    def test_validation(self):
        invalid = [row("heldout", 1, [0, 0], [1, 2]),
                   row("calibration", 1, [0, 1], [1, 2], [0, 1]),
                   row("calibration", 1, [0, 1], [float("nan"), 2])]
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ValueError):
                list(replay.rows(Capture([item]), 2, 1))
        with self.assertRaises(ValueError):
            replay.replay(swap_fixture(), 4, 1, [31])


if __name__ == "__main__":
    unittest.main()
