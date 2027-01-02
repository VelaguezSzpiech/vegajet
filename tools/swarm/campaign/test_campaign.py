import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import campaign as c


class Campaign(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.task = {"id": "cpu", "goal": "check", "verify": ["/usr/bin/true"]}
        self.cfg = {
            "repo": os.environ["FIXTURE_REPO"],
            "tasks": [self.task],
            "seconds": 90,
            "attempts": 2,
        }

    def run_plan(self):
        c.prepare(self.d, self.cfg, False)
        c.run(self.d)
        return json.loads((self.d / "state.json").read_text())

    def test_isolate_failed_branch(self):
        self.cfg["tasks"] = [
            dict(self.task, id="broken", verify=["/usr/bin/false"]),
            dict(self.task, id="child", needs=["broken"]),
            self.task,
        ]
        state = self.run_plan()
        self.assertEqual(
            [state["tasks"][i]["status"] for i in ["broken", "child", "cpu"]],
            ["blocked", "deferred", "verified"],
        )
        self.assertEqual(state["tasks"]["broken"]["tries"], 2)
        self.assertEqual(state["status"], "incomplete")

    def test_commit_preflight(self):
        self.task["needs_commits"] = True
        with self.assertRaisesRegex(ValueError, "commits"):
            self.run_plan()

    def test_cycle(self):
        self.task["needs"] = ["cpu"]
        with self.assertRaises(ValueError):
            self.run_plan()

    def test_manual_stop(self):
        (self.d / "stop").touch()
        self.assertEqual(self.run_plan()["status"], "stopped")

    def test_timeout(self):
        self.task.update(timeout=1, verify=["/usr/bin/sleep", "30"])
        self.cfg["attempts"] = 1
        self.assertEqual(self.run_plan()["tasks"]["cpu"]["status"], "blocked")

    def test_deadline(self):
        self.cfg["seconds"] = 1
        self.task["verify"] = ["/usr/bin/sleep", "10"]
        self.assertEqual(self.run_plan()["status"], "expired")

    def test_path_escape(self):
        for path in [
            "../bad",
            "/etc/passwd",
            ".git/config",
            ".env",
            "abc/.git/hooks/post-checkout",
        ]:
            with self.assertRaises(ValueError):
                c.safe(self.d, path)

    def test_quota(self):
        self.assertTrue(c.quota("HTTP 429: too many requests"))
        self.assertFalse(c.quota("missing permission"))

    def test_numeric_noise_is_not_quota(self):
        self.assertFalse(c.quota("failed to parse input on line 429"))

    def test_fallback_once(self):
        reply = (
            0,
            json.dumps({"modelUsage": {"claude-haiku-test": {}}, "result": "ok"}),
        )
        with patch.object(
            c, "invoke", side_effect=[(1, "HTTP 429: too many requests"), reply, reply]
        ) as worker:
            for _ in range(2):
                self.assertEqual(
                    c.model_call(self.d, self.d, c.DEEP, "hello", time.time() + 1), "ok"
                )
            self.assertEqual(len(worker.call_args_list), 3)
            self.assertIn("haiku", worker.call_args_list[-1].args[1])

    def test_requires_explicit_commit_permission_for_harness(self):
        self.task["work"] = ["/usr/bin/python3", "tools/vj_loop.py"]
        with self.assertRaisesRegex(ValueError, "commits"):
            self.run_plan()

    def test_budget_boundary(self):
        self.cfg["budget"] = 1
        self.assertEqual(self.run_plan()["status"], "complete")

    def test_recover(self):
        c.prepare(self.d, self.cfg, False)
        s = json.loads((self.d / "state.json").read_text())
        s["tasks"]["cpu"].update(status="running", tries=1)
        c.save(self.d, s)
        c.run(self.d)
        self.assertEqual(
            json.loads((self.d / "state.json").read_text())["tasks"]["cpu"]["tries"], 2
        )

    def test_safety(self):
        self.task["verify"] = ["/usr/bin/python3", "-c", "raise SystemExit(78)"]
        self.assertEqual(self.run_plan()["status"], "safety-stop")


if __name__ == "__main__":
    unittest.main()
