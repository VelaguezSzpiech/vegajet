#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for tools/load_once_harness.py against its local mock HTTP server.

Exercises multi-case campaigns, pass/fail assertions (substring, exact token count,
token sequence parity, latency/tok-s budgets), consolidated JSON report schema,
amortization accounting, external --server-url mode, CLI --self-test, and clean
server shutdown — all with zero GPU usage.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS_PATH = REPO_ROOT / "tools" / "load_once_harness.py"


def load_harness():
    spec = importlib.util.spec_from_file_location("load_once_harness", HARNESS_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestLoadOnceHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.dont_write_bytecode = True
        cls.mod = load_harness()

    def test_multi_case_pass_and_schema(self) -> None:
        cases = [
            {
                "id": "chat_1",
                "endpoint": "/v1/chat/completions",
                "prompt": "Hello world",
                "max_tokens": 5,
                "temperature": 0.0,
                "seed": 11,
                "ctx": 4096,
                "expected_substr": "mock_ok",
                "expected_tokens": 5,
                "max_latency_ms": 5000.0,
                "min_tok_s": 1.0,
            },
            {
                "id": "cmpl_2",
                "endpoint": "/v1/completions",
                "prompt": "int main() {",
                "max_tokens": 4,
                "temperature": 0.0,
                "seed": 22,
                "ctx": 8192,
                "expected_substr": ["mock_ok", "prompt_12"],
                "expected_tokens": 4,
            },
            {
                "id": "chat_3",
                "endpoint": "/v1/chat/completions",
                "prompt": "Third case for amortization",
                "max_tokens": 6,
                "temperature": 0.0,
                "seed": 33,
                "ctx": 4096,
                "expected_substr": "mock_ok",
            },
        ]
        report = self.mod.run_campaign(cases, backend="mock", mock_load_s=0.05)

        self.assertEqual(report["schema"], "vegajet.load_once_campaign.v1")
        self.assertEqual(report["backend"], "mock")
        self.assertTrue(report["created_utc"].endswith("Z"))

        summary = report["summary"]
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["total_cases"], 3)
        self.assertEqual(summary["passed_cases"], 3)
        self.assertEqual(summary["failed_cases"], 0)
        self.assertGreaterEqual(summary["model_load_s"], 0.04)
        self.assertGreater(summary["total_infer_s"], 0.0)
        self.assertEqual(summary["total_completion_tokens"], 15)
        self.assertGreater(summary["avg_tok_s"], 0.0)

        amort = summary["amortization"]
        self.assertEqual(amort["loads_performed"], 1)
        self.assertEqual(amort["loads_saved"], 2)
        self.assertGreater(amort["estimated_time_saved_s"], 0.0)
        self.assertGreater(amort["speedup_vs_cold"], 1.0)

        self.assertEqual(len(report["cases"]), 3)
        for row in report["cases"]:
            self.assertTrue(row["ok"], row)
            self.assertEqual(row["http_status"], 200)
            self.assertIsNone(row["error"])
            self.assertGreater(row["latency_ms"], 0.0)
            self.assertGreater(row["tok_s"], 0.0)

    def test_assertion_failures_reported_cleanly(self) -> None:
        def fixed_responder(payload):
            return {
                "text": "alpha beta gamma",
                "tokens": ["alpha", "beta", "gamma"],
                "prompt_tokens": 3,
                "completion_tokens": 3,
                "finish_reason": "stop",
            }

        cases = [
            {
                "id": "pass_exact_tokens",
                "prompt": "p1",
                "max_tokens": 3,
                "expected_substr": "beta",
                "expected_tokens": ["alpha", "beta", "gamma"],
            },
            {
                "id": "fail_substr",
                "prompt": "p2",
                "max_tokens": 3,
                "expected_substr": "missing_needle",
            },
            {
                "id": "fail_token_seq",
                "prompt": "p3",
                "max_tokens": 3,
                "expected_tokens": ["alpha", "WRONG", "gamma"],
            },
            {
                "id": "fail_token_count",
                "prompt": "p4",
                "max_tokens": 3,
                "expected_tokens": 99,
            },
            {
                "id": "fail_min_tok_s",
                "prompt": "p5",
                "max_tokens": 3,
                "min_tok_s": 1e12,
            },
        ]
        report = self.mod.run_campaign(cases, backend="mock", mock_responder=fixed_responder)

        summary = report["summary"]
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["total_cases"], 5)
        self.assertEqual(summary["passed_cases"], 1)
        self.assertEqual(summary["failed_cases"], 4)

        by_id = {c["id"]: c for c in report["cases"]}
        self.assertTrue(by_id["pass_exact_tokens"]["ok"])
        self.assertFalse(by_id["fail_substr"]["ok"])
        self.assertEqual(by_id["fail_substr"]["assertions"]["expected_substr"]["missing"], ["missing_needle"])
        self.assertFalse(by_id["fail_token_seq"]["ok"])
        self.assertEqual(by_id["fail_token_seq"]["assertions"]["expected_tokens"]["first_diff"], 1)
        self.assertFalse(by_id["fail_token_count"]["ok"])
        self.assertEqual(by_id["fail_token_count"]["assertions"]["expected_tokens"]["actual"], 3)
        self.assertFalse(by_id["fail_min_tok_s"]["ok"])
        self.assertFalse(by_id["fail_min_tok_s"]["assertions"]["min_tok_s"]["ok"])

    def test_external_server_url_and_clean_shutdown(self) -> None:
        srv = self.mod.LocalMockServer()
        url = srv.start()
        try:
            cases = [
                {"id": "ext_1", "prompt": "one", "max_tokens": 4, "expected_substr": "mock_ok"},
                {"id": "ext_2", "prompt": "two", "max_tokens": 4, "expected_substr": "mock_ok"},
            ]
            report = self.mod.run_campaign(cases, backend="serve", server_url=url)
            self.assertEqual(report["backend"], "external")
            self.assertTrue(report["summary"]["ok"])
            self.assertEqual(report["summary"]["amortization"]["loads_performed"], 0)
            self.assertEqual(len(srv.requests), 2)
        finally:
            srv.stop()

        # Verify server is cleanly shut down and refuses connections.
        with self.assertRaises((urllib.error.URLError, OSError)):
            urllib.request.urlopen(url + "/health", timeout=1.0)

    def test_cli_self_test_and_manifest_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_self = Path(tmp) / "self_test_results.json"
            proc = subprocess.run(
                [sys.executable, str(HARNESS_PATH), "--self-test", "--out", str(out_self)],
                capture_output=True,
                text=True,
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("load_once_harness: PASS", proc.stdout)
            doc = json.loads(out_self.read_text(encoding="utf-8"))
            self.assertEqual(doc["schema"], "vegajet.load_once_campaign.v1")
            self.assertTrue(doc["summary"]["ok"])
            self.assertEqual(doc["summary"]["total_cases"], 3)

            # Also test CLI with an explicit manifest file containing a failing assertion (rc == 1).
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "cases": [
                            {"id": "ok_case", "prompt": "hi", "max_tokens": 4, "expected_substr": "mock_ok"},
                            {"id": "bad_case", "prompt": "hi", "max_tokens": 4, "expected_substr": "never_present"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            out_fail = Path(tmp) / "fail_results.json"
            proc_fail = subprocess.run(
                [
                    sys.executable,
                    str(HARNESS_PATH),
                    "--mock-server",
                    "--manifest",
                    str(manifest),
                    "--out",
                    str(out_fail),
                ],
                capture_output=True,
                text=True,
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                check=False,
            )
            self.assertEqual(proc_fail.returncode, 1, proc_fail.stdout + proc_fail.stderr)
            doc_fail = json.loads(out_fail.read_text(encoding="utf-8"))
            self.assertFalse(doc_fail["summary"]["ok"])
            self.assertEqual(doc_fail["summary"]["passed_cases"], 1)
            self.assertEqual(doc_fail["summary"]["failed_cases"], 1)


if __name__ == "__main__":
    unittest.main()
