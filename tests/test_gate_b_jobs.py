#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU checks for the Gate B jobs added in docs/release/GATES.md rows B6, B7 and B9.

  python3 -m unittest tests.test_gate_b_jobs -v

B6  tools/gate_gpu_matrix.py: the TP=1 preflight refusal is only a pass when the engine exits non-zero, says
    why, and wrote a scorecard with plan_status != "fits" and executed false; an accepted TP=1 is a WARN.
B7  tools/gate_advisor_accuracy.py: |predicted - measured| / measured <= 10 % per model, and the prediction is
    the advisor's own planner (imported), not a copy.
B9  ops/rig_jobs/B9_distros.sh + b9_container.sh: three distros, the right native package per distro, --device
    /dev/kfd and /dev/dri on every run, one JSON line per distro, non-zero exit on a failed distro.
The tools' own --self-test covers the pure functions; these tests cover the wiring a rig run depends on.
"""
from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
B6 = REPO_ROOT / "tools" / "gate_gpu_matrix.py"
B7 = REPO_ROOT / "tools" / "gate_advisor_accuracy.py"
B9 = REPO_ROOT / "ops" / "rig_jobs" / "B9_distros.sh"
B9_CONTAINER = REPO_ROOT / "ops" / "rig_jobs" / "b9_container.sh"


def run(cmd, env=None, cwd=None):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env, cwd=cwd)


class GateToolsSelfTest(unittest.TestCase):
    def test_b6_self_test(self):
        res = run([sys.executable, B6, "--self-test"])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_b7_self_test(self):
        res = run([sys.executable, B7, "--self-test"])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_b6_dry_run_prints_the_tp_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "m.GGUF"
            model.write_bytes(b"GGUF")
            res = run([sys.executable, B6, "--model", model, "--dry-run", "--cards", "0,2,3",
                       "--out-dir", Path(tmp) / "out"])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("TP=1: preflight refusal on 0", res.stdout)
            self.assertIn("--tp 2 --gpu 0,2", res.stdout)
            self.assertIn("--tp 3 --gpu 0,2,3", res.stdout)

    def test_b6_requires_the_matrix_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "m.GGUF"
            model.write_bytes(b"GGUF")
            res = run([sys.executable, B6, "--model", model, "--tp", "1", "--dry-run", "--out-dir", tmp])
            self.assertEqual(res.returncode, 2)
            self.assertIn("no matrix arm", res.stderr)


class B6RefusalWiring(unittest.TestCase):
    """A fake vegajet + the real rig_queue.sh (in a temp lock dir): the report is the pass/fail evidence."""

    def fake_vegajet(self, tmp, tp1_exit=1, tp1_card=True):
        path = Path(tmp) / "vegajet"
        card = ('{"schema":"vegajet.bench.v1","meta":{"tp":1,"plan_status":"needs 42.8 GiB per GPU",'
                '"executed":false}}') if tp1_card else ""
        script = """#!/bin/bash
while [ $# -gt 0 ]; do case $1 in --json-out) out=$2; shift 2;; --tp) tp=$2; shift 2;; *) shift;; esac; done
if [ "$tp" = 1 ]; then
  echo "[vegajet] M.GGUF needs 42.8 GiB per GPU (planned weights + KV + state 42.8 GiB) on 1 GPUs; GPU 0 has 31.9 GiB."
  [ -n "%s" ] && printf '%%s' '%s' > "$out"
  exit %d
fi
printf '%%s' '{"schema":"vegajet.bench.v1","meta":{"tp":'"$tp"',"plan_status":"fits","executed":true},"throughput":{"raw_m1_tok_s":100},"parity":{"code":"32/32","spec":{"match":129,"total":129}},"spill":{"private_segment_bytes_max":0},"ras":{"gpu0":{"gfxhub":{"ue":0,"de":0}}}}' > "$out"
exit 0
""" % ("1" if card else "", card, tp1_exit)
        path.write_text(script)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def test_refused_tp1_passes_and_accepted_tp1_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, RIG_LOCK_DIR=str(Path(tmp) / "locks"), RIG_RESULTS=str(Path(tmp) / "res"),
                       PYTHONDONTWRITEBYTECODE="1")
            model = Path(tmp) / "m.GGUF"
            model.write_bytes(b"GGUF")
            refused = Path(tmp) / "refused"
            res = run([sys.executable, B6, "--model", model, "--cards", "0,1,2", "--out-dir", refused,
                       "--vegajet", self.fake_vegajet(tmp), "--tp", "1,2"], env=env)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            report = json.loads((refused / "B6-gate.json").read_text())
            self.assertTrue(report["ok"])
            self.assertEqual(report["rows"][0]["kind"], "refuse")
            self.assertTrue(report["rows"][0]["ok"])
            self.assertTrue(report["rows"][1]["ok"])
            self.assertIn("tp2 spill", [g["name"] for g in report["rows"][1]["gates"]])
            # The same node with the engine accepting TP=1 is not a refusal: the row fails.
            accepted = Path(tmp) / "accepted"
            res = run([sys.executable, B6, "--model", model, "--cards", "0,1,2", "--out-dir", accepted,
                       "--vegajet", self.fake_vegajet(tmp, tp1_exit=0), "--tp", "1,2"], env=env)
            self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
            report = json.loads((accepted / "B6-gate.json").read_text())
            self.assertFalse(report["ok"])
            self.assertIn("exit 0", " ".join(report["rows"][0]["problems"]))


class B7PredictionWiring(unittest.TestCase):
    def test_tp_rows_and_source_precision(self):
        # DEC-013: id=TP rows predict one model at two sizes; --source pins the benched file's precision.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "advisor.json"
            model = Path(tmp) / "model.GGUF"
            with open(model, "wb") as f:
                f.truncate(int(122e9 * 2.96 / 8))       # sparse: 2.96 bpw over the planner's 122 B parameters
            res = run([sys.executable, B7, "predict", "--models", "ornith-122b=2,ornith-122b=3", "--ctx", "2048",
                       "--source", "ornith-122b=%s" % model, "--out", out])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            rows = json.loads(out.read_text())["models"]
            self.assertEqual([(r["model"], r["cars"]) for r in rows], [("ornith-122b", 2), ("ornith-122b", 3)])
            for row in rows:
                self.assertAlmostEqual(row["source_bpw"], 2.96, places=3)
                self.assertTrue(row["quant"].startswith("SOURCE_2.96"), row)
            self.assertLess(rows[0]["predicted_tok_s"], rows[1]["predicted_tok_s"])

    def test_predict_then_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "advisor.json"
            res = run([sys.executable, B7, "predict", "--models", "ornith-122b,qwen3-30b-a3b", "--out", out])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            doc = json.loads(out.read_text())
            self.assertEqual(doc["schema"], "vegajet.gate-advisor/1")
            self.assertEqual([r["model"] for r in doc["models"]], ["ornith-122b", "qwen3-30b-a3b"])
            for row in doc["models"]:
                self.assertEqual(row["cars"], 3)
                self.assertGreater(row["predicted_tok_s"], 0)
                self.assertTrue(row["route"].startswith("vegajet_plan"), row)

            def card(model, measured):
                (Path(tmp) / ("b7-%s-tp3.json" % model)).write_text(json.dumps(
                    {"schema": "vegajet.bench.v1", "meta": {"tp": 3, "model": model},
                     "throughput": {"raw_m1_tok_s": measured}}))
            # Inside +-10 % for both: the row passes and the report carries the numbers.
            for row in doc["models"]:
                card(row["model"], row["predicted_tok_s"] * 1.05)
            report = Path(tmp) / "B7.json"
            res = run([sys.executable, B7, "score", "--predicted", out, "--measured", tmp, "--report", report])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            scored = json.loads(report.read_text())
            self.assertTrue(scored["ok"])
            self.assertEqual(len(scored["models"]), 2)
            # One model at 20 %: the row fails and the error is named.
            first = doc["models"][0]
            card(first["model"], first["predicted_tok_s"] / 1.2)
            res = run([sys.executable, B7, "score", "--predicted", out, "--measured", tmp, "--report", report])
            self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
            scored = json.loads(report.read_text())
            self.assertFalse(scored["ok"])
            self.assertIn("> 10.0 %", scored["models"][0]["reason"])


class B9DistroScript(unittest.TestCase):
    def test_syntax(self):
        for script in (B9, B9_CONTAINER):
            res = run(["bash", "-n", script])
            self.assertEqual(res.returncode, 0, "%s: %s" % (script.name, res.stderr))

    def test_help_lists_every_distro(self):
        res = run(["env", "-u", "B9_MODEL_DIR", "bash", B9, "--help"])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        for distro in ("ubuntu:24.04", "debian:12", "fedora:41"):
            self.assertIn(distro, res.stdout)

    def test_container_passes_devices_and_native_packages(self):
        text = B9.read_text()
        self.assertIn("--device /dev/kfd", text)
        self.assertIn("--device /dev/dri", text)
        self.assertIn("-v \"$MODEL_DIR\":/mdl:ro", text)
        self.assertIn("vegajet_*_amd64.deb", text)
        self.assertRegex(text, r"fedora-41\)\s+echo \"vegajet-\[0-9\]\*\.x86_64\.rpm\"")
        # One cpack call per generator: `-G TGZ;DEB;RPM` stops at the first failure.
        self.assertIn('for gen in TGZ DEB RPM; do', text)
        # The container opens no device itself: the engine's own doctor probe does, inside the container.
        container = B9_CONTAINER.read_text()
        self.assertNotIn("chmod", container)
        self.assertIn("doctor --json", container)
        self.assertIn('B9_RESULT {', B9_CONTAINER.read_text())

    def test_container_reads_the_document_without_python(self):
        # python3 is absent from a base debian:12 image: the doctor summary is parsed with sed, no python.
        code = [l for l in B9_CONTAINER.read_text().splitlines() if not l.lstrip().startswith("#")]
        self.assertFalse([l for l in code if "python3" in l])


if __name__ == "__main__":
    unittest.main()
