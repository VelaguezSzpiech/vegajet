#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only tests for both thermal supervisors and HY4's heat-file reader."""
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from tools.thermal_process import monitor, publish_heat, invalidate_heat, stop_group

REPO = Path(__file__).resolve().parents[1]


class ThermalProcessTests(unittest.TestCase):
    def test_bad_sensor_invalidates_and_stops(self):
        for error in (OSError("lost sensor"), ValueError("invalid sensor")):
            with self.subTest(error=type(error)), tempfile.TemporaryDirectory() as d:
                heat = Path(d, "heat")
                proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                        start_new_session=True, stderr=subprocess.DEVNULL)
                calls = iter([([], 56, 70), error])
                def sample():
                    value = next(calls)
                    if isinstance(value, Exception):
                        self.assertEqual(heat.read_text(), "56 70\n")
                        raise value
                    return value
                try:
                    self.assertEqual(monitor(proc, sample, lambda: False, heat, interval=0), 75)
                    self.assertIsNotNone(proc.poll())
                    self.assertFalse(heat.exists())
                finally:
                    if proc.poll() is None:
                        stop_group(proc, graceful=0.1, terminate=0.1)

    def test_shutdown_escalates_to_owned_group(self):
        # Both processes ignore INT and TERM. A frontend-only kill would leak the child.
        program = """import os, signal, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = os.fork()
if child:
    print(child, flush=True)
while True:
    time.sleep(1)
"""
        proc = subprocess.Popen([sys.executable, "-c", program], start_new_session=True,
                                stdout=subprocess.PIPE, text=True)
        try:
            self.assertTrue(select.select([proc.stdout], [], [], 3)[0])
            child = int(proc.stdout.readline())
            t0 = time.monotonic()
            stop_group(proc, graceful=0.1, terminate=0.1)
            self.assertEqual(proc.returncode, -signal.SIGKILL)
            self.assertLess(time.monotonic() - t0, 3)
            # A killed orphan can briefly be a zombie until the host init reaps it.
            def dead():
                try:
                    return Path(f"/proc/{child}/stat").read_text().split(") ", 1)[1][0] == "Z"
                except FileNotFoundError:
                    return True
            deadline = time.monotonic() + 2
            while not dead() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(dead())
        finally:
            if proc.poll() is None:
                stop_group(proc, graceful=0.1, terminate=0.1)
            proc.stdout.close()

    def test_hot_and_cancel_clear_telemetry(self):
        for hot, requested, expected in ((["too hot"], False, 75), ([], True, 0)):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as d:
                heat = Path(d, "heat")
                proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                        start_new_session=True, stderr=subprocess.DEVNULL)
                try:
                    self.assertEqual(monitor(proc, lambda: (hot, 56, 70), lambda: requested, heat), expected)
                    self.assertFalse(heat.exists())
                    self.assertIsNotNone(proc.poll())
                finally:
                    if proc.poll() is None:
                        stop_group(proc, graceful=0.1, terminate=0.1)

    @unittest.skipUnless(shutil.which("c++"), "host C++ compiler required")
    def test_engine_rejects_stale_missing_or_malformed_sample(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, exe, heat = root / "probe.cpp", root / "probe", root / "heat"
            src.write_text("""#include "core/hy41_serve.hpp"
#include <iostream>
int main() {
    int m = 0, j = 0;
    if (!vegajet::hy41::Serve::heat(m, j)) return 1;
    return m == 56 && j == 70 ? 0 : 2;
}
""")
            subprocess.run(["c++", "-std=c++20", "-I", str(REPO), str(src), "-o", str(exe)], check=True)
            env = dict(os.environ, HY41_HEAT=str(heat))
            def check(expected):
                self.assertEqual(subprocess.run([str(exe)], env=env).returncode, expected)
            publish_heat(heat, 56, 70)
            check(0)
            stale = time.time() - 10
            os.utime(heat, (stale, stale))
            check(1)
            publish_heat(heat, 56, 70)
            check(0)
            invalidate_heat(heat)
            check(1)
            heat.write_text("invalid\n")
            check(1)


if __name__ == "__main__":
    unittest.main()
