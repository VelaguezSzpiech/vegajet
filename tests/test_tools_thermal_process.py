#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only tests for both thermal supervisors and HY4's heat-file reader."""
import importlib.machinery
import importlib.util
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
from types import SimpleNamespace
from unittest import mock

from tools.thermal_process import monitor, publish_heat, invalidate_heat, stop_group, read_heat, read_hy41_frame, read_millidegrees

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

    def test_launcher_refuses_missing_card_even_if_other_card_has_duplicate_labels(self):
        loader = importlib.machinery.SourceFileLoader("vj_guard_cli", str(REPO / "vegajet-run"))
        cli = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
        loader.exec_module(cli)
        def lookup(card, label):
            return ([1, 2] if card == 0 else [] if card == 2 else [1]) if label == "mem" else [1]
        with mock.patch.object(cli, "command", return_value=(["unused"], {})), \
                mock.patch.object(cli.shutil, "which", return_value=None), \
                mock.patch.object(cli, "mi50", return_value=[0, 1, 2]), \
                mock.patch.object(cli, "sensors", side_effect=lookup), \
                mock.patch.object(cli.subprocess, "Popen") as start:
            with self.assertRaises(SystemExit) as stopped:
                cli.serve(SimpleNamespace(name="qwen4", dry_run=False))
            self.assertEqual(stopped.exception.code, 75)
            start.assert_not_called()

    def test_fleet_launcher_runs_owned_child_without_legacy_heat_file(self):
        loader = importlib.machinery.SourceFileLoader("vj_guard_cli", str(REPO / "vegajet-run"))
        cli = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
        loader.exec_module(cli)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cards = [root / name for name in ("left", "middle", "right")]
            for card in cards:
                card.mkdir()
                (card / "mem").write_text("56000")
                (card / "junction").write_text("70000")
            seen = root / "observed"
            program = ("import os, pathlib, sys;"
                       "assert 'HY41_HEAT' not in os.environ;"
                       "pathlib.Path(sys.argv[1]).touch()")
            cmd = ([sys.executable, "-c", program, str(seen)], {"PATH": os.environ.get("PATH","")})
            with mock.patch.object(cli, "command", return_value=cmd), \
                    mock.patch.object(cli.shutil, "which", return_value=None), \
                    mock.patch.object(cli, "mi50", return_value=cards), \
                    mock.patch.object(cli, "sensors", side_effect=lambda c,k: [c/k] if k in ("mem","junction") else []), \
                    mock.patch.object(cli.signal, "signal"):
                with self.assertRaises(SystemExit) as stopped:
                    cli.serve(SimpleNamespace(name="qwen4", dry_run=False))
                self.assertEqual(stopped.exception.code, 0)
                self.assertTrue(seen.exists())

    def test_hy41_requires_lease_and_delegates_to_pinned_guard(self):
        loader = importlib.machinery.SourceFileLoader("vj_guard_cli", str(REPO / "vegajet-run"))
        cli = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
        loader.exec_module(cli)
        cmd = [sys.executable, "-B", "guarded.py", "unused"]
        with mock.patch.object(cli,"command",return_value=(cmd,{})), \
                mock.patch.object(cli.os,"execve") as execute, mock.patch.object(cli,"mi50") as cards:
            with mock.patch.dict(os.environ, {"GPUQ_JOB_ID":"","GPUQ_CARDS":""}):
                with self.assertRaises(SystemExit) as stopped:
                    cli.serve(SimpleNamespace(name="hy41",dry_run=False))
                self.assertEqual(stopped.exception.code,75)
                execute.assert_not_called()
            with mock.patch.dict(os.environ, {"GPUQ_JOB_ID":"synthetic","GPUQ_CARDS":"0,1,2"}):
                # Stop the mocked exec at the true hand-off boundary.
                execute.side_effect=SystemExit(0)
                with self.assertRaises(SystemExit) as stopped:
                    cli.serve(SimpleNamespace(name="hy41",dry_run=False))
                self.assertEqual(stopped.exception.code,0)
                execute.assert_called_once_with(cmd[0],cmd,{"VJ_ALLOW_GPU":"1"})
                cards.assert_not_called()

    def test_new_hy41_native_frame_status_parity(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d,"heat")
            for m,j,vr,p,stamp,valid in [
                    (56,70,115,0,0,True), (74,94,132,1,0,True),
                    (75,70,115,0,0,False), (56,95,115,0,0,False),
                    (56,70,133,0,0,False), (56,70,115,2,0,False),
                    (56,70,115,0,-1_000_000_000,False),
                    (56,70,115,0,1_000_000_000,False)]:
                t=time.monotonic_ns()+stamp
                path.write_text(f"{m} {j} {vr} {p} {t}\n")
                self.assertEqual(read_hy41_frame(path),[m,j,vr,p,t] if valid else None)
            path.unlink()
            os.mkfifo(path)
            self.assertIsNone(read_hy41_frame(path))

    def test_cold_sensor_sentinel_is_not_a_valid_sample(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "temperature")
            for value in ("0", "-1000", "unavailable"):
                path.write_text(value)
                with self.assertRaises(ValueError):
                    read_millidegrees(path)
            path.write_text("80500")
            self.assertEqual(read_millidegrees(path), 80)

    def test_cannot_report_success_if_live_member_survives_kill(self):
        # Mock kernel observations only; never send a real signal to a guessed PID.
        proc = mock.Mock(pid=12345678, returncode=0)
        record = b"321 (owned worker) D 1 12345678 12345678"
        with mock.patch("tools.thermal_process.os.killpg") as send, \
                mock.patch("tools.thermal_process.os.listdir", return_value=["321"]), \
                mock.patch.object(Path, "read_bytes", return_value=record):
            with self.assertRaisesRegex(RuntimeError, "could not verify"):
                stop_group(proc, graceful=0, terminate=0, kill_wait=0)
            self.assertIn(mock.call(proc.pid, signal.SIGKILL), send.call_args_list)

    def test_supervisor_does_not_signal_other_groups(self):
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                     start_new_session=True, stderr=subprocess.DEVNULL)
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                start_new_session=True, stderr=subprocess.DEVNULL)
        try:
            stop_group(proc, graceful=0.1, terminate=0.1)
            self.assertIsNone(unrelated.poll())
        finally:
            stop_group(unrelated, graceful=0.1, terminate=0.1)

    @unittest.skipUnless(shutil.which("c++"), "host C++ compiler required")
    def test_engine_rejects_stale_missing_or_malformed_sample(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, exe, heat = root / "probe.cpp", root / "probe", root / "heat"
            src.write_text("""#include "core/hy41_serve.hpp"
#include <iostream>
int main() {
    int m = 0, j = 0;
    if (!vegajet::hy41::Serve::heat(m, j)) {
        using S = vegajet::hy41::Serve;
        const bool guarded = std::getenv("HY41_HEAT") != nullptr;
        return S::hot(false) == guarded && S::warm(false) == guarded &&
               (S::brake_ms() > 0) == guarded && (S::ease_us() > 0) == guarded ? 1 : 3;
    }
    return m == 56 && j == 70 ? 0 : 2;
}
""")
            subprocess.run(["c++", "-std=c++20", "-I", str(REPO), str(src), "-o", str(exe)], check=True)
            env = dict(os.environ, HY41_HEAT=str(heat))
            def check(expected):
                self.assertEqual(subprocess.run([str(exe)], env=env, timeout=2).returncode, expected)
                self.assertEqual(read_heat(env.get("HY41_HEAT")), [56, 70] if expected == 0 else None)
            publish_heat(heat, 56, 70)
            check(0)
            stale = time.time() - 10
            os.utime(heat, (stale, stale))
            check(1)
            publish_heat(heat, 56, 70)
            check(0)
            invalidate_heat(heat)
            check(1)
            for bad in ("invalid", "0 70", "-1 70", "56 70 suffix", "5670", "56 99999999999"):
                heat.write_text(bad)
                check(1)
            publish_heat(heat, 56, 70)
            future = time.time() + 8
            os.utime(heat, (future, future))
            check(1)
            heat.unlink()
            os.mkfifo(heat)
            check(1)  # must return promptly, not block waiting for a writer
            heat.unlink()
            good = root / "elsewhere"
            publish_heat(good, 56, 70)
            heat.symlink_to(good)
            check(1)
            del env["HY41_HEAT"]
            check(1)  # no configured guard preserves the pre-existing unguarded behavior


if __name__ == "__main__":
    unittest.main()
