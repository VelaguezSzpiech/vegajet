#!/usr/bin/env python3
"""Safety regressions for guard.py and strata-docker-wrapper.sh (no GPU, no services)."""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import struct
import unittest
from unittest import mock
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import guard  # noqa: E402


class RasTest(unittest.TestCase):
    def test_corrected_only_allowed_but_fatal_errors_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            ras = Path(tmp) / "ras"
            ras.mkdir()
            for name in ("umc_err_count", "gfx_err_count"):
                (ras / name).write_text("ue: 0\nce: 999999\nde: 0\n")
            (ras / "gpu_vram_bad_pages").write_text("")
            events = "current seqno: 0\nFatal Error: count:0, last_seqno:0\nPoison Creation: count:0, last_seqno:0\nPoison Consumption: count:0, last_seqno:0\n"
            (ras / "event_state").write_text(events)
            self.assertIsNone(guard.fatal_ras_reason(tmp))
            for field in ("ue", "de"):
                (ras / "umc_err_count").write_text(f"ue: {int(field == 'ue')}\nce: 999999\nde: {int(field == 'de')}\n")
                self.assertIn("uncorrectable/deferred", guard.fatal_ras_reason(tmp))
            (ras / "umc_err_count").write_text("ue: 0\nce: 999999\nde: 0\n")
            (ras / "gpu_vram_bad_pages").write_text("0x1 : 0x1000 : P")
            self.assertIn("bad VRAM", guard.fatal_ras_reason(tmp))
            (ras / "gpu_vram_bad_pages").write_text("")
            (ras / "event_state").write_text(events.replace("count:0", "count:1", 1))
            self.assertIn("poison", guard.fatal_ras_reason(tmp))

    def test_missing_or_malformed_ras_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                guard.fatal_ras_reason(tmp)
            ras = Path(tmp) / "ras"
            ras.mkdir()
            for name in ("umc_err_count", "gfx_err_count"):
                (ras / name).write_text("ue: unknown\nce: 0\n")
            with self.assertRaises(ValueError):
                guard.fatal_ras_reason(tmp)


class KillLlamaTest(unittest.TestCase):
    def test_kills_strata_host_comm_only(self):
        self._check_comm_only("strata-host")

    def test_kills_deepseek_comm_only(self):
        self._check_comm_only("strata-dsv41")

    def test_kills_memory_diagnostic_comm_only(self):
        self._check_comm_only("mi50-memcheck")

    def _check_comm_only(self, name):
        with tempfile.TemporaryDirectory() as tmp:
            victim_exe = os.path.join(tmp, name)
            bystander_exe = os.path.join(tmp, "bystander")
            shutil.copy(shutil.which("sleep"), victim_exe)
            shutil.copy(shutil.which("sleep"), bystander_exe)
            victim = subprocess.Popen([victim_exe, "60"])
            bystander = subprocess.Popen([bystander_exe, "60"])
            children = {victim.pid, bystander.pid}
            self.addCleanup(lambda: [p.kill() or p.wait() for p in (victim, bystander) if p.poll() is None])

            deadline = time.time() + 5
            while time.time() < deadline:
                try:
                    with open(f"/proc/{victim.pid}/comm") as f:
                        if f.read().strip() == name:
                            break
                except OSError:
                    pass
                time.sleep(0.02)

            real_run = subprocess.run

            def scoped_pgrep(cmd, *a, **kw):
                # Enumerate only our own children so live engines are never touched.
                if cmd[:2] != ["pgrep", "-x"]:
                    return real_run(cmd, *a, **kw)
                pids = []
                for pid in children:
                    try:
                        with open(f"/proc/{pid}/comm") as f:
                            if f.read().strip() == cmd[2]:
                                pids.append(str(pid))
                    except OSError:
                        pass
                return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(pids), stderr="")

            with mock.patch.object(guard.subprocess, "run", scoped_pgrep):
                result = guard.kill_llama()

            victim.wait(timeout=5)
            self.assertEqual(victim.returncode, -9)
            self.assertIn(f"{name}:{victim.pid}", result)
            self.assertIsNone(bystander.poll())
            self.assertNotIn(str(bystander.pid), result)

    def test_stops_all_inference_supervisors(self):
        success = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with mock.patch.object(guard.subprocess, "run", return_value=success) as run:
            guard.stop_inference_service()
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("stop") + 1:],
                         ["strata-coder.service", "strata-dsv41.service", "strata-flash-next.service"])


class TripTest(unittest.TestCase):
    def _trip(self, stop_side_effect=None):
        with tempfile.TemporaryDirectory() as tmp:
            latch = os.path.join(tmp, "TRIPPED")
            events = []

            def stop():
                events.append(("stop", os.path.exists(latch)))
                if stop_side_effect:
                    raise stop_side_effect

            def kill():
                events.append(("kill", os.path.exists(latch)))
                return "none"

            with mock.patch.object(guard, "TRIPPED", latch), \
                    mock.patch.object(guard, "stop_inference_service", stop), \
                    mock.patch.object(guard, "kill_llama", kill):
                guard.trip("test")
            return events

    def test_latch_precedes_stop_and_kill(self):
        self.assertEqual(self._trip(), [("stop", True), ("kill", True)])

    def test_stop_command_failure_still_kills(self):
        with tempfile.TemporaryDirectory() as tmp:
            latch = os.path.join(tmp, "TRIPPED")
            killed = []
            with mock.patch.object(guard, "TRIPPED", latch), \
                    mock.patch.object(guard.subprocess, "run", side_effect=OSError("no systemctl")), \
                    mock.patch.object(guard, "kill_llama", lambda: killed.append(1) or "none"):
                guard.trip("test")
            self.assertEqual(killed, [1])
            self.assertTrue(os.path.exists(latch))

    def test_stop_nonzero_exit_still_kills(self):
        with tempfile.TemporaryDirectory() as tmp:
            latch = os.path.join(tmp, "TRIPPED")
            killed = []
            failed = subprocess.CompletedProcess([], 1, stdout="", stderr="boom")
            with mock.patch.object(guard, "TRIPPED", latch), \
                    mock.patch.object(guard.subprocess, "run", return_value=failed), \
                    mock.patch.object(guard, "kill_llama", lambda: killed.append(1) or "none"):
                guard.trip("test")
            self.assertEqual(killed, [1])


class WrapperTest(unittest.TestCase):
    def _run(self, flag):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "scripts"))
            os.makedirs(os.path.join(tmp, "run"))
            os.makedirs(os.path.join(tmp, "bin"))
            wrapper = os.path.join(tmp, "scripts", "strata-docker-wrapper.sh")
            shutil.copy(os.path.join(HERE, "strata-docker-wrapper.sh"), wrapper)
            marker = os.path.join(tmp, "sudo-called")
            sudo = os.path.join(tmp, "bin", "sudo")
            with open(sudo, "w") as f:
                f.write(f'#!/bin/sh\necho "$@" >> "{marker}"\nexit 1\n')
            os.chmod(sudo, 0o755)
            if flag:
                open(os.path.join(tmp, "run", flag), "w").close()
            env = {**os.environ, "PATH": f"{tmp}/bin:{os.environ['PATH']}"}
            proc = subprocess.run(["bash", wrapper, "--serve"], env=env, capture_output=True,
                                  text=True, timeout=15)
            return proc, os.path.exists(marker)

    def test_refuses_each_flag_before_docker(self):
        for flag in ("TRIPPED", "NO-GPU-STOP"):
            with self.subTest(flag=flag):
                proc, called = self._run(flag)
                self.assertEqual(proc.returncode, 1)
                self.assertIn(flag, proc.stderr)
                self.assertFalse(called, "sudo/docker invoked despite flag")

    def test_control_reaches_sudo_without_flags(self):
        _, called = self._run(None)
        self.assertTrue(called, "fake sudo marker mechanism not exercised")


class NativeWatchdogTest(unittest.TestCase):
    def test_only_live_bounded_watchdog_for_exact_binary_qualifies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "trusted-strata"
            binary.touch()
            proc = root / "42"
            task = proc / "task" / "43"
            task.mkdir(parents=True)
            (proc / "exe").symlink_to(binary)
            (task / "comm").write_text("strata-watchdog\n")
            (task / "status").write_text("State:\tS (sleeping)\n")
            good = b"STRATA_WATCHDOG_S=60\0STRATA_WATCHDOG_IO_S=120\0"
            with mock.patch.object(guard, "STRATA_EXE", str(binary)):
                (proc / "environ").write_bytes(good)
                self.assertTrue(guard.has_native_watchdog(42, tmp))
                for bad in (b"", b"STRATA_WATCHDOG_S=0\0STRATA_WATCHDOG_IO_S=120\0",
                            b"STRATA_WATCHDOG_S=60\0", b"STRATA_WATCHDOG_S=61\0STRATA_WATCHDOG_IO_S=120\0",
                            b"STRATA_WATCHDOG_S=60\0STRATA_WATCHDOG_IO_S=600\0"):
                    (proc / "environ").write_bytes(bad)
                    self.assertFalse(guard.has_native_watchdog(42, tmp), bad)
                (proc / "environ").write_bytes(good)
                for state in ("T", "D", "Z"):
                    (task / "status").write_text(f"State:\t{state}\n")
                    self.assertFalse(guard.has_native_watchdog(42, tmp), state)
                (task / "status").write_text("State:\tS\n")
                (task / "comm").write_text("unrelated\n")
                self.assertFalse(guard.has_native_watchdog(42, tmp))
                (task / "comm").write_text("strata-watchdog\n")
                other = root / "other-binary"
                other.touch()
                with mock.patch.object(guard, "STRATA_EXE", str(other)):
                    self.assertFalse(guard.has_native_watchdog(42, tmp))

    def _watchdog_proc(self, root, binary, pid=42):
        proc = root / str(pid)
        task = proc / "task" / str(pid + 1)
        task.mkdir(parents=True)
        (proc / "exe").symlink_to(binary)
        (proc / "environ").write_bytes(b"STRATA_WATCHDOG_S=60\0STRATA_WATCHDOG_IO_S=120\0")
        (task / "comm").write_text("strata-watchdog\n")
        (task / "status").write_text("State:\tS (sleeping)\n")
        return proc

    def test_deployed_bind_mount_and_canonical_inodes_qualify(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            canonical = root / "canonical-strata"
            deployed = root / "flash-strata"
            canonical.touch()
            deployed.touch()
            # A bind mount preserves the host inode, unlike a staged copy.
            mounted = root / "bin-strata"
            mounted.hardlink_to(deployed)
            self._watchdog_proc(root, canonical, 42)
            flash_proc = self._watchdog_proc(root, mounted, 43)
            with mock.patch.object(guard, "STRATA_EXE", str(canonical)), \
                 mock.patch.object(guard, "FLASH_STRATA_EXE", str(deployed)):
                self.assertTrue(guard.has_native_watchdog(42, tmp))
                for state in ("R", "S"):
                    (flash_proc / "task" / "44" / "status").write_text(f"State:\t{state}\n")
                    self.assertTrue(guard.has_native_watchdog(43, tmp))
                canonical.unlink()
                self.assertFalse(guard.has_native_watchdog(42, tmp))
                self.assertTrue(guard.has_native_watchdog(43, tmp))
                deployed.unlink()
                self.assertTrue(mounted.exists())  # the running inode can outlive its approved path
                self.assertFalse(guard.has_native_watchdog(43, tmp))

    def test_same_basename_copy_and_environment_paths_are_not_trusted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deployed = root / "approved" / "strata"
            untrusted = root / "other" / "strata"
            deployed.parent.mkdir()
            untrusted.parent.mkdir()
            deployed.write_bytes(b"same executable contents")
            shutil.copyfile(deployed, untrusted)
            proc = self._watchdog_proc(root, untrusted)
            env = proc / "environ"
            env.write_bytes(env.read_bytes() + b"STRATA_BIN_DIR=" + os.fsencode(untrusted.parent) +
                            b"\0STRATA_EXE=" + os.fsencode(untrusted) + b"\0")
            with mock.patch.object(guard, "STRATA_EXE", str(root / "missing-canonical")), \
                 mock.patch.object(guard, "FLASH_STRATA_EXE", str(deployed)):
                self.assertFalse(guard.has_native_watchdog(42, tmp))

    def test_missing_proc_files_and_task_traversal_errors_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deployed = root / "strata"
            deployed.touch()
            with mock.patch.object(guard, "STRATA_EXE", str(root / "missing-canonical")), \
                 mock.patch.object(guard, "FLASH_STRATA_EXE", str(deployed)):
                for pid, missing in enumerate(("exe", "environ", "task", "comm", "status"), 42):
                    with self.subTest(missing=missing):
                        proc = self._watchdog_proc(root, deployed, pid)
                        path = proc / missing if missing in ("exe", "environ", "task") else proc / "task" / str(pid + 1) / missing
                        if path.is_dir():
                            shutil.rmtree(path)
                        else:
                            path.unlink()
                        self.assertFalse(guard.has_native_watchdog(pid, tmp))
                self._watchdog_proc(root, deployed, 50)
                with mock.patch.object(Path, "iterdir", side_effect=PermissionError("unreadable task list")):
                    self.assertFalse(guard.has_native_watchdog(50, tmp))

    def test_malformed_deployed_watchdog_data_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deployed = root / "strata"
            deployed.touch()
            proc = self._watchdog_proc(root, deployed)
            env = proc / "environ"
            good = env.read_bytes()
            bad_envs = (b"", b"STRATA_WATCHDOG_S=60\0", b"STRATA_WATCHDOG_IO_S=120\0",
                        good.replace(b"=60", b"=0"), good.replace(b"=60", b"=-1"),
                        good.replace(b"=60", b"=61"), good.replace(b"=60", b"=../60"),
                        good.replace(b"=120", b"=-1"), good.replace(b"=120", b"=121"),
                        good.replace(b"=120", b"=invalid"))
            with mock.patch.object(guard, "STRATA_EXE", str(root / "missing-canonical")), \
                 mock.patch.object(guard, "FLASH_STRATA_EXE", str(deployed)):
                for bad in bad_envs:
                    with self.subTest(environment=bad):
                        env.write_bytes(bad)
                        self.assertFalse(guard.has_native_watchdog(42, tmp))
                env.write_bytes(good.replace(b"=120", b"=0"))
                self.assertTrue(guard.has_native_watchdog(42, tmp))
                env.write_bytes(good)
                for status in ("", "State:\n", "State:\t?\n", "State:\tD\n"):
                    with self.subTest(status=status):
                        (proc / "task" / "43" / "status").write_text(status)
                        self.assertFalse(guard.has_native_watchdog(42, tmp))

    def test_pid_path_traversal_cannot_select_a_protected_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deployed = root / "strata"
            deployed.touch()
            proc = self._watchdog_proc(root, deployed)
            with mock.patch.object(guard, "STRATA_EXE", str(root / "missing-canonical")), \
                 mock.patch.object(guard, "FLASH_STRATA_EXE", str(deployed)):
                self.assertTrue(guard.has_native_watchdog("42", tmp))
                for pid in (str(proc), "42/../42", "../" + root.name + "/42"):
                    with self.subTest(pid=pid):
                        self.assertFalse(guard.has_native_watchdog(pid, tmp))

    def test_every_discovered_engine_needs_a_trusted_live_watchdog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            canonical, deployed, untrusted = (root / name for name in ("canonical", "deployed", "untrusted"))
            for pid, binary in enumerate((canonical, deployed, untrusted), 42):
                binary.touch()
                self._watchdog_proc(root, binary, pid)
            check = guard.has_native_watchdog
            with mock.patch.object(guard, "STRATA_EXE", str(canonical)), \
                 mock.patch.object(guard, "FLASH_STRATA_EXE", str(deployed)), \
                 mock.patch.object(guard, "has_native_watchdog", side_effect=lambda pid: check(pid, tmp)), \
                 mock.patch.object(guard.subprocess, "run") as run:
                for pids, expected in (("42\n43\n", True), ("43\n44\n", False),
                                       ("43\n99\n", False), ("", False)):
                    with self.subTest(pids=pids):
                        run.return_value = subprocess.CompletedProcess([], 0, pids, "")
                        self.assertEqual(guard.native_progress_protected(), expected)
                (root / "42" / "task" / "43" / "comm").write_text("unrelated\n")
                run.return_value = subprocess.CompletedProcess([], 0, "43\n42\n", "")
                self.assertFalse(guard.native_progress_protected())

    def test_mixed_engines_and_discovery_failure_keep_clock_guard(self):
        with mock.patch.object(guard.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "42\n43\n", "")), \
             mock.patch.object(guard, "has_native_watchdog", side_effect=lambda pid: pid == "42"):
            self.assertFalse(guard.native_progress_protected())
        with mock.patch.object(guard.subprocess, "run", side_effect=OSError("unavailable")):
            self.assertFalse(guard.native_progress_protected())

    def test_progress_protection_never_suppresses_temperature_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            reasons = []
            samples = [(50, 55, 50, 100, 923, 350, 100, 40, 40, 40, 1500),
                       (80, 75, 50, 100, 923, 350, 100, 40, 40, 40, 1500)]
            with mock.patch.object(sys, "argv", ["guard.py"]), \
                 mock.patch.object(guard, "find_cards", return_value=[("<pci-45>", "hw", "dev")]), \
                 mock.patch.object(guard, "EXPECTED_BDFS", ("<pci-45>",)), \
                 mock.patch.object(guard, "read_sample", side_effect=samples), \
                 mock.patch.object(guard, "fatal_ras_reason", return_value=None), \
                 mock.patch.object(guard, "native_progress_protected", return_value=True), \
                 mock.patch.object(guard, "trip", side_effect=reasons.append), \
                 mock.patch.object(guard.time, "time", side_effect=[0, 6]), \
                 mock.patch.object(guard.time, "sleep", side_effect=[None, StopIteration]), \
                 mock.patch.object(guard, "LOG", os.path.join(tmp, "log")), \
                 mock.patch.object(guard, "HEARTBEAT", os.path.join(tmp, "heartbeat")):
                with self.assertRaises(StopIteration):
                    guard.main()
            self.assertEqual(len(reasons), 1)
            self.assertIn("temp edge=80", reasons[0])


class NativeAbortLatchTest(unittest.TestCase):
    def test_native_abort_latches_and_next_start_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "run").mkdir()
            (root / "bin").mkdir()
            wrapper = root / "scripts" / "strata-docker-wrapper.sh"
            shutil.copy(Path(HERE) / wrapper.name, wrapper)
            sudo = root / "bin" / "sudo"
            sudo.write_text('#!/bin/sh\nexit 134\n')
            sudo.chmod(0o755)
            env = {**os.environ, "PATH": str(root / "bin") + ":" + os.environ["PATH"]}
            first = subprocess.run(["bash", str(wrapper)], env=env, capture_output=True, text=True)
            self.assertEqual(first.returncode, 134)
            self.assertIn("exit=134", (root / "run" / "TRIPPED").read_text())
            second = subprocess.run(["bash", str(wrapper)], env=env, capture_output=True, text=True)
            self.assertEqual(second.returncode, 1)
            self.assertIn("Refusing Strata start", second.stderr)


class ExtendedTelemetryTest(unittest.TestCase):
    def test_metrics_layout_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu_metrics"
            data = bytearray(80)
            struct.pack_into("<HBB", data, 0, 80, 1, 0)
            struct.pack_into("<6H", data, 16, 40, 45, 42, 51, 52, 53)
            path.write_bytes(data)
            self.assertEqual(guard.read_vr_temperatures(tmp), (51, 52, 53))
            for invalid in (data[:20], bytes(80), data[:3] + b"\x01" + data[4:]):
                path.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    guard.read_vr_temperatures(tmp)
            for value in (0, 511, 65535):
                struct.pack_into("<H", data, 22, value)
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    guard.read_vr_temperatures(tmp)

    def test_vr_fan_and_missing_telemetry_trip_without_heartbeat(self):
        good = (40, 45, 42, 20, 925, 350, 0, 40, 40, 40, 1500)
        cases = []
        for index in (7, 8, 9):
            hot = list(good)
            hot[index] = 80
            cases.append(([tuple(hot)], "VR temperature"))
        cases.extend([([good[:-1] + (0,)] * 7, "blower stalled"),
                      ([(80,) + good[1:-1] + (0,)], "temp edge=80"),
                      ([None, None, None], "telemetry loss")])
        for samples, expected in cases:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as tmp:
                reasons = []
                heartbeat = Path(tmp) / "heartbeat"
                with mock.patch.object(sys, "argv", ["guard.py"]), \
                     mock.patch.object(guard, "find_cards", return_value=[("<pci-45>", "hw", "dev")]), \
                 mock.patch.object(guard, "EXPECTED_BDFS", ("<pci-45>",)), \
                     mock.patch.object(guard, "read_sample", side_effect=samples), \
                     mock.patch.object(guard, "fatal_ras_reason", return_value=None), \
                     mock.patch.object(guard, "trip", side_effect=reasons.append), \
                     mock.patch.object(guard.time, "monotonic", side_effect=[0, *range(20, 27)]), \
                     mock.patch.object(guard.time, "sleep", side_effect=[None]*(len(samples)-1)+[StopIteration]), \
                     mock.patch.object(guard, "LOG", str(Path(tmp) / "log")), \
                     mock.patch.object(guard, "HEARTBEAT", str(heartbeat)):
                    with self.assertRaises(StopIteration):
                        guard.main()
                self.assertEqual(len(reasons), 1)
                self.assertIn(expected, reasons[0])
                self.assertFalse(heartbeat.exists())

    def test_two_sample_tach_dip_recovers_without_trip(self):
        good = (40, 45, 42, 20, 925, 350, 0, 40, 40, 40)
        samples = [good + (rpm,) for rpm in (1650, 64, 64, 1650)]
        with tempfile.TemporaryDirectory() as tmp:
            reasons = []
            heartbeats = []
            with mock.patch.object(sys, "argv", ["guard.py"]), \
                 mock.patch.object(guard, "find_cards", return_value=[("<pci-45>", "hw", "dev")]), \
                 mock.patch.object(guard, "EXPECTED_BDFS", ("<pci-45>",)), \
                 mock.patch.object(guard, "read_sample", side_effect=samples), \
                 mock.patch.object(guard, "fatal_ras_reason", return_value=None), \
                 mock.patch.object(guard, "trip", side_effect=reasons.append), \
                 mock.patch.object(guard.time, "monotonic", side_effect=[0, 20, 21, 22, 23]), \
                 mock.patch.object(guard.time, "sleep", side_effect=[None, None, None, StopIteration]), \
                 mock.patch.object(guard, "LOG", str(Path(tmp) / "log")), \
                 mock.patch.object(guard, "write_atomic", side_effect=lambda p, v: heartbeats.append(v)):
                with self.assertRaises(StopIteration):
                    guard.main()
            self.assertEqual(reasons, [])
            self.assertEqual(len(heartbeats), 2)


class DualCardTest(unittest.TestCase):
    CARDS = [("<pci-45>", "hw0", "dev0"), ("<pci-48>", "hw1", "dev1")]
    GOOD = (40, 45, 42, 20, 925, 350, 0, 40, 40, 40, 1500)

    def _run(self, per_card, loops=1, cards=None, monotonic=None, ras_reason=None):
        """per_card: {hwmon: [sample,...]}; returns (reasons, heartbeat_writes, log_dir)."""
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        reasons, beats = [], []
        iters = {k: iter(v) for k, v in per_card.items()}
        times = iter(range(0, 100, 6))
        with mock.patch.object(sys, "argv", ["guard.py"]), \
             mock.patch.object(guard, "find_cards", return_value=cards or self.CARDS), \
             mock.patch.object(guard, "EXPECTED_BDFS", tuple(c[0] for c in (cards or self.CARDS))), \
             mock.patch.object(guard, "read_sample", side_effect=lambda hw, dev: next(iters[hw])), \
             mock.patch.object(guard, "fatal_ras_reason", return_value=ras_reason), \
             mock.patch.object(guard, "native_progress_protected", return_value=False), \
             mock.patch.object(guard, "trip", side_effect=reasons.append), \
             mock.patch.object(guard.time, "time", side_effect=lambda: next(times)), \
             mock.patch.object(guard.time, "monotonic", side_effect=monotonic or [0] + [20] * 20), \
             mock.patch.object(guard.time, "sleep", side_effect=[None] * (loops - 1) + [StopIteration]), \
             mock.patch.object(guard, "LOG", os.path.join(tmp, "log.csv")), \
             mock.patch.object(guard, "write_atomic", side_effect=lambda p, v: beats.append(p)):
            with self.assertRaises(StopIteration):
                guard.main()
        return reasons, beats, tmp

    def test_fatal_ras_stops_without_healthy_heartbeat(self):
        reasons, beats, _ = self._run({"hw0": [self.GOOD], "hw1": [self.GOOD]}, ras_reason="uncorrectable memory error")
        self.assertEqual(len(reasons), 2)
        self.assertTrue(all("uncorrectable" in reason for reason in reasons))
        self.assertEqual(beats, [])

    def test_second_card_fault_trips_with_bdf_and_no_heartbeat(self):
        hot = (50, 91) + self.GOOD[2:]          # junction 91 >= 90 on card 2 only
        reasons, beats, _ = self._run({"hw0": [self.GOOD], "hw1": [hot]})
        self.assertEqual(len(reasons), 1)
        self.assertIn("[<pci-48>]", reasons[0])
        self.assertIn("junction=91", reasons[0])
        self.assertEqual(beats, [])

    def test_first_card_fault_does_not_skip_second_card(self):
        hot0 = (85,) + self.GOOD[1:]
        hot1 = (50, 91) + self.GOOD[2:]
        reasons, _, _ = self._run({"hw0": [hot0], "hw1": [hot1]})
        self.assertEqual(len(reasons), 2)
        self.assertIn("[<pci-45>]", reasons[0])
        self.assertIn("[<pci-48>]", reasons[1])

    def test_both_healthy_writes_heartbeat_and_both_logs(self):
        reasons, beats, tmp = self._run({"hw0": [self.GOOD], "hw1": [self.GOOD]})
        self.assertEqual(reasons, [])
        self.assertEqual(len(beats), 1)
        self.assertTrue(os.path.exists(os.path.join(tmp, "log.csv")))
        second = os.path.join(tmp, "log-0000_48_00.0.csv")
        self.assertTrue(os.path.exists(second))
        self.assertEqual(len(open(second).read().strip().split(",")), 12)

    def test_clock_pins_are_independent_per_card(self):
        pinned = (40, 45, 42, 100, 925, 350, 100, 40, 40, 40, 1500)
        idle = self.GOOD
        # card 1 pinned for 2 iterations (6 s apart >= 5 s) trips; card 2 alternates so never reaches 5 s
        reasons, _, _ = self._run({"hw0": [pinned, pinned], "hw1": [pinned, idle]}, loops=2)
        self.assertEqual(len(reasons), 1)
        self.assertIn("[<pci-45>] clock pin", reasons[0])

    def test_missing_sensor_on_second_card_trips_after_three_reads(self):
        reasons, beats, _ = self._run({"hw0": [self.GOOD] * 3, "hw1": [None] * 3}, loops=3)
        self.assertEqual(len(reasons), 1)
        self.assertIn("[<pci-48>] telemetry loss", reasons[0])
        self.assertEqual(beats, [])

    def test_missing_expected_card_at_startup_is_fatal(self):
        with mock.patch.object(sys, "argv", ["guard.py"]), \
             mock.patch.object(guard, "find_cards", return_value=self.CARDS[:1]), \
             mock.patch.object(guard, "EXPECTED_BDFS", ("<pci-45>", "<pci-48>")), \
             mock.patch.object(guard, "RUN_DIR", tempfile.mkdtemp()):
            with self.assertRaises(SystemExit) as ctx:
                guard.main()
        self.assertEqual(ctx.exception.code, 1)

    def test_latch_preserves_first_cause_but_still_stops_and_kills(self):
        with tempfile.TemporaryDirectory() as tmp:
            latch = os.path.join(tmp, "TRIPPED")
            events = []
            with mock.patch.object(guard, "TRIPPED", latch), \
                 mock.patch.object(guard, "stop_inference_service", lambda: events.append("stop")), \
                 mock.patch.object(guard, "kill_llama", lambda: events.append("kill") or "none"):
                guard.trip("first cause")
                guard.trip("second cause")
            self.assertIn("first cause", open(latch).read())
            self.assertNotIn("second cause", open(latch).read())
            self.assertEqual(events, ["stop", "kill", "stop", "kill"])


if __name__ == "__main__":
    unittest.main()
