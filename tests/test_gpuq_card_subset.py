#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for tools/gpuq_card_subset.py using an isolated fake sysfs tree."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL = REPO_ROOT / "tools" / "gpuq_card_subset.py"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_fake_sysfs(root: Path, n_cards: int = 3) -> list[str]:
    devs: list[str] = []
    for idx in range(n_cards):
        dev = f"card-{idx}"
        base = root / "bus" / "pci" / "devices" / dev
        _write_text(base / "vendor", "0x1002\n")
        _write_text(base / "device", "0x66a1\n")
        _write_text(base / "mem_info_vram_used", "0\n")
        _write_text(base / "hwmon" / f"hwmon{idx}" / "power1_cap", "200000000\n")
        _write_text(base / "ras" / "gfx_err_count", "ue: 0\nce: 0\nde: 0\n")
        devs.append(dev)
    (root / "class" / "kfd" / "kfd" / "proc").mkdir(parents=True, exist_ok=True)
    return devs


def _wait_for_file(
    path: Path, proc: subprocess.Popen[str] | None = None, timeout: float = 10.0
) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists():
            return
        if proc is not None and proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            out = proc.stdout.read() if proc.stdout else ""
            raise AssertionError(
                f"process exited ({proc.returncode}) before creating {path}\nstdout:\n{out}\nstderr:\n{err}"
            )
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {path}")


class TestGpuqCardSubset(unittest.TestCase):
    def test_policy_cap_follows_the_card_count(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("gpuq_cs", Path(__file__).resolve().parents[1] / "tools" / "gpuq_card_subset.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual([mod.policy_cap_default(n) for n in (1, 2, 3, 4, 8)], [200, 200, 200, 150, 150])
        old = os.environ.get("GPUQ_EXPECTED_MI50")
        try:
            os.environ["GPUQ_EXPECTED_MI50"] = "4"
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["GPUQ_STATE_DIR"] = tmp
                pol = mod.policy()
            self.assertEqual((pol["policy_cap_w"], pol["burst_over_w"]), (150, 150))
        finally:
            os.environ.pop("GPUQ_STATE_DIR", None)
            if old is None:
                os.environ.pop("GPUQ_EXPECTED_MI50", None)
            else:
                os.environ["GPUQ_EXPECTED_MI50"] = old

    def test_check_default_cap_and_burst_boundary(self) -> None:
        common = ["check", "--max-sec", "300", "--load-sec", "0", "--margin", "0"]
        default = self._run_cli(common)
        self.assertEqual(default.returncode, 0, default.stderr + default.stdout)
        self.assertIn("200 W", default.stdout)
        over = self._run_cli(common + ["--caps", "201"])
        self.assertEqual(over.returncode, 1, over.stderr + over.stdout)
        self.assertIn("burst allowance", over.stdout)

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="test-gpuq-subset-")
        self.base = Path(self._td.name)
        self.sysfs_dir = self.base / "sysfs"
        self.state_dir = self.base / "state"
        self.lease_file = self.base / "leases" / "gpu.json"
        self.gpuq_root = self.base / "root"
        self.devs = _make_fake_sysfs(self.sysfs_dir, n_cards=3)
        self.env = os.environ.copy()
        self.env.update(
            {
                "GPUQ_SYSFS_ROOT": str(self.sysfs_dir),
                "GPUQ_STATE_DIR": str(self.state_dir),
                "GPUQ_LEASE_FILE": str(self.lease_file),
                "GPUQ_ROOT": str(self.gpuq_root),
                "GPUQ_EXPECTED_MI50": "3",
                "GPUQ_POLL_SEC": "0.05",
                "GPUQ_RAS_POLL_SEC": "0.2",
                "GPUQ_RAS_GRACE_SEC": "0.5",
            }
        )
        self._procs: list[subprocess.Popen[str]] = []

    def tearDown(self) -> None:
        for p in self._procs:
            if p.poll() is None:
                p.kill()
                p.wait()
            for stream in (p.stdout, p.stderr):
                if stream is not None:
                    stream.close()
        self._td.cleanup()

    def _run_cli(
        self, args: list[str], extra_env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        env = dict(self.env)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [sys.executable, str(TOOL), *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )

    def _popen_cli(
        self, args: list[str], extra_env: dict[str, str] | None = None
    ) -> subprocess.Popen[str]:
        env = dict(self.env)
        if extra_env:
            env.update(extra_env)
        proc = subprocess.Popen(
            [sys.executable, str(TOOL), *args],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._procs.append(proc)
        return proc

    def _status_json(self) -> dict:
        cp = self._run_cli(["status", "--json"])
        self.assertEqual(cp.returncode, 0, cp.stderr)
        return json.loads(cp.stdout)

    def test_a_concurrent_non_overlapping_subsets_and_schema(self) -> None:
        """(a) --cards 0 and --cards 1,2 run concurrently with multi-holder state."""
        a_started = self.base / "a.started"
        a_release = self.base / "a.release"
        b_out = self.base / "b.out"

        proc_a = self._popen_cli(
            [
                "run",
                "--session",
                "sess-a",
                "--cards",
                "0",
                "--purpose",
                "job A on card 0",
                "--reason",
                "subset A",
                "--",
                sys.executable,
                "-c",
                (
                    "import pathlib, time\n"
                    f"pathlib.Path({str(a_started)!r}).write_text('1')\n"
                    f"while not pathlib.Path({str(a_release)!r}).exists():\n"
                    "    time.sleep(0.05)\n"
                ),
            ]
        )
        try:
            _wait_for_file(a_started, proc=proc_a)
            # Launch job B on cards 1,2 while job A is actively holding card 0
            cp_b = self._run_cli(
                [
                    "run",
                    "--session",
                    "sess-b",
                    "--cards",
                    "1,2",
                    "--wait",
                    "0",
                    "--purpose",
                    "job B on cards 1,2",
                    "--reason",
                    "subset B",
                    "--",
                    sys.executable,
                    "-c",
                    (
                        "import json, os, pathlib; "
                        f"pathlib.Path({str(b_out)!r}).write_text(json.dumps({{"
                        "'rocr': os.environ.get('ROCR_VISIBLE_DEVICES'), "
                        "'hip': os.environ.get('HIP_VISIBLE_DEVICES')"
                        "}))"
                    ),
                ]
            )
            self.assertEqual(cp_b.returncode, 0, cp_b.stderr)
            self.assertTrue(b_out.exists(), "job B must complete while job A still runs")
            b_env = json.loads(b_out.read_text(encoding="utf-8"))
            self.assertEqual(b_env, {"rocr": "1,2", "hip": "1,2"})

            # Also verify two simultaneous long-lived holders appear together in status --json
            b2_started = self.base / "b2.started"
            b2_release = self.base / "b2.release"
            proc_b2 = self._popen_cli(
                [
                    "run",
                    "--session",
                    "sess-b2",
                    "--cards",
                    "1,2",
                    "--wait",
                    "0",
                    "--purpose",
                    "concurrent hold 1,2",
                    "--reason",
                    "concurrent check",
                    "--",
                    sys.executable,
                    "-c",
                    (
                        "import pathlib, time\n"
                        f"pathlib.Path({str(b2_started)!r}).write_text('1')\n"
                        f"while not pathlib.Path({str(b2_release)!r}).exists():\n"
                        "    time.sleep(0.05)\n"
                    ),
                ]
            )
            try:
                _wait_for_file(b2_started, proc=proc_b2)
                st = self._status_json()
                self.assertNotIn("holder", st)
                holders = st["holders"]
                self.assertEqual(len(holders), 2, st)
                by_sess = {h["session"]: h for h in holders}
                self.assertEqual(by_sess["sess-a"]["cards"], [0])
                self.assertFalse(by_sess["sess-a"]["exclusive"])
                self.assertEqual(by_sess["sess-b2"]["cards"], [1, 2])
                self.assertFalse(by_sess["sess-b2"]["exclusive"])
                for key in ("id", "session", "cards", "exclusive", "pid", "started_at", "max_sec", "reason"):
                    self.assertIn(key, by_sess["sess-a"])
                    self.assertIn(key, by_sess["sess-b2"])
                # Lease mirror exists while holders are active
                self.assertTrue(self.lease_file.exists())
            finally:
                b2_release.write_text("go", encoding="utf-8")
                proc_b2.wait(timeout=10)
        finally:
            a_release.write_text("go", encoding="utf-8")
            proc_a.wait(timeout=10)

        self.assertEqual(proc_a.returncode, 0)
        st_after = self._status_json()
        self.assertEqual(st_after["holders"], [])
        self.assertFalse(self.lease_file.exists())

    def test_b_overlapping_subset_blocks_and_queues_fifo(self) -> None:
        """(b) Overlapping --cards 0,1 blocks/queues behind card 0 holder in FIFO order."""
        a_started = self.base / "a.started"
        a_release = self.base / "a.release"
        order_log = self.base / "order.txt"

        proc_a = self._popen_cli(
            [
                "run",
                "--session",
                "sess-a",
                "--cards",
                "0",
                "--purpose",
                "hold card 0",
                "--",
                sys.executable,
                "-c",
                (
                    "import pathlib, time\n"
                    f"pathlib.Path({str(a_started)!r}).write_text('1')\n"
                    f"while not pathlib.Path({str(a_release)!r}).exists():\n"
                    "    time.sleep(0.05)\n"
                    f"with open({str(order_log)!r}, 'a') as f:\n"
                    "    f.write('A\\n')\n"
                ),
            ]
        )
        try:
            _wait_for_file(a_started, proc=proc_a)

            # Fail-fast check with --wait 0 must return 3 (BUSY)
            cp_fast = self._run_cli(
                [
                    "run",
                    "--session",
                    "sess-fast",
                    "--cards",
                    "0,1",
                    "--wait",
                    "0",
                    "--purpose",
                    "should fail fast",
                    "--",
                    sys.executable,
                    "-c",
                    "print('should not run')",
                ]
            )
            self.assertEqual(cp_fast.returncode, 3, cp_fast.stderr)

            # Park two overlapping waiters: C (--cards 0,1) then D (--cards 0)
            proc_c = self._popen_cli(
                [
                    "run",
                    "--session",
                    "sess-c",
                    "--cards",
                    "0,1",
                    "--wait",
                    "10",
                    "--purpose",
                    "waiter C",
                    "--",
                    sys.executable,
                    "-c",
                    f"with open({str(order_log)!r}, 'a') as f: f.write('C\\n')",
                ]
            )
            # Wait until C is recorded in the queue before launching D
            deadline = time.time() + 5.0
            while time.time() < deadline:
                st = self._status_json()
                if any(q["session"] == "sess-c" for q in st["queue"]):
                    break
                time.sleep(0.05)
            else:
                self.fail("sess-c did not enter queue")

            proc_d = self._popen_cli(
                [
                    "run",
                    "--session",
                    "sess-d",
                    "--cards",
                    "0",
                    "--wait",
                    "10",
                    "--purpose",
                    "waiter D",
                    "--",
                    sys.executable,
                    "-c",
                    f"with open({str(order_log)!r}, 'a') as f: f.write('D\\n')",
                ]
            )
            deadline = time.time() + 5.0
            while time.time() < deadline:
                st = self._status_json()
                if len(st["queue"]) == 2:
                    break
                time.sleep(0.05)
            self.assertEqual([q["session"] for q in st["queue"]], ["sess-c", "sess-d"])

            # Release A and verify C then D run in FIFO order
            a_release.write_text("go", encoding="utf-8")
            proc_a.wait(timeout=10)
            proc_c.wait(timeout=10)
            proc_d.wait(timeout=10)
            self.assertEqual(proc_a.returncode, 0)
            self.assertEqual(proc_c.returncode, 0)
            self.assertEqual(proc_d.returncode, 0)
            self.assertEqual(order_log.read_text(encoding="utf-8").splitlines(), ["A", "C", "D"])
        finally:
            if not a_release.exists():
                a_release.write_text("go", encoding="utf-8")
            proc_a.wait(timeout=10)

    def test_c_default_exclusive_waits_for_all_cards(self) -> None:
        """(c) Default whole-rig --exclusive (no --cards) waits for all active subset leases."""
        a_started = self.base / "a.started"
        a_release = self.base / "a.release"
        b_started = self.base / "b.started"
        b_release = self.base / "b.release"
        ex_done = self.base / "ex.json"

        proc_a = self._popen_cli(
            [
                "run",
                "--session",
                "sess-a",
                "--cards",
                "0",
                "--purpose",
                "hold 0",
                "--",
                sys.executable,
                "-c",
                (
                    "import pathlib, time\n"
                    f"pathlib.Path({str(a_started)!r}).write_text('1')\n"
                    f"while not pathlib.Path({str(a_release)!r}).exists():\n"
                    "    time.sleep(0.05)\n"
                ),
            ]
        )
        proc_b = self._popen_cli(
            [
                "run",
                "--session",
                "sess-b",
                "--cards",
                "1,2",
                "--purpose",
                "hold 1,2",
                "--",
                sys.executable,
                "-c",
                (
                    "import pathlib, time\n"
                    f"pathlib.Path({str(b_started)!r}).write_text('1')\n"
                    f"while not pathlib.Path({str(b_release)!r}).exists():\n"
                    "    time.sleep(0.05)\n"
                ),
            ]
        )
        try:
            _wait_for_file(a_started, proc=proc_a)
            _wait_for_file(b_started, proc=proc_b)

            # Fail-fast default whole-rig request must be refused while cards are held
            cp_fast = self._run_cli(
                [
                    "run",
                    "--session",
                    "sess-ex-fast",
                    "--wait",
                    "0",
                    "--purpose",
                    "whole rig fast",
                    "--",
                    sys.executable,
                    "-c",
                    "pass",
                ]
            )
            self.assertEqual(cp_fast.returncode, 3, cp_fast.stderr)

            # Launch whole-rig default exclusive job with --wait 10
            proc_ex = self._popen_cli(
                [
                    "run",
                    "--session",
                    "sess-ex",
                    "--wait",
                    "10",
                    "--purpose",
                    "whole rig perf",
                    "--",
                    sys.executable,
                    "-c",
                    (
                        "import json, os, pathlib; "
                        f"pathlib.Path({str(ex_done)!r}).write_text(json.dumps({{"
                        "'rocr': os.environ.get('ROCR_VISIBLE_DEVICES'), "
                        "'hip': os.environ.get('HIP_VISIBLE_DEVICES'), "
                        "'excl': os.environ.get('GPUQ_EXCLUSIVE')"
                        "}))"
                    ),
                ]
            )
            try:
                # Release A only: B still holds cards 1,2 so exclusive job MUST still wait
                a_release.write_text("go", encoding="utf-8")
                proc_a.wait(timeout=10)
                time.sleep(0.25)
                self.assertFalse(ex_done.exists(), "exclusive job ran before cards 1,2 were freed")

                # Release B: now all cards are free, exclusive job runs
                b_release.write_text("go", encoding="utf-8")
                proc_b.wait(timeout=10)
                proc_ex.wait(timeout=10)
                self.assertEqual(proc_ex.returncode, 0)
                ex_env = json.loads(ex_done.read_text(encoding="utf-8"))
                self.assertEqual(ex_env, {"rocr": "0,1,2", "hip": "0,1,2", "excl": "1"})
            finally:
                if proc_ex.poll() is None:
                    proc_ex.kill()
                    proc_ex.wait()
        finally:
            a_release.write_text("go", encoding="utf-8")
            b_release.write_text("go", encoding="utf-8")
            proc_a.wait(timeout=10)
            proc_b.wait(timeout=10)

    def test_d_visible_devices_exported(self) -> None:
        """(d) ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES match requested subset."""
        cases = [
            (["--cards", "0"], "0"),
            (["--cards", "0,2"], "0,2"),
            (["--cards", "2,0"], "0,2"),
            ([], "0,1,2"),
        ]
        for idx, (flags, expected) in enumerate(cases):
            out = self.base / f"env-{idx}.json"
            cp = self._run_cli(
                [
                    "run",
                    "--session",
                    f"env-{idx}",
                    *flags,
                    "--purpose",
                    "check visible devices",
                    "--",
                    sys.executable,
                    "-c",
                    (
                        "import json, os, pathlib; "
                        f"pathlib.Path({str(out)!r}).write_text(json.dumps({{"
                        "'rocr': os.environ.get('ROCR_VISIBLE_DEVICES'), "
                        "'hip': os.environ.get('HIP_VISIBLE_DEVICES'), "
                        "'cards': os.environ.get('GPUQ_CARDS')"
                        "}))"
                    ),
                ]
            )
            self.assertEqual(cp.returncode, 0, cp.stderr)
            got = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(
                got,
                {"rocr": expected, "hip": expected, "cards": expected},
            )

    def test_e_stale_pid_lease_recovery(self) -> None:
        """(e) Dead holder PIDs are reaped automatically and cards become available."""
        # 1. Live subprocess SIGKILL recovery
        a_started = self.base / "kill.started"
        proc = self._popen_cli(
            [
                "run",
                "--session",
                "sess-killed",
                "--cards",
                "0",
                "--purpose",
                "will be sigkilled",
                "--",
                sys.executable,
                "-c",
                (
                    "import pathlib, time; "
                    f"pathlib.Path({str(a_started)!r}).write_text('1'); "
                    "time.sleep(30)"
                ),
            ]
        )
        _wait_for_file(a_started)
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)

        st = self._status_json()
        self.assertEqual(st["holders"], [])
        self.assertTrue(any("aborted" in e.get("flags", []) for e in st["ledger"]))

        # Card 0 must be immediately acquirable again
        cp = self._run_cli(
            [
                "run",
                "--session",
                "sess-after-kill",
                "--cards",
                "0",
                "--wait",
                "0",
                "--purpose",
                "post-kill acquire",
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
        )
        self.assertEqual(cp.returncode, 0, cp.stderr)

        # 2. Pre-seeded stale PID holder in state.json (no real process)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.state_dir / "state.json").write_text(
            json.dumps(
                {
                    "version": 2,
                    "holders": [
                        {
                            "id": "dead0001",
                            "session": "ghost-session",
                            "cards": [1, 2],
                            "exclusive": False,
                            "pid": 99999999,
                            "started_at": int(time.time() * 1000),
                            "max_sec": 600,
                            "reason": "crashed",
                        }
                    ],
                    "queue": [],
                    "ledger": [],
                }
            ),
            encoding="utf-8",
        )
        cp2 = self._run_cli(
            [
                "run",
                "--session",
                "sess-reap-seeded",
                "--cards",
                "1,2",
                "--wait",
                "0",
                "--purpose",
                "reap seeded stale pid",
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
        )
        self.assertEqual(cp2.returncode, 0, cp2.stderr)

    def test_scoped_vram_kfd_and_ras(self) -> None:
        """VRAM preflight, KFD ownership, and RAS watch are scoped to leased cards."""
        # Card 0 has 1 GiB VRAM used; cards 1,2 are clean
        _write_text(
            self.sysfs_dir / "bus" / "pci" / "devices" / self.devs[0] / "mem_info_vram_used",
            str(1024 * 1024 * 1024) + "\n",
        )
        cp_12 = self._run_cli(
            [
                "acquire",
                "--session",
                "vram-12",
                "--cards",
                "1,2",
                "--wait",
                "0",
                "--purpose",
                "subset unaffected by card 0 VRAM",
            ]
        )
        self.assertEqual(cp_12.returncode, 0, cp_12.stderr)
        cp_rel = self._run_cli(["release", "--session", "vram-12"])
        self.assertEqual(cp_rel.returncode, 0, cp_rel.stderr)

        # Requesting card 0 with dirty VRAM fails preflight (exit 4)
        cp_0 = self._run_cli(
            [
                "acquire",
                "--session",
                "vram-0",
                "--cards",
                "0",
                "--wait",
                "0",
                "--purpose",
                "should fail preflight",
            ]
        )
        self.assertEqual(cp_0.returncode, 4, cp_0.stderr)

        # Reset card 0 VRAM; verify KFD proc owned by active holder A on card 0
        # does not block job B on cards 1,2, while an unowned KFD proc does.
        _write_text(
            self.sysfs_dir / "bus" / "pci" / "devices" / self.devs[0] / "mem_info_vram_used",
            "0\n",
        )
        a_started = self.base / "kfd_a.started"
        a_release = self.base / "kfd_a.release"
        proc_a = self._popen_cli(
            [
                "run",
                "--session",
                "kfd-a",
                "--cards",
                "0",
                "--purpose",
                "owns kfd on card 0",
                "--",
                sys.executable,
                "-c",
                (
                    "import os, pathlib, time\n"
                    f"kfd = pathlib.Path({str(self.sysfs_dir)!r}) / 'class' / 'kfd' / 'kfd' / 'proc' / str(os.getpid())\n"
                    "kfd.mkdir(parents=True, exist_ok=True)\n"
                    f"pathlib.Path({str(a_started)!r}).write_text('1')\n"
                    f"while not pathlib.Path({str(a_release)!r}).exists():\n"
                    "    time.sleep(0.05)\n"
                    "kfd.rmdir()\n"
                ),
            ]
        )
        try:
            _wait_for_file(a_started, proc=proc_a)
            cp_kfd_ok = self._run_cli(
                [
                    "run",
                    "--session",
                    "kfd-b",
                    "--cards",
                    "1,2",
                    "--wait",
                    "0",
                    "--purpose",
                    "disjoint from card 0 kfd",
                    "--",
                    sys.executable,
                    "-c",
                    "pass",
                ]
            )
            self.assertEqual(cp_kfd_ok.returncode, 0, cp_kfd_ok.stderr)
        finally:
            a_release.write_text("go", encoding="utf-8")
            proc_a.wait(timeout=10)

        # Foreign unowned KFD entry blocks preflight
        foreign_kfd = self.sysfs_dir / "class" / "kfd" / "kfd" / "proc" / "999999"
        foreign_kfd.mkdir(parents=True, exist_ok=True)
        cp_fkfd = self._run_cli(
            [
                "acquire",
                "--session",
                "fkfd",
                "--cards",
                "1,2",
                "--wait",
                "0",
                "--purpose",
                "foreign kfd blocks",
            ]
        )
        self.assertEqual(cp_fkfd.returncode, 4, cp_fkfd.stderr)
        foreign_kfd.rmdir()

        # Scoped RAS watch: fault on card 0 does NOT stop job on cards 1,2;
        # fault on card 2 DOES stop job on cards 1,2 with exit 125.
        r_started = self.base / "ras.started"
        r_done = self.base / "ras.done"
        proc_r = self._popen_cli(
            [
                "run",
                "--session",
                "ras-12",
                "--cards",
                "1,2",
                "--purpose",
                "ras scoped test",
                "--",
                sys.executable,
                "-c",
                (
                    "import pathlib, time\n"
                    f"pathlib.Path({str(r_started)!r}).write_text('1')\n"
                    f"while not pathlib.Path({str(r_done)!r}).exists():\n"
                    "    time.sleep(0.05)\n"
                ),
            ]
        )
        _wait_for_file(r_started, proc=proc_r)
        _write_text(
            self.sysfs_dir / "bus" / "pci" / "devices" / self.devs[0] / "ras" / "gfx_err_count",
            "ue: 1\nce: 0\nde: 0\n",
        )
        time.sleep(0.6)
        self.assertIsNone(proc_r.poll(), "card 0 RAS UE must not stop cards 1,2 job")

        _write_text(
            self.sysfs_dir / "bus" / "pci" / "devices" / self.devs[2] / "ras" / "gfx_err_count",
            "ue: 1\nce: 0\nde: 0\n",
        )
        proc_r.wait(timeout=10)
        self.assertEqual(proc_r.returncode, 125)

    def test_v1_holder_migration_and_subcommands(self) -> None:
        """Legacy v1 state.json migrates cleanly; verify/load/token/release/self-test work."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.state_dir / "state.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "holder": {
                        "token": "v1tok",
                        "session": "v1-sess",
                        "pid": None,
                        "pidStart": "0",
                        "purpose": "legacy v1",
                        "acquiredAt": int(time.time() * 1000),
                        "expiresAt": int(time.time() * 1000) + 60_000,
                        "maxSec": 60,
                        "supervised": False,
                    },
                    "queue": [],
                    "ledger": [],
                }
            ),
            encoding="utf-8",
        )
        st = self._status_json()
        self.assertEqual(st["version"], 2)
        self.assertEqual(len(st["holders"]), 1)
        self.assertEqual(st["holders"][0]["cards"], [0, 1, 2])
        self.assertEqual(self._run_cli(["verify", "--token", "v1tok"]).returncode, 0)
        self.assertEqual(self._run_cli(["load", "--token", "v1tok", "--cards", "3"]).returncode, 0)
        self.assertEqual(self._run_cli(["release", "--token", "v1tok"]).returncode, 0)
        self.assertEqual(self._run_cli(["--self-test"]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
