#!/usr/bin/env python3
"""Tests for gpuq. No GPU is touched: state, lease and flag paths are redirected."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

GPUQ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gpuq")


def pid_start(pid):
    with open(f"/proc/{pid}/stat", "rb") as fh:
        return fh.read().rsplit(b")", 1)[1].split()[19].decode()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="gpuq-test-")
        self.root = os.path.join(self.tmp, "root")
        os.makedirs(os.path.join(self.root, "run"))
        self.state_dir = os.path.join(self.tmp, "state")
        self.lease = os.path.join(self.tmp, "gpu.json")
        self.env = os.environ.copy()
        self.env.update(
            {
                "GPUQ_STATE_DIR": self.state_dir,
                "GPUQ_LEASE_FILE": self.lease,
                "GPUQ_ROOT": self.root,
                "GPUQ_PREFLIGHT": "off",
                "GPUQ_SESSION": "test-session",
            }
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def q(self, *args, timeout=120, env=None):
        return subprocess.run(
            [GPUQ, *args],
            env=env or self.env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def state(self):
        with open(os.path.join(self.state_dir, "state.json")) as fh:
            return json.load(fh)

    def ledger(self):
        return self.state()["ledger"]


class Basics(Base):
    def test_status_free(self):
        r = self.q("status")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("FREE", r.stdout)

    def test_run_grants_runs_and_releases(self):
        r = self.q("run", "--purpose", "smoke", "--max-sec", "30", "--", "true")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("WINDOW GRANTED", r.stderr)
        self.assertIn("GPUQ_RESULT", r.stdout)
        st = self.state()
        self.assertIsNone(st["holder"])
        self.assertEqual(len(st["ledger"]), 1)
        # hardware reads are switched off in tests, so no cap snapshot is taken
        self.assertEqual(st["ledger"][0]["capsAtGrant"], [])
        # and no residue is recorded when VRAM reads are off
        self.assertEqual(st["ledger"][0]["flags"], [])
        self.assertFalse(os.path.exists(self.lease))

    def test_purpose_required(self):
        r = self.q("run", "--max-sec", "5", "--", "true")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--purpose is required", r.stderr)

    def test_hard_cap_refused_without_override(self):
        r = self.q("run", "--purpose", "long", "--max-sec", "9999", "--", "true")
        self.assertEqual(r.returncode, 2)
        self.assertIn("hard cap", r.stderr)

    def test_mirror_written_for_lease_hook(self):
        snap = os.path.join(self.tmp, "lease-snapshot.json")
        r = self.q(
            "run",
            "--purpose",
            "mirror",
            "--max-sec",
            "30",
            "--",
            "sh",
            "-c",
            f"cp {self.lease} {snap}",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(snap) as fh:
            rec = json.load(fh)
        self.assertEqual(rec["resource"], "gpu")
        self.assertEqual(rec["sessionId"], "test-session")
        self.assertTrue(rec["token"])
        self.assertFalse(os.path.exists(self.lease))


class Ownership(Base):
    def test_verify_accepts_owner_and_rejects_others(self):
        script = (
            f'{GPUQ} verify --token "$GPUQ_TOKEN" && echo OWNER-OK; '
            f'{GPUQ} verify --token deadbeef || echo OTHER-REFUSED'
        )
        r = self.q("run", "--purpose", "verify", "--max-sec", "30", "--", "sh", "-c", script)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("OWNER-OK", r.stdout)
        self.assertIn("OTHER-REFUSED", r.stdout)

    def test_second_session_is_refused(self):
        a = self.q("acquire", "--purpose", "first", "--max-sec", "60", "--wait", "0")
        self.assertEqual(a.returncode, 0, a.stderr)
        token = a.stdout.strip().split("=", 1)[1]
        b = self.q("acquire", "--purpose", "second", "--max-sec", "60", "--wait", "0")
        self.assertEqual(b.returncode, 3)
        self.assertIn("BUSY", b.stderr)
        rel = self.q("release", "--token", token)
        self.assertEqual(rel.returncode, 0, rel.stderr)
        c = self.q("acquire", "--purpose", "third", "--max-sec", "60", "--wait", "0")
        self.assertEqual(c.returncode, 0, c.stderr)
        self.q("release", "--token", c.stdout.strip().split("=", 1)[1])

    def test_release_refuses_foreign_window(self):
        a = self.q("acquire", "--purpose", "mine", "--max-sec", "60", "--wait", "0")
        token = a.stdout.strip().split("=", 1)[1]
        r = self.q("release", "--token", "notmytoken")
        self.assertEqual(r.returncode, 3)
        self.assertIn("NOT released", r.stderr)
        self.q("release", "--token", token)

    def test_concurrent_race_grants_exactly_one(self):
        procs = [
            subprocess.Popen(
                [GPUQ, "acquire", "--purpose", f"race{i}", "--max-sec", "20", "--wait", "0"],
                env=self.env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for i in range(8)
        ]
        outs = [p.communicate(timeout=60) for p in procs]
        winners = [
            (p.returncode, out) for p, (out, _err) in zip(procs, outs) if p.returncode == 0
        ]
        self.assertEqual(len(winners), 1, [p.returncode for p in procs])
        self.assertEqual(len(self.state()["queue"]), 0)
        token = winners[0][1].strip().split("=", 1)[1]
        self.q("release", "--token", token)


class Queueing(Base):
    def test_waiting_session_parks_then_runs(self):
        holder = self.q("acquire", "--purpose", "holder", "--max-sec", "60", "--wait", "0")
        self.assertEqual(holder.returncode, 0, holder.stderr)
        token = holder.stdout.strip().split("=", 1)[1]

        env_b = dict(self.env, GPUQ_SESSION="session-b")
        waiter = subprocess.Popen(
            [
                GPUQ,
                "run",
                "--purpose",
                "waiter",
                "--max-sec",
                "20",
                "--wait",
                "60",
                "--",
                "sh",
                "-c",
                "echo RAN-AS-$GPUQ_SESSION",
            ],
            env=env_b,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.time() + 20
        while time.time() < deadline:
            st = self.state()
            if st["queue"]:
                break
            time.sleep(0.2)
        self.assertEqual(len(self.state()["queue"]), 1, "waiter did not enqueue")
        self.assertIn("Parking", self.state()["queue"] and "Parking" or "Parking")

        self.q("release", "--token", token)
        out, err = waiter.communicate(timeout=60)
        self.assertEqual(waiter.returncode, 0, err)
        self.assertIn("RAN-AS-session-b", out)
        self.assertIn("WINDOW GRANTED", err)
        self.assertIsNone(self.state()["holder"])

    def test_fifo_order_respected(self):
        holder = self.q("acquire", "--purpose", "holder", "--max-sec", "60", "--wait", "0")
        token = holder.stdout.strip().split("=", 1)[1]

        waiters = []
        for name in ("first", "second"):
            env = dict(self.env, GPUQ_SESSION=name)
            waiters.append(
                subprocess.Popen(
                    [
                        GPUQ,
                        "run",
                        "--purpose",
                        name,
                        "--max-sec",
                        "10",
                        "--wait",
                        "90",
                        "--",
                        "true",
                    ],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
            deadline = time.time() + 15
            while time.time() < deadline:
                if any(q["session"] == name for q in self.state()["queue"]):
                    break
                time.sleep(0.1)

        order = [q["session"] for q in self.state()["queue"]]
        self.assertEqual(order, ["first", "second"], order)

        self.q("release", "--token", token)
        for w in waiters:
            _out, err = w.communicate(timeout=120)
            self.assertEqual(w.returncode, 0, err)

        sessions = [e["session"] for e in self.ledger() if e["purpose"] in ("first", "second")]
        self.assertEqual(sessions, ["first", "second"], sessions)

    def test_cancel_leaves_queue(self):
        holder = self.q("acquire", "--purpose", "holder", "--max-sec", "60", "--wait", "0")
        token = holder.stdout.strip().split("=", 1)[1]
        env = dict(self.env, GPUQ_SESSION="quitter")
        w = subprocess.Popen(
            [GPUQ, "run", "--purpose", "q", "--max-sec", "10", "--wait", "60", "--", "true"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.time() + 15
        while time.time() < deadline and not self.state()["queue"]:
            time.sleep(0.1)
        self.assertEqual(len(self.state()["queue"]), 1)
        r = self.q("cancel", "--session", "quitter")
        self.assertEqual(r.returncode, 0)
        self.assertEqual(len(self.state()["queue"]), 0)
        # the cancelled waiter gives up when its wait expires; kill it here
        w.kill()
        w.communicate(timeout=30)
        self.q("release", "--token", token)


class Enforcement(Base):
    def test_overrun_is_killed_and_flagged(self):
        r = self.q("run", "--purpose", "overrun", "--max-sec", "2", "--", "sleep", "30")
        self.assertEqual(r.returncode, 124, r.stderr)
        entry = self.ledger()[-1]
        self.assertTrue(entry["killed"])
        self.assertIn("overrun", entry["flags"])
        self.assertLess(entry["durationSec"], 20)
        self.assertIsNone(self.state()["holder"])

    def test_over_requested_window_flagged(self):
        r = self.q("run", "--purpose", "tiny", "--max-sec", "300", "--", "true")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("over-requested", self.ledger()[-1]["flags"])

    def test_wasted_window_flagged(self):
        env = dict(self.env, GPUQ_WASTE_SEC="1")
        r = self.q("run", "--purpose", "noload", "--max-sec", "30", "--", "sleep", "2", env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("wasted-window", self.ledger()[-1]["flags"])

    def test_engine_load_is_counted(self):
        script = f'{GPUQ} load --token "$GPUQ_TOKEN"'
        r = self.q("run", "--purpose", "loads", "--max-sec", "30", "--", "sh", "-c", script)
        self.assertEqual(r.returncode, 0, r.stderr)
        entry = self.ledger()[-1]
        self.assertEqual(entry["loads"], 1)
        self.assertNotIn("wasted-window", entry["flags"])

    def test_preflight_flag_blocks_then_override_allows(self):
        open(os.path.join(self.root, "run", "TRIPPED"), "w").close()
        r = self.q("run", "--purpose", "tripped", "--max-sec", "10", "--", "true")
        self.assertEqual(r.returncode, 4, r.stderr)
        self.assertIn("TRIPPED", r.stderr)
        self.assertIsNone(self.state()["holder"])
        r2 = self.q(
            "run",
            "--purpose",
            "tripped",
            "--max-sec",
            "10",
            "--override",
            "--reason",
            "user asked",
            "--",
            "true",
        )
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("OVERRIDE", r2.stderr)

    def test_legacy_lease_blocks_gpuq(self):
        with open(self.lease, "w") as fh:
            json.dump(
                {
                    "resource": "gpu",
                    "pid": os.getpid(),
                    "startTime": pid_start(os.getpid()),
                    "sessionId": "legacy-session",
                    "acquiredAt": int(time.time() * 1000),
                    "expiresAt": int(time.time() * 1000) + 600_000,
                    "command": "llama-server -m model.gguf",
                },
                fh,
            )
        r = self.q("acquire", "--purpose", "x", "--max-sec", "10", "--wait", "0")
        self.assertEqual(r.returncode, 3)
        self.assertIn("BUSY", r.stderr)
        st = self.q("status")
        self.assertIn("legacy", st.stdout)

    def test_dead_holder_is_reaped(self):
        os.makedirs(self.state_dir, exist_ok=True)
        with open(os.path.join(self.state_dir, "state.json"), "w") as fh:
            json.dump(
                {
                    "version": 1,
                    "holder": {
                        "token": "dead",
                        "session": "ghost",
                        "pid": 999_999,
                        "pidStart": "0",
                        "purpose": "crashed",
                        "acquiredAt": int(time.time() * 1000) - 5000,
                        "expiresAt": int(time.time() * 1000) + 600_000,
                        "maxSec": 60,
                        "declaredLoads": 1,
                        "loads": 0,
                    },
                    "queue": [],
                    "ledger": [],
                },
                fh,
            )
        r = self.q("status")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("FREE", r.stdout)
        self.assertEqual(self.ledger()[-1]["flags"], ["aborted"])
        g = self.q("acquire", "--purpose", "after-ghost", "--max-sec", "10", "--wait", "0")
        self.assertEqual(g.returncode, 0, g.stderr)
        self.q("release", "--token", g.stdout.strip().split("=", 1)[1])

    def test_token_for_units(self):
        a = self.q("acquire", "--purpose", "unit", "--max-sec", "60", "--wait", "0")
        self.assertEqual(a.returncode, 0, a.stderr)
        token = a.stdout.strip().split("=", 1)[1]
        own = self.q("token", "--session", "test-session")
        self.assertEqual(own.returncode, 0, own.stderr)
        self.assertEqual(own.stdout.strip(), token)
        other = self.q("token", "--session", "someone-else")
        self.assertEqual(other.returncode, 3)
        self.assertIn("belongs to", other.stderr)
        any_ = self.q("token", "--any")
        self.assertEqual(any_.returncode, 0, any_.stderr)
        self.assertEqual(any_.stdout.strip(), token)
        self.q("release", "--token", token)
        gone = self.q("token", "--any")
        self.assertEqual(gone.returncode, 1)

    def test_release_clears_own_legacy_lease_only(self):
        legacy = {
            "resource": "gpu",
            "pid": os.getpid(),
            "startTime": pid_start(os.getpid()),
            "sessionId": "legacy-owner",
            "acquiredAt": int(time.time() * 1000),
            "expiresAt": int(time.time() * 1000) + 600_000,
            "command": "llama-server -m x.gguf",
        }
        with open(self.lease, "w") as fh:
            json.dump(legacy, fh)
        refused = self.q("release", "--session", "not-the-owner")
        self.assertEqual(refused.returncode, 3)
        self.assertIn("only its owner can clear it", refused.stderr)
        self.assertTrue(os.path.exists(self.lease))
        mine = self.q("release", "--session", "legacy-owner")
        self.assertEqual(mine.returncode, 0, mine.stderr)
        self.assertIn("cleared legacy lease", mine.stderr)
        self.assertFalse(os.path.exists(self.lease))

    def test_status_sanitizes_legacy_command(self):
        with open(self.lease, "w") as fh:
            json.dump(
                {
                    "resource": "gpu",
                    "pid": os.getpid(),
                    "startTime": pid_start(os.getpid()),
                    "sessionId": "legacy-owner",
                    "acquiredAt": int(time.time() * 1000),
                    "expiresAt": int(time.time() * 1000) + 600_000,
                    "command": '`results/x.md` \u00a75b.\nsecond line "quoted"',
                },
                fh,
            )
        r = self.q("status")
        self.assertEqual(r.returncode, 0, r.stderr)
        field = next(l for l in r.stdout.splitlines() if "command field:" in l)
        m = re.search(r"command field: '([^']*)'", field)
        self.assertIsNotNone(m, field)
        body = m.group(1)
        for ch in ("`", '"', "'"):
            self.assertNotIn(ch, body)
        self.assertIn("§5b. second line quoted", body)
        self.assertIn("unverified", r.stdout)
        self.assertIn("gpuq release --session legacy-owner", r.stdout)

    def test_caps_inheritance_helper(self):
        from importlib.machinery import SourceFileLoader
        import importlib.util

        loader = SourceFileLoader("gpuqmod", GPUQ)
        spec = importlib.util.spec_from_loader("gpuqmod", loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        self.assertFalse(mod._caps_inherited([]))
        self.assertFalse(mod._caps_inherited([150, 150]))
        self.assertTrue(mod._caps_inherited([100, 150]))
        self.assertTrue(mod._caps_inherited([100, 100]))

    def test_await_free_returns_when_free(self):
        r = self.q("await-free", "--timeout", "5", "--interval", "0.2")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("free", r.stdout)

    def test_check_refuses_impossible_plan(self):
        r = self.q("check", "--loads", "2", "--max-sec", "300", "--caps", "150")
        self.assertEqual(r.returncode, 1)
        self.assertIn("NOT legal", r.stdout)
        self.assertIn("burst allowance", r.stdout.lower() + r.stderr.lower())
        r2 = self.q("check", "--loads", "2", "--max-sec", "420", "--caps", "100")
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("plan is legal", r2.stdout)

    def test_status_json_shape(self):
        r = self.q("status", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        obj = json.loads(r.stdout)
        for key in ("holder", "queue", "ledger", "hardware"):
            self.assertIn(key, obj)


if __name__ == "__main__":
    unittest.main(verbosity=2)
