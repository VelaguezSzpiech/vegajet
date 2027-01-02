#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic exports only. No account data, provider settings, rig, or real disks are used."""

import contextlib
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
if sys.platform == "linux":
    import vj_trace_vault as v


def call(config, *args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = v.main(["--config", str(config), *args])
    return code, out.getvalue(), err.getvalue()


def worker(job):
    return call(job[0], "finish", "--lane", "nano", "--id", job[1])


@unittest.skipUnless(sys.platform == "linux", "The private vault targets Linux filesystems")
class Vault(unittest.TestCase):
    def setUp(self):
        # The production CLI has no fake-device switch. Only the live block-device identity
        # probe is replaced for positive fixtures; all directory, file, lock, sync, SHA,
        # capacity, receipt, restore, CLI and Git-path checks run on the real test FS.
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.box = self.root / v.OUTBOX
        self.primary = self.root / "volume-a"
        self.backup = self.root / "volume-b"
        self.dest = self.root / v.RESTORE
        self.conf = self.root / "settings" / "vegajet-traces.local.json"
        for p in (self.box, self.primary, self.backup, self.dest, self.conf.parent):
            p.mkdir(mode=0o700)
        self.c = {
            "version": 1, "outbox": str(self.box), "lanes": ["nano", "qwen", "hy"],
            "primary": {"mount": str(self.primary), "uuid": str(uuid.uuid4())},
            "backup": {"mount": str(self.backup), "uuid": str(uuid.uuid4())}, "reserve_mib": 1,
        }
        self.save()
        self.probe = mock.patch.object(v, "live_volume", autospec=True)
        self.probe.start()
        self.addCleanup(self.probe.stop)

    def save(self):
        self.conf.write_text(json.dumps(self.c), encoding="utf-8")
        self.conf.chmod(0o600)

    def ok(self, *args):
        rc, out, err = call(self.conf, *args)
        self.assertEqual((rc, err), (0, ""))
        return json.loads(out)

    def refuse(self, *args):
        rc, out, err = call(self.conf, *args)
        self.assertEqual((rc, out), (1, ""))
        return err

    def stage(self, data=b"synthetic exported bytes\n", lane="nano", run=None):
        run = run or uuid.uuid4().hex
        path = self.box / lane / (run + ".ready")
        path.write_bytes(data)
        path.chmod(0o600)
        return run, path

    def object(self, volume, data):
        return volume / v.VAULT / "objects" / hashlib.sha256(data).hexdigest()

    def test_preflight_then_init_is_idempotent(self):
        self.ok("preflight")
        self.assertEqual(list(self.box.iterdir()), [])
        self.assertEqual(list(self.primary.iterdir()), [])
        self.assertEqual(list(self.backup.iterdir()), [])
        self.ok("init")
        self.ok("init")
        self.assertEqual(self.ok("plan"), {"ready": 0})

    def test_real_cli_refuses_ordinary_directory_instead_of_missing_drive(self):
        cli = Path(v.__file__)
        result = subprocess.run([sys.executable, "-B", str(cli), "--config", str(self.conf), "init"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("no fallback", result.stderr)
        self.assertNotIn(str(self.root), result.stderr)
        self.assertEqual(list(self.box.iterdir()), [])
        self.assertEqual(list(self.backup.iterdir()), [])
        self.assertEqual(list(self.primary.iterdir()), [])

    def test_same_id_and_overlapping_mount_fail_before_writes(self):
        self.c["backup"]["uuid"] = self.c["primary"]["uuid"]
        self.save()
        self.assertIn("different filesystems", self.refuse("init"))
        self.c["backup"]["uuid"] = str(uuid.uuid4())
        self.c["backup"]["mount"] = str(self.primary / "nested")
        self.save()
        self.assertIn("disjoint", self.refuse("init"))
        self.assertFalse(any(self.primary.iterdir()))

    def test_mount_identity_probe_rejects_mismatched_device(self):
        # Exercise the production probe itself without a block device or mount operations.
        fd = os.open(self.primary, os.O_DIRECTORY)
        self.addCleanup(os.close, fd)
        with mock.patch.object(v, "mounts", return_value=iter([])):
            with self.assertRaises(v.Refused):
                original_live_volume(self.c["primary"], fd)
        dev = os.fstat(fd).st_dev
        row = (self.primary, "/", "ext4", f"{os.major(dev)}:{os.minor(dev)}")
        real_stat = os.stat

        def fake_stat(path, *a, **k):
            if path == "/":
                return mock.Mock(st_dev=dev + 1)
            if str(path).startswith("/dev/disk/by-uuid/"):
                return mock.Mock(st_mode=stat.S_IFBLK, st_rdev=dev + 3)
            return real_stat(path, *a, **k)

        with mock.patch.object(v, "mounts", return_value=iter([row])), mock.patch.object(v.os, "stat", fake_stat):
            with self.assertRaisesRegex(v.Refused, "Wrong filesystem UUID"):
                original_live_volume(self.c["primary"], fd)

    def test_dedup_independent_receipts_and_no_public_output(self):
        self.ok("init")
        data = b"synthetic-sentinel-only-in-the-blob"
        a, pa = self.stage(data)
        b, pb = self.stage(data, "hy")
        self.assertEqual(self.ok("plan")["ready"], 2)
        self.assertEqual(self.ok("archive")["new_primary_receipts"], 2)
        self.assertEqual(self.ok("archive")["new_primary_receipts"], 0)
        self.assertEqual(self.ok("backup")["new_backup_receipts"], 2)
        self.assertEqual(self.ok("backup")["new_backup_receipts"], 0)
        for vol in (self.primary, self.backup):
            store = vol / v.VAULT
            self.assertEqual(len(list((store / "objects").iterdir())), 1)
            for record in (store / "receipts").iterdir():
                self.assertEqual(set(json.loads(record.read_text())), {"v", "sha256", "bytes"})
                self.assertNotIn(data, record.read_bytes())
                self.assertNotIn(str(self.root), record.read_text())
                self.assertEqual(stat.S_IMODE(record.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE((store / "objects").stat().st_mode), 0o700)
        self.assertEqual(pa.read_bytes(), pb.read_bytes())
        rc, out, err = call(self.conf, "verify", "--volume", "backup")
        self.assertEqual(rc, 0)
        for needle in (a, b, data.decode(), str(self.root), hashlib.sha256(data).hexdigest()):
            self.assertNotIn(needle, out + err)

    def test_restore_with_primary_and_spool_offline_no_overwrite(self):
        self.ok("init")
        a, _ = self.stage()
        self.ok("archive")
        self.ok("backup")
        self.primary.rename(self.root / "offline-a")
        self.box.rename(self.root / "offline-outbox")
        self.assertEqual(self.ok("verify", "--volume", "backup")["verified_receipts"], 1)
        args = ["restore", "--volume", "backup", "--lane", "nano", "--id", a, "--to", str(self.dest)]
        self.ok(*args)
        output = self.dest / ("nano." + a + ".restored")
        self.assertEqual(output.read_bytes(), b"synthetic exported bytes\n")
        output.write_bytes(b"keep existing output")
        self.refuse(*args)
        self.assertEqual(output.read_bytes(), b"keep existing output")

    def test_tampered_backup_never_restores_or_overwrites(self):
        self.ok("init")
        a, p = self.stage(b"synthetic original")
        self.ok("archive")
        self.ok("backup")
        blob = self.object(self.backup, p.read_bytes())
        blob.write_bytes(b"invalid")
        self.refuse("restore", "--volume", "backup", "--lane", "nano", "--id", a, "--to", str(self.dest))
        self.assertEqual(list(self.dest.iterdir()), [])
        self.refuse("verify", "--volume", "backup")
        self.refuse("backup")
        self.assertEqual(blob.read_bytes(), b"invalid")
        self.assertEqual(p.read_bytes(), b"synthetic original")

    def test_reused_id_or_corrupt_receipt_preserves_first_version(self):
        self.ok("init")
        run, path = self.stage(b"first")
        self.ok("archive")
        path.write_bytes(b"second")
        self.refuse("archive")
        self.assertFalse(self.object(self.primary, b"second").exists())
        self.assertEqual(self.object(self.primary, b"first").read_bytes(), b"first")
        record = self.primary / v.VAULT / "receipts" / ("nano." + run + ".json")
        record.write_text('{"bad":"synthetic"}')
        self.refuse("backup")
        self.assertFalse(any((self.backup / v.VAULT / "receipts").iterdir()))

    def test_ignores_nested_and_incomplete_exports_no_directory_discovery(self):
        self.ok("init")
        (self.box / "nano" / "active.part").write_bytes(b"not complete")
        nested = self.box / "nano" / "nested"
        nested.mkdir()
        (nested / (uuid.uuid4().hex + ".ready")).write_bytes(b"not declared")
        self.assertEqual(self.ok("plan")["ready"], 0)
        run, _ = self.stage()
        self.ok("archive", "--lane", "nano", "--id", run)
        self.refuse("archive", "--lane", "unknown", "--id", run)
        self.refuse("archive", "--lane", "../nano", "--id", run)
        self.refuse("archive", "--lane", "nano", "--id", "../not-a-run")

    def test_refuses_symlink_hardlink_fifo_and_loose_modes(self):
        self.ok("init")
        run, source = self.stage()
        source.rename(self.root / "synthetic-export")
        target = self.root / "synthetic-export"
        source.symlink_to(target)
        self.refuse("archive")
        source.unlink()
        os.link(target, source)
        self.refuse("archive")
        source.unlink()
        os.mkfifo(source, 0o600)
        self.refuse("archive")
        source.unlink()
        target.rename(source)
        source.chmod(0o644)
        self.refuse("archive")
        source.chmod(0o600)
        self.ok("archive")
        self.conf.chmod(0o644)
        self.refuse("backup")

    def test_refuses_repository_hidden_source_and_symlinked_destination(self):
        (self.primary / ".git").mkdir()
        self.refuse("init")
        (self.primary / ".git").rmdir()
        hidden = self.root / ".harness" / v.OUTBOX
        self.c["outbox"] = str(hidden)
        self.save()
        self.refuse("init")
        self.c["outbox"] = str(self.box)
        link = self.root / "linked-volume"
        link.symlink_to(self.backup, target_is_directory=True)
        self.c["backup"]["mount"] = str(link)
        self.save()
        self.refuse("init")
        self.assertFalse(any(self.primary.iterdir()))

    def test_refuses_wrong_enrollment_and_nonempty_staging(self):
        stray = self.box / "unrelated"
        stray.write_text("synthetic keep")
        self.refuse("init")
        self.assertEqual(stray.read_text(), "synthetic keep")
        stray.unlink()
        self.ok("init")
        (self.primary / v.VAULT / v.MARK).write_bytes(b"wrong identity\n")
        self.refuse("archive")

    def test_disk_reserve_refuses_new_work_without_pruning(self):
        self.ok("init")
        _, p = self.stage()
        self.c["reserve_mib"] = 10**18
        self.save()
        self.assertIn("reserve", self.refuse("archive"))
        self.assertTrue(p.exists())
        self.assertFalse(any((self.primary / v.VAULT / "objects").iterdir()))

    def test_interruption_unpublished_bytes_and_orphan_then_retry(self):
        self.ok("init")
        run, p = self.stage(b"recoverable synthetic")
        real_link = os.link

        def fail_object(src, dst, **kw):
            if v.DIGEST.fullmatch(str(dst)):
                raise OSError(5, "injected synthetic interruption")
            return real_link(src, dst, **kw)

        with mock.patch.object(os, "link", fail_object):
            self.refuse("archive")
        self.assertFalse(any((self.primary / v.VAULT / "objects").iterdir()))

        def fail_receipt(src, dst, **kw):
            if str(dst).endswith(".json"):
                raise OSError(5, "injected synthetic interruption")
            return real_link(src, dst, **kw)

        with mock.patch.object(os, "link", fail_receipt):
            self.refuse("archive")
        self.assertEqual(self.ok("verify", "--volume", "primary")["unreferenced_objects"], 1)
        self.ok("archive", "--lane", "nano", "--id", run)
        self.assertTrue(p.exists())
        self.assertEqual(self.ok("verify", "--volume", "primary")["unreferenced_objects"], 0)
        self.ok("backup")

    def test_backup_only_receipt_flag_and_no_deletion(self):
        self.ok("init")
        run, _ = self.stage()
        self.ok("archive")
        self.ok("backup")
        (self.primary / v.VAULT / "receipts" / ("nano." + run + ".json")).unlink()
        self.assertEqual(self.ok("backup")["backup_only_receipts"], 1)
        self.assertEqual(self.ok("verify", "--volume", "backup")["verified_receipts"], 1)

    def test_wrong_restore_target_and_private_diagnostics(self):
        self.ok("init")
        run, _ = self.stage()
        self.ok("archive")
        target = self.root / "missing-private-label" / v.RESTORE
        err = self.refuse("restore", "--volume", "primary", "--lane", "nano", "--id", run, "--to", str(target))
        self.assertNotIn("missing-private-label", err)
        self.assertNotIn(run, err)
        nested = self.primary / v.RESTORE
        nested.mkdir(mode=0o700)
        self.refuse("restore", "--volume", "primary", "--lane", "nano", "--id", run, "--to", str(nested))

    def test_finish_hook_checks_two_copies_and_retries_backup_offline(self):
        self.ok("init")
        run, path = self.stage()
        self.backup.rename(self.root / "offline-b")
        msg = self.refuse("finish", "--lane", "nano", "--id", run)
        self.assertIn("Primary verified; backup NOT verified", msg)
        self.assertTrue(self.object(self.primary, path.read_bytes()).is_file())
        self.assertTrue(path.is_file())
        (self.root / "offline-b").rename(self.backup)
        self.assertEqual(self.ok("finish", "--lane", "nano", "--id", run),
                         {"primary_receipt_verified": True, "backup_receipt_verified": True})
        self.assertEqual(self.ok("verify", "--volume", "backup")["verified_receipts"], 1)

    def test_thirty_concurrent_clients_three_shared_payloads(self):
        self.ok("init")
        jobs = [(str(self.conf), self.stage(f"synthetic {i % 3}".encode())[0]) for i in range(30)]
        with multiprocessing.get_context("fork").Pool(16) as pool:
            result = pool.map(worker, jobs)
        self.assertEqual([x[0] for x in result], [0] * 30)
        self.assertTrue(all(json.loads(x[1])["backup_receipt_verified"] for x in result))
        self.assertEqual(self.ok("backup")["primary_receipts_checked"], 30)
        self.assertEqual(self.ok("verify", "--volume", "backup"),
                         {"verified_receipts": 30, "verified_objects": 3, "unreferenced_objects": 0})


original_live_volume = v.live_volume if sys.platform == "linux" else None
if __name__ == "__main__":
    unittest.main()
