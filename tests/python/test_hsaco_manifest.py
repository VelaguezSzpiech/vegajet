#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU tests for tools/hsaco_manifest.py (VJ-217 .hsaco SHA-256 manifest).

Run from the repository root:
  python3 -m unittest discover -s tests/python -p 'test_hsaco_manifest*.py' -v
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, "tools", "hsaco_manifest.py")


def run(args, cwd=None):
    proc = subprocess.run([sys.executable, TOOL] + args, cwd=cwd or ROOT,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.returncode, proc.stdout, proc.stderr


class ManifestCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="vj-hsaco-")
        self.addCleanup(shutil.rmtree, self.root, True)
        self.files = {}
        for name, payload in (("vj_kfd_base.hsaco", b"\x7fELF base"), ("vj_kvq.hsaco", b"\x7fELF kvq")):
            path = os.path.join(self.root, name)
            with open(path, "wb") as f:
                f.write(payload)
            self.files[name] = payload

    def manifest(self):
        with open(os.path.join(self.root, "SHA256SUMS"), "r", encoding="utf-8") as f:
            return f.read()


class WriteTest(ManifestCase):
    def test_writes_sorted_three_field_lines(self):
        rc, out, err = run(["--root", self.root])
        self.assertEqual(rc, 0, err)
        lines = [ln for ln in self.manifest().splitlines() if ln]
        self.assertEqual([ln.split()[2] for ln in lines], sorted(self.files))
        for line in lines:
            digest, size, name = line.split()
            self.assertEqual(len(digest), 64)
            self.assertEqual(int(size), len(self.files[name]))
            self.assertEqual(digest, hashlib.sha256(self.files[name]).hexdigest())
            self.assertIn("2 entr", out)

    def test_sha256sum_format_is_coreutils_compatible(self):
        rc, _, err = run(["--root", self.root, "--format", "sha256sum", "--output",
                          os.path.join(self.root, "SUMS")])
        self.assertEqual(rc, 0, err)
        with open(os.path.join(self.root, "SUMS"), "r", encoding="utf-8") as f:
            for line in f:
                self.assertEqual(len(line.split()), 2)
        if shutil.which("sha256sum"):
            proc = subprocess.run(["sha256sum", "-c", "SUMS"], cwd=self.root,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_json_output_describes_the_manifest(self):
        rc, out, err = run(["--root", self.root, "--json"])
        self.assertEqual(rc, 0, err)
        doc = json.loads(out)
        self.assertEqual(doc["schema"], "vegajet-hsaco-manifest/1")
        self.assertEqual(doc["bytes"], sum(len(v) for v in self.files.values()))
        self.assertEqual(sorted(e["name"] for e in doc["entries"]), sorted(self.files))

    def test_refuses_an_empty_directory(self):
        empty = tempfile.mkdtemp(prefix="vj-hsaco-empty-")
        self.addCleanup(shutil.rmtree, empty, True)
        rc, _, err = run(["--root", empty])
        self.assertEqual(rc, 2)
        self.assertIn("E_EMPTY", err)

    def test_refuses_a_missing_directory(self):
        rc, _, err = run(["--root", os.path.join(self.root, "nope")])
        self.assertEqual(rc, 2)
        self.assertIn("E_ROOT", err)


class VerifyTest(ManifestCase):
    def setUp(self):
        super().setUp()
        rc, _, err = run(["--root", self.root])
        self.assertEqual(rc, 0, err)

    def test_clean_tree_verifies(self):
        rc, out, err = run(["--root", self.root, "--verify"])
        self.assertEqual(rc, 0, err)
        self.assertIn("2 code object(s) verified", out)

    def test_modified_file_fails(self):
        with open(os.path.join(self.root, "vj_kvq.hsaco"), "r+b") as f:
            f.write(b"\x7fELF kvQ")
        rc, _, err = run(["--root", self.root, "--verify"])
        self.assertEqual(rc, 1)
        self.assertIn("vj_kvq.hsaco", err)

    def test_size_change_fails(self):
        with open(os.path.join(self.root, "vj_kvq.hsaco"), "ab") as f:
            f.write(b"x")
        rc, _, err = run(["--root", self.root, "--verify"])
        self.assertEqual(rc, 1)
        self.assertIn("size", err)

    def test_missing_file_fails(self):
        os.unlink(os.path.join(self.root, "vj_kvq.hsaco"))
        rc, _, err = run(["--root", self.root, "--verify"])
        self.assertEqual(rc, 1)
        self.assertIn("missing", err)

    def test_strict_extra_rejects_an_unlisted_code_object(self):
        with open(os.path.join(self.root, "vj_extra.hsaco"), "wb") as f:
            f.write(b"\x7fELF extra")
        rc, _, err = run(["--root", self.root, "--verify"])
        self.assertEqual(rc, 0, err)
        rc, _, err = run(["--root", self.root, "--verify", "--strict-extra"])
        self.assertEqual(rc, 1)
        self.assertIn("not listed", err)

    def test_missing_manifest_fails_closed(self):
        os.unlink(os.path.join(self.root, "SHA256SUMS"))
        rc, _, err = run(["--root", self.root, "--verify"])
        self.assertEqual(rc, 1)
        self.assertIn("E_MANIFEST", err)

    def test_rejects_unsafe_paths(self):
        path = os.path.join(self.root, "SHA256SUMS")
        with open(path, "w", encoding="utf-8") as f:
            f.write("%s 12 ../escape.hsaco\n" % ("0" * 64))
        rc, _, err = run(["--root", self.root, "--verify"])
        self.assertEqual(rc, 1)
        self.assertIn("unsafe path", err)

    def test_rejects_duplicate_entries_and_bad_hex(self):
        path = os.path.join(self.root, "SHA256SUMS")
        good = hashlib.sha256(self.files["vj_kvq.hsaco"]).hexdigest()
        size = len(self.files["vj_kvq.hsaco"])
        with open(path, "w", encoding="utf-8") as f:
            f.write("%s %d vj_kvq.hsaco\n%s %d vj_kvq.hsaco\n" % (good, size, good, size))
        rc, _, err = run(["--root", self.root, "--verify"])
        self.assertEqual(rc, 1)
        self.assertIn("duplicate", err)
        with open(path, "w", encoding="utf-8") as f:
            f.write("%s %d vj_kvq.hsaco\n" % ("z" * 64, size))
        rc, _, err = run(["--root", self.root, "--verify"])
        self.assertEqual(rc, 1)
        self.assertIn("invalid SHA-256", err)


if __name__ == "__main__":
    unittest.main()
