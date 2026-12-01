#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU tests for tools/vegajet_models.py (VJ-218): signed-catalog downloads.

A local HTTP server serves a small fake model file with HTTP Range support, so
the resume path is exercised for real without any model download or network
access. Every test runs with HOME/XDG_* pointed at a temporary directory.

Run from the repository root:
  python3 -m unittest discover -s tests/python -p 'test_vegajet_models*.py' -v
"""
import hashlib
import http.server
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TOOLS = ROOT / "tools"
MODELS = TOOLS / "vegajet_models.py"


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, str(TOOLS / filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SIGN = load_module("catalog_sign_test", "catalog_sign.py")
DATA = b"VegaJet fake model payload, not a real model. " * 4
SHA = hashlib.sha256(DATA).hexdigest()


class Handler(http.server.BaseHTTPRequestHandler):
    payload = b""
    seen_ranges = None

    def do_GET(self):
        if self.path not in ("/model.GGUF", "/small.GGUF"):
            self.send_error(404)
            return
        rng = self.headers.get("Range")
        start, code = 0, 200
        if rng:
            m = re.match(r"bytes=(\d+)-", rng)
            if m:
                start, code = int(m.group(1)), 206
                self.seen_ranges.append(start)
        body = self.payload[start:]
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        if code == 206:
            self.send_header("Content-Range", "bytes %d-%d/%d"
                             % (start, len(self.payload) - 1, len(self.payload)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence the test log
        pass


class ModelsCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="vj-models-"))
        self.addCleanup(shutil.rmtree, str(self.tmp), True)
        self.home = self.tmp / "home"
        self.config = self.tmp / "config"
        self.data = self.tmp / "data"
        for d in (self.home, self.config, self.data):
            d.mkdir(parents=True)
        self.dest = self.tmp / "models"
        self.seed = bytes.fromhex("42" * 32)
        self.key_id = "test-key-1"
        self.keys = self.tmp / "keys.json"
        self.keys.write_text(json.dumps({
            "schema": SIGN.KEYRING_SCHEMA,
            "keys": [SIGN.keyring_entry(self.seed, self.key_id)],
        }), encoding="utf-8")
        Handler.seen_ranges = []
        Handler.payload = DATA
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_address[1]
        self.url = "http://127.0.0.1:%d/model.GGUF" % self.port

    # ---- fixtures -------------------------------------------------------------------------------
    def catalog_doc(self, url, sha=SHA, size=len(DATA), model_id="tiny-model"):
        return {
            "schema": "vegajet-catalog/1",
            "generated_at": "2026-12-01T00:00:00Z",
            "models": [{
                "id": model_id,
                "display_name": "Tiny Test Model",
                "family": "test",
                "license": "apache-2.0",
                "gguf": [{"quant": "Q4", "bytes": size, "url": url, "sha256": sha}],
            }],
        }

    def write_catalog(self, doc, signed=True, name="catalog.json", tamper=False):
        path = self.tmp / name
        body = json.dumps(doc)
        path.write_text(body, encoding="utf-8")
        if signed:
            envelope = SIGN.sign_catalog(doc, self.seed, self.key_id)
            (self.tmp / (name + ".sig")).write_text(json.dumps(envelope), encoding="utf-8")
        if tamper:
            changed = json.loads(body)
            changed["models"][0]["display_name"] = "tampered after signing"
            path.write_text(json.dumps(changed), encoding="utf-8")
        return path

    def run_models(self, *args):
        env = dict(os.environ)
        env.update({"HOME": str(self.home), "XDG_CONFIG_HOME": str(self.config),
                    "XDG_DATA_HOME": str(self.data)})
        proc = subprocess.run([sys.executable, str(MODELS)] + list(args), cwd=str(ROOT), env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return proc.returncode, proc.stdout, proc.stderr

    def common(self, catalog):
        return ["--catalog", str(catalog), "--keys", str(self.keys)]

    # ---- tests ----------------------------------------------------------------------------------
    def test_unsigned_catalog_is_refused(self):
        catalog = self.write_catalog(self.catalog_doc(self.url), signed=False)
        rc, _, err = self.run_models("list", *self.common(catalog))
        self.assertEqual(rc, 3)
        self.assertIn("VJ-E0039", err)

    def test_signed_catalog_lists_models(self):
        catalog = self.write_catalog(self.catalog_doc(self.url))
        rc, out, err = self.run_models("list", *self.common(catalog))
        self.assertEqual(rc, 0, err)
        self.assertIn("tiny-model", out)
        self.assertIn("Q4", out)
        self.assertIn("Ed25519", out)

    def test_tampered_catalog_is_refused(self):
        catalog = self.write_catalog(self.catalog_doc(self.url), tamper=True)
        rc, _, err = self.run_models("list", *self.common(catalog))
        self.assertEqual(rc, 3)
        self.assertIn("VJ-E0041", err)

    def test_unknown_model_key(self):
        catalog = self.write_catalog(self.catalog_doc(self.url))
        rc, _, err = self.run_models("pull", "no-such-model", "--dest", str(self.dest),
                                     *self.common(catalog))
        self.assertEqual(rc, 2)
        self.assertIn("VJ-E0045", err)

    def test_pull_dry_run_writes_nothing(self):
        catalog = self.write_catalog(self.catalog_doc(self.url))
        rc, out, err = self.run_models("pull", "tiny-model", "--dest", str(self.dest),
                                       *self.common(catalog))
        self.assertEqual(rc, 0, err)
        self.assertIn("would download", out)
        self.assertFalse(self.dest.exists())
        self.assertFalse((self.dest / "model.GGUF").exists())

    def test_pull_downloads_verifies_and_renames(self):
        catalog = self.write_catalog(self.catalog_doc(self.url))
        rc, out, err = self.run_models("pull", "tiny-model", "--dest", str(self.dest), "--yes",
                                       *self.common(catalog))
        self.assertEqual(rc, 0, err)
        final = self.dest / "model.GGUF"
        self.assertEqual(final.read_bytes(), DATA)
        self.assertFalse((self.dest / "model.GGUF.part").exists())
        self.assertIn("verified", out)
        self.assertIn(SHA, out)

    def test_pull_resumes_from_a_part_file_with_range(self):
        catalog = self.write_catalog(self.catalog_doc(self.url))
        self.dest.mkdir()
        part = self.dest / "model.GGUF.part"
        part.write_bytes(DATA[:5])
        rc, out, err = self.run_models("pull", "tiny-model", "--dest", str(self.dest), "--yes",
                                       *self.common(catalog))
        self.assertEqual(rc, 0, err)
        self.assertEqual(Handler.seen_ranges, [5])
        self.assertEqual((self.dest / "model.GGUF").read_bytes(), DATA)
        self.assertFalse(part.exists())

    def test_sha_mismatch_removes_the_part_file(self):
        bad = "0" * 64
        catalog = self.write_catalog(self.catalog_doc(self.url, sha=bad))
        rc, _, err = self.run_models("pull", "tiny-model", "--dest", str(self.dest), "--yes",
                                     *self.common(catalog))
        self.assertEqual(rc, 3)
        self.assertIn("VJ-E0043", err)
        self.assertFalse((self.dest / "model.GGUF").exists())
        self.assertFalse((self.dest / "model.GGUF.part").exists())

    def test_verify_accepts_the_catalog_file_and_rejects_tampering(self):
        catalog = self.write_catalog(self.catalog_doc(self.url))
        self.dest.mkdir()
        model = self.dest / "model.GGUF"
        model.write_bytes(DATA)
        rc, out, err = self.run_models("verify", str(model), "--key", "tiny-model",
                                       *self.common(catalog))
        self.assertEqual(rc, 0, err)
        self.assertIn("OK", out)
        model.write_bytes(DATA + b"x")
        rc, _, err = self.run_models("verify", str(model), "--key", "tiny-model",
                                     *self.common(catalog))
        self.assertEqual(rc, 3)
        self.assertIn("VJ-E0043", err)

    def test_plain_http_is_refused_off_loopback(self):
        catalog = self.write_catalog(self.catalog_doc("http://example.invalid/model.GGUF"))
        rc, _, err = self.run_models("pull", "tiny-model", "--dest", str(self.dest),
                                     *self.common(catalog))
        self.assertEqual(rc, 2)
        self.assertIn("VJ-E0037", err)
        self.assertFalse(self.dest.exists())

    def test_disk_space_check_refuses_before_downloading(self):
        models = load_module("vegajet_models_test", "vegajet_models.py")
        catalog = self.write_catalog(self.catalog_doc(self.url))
        plan = models.plan_pull("tiny-model", None, str(self.dest), str(catalog), None,
                                str(self.keys))
        original = models.shutil.disk_usage
        models.shutil.disk_usage = lambda _path: types.SimpleNamespace(free=0)
        try:
            with self.assertRaises(models.ModelsError) as ctx:
                models.execute_pull(plan)
        finally:
            models.shutil.disk_usage = original
        self.assertEqual(ctx.exception.code, "VJ-E0042")
        self.assertFalse((self.dest / "model.GGUF").exists())

    def test_json_plan_has_the_schema(self):
        catalog = self.write_catalog(self.catalog_doc(self.url))
        rc, out, err = self.run_models("pull", "tiny-model", "--dest", str(self.dest), "--json",
                                       *self.common(catalog))
        self.assertEqual(rc, 0, err)
        doc = json.loads(out)
        self.assertEqual(doc["schema"], "vegajet-models/1")
        self.assertTrue(doc["dry_run"])
        self.assertEqual(doc["sha256"], SHA)
        self.assertEqual(doc["model"], "tiny-model")

    def test_rm_dry_run_is_default_and_prints_files_and_bytes(self):
        self.dest.mkdir()
        model_file = self.dest / "tiny-model.GGUF"
        sha_file = self.dest / "tiny-model.GGUF.sha256"
        part_file = self.dest / "tiny-model.GGUF.part"
        model_file.write_bytes(DATA)
        sha_file.write_text(SHA + "  tiny-model.GGUF\n", encoding="utf-8")
        part_file.write_bytes(DATA[:12])

        rc, out, err = self.run_models("rm", "tiny-model", "--dir", str(self.dest))
        self.assertEqual(rc, 0, err)
        self.assertIn("would remove", out)
        self.assertIn(str(model_file), out)
        self.assertIn(str(sha_file), out)
        self.assertIn(str(part_file), out)
        self.assertIn(str(len(DATA)), out)
        self.assertTrue(model_file.exists())
        self.assertTrue(sha_file.exists())
        self.assertTrue(part_file.exists())

        rc, out, err = self.run_models("rm", "tiny-model", "--dir", str(self.dest), "--yes", "--dry-run", "--json")
        self.assertEqual(rc, 0, err)
        doc = json.loads(out)
        self.assertEqual(doc["schema"], "vegajet-models/1")
        self.assertEqual(doc["action"], "rm")
        self.assertTrue(doc["dry_run"])
        self.assertEqual(doc["removed"], [])
        self.assertEqual(len(doc["files"]), 3)
        self.assertEqual(doc["total_bytes"], len(DATA) + sha_file.stat().st_size + 12)
        self.assertTrue(model_file.exists())

    def test_rm_yes_removes_model_and_companions_only(self):
        self.dest.mkdir()
        model_file = self.dest / "tiny-model.GGUF"
        sha_file = self.dest / "tiny-model.GGUF.sha256"
        part_file = self.dest / "tiny-model.GGUF.part"
        other_file = self.dest / "tiny-model-other.GGUF"
        model_file.write_bytes(DATA)
        sha_file.write_text(SHA + "\n", encoding="utf-8")
        part_file.write_bytes(b"partial")
        other_file.write_bytes(b"keep-me")

        rc, out, err = self.run_models("rm", "tiny-model", "--dir", str(self.dest), "--yes", "--json")
        self.assertEqual(rc, 0, err)
        doc = json.loads(out)
        self.assertEqual(doc["schema"], "vegajet-models/1")
        self.assertEqual(doc["action"], "rm")
        self.assertFalse(doc["dry_run"])
        self.assertEqual(sorted(doc["removed"]), sorted([str(model_file), str(sha_file), str(part_file)]))
        self.assertFalse(model_file.exists())
        self.assertFalse(sha_file.exists())
        self.assertFalse(part_file.exists())
        self.assertTrue(other_file.exists())

    def test_rm_catalog_id_removes_pulled_model(self):
        catalog = self.write_catalog(self.catalog_doc(self.url))
        rc, _, err = self.run_models("pull", "tiny-model", "--dest", str(self.dest), "--yes",
                                     *self.common(catalog))
        self.assertEqual(rc, 0, err)
        pulled = self.dest / "model.GGUF"
        (self.dest / "model.GGUF.sha256").write_text(SHA + "\n", encoding="utf-8")
        self.assertTrue(pulled.exists())

        rc, out, err = self.run_models("rm", "tiny-model", "--dir", str(self.dest), "--yes",
                                       *self.common(catalog))
        self.assertEqual(rc, 0, err)
        self.assertIn("removed", out)
        self.assertFalse(pulled.exists())
        self.assertFalse((self.dest / "model.GGUF.sha256").exists())

    def test_rm_missing_model_errors(self):
        self.dest.mkdir()
        rc, _, err = self.run_models("rm", "missing-model", "--dir", str(self.dest), "--yes")
        self.assertNotEqual(rc, 0)
        self.assertIn("E_NOT_FOUND", err)

        rc, _, err = self.run_models("rm", "missing-model", "--dir", str(self.tmp / "no-such-dir"))
        self.assertNotEqual(rc, 0)
        self.assertIn("E_NOT_FOUND", err)

    def test_rm_rejects_path_traversal_and_escaping_symlinks(self):
        self.dest.mkdir()
        outside = self.tmp / "outside.GGUF"
        outside.write_bytes(b"do-not-delete")

        for bad in ("..", "../outside.GGUF", "sub/model", str(outside), "foo\\bar"):
            rc, _, err = self.run_models("rm", bad, "--dir", str(self.dest), "--yes")
            self.assertNotEqual(rc, 0, f"expected failure for {bad!r}")
            self.assertIn("path traversal", err)
            self.assertTrue(outside.exists())

        escaped = self.dest / "escaped-model.GGUF"
        escaped.symlink_to(outside)
        rc, _, err = self.run_models("rm", "escaped-model", "--dir", str(self.dest), "--yes")
        self.assertNotEqual(rc, 0)
        self.assertIn("symlink escaping", err)
        self.assertTrue(escaped.is_symlink())
        self.assertTrue(outside.exists())

        dangling_outside = self.tmp / "missing-outside.GGUF"
        dangling_link = self.dest / "dangling-model.GGUF.part"
        dangling_link.symlink_to(dangling_outside)
        rc, _, err = self.run_models("rm", "dangling-model", "--dir", str(self.dest), "--yes")
        self.assertNotEqual(rc, 0)
        self.assertIn("symlink escaping", err)
        self.assertTrue(dangling_link.is_symlink())


if __name__ == "__main__":
    unittest.main(verbosity=2)
