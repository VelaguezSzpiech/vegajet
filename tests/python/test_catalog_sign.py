#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU tests for the signed model catalog (VJ-214).

Covers tools/catalog_sign.py (RFC 8032 vectors, canonical form, rotation),
the `vegajet fit` verification hook, and both publishing jobs with the HTTP
layer mocked -- no network.

Run from the repository root:
  python3 -m unittest discover -s tests/python -p 'test_catalog_sign*.py' -v
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOLS = os.path.join(ROOT, "tools")
CATALOG_DIR = os.path.join(ROOT, "catalog")
SIGN_TOOL = os.path.join(TOOLS, "catalog_sign.py")
FIT_TOOL = os.path.join(TOOLS, "vegajet_fit.py")
DISCOVER_TOOL = os.path.join(CATALOG_DIR, "tools", "discover.py")
SCORES_TOOL = os.path.join(CATALOG_DIR, "tools", "scores.py")
PINNED = os.path.join(CATALOG_DIR, "keys", "pinned.json")
SCHEMA = os.path.join(CATALOG_DIR, "schema.json")
WORKFLOW = os.path.join(ROOT, ".github", "workflows", "catalog.yml")
FIT_CATALOG = os.path.join(ROOT, "tests", "fixtures", "fit", "catalog.sample.json")
EXAMPLE_CATALOG = os.path.join(ROOT, "docs", "specs", "catalog.example.json")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sign = _load("catalog_sign_under_test", SIGN_TOOL)
discover = _load("catalog_discover_under_test", DISCOVER_TOOL)
scores = _load("catalog_scores_under_test", SCORES_TOOL)


def run_tool(path, args, stdin=None):
    proc = subprocess.run([sys.executable, path] + args, cwd=ROOT, input=stdin,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def run_main(module, argv):
    """Call a tool's main() in-process and capture its output."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = module.main(argv)
    return rc, out.getvalue(), err.getvalue()


def write_key(path, key_id, seed):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"schema": sign.KEY_SCHEMA, "alg": "ed25519", "key_id": key_id,
                   "seed": seed.hex()}, handle)


def write_keyring(path, entries):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"schema": sign.KEYRING_SCHEMA,
                   "keys": [sign.keyring_entry(seed, key_id) for key_id, seed in entries]},
                  handle)


# RFC 8032 section 7.1, tests 1-3 (TEST 1-3).
RFC8032 = [
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
    ("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
     "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82",
     "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"),
]


class Rfc8032VectorTest(unittest.TestCase):
    def test_public_key_from_seed(self):
        for secret, public, _, _ in RFC8032:
            self.assertEqual(sign.public_key_from_seed(bytes.fromhex(secret)).hex(), public)

    def test_signature_matches_vector(self):
        for secret, public, message, expected in RFC8032:
            got = sign.sign(bytes.fromhex(message), bytes.fromhex(secret))
            self.assertEqual(got.hex(), expected)
            self.assertTrue(sign.verify(bytes.fromhex(message), bytes.fromhex(expected),
                                        bytes.fromhex(public)))

    def test_modified_message_or_signature_is_rejected(self):
        secret, public, message, signature = RFC8032[1]
        sig = bytes.fromhex(signature)
        pub = bytes.fromhex(public)
        self.assertFalse(sign.verify(b"\x73", sig, pub))
        self.assertFalse(sign.verify(bytes.fromhex(message), bytes([sig[0] ^ 1]) + sig[1:], pub))
        self.assertFalse(sign.verify(bytes.fromhex(message), sig, bytes([pub[0] ^ 1]) + pub[1:]))
        # S >= L is a non-canonical scalar and must be refused, not reduced.
        order = sign._L
        malleable = sig[:32] + int.to_bytes(int.from_bytes(sig[32:], "little") + order, 32, "little")
        self.assertFalse(sign.verify(bytes.fromhex(message), malleable, pub))

    def test_wrong_lengths_are_rejected(self):
        self.assertFalse(sign.verify(b"x", b"\x00" * 63, b"\x00" * 32))
        self.assertFalse(sign.verify(b"x", b"\x00" * 64, b"\x00" * 31))


class CanonicalFormTest(unittest.TestCase):
    def test_key_order_and_whitespace_do_not_matter(self):
        one = {"b": 1, "a": {"y": [1, 2], "x": "v"}}
        two = json.loads('{\n  "a": {"x": "v", "y": [1, 2]},\n  "b": 1\n}')
        self.assertEqual(sign.canonical_json_bytes(one), sign.canonical_json_bytes(two))
        dumped = json.loads(json.dumps(one, indent=4))
        self.assertEqual(sign.canonical_json_bytes(one), sign.canonical_json_bytes(dumped))
        self.assertEqual(sign.canonical_json_bytes(one), b'{"a":{"x":"v","y":[1,2]},"b":1}')

    def test_utf8_is_not_escaped(self):
        body = sign.canonical_json_bytes({"name": "Gr\u00f6\u00dfe"})
        self.assertIn("\u00f6".encode("utf-8"), body)
        self.assertNotIn(b"\\u", body)

    def test_unsigned_values_are_rejected(self):
        with self.assertRaises(sign.SignError) as ctx:
            sign.canonical_json_bytes({"x": float("nan")})
        self.assertEqual(ctx.exception.code, "VJ-E0037")

    def test_digest_is_stable_across_reformatting(self):
        with open(FIT_CATALOG, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        self.assertEqual(sign.catalog_digest(doc),
                         hashlib.sha256(sign.canonical_json_bytes(doc)).hexdigest())


class DetachedSignatureTest(unittest.TestCase):
    KEY_ID = "vj-catalog-test-01"
    OTHER_ID = "vj-catalog-test-02"

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.seed = bytes(range(32))
        self.other_seed = bytes(range(32, 64))
        with open(FIT_CATALOG, "r", encoding="utf-8") as handle:
            self.doc = json.load(handle)
        self.ring = {self.KEY_ID: {"public_key": sign.public_key_from_seed(self.seed),
                                   "placeholder": False},
                     self.OTHER_ID: {"public_key": sign.public_key_from_seed(self.other_seed),
                                     "placeholder": False}}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_roundtrip_names_the_key_id(self):
        envelope = sign.sign_catalog(self.doc, self.seed, self.KEY_ID)
        self.assertEqual(envelope["schema"], sign.SIG_SCHEMA)
        self.assertEqual(envelope["alg"], "ed25519")
        self.assertEqual(len(envelope["signature"]), 128)
        info = sign.verify_catalog(self.doc, envelope, self.ring)
        self.assertTrue(info["verified"])
        self.assertEqual(info["key_id"], self.KEY_ID)
        self.assertEqual(info["catalog_sha256"], envelope["catalog_sha256"])

    def test_catalog_value_change_is_refused(self):
        envelope = sign.sign_catalog(self.doc, self.seed, self.KEY_ID)
        self.doc["models"][0]["display_name"] = "Something Else"
        with self.assertRaises(sign.SignError) as ctx:
            sign.verify_catalog(self.doc, envelope, self.ring)
        self.assertEqual(ctx.exception.code, "VJ-E0041")

    def test_signature_bytes_are_binding(self):
        envelope = sign.sign_catalog(self.doc, self.seed, self.KEY_ID)
        envelope["signature"] = ("0" if envelope["signature"][0] != "0" else "1") \
            + envelope["signature"][1:]
        with self.assertRaises(sign.SignError) as ctx:
            sign.verify_catalog(self.doc, envelope, self.ring)
        self.assertEqual(ctx.exception.code, "VJ-E0041")

    def test_reformatted_catalog_still_verifies(self):
        envelope = sign.sign_catalog(self.doc, self.seed, self.KEY_ID)
        reformatted = json.loads(json.dumps(self.doc, indent=7, sort_keys=False))
        self.assertTrue(sign.verify_catalog(reformatted, envelope, self.ring)["verified"])

    def test_unknown_key_id_is_refused(self):
        envelope = sign.sign_catalog(self.doc, self.other_seed, "vj-catalog-unpinned")
        with self.assertRaises(sign.SignError) as ctx:
            sign.verify_catalog(self.doc, envelope, self.ring)
        self.assertEqual(ctx.exception.code, "VJ-E0041")
        self.assertIn("not pinned", ctx.exception.message)

    def test_rotation_accepts_either_pinned_key(self):
        for key_id, seed in ((self.KEY_ID, self.seed), (self.OTHER_ID, self.other_seed)):
            envelope = sign.sign_catalog(self.doc, seed, key_id)
            self.assertEqual(sign.verify_catalog(self.doc, envelope, self.ring)["key_id"], key_id)

    def test_catalog_key_id_must_match_the_envelope(self):
        doc = dict(self.doc, key_id=self.OTHER_ID)
        envelope = sign.sign_catalog(doc, self.seed, self.KEY_ID)
        with self.assertRaises(sign.SignError) as ctx:
            sign.verify_catalog(doc, envelope, self.ring)
        self.assertEqual(ctx.exception.code, "VJ-E0041")
        self.assertIn("declares key id", ctx.exception.message)

    def test_placeholder_key_refuses_every_signature(self):
        ring = dict(self.ring)
        ring[self.KEY_ID] = {"public_key": sign.public_key_from_seed(self.seed),
                             "placeholder": True}
        envelope = sign.sign_catalog(self.doc, self.seed, self.KEY_ID)
        with self.assertRaises(sign.SignError) as ctx:
            sign.verify_catalog(self.doc, envelope, ring)
        self.assertEqual(ctx.exception.code, "VJ-E0041")
        self.assertIn("placeholder", ctx.exception.message)

    def test_digest_field_must_match_the_canonical_bytes(self):
        envelope = sign.sign_catalog(self.doc, self.seed, self.KEY_ID)
        envelope["catalog_sha256"] = "0" * 64
        with self.assertRaises(sign.SignError) as ctx:
            sign.verify_catalog(self.doc, envelope, self.ring)
        self.assertEqual(ctx.exception.code, "VJ-E0041")

    def test_malformed_envelopes_are_refused(self):
        good = sign.sign_catalog(self.doc, self.seed, self.KEY_ID)
        for broken in ({"schema": sign.SIG_SCHEMA, "alg": "minisign", "key_id": self.KEY_ID},
                       {"schema": "other", "alg": "ed25519", "key_id": self.KEY_ID},
                       {"schema": sign.SIG_SCHEMA, "alg": "ed25519"},
                       dict(good, signature="zz" * 64),
                       dict(good, signature="00" * 63)):
            with self.assertRaises(sign.SignError) as ctx:
                sign.verify_catalog(self.doc, broken, self.ring)
            self.assertEqual(ctx.exception.code, "VJ-E0041")

    def test_keyring_requires_the_declared_schema(self):
        path = os.path.join(self.tmp, "ring.json")
        write_keyring(path, [(self.KEY_ID, self.seed)])
        with open(path, "r", encoding="utf-8") as handle:
            ring = json.load(handle)
        ring["schema"] = "vegajet-keys/0"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(ring, handle)
        with self.assertRaises(sign.SignError) as ctx:
            sign.load_keyring(path)
        self.assertEqual(ctx.exception.code, "VJ-E0037")

    def test_keyring_rejects_a_duplicate_key_id(self):
        path = os.path.join(self.tmp, "dup.json")
        entry = sign.keyring_entry(self.seed, self.KEY_ID)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"schema": sign.KEYRING_SCHEMA, "keys": [entry, dict(entry)]}, handle)
        with self.assertRaises(sign.SignError) as ctx:
            sign.load_keyring(path)
        self.assertEqual(ctx.exception.code, "VJ-E0037")

    def test_cli_sign_verify_roundtrip(self):
        key_path = os.path.join(self.tmp, "sign.key.json")
        ring_path = os.path.join(self.tmp, "ring.json")
        catalog_path = os.path.join(self.tmp, "catalog.json")
        sig_path = catalog_path + ".sig"
        write_key(key_path, self.KEY_ID, self.seed)
        write_keyring(ring_path, [(self.KEY_ID, self.seed)])
        shutil.copyfile(FIT_CATALOG, catalog_path)
        rc, out, err = run_tool(SIGN_TOOL, ["sign", "--catalog", catalog_path,
                                            "--key", key_path, "--out", sig_path])
        self.assertEqual((rc, err), (0, ""))
        self.assertTrue(os.path.exists(sig_path))
        rc, out, err = run_tool(SIGN_TOOL, ["verify", "--catalog", catalog_path,
                                            "--sig", sig_path, "--keyring", ring_path,
                                            "--json"])
        self.assertEqual((rc, err), (0, ""))
        self.assertTrue(json.loads(out)["result"]["verified"])
        with open(catalog_path, "a", encoding="utf-8") as handle:
            handle.write(" ")
        rc, out, err = run_tool(SIGN_TOOL, ["verify", "--catalog", catalog_path,
                                            "--sig", sig_path, "--keyring", ring_path])
        self.assertEqual(rc, 0)  # whitespace is outside the canonical bytes
        with open(catalog_path, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        doc["models"][0]["status"] = "deprecated"
        with open(catalog_path, "w", encoding="utf-8") as handle:
            json.dump(doc, handle)
        rc, out, err = run_tool(SIGN_TOOL, ["verify", "--catalog", catalog_path,
                                            "--sig", sig_path, "--keyring", ring_path])
        self.assertEqual(rc, 2)
        self.assertIn("VJ-E0041", err)

    def test_cli_sign_reads_the_key_from_stdin(self):
        key_path = os.path.join(self.tmp, "sign.key.json")
        catalog_path = os.path.join(self.tmp, "catalog.json")
        write_key(key_path, self.KEY_ID, self.seed)
        shutil.copyfile(FIT_CATALOG, catalog_path)
        with open(key_path, "r", encoding="utf-8") as handle:
            key_text = handle.read()
        rc, out, err = run_tool(SIGN_TOOL, ["sign", "--catalog", catalog_path, "--key", "-"],
                                stdin=key_text)
        self.assertEqual((rc, err), (0, ""))
        envelope = json.loads(out)
        self.assertEqual(envelope["key_id"], self.KEY_ID)
        self.assertEqual(len(envelope["signature"]), 128)

    def test_keygen_writes_a_private_file_and_matching_public_entry(self):
        key_path = os.path.join(self.tmp, "gen.key.json")
        ring_path = os.path.join(self.tmp, "gen.ring.json")
        rc, out, err = run_tool(SIGN_TOOL, ["keygen", "--key-id", self.KEY_ID,
                                            "--out", key_path, "--keyring-out", ring_path])
        self.assertEqual(rc, 0)
        self.assertEqual(oct(os.stat(key_path).st_mode & 0o777), "0o600")
        entry = json.loads(out)
        with open(ring_path, "r", encoding="utf-8") as handle:
            ring = json.load(handle)
        self.assertEqual(ring["keys"][0]["public_key"], entry["public_key"])
        with open(key_path, "r", encoding="utf-8") as handle:
            seed = bytes.fromhex(json.load(handle)["seed"])
        self.assertEqual(sign.public_key_from_seed(seed), bytes.fromhex(entry["public_key"]))


class FitVerificationHookTest(unittest.TestCase):
    KEY_ID = "vj-catalog-test-01"

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.seed = bytes(range(32))
        self.catalog = os.path.join(self.tmp, "catalog.json")
        self.sig = self.catalog + ".sig"
        self.ring = os.path.join(self.tmp, "ring.json")
        shutil.copyfile(FIT_CATALOG, self.catalog)
        write_keyring(self.ring, [(self.KEY_ID, self.seed)])
        with open(self.catalog, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        with open(self.sig, "w", encoding="utf-8") as handle:
            json.dump(sign.sign_catalog(doc, self.seed, self.KEY_ID), handle)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def fit(self, *extra):
        return run_tool(FIT_TOOL, ["--cards", "mi50-32:3", "--catalog", self.catalog,
                                   "--keys", self.ring] + list(extra))

    def test_signature_verifies_and_is_reported(self):
        rc, out, err = self.fit("--json")
        self.assertEqual((rc, err), (0, ""))
        catalog = json.loads(out)["catalog"]
        self.assertTrue(catalog["verified"])
        self.assertEqual(catalog["signature"]["key_id"], self.KEY_ID)
        self.assertIn("Ed25519", catalog["detail"])

    def test_signature_next_to_the_catalog_is_used_automatically(self):
        rc, out, err = self.fit("--json")
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["catalog"]["signature"]["path"], self.sig)

    def test_tampered_catalog_is_refused(self):
        with open(self.catalog, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        doc["models"][0]["gguf"][0]["url"] = "https://example.invalid/evil.GGUF"
        with open(self.catalog, "w", encoding="utf-8") as handle:
            json.dump(doc, handle)
        rc, out, err = self.fit("--json")
        self.assertEqual(rc, 2)
        self.assertIn("VJ-E0041", err)
        self.assertEqual(out, "")

    def test_require_signature_accepts_a_signature_without_a_manifest(self):
        rc, out, err = self.fit("--require-signature", "--json")
        self.assertEqual((rc, err), (0, ""))
        self.assertTrue(json.loads(out)["catalog"]["verified"])

    def test_require_signature_without_anything_is_rejected(self):
        os.unlink(self.sig)
        rc, out, err = self.fit("--require-signature")
        self.assertEqual(rc, 2)
        self.assertIn("VJ-E0039", err)

    def test_explicit_missing_signature_is_refused(self):
        rc, out, err = self.fit("--sig", os.path.join(self.tmp, "nope.sig"))
        self.assertEqual(rc, 2)
        self.assertIn("VJ-E0041", err)

    def test_shipped_keyring_is_a_placeholder_and_fails_closed(self):
        keys = sign.load_keyring(PINNED)
        self.assertTrue(keys["vj-catalog-2026-01"]["placeholder"])
        with open(self.catalog, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        with open(self.sig, "w", encoding="utf-8") as handle:
            json.dump(sign.sign_catalog(doc, self.seed, "vj-catalog-2026-01"), handle)
        rc, out, err = run_tool(FIT_TOOL, ["--cards", "mi50-32:3", "--catalog", self.catalog])
        self.assertEqual(rc, 2)
        self.assertIn("VJ-E0041", err)
        self.assertIn("placeholder", err)


class DiscoveryJobTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.families = os.path.join(CATALOG_DIR, "families.json")
        self.requests = []
        self.detail = {
            "id": "Qwen/Qwen3-32B",
            "sha": "abc123def456",
            "siblings": [
                {"rfilename": "README.md", "size": 4096},
                {"rfilename": "Qwen3-32B-Q4_K_M.GGUF",
                 "lfs": {"oid": "ab" * 32, "size": 19800000000}},
                {"rfilename": "Qwen3-32B-Q8_0.GGUF",
                 "lfs": {"oid": "cd" * 32, "size": 35000000000}},
            ],
        }

        def fake_fetch(url, timeout=30):
            self.requests.append(url)
            if "/api/models?" in url:
                return [{"id": "Qwen/Qwen3-32B"}, {"id": "Qwen/Qwen3-Embedding-8B"},
                        {"id": "acme/not-tracked"}]
            if "/api/models/Qwen/Qwen3-Embedding-8B" in url:
                return {"id": "Qwen/Qwen3-Embedding-8B", "sha": "ff",
                        "siblings": [{"rfilename": "notes.txt", "size": 10}]}
            return self.detail

        self._orig_fetch = discover.fetch_json
        setattr(discover, "fetch_json", fake_fetch)

    def tearDown(self):
        setattr(discover, "fetch_json", self._orig_fetch)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_candidate_carries_files_sizes_and_hashes(self):
        tracked = discover.load_families(self.families)
        found = discover.discover(tracked, fetch=discover.fetch_json, limit=5,
                                  sleep=0.0, now="2026-11-30T03:00:00Z")
        self.assertEqual([c["repo"] for c in found], ["Qwen/Qwen3-32B"])
        entry = found[0]
        self.assertEqual(entry["family"], "qwen3")
        self.assertEqual(entry["status"], "candidate")
        self.assertEqual([f["quant"] for f in entry["files"]], ["Q4_K_M", "Q8_0"])
        self.assertEqual(entry["files"][0]["bytes"], 19800000000)
        self.assertEqual(entry["files"][0]["sha256"], "ab" * 32)
        self.assertEqual(entry["files"][0]["url"],
                         "https://huggingface.co/Qwen/Qwen3-32B/resolve/abc123def456/"
                         "Qwen3-32B-Q4_K_M.GGUF")
        self.assertIsNone(entry["review"]["license"])
        self.assertTrue(any("author=Qwen" in url for url in self.requests))

    def test_second_run_adds_nothing_and_keeps_review_state(self):
        state = os.path.join(self.tmp, "candidates.json")
        rc, out, err = run_main(discover, ["--families", self.families, "--state", state,
                                           "--out", state, "--limit", "5", "--sleep", "0",
                                           "--json"])
        self.assertEqual((rc, err), (0, ""))
        first = json.loads(out)
        self.assertEqual((first["discovered"], first["added"], first["total"]), (1, 1, 1))
        with open(state, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        doc["candidates"][0]["review"]["license"] = "apache-2.0"
        with open(state, "w", encoding="utf-8") as handle:
            json.dump(doc, handle)
        rc, out, err = run_main(discover, ["--families", self.families, "--state", state,
                                           "--out", state, "--sleep", "0", "--json"])
        self.assertEqual(rc, 0)
        second = json.loads(out)
        self.assertEqual((second["added"], second["total"]), (0, 1))
        with open(state, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        self.assertEqual(doc["candidates"][0]["review"]["license"], "apache-2.0")

    def test_offline_mode_does_not_touch_the_network(self):
        state = os.path.join(self.tmp, "candidates.json")
        rc, out, err = run_main(discover, ["--state", state, "--offline", "--json"])
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(self.requests, [])
        self.assertEqual(json.loads(out)["total"], 0)

    def test_bad_families_file_is_reported(self):
        bad = os.path.join(self.tmp, "families.json")
        with open(bad, "w", encoding="utf-8") as handle:
            json.dump({"schema": "nope", "orgs": []}, handle)
        with self.assertRaises(discover.DiscoveryError):
            discover.load_families(bad)


class ScoresJobTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        with open(FIT_CATALOG, "r", encoding="utf-8") as handle:
            self.doc = json.load(handle)
        self.model = self.doc["models"][0]["id"]
        self.feed = {"schema": scores.FEED_SCHEMA, "entries": [
            {"id": self.model, "scores": {"coding": {
                "value": 71.5, "source": "livecodebench 2025-11",
                "date": "2026-11-29", "kind": "public"}}}]}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_cell_is_updated_with_source_and_date(self):
        catalog, report = scores.apply_feed(self.doc, self.feed, updated_at="2026-11-30T03:00:00Z")
        self.assertEqual(report["updated"], ["%s.coding" % self.model])
        cell = catalog["models"][0]["scores"]["coding"]
        self.assertEqual(cell["value"], 71.5)
        self.assertEqual(cell["source"], "livecodebench 2025-11")
        self.assertEqual(cell["date"], "2026-11-29")
        self.assertEqual(catalog["generated_at"], "2026-11-30T03:00:00Z")
        # A cell the feed does not mention is untouched.
        self.assertEqual(catalog["models"][0]["scores"].get("chat"),
                         self.doc["models"][0]["scores"].get("chat"))

    def test_unlabelled_number_is_refused(self):
        for broken in ({"value": 70.0, "date": "2026-11-29", "kind": "public"},
                       {"value": 70.0, "source": "lb", "kind": "public"},
                       {"value": 70.0, "source": "lb", "date": "29.11.2026", "kind": "public"},
                       {"value": 140.0, "source": "lb", "date": "2026-11-29", "kind": "public"},
                       {"value": 70.0, "source": "lb", "date": "2026-11-29", "kind": "guess"}):
            feed = json.loads(json.dumps(self.feed))
            feed["entries"][0]["scores"]["coding"] = broken
            with self.assertRaises(scores.ScoreError):
                scores.apply_feed(self.doc, feed)

    def test_measured_needs_a_community_eval_entry(self):
        self.doc["models"][0]["community_vj_eval"] = []
        feed = json.loads(json.dumps(self.feed))
        feed["entries"][0]["scores"]["coding"]["kind"] = "measured"
        with self.assertRaises(scores.ScoreError):
            scores.apply_feed(self.doc, feed)
        feed["entries"][0]["community_vj_eval"] = [{"rig": "mi50-32x3", "tok_s": 41.0}]
        catalog, _ = scores.apply_feed(self.doc, feed)
        self.assertEqual(catalog["models"][0]["scores"]["coding"]["kind"], "measured")

    def test_unknown_model_is_skipped_and_strict_fails(self):
        feed = json.loads(json.dumps(self.feed))
        feed["entries"][0]["id"] = "not-in-the-catalog"
        _, report = scores.apply_feed(self.doc, feed)
        self.assertEqual(report["skipped"], ["not-in-the-catalog"])
        with self.assertRaises(scores.ScoreError):
            scores.apply_feed(self.doc, feed, strict=True)

    def test_cli_writes_the_catalog(self):
        catalog = os.path.join(self.tmp, "catalog.json")
        feed = os.path.join(self.tmp, "feed.json")
        shutil.copyfile(FIT_CATALOG, catalog)
        with open(feed, "w", encoding="utf-8") as handle:
            json.dump(self.feed, handle)
        rc, out, err = run_tool(SCORES_TOOL, ["--catalog", catalog, "--feed", feed, "--json"])
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(json.loads(out)["updated"], ["%s.coding" % self.model])
        with open(catalog, "r", encoding="utf-8") as handle:
            written = json.load(handle)
        self.assertEqual(written["models"][0]["scores"]["coding"]["value"], 71.5)


class ShippedFilesTest(unittest.TestCase):
    def test_schema_is_valid_json_and_covers_the_required_entry_fields(self):
        with open(SCHEMA, "r", encoding="utf-8") as handle:
            schema = json.load(handle)
        self.assertEqual(schema["$defs"]["model"]["type"], "object")
        required = set(schema["$defs"]["model"]["required"])
        self.assertTrue({"id", "gguf", "scores", "status", "reviewed_by"} <= required)
        with open(EXAMPLE_CATALOG, "r", encoding="utf-8") as handle:
            example = json.load(handle)
        for model in example["models"]:
            self.assertTrue(required <= set(model), "example entry lacks %s"
                            % (required - set(model)))

    def test_pinned_keyring_is_a_placeholder_without_private_material(self):
        with open(PINNED, "r", encoding="utf-8") as handle:
            text = handle.read()
        ring = json.loads(text)
        self.assertEqual(ring["schema"], sign.KEYRING_SCHEMA)
        self.assertNotIn("seed", text)
        self.assertTrue(all(entry.get("placeholder") for entry in ring["keys"]))
        # The shipped ring must accept exactly the key ids it lists, nothing else.
        keys = sign.load_keyring(PINNED)
        self.assertIn("vj-catalog-2026-01", keys)

    def test_workflow_has_both_schedules_and_never_stores_the_key(self):
        with open(WORKFLOW, "r", encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn('"23 * * * *"', text)   # hourly discovery
        self.assertIn('"41 4 * * *"', text)   # daily scores
        self.assertIn("secrets.CATALOG_SIGNING_KEY", text)
        self.assertIn("--key -", text)        # key arrives on stdin, never as a file
        self.assertIn("catalog_sign.py", text)
        self.assertNotIn("-----BEGIN", text)
        self.assertIsNone(re.search(r"[0-9a-fA-F]{64}", text),
                          "workflow must not contain key material")


if __name__ == "__main__":
    unittest.main()
