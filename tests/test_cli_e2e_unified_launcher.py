# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only regression tests for the unified launcher and actual Nano parser."""
import contextlib
import io
import json
from pathlib import Path
import shlex
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_source(path):
    source = path.read_text()
    scope = {"__name__": "launcher_test", "__file__": str(path)}
    exec(compile(source, str(path), "exec"), scope)
    return scope


class UnifiedLauncher(unittest.TestCase):
    def setUp(self):
        self.launch = load_source(ROOT / "vegajet-run")

    def dry(self, *args):
        stdout = io.StringIO()
        with patch.object(sys, "argv", ["vegajet-run", "serve", *args, "--dry-run"]), \
             patch.object(Path, "exists", return_value=True), \
             patch.object(Path, "is_file", return_value=True), \
             patch.object(Path, "is_dir", return_value=True), \
             patch("os.access", return_value=True), \
             patch.dict(self.launch, file_ok=lambda *a: True), \
             patch("subprocess.Popen", side_effect=AssertionError("GPU process spawned")), \
             contextlib.redirect_stdout(stdout):
            self.launch["main"]()
        return shlex.split(stdout.getvalue())

    def rejects(self, *args):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            self.dry(*args)
        self.assertNotEqual(exc.exception.code, 0)

    def test_profiles(self):
        for name, model in (("coding-single", "qwen4"), ("swarm-10", "qwen4"),
                            ("swarm-30", "qwen4"), ("long-1m", "hy41"), ("turbo-swarm", "mistral-nano")):
            with self.subTest(name=name):
                self.assertTrue(self.dry(model, "--profile", name))
        c = self.dry("qwen4", "--profile", "coding-single", "--chats", "2", "--ctx", "2048")
        self.assertEqual(c[c.index("--chats")+1], "2")
        self.assertEqual(c[c.index("--max-seq")+1], "2048")
        self.rejects("qwen4", "--profile", "missing")
        self.rejects("qwen4", "--profile", "long-1m")
        self.rejects("qwen4", "--ctx", "122881")
        self.rejects("qwen4", "--chats", "0")

    def test_nano_real_parser(self):
        with patch.dict(sys.modules, {"m5n_tok": types.SimpleNamespace(Tekken=None)}):
            nano = load_source(ROOT / "tools/m5n/nano.py")
        for chats, turbo, expected, context in ((4, False, "mistral-nano", 8192),
                                              (8, False, "mistral-nano", 8192),
                                              (10, False, "mistral-nano-long", 250880),
                                              (10, True, "mistral-nano-turbo", 250880)):
            args = ["mistral-nano", "--chats", str(chats), "--ctx", str(context)]
            if turbo:
                args += ["--turbo"]
            cmd = self.dry(*args)
            self.assertEqual(Path(cmd[cmd.index("--engine")+1]).parent.name, expected)
            self.assertTrue(cmd[cmd.index("--model")+1].endswith(".gguf"))
            got = []
            with patch.object(sys, "argv", cmd[1:]), patch.dict(nano, serve=got.append):
                nano["main"]()
            self.assertEqual(got[0].lanes, chats)
            self.assertEqual(got[0].ctx, context)
            self.assertEqual(got[0].independent, chats == 10)
            self.assertEqual(got[0].profile, "turbo" if turbo else "q8")
        self.rejects("mistral-nano", "--chats", "9")
        self.rejects("mistral-nano", "--chats", "4", "--ctx", "250880")
        self.rejects("mistral-nano", "--chats", "8", "--turbo")

    def test_missing_packed_build(self):
        stderr = io.StringIO()
        with patch.object(sys, "argv", ["vegajet-run", "serve", "mistral-nano", "--chats", "10", "--dry-run"]), \
             patch.object(Path, "exists", return_value=False), contextlib.redirect_stderr(stderr), \
             self.assertRaises(SystemExit):
            self.launch["main"]()
        self.assertIn("build mistral-nano --long-swarm", stderr.getvalue())

    def test_hy_path_and_missing_assets(self):
        model = ROOT / "synthetic-weights"
        cmd = self.dry("hy41", "--model", str(model))
        self.assertEqual(cmd[cmd.index("--work-dir")+1], str(model))
        stderr = io.StringIO()
        with patch.object(sys, "argv", ["vegajet-run", "serve", "hy41", "--dry-run"]), \
             patch.object(Path, "is_file", return_value=False), contextlib.redirect_stderr(stderr), \
             self.assertRaises(SystemExit):
            self.launch["main"]()
        self.assertIn("tokenizer.json", stderr.getvalue())

    def test_onboard_list_roundtrip(self):
        onboarding = load_source(ROOT / "tools/vegajet_onboard.py")
        catalog = self.launch["ENGINES"]
        def write(p, data, **kw):
            if p.name == "engine_entry.json":
                catalog.update(json.loads(data))
        slots = {"chats": 1, "ctx": 1024, "feasible": True}
        plan = {"weight_bytes": 1, "single": slots, "swarm": {"10": slots, "30": slots}}
        with patch.object(Path, "mkdir"), patch.object(Path, "write_text", write):
            onboarding["onboard"]("synthetic-model", ROOT, {}, plan, "generic-dense")
        stdout = io.StringIO()
        with patch.object(sys, "argv", ["vegajet-run", "list"]), contextlib.redirect_stdout(stdout):
            self.launch["main"]()
        self.assertIn("synthetic-model", stdout.getvalue())
        self.assertIn("not benchmarked", stdout.getvalue())
        self.rejects("synthetic-model")
        with patch.object(sys, "argv", ["vegajet-run", "build", "synthetic-model"]), \
             contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.launch["main"]()

    def test_mistral_build_variants(self):
        for turbo in (False, True):
            seen = []
            opts = ["vegajet-run", "build", "mistral-nano", "--long-swarm"]
            if turbo:
                opts += ["--turbo"]
            with patch.object(sys, "argv", opts), patch("os.access", return_value=True), \
                 patch.object(Path, "mkdir"), patch.object(Path, "unlink"), patch.object(Path, "write_text"), \
                 patch.dict(self.launch, run=lambda cmd, **kw: seen.append((cmd, kw))), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.launch["main"]()
            self.assertEqual(seen[0][0][-1].name, "mistral-nano-turbo" if turbo else "mistral-nano-long")
            self.assertEqual(seen[0][1]["env"]["M5N_PACKED"], "1")
            self.assertEqual(seen[0][1]["env"]["M5N_INT8_ROWS"], str(int(turbo)))


if __name__ == "__main__":
    unittest.main()
