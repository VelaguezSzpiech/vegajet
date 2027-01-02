# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only regression tests for the unified launcher and actual Nano parser."""
import contextlib
import concurrent.futures
import http.client
import http.server
import hashlib
import shutil
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import threading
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
             patch.dict(self.launch, file_ok=lambda *a: True, hy41_decode_trial=lambda *a: None), \
             patch("subprocess.call", return_value=0), \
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
        self.rejects("qwen4", "--ctx", "262145")
        self.rejects("qwen4", "--ctx", "63")
        self.rejects("qwen4", "--ctx", "122881", "--chats", "17")
        self.rejects("mistral-nano", "--profile", "qwen4-118k")
        self.rejects("hy41", "--chats", "2")
        self.assertIn("xhigh", self.dry("qwen4"))
        self.assertIn("off", self.dry("qwen4", "--profile", "qwen4-250k", "--effort", "off"))
        self.rejects("qwen4", "--chats", "0")

    def test_nano_real_parser(self):
        with patch.dict(sys.modules, {"m5n_tok": types.SimpleNamespace(Tekken=None)}):
            nano = load_source(ROOT / "tools/m5n/nano.py")
        for chats, turbo, expected, context in ((4, False, "mistral-nano", 8192),
                                              (8, False, "mistral-nano", 8192),
                                              (5, False, "mistral-nano-long", 250880),
                                              (8, False, "mistral-nano-long", 250880),
                                              (9, False, "mistral-nano-long", 250880),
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
            self.assertEqual(got[0].lanes, 10 if expected != "mistral-nano" else chats)
            self.assertEqual(got[0].max_concurrent_requests, chats)
            self.assertEqual(got[0].ctx, context)
            self.assertEqual(got[0].independent, expected != "mistral-nano")
            self.assertEqual(got[0].profile, "turbo" if turbo else "q8")
        self.rejects("mistral-nano", "--chats", "9", "--ctx", "250881")
        self.rejects("mistral-nano", "--chats", "4", "--ctx", "250880")
        self.rejects("mistral-nano", "--chats", "4", "--turbo")

    def test_native_model_metadata_selects_profiles_without_guessing(self):
        sys.path.insert(0, str(ROOT / "tools/swarm"))
        self.addCleanup(sys.path.pop, 0)
        import swarm_wave_router as router
        import swarm_delegate as delegate
        for profile in ("qwen4-250k", "qwen4-118k"):
            flags = router.BACKENDS["qwen4"]["subprofiles"][profile]
            expected_ctx = int(flags[flags.index("--ctx") + 1])
            models = {"data": [{"id": "qwen4-35b-a3b", "context_length": expected_ctx}]}
            self.assertEqual(router.BACKENDS["qwen4"]["health_path"], "/v1/models")
            self.assertTrue(router.subprofile_matches("qwen4", profile, models))
            for bad in ({}, {"status": "ok"}, {"data": [{"id": "other", "context_length": expected_ctx}]},
                        {"data": [{"id": "qwen4-35b-a3b", "context_length": expected_ctx - 1}]}):
                self.assertFalse(router.subprofile_matches("qwen4", profile, bad))
            with patch.dict(os.environ, {"SWARM_PROFILE":profile, "QWEN4_PORT":"8090"}), \
                 patch.object(delegate, "probe", return_value=(True, models)) as probe, \
                 patch.object(delegate.subprocess, "call", return_value=0):
                self.assertEqual(delegate.main(["--model", "qwen4", "--status"]), 0)
                probe.assert_called_once_with(8090, "/v1/models")
        base = dict(profile="q8", lanes=10, independent=True, context_length=250880)
        self.assertTrue(router.subprofile_matches("nano", "nano-swarm", {"data":[base]}))
        for bad in (dict(lanes=8), dict(independent=False), dict(context_length=8192)):
            self.assertFalse(router.subprofile_matches("nano", "nano-swarm", {"data":[{**base, **bad}]}))

    def test_router_rejects_mismatched_cold_start(self):
        import swarm_wave_router as router
        manager = router.WaveManager(auto_switch=True)
        wrong = {"data":[{"id":"qwen4-35b-a3b", "context_length":122880}]}
        fake_proc = types.SimpleNamespace(poll=lambda: None)
        with patch.object(router, "probe_backend", side_effect=[(False, {}), (False, {}), (True, wrong)]), \
             patch.object(manager, "detect_live", return_value=(None, {})), \
             patch.object(router.subprocess, "Popen", return_value=fake_proc), \
             patch.object(manager, "stop_owned") as stop:
            with self.assertRaisesRegex(RuntimeError, "different sub-profile"):
                manager.ensure_ready("qwen4", subprofile="qwen4-250k")
            stop.assert_called_once_with()
            self.assertIs(manager.owned_proc, fake_proc)
            self.assertFalse(manager.switches)

    def test_packed_nano_admission_over_http(self):
        with patch.dict(sys.modules, {"m5n_tok": types.SimpleNamespace(Tekken=None)}):
            nano = load_source(ROOT / "tools/m5n/nano.py")
        ready, serving, release, halted = (threading.Event() for _ in range(4))
        ports = []
        def run(*args):
            serving.set()
            assert release.wait(5)
            return dict(id=1, ids=[2], prefill_ms=0, decode_ms=0, drafted=0, accepted=0)
        def wait(timeout=None):
            return 0 if halted.wait(timeout) else None
        proc = types.SimpleNamespace(wait=wait, poll=lambda: 0 if halted.is_set() else None,
                                     stdin=types.SimpleNamespace(close=halted.set), terminate=halted.set)
        engine = types.SimpleNamespace(archive=None, room=250880, run=run, lock=threading.Lock(),
                                       wait={}, alive=True, p=proc, r5d=None)
        arg = types.SimpleNamespace(tokenizer="fixture", model="fixture", swarm=True, independent=True,
                                    port=0, profile="q8", lanes=10, max_concurrent_requests=1, metrics=False)
        old_bind = http.server.ThreadingHTTPServer.server_activate
        def bind(server):
            old_bind(server)
            ports.append(server.server_address[1])
            ready.set()
        def request(method="POST"):
            with contextlib.closing(http.client.HTTPConnection("127.0.0.1", ports[0], timeout=4)) as conn:
                path = "/v1/models" if method == "GET" else "/v1/chat/completions"
                conn.request(method, path, body=None if method == "GET" else json.dumps(dict(messages=[])))
                resp = conn.getresponse()
                return resp.status, json.loads(resp.read())
        def server():
            try:
                nano["serve"](arg)
            except SystemExit as exc:
                if "code 0" not in str(exc):
                    raise
        def tok(*_):
            return types.SimpleNamespace(eos=2, encode=lambda text: [])
        with patch.dict(nano, Tekken=tok, Engine=lambda a: engine, encode=lambda *a:[1],
                        message=lambda *a:{"content":"ok"}), patch("signal.signal"), \
             patch.object(http.server.ThreadingHTTPServer, "server_activate", bind), \
             contextlib.redirect_stdout(io.StringIO()), concurrent.futures.ThreadPoolExecutor(2) as pool:
            future = pool.submit(server)
            try:
                self.assertTrue(ready.wait(3))
                status, info = request("GET")
                self.assertEqual(status, 200)
                model = info["data"][0]
                self.assertEqual((model["lanes"], model["max_concurrent_requests"]), (10, 1))
                first = pool.submit(request)
                self.assertTrue(serving.wait(3))
                self.assertEqual(request()[0], 503)
                release.set()
                self.assertEqual(first.result(timeout=3)[0], 200)
            finally:
                release.set()
                halted.set()
            future.result(timeout=4)

    def test_actual_launcher_process_and_native_routes(self):
        # Sparse fixture files satisfy the wrapper's size-only download preflight;
        # no model data, native server, GPU, queue or service is opened.
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            env = dict(os.environ, VEGAJET_HOME=td, PYTHONDONTWRITEBYTECODE="1")
            def cli(*args):
                return subprocess.run([str(ROOT/"vegajet-run"), *args], env=env, text=True,
                                      capture_output=True, timeout=15, check=True).stdout
            weights = home/"weights/qwen4"
            weights.mkdir(parents=True)
            for f in self.launch["ENGINES"]["qwen4"]["files"]:
                with (weights/Path(f["path"]).name).open("wb") as w:
                    w.truncate(f["size"])
            build = home/"build/engines/qwen4"
            build.mkdir(parents=True)
            (build/"BUILT").touch()
            for name, ctx, chats in (("qwen4-250k", "262144", "16"), ("qwen4-118k", "122880", "30")):
                args = shlex.split(cli("serve", "qwen4", "--profile", name, "--dry-run"))
                for flag, value in (("--max-seq", ctx), ("--chats", chats), ("--effort", "xhigh"), ("--park-gb", "8.0")):
                    self.assertEqual(args[args.index(flag)+1], value)
            for args in (("router", "--swarm", "--help"), ("delegate", "--help"), ("swarm", "fanout", "--help")):
                self.assertIn("usage:", cli(*args))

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
        self.assertEqual(Path(cmd[2]).name, "guarded.py")
        self.rejects("hy41", "--profile", "hy41-long-256k", "--ctx", "524288")
        self.rejects("hy41", "--ctx", "4100")
        self.rejects("hy41", "--ctx", "1048704")
        self.rejects("hy41", "--chats", "4")
        self.rejects("qwen4", "--trace-committed", "2")
        self.rejects("hy41", "--session-slots", "8")
        stderr = io.StringIO()
        with patch.object(sys, "argv", ["vegajet-run", "serve", "hy41", "--dry-run"]), \
             patch.object(Path, "is_file", return_value=False), contextlib.redirect_stderr(stderr), \
             self.assertRaises(SystemExit):
            self.launch["main"]()
        self.assertIn("runtime.sha256", stderr.getvalue())

    def test_hy41_sealed_runtime_and_pack_local_entrypoint(self):
        # Actual resolver, hash verification, and isolated front-end invocation;
        # the 7 tiny asset fixtures stand in for the installed pinned models.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b = root/"build/engines/hy41"
            b.mkdir(parents=True)
            model = root/"weights/view"
            names = ("shard-1.gguf", "shard-2.gguf", "prefix.bin", "draft.safetensors",
                     "draft-q8.safetensors", "overlay.bin", "overlay.idx")
            records = []
            for name, folder in zip(names, ("","","engram","dfly2.1","dfly2.1","overlay","overlay")):
                src = root/name
                src.write_bytes(b"fixture")
                dst = model/folder/name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(src)
                records.append(f"{src.stat().st_size} {src}")
            (b/"models.size").write_text("\n".join(records) + "\n")
            shutil.copyfile(ROOT/"tools/hy41/resolve.py", b/"resolve.py")
            for name in ("hy41_serve.py", "guarded.py"):
                (b/name).write_text("raise AssertionError('dry run must not launch')\n")
            for name in ("watch.uid", "diagnostic"):
                (b/name).write_text("0\n")
            manifest = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                               for p in sorted(b.iterdir()))
            (b/"runtime.sha256").write_text(manifest)
            shutil.copyfile(ROOT/"vegajet-run", root/"vegajet-run")
            (root/"engines").mkdir()
            for f in ("engines.json", "vegajet_profiles.json"):
                shutil.copyfile(ROOT/"engines"/f, root/"engines"/f)
            env = dict(os.environ, VEGAJET_HOME=td)
            env.pop("GPUQ_JOB_ID", None)
            env.pop("GPUQ_CARDS", None)
            def invoke(*args, dry=True):
                return subprocess.run([sys.executable, "-IB", str(root/"vegajet-run"), "serve", "hy41",
                    "--model", str(model), *args, *(["--dry-run"] if dry else [])],
                    env=env, text=True, capture_output=True, timeout=15)
            ok = invoke("--profile", "hy41-long-256k")
            self.assertEqual(ok.returncode, 0, ok.stderr)
            cmd = shlex.split(ok.stdout)
            self.assertEqual(Path(cmd[2]).name, "guarded.py")
            self.assertEqual(cmd[cmd.index("--ctx")+1], "262144")
            self.assertEqual(invoke(dry=False).returncode, 75)
            self.assertIn("trace and padding flags require", invoke("--trace-committed", "2").stderr)
            displaced = model/names[0]
            displaced.unlink()
            displaced.write_bytes(b"fixture")
            self.assertIn("invalid pinned HY41 assets", invoke("--stock").stderr)
            # Restore identity, then alter a sealed source file. Reject before
            # the guarded frontend can run (even at --dry-run).
            displaced.unlink()
            displaced.symlink_to(root/names[0])
            (b/"guarded.py").write_text("changed")
            self.assertIn("invalid HY41 runtime manifest", invoke().stderr)


    def test_onboard_list_roundtrip(self):
        sys.path.insert(0, str(ROOT / "tools"))
        self.addCleanup(sys.path.pop, 0)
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
