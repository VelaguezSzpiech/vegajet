#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only differential regression test: live R/src/tools/m5n vs staged B/integration/tools/m5n.

Compares live nano_delegate.py (and nano.py) against the staged integration copies for:
- Untouched legacy 8/9/10 chat routes (single-lane, batch, shared context, concurrency, order)
- Status (--status, ordinary, --turbo, legacy 8-lane rejection, staged --profile)
- Recall (multi-turn sessions, cwd/profile/lane isolation, traversal safety, lock conflicts, rollback)
- Lease (client env-var neutrality, HTTP 503 lease-refusal handling, C++ M5N_FAST_ARENA gating check)
- Ports & HTTP wire contract (default 8137 identity, ephemeral loopback round-trips, Host/Origin 403,
  404, 400, 503, >16 MiB oversize guard, no access to 8137 or live session dirs)
- Thinking fix preservation (FINISH prompt, token_ids round-trip, budget clamp, retry errors,
  no retry when partial visible text or missing token_ids, nano.encode closing [THINK], token_ids validation)
- Negative cases & exact payload identity comparison between live and staged clients.

Strictly offline: never binds or connects to port 8137, never starts a GPU server, never reads live sessions.
"""
import contextlib
import fcntl
import hashlib
import http.client
import http.server
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

LIVE_DIR = Path("/srv/dev-bulk/builds/m5n/release/src/tools/m5n")
STAGED_DIR = Path("/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n")
SAFETY_TMP = Path("/srv/dev-bulk/builds/m5n/fast/agents/safety/tmp")
PRODUCTION_PORT = 8137
REAL_HOME_STATE = Path("$HOME/.local/state/nano-delegate")


def load_module(unique_name, path, extra_sys_path=None):
    saved = list(sys.path)
    old_tok = sys.modules.pop("m5n_tok", None)
    try:
        if extra_sys_path is not None:
            sys.path.insert(0, str(extra_sys_path))
        spec = importlib.util.spec_from_file_location(unique_name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = saved
        if old_tok is not None:
            sys.modules["m5n_tok"] = old_tok
        else:
            sys.modules.pop("m5n_tok", None)


LIVE_CLIENT = load_module("live_nano_delegate", LIVE_DIR / "nano_delegate.py")
STAGED_CLIENT = load_module("staged_nano_delegate", STAGED_DIR / "nano_delegate.py")
LIVE_NANO = load_module("live_nano", LIVE_DIR / "nano.py", extra_sys_path=LIVE_DIR)
STAGED_NANO = load_module("staged_nano", STAGED_DIR / "nano.py", extra_sys_path=STAGED_DIR)

ORIG_HTTP_CONN = http.client.HTTPConnection


def guarded_http_connection(host, port=None, *args, **kwargs):
    if host not in ("127.0.0.1", "localhost"):
        raise AssertionError(f"Blocked non-loopback connection attempt: {host}:{port}")
    if port == PRODUCTION_PORT:
        raise AssertionError(f"Blocked attempt to contact production port {PRODUCTION_PORT}")
    return ORIG_HTTP_CONN(host, port, *args, **kwargs)


INFO_Q8 = {
    "id": "mistral-5-nano",
    "context_length": 250880,
    "profile": "q8",
    "lanes": 10,
    "independent": True,
}
INFO_TURBO = {**INFO_Q8, "profile": "turbo"}
INFO_FAST = {
    "id": "mistral-5-nano",
    "profile": "fast",
    "lanes": 4,
    "independent": True,
    "context_limits": {"1": 1048576, "2": 1048576, "3": 524288, "4": 262144},
}
INFO_FAST_TURBO = {**INFO_FAST, "profile": "fast-turbo"}


def make_loopback_server(state):
    """Start an ephemeral loopback HTTP server recording exact raw wire requests."""

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def _send(self, code, obj):
            if isinstance(obj, bytes):
                raw = obj
            else:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            state["requests"].append({
                "method": "GET",
                "path": self.path,
                "content_type": self.headers.get("Content-Type"),
                "body": None,
            })
            if state.get("raw_response") is not None:
                return self._send(state.get("http_status", 200), state["raw_response"])
            if self.path != "/v1/models":
                return self._send(404, {"error": {"message": "unknown path"}})
            if state.get("models_status", 200) != 200:
                return self._send(state["models_status"], {"error": {"message": state.get("models_error", "unavailable")}})
            return self._send(200, state["models_body"])

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n)
            payload = json.loads(raw)
            with state["lock"]:
                state["requests"].append({
                    "method": "POST",
                    "path": self.path,
                    "content_type": self.headers.get("Content-Type"),
                    "body": payload,
                })
            if self.path != "/v1/chat/completions":
                return self._send(404, {"error": {"message": "unknown path"}})
            barrier = state.get("barrier")
            if barrier is not None:
                barrier.wait(timeout=5)
            return self._handle_chat(payload)

        def _handle_chat(self, payload):
            if state.get("raw_response") is not None:
                return self._send(state.get("http_status", 200), state["raw_response"])
            expected_profile = state["models_body"]["data"][0].get("profile")
            if payload.get("nano_profile") != expected_profile:
                return self._send(400, {"error": {"message": "the requested Nano profile differs from the running server"}})
            text = payload["messages"][-1]["content"]
            if text == LIVE_CLIENT.FINISH:
                before = payload["messages"][-3]["content"]
                if before == "retry-http-400":
                    return self._send(400, {"error": {"message": "retry rejected by server"}})
                if before == "retry-blank":
                    return self._send(200, {
                        "model": "mistral-5-nano",
                        "choices": [{"message": {"role": "assistant", "content": "   ", "token_ids": [16, 77, 17]},
                                     "finish_reason": "length"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
                        "timings": {"prefill_ms": 2, "decode_ms": 1},
                    })
                return self._send(200, {
                    "model": "mistral-5-nano",
                    "choices": [{"message": {"role": "assistant", "content": "final after thinking: " + before,
                                             "reasoning_content": "private retry thought", "token_ids": [88, 89]},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                    "timings": {"prefill_ms": 3, "decode_ms": 2},
                })
            if text == "fail-503":
                return self._send(503, {"error": {"message": "backend busy"}})
            if text == "lease-refused":
                return self._send(503, {"error": {
                    "message": "Estimated read 42.5 s. With queued work, output and shutdown 60.0 s are needed. "
                               "Lease has 10.0 s left. Shorten the request or start a fresh lease."}})
            if text == "bad-model":
                return self._send(200, {
                    "model": "other-model",
                    "choices": [{"message": {"content": "nope"}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 1}, "timings": {"prefill_ms": 1},
                })
            if text == "bad-finish":
                return self._send(200, {
                    "model": "mistral-5-nano",
                    "choices": [{"message": {"content": "nope"}, "finish_reason": "tool_calls"}],
                    "usage": {"completion_tokens": 1}, "timings": {"prefill_ms": 1},
                })
            if text == "bad-content":
                return self._send(200, {
                    "model": "mistral-5-nano",
                    "choices": [{"message": {"content": 123}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 1}, "timings": {"prefill_ms": 1},
                })
            if text == "missing-choices":
                return self._send(200, {"model": "mistral-5-nano", "choices": []})
            if text in ("capped-ok", "retry-http-400", "retry-blank"):
                return self._send(200, {
                    "model": "mistral-5-nano",
                    "choices": [{"message": {"role": "assistant", "content": "",
                                             "reasoning_content": "secret thought", "token_ids": [16, 123, 456]},
                                 "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 50},
                    "timings": {"prefill_ms": 1, "decode_ms": 2},
                })
            if text == "capped-no-ids":
                return self._send(200, {
                    "model": "mistral-5-nano",
                    "choices": [{"message": {"role": "assistant", "content": "",
                                             "reasoning_content": "secret thought"},
                                 "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 50},
                    "timings": {"prefill_ms": 1, "decode_ms": 2},
                })
            if text == "partial-with-ids":
                return self._send(200, {
                    "model": "mistral-5-nano",
                    "choices": [{"message": {"role": "assistant", "content": "partial visible",
                                             "reasoning_content": "secret thought", "token_ids": [16, 200, 17, 201]},
                                 "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 50},
                    "timings": {"prefill_ms": 1, "decode_ms": 2},
                })
            if text == "blank-stop":
                return self._send(200, {
                    "model": "mistral-5-nano",
                    "choices": [{"message": {"role": "assistant", "content": "   \n ",
                                             "reasoning_content": "secret", "token_ids": [16, 17]},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                    "timings": {"prefill_ms": 1, "decode_ms": 1},
                })
            return self._send(200, {
                "model": "mistral-5-nano",
                "choices": [{"message": {"role": "assistant", "content": "reply:" + text,
                                         "reasoning_content": "private reasoning", "token_ids": [16, 17, 999]},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
                "timings": {"prefill_ms": 4, "decode_ms": 2},
            })

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    assert port != PRODUCTION_PORT
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, port


def run_client(mod, port, home, cwd, args, stdin="", env_extra=None):
    out, err = io.StringIO(), io.StringIO()
    env = {"HOME": str(home)}
    if env_extra:
        env.update(env_extra)
    old_cwd = os.getcwd()
    try:
        os.chdir(cwd)
        with patch.object(mod, "ROOT", ("127.0.0.1", port)), \
                patch.object(http.client, "HTTPConnection", guarded_http_connection), \
                patch.dict(os.environ, env, clear=False), \
                patch.object(sys, "stdin", io.StringIO(stdin)), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            try:
                code = mod.main(list(args))
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 2
        return code, out.getvalue(), err.getvalue()
    finally:
        os.chdir(old_cwd)


def post_reqs(requests):
    return [r for r in requests if r["method"] == "POST"]


def sorted_post_bodies(requests):
    """Canonical order for concurrent batches so comparison does not depend on thread arrival."""
    bodies = post_reqs(requests)
    return sorted(bodies, key=lambda r: json.dumps(r["body"], sort_keys=True, ensure_ascii=False))


def make_nano_handler(nano_mod, options):
    engine = Mock(room=250880, archive=None, lock=threading.Lock(), wait={})
    engine.p.wait.return_value = engine.p.poll.return_value = 0
    captured = []

    class Capture:
        def __init__(self, address, handler):
            captured.append((address, handler))
            raise KeyboardInterrupt

    with patch.object(sys, "argv", ["nano.py", "serve", "--swarm", "--model", __file__, *options]), \
            patch.object(nano_mod, "Engine", return_value=engine), \
            patch.object(nano_mod, "Tekken"), \
            patch.object(nano_mod.http.server, "ThreadingHTTPServer", Capture), \
            patch.object(nano_mod.signal, "signal"), \
            contextlib.redirect_stdout(io.StringIO()):
        nano_mod.main()
    address, handler_cls = captured[0]
    handler = object.__new__(handler_cls)
    handler.headers = {"Host": "127.0.0.1:8137"}
    handler.send = Mock()
    handler.close_connection = False
    return address, handler, engine


class DifferentialLegacyRegression(unittest.TestCase):
    def setUp(self):
        SAFETY_TMP.mkdir(parents=True, exist_ok=True)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.base = Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=SAFETY_TMP)))
        self.live_home = self.base / "live_home"
        self.staged_home = self.base / "staged_home"
        self.cwd = self.base / "project"
        for d in (self.live_home, self.staged_home, self.cwd):
            d.mkdir(mode=0o700)
        self.state = {"lock": threading.Lock(), "requests": [], "models_body": {"data": [INFO_Q8.copy()]}}
        self.srv, self.port = make_loopback_server(self.state)
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.real_state_before = (
            sorted(p.name for p in REAL_HOME_STATE.iterdir()) if REAL_HOME_STATE.exists() else None
        )

    def tearDown(self):
        real_state_after = (
            sorted(p.name for p in REAL_HOME_STATE.iterdir()) if REAL_HOME_STATE.exists() else None
        )
        self.assertEqual(real_state_before := self.real_state_before, real_state_after,
                         f"Live session state mutated: {real_state_before} vs {real_state_after}")

    def run_pair(self, args, stdin="", models=None, barrier_n=None, env_extra=None, isolated_cwd=False):
        if models is not None:
            self.state["models_body"] = models
        results = {}
        for label, mod, home in (("live", LIVE_CLIENT, self.live_home),
                                 ("staged", STAGED_CLIENT, self.staged_home)):
            self.state["requests"] = []
            self.state["barrier"] = threading.Barrier(barrier_n) if barrier_n else None
            use_cwd = self.cwd if not isolated_cwd else (self.base / f"{label}_cwd")
            use_cwd.mkdir(exist_ok=True)
            code, out, err = run_client(mod, self.port, home, use_cwd, args, stdin=stdin, env_extra=env_extra)
            results[label] = {
                "code": code,
                "out": out,
                "err": err,
                "requests": list(self.state["requests"]),
                "home": home,
                "cwd": use_cwd,
            }
        self.state["barrier"] = None
        return results["live"], results["staged"]

    def assertPairPayloadIdentical(self, live, staged, ordered=True, check_stdout=True):
        self.assertEqual(live["code"], staged["code"], f"exit code mismatch: live err={live['err']!r} staged err={staged['err']!r}")
        if check_stdout:
            self.assertEqual(live["out"], staged["out"], "stdout mismatch")
        # Exact GET /v1/models request identity
        l_gets = [r for r in live["requests"] if r["method"] == "GET"]
        s_gets = [r for r in staged["requests"] if r["method"] == "GET"]
        self.assertEqual(l_gets, s_gets)
        # Exact POST /v1/chat/completions wire payload identity
        if ordered:
            self.assertEqual(post_reqs(live["requests"]), post_reqs(staged["requests"]))
        else:
            self.assertEqual(sorted_post_bodies(live["requests"]), sorted_post_bodies(staged["requests"]))

    # 1. Default constants & ports
    def test_defaults_and_port_guard(self):
        self.assertEqual(LIVE_CLIENT.ROOT, ("127.0.0.1", PRODUCTION_PORT))
        self.assertEqual(STAGED_CLIENT.ROOT, ("127.0.0.1", PRODUCTION_PORT))
        self.assertEqual(LIVE_CLIENT.MODEL, STAGED_CLIENT.MODEL)
        self.assertEqual(LIVE_CLIENT.LIMIT, STAGED_CLIENT.LIMIT)
        self.assertEqual(LIVE_CLIENT.SYSTEM, STAGED_CLIENT.SYSTEM)
        self.assertEqual((LIVE_CLIENT.BUDGET, LIVE_CLIENT.BUDGET_MAX), (STAGED_CLIENT.BUDGET, STAGED_CLIENT.BUDGET_MAX))
        self.assertEqual((LIVE_CLIENT.FINISH, LIVE_CLIENT.FINISH_BUDGET), (STAGED_CLIENT.FINISH, STAGED_CLIENT.FINISH_BUDGET))
        # Verify production port guard actually fires
        with self.assertRaises(AssertionError):
            guarded_http_connection("127.0.0.1", PRODUCTION_PORT)
        with self.assertRaises(AssertionError):
            guarded_http_connection("example.com", self.port)

    # 2. Untouched legacy 8 / 9 / 10 chat batches (ordinary q8 and --turbo)
    def test_legacy_8_9_10_batches_ordinary_and_turbo(self):
        ctx_file = self.base / "shared_context.txt"
        ctx_file.write_text("Shared header -$HOME $(id) 'quoted'\nline two", encoding="utf-8")
        for profile, info, extra in (("q8", INFO_Q8, []), ("turbo", INFO_TURBO, ["--turbo"])):
            for width in (8, 9, 10):
                lanes = list(range(width, 0, -1))
                tasks = [{"lane": l, "prompt": f"work-{profile}-{width}-{l}"} for l in lanes]
                live, staged = self.run_pair(
                    [*extra, "--batch", "--context", str(ctx_file)],
                    stdin=json.dumps({"tasks": tasks}),
                    models={"data": [info]},
                    barrier_n=width,
                )
                self.assertPairPayloadIdentical(live, staged, ordered=False)
                self.assertEqual(live["code"], 0)
                parsed = json.loads(live["out"])
                self.assertEqual(parsed["profile"], profile)
                self.assertNotIn("context_length", parsed)
                self.assertEqual([r["lane"] for r in parsed["replies"]], lanes)
                self.assertNotIn("private reasoning", live["out"])
                self.assertNotIn("token_ids", live["out"])
                for req in post_reqs(live["requests"]):
                    self.assertEqual(req["path"], "/v1/chat/completions")
                    self.assertEqual(req["content_type"], "application/json")
                    self.assertEqual(req["body"]["nano_profile"], profile)
                    self.assertEqual(req["body"]["reasoning_effort"], "low")
                    self.assertEqual(req["body"]["model"], "mistral-5-nano")
                    self.assertEqual(req["body"]["max_completion_tokens"], 16384)
                # Stateless: zero files written to either HOME
                self.assertEqual(list(self.live_home.iterdir()), [])
                self.assertEqual(list(self.staged_home.iterdir()), [])

    # 3. Single-lane 8, 9, 10 routes (ordinary & --turbo, stdin, literal --, --context -)
    def test_single_lanes_8_9_10_and_literal_prompts(self):
        literal = "-$HOME $(echo nope) 'single'\nnext line"
        for info, extra in ((INFO_Q8, []), (INFO_TURBO, ["--turbo"])):
            for lane in (8, 9, 10):
                live, staged = self.run_pair(
                    [*extra, "--lane", str(lane), "--json", "--context", "-", "--max-tokens", "2048", "ask"],
                    stdin=literal, models={"data": [info]},
                )
                self.assertPairPayloadIdentical(live, staged)
                self.assertEqual(live["code"], 0)
                req = post_reqs(live["requests"])[0]["body"]
                self.assertEqual(req["max_completion_tokens"], 2048)
                self.assertEqual(req["messages"][-1]["content"], literal + "\n\nask")
            # Plain stdin & literal -- prompt
            live, staged = self.run_pair([*extra], stdin=literal, models={"data": [info]})
            self.assertPairPayloadIdentical(live, staged)
            live, staged = self.run_pair([*extra, "--", literal], models={"data": [info]})
            self.assertPairPayloadIdentical(live, staged)

    # 4. Status route (ordinary, --turbo, legacy 8-lane rejection, bad flags, staged --profile)
    def test_status_routes_and_negatives(self):
        for info, args, code in (
            (INFO_Q8, ["--status"], 0),
            (INFO_TURBO, ["--status"], 0),
            (INFO_Q8, ["--status", "--turbo"], 1),
            (INFO_TURBO, ["--status", "--turbo"], 0),
        ):
            live, staged = self.run_pair(args, models={"data": [info]})
            self.assertPairPayloadIdentical(live, staged)
            self.assertEqual(live["code"], code)
            self.assertEqual(post_reqs(live["requests"]), [])
            self.assertEqual(list(self.live_home.iterdir()), [])
            self.assertEqual(list(self.staged_home.iterdir()), [])

        # Legacy 8-lane / 9-lane / non-independent / wrong context / wrong id / missing profile / multi-model
        bad_models = [
            {"data": [{**INFO_Q8, "lanes": 8}]},
            {"data": [{**INFO_Q8, "lanes": 9}]},
            {"data": [{**INFO_Q8, "independent": False}]},
            {"data": [{**INFO_Q8, "context_length": 8192}]},
            {"data": [{**INFO_Q8, "id": "other"}]},
            {"data": [{**INFO_Q8, "profile": None}]},
            {"data": [INFO_Q8, INFO_TURBO]},
            {"data": []},
            {"unexpected": True},
        ]
        for bm in bad_models:
            live, staged = self.run_pair(["--status"], models=bm)
            self.assertEqual((live["code"], staged["code"]), (2, 2), f"bad_model={bm}")
            self.assertEqual((live["out"], staged["out"]), ("", ""))
            self.assertEqual(post_reqs(live["requests"]), [])
            self.assertEqual(post_reqs(staged["requests"]), [])
            # Also confirm chat dispatch fails closed with zero POSTs
            live, staged = self.run_pair(["hello"], models=bm)
            self.assertEqual((live["code"], staged["code"]), (2, 2))
            self.assertEqual(post_reqs(live["requests"]), [])
            self.assertEqual(post_reqs(staged["requests"]), [])

        # Invalid --status combinations
        for args in (
            ["--status", "--batch"],
            ["--status", "task"],
            ["--status", "--context", "x"],
            ["--status", "--session", "s"],
            ["--status", "--lane", "1"],
        ):
            live, staged = self.run_pair(args, models={"data": [INFO_Q8]})
            self.assertEqual((live["code"], staged["code"]), (2, 2))
            self.assertEqual(live["requests"], [])
            self.assertEqual(staged["requests"], [])

        # Staged --profile fast / fast-turbo status; live must reject --profile
        for info, prof, code in (
            (INFO_FAST, "fast", 0),
            (INFO_FAST_TURBO, "fast-turbo", 0),
            (INFO_FAST, "fast-turbo", 1),
            (INFO_Q8, "fast", 1),
        ):
            live, staged = self.run_pair(["--status", "--profile", prof], models={"data": [info]})
            self.assertEqual(live["code"], 2)
            self.assertEqual(staged["code"], code)
            staged_info = json.loads(staged["out"])
            if "context_limits" in info:
                self.assertEqual(staged_info["context_limits"], info["context_limits"])
            else:
                self.assertEqual(staged_info["context_length"], info["context_length"])

    # 5. Recall: multi-turn session, lane/profile/cwd isolation, traversal, lock conflict, rollback
    def test_recall_sessions_isolation_and_locks(self):
        sess = "../../escape-attempt"
        for info, extra, profile in ((INFO_Q8, [], "q8"), (INFO_TURBO, ["--turbo"], "turbo")):
            for lane in (8, 9, 10):
                args = [*extra, "--session", sess, "--lane", str(lane), "--json"]
                l1, s1 = self.run_pair([*args, "turn1"], models={"data": [info]})
                self.assertPairPayloadIdentical(l1, s1)
                self.assertEqual(l1["code"], 0)

                expected_key = hashlib.sha256(json.dumps([str(self.cwd), profile, sess]).encode()).hexdigest()
                l_dir = self.live_home / ".local" / "state" / "nano-delegate" / expected_key
                s_dir = self.staged_home / ".local" / "state" / "nano-delegate" / expected_key
                self.assertEqual(l_dir.stat().st_mode & 0o777, 0o700)
                self.assertEqual(s_dir.stat().st_mode & 0o777, 0o700)
                l_file, s_file = l_dir / f"{lane}.json", s_dir / f"{lane}.json"
                self.assertEqual(l_file.stat().st_mode & 0o777, 0o600)
                self.assertEqual(s_file.stat().st_mode & 0o777, 0o600)
                self.assertTrue(l_file.resolve().is_relative_to(self.live_home.resolve()))
                self.assertTrue(s_file.resolve().is_relative_to(self.staged_home.resolve()))
                self.assertEqual(l_file.read_bytes(), s_file.read_bytes())
                self.assertNotIn(b"private reasoning", l_file.read_bytes())
                self.assertNotIn(b"token_ids", l_file.read_bytes())
                orig_bytes = l_file.read_bytes()

                # Failures / partial / blank must NOT overwrite prior good history
                for bad_prompt in ("fail-503", "partial-with-ids", "blank-stop", "lease-refused"):
                    lb, sb = self.run_pair([*args, bad_prompt], models={"data": [info]})
                    self.assertPairPayloadIdentical(lb, sb)
                    self.assertEqual(lb["code"], 1)
                    self.assertEqual(l_file.read_bytes(), orig_bytes)
                    self.assertEqual(s_file.read_bytes(), orig_bytes)

                # Turn 2 recalls exact turn 1
                l2, s2 = self.run_pair([*args, "turn2"], models={"data": [info]})
                self.assertPairPayloadIdentical(l2, s2)
                self.assertEqual(l2["code"], 0)
                msgs = post_reqs(l2["requests"])[0]["body"]["messages"]
                self.assertEqual(len(msgs), 4)
                self.assertEqual(msgs[1:-1], json.loads(orig_bytes))

        # Cross-cwd isolation (same session name, profile, lane)
        self.assertEqual(
            len(list((self.live_home / ".local" / "state" / "nano-delegate").iterdir())), 2
        )  # q8 + turbo for self.cwd
        other_cwd = self.base / "other_project"
        other_cwd.mkdir()
        self.state["models_body"] = {"data": [INFO_Q8]}
        self.state["requests"] = []
        code, _, err = run_client(STAGED_CLIENT, self.port, self.staged_home, other_cwd,
                                  ["--session", sess, "--lane", "8", "fresh-cwd"])
        self.assertEqual(code, 0, err)
        self.assertEqual(len(post_reqs(self.state["requests"])[0]["body"]["messages"]), 2)
        self.assertEqual(len(list((self.staged_home / ".local" / "state" / "nano-delegate").iterdir())), 3)

        # Cross-cwd isolation on --turbo as well
        self.state["models_body"] = {"data": [INFO_TURBO]}
        self.state["requests"] = []
        code, _, err = run_client(STAGED_CLIENT, self.port, self.staged_home, other_cwd,
                                  ["--turbo", "--session", sess, "--lane", "8", "fresh-cwd-turbo"])
        self.assertEqual(code, 0, err)
        self.assertEqual(len(post_reqs(self.state["requests"])[0]["body"]["messages"]), 2)
        self.assertEqual(len(list((self.staged_home / ".local" / "state" / "nano-delegate").iterdir())), 4)

        # Lock conflict isolated to lane 9 in a 10-lane batch
        self.state["models_body"] = {"data": [INFO_Q8]}
        batch = {"tasks": [{"lane": i, "prompt": f"p{i}"} for i in range(1, 11)]}
        lock_results = {}
        for label, mod, home in (("live", LIVE_CLIENT, self.live_home),
                                 ("staged", STAGED_CLIENT, self.staged_home)):
            self.state["requests"] = []
            with patch.dict(os.environ, {"HOME": str(home)}), \
                    patch.object(os, "getcwd", return_value=str(self.cwd)):
                sdir = mod.session_dir("locktest", "q8")
            with (sdir / "9.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                code, out, err = run_client(mod, self.port, home, self.cwd,
                                            ["--session", "locktest", "--batch"],
                                            stdin=json.dumps(batch))
            self.assertEqual(code, 1)
            replies = json.loads(out)["replies"]
            self.assertEqual([r["lane"] for r in replies], list(range(1, 11)))
            self.assertIn("already in use", replies[8]["error"])
            for idx in [0, 1, 2, 3, 4, 5, 6, 7, 9]:
                self.assertEqual(replies[idx]["text"], f"reply:p{idx+1}")
            self.assertEqual(len(post_reqs(self.state["requests"])), 9)
            lock_results[label] = {"code": code, "out": out, "err": err, "requests": list(self.state["requests"])}
        self.assertPairPayloadIdentical(lock_results["live"], lock_results["staged"], ordered=False)

        # Corrupted history file rejected without overwriting
        for raw in (
            '{"not": "a list"}',
            '[{"role": "user", "content": "odd"}]',
            '[{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}]',
            '[{"role": "user", "content": "a", "extra": 1}, {"role": "assistant", "content": "b"}]',
        ):
            corrupt_results = {}
            for label, mod, home in (("live", LIVE_CLIENT, self.live_home),
                                     ("staged", STAGED_CLIENT, self.staged_home)):
                with patch.dict(os.environ, {"HOME": str(home)}), \
                        patch.object(os, "getcwd", return_value=str(self.cwd)):
                    sdir = mod.session_dir("corrupt", "q8")
                (sdir / "10.json").write_text(raw, encoding="utf-8")
                self.state["requests"] = []
                code, out, err = run_client(mod, self.port, home, self.cwd,
                                            ["--session", "corrupt", "--lane", "10", "--json", "hi"])
                self.assertEqual(code, 1)
                self.assertIn("Invalid history", json.loads(out)["replies"][0]["error"])
                self.assertEqual((sdir / "10.json").read_text(encoding="utf-8"), raw)
                self.assertEqual(post_reqs(self.state["requests"]), [])
                corrupt_results[label] = {"code": code, "out": out, "err": err, "requests": list(self.state["requests"])}
            self.assertPairPayloadIdentical(corrupt_results["live"], corrupt_results["staged"])

    # 6. Thinking fix preservation (ordinary + --turbo + budgets + negative cases)
    def test_thinking_fix_preserved_live_and_staged(self):
        for info, extra, profile in ((INFO_Q8, [], "q8"), (INFO_TURBO, ["--turbo"], "turbo")):
            # Default budget (16384 -> retry 4096)
            live, staged = self.run_pair(
                [*extra, "--session", "think", "--lane", "10", "--json", "capped-ok"],
                models={"data": [info]},
            )
            self.assertPairPayloadIdentical(live, staged)
            self.assertEqual(live["code"], 0)
            rep = json.loads(live["out"])["replies"][0]
            self.assertTrue(rep["thinking_capped"])
            self.assertEqual(rep["finish_reason"], "stop")
            self.assertEqual(rep["text"], "final after thinking: capped-ok")
            self.assertEqual(rep["first_usage"], {"prompt_tokens": 5, "completion_tokens": 50})
            first_req, second_req = [r["body"] for r in post_reqs(live["requests"])]
            self.assertEqual(first_req["max_completion_tokens"], 16384)
            self.assertEqual(second_req["max_completion_tokens"], 4096)
            self.assertEqual(second_req["messages"][:-2], first_req["messages"])
            self.assertEqual(second_req["messages"][-2],
                             {"role": "assistant", "content": "", "token_ids": [16, 123, 456]})
            self.assertEqual(second_req["messages"][-1], {"role": "user", "content": LIVE_CLIENT.FINISH})
            # Saved session stores only visible final answer
            key = hashlib.sha256(json.dumps([str(self.cwd), profile, "think"]).encode()).hexdigest()
            for home in (self.live_home, self.staged_home):
                saved = json.loads((home / ".local/state/nano-delegate" / key / "10.json").read_text())
                self.assertEqual(saved, [
                    {"role": "user", "content": "capped-ok"},
                    {"role": "assistant", "content": "final after thinking: capped-ok"},
                ])

            # Small --max-tokens 800 clamps retry budget to 800
            live, staged = self.run_pair(
                [*extra, "--max-tokens", "800", "--json", "capped-ok"],
                models={"data": [info]},
            )
            self.assertPairPayloadIdentical(live, staged)
            self.assertEqual([r["body"]["max_completion_tokens"] for r in post_reqs(live["requests"])], [800, 800])

            # Max --max-tokens 65536 clamps retry budget to 4096
            live, staged = self.run_pair(
                [*extra, "--max-tokens", "65536", "--json", "capped-ok"],
                models={"data": [info]},
            )
            self.assertPairPayloadIdentical(live, staged)
            self.assertEqual([r["body"]["max_completion_tokens"] for r in post_reqs(live["requests"])], [65536, 4096])

            # Negative thinking cases
            for bad, exp_posts in (
                ("retry-http-400", 2),
                ("retry-blank", 2),
                ("capped-no-ids", 1),
                ("partial-with-ids", 1),
            ):
                live, staged = self.run_pair([*extra, "--json", bad], models={"data": [info]})
                self.assertPairPayloadIdentical(live, staged)
                self.assertEqual(live["code"], 1)
                self.assertEqual(len(post_reqs(live["requests"])), exp_posts)

    # 7. Lease neutrality & refusal propagation
    def test_lease_env_neutral_and_refusal_propagation(self):
        # NANO_LEASE_END_MS must have zero effect on legacy client payloads
        l_plain, s_plain = self.run_pair(["--lane", "8", "--json", "lease-check"], models={"data": [INFO_Q8]})
        l_env, s_env = self.run_pair(
            ["--lane", "8", "--json", "lease-check"],
            models={"data": [INFO_Q8]},
            env_extra={"NANO_LEASE_END_MS": "123456789"},
        )
        self.assertPairPayloadIdentical(l_plain, s_plain)
        self.assertPairPayloadIdentical(l_env, s_env)
        self.assertEqual(post_reqs(l_plain["requests"]), post_reqs(l_env["requests"]))

        # Mixed 10-lane batch where lane 10 hits a lease-refusal HTTP 503
        tasks = [{"lane": i, "prompt": "lease-refused" if i == 10 else f"ok-{i}"} for i in range(1, 11)]
        live, staged = self.run_pair(["--batch"], stdin=json.dumps({"tasks": tasks}), models={"data": [INFO_Q8]})
        self.assertPairPayloadIdentical(live, staged, ordered=False)
        self.assertEqual(live["code"], 1)
        replies = json.loads(live["out"])["replies"]
        self.assertIn("Lease has 10.0 s left", replies[9]["error"])
        for i in range(9):
            self.assertEqual(replies[i]["text"], f"reply:ok-{i+1}")

        # Verify FastLease is strictly gated by M5N_FAST_ARENA in staged engine source
        eng_src = (STAGED_DIR / "vj_m5n_engine.cpp").read_text(encoding="utf-8")
        self.assertIn('#ifdef M5N_FAST_ARENA\n#include "tools/m5n/m5n_fast_lease.hpp"\n#endif', eng_src)
        self.assertNotIn("NANO_LEASE_END_MS", LIVE_CLIENT.__file__ and Path(LIVE_CLIENT.__file__).read_text())
        self.assertNotIn("NANO_LEASE_END_MS", Path(STAGED_CLIENT.__file__).read_text())
        self.assertNotIn("NANO_LEASE_END_MS", Path(LIVE_NANO.__file__).read_text())
        self.assertNotIn("NANO_LEASE_END_MS", Path(STAGED_NANO.__file__).read_text())

    # 8. HTTP error & response validation negative cases + oversize guard
    def test_http_errors_oversize_and_profile_mismatch(self):
        # Profile mismatch fails closed before any POST
        for info, args in ((INFO_Q8, ["--turbo", "x"]), (INFO_TURBO, ["x"])):
            live, staged = self.run_pair(args, models={"data": [info]})
            self.assertEqual((live["code"], staged["code"]), (2, 2))
            self.assertEqual(post_reqs(live["requests"]), [])
            self.assertEqual(post_reqs(staged["requests"]), [])

        # Unreachable ephemeral port (closed immediately)
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler) as tmp:
            dead_port = tmp.server_address[1]
        for mod, home in ((LIVE_CLIENT, self.live_home), (STAGED_CLIENT, self.staged_home)):
            code, out, err = run_client(mod, dead_port, home, self.cwd, ["--status"])
            self.assertEqual(code, 2)
            self.assertEqual(out, "")
            self.assertIn("unavailable", err.lower())

        # /v1/models non-200 & 404 & oversize response
        self.state["models_status"] = 503
        self.state["models_error"] = "loading"
        live, staged = self.run_pair(["--status"])
        self.assertEqual((live["code"], staged["code"]), (2, 2))
        self.assertIn("503", live["err"])
        self.assertIn("503", staged["err"])
        self.state["models_status"] = 200

        self.state["raw_response"] = b" " * (LIVE_CLIENT.LIMIT + 10)
        live, staged = self.run_pair(["--status"])
        self.assertEqual((live["code"], staged["code"]), (2, 2))
        self.assertIn("size", live["err"].lower())
        self.assertIn("size", staged["err"].lower())
        self.state["raw_response"] = None

        # Oversize POST request (>16 MiB) rejected before socket send
        huge = "A" * (LIVE_CLIENT.LIMIT + 64)
        for mod in (LIVE_CLIENT, STAGED_CLIENT):
            with patch.object(mod, "ROOT", ("127.0.0.1", self.port)), \
                    patch.object(http.client, "HTTPConnection", guarded_http_connection):
                with self.assertRaises(ValueError):
                    mod.request("/v1/chat/completions", {"text": huge})

        # Malformed /v1/chat/completions responses
        for bad_prompt in ("bad-model", "bad-finish", "bad-content", "missing-choices"):
            live, staged = self.run_pair(["--json", bad_prompt], models={"data": [INFO_Q8]})
            self.assertPairPayloadIdentical(live, staged)
            self.assertEqual(live["code"], 1)
            self.assertIn("error", json.loads(live["out"])["replies"][0])

    # 9. Malformed CLI & batch arguments
    def test_malformed_cli_and_batch_dispatch_nothing(self):
        t = {"lane": 1, "prompt": "ok"}
        bad_batches = [
            "{",
            json.dumps({"other": [t]}),
            json.dumps({"tasks": []}),
            json.dumps({"tasks": [t, t]}),
            json.dumps({"tasks": [{"lane": i, "prompt": "x"} for i in range(1, 12)]}),
            json.dumps({"tasks": [{"prompt": "x"}]}),
            json.dumps({"tasks": [{**t, "extra": 1}]}),
            json.dumps({"tasks": [{**t, "prompt": "   "}]}),
            *[json.dumps({"tasks": [{**t, "lane": bad}]}) for bad in (0, 11, -1, 1.0, True, "2")],
        ]
        for raw in bad_batches:
            live, staged = self.run_pair(["--batch"], stdin=raw, models={"data": [INFO_Q8]})
            self.assertEqual((live["code"], staged["code"]), (2, 2), f"raw={raw}")
            self.assertEqual(live["requests"], [])
            self.assertEqual(staged["requests"], [])

        for args in (
            ["--batch", "extra"],
            ["--batch", "--lane", "2"],
            ["--context", "-"],
            ["--max-tokens", "0", "x"],
            ["--max-tokens", "65537", "x"],
            ["--wait", "-1", "x"],
            ["--wait", "1801", "x"],
            ["--session", "   ", "x"],
        ):
            live, staged = self.run_pair(args, models={"data": [INFO_Q8]})
            self.assertEqual((live["code"], staged["code"]), (2, 2), f"args={args}")
            self.assertEqual(post_reqs(live["requests"]), [])
            self.assertEqual(post_reqs(staged["requests"]), [])

        # Empty context file
        empty_ctx = self.base / "empty.txt"
        empty_ctx.write_text("   \n\t ", encoding="utf-8")
        live, staged = self.run_pair(["--context", str(empty_ctx), "x"], models={"data": [INFO_Q8]})
        self.assertEqual((live["code"], staged["code"]), (2, 2))
        self.assertEqual(post_reqs(live["requests"]), [])
        self.assertEqual(post_reqs(staged["requests"]), [])

        # Staged-only --profile negative cases
        for args, stdin in (
            (["--profile", "fast", "--turbo", "x"], ""),
            (["--profile", "fast", "--lane", "5", "x"], ""),
            (["--profile", "fast", "--batch"], json.dumps({"tasks": [{"lane": i, "prompt": "x"} for i in range(1, 6)]})),
        ):
            code, _, _ = run_client(STAGED_CLIENT, self.port, self.staged_home, self.cwd, args, stdin=stdin)
            self.assertEqual(code, 2)

        # Invalid fast context_limits fail closed on staged client
        for bad_limits in (
            None, {}, {**INFO_FAST["context_limits"], "3": 1048576},
            {**INFO_FAST["context_limits"], "4": 262143},
            {**INFO_FAST["context_limits"], "4": 524289},
            {**INFO_FAST["context_limits"], "4": True},
        ):
            self.state["models_body"] = {"data": [{**INFO_FAST, "context_limits": bad_limits}]}
            self.state["requests"] = []
            code, _, _ = run_client(STAGED_CLIENT, self.port, self.staged_home, self.cwd, ["--profile", "fast", "x"])
            self.assertEqual(code, 2)
            self.assertEqual(post_reqs(self.state["requests"]), [])

    # 10. Server-side nano.py parity: legacy 8/10 models, Host/Origin 403, 404, 400, thinking close
    def test_nano_server_legacy_parity_and_thinking_close(self):
        # Legacy 8-lane (no --independent) and 10-lane q8/turbo (--independent)
        for opts in (
            ["--profile", "q8"],
            ["--profile", "turbo"],
            ["--independent", "--profile", "q8"],
            ["--independent", "--profile", "turbo"],
        ):
            l_addr, l_h, l_e = make_nano_handler(LIVE_NANO, opts)
            s_addr, s_h, s_e = make_nano_handler(STAGED_NANO, opts)
            self.assertEqual(l_addr, ("127.0.0.1", PRODUCTION_PORT))
            self.assertEqual(s_addr, ("127.0.0.1", PRODUCTION_PORT))
            l_h.path = s_h.path = "/v1/models"
            l_h.do_GET()
            s_h.do_GET()
            self.assertEqual(l_h.send.call_args.args, s_h.send.call_args.args)

            # Host/Origin rejection (403)
            for bad_headers in ({"Host": "evil.example:8137"}, {"Host": "127.0.0.1:8137", "Origin": "https://evil.example"}):
                l_h.headers = s_h.headers = bad_headers
                l_h.do_GET()
                s_h.do_GET()
                self.assertEqual(l_h.send.call_args.args[0], 403)
                self.assertEqual(l_h.send.call_args.args, s_h.send.call_args.args)
            l_h.headers = s_h.headers = {"Host": "127.0.0.1:8137"}

            # Unknown path (404)
            l_h.path = s_h.path = "/v1/unknown"
            l_h.do_GET()
            s_h.do_GET()
            self.assertEqual(l_h.send.call_args.args[0], 404)
            self.assertEqual(l_h.send.call_args.args, s_h.send.call_args.args)

            # Profile mismatch in POST body returns 400 before engine.run
            wrong = "turbo" if "q8" in opts else "q8"
            body = json.dumps({"nano_profile": wrong, "messages": [{"role": "user", "content": "q"}]}).encode()
            for h, eng in ((l_h, l_e), (s_h, s_e)):
                h.path = "/v1/chat/completions"
                h.rfile = io.BytesIO(body)
                h.headers["Content-Length"] = str(len(body))
                h.do_POST()
                self.assertEqual(h.send.call_args.args[0], 400)
                self.assertIn("profile", h.send.call_args.args[1]["error"]["message"])
                eng.run.assert_not_called()

        # Thinking close parity between live and staged nano.encode()
        tok = Mock(bos=1, eos=2, special={k: 10 + i for i, k in enumerate((
            "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
            "[INST]", "[/INST]", "[THINK]", "[/THINK]"))})
        tok.encode = lambda text: [99]
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "token_ids": [16, 50, 51]},
            {"role": "user", "content": LIVE_CLIENT.FINISH},
        ]
        l_ids = LIVE_NANO.encode(tok, msgs, "low")
        s_ids = STAGED_NANO.encode(tok, msgs, "low")
        self.assertEqual(l_ids, s_ids)
        self.assertEqual(l_ids[-8:], [16, 50, 51, 17, 2, 14, 99, 15])

        # Staged nano.encode() rejects malformed assistant token_ids (negative, >=262144, float, bool, non-list)
        for bad_ids in ([-1], [262144], [1.5], [True], "123"):
            bad_msgs = [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "", "token_ids": bad_ids},
                {"role": "user", "content": "next"},
            ]
            with self.assertRaises(ValueError, msg=f"bad_ids={bad_ids!r}"):
                STAGED_NANO.encode(tok, bad_msgs, "low")

        # Staged prefix path schema unchanged for legacy engine paths
        dummy_bin = self.base / "vj_m5n_engine"
        dummy_bin.write_bytes(b"dummy-engine")
        dummy_model = self.base / "model.gguf"
        dummy_model.write_bytes(b"dummy-model")
        self.assertEqual(
            LIVE_NANO.prefix_path(dummy_bin, dummy_model, 8),
            STAGED_NANO.prefix_path(dummy_bin, dummy_model, 8),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
