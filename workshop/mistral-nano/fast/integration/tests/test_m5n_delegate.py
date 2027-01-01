#!/usr/bin/env python3
"""CPU-only tests for the coordinator CLI. Never bind or contact the production port."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/m5n"))
import nano_delegate as client
import nano

INFO = {"id": client.MODEL, "context_length": 250880, "profile": "q8",
        "lanes": 10, "independent": True}


FAST = {"id": client.MODEL, "profile": "fast", "lanes": 4, "independent": True,
        "context_limits": {"1": 1048576, "2": 1048576, "3": 524288, "4": 262144}}


class ProfileContract(unittest.TestCase):
    """Run the real argument parser and HTTP handlers without a model or sockets."""

    def handler(self, options):
        engine = Mock(room=250880, archive=None, lock=threading.Lock(), wait={})
        engine.p.wait.return_value = engine.p.poll.return_value = 0
        captured = []

        class Capture:
            def __init__(self, address, handler):
                captured.append(handler)
                raise KeyboardInterrupt

        with patch.object(sys, "argv", ["nano.py", "serve", "--swarm", "--model", __file__, *options]), \
                patch.object(nano, "Engine", return_value=engine), patch.object(nano, "Tekken"), \
                patch.object(nano.http.server, "ThreadingHTTPServer", Capture), \
                patch.object(nano.signal, "signal"), contextlib.redirect_stdout(io.StringIO()):
            nano.main()
        handler = object.__new__(captured[0])
        handler.headers = {"Host": "127.0.0.1:8137"}
        handler.send = Mock()
        handler.path = "/v1/models"
        handler.do_GET()
        return handler, engine

    def test_published_profiles_and_restart_mismatch(self):
        for profile in ("q8", "turbo"):
            handler, engine = self.handler(["--independent", "--profile", profile])
            status, data = handler.send.call_args.args
            self.assertEqual(status, 200)
            with patch.object(client, "request", return_value=data):
                self.assertEqual(client.ready()["profile"], profile)
            # A server switch after discovery must fail before inference.
            wrong = "q8" if profile == "turbo" else "turbo"
            body = json.dumps({"nano_profile": wrong, "messages": [
                {"role": "user", "content": "question"}]}).encode()
            handler.path = "/v1/chat/completions"
            handler.rfile = io.BytesIO(body)
            handler.headers["Content-Length"] = str(len(body))
            handler.do_POST()
            status, data = handler.send.call_args.args
            self.assertEqual(status, 400)
            self.assertIn("profile", data["error"]["message"])
            engine.run.assert_not_called()
        legacy, _ = self.handler([])
        with patch.object(client, "request", return_value=legacy.send.call_args.args[1]):
            with self.assertRaises(RuntimeError):
                client.ready()


class Delegation(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.home = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.dict(os.environ, HOME=str(self.home)))
        self.requests = []
        self.server = INFO.copy()
        self.barrier = None
        stack.enter_context(patch.object(client, "request", self.request))

    def request(self, path, payload=None):
        if path == "/v1/models":
            return {"data": [self.server]}
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(payload["nano_profile"], self.server["profile"])
        self.assertEqual(payload["reasoning_effort"], "low")
        self.requests.append(payload)
        if self.barrier:
            self.barrier.wait(timeout=5)
        text = payload["messages"][-1]["content"]
        if text == client.FINISH:
            before = payload["messages"][-3]["content"]
            if before == "retry fails":
                raise RuntimeError("HTTP 400")
            text = "blank" if before == "blank" else "after thinking"
        if text == "fail":
            raise RuntimeError("HTTP 503")
        answer = {"content": "" if text in ("blank", "capped", "retry fails") else "answer " + text,
                  "reasoning_content": "private text", "token_ids": [123, 456]}
        return {"model": client.MODEL, "choices": [{"message": answer,
                "finish_reason": "length" if text in ("blank", "capped", "retry fails", "partial") else "stop"}],
                "timings": {"prefill_ms": 4}, "usage": {"completion_tokens": 2}}

    def invoke(self, *args, stdin="", code=0):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(sys, "stdin", io.StringIO(stdin)), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            status = client.main(args)
        self.assertEqual(status, code, err.getvalue())
        return out.getvalue(), err.getvalue()

    def test_preflight_has_no_side_effects_and_rejects_the_legacy_service(self):
        self.assertEqual(json.loads(self.invoke("--status")[0])["lanes"], 10)
        self.invoke("--status", "--turbo", code=1)
        self.invoke("--turbo", "material", code=2)
        for override in ({"id": "other"}, {"lanes": 8}, {"independent": False},
                         {"context_length": 8192}, {"profile": None}):
            self.server = {**INFO, **override}
            self.invoke("material", code=2)
        self.server = {**INFO, "profile": "turbo"}
        self.invoke("material", code=2)
        self.assertFalse(self.requests)
        self.invoke("--turbo", "material")
        self.assertEqual(self.requests[0]["nano_profile"], "turbo")
        self.assertEqual(list(self.home.iterdir()), [])

    def test_fast_profile_per_completion_and_width(self):
        for profile in ("fast", "fast-turbo"):
            self.server = {**FAST, "profile": profile}
            args = ["--profile", profile]
            self.assertEqual(json.loads(self.invoke(*args, "--status")[0])["context_limits"], FAST["context_limits"])
            for width, limit in FAST["context_limits"].items():
                tasks = [{"lane": i, "prompt": "work"} for i in range(int(width), 0, -1)]
                self.barrier = threading.Barrier(len(tasks))
                out, _ = self.invoke(*args, "--batch", stdin=json.dumps({"tasks": tasks}))
                self.assertEqual(json.loads(out)["context_length"], limit)
                self.assertEqual([r["lane"] for r in json.loads(out)["replies"]], [t["lane"] for t in tasks])
            self.barrier = None
            self.invoke(*args, "--session", "same", "first")
            self.assertEqual(len(self.requests[-1]["messages"]), 2)
            self.invoke(*args, "--session", "same", "again")
            self.assertEqual(len(self.requests[-1]["messages"]), 4)

    def test_fast_fails_closed_before_dispatch(self):
        self.server = FAST.copy()
        self.invoke("--profile", "fast-turbo", "--status", code=1)
        for args in ([], ["--turbo"], ["--profile", "fast-turbo"], ["--profile", "fast", "--lane", "5"]):
            self.invoke(*args, "prompt", code=2)
        tasks = [{"lane": i, "prompt": "x"} for i in range(1, 6)]
        _, err = self.invoke("--profile", "fast", "--batch", stdin=json.dumps({"tasks": tasks}), code=2)
        self.assertIn("1 to 4", err)
        for limits in (None, {}, {**FAST["context_limits"], "3": 1048576},
                       {**FAST["context_limits"], "4": True}, {**FAST["context_limits"], "2": "1048576"}):
            self.server = {**FAST, "context_limits": limits}
            self.invoke("--profile", "fast", "x", code=2)
        self.assertFalse(self.requests)

    def test_all_ten_parallel_in_input_order_with_one_shared_file(self):
        common = ("no $expansion or 'evaluation' " * 9000) + "\n"
        source = self.home / "a file.txt"
        source.write_text(common, encoding="utf-8")
        tasks = [{"lane": i, "prompt": f"Task {i}"} for i in range(10, 0, -1)]
        self.barrier = threading.Barrier(10)
        out, _ = self.invoke("--batch", "--context", str(source), stdin=json.dumps({"tasks": tasks}))
        replies = json.loads(out)["replies"]
        self.assertEqual([r["lane"] for r in replies], list(range(10, 0, -1)))
        for task, r in zip(tasks, replies):
            self.assertEqual(r["text"], "answer " + common + "\n\n" + task["prompt"])
        self.assertNotIn("private text", out)
        self.assertNotIn("token_ids", out)

    def test_only_completed_visible_turns_are_saved(self):
        session = ["--session", "../../not-a-path", "--lane", "3"]
        self.invoke(*session, "first")
        path = client.session_dir(session[1], "q8") / "3.json"
        original = path.read_bytes()
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertTrue(path.is_relative_to(self.home))
        self.assertNotIn(b"private text", original)
        self.assertNotIn(b"token_ids", original)
        for prompt in ("fail", "partial", "blank"):
            out, err = self.invoke(*session, prompt, code=1)
            self.assertTrue(err)
            self.assertEqual(path.read_bytes(), original)
            if prompt == "partial":
                self.assertIn("answer partial", out)
        self.invoke(*session, "next")
        self.assertEqual(self.requests[-1]["messages"][1:-1], json.loads(original))
        self.invoke("--session", session[1], "lane one")
        self.assertEqual(len(self.requests[-1]["messages"]), 2)
        self.server["profile"] = "turbo"
        self.invoke("--turbo", *session, "different profile")
        self.assertEqual(len(self.requests[-1]["messages"]), 2)
        with patch.object(os, "getcwd", return_value="/another/project"):
            self.assertNotEqual(path.parent, client.session_dir(session[1], "q8"))

    def test_capped_reasoning_is_closed_and_answered(self):
        session = ["--session", "cap", "--json"]
        reply = json.loads(self.invoke(*session, "capped")[0])["replies"][0]
        self.assertEqual((reply["text"], reply["finish_reason"]), ("answer after thinking", "stop"))
        self.assertTrue(reply["thinking_capped"])
        first, second = self.requests
        self.assertEqual(first["max_completion_tokens"], client.BUDGET)
        self.assertEqual(second["max_completion_tokens"], client.FINISH_BUDGET)
        self.assertEqual(second["messages"][:-2], first["messages"])
        self.assertEqual(second["messages"][-2], {"role": "assistant", "content": "", "token_ids": [123, 456]})
        saved = (client.session_dir("cap", "q8") / "1.json").read_text()
        self.assertEqual([t["content"] for t in json.loads(saved)], ["capped", "answer after thinking"])
        reply = json.loads(self.invoke(*session, "retry fails", code=1)[0])["replies"][0]
        self.assertIn("No visible", reply["error"])
        self.assertIn("400", reply["retry_error"])
        self.requests.clear()
        self.invoke("--max-tokens", "800", "capped")
        self.assertEqual([r["max_completion_tokens"] for r in self.requests], [800, 800])
        self.invoke("--max-tokens", str(client.BUDGET_MAX), "ok")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            client.main(["--max-tokens", str(client.BUDGET_MAX + 1), "ok"])

    def test_server_closes_an_unfinished_thought(self):
        tok = Mock(bos=1, eos=2, special={k: 10 + i for i, k in enumerate((
            "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
            "[INST]", "[/INST]", "[THINK]", "[/THINK]"))})
        tok.encode = lambda text: [99]
        ids = nano.encode(tok, [{"role": "user", "content": "q"},
                                {"role": "assistant", "content": "", "token_ids": [16, 50, 51]},
                                {"role": "user", "content": client.FINISH}], "low")
        self.assertEqual(ids[-8:], [16, 50, 51, 17, 2, 14, 99, 15])

    def test_lock_conflict_is_local_to_one_lane(self):
        directory = client.session_dir("batch", "q8")
        with client.history(directory, 1):
            batch = {"tasks": [{"lane": i, "prompt": "go"} for i in (1, 2)]}
            out, _ = self.invoke("--session", "batch", "--batch", stdin=json.dumps(batch), code=1)
            a, b = json.loads(out)["replies"]
            self.assertIn("already in use", a["error"])
            self.assertEqual(b["text"], "answer go")
            self.assertEqual(len(self.requests), 1)

    def test_malformed_batches_dispatch_nothing(self):
        t = {"lane": 1, "prompt": "ok"}
        for tasks in ([], [t, t], [t] * 11, [t, {"prompt": "x"}], [{**t, "extra": 1}],
                      [{**t, "prompt": "  "}], *[[{**t, "lane": x}] for x in (0, 11, 1.0, True, "2")]):
            self.invoke("--batch", stdin=json.dumps({"tasks": tasks}), code=2)
        self.invoke("--batch", stdin="{", code=2)
        self.assertFalse(self.requests)

    def test_plain_stdin_and_literal_prompts(self):
        literal = "-$HOME $(echo bad) 'test'\nnext"
        self.invoke(stdin=literal)
        self.invoke("--", literal)
        self.invoke("--context", "-", "--max-tokens", "800", "explain", stdin=literal)
        for request in self.requests[:2]:
            self.assertEqual(request["messages"][-1]["content"], literal)
        self.assertEqual(self.requests[-1]["messages"][-1]["content"], literal + "\n\nexplain")
        self.assertEqual(self.requests[-1]["max_completion_tokens"], 800)

    def test_mixed_success_returns_usable_replies_and_nonzero(self):
        tasks = [{"lane": i, "prompt": text} for i, text in enumerate(("good", "fail", "blank", "partial"), 1)]
        out, _ = self.invoke("--batch", "--session", "mixed", stdin=json.dumps({"tasks": tasks}), code=1)
        good, bad, empty, capped = json.loads(out)["replies"]
        self.assertEqual(good["text"], "answer good")
        self.assertIn("503", bad["error"])
        self.assertIn("No visible", empty["error"])
        self.assertEqual(capped["finish_reason"], "length")
        self.assertEqual([p.name for p in client.session_dir("mixed", "q8").glob("*.json")], ["1.json"])


if __name__ == "__main__":
    unittest.main()
