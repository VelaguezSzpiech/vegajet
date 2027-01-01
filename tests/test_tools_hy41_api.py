#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""HY4 HTTP answer contract, with a CPU-only fake engine and deterministic parser."""
import ast
import contextlib
import io
import json
from pathlib import Path
import time
import types
import unittest
import uuid

# The production script starts a real engine at import time. Compile its actual
# Handler.answer method without running its startup, loading weights, or sockets.
SOURCE = Path(__file__).resolve().parents[1] / "tools/hy41/hy41_serve.py"
tree = ast.parse(SOURCE.read_text())
handler = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "Handler")
answer = next(x for x in handler.body if isinstance(x, ast.FunctionDef) and x.name == "answer")


class FakeEngine:
    def __init__(self, chunks):
        self.context = 100
        self.chunks = chunks
        self.requests = []
        self.closed = False

    def ask(self, ids, new, *args):
        self.requests.append(new)
        try:
            for tokens in self.chunks:
                yield ["TOK", "mock"] + [str(t) for t in tokens]
            yield ["END", "mock", "length", "0", "0", "0", "1"]
        finally:
            self.closed = True


class FakeParser:
    def __init__(self, tok, *_):
        self.calls = []
        self.tok = tok

    def feed(self, token):
        return [("content", self.tok.pieces[token])]

    def end(self):
        return []


class FakeHandler:
    def __init__(self):
        self.wfile = io.BytesIO()
        self.body = None

    def send_response(self, code):
        self.code = code

    def send_header(self, *_):
        pass

    def end_headers(self):
        pass

    def reply(self, code, body):
        self.code, self.body = code, body


class Bad(Exception):
    pass


class Hy41ApiTests(unittest.TestCase):
    def invoke(self, query, chunks, pieces, chat=False):
        engine = FakeEngine(chunks)
        env = dict(E=engine, Parser=FakeParser, T=types.SimpleNamespace(pieces=pieces, encode=lambda _: [1, 2]),
                   C=types.SimpleNamespace(render=lambda *_: "prompt"), NAME="mock", STOPS=[],
                   a=types.SimpleNamespace(no_drafts=False, prefix_ram=False), Bad=Bad,
                   time=time, uuid=uuid, json=json)
        exec(compile(ast.Module(body=[answer], type_ignores=[]), str(SOURCE), "exec"), env)
        fake = FakeHandler()
        with contextlib.redirect_stdout(io.StringIO()):
            env["answer"](fake, query, chat)
        return engine, fake

    def test_explicit_invalid_limit(self):
        for chat in (False, True):
            for key, value in (("max_tokens", 0), ("max_completion_tokens", 0), ("max_tokens", -1),
                               ("max_tokens", False), ("max_tokens", 1.5)):
                query = dict(messages=[{"role": "user", "content": "hi"}]) if chat else dict(prompt=[1, 2])
                query[key] = value
                with self.subTest(chat=chat, key=key, value=value), self.assertRaises(Bad):
                    self.invoke(query, [], {}, chat)

    def test_limit_precedence_and_context_clamp(self):
        base = dict(prompt=[1, 2], max_tokens=7, max_completion_tokens=3)
        engine, _ = self.invoke(base, [], {})
        self.assertEqual(engine.requests, [3])
        engine, _ = self.invoke(dict(base, max_completion_tokens=None), [], {})
        self.assertEqual(engine.requests, [7])
        engine, _ = self.invoke(dict(base, max_completion_tokens=1000), [], {})
        self.assertEqual(engine.requests, [98])
        with self.assertRaises(Bad):
            self.invoke(dict(base, max_completion_tokens=0), [], {})

    def test_stop_mid_batch_nonstream(self):
        # The token completing the delimiter counts as sampled; subsequent
        # tokens in the same verification batch must not enter IDs or usage.
        q = dict(prompt=[1, 2], max_tokens=10, stop="STOP", return_token_ids=True)
        for chunks in ([[10, 11, 12, 13, 14]], [[10, 11], [12, 13, 14]]):
            with self.subTest(chunks=chunks):
                engine, fake = self.invoke(q, chunks, {10: "hi", 11: "ST", 12: "OP", 13: "extra", 14: "output"})
                self.assertEqual(fake.body["choices"][0]["text"], "hi")
                self.assertEqual(fake.body["choices"][0]["finish_reason"], "stop")
                self.assertEqual(fake.body["token_ids"], [10, 11, 12])
                self.assertEqual(fake.body["usage"]["completion_tokens"], 3)
                self.assertEqual(fake.body["usage"]["total_tokens"], 5)
                self.assertTrue(engine.closed)

    def test_stop_mid_batch_stream_and_unmatched_control(self):
        q = dict(prompt=[1, 2], max_tokens=10, stop="STOP", stream=True)
        pieces = {10: "hi", 11: "ST", 12: "OP", 13: "extra"}
        _, fake = self.invoke(q, [[10, 11, 12, 13]], pieces)
        events = [json.loads(x[6:]) for x in fake.wfile.getvalue().decode().splitlines() if x.startswith("data: ") and x != "data: [DONE]"]
        self.assertEqual("".join(e["choices"][0]["text"] for e in events), "hi")
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 3)
        q["stop"] = "NEVER"
        q["stream"] = False
        _, fake = self.invoke(q, [[10, 11, 12, 13]], pieces)
        self.assertEqual(fake.body["choices"][0]["text"], "hiSTOPextra")
        self.assertEqual(fake.body["usage"]["completion_tokens"], 4)
        self.assertEqual(fake.body["choices"][0]["finish_reason"], "length")


if __name__ == "__main__":
    unittest.main()
