# SPDX-License-Identifier: AGPL-3.0-only
"""OpenAI-compatible loopback HTTP API regression suite (Acceptance #3).

Set VEGAJET_LIVE_URL=http://127.0.0.1:8000/v1 to run against the live Qwen4-35B-A3B server.
When VEGAJET_LIVE_URL is unset, runs as SYNTHETIC_HARNESS_SELFTEST against an in-process
loopback HTTP server (never counted as live hardware/model evidence).
"""
from __future__ import annotations

import concurrent.futures
import http.server
import json
import os
import socketserver
import threading
import time
from typing import Iterator

import httpx
import pytest


class _SyntheticOpenAIHandler(http.server.BaseHTTPRequestHandler):
    """Minimal loopback OpenAI-compatible server for offline harness self-testing ONLY."""

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
        elif self.path == "/v1/models":
            body = json.dumps({"object": "list", "data": [{"id": "qwen4-35b", "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            req = json.loads(self.rfile.read(length))
        except Exception:  # noqa: BLE001
            self.send_response(400)
            self.end_headers()
            return
        if req.get("model") != "qwen4-35b" or not isinstance(req.get("messages"), list) or not req["messages"]:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "invalid model or messages"}).encode())
            return

        last_user = req["messages"][-1]["content"]
        reply = f"ECHO:{last_user}"
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for ch in [reply[:5], reply[5:]]:
                    frame = {"choices": [{"index": 0, "delta": {"content": ch}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.01)
                done_frame = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                self.wfile.write(f"data: {json.dumps(done_frame)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except BrokenPipeError:
                return
        else:
            body = json.dumps({
                "id": "chatcmpl-selftest",
                "object": "chat.completion",
                "model": "qwen4-35b",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": reply, "reasoning_content": "step"},
                    "finish_reason": "stop",
                }],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


@pytest.fixture(scope="module")
def api_base() -> Iterator[tuple[str, bool]]:
    live = os.environ.get("VEGAJET_LIVE_URL")
    if live:
        yield live.rstrip("/"), True
        return
    srv = _ThreadedHTTPServer(("127.0.0.1", 0), _SyntheticOpenAIHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}/v1", False
    finally:
        srv.shutdown()
        srv.server_close()


def test_models_and_nonstream_vs_sse_agreement(api_base: tuple[str, bool]) -> None:
    base, _is_live = api_base
    r = httpx.get(f"{base}/models", timeout=15.0)
    assert r.status_code == 200
    ids = [m["id"] for m in r.json()["data"]]
    assert "qwen4-35b" in ids

    payload = {
        "model": "qwen4-35b",
        "messages": [{"role": "user", "content": "Reply with 42."}],
        "max_tokens": 32,
        "temperature": 0.0,
    }
    r_ns = httpx.post(f"{base}/chat/completions", json={**payload, "stream": False}, timeout=60.0)
    assert r_ns.status_code == 200
    ch = r_ns.json()["choices"][0]
    ns_text = ch["message"]["content"]
    assert ns_text.strip()
    assert ch["finish_reason"] in {"stop", "length"}

    chunks = []
    saw_done = False
    finish = None
    with httpx.stream("POST", f"{base}/chat/completions", json={**payload, "stream": True}, timeout=60.0) as rs:
        assert rs.status_code == 200
        for line in rs.iter_lines():
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                saw_done = True
                break
            ev = json.loads(body)
            d = ev["choices"][0]["delta"]
            if d.get("content"):
                chunks.append(d["content"])
            if ev["choices"][0].get("finish_reason"):
                finish = ev["choices"][0]["finish_reason"]
    assert saw_done
    assert finish in {"stop", "length"}
    assert "".join(chunks) == ns_text


def test_concurrent_distinct_clients_no_mixing(api_base: tuple[str, bool]) -> None:
    base, _ = api_base

    def call(tag: str) -> str:
        r = httpx.post(
            f"{base}/chat/completions",
            json={
                "model": "qwen4-35b",
                "messages": [{"role": "user", "content": f"Repeat token {tag}"}],
                "max_tokens": 24,
                "temperature": 0.0,
            },
            timeout=60.0,
        )
        assert r.status_code == 200
        return r.json()["choices"][0]["message"]["content"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(call, "ALPHA_111")
        f2 = ex.submit(call, "BETA_222")
        o1, o2 = f1.result(), f2.result()
    assert "ALPHA_111" in o1 and "BETA_222" not in o1
    assert "BETA_222" in o2 and "ALPHA_111" not in o2


def test_invalid_input_and_cancel_then_healthy(api_base: tuple[str, bool]) -> None:
    base, _ = api_base
    # Invalid model returns 4xx
    r_bad = httpx.post(
        f"{base}/chat/completions",
        json={"model": "nonexistent-model", "messages": [{"role": "user", "content": "hi"}]},
        timeout=15.0,
    )
    assert 400 <= r_bad.status_code < 500

    # Abruptly close a streaming request mid-flight
    with httpx.stream(
        "POST",
        f"{base}/chat/completions",
        json={"model": "qwen4-35b", "messages": [{"role": "user", "content": "cancel test"}], "stream": True},
        timeout=15.0,
    ) as rs:
        assert rs.status_code == 200
        for _ in rs.iter_lines():
            break

    # Next request must succeed cleanly
    r_ok = httpx.post(
        f"{base}/chat/completions",
        json={
            "model": "qwen4-35b",
            "messages": [
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "content": "Ack 1"},
                {"role": "user", "content": "Turn 2"},
            ],
            "max_tokens": 24,
            "temperature": 0.0,
        },
        timeout=60.0,
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["choices"][0]["message"]["content"].strip()
