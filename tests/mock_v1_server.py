# SPDX-License-Identifier: AGPL-3.0-only
"""In-process OpenAI-compatible mock used by the CPU-only eval/client tests.

It mirrors the routes and response fields of ``core/server.cpp`` closely
enough to exercise request building, SSE parsing and grading without a GPU or
the C++ build.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def echo_responder(payload):
    messages = payload.get("messages") or [{}]
    return "echo:" + str(messages[-1].get("content", ""))


def _json_bytes(value):
    return json.dumps(value).encode("utf-8")


class MockV1Server:
    def __init__(self, responder=None, model="vegajet-mock"):
        self.responder = responder or echo_responder
        self.model = model
        self.requests = []
        self.headers_seen = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "vegajet-mock/0.1"
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                pass

            def _send(self, status, body, ctype="application/json"):
                payload = body if isinstance(body, bytes) else _json_bytes(body)
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)

            def _error(self, status, message):
                self._send(
                    status,
                    {"error": {"message": message, "type": "invalid_request_error", "param": None, "code": None}},
                )

            def do_GET(self):
                owner.headers_seen.append(dict(self.headers))
                if self.path == "/health":
                    self._send(200, {"status": "ok", "model": owner.model, "in_flight": 0, "max_queue": 16})
                elif self.path == "/v1/models":
                    self._send(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": owner.model,
                                    "object": "model",
                                    "created": 1700000000,
                                    "owned_by": "vegajet",
                                    "context_length": 4096,
                                }
                            ],
                        },
                    )
                elif self.path == "/metrics":
                    self._send(200, b"vegajet_requests_total 0\n", "text/plain; version=0.0.4")
                else:
                    self._error(404, "not found")

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                owner.headers_seen.append(dict(self.headers))
                try:
                    payload = json.loads(raw)
                except ValueError:
                    self._error(400, "request body must be JSON")
                    return
                owner.requests.append((self.path, payload))
                messages = payload.get("messages")
                if not isinstance(messages, list) or not messages:
                    self._error(400, "'messages' must be a non-empty array")
                    return
                reply = owner.responder(payload)
                if isinstance(reply, dict):
                    content = reply.get("content", "")
                    finish = reply.get("finish_reason", "stop")
                else:
                    content = str(reply)
                    finish = "stop"
                if self.path == "/v1/messages":
                    self._send(
                        200,
                        {
                            "id": "msg_mock",
                            "type": "message",
                            "role": "assistant",
                            "model": owner.model,
                            "content": [{"type": "text", "text": content}],
                            "stop_reason": "end_turn",
                            "usage": {"input_tokens": 1, "output_tokens": 1},
                        },
                    )
                    return
                if self.path != "/v1/chat/completions":
                    self._error(404, "not found")
                    return
                if payload.get("stream"):
                    self._stream(content, finish, bool((payload.get("stream_options") or {}).get("include_usage")))
                    return
                self._send(
                    200,
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": payload.get("model", owner.model),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": finish,
                            }
                        ],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                        "timings": {
                            "prefill_ms": 0.1,
                            "decode_ms": 0.2,
                            "prompt_tok_per_s": 30000.0,
                            "decode_tok_per_s": 10000.0,
                        },
                    },
                )

            def _stream(self, content, finish, include_usage):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def chunk(delta, finish_reason):
                    return {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": owner.model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                    }

                events = [chunk({"role": "assistant", "content": ""}, None)]
                for start in range(0, len(content), 4):
                    events.append(chunk({"content": content[start : start + 4]}, None))
                events.append(chunk({}, finish))
                if include_usage:
                    events.append(
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": owner.model,
                            "choices": [],
                            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                        }
                    )
                for event in events:
                    self.wfile.write(b"data: " + _json_bytes(event) + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._handler = Handler
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self._thread = None

    @property
    def base_url(self):
        host, port = self.httpd.server_address[:2]
        return "http://%s:%d" % (host, port)

    def __enter__(self):
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread:
            self._thread.join(timeout=2.0)
        return False
