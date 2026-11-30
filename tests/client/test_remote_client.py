# SPDX-License-Identifier: AGPL-3.0-only
"""CPU test for the portable remote-node client (`vegajet-remote`, `vegajet.exe` on Windows).

Runs the built binary against tests/mock_v1_server.py, so the HTTP framing, SSE streaming and argument
handling are exercised without a GPU, a model or a VegaJet engine. Registered as ctest `test_remote_client`
on Linux; the Windows CI job invokes the same file with the .exe to cover the Winsock path.

usage: python3 tests/client/test_remote_client.py path/to/vegajet_remote
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import socketserver
import subprocess
import sys
import threading
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.mock_v1_server import MockV1Server  # noqa: E402  (path set above)

BINARY = ""


def run(*args, input_text=None, env_extra=None, timeout=60):
    assert BINARY, "test_remote_client.py needs the binary path (see main())"
    env = dict(os.environ)
    env.pop("VEGAJET_API_KEY", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [BINARY] + list(args),
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
    )


def header(headers, name):
    for key, value in headers.items():
        if key.lower() == name.lower():
            return value
    return None


def free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class _ChunkedHandler(socketserver.BaseRequestHandler):
    """Answers any request with a chunked body: the shape a reverse proxy may re-frame an SSE stream into."""

    BODY = b'{"status":"ok","model":"chunked","in_flight":0,"max_queue":1}'

    def handle(self):
        self.request.recv(65536)
        self.request.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n"
            b"Connection: close\r\n\r\n"
        )
        for start in range(0, len(self.BODY), 17):
            piece = self.BODY[start : start + 17]
            self.request.sendall(b"%x\r\n" % len(piece) + piece + b"\r\n")
        self.request.sendall(b"0\r\n\r\n")


@contextlib.contextmanager
def chunked_server():
    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = Server(("127.0.0.1", 0), _ChunkedHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d" % server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@contextlib.contextmanager
def fixed_server(status, body, reason="Error", ctype="application/json"):
    """A one-shot server with a fixed status/body, for error-path tests."""

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.recv(65536)
            self.request.sendall(
                b"HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %d\r\nConnection: close\r\n\r\n"
                % (status, reason.encode(), ctype.encode(), len(body))
                + body
            )

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d" % server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class RemoteClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = MockV1Server()
        cls.server.__enter__()
        cls.base = cls.server.base_url
        cls.model = cls.server.model

    @classmethod
    def tearDownClass(cls):
        cls.server.__exit__(None, None, None)

    def setUp(self):
        self.server.requests.clear()
        self.server.headers_seen.clear()

    def test_health(self):
        result = run("health", "--node", self.base)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)
        self.assertIn(self.model, result.stdout)
        self.assertIn("max_queue", result.stdout)

    def test_health_json_passthrough(self):
        result = run("health", "--node", self.base, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["max_queue"], 16)

    def test_models(self):
        result = run("models", "--node", self.base)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(self.model, result.stdout)
        self.assertIn("ctx=4096", result.stdout)

    def test_status(self):
        result = run("status", "--node", self.base)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(self.base, result.stdout)
        self.assertIn("ok", result.stdout)
        self.assertIn("auth      none", result.stdout)
        self.assertIn("vegajet-remote", result.stdout)
        self.assertIn("context", result.stdout)

    def test_chat_once_streams_to_stdout(self):
        result = run("chat", "--node", self.base, "--once", "hi")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "echo:hi")
        self.assertTrue(self.server.requests, "the client sent no chat request")
        path, payload = self.server.requests[-1]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertIs(payload.get("stream"), True)
        self.assertEqual(payload["messages"][-1], {"role": "user", "content": "hi"})
        self.assertEqual(payload["model"], self.model)

    def test_chat_reads_multiple_turns_from_stdin(self):
        result = run("chat", "--node", self.base, input_text="one\ntwo\n\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("echo:one", result.stdout)
        self.assertIn("echo:two", result.stdout)
        _, payload = self.server.requests[-1]
        roles = [message["role"] for message in payload["messages"]]
        self.assertEqual(roles, ["user", "assistant", "user"])

    def test_chat_sends_the_key_from_the_environment(self):
        result = run("chat", "--node", self.base, "--once", "hi", env_extra={"VEGAJET_API_KEY": "sk-env"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(header(self.server.headers_seen[-1], "Authorization"), "Bearer sk-env")
        self.assertNotIn("warning:", result.stderr)

    def test_api_key_flag_is_sent_with_a_warning(self):
        result = run("health", "--node", self.base, "--api-key", "sk-flag")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(header(self.server.headers_seen[-1], "Authorization"), "Bearer sk-flag")
        self.assertIn("warning:", result.stderr)

    def test_custom_api_key_env_name(self):
        result = run(
            "models", "--node", self.base, "--api-key-env", "VJ_TEST_KEY", env_extra={"VJ_TEST_KEY": "sk-custom"}
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(header(self.server.headers_seen[-1], "Authorization"), "Bearer sk-custom")

    def test_chunked_response_is_decoded(self):
        with chunked_server() as base:
            result = run("health", "--node", base, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["model"], "chunked")

    def test_http_error_uses_the_server_message_and_key_hint(self):
        body = b'{"error":{"message":"missing bearer token","type":"invalid_request_error"}}'
        with fixed_server(401, body, "Unauthorized") as base:
            result = run("health", "--node", base)
        self.assertEqual(result.returncode, 1)
        self.assertIn("HTTP 401", result.stderr)
        self.assertIn("missing bearer token", result.stderr)
        self.assertIn("VEGAJET_API_KEY", result.stderr)

    def test_stream_error_event_fails_the_turn(self):
        body = b'data: {"error":{"message":"boom"}}\n\ndata: [DONE]\n\n'
        with fixed_server(200, body, "OK", "text/event-stream") as base:
            result = run("chat", "--node", base, "--once", "hi")
        self.assertEqual(result.returncode, 1)
        self.assertIn("stream error: boom", result.stderr)

    def test_https_is_rejected_not_downgraded(self):
        result = run("health", "--node", "https://example.invalid")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("reverse proxy", result.stderr)
        self.assertNotIn("vegajet", result.stdout.lower())

    def test_version_and_help(self):
        version = run("--version")
        self.assertEqual(version.returncode, 0, version.stderr)
        self.assertIn("vegajet-remote", version.stdout)
        self.assertIn("0.1.0", version.stdout)
        help_text = run("--help")
        self.assertEqual(help_text.returncode, 0, help_text.stderr)
        self.assertIn("usage:", help_text.stdout)

    def test_unknown_command_is_a_usage_error(self):
        result = run("frobnicate")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown command", result.stderr)

    def test_unreachable_node_reports_connect_error(self):
        result = run("health", "--node", "http://127.0.0.1:%d" % free_port(), "--timeout", "2000")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("cannot connect", result.stderr)


def main():
    global BINARY
    argv = sys.argv[1:]
    BINARY = argv[0] if argv else os.environ.get("VEGAJET_REMOTE_BIN")
    if not BINARY:
        sys.stderr.write("usage: test_remote_client.py <path-to-vegajet-remote>\n")
        return 2
    BINARY = os.path.abspath(BINARY)
    if not os.path.exists(BINARY):
        sys.stderr.write("binary not found: %s\n" % BINARY)
        return 2
    sys.argv = [argv[0] if argv else sys.argv[0]]
    result = unittest.main(exit=False, verbosity=2)
    return 0 if result.result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
