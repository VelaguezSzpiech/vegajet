#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only real socket checks against the production CLI's mock server."""
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

BINARY = str(Path(sys.argv.pop(1)).resolve())


class AuthTest(unittest.TestCase):
    def start_server(self, key=None, config=False):
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        env = {k: v for k, v in os.environ.items() if not k.startswith("VEGAJET_")}
        args = [BINARY, "serve", "--mock", "--port", str(port)]
        if config:
            # Keep all generated data inside the build tree.
            temp = tempfile.TemporaryDirectory(prefix="infra-auth-", dir=".")
            self.addCleanup(temp.cleanup)
            path = Path(temp.name) / "server.toml"
            path.write_text('api_key = "file-key"\n', encoding="utf-8")
            args += ["--config", str(path)]
        if key is not None:
            env["VEGAJET_API_KEY"] = key
        process = subprocess.Popen(args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        def cleanup():
            process.send_signal(signal.SIGTERM)
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                self.fail("server did not stop after SIGTERM")
        self.addCleanup(cleanup)
        for _ in range(150):
            if process.poll() is not None:
                assert process.stderr is not None
                self.fail("server exited: " + process.stderr.read().decode())
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    # Observe the real listener, not only the struct's default.
                    listeners = Path(f"/proc/{process.pid}/net/tcp").read_text().splitlines()[1:]
                    local = [row.split()[1] for row in listeners
                             if row.split()[3] == "0A" and row.split()[1].endswith(f":{port:04X}")]
                    self.assertEqual(local, [f"0100007F:{port:04X}"])
                    return port
            except OSError:
                time.sleep(0.02)
        self.fail("server did not listen")

    def request(self, port, path, headers=(), method="GET", body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        self.addCleanup(c.close)
        c.putrequest(method, path)
        for name, value in headers:
            c.putheader(name, value)
        if body is not None:
            c.putheader("Content-Length", str(len(body)))
        c.endheaders(body)
        response = c.getresponse()
        return response.status, response.read(), response.getheader("WWW-Authenticate")

    def test_auth_all_routes_and_header_case(self):
        port = self.start_server("env-key", config=True)
        for path in ("/health", "/v1/models", "/v1/chat/completions", "/v1/messages", "/metrics"):
            for headers in ((), (("Authorization", "Bearer wrong"),),
                            (("Authorization", "Bearer file-key"),),
                            (("Authorization", "Bearer env-key"), ("Authorization", "Bearer env-key"))):
                status, body, challenge = self.request(port, path, headers)
                self.assertEqual(status, 401)
                self.assertEqual(json.loads(body)["error"]["code"], "VJ_UNAUTHORIZED")
                self.assertEqual(challenge, "Bearer")
        for path in ("/health", "/v1/models"):
            self.assertEqual(self.request(port, path, (("aUtHoRiZaTiOn", "Bearer env-key"),))[0], 200)
        status, body, _ = self.request(port, "/v1/chat/completions",
            (("Authorization", "Bearer env-key"), ("Content-Type", "application/json")), "POST",
            b'{"messages":[{"role":"user","content":"Hi"}],"max_tokens":8}')
        self.assertEqual(status, 200, body)

    def test_config_key_and_no_auth_default(self):
        port = self.start_server(config=True)
        self.assertEqual(self.request(port, "/health")[0], 401)
        self.assertEqual(self.request(port, "/health", (("Authorization", "Bearer file-key"),))[0], 200)
        unprotected = self.start_server()
        self.assertEqual(self.request(unprotected, "/health")[0], 200)

    def test_lan_requires_cli_opt_in(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("VEGAJET_")}
        env["VEGAJET_HOST"] = "0.0.0.0"
        result = subprocess.run([BINARY, "serve", "--mock"], env=env, capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"explicit --host 0.0.0.0", result.stderr)


if __name__ == "__main__":
    unittest.main()
