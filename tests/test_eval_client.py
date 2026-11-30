# SPDX-License-Identifier: AGPL-3.0-only
"""CPU tests for the MIT Python client and the VJ-221 SDK artifacts."""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CLIENTS = os.path.join(ROOT, "clients", "python")
for path in (ROOT, HERE, CLIENTS):
    if path not in sys.path:
        sys.path.insert(0, path)

from vegajet_client import Client, VegaJetError  # noqa: E402
from mock_v1_server import MockV1Server  # noqa: E402


def read(relative):
    with open(os.path.join(ROOT, relative), encoding="utf-8") as handle:
        return handle.read()


class ClientTest(unittest.TestCase):
    def test_health_models_and_chat(self):
        with MockV1Server() as server:
            client = Client(server.base_url, model="vegajet-mock")
            self.assertEqual(client.health()["status"], "ok")
            models = client.models()
            self.assertEqual(models["data"][0]["id"], "vegajet-mock")
            self.assertEqual(models["data"][0]["context_length"], 4096)
            data = client.chat("hello", max_tokens=8)
            self.assertEqual(data["object"], "chat.completion")
            self.assertEqual(data["choices"][0]["message"]["content"], "echo:hello")
            self.assertEqual(client.chat_text([{"role": "user", "content": "world"}]), "echo:world")

    def test_completions_shim(self):
        with MockV1Server() as server:
            result = Client(server.base_url).completions("legacy", max_tokens=4)
        self.assertEqual(result["object"], "text_completion")
        self.assertEqual(result["choices"][0]["text"], "echo:legacy")
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")
        self.assertEqual(result["usage"]["total_tokens"], 5)

    def test_streaming_sse(self):
        with MockV1Server() as server:
            client = Client(server.base_url)
            self.assertEqual("".join(client.stream_text("hello")), "echo:hello")
            chunks = list(client.stream_chat("hello", include_usage=True))
        self.assertTrue(chunks[-1]["choices"] == [])
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 2)
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")

    def test_http_error_is_structured(self):
        with MockV1Server() as server:
            client = Client(server.base_url)
            with self.assertRaises(VegaJetError) as caught:
                client.chat([])
        self.assertEqual(caught.exception.status, 400)
        self.assertIn("messages", str(caught.exception))

    def test_transport_error(self):
        with self.assertRaises(VegaJetError):
            Client("http://127.0.0.1:1", timeout=0.5).health()

    def test_bearer_header(self):
        with MockV1Server() as server:
            Client(server.base_url, api_key="test-key").models()
            headers = server.headers_seen[-1]
        self.assertEqual(headers.get("Authorization"), "Bearer test-key")

    def test_base_url_with_v1_suffix(self):
        with MockV1Server() as server:
            client = Client(server.base_url + "/v1")
            self.assertEqual(client.api_root, server.base_url + "/v1")
            self.assertEqual(client.health()["model"], "vegajet-mock")


class SpecArtifactsTest(unittest.TestCase):
    def test_openapi_shape(self):
        text = read("docs/api/openapi.yaml")
        self.assertIn("openapi: 3.1.0", text)
        for path in ("/health", "/v1/models", "/v1/chat/completions", "/v1/messages", "/metrics"):
            self.assertIn("  %s:" % path, text)
        self.assertNotIn("  /v1/completions:", text)
        self.assertNotIn("  /v1/embeddings:", text)
        self.assertIn("text/event-stream", text)
        self.assertIn("ChatCompletionRequest", text)
        try:
            import yaml  # optional validator; not a repository dependency
        except ImportError:
            yaml = None
        if yaml is not None:
            document = yaml.safe_load(text)
            self.assertEqual(document["openapi"], "3.1.0")
            self.assertIn("/v1/chat/completions", document["paths"])
            self.assertIn("post", document["paths"]["/v1/chat/completions"])
            self.assertIn("ChatCompletionRequest", document["components"]["schemas"])

    def test_client_is_mit(self):
        license_text = read("clients/python/LICENSE")
        self.assertIn("MIT License", license_text)
        for relative in ("clients/python/vegajet_client/__init__.py", "clients/python/vegajet_client/client.py"):
            self.assertIn("SPDX-License-Identifier: MIT", read(relative))

    def test_c_abi_draft_header(self):
        header = read("include/vegajet/c_api.h")
        self.assertIn("DRAFT", header)
        self.assertIn("extern \"C\"", header)
        self.assertIn("VJ_API_VERSION", header)
        for symbol in ("vj_open", "vj_plan", "vj_load", "vj_generate", "vj_kv_reset", "vj_close"):
            self.assertIn(symbol, header)
        self.assertIn("SPDX-License-Identifier: AGPL-3.0-only", header)

    def test_router_recipes(self):
        recipes = read("docs/api/ROUTER_RECIPES.md")
        for name in ("LiteLLM", "OpenWebUI", "Continue"):
            self.assertIn(name, recipes)
        self.assertIn("/v1/chat/completions", recipes)
        self.assertIn("127.0.0.1:8080", recipes)


if __name__ == "__main__":
    unittest.main()
