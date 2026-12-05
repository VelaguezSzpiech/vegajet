# SPDX-License-Identifier: AGPL-3.0-only
"""VJ-221 router recipes: config shape + request replay against the mock.

Every file under docs/api/recipes is parsed and checked against the real
routes in docs/api/openapi.yaml and the model id the MIT client defaults to.
The curl recipe is executed request-by-request (stdlib urllib, no curl binary)
against tests/mock_v1_server.py. The OpenAI/Anthropic SDK scripts run only
when those packages are importable; otherwise the test is skipped loudly.
"""

import importlib.util
import json
import os
import shlex
import subprocess
import sys
import unittest
import urllib.request
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RECIPES = os.path.join(ROOT, "docs", "api", "recipes")
for path in (ROOT, os.path.join(ROOT, "tests"), os.path.join(ROOT, "clients", "python")):
    if path not in sys.path:
        sys.path.insert(0, path)

from mock_v1_server import MockV1Server  # noqa: E402
from vegajet_client import DEFAULT_MODEL  # noqa: E402

try:
    import yaml
except ImportError:  # PyYAML is not a repository dependency
    yaml = None


def read(relative):
    with open(os.path.join(RECIPES, relative), encoding="utf-8") as handle:
        return handle.read()


def read_root(relative):
    with open(os.path.join(ROOT, relative), encoding="utf-8") as handle:
        return handle.read()


def load_yaml(text):
    if yaml is None:
        raise unittest.SkipTest("PyYAML unavailable: YAML shape check skipped")
    return yaml.safe_load(text)


def load_env(text):
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def openapi_paths():
    """Route set from the spec, with a regex fallback if PyYAML is absent."""
    text = read_root(os.path.join("docs", "api", "openapi.yaml"))
    if yaml is not None:
        return set(yaml.safe_load(text)["paths"])
    paths, in_paths = set(), False
    for line in text.splitlines():
        if line.startswith("paths:"):
            in_paths = True
            continue
        if in_paths and line and not line.startswith(" "):
            break
        if in_paths and line.startswith("  /") and line.rstrip().endswith(":"):
            paths.add(line.strip()[:-1])
    return paths


def base_url_of(api_base):
    """Scheme+host of a /v1 base URL."""
    parsed = urlparse(api_base)
    return "%s://%s" % (parsed.scheme, parsed.netloc)


class ConfigShapeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = openapi_paths()

    def assert_api_base(self, api_base):
        parsed = urlparse(api_base)
        self.assertIn(parsed.scheme, ("http", "https"))
        self.assertEqual(parsed.path, "/v1", api_base)
        route = parsed.path + "/chat/completions"
        self.assertIn(route, self.paths, "recipe points at a route the spec does not serve")

    def test_litellm(self):
        doc = load_yaml(read("litellm.config.yaml"))
        entry = doc["model_list"][0]
        self.assertEqual(entry["model_name"], DEFAULT_MODEL)
        params = entry["litellm_params"]
        self.assertEqual(params["model"], "openai/" + DEFAULT_MODEL)
        self.assert_api_base(params["api_base"])
        self.assertTrue(params["drop_params"])
        self.assertTrue(doc["litellm_settings"]["drop_params"])

    def test_openwebui_env_and_compose(self):
        env = load_env(read("openwebui.env"))
        self.assert_api_base(env["OPENAI_API_BASE_URL"])
        self.assertEqual(env["OPENAI_API_KEY"], "dummy")

        compose = load_yaml(read("openwebui.compose.yaml"))
        service = compose["services"]["open-webui"]
        self.assertEqual(service["network_mode"], "host")
        env_list = dict(item.split("=", 1) for item in service["environment"])
        self.assertEqual(env_list["OPENAI_API_BASE_URL"], env["OPENAI_API_BASE_URL"])
        self.assertIn("open-webui", compose["volumes"])

    def test_continue_yaml_and_json(self):
        doc = load_yaml(read("continue.config.yaml"))
        model = doc["models"][0]
        self.assertEqual(model["provider"], "openai")
        self.assertEqual(model["model"], DEFAULT_MODEL)
        self.assert_api_base(model["apiBase"])
        self.assertEqual(doc["schema"], "v1")
        self.assertIn("chat", model["roles"])

        legacy = json.loads(read("continue.config.json"))
        json_model = legacy["models"][0]
        self.assertEqual(json_model["provider"], model["provider"])
        self.assertEqual(json_model["model"], model["model"])
        self.assertEqual(json_model["apiBase"], model["apiBase"])

    def test_aider(self):
        env = load_env(read("aider.env"))
        self.assert_api_base(env["OPENAI_API_BASE"])
        self.assertEqual(env["AIDER_MODEL"], "openai/" + DEFAULT_MODEL)

    def test_recipes_only_use_served_routes(self):
        for path in self.paths:
            self.assertTrue(path.startswith("/"), path)
        self.assertIn("/v1/messages", self.paths)
        self.assertNotIn("/v1/completions", self.paths)
        for name in ("litellm.config.yaml", "openwebui.env", "continue.config.yaml",
                     "continue.config.json", "aider.env", "curl.sh", "openai_sdk.py",
                     "anthropic_sdk.py"):
            text = read(name)
            self.assertNotIn("/v1/completions", text, name)


def parse_curl_requests(text):
    """Split curl.sh into (url, payload) pairs without running a shell."""
    requests, buffer = [], ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            buffer += line[:-1] + " "
            continue
        buffer += line
        words = shlex.split(buffer)
        buffer = ""
        if not words or words[0] != "curl":
            continue
        url = next((w for w in words if "VEGAJET_URL" in w), None)
        payload = words[words.index("-d") + 1] if "-d" in words else None
        if url:
            requests.append((url.replace("$VEGAJET_URL", "").replace("${VEGAJET_URL}", ""), payload))
    return requests


class CurlReplayTest(unittest.TestCase):
    """The curl recipe, replayed through urllib against the in-process mock."""

    def test_curl_recipe_against_mock(self):
        requests = parse_curl_requests(read("curl.sh"))
        self.assertEqual(len(requests), 5, requests)
        seen = set()
        # Loopback only: no proxy from the environment, and a timeout that survives a loaded parallel ctest
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with MockV1Server() as server:
            for path, payload in requests:
                data = None if payload is None else payload.encode("utf-8")
                request = urllib.request.Request(
                    server.base_url + path, data=data, method="POST" if data else "GET",
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                )
                with opener.open(request, timeout=60) as response:
                    body = response.read().decode("utf-8")
                seen.add(path)
                if path == "/health":
                    health = json.loads(body)
                    self.assertEqual(health["status"], "ok")
                    self.assertEqual(health["max_queue"], 16)
                elif path == "/v1/models":
                    models = json.loads(body)
                    self.assertEqual(models["object"], "list")
                    self.assertEqual(models["data"][0]["id"], server.model)
                    self.assertEqual(models["data"][0]["owned_by"], "vegajet")
                elif path == "/v1/chat/completions" and payload and '"stream":true' in payload.replace(" ", ""):
                    events = [line[len("data: "):] for line in body.splitlines() if line.startswith("data: ")]
                    self.assertEqual(events[-1], "[DONE]")
                    chunks = [json.loads(e) for e in events[:-1]]
                    self.assertTrue(all(c["object"] == "chat.completion.chunk" for c in chunks))
                    text = "".join(
                        c["choices"][0]["delta"].get("content", "")
                        for c in chunks if c["choices"]
                    )
                    self.assertTrue(text.startswith("echo:"), text)
                    usage_chunks = [c for c in chunks if not c["choices"]]
                    self.assertEqual(len(usage_chunks), 1)
                    self.assertIn("usage", usage_chunks[0])
                elif path == "/v1/chat/completions":
                    completion = json.loads(body)
                    self.assertEqual(completion["object"], "chat.completion")
                    self.assertEqual(completion["model"], DEFAULT_MODEL)
                    self.assertTrue(completion["choices"][0]["message"]["content"].startswith("echo:"))
                    self.assertIn("timings", completion)
                elif path == "/v1/messages":
                    message = json.loads(body)
                    self.assertEqual(message["type"], "message")
                    self.assertEqual(message["role"], "assistant")
                    self.assertEqual(message["content"][0]["type"], "text")
                    self.assertTrue(message["content"][0]["text"].startswith("echo:"))
                    self.assertEqual(message["stop_reason"], "end_turn")
        self.assertEqual(
            seen,
            {"/health", "/v1/models", "/v1/chat/completions", "/v1/messages"},
        )


class SdkScriptTest(unittest.TestCase):
    def run_script(self, filename, package):
        if importlib.util.find_spec(package) is None:
            self.skipTest("%s package not installed: SDK smoke skipped" % package)
        with MockV1Server() as server:
            env = dict(os.environ)
            env.update(
                VEGAJET_BASE_URL=server.base_url,
                VEGAJET_MODEL=server.model,
                OPENAI_API_KEY="dummy",
                ANTHROPIC_API_KEY="dummy",
                # Keep any user proxy settings out of the loopback call.
                NO_PROXY="127.0.0.1,localhost",
                no_proxy="127.0.0.1,localhost",
            )
            result = subprocess.run(
                [sys.executable, os.path.join(RECIPES, filename)],
                capture_output=True, text=True, timeout=120, env=env,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(package + "-sdk: ok", result.stdout)
        self.assertIn("echo:", result.stdout)

    def test_openai_sdk_script(self):
        self.run_script("openai_sdk.py", "openai")

    def test_anthropic_sdk_script(self):
        self.run_script("anthropic_sdk.py", "anthropic")


if __name__ == "__main__":
    unittest.main()
