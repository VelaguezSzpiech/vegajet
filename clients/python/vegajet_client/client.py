# SPDX-License-Identifier: MIT
"""Small standard-library client for the VegaJet OpenAI-compatible HTTP API.

The server exposes ``GET /health``, ``GET /v1/models``,
``POST /v1/chat/completions``, ``POST /v1/messages`` (Anthropic) and
``GET /metrics``.  There is no ``/v1/completions`` route yet, so
:meth:`Client.completions` is a documented text-in/text-out shim over the
chat-completions route.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_MODEL = "vegajet"
__version__ = "0.1.0"


class VegaJetError(RuntimeError):
    """An HTTP or transport error returned while talking to VegaJet."""

    def __init__(self, message, status=None, body=None, url=None):
        super().__init__(message)
        self.status = status
        self.body = body
        self.url = url


class Client:
    """Synchronous VegaJet client.

    ``base_url`` may be the server root (``http://127.0.0.1:8080``) or end in
    ``/v1``.  Authentication is optional because a local VegaJet server has no
    account system; ``api_key`` is still sent as a bearer token so the same
    client also works behind an authenticating proxy.
    """

    def __init__(self, base_url=DEFAULT_BASE_URL, model=DEFAULT_MODEL, api_key=None, timeout=120.0):
        root = base_url.rstrip("/")
        if root.endswith("/v1"):
            self.api_root = root
            self.server_root = root[:-3]
        else:
            self.server_root = root
            self.api_root = root + "/v1"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    # ------------------------------------------------------------------ transport
    def _headers(self, stream=False):
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        return headers

    def _open(self, method, url, payload=None, stream=False, timeout=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=data, method=method, headers=self._headers(stream))
        try:
            return urllib.request.urlopen(request, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            exc.close()
            message = raw
            try:
                body = json.loads(raw)
                error = body.get("error")
                if isinstance(error, dict) and error.get("message"):
                    message = error["message"]
            except (ValueError, AttributeError):
                pass
            raise VegaJetError(message, status=exc.code, body=raw, url=url) from None
        except urllib.error.URLError as exc:
            raise VegaJetError("cannot reach %s: %s" % (url, exc.reason), url=url) from None

    def _json(self, method, url, payload=None):
        response = self._open(method, url, payload)
        with response:
            raw = response.read().decode("utf-8")
        try:
            return json.loads(raw)
        except ValueError:
            raise VegaJetError("server returned non-JSON body: %r" % raw[:200], body=raw, url=url) from None

    # ------------------------------------------------------------------ resources
    def health(self):
        """``GET /health`` -> ``{status, model, in_flight, max_queue}``."""
        return self._json("GET", self.server_root + "/health")

    def models(self):
        """``GET /v1/models`` -> OpenAI-style model list."""
        return self._json("GET", self.server_root + "/v1/models")

    def metrics(self):
        """``GET /metrics`` -> Prometheus text (404 when metrics are disabled)."""
        response = self._open("GET", self.server_root + "/metrics")
        with response:
            return response.read().decode("utf-8", "replace")

    # ------------------------------------------------------------------ chat
    @staticmethod
    def _messages(messages):
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]
        return list(messages)

    def chat(self, messages, **options):
        """Non-streaming chat completion; returns the raw response object.

        ``messages`` is a chat-message list or a plain user prompt string.
        Options are forwarded (``temperature``, ``max_tokens``, ``top_p``,
        ``seed``, ``stop``, ``tools``, ``tool_choice`` ...).  ``stream=True``
        is rejected here; use :meth:`stream_chat`.
        """
        if options.pop("stream", False):
            raise ValueError("use stream_chat() for streaming responses")
        body = {"model": options.pop("model", self.model), "messages": self._messages(messages)}
        body.update(options)
        return self._json("POST", self.api_root + "/chat/completions", body)

    def chat_text(self, messages, **options):
        """Return only ``choices[0].message.content`` (empty string when null)."""
        data = self.chat(messages, **options)
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return message.get("content") or ""

    def completions(self, prompt, **options):
        """Text-completion compatibility shim over ``/v1/chat/completions``.

        VegaJet does not implement ``POST /v1/completions``.  The returned
        object uses the legacy ``text_completion`` shape so simple scripts can
        migrate without a rewrite.
        """
        data = self.chat(prompt, **options)
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return {
            "id": data.get("id"),
            "object": "text_completion",
            "created": data.get("created"),
            "model": data.get("model"),
            "choices": [
                {
                    "index": 0,
                    "text": message.get("content") or "",
                    "finish_reason": choice.get("finish_reason"),
                }
            ],
            "usage": data.get("usage"),
        }

    def stream_chat(self, messages, include_usage=False, **options):
        """Yield parsed SSE chunk objects until ``data: [DONE]``."""
        options.pop("stream", None)
        body = {"model": options.pop("model", self.model), "messages": self._messages(messages), "stream": True}
        if include_usage:
            body["stream_options"] = {"include_usage": True}
        body.update(options)
        response = self._open("POST", self.api_root + "/chat/completions", body, stream=True)
        try:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    yield json.loads(payload)
                except ValueError:
                    raise VegaJetError("malformed SSE payload: %r" % payload[:200]) from None
        finally:
            response.close()

    def stream_text(self, messages, **options):
        """Yield content deltas from :meth:`stream_chat`."""
        for chunk in self.stream_chat(messages, **options):
            for choice in chunk.get("choices") or ():
                text = (choice.get("delta") or {}).get("content")
                if text:
                    yield text
