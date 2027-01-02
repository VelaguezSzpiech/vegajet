#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Real loopback OpenAI-compatible chat client for Qwen4-35B-A3B (non-streaming & SSE)."""
from __future__ import annotations

import argparse
import json
import sys
import httpx


def list_models(base_url: str, timeout: float = 15.0) -> dict:
    r = httpx.get(f"{base_url}/models", timeout=timeout)
    r.raise_for_status()
    return r.json()


def chat_once(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 64,
    temperature: float = 0.0,
    stream: bool = False,
    timeout: float = 120.0,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if not stream:
        r = httpx.post(f"{base_url}/chat/completions", json=payload, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]
        msg = choice["message"]
        return {
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage", {}),
        }

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = None
    saw_done = False
    frames = 0
    with httpx.stream("POST", f"{base_url}/chat/completions", json=payload, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                saw_done = True
                break
            frames += 1
            chunk = json.loads(body)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
            if choices[0].get("finish_reason") is not None:
                finish_reason = choices[0]["finish_reason"]
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "finish_reason": finish_reason,
        "saw_done": saw_done,
        "frames": frames,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b")
    ap.add_argument("--prompt", default="Reply with the single word OK.")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        models = list_models(args.base_url)
        ids = [m["id"] for m in models.get("data", [])]
        if args.model not in ids:
            raise SystemExit(f"Model {args.model!r} not in /v1/models: {ids}")
        messages = [{"role": "user", "content": args.prompt}]
        non_stream = chat_once(args.base_url, args.model, messages, max_tokens=args.max_tokens, stream=False)
        streamed = chat_once(args.base_url, args.model, messages, max_tokens=args.max_tokens, stream=True)
        if not non_stream["content"].strip() or not streamed["saw_done"]:
            raise SystemExit(f"Smoke failed: non_stream={non_stream} streamed={streamed}")
        print(json.dumps({"models": ids, "non_stream": non_stream, "streamed": streamed}, indent=2))
        return

    res = chat_once(
        args.base_url,
        args.model,
        [{"role": "user", "content": args.prompt}],
        max_tokens=args.max_tokens,
        stream=args.stream,
    )
    print(res["content"])


if __name__ == "__main__":
    main()
