#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""SSE and JSON-schema contract suite for a vegajet serve endpoint (stdlib only, offline by default).

    test_serve_sse_contract.py                 # spawn build-cpu/vj_mock_serve: the real server, CPU MockEngine
    test_serve_sse_contract.py --spawn PATH    # any binary that prints "listening on <host>:<port>"
    test_serve_sse_contract.py --base-url URL  # an already running server (a live rig endpoint, if you mean it)
    test_serve_sse_contract.py --reference     # an in-process Python reference, no build tree or binary needed

The three routes are pinned down against the contract core/server.cpp and core/anthropic_shim.cpp implement:

  GET  /v1/models            the OpenAI list envelope, a model object with id / object / created / owned_by,
                             and a usable context_length.
  POST /v1/chat/completions  non-streaming envelope (object, choices[0].message, finish_reason, usage, timings);
                             SSE framing (text/event-stream, Cache-Control, data-only blocks, one [DONE] last);
                             delta reassembly equals the non-streaming content; exactly one non-null finish_reason;
                             stream_options.include_usage on/off decides whether a usage chunk appears, and the
                             chunk's prompt + completion == total and matches the non-streaming numbers;
                             max_tokens small enough truncates with finish_reason "length".
  POST /v1/messages          the Anthropic envelope (type / role / content blocks / stop_reason / usage) and the
                             event stream: message_start, ping, content_block_start, text deltas, content_block_stop,
                             message_delta, message_stop, with every event's name equal to its JSON type and the
                             block indexes contiguous from 0, with deltas only inside their matching open block.
  errors                     404 unknown path, 405 wrong method with Allow, 400 bad JSON and 400 empty messages,
                             each in that route's own error envelope (OpenAI vs Anthropic), and the server keeps
                             serving afterwards.

Exit code 0 means every check passed. Nothing here touches /dev/kfd, a GPU, a gpuq slot or the network beyond
loopback; against a live rig endpoint keep the prompts short, because every request is real generation time.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import selectors
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPLY = "Hello from VegaJet mock engine on CPU."
ALLOWED_FINISH = {"stop", "length", "tool_calls", "content_filter"}
STOP_REASONS = {"end_turn", "max_tokens", "stop_sequence", "tool_use", "pause_turn", "refusal"}
DEFAULT_SPAWNS = ("build-cpu/vj_mock_serve", "build/vj_mock_serve", "build-gpu/vj_mock_serve")

checks = 0
failures = []
quiet = False


def check(ok, what, detail=""):
    global checks
    checks += 1
    if not ok:
        failures.append((what, str(detail)))
        print("FAIL %s%s" % (what, "" if detail == "" else " -- %s" % (detail,)))
    elif not quiet:
        print("ok   %s" % what)
    return ok


def as_json(body, what):
    try:
        return json.loads(body)
    except ValueError:
        check(False, what, "body is not JSON: %r" % (body[:160],))
        return None


def http(base, method, path, payload=None, raw=None, timeout=180):
    """One request. Returns (status, headers-lowercase, decoded body); an HTTP error is a normal result here."""
    data = raw
    headers = {"Accept": "application/json, text/event-stream"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request("%s%s" % (base.rstrip("/"), path), data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read().decode("utf-8", "replace")


def sse_blocks(body):
    """Parse an event stream into blocks: {event, data, other, raw}. The framing rules are checked by the callers."""
    out = []
    for raw in re.split(r"\r?\n\r?\n", body):
        if not raw.strip():
            continue
        event, data, other = None, [], []
        for line in raw.split("\n"):
            line = line.rstrip("\r")
            if not line or line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if field == "event":
                event = value
            elif field == "data":
                data.append(value)
            else:
                other.append(line)
        out.append({"event": event, "data": "\n".join(data), "other": other, "raw": raw})
    return out


def is_event_stream(headers):
    return headers.get("content-type", "").split(";")[0].strip() == "text/event-stream"


# ----------------------------------------------------------------------------------------------------------------
# contract checks


def check_models(base):
    status, headers, body = http(base, "GET", "/v1/models")
    check(status == 200, "GET /v1/models answers 200", status)
    check(headers.get("content-type", "").startswith("application/json"), "models: application/json",
          headers.get("content-type"))
    doc = as_json(body, "models: body is JSON")
    if doc is None:
        return "vegajet-mock"
    check(doc.get("object") == "list", "models: object is list", doc.get("object"))
    data = doc.get("data")
    check(isinstance(data, list) and len(data) >= 1, "models: data is a non-empty array", type(data).__name__)
    if not (isinstance(data, list) and data):
        return "vegajet-mock"
    model = data[0]
    check(model.get("object") == "model", "models: the entry is object=model", model.get("object"))
    check(isinstance(model.get("id"), str) and model.get("id"), "models: id is a non-empty string", model.get("id"))
    check(isinstance(model.get("created"), int) and model["created"] > 0, "models: created is a positive epoch",
          model.get("created"))
    check(isinstance(model.get("owned_by"), str) and model["owned_by"], "models: owned_by is set",
          model.get("owned_by"))
    ctx = model.get("context_length")
    check(isinstance(ctx, int) and ctx > 0, "models: context_length is a positive integer", ctx)
    return model.get("id") or "vegajet-mock"


def chat(base, model, stream, include_usage=False, max_tokens=32):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with one short sentence."}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": include_usage}
    status, headers, body = http(base, "POST", "/v1/chat/completions", payload)
    return {"status": status, "headers": headers, "body": body}


def check_chat_nonstream(base, model):
    r = chat(base, model, stream=False)
    tag = "chat (non-stream)"
    check(r["status"] == 200, "%s: 200" % tag, r["status"])
    check(r["headers"].get("content-type", "").startswith("application/json"), "%s: application/json" % tag,
          r["headers"].get("content-type"))
    doc = as_json(r["body"], "%s: body is JSON" % tag)
    if doc is None:
        return {}
    check(doc.get("object") == "chat.completion", "%s: object is chat.completion" % tag, doc.get("object"))
    check(isinstance(doc.get("id"), str) and doc["id"].startswith("chatcmpl"), "%s: id is a chatcmpl id" % tag,
          doc.get("id"))
    choices = doc.get("choices")
    check(isinstance(choices, list) and len(choices) == 1 and choices[0].get("index") == 0,
          "%s: exactly one choice at index 0" % tag, choices)
    if not (isinstance(choices, list) and choices):
        return {}
    choice = choices[0]
    message = choice.get("message") or {}
    check(message.get("role") == "assistant", "%s: message.role is assistant" % tag, message.get("role"))
    text = message.get("content")
    check(isinstance(text, str) and text.strip() != "", "%s: message.content is non-empty" % tag, repr(text)[:80])
    finish = choice.get("finish_reason")
    check(finish in ALLOWED_FINISH, "%s: finish_reason is a known value" % tag, finish)
    usage = doc.get("usage") or {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        check(isinstance(usage.get(key), int), "%s: usage.%s is an integer" % (tag, key), usage.get(key))
    if all(isinstance(usage.get(k), int) for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
        check(usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"],
              "%s: total == prompt + completion" % tag,
              "%d vs %d" % (usage["total_tokens"], usage["prompt_tokens"] + usage["completion_tokens"]))
        check(usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0,
              "%s: both token counts are positive" % tag, usage)
    timings = doc.get("timings") or {}
    for key in ("prefill_ms", "decode_ms", "prompt_tok_per_s", "decode_tok_per_s"):
        check(isinstance(timings.get(key), (int, float)), "%s: timings.%s is numeric" % (tag, key), timings.get(key))
    return {"text": text or "", "finish": finish, "usage": usage, "id": doc.get("id")}


def check_chat_stream(base, model, expected, include_usage):
    tag = "chat (stream, include_usage=%s)" % ("on" if include_usage else "off")
    r = chat(base, model, stream=True, include_usage=include_usage)
    check(r["status"] == 200, "%s: 200" % tag, r["status"])
    check(is_event_stream(r["headers"]), "%s: Content-Type is text/event-stream" % tag,
          r["headers"].get("content-type"))
    check("no-cache" in r["headers"].get("cache-control", ""), "%s: Cache-Control is no-cache" % tag,
          r["headers"].get("cache-control"))

    blocks = sse_blocks(r["body"])
    check(len(blocks) >= 3, "%s: the stream has at least 3 blocks" % tag, len(blocks))
    check(all(b["event"] is None for b in blocks), "%s: every block is a bare data: line (no event:)" % tag,
          [b["event"] for b in blocks if b["event"] is not None])
    check(all(not b["other"] for b in blocks), "%s: no unknown SSE fields" % tag,
          [b["other"] for b in blocks if b["other"]])
    check(blocks and blocks[-1]["data"] == "[DONE]", "%s: the last block is [DONE]" % tag,
          blocks[-1]["data"] if blocks else None)
    check(r["body"].count("[DONE]") == 1, "%s: [DONE] appears exactly once" % tag, r["body"].count("[DONE]"))
    check(r["body"].rstrip().endswith("[DONE]"), "%s: nothing follows [DONE]" % tag, r["body"][-40:])
    payloads = []
    parse_ok = True
    for b in blocks[:-1]:
        try:
            payloads.append(json.loads(b["data"]))
        except ValueError:
            parse_ok = False
    check(parse_ok, "%s: every data block before [DONE] is JSON" % tag)
    if not payloads:
        return {}
    check(all(p.get("object") == "chat.completion.chunk" for p in payloads),
          "%s: every chunk is object=chat.completion.chunk" % tag, sorted({p.get("object") for p in payloads}))
    check(len({p.get("id") for p in payloads}) == 1, "%s: one id across the whole stream" % tag,
          {p.get("id") for p in payloads})

    first = payloads[0].get("choices") or [{}]
    check((first[0].get("delta") or {}).get("role") == "assistant",
          "%s: the first chunk opens with delta.role=assistant" % tag, first[0].get("delta"))
    check(all(c.get("index") == 0 for p in payloads for c in (p.get("choices") or [])),
          "%s: every choice is index 0" % tag)

    text = "".join((c.get("delta") or {}).get("content") or "" for p in payloads for c in (p.get("choices") or []))
    check(text == expected.get("text", ""), "%s: the deltas reassemble the non-streaming content" % tag,
          "%r vs %r" % (text[:80], str(expected.get("text"))[:80]))

    finishes = [c.get("finish_reason") for p in payloads for c in (p.get("choices") or [])
                if c.get("finish_reason") is not None]
    check(len(finishes) == 1, "%s: exactly one chunk carries finish_reason" % tag, finishes)
    check(finishes and finishes[0] == expected.get("finish"),
          "%s: its finish_reason matches the non-streaming one" % tag,
          "%s vs %s" % (finishes[0] if finishes else None, expected.get("finish")))

    # The native server emits usage:null on regular chunks when opted in.
    # Only the final non-null usage object reports counts. Opting out must
    # still omit this field entirely, including the null placeholder.
    usage_chunks = [p for p in payloads if "usage" in p and
                    (not include_usage or p["usage"] is not None)]
    if include_usage:
        check(len(usage_chunks) == 1, "%s: exactly one usage chunk" % tag, len(usage_chunks))
        if usage_chunks:
            u = usage_chunks[0]
            check(u.get("choices") == [], "%s: the usage chunk has an empty choices array" % tag, u.get("choices"))
            usage = u.get("usage")
            check(isinstance(usage, dict), "%s: usage is an object" % tag, usage)
            if not isinstance(usage, dict):
                usage = {}
            keys = ("prompt_tokens", "completion_tokens", "total_tokens")
            keys_ok = all(isinstance(usage.get(k), int) for k in keys)
            check(keys_ok, "%s: usage carries all three counts" % tag, usage)
            if keys_ok:
                check(usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"],
                      "%s: usage total == prompt + completion" % tag, usage)
                for key in keys:
                    want = expected.get("usage", {}).get(key)
                    check(usage[key] == want, "%s: %s matches the non-streaming count" % (tag, key),
                          "%s vs %s" % (usage[key], want))
            check(payloads.index(u) == len(payloads) - 1, "%s: the usage chunk comes last" % tag)
    else:
        check(not usage_chunks, "%s: no usage chunk without stream_options.include_usage" % tag,
              [p.get("usage") for p in usage_chunks])
    return {"text": text, "finish": finishes[0] if finishes else None}


def anthropic(base, model, stream, max_tokens=32):
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": "Reply with one short sentence."}],
        "stream": stream,
    }
    status, headers, body = http(base, "POST", "/v1/messages", payload)
    return {"status": status, "headers": headers, "body": body}


def check_messages_nonstream(base, model):
    r = anthropic(base, model, stream=False)
    tag = "messages (non-stream)"
    check(r["status"] == 200, "%s: 200" % tag, r["status"])
    doc = as_json(r["body"], "%s: body is JSON" % tag)
    if doc is None:
        return {}
    check(doc.get("type") == "message", "%s: type is message" % tag, doc.get("type"))
    check(doc.get("role") == "assistant", "%s: role is assistant" % tag, doc.get("role"))
    check(isinstance(doc.get("id"), str) and doc["id"].startswith("msg_"), "%s: id is a msg_ id" % tag,
          doc.get("id"))
    blocks = doc.get("content")
    check(isinstance(blocks, list) and blocks and blocks[0].get("type") == "text",
          "%s: content[0] is a text block" % tag, blocks)
    text = blocks[0].get("text") if isinstance(blocks, list) and blocks else None
    check(isinstance(text, str) and text.strip() != "", "%s: the text block is non-empty" % tag, repr(text)[:80])
    check(doc.get("stop_reason") in STOP_REASONS, "%s: stop_reason is a known value" % tag, doc.get("stop_reason"))
    usage = doc.get("usage") or {}
    check(isinstance(usage.get("input_tokens"), int) and usage["input_tokens"] > 0,
          "%s: usage.input_tokens is positive" % tag, usage.get("input_tokens"))
    check(isinstance(usage.get("output_tokens"), int) and usage["output_tokens"] > 0,
          "%s: usage.output_tokens is positive" % tag, usage.get("output_tokens"))
    return {"text": text or "", "stop_reason": doc.get("stop_reason"), "usage": usage}


def messages_order_error(parsed):
    """Return the first ordering/index error, or None for a valid event sequence."""
    events = [d for d in parsed if d.get("type") != "ping"]
    names = [d.get("type") for d in events]
    if names[:1] != ["message_start"] or names[-2:] != ["message_delta", "message_stop"]:
        return "expected message_start and final message_delta, message_stop; got %r" % names

    open_index = None
    next_index = 0
    for event in events[1:-2]:
        name, index = event.get("type"), event.get("index")
        if name == "content_block_start" and open_index is None and type(index) is int and index == next_index:
            open_index = index
            next_index += 1
        elif (name in ("content_block_delta", "content_block_stop") and open_index is not None
              and type(index) is int and index == open_index):
            if name == "content_block_stop":
                open_index = None
        else:
            return "%s at index %r with open block %r and next index %d" % (name, index, open_index, next_index)
    if open_index is not None:
        return "block %d is still open at message_delta" % open_index
    if next_index == 0:
        return "no content blocks before message_delta"
    return None


def check_messages_stream(base, model, expected):
    tag = "messages (stream)"
    r = anthropic(base, model, stream=True)
    check(r["status"] == 200, "%s: 200" % tag, r["status"])
    check(is_event_stream(r["headers"]), "%s: Content-Type is text/event-stream" % tag,
          r["headers"].get("content-type"))
    blocks = sse_blocks(r["body"])
    check(len(blocks) >= 5, "%s: the stream has the whole event sequence" % tag, len(blocks))
    check(all(b["event"] is not None for b in blocks), "%s: every block names its event" % tag,
          [b["raw"][:40] for b in blocks if b["event"] is None])
    check(all(not b["other"] for b in blocks), "%s: no unknown SSE fields" % tag,
          [b["other"] for b in blocks if b["other"]])
    parsed = []
    types_ok = True
    for b in blocks:
        try:
            doc = json.loads(b["data"])
        except ValueError:
            types_ok = False
            continue
        if isinstance(doc, dict):
            types_ok = types_ok and doc.get("type") == b["event"]
            parsed.append(doc)
        else:
            types_ok = False
    check(types_ok, "%s: each event name equals its payload's type" % tag)
    if not parsed:
        return
    names = [b["event"] for b in blocks]
    check(names[0] == "message_start", "%s: the stream opens with message_start" % tag, names[0])
    check("ping" in names[:2], "%s: a ping follows message_start" % tag, names[:3])
    check(names[-1] == "message_stop", "%s: the stream ends with message_stop" % tag, names[-1])

    start = parsed[0].get("message") or {}
    check(start.get("role") == "assistant" and start.get("type") == "message",
          "%s: message_start carries the assistant message envelope" % tag, start.get("role"))
    su = start.get("usage") or {}
    # core/server.cpp opens the message before prefill, so SseEncoder's input_tokens is 0 unless the caller knew it
    # up front; the authoritative counts are in message_delta. Both forms are legal, anything else is not.
    want_in = expected.get("usage", {}).get("input_tokens")
    check(su.get("input_tokens") in (0, want_in),
          "%s: message_start's input_tokens is either 0 (not yet known) or the real count" % tag,
          "%s vs %s" % (su.get("input_tokens"), want_in))
    check(su.get("output_tokens") == 0, "%s: message_start reports no output yet" % tag, su.get("output_tokens"))

    starts = [d for d in parsed if d.get("type") == "content_block_start"]
    stops = [d for d in parsed if d.get("type") == "content_block_stop"]
    check(starts and starts[0].get("index") == 0, "%s: the first block starts at index 0" % tag,
          [s.get("index") for s in starts])
    check(starts and (starts[0].get("content_block") or {}).get("type") == "text",
          "%s: the first block is text" % tag, starts[0].get("content_block") if starts else None)
    check(stops and stops[-1].get("index") == 0, "%s: the text block is stopped at index 0" % tag,
          [s.get("index") for s in stops])
    indexes = [s.get("index") for s in starts]
    check(indexes == list(range(len(indexes))), "%s: block indexes are contiguous from 0" % tag, indexes)

    deltas = [d for d in parsed if d.get("type") == "content_block_delta"]
    check(all((d.get("delta") or {}).get("type") == "text_delta" for d in deltas),
          "%s: every delta is a text_delta" % tag,
          sorted({(d.get("delta") or {}).get("type") for d in deltas}))
    text = "".join((d.get("delta") or {}).get("text") or "" for d in deltas)
    check(text == expected.get("text", ""), "%s: the deltas reassemble the non-streaming content" % tag,
          "%r vs %r" % (text[:80], str(expected.get("text"))[:80]))

    order_error = messages_order_error(parsed)
    check(order_error is None, "%s: every delta belongs to its open block before message_delta" % tag,
          order_error or "")
    md = next((d for d in parsed if d.get("type") == "message_delta"), {})
    check((md.get("delta") or {}).get("stop_reason") == expected.get("stop_reason"),
          "%s: message_delta repeats the non-streaming stop_reason" % tag,
          "%s vs %s" % ((md.get("delta") or {}).get("stop_reason"), expected.get("stop_reason")))
    mu = md.get("usage") or {}
    check(mu.get("output_tokens") == expected.get("usage", {}).get("output_tokens"),
          "%s: message_delta's output_tokens match the non-streaming count" % tag,
          "%s vs %s" % (mu.get("output_tokens"), expected.get("usage", {}).get("output_tokens")))
    check(mu.get("input_tokens") == expected.get("usage", {}).get("input_tokens"),
          "%s: message_delta carries the authoritative input_tokens" % tag,
          "%s vs %s" % (mu.get("input_tokens"), expected.get("usage", {}).get("input_tokens")))
    if su.get("input_tokens") == 0 and want_in:
        print("  note: message_start reported input_tokens 0; message_delta supplied %s" % want_in)


def check_errors(base, model):
    tag = "errors"

    status, headers, body = http(base, "GET", "/v1/chat/completions")
    check(status == 405, "%s: GET /v1/chat/completions is 405" % tag, status)
    check("post" in headers.get("allow", "").lower(), "%s: the 405 advertises Allow: POST" % tag,
          headers.get("allow"))
    doc = as_json(body, "%s: the 405 body is JSON" % tag) or {}
    err = doc.get("error") or {}
    check(isinstance(err.get("message"), str) and err["message"], "%s: the 405 carries error.message" % tag, doc)
    check(isinstance(err.get("type"), str) and err["type"], "%s: the 405 carries error.type" % tag, err.get("type"))
    check("param" in err and "code" in err, "%s: the 405 error has the param/code fields" % tag, sorted(err))

    status, _, body = http(base, "POST", "/v1/not-a-route", {"messages": [{"role": "user", "content": "hi"}]})
    check(status == 404, "%s: POST to an unknown path is 404" % tag, status)
    doc = as_json(body, "%s: the 404 body is JSON" % tag) or {}
    check(isinstance((doc.get("error") or {}).get("message"), str), "%s: the 404 carries error.message" % tag, doc)

    status, _, body = http(base, "POST", "/v1/chat/completions", raw=b"{not json")
    check(status == 400, "%s: a malformed chat body is 400" % tag, status)
    doc = as_json(body, "%s: the 400 body is JSON" % tag) or {}
    check(isinstance((doc.get("error") or {}).get("message"), str), "%s: the 400 carries error.message" % tag, doc)

    status, _, body = http(base, "POST", "/v1/chat/completions", {"model": model, "messages": []})
    check(status == 400, "%s: an empty messages array is 400" % tag, status)
    doc = as_json(body, "%s: the empty-messages body is JSON" % tag) or {}
    check(isinstance((doc.get("error") or {}).get("message"), str), "%s: the 400 names the problem" % tag, doc)

    status, _, body = http(base, "POST", "/v1/messages", raw=b"{not json")
    check(status == 400, "%s: a malformed messages body is 400" % tag, status)
    doc = as_json(body, "%s: the Anthropic 400 body is JSON" % tag) or {}
    check(doc.get("type") == "error", "%s: the Anthropic error has type=error" % tag, doc.get("type"))
    aerr = doc.get("error") or {}
    check(isinstance(aerr.get("type"), str) and aerr["type"], "%s: the Anthropic error names its type" % tag, aerr)
    check(isinstance(aerr.get("message"), str) and aerr["message"],
          "%s: the Anthropic error carries a message" % tag, aerr)

    status, _, body = http(base, "POST", "/v1/messages", {"model": model, "max_tokens": 8, "messages": []})
    check(status == 400, "%s: an empty messages array on /v1/messages is 400" % tag, status)
    doc = as_json(body, "%s: that 400 is JSON" % tag) or {}
    check(doc.get("type") == "error", "%s: that 400 uses the Anthropic envelope" % tag, doc.get("type"))

    status, _, _ = http(base, "GET", "/v1/models")
    check(status == 200, "%s: the server still serves after every rejected request" % tag, status)


def check_truncation(base, model):
    tag = "max_tokens"
    r = chat(base, model, stream=False, max_tokens=2)
    doc = as_json(r["body"], "%s: the truncated body is JSON" % tag) or {}
    choices = doc.get("choices") or [{}]
    check(choices[0].get("finish_reason") == "length", "%s: max_tokens=2 ends with finish_reason length" % tag,
          choices[0].get("finish_reason"))
    r = chat(base, model, stream=True, max_tokens=2)
    payloads = []
    for b in sse_blocks(r["body"])[:-1]:
        try:
            payloads.append(json.loads(b["data"]))
        except ValueError:
            pass
    finishes = [c.get("finish_reason") for p in payloads for c in (p.get("choices") or [])
                if c.get("finish_reason") is not None]
    check(finishes == ["length"], "%s: the streaming path agrees" % tag, finishes)


# ----------------------------------------------------------------------------------------------------------------
# an in-process reference implementation of the same contract, so the suite runs with no build tree at all


class ReferenceServer:
    """The contract above, in Python: same envelopes, same SSE framing, same error shapes, no GPU."""

    def __init__(self, model="vegajet-mock"):
        owner = self
        self.model = model

        class Handler(BaseHTTPRequestHandler):
            server_version = "vegajet-reference/0.1"
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _json(self, status, value, extra=None):
                payload = json.dumps(value).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(payload)

            def _openai_error(self, status, message, extra=None):
                kind = "invalid_request_error" if status < 500 else "server_error"
                self._json(status, {"error": {"message": message, "type": kind, "param": None, "code": None}}, extra)

            def _anthropic_error(self, status, message, extra=None):
                kind = "invalid_request_error" if status < 500 else "api_error"
                self._json(status, {"type": "error", "error": {"type": kind, "message": message}}, extra)

            def do_GET(self):
                if self.path == "/health":
                    return self._json(200, {"status": "ok", "model": owner.model, "in_flight": 0, "max_queue": 16})
                if self.path == "/v1/models":
                    return self._json(200, {"object": "list", "data": [
                        {"id": owner.model, "object": "model", "created": 1700000000, "owned_by": "vegajet",
                         "context_length": 16384}]})
                if self.path == "/v1/chat/completions":
                    return self._openai_error(405, "method not allowed", {"Allow": "POST"})
                return self._openai_error(404, "not found")

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                anth = self.path == "/v1/messages"
                fail = self._anthropic_error if anth else self._openai_error
                if self.path not in ("/v1/chat/completions", "/v1/completions", "/v1/messages"):
                    return self._openai_error(404, "not found")
                try:
                    payload = json.loads(raw)
                except ValueError:
                    return fail(400, "request body is not valid JSON")
                if not isinstance(payload, dict):
                    return fail(400, "request body must be a JSON object")
                messages = payload.get("messages")
                if not isinstance(messages, list) or not messages:
                    return fail(400, "'messages' must be a non-empty array")

                # deterministic, and deliberately the same arithmetic the checkers assert: total == prompt + completion
                prompt = max(1, sum(len(str(m.get("content", "")).split()) for m in messages))
                limit = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 32)
                words = REPLY.split()
                out = words[:max(0, limit)]
                text = " ".join(out)
                hit = len(out) < len(words)
                usage = {"prompt_tokens": prompt, "completion_tokens": len(out), "total_tokens": prompt + len(out)}
                timings = {"prefill_ms": 0.25, "decode_ms": 0.5, "prompt_tok_per_s": 4096.0,
                           "decode_tok_per_s": 16.0}
                if anth:
                    return self._anthropic(payload, text, hit, usage)
                if payload.get("stream"):
                    return self._openai_stream(payload, text, hit, usage, timings)
                self._json(200, {
                    "id": "chatcmpl-ref", "object": "chat.completion", "created": 1700000000,
                    "model": payload.get("model", owner.model),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": "length" if hit else "stop"}],
                    "usage": usage, "timings": timings})

            def _openai_stream(self, payload, text, hit, usage, timings):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                model = payload.get("model", owner.model)

                def chunk(delta, finish):
                    return {"id": "chatcmpl-ref", "object": "chat.completion.chunk", "created": 1700000000,
                            "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

                events = [chunk({"role": "assistant", "content": ""}, None)]
                for i in range(0, len(text), 4):
                    events.append(chunk({"content": text[i:i + 4]}, None))
                events.append(chunk({}, "length" if hit else "stop"))
                if bool((payload.get("stream_options") or {}).get("include_usage")):
                    events.append({"id": "chatcmpl-ref", "object": "chat.completion.chunk", "created": 1700000000,
                                   "model": model, "choices": [], "usage": usage, "timings": timings})
                for event in events:
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def _anthropic(self, payload, text, hit, usage):
                model = payload.get("model", owner.model)
                au = {"input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"]}
                reason = "max_tokens" if hit else "end_turn"
                if not payload.get("stream"):
                    return self._json(200, {"id": "msg_ref", "type": "message", "role": "assistant", "model": model,
                                            "content": [{"type": "text", "text": text}], "stop_reason": reason,
                                            "stop_sequence": None, "usage": au})

                def sse(name, value):
                    return ("event: %s\ndata: %s\n\n" % (name, json.dumps(value))).encode()

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                body = sse("message_start", {"type": "message_start", "message": {
                    "id": "msg_ref", "type": "message", "role": "assistant", "model": model, "content": [],
                    "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": usage["prompt_tokens"], "output_tokens": 0}}})
                body += sse("ping", {"type": "ping"})
                body += sse("content_block_start", {"type": "content_block_start", "index": 0,
                                                    "content_block": {"type": "text", "text": ""}})
                for i in range(0, len(text), 4):
                    body += sse("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                        "delta": {"type": "text_delta", "text": text[i:i + 4]}})
                body += sse("content_block_stop", {"type": "content_block_stop", "index": 0})
                body += sse("message_delta", {"type": "message_delta",
                                              "delta": {"stop_reason": reason, "stop_sequence": None},
                                              "usage": au})
                body += sse("message_stop", {"type": "message_stop"})
                self.wfile.write(body)
                self.wfile.flush()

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


# ----------------------------------------------------------------------------------------------------------------


def drain_server_output(proc, ready, logs, stop):
    """Keep both pipes drained, even after reporting readiness. Never wait for the rest of a line."""
    announced = False
    pending = b""
    try:
        with selectors.DefaultSelector() as selector:
            for name in logs:
                fd = getattr(proc, name).fileno()
                os.set_blocking(fd, False)
                selector.register(fd, selectors.EVENT_READ, name)
            while selector.get_map() and not stop.is_set():
                for key, _ in selector.select(0.1):
                    try:
                        chunk = os.read(key.fd, 16384)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(key.fd)
                        continue
                    sample = logs[key.data]
                    sample.extend(chunk[:400 - len(sample)])
                    if key.data != "stdout" or announced:
                        continue
                    lines = chunk.split(b"\n")
                    # None means we are discarding an oversized line until its newline.
                    lines[0] = pending + lines[0] if pending is not None else b""
                    if pending is not None or len(lines) > 1:
                        pending = lines[-1] if len(lines[-1]) <= 4096 else None
                    for line in lines[:-1]:
                        if len(line) > 4096:
                            continue
                        match = re.fullmatch(rb"listening on (\S+):([0-9]{1,5})(?:[ \t].*)?", line.rstrip(b"\r"))
                        if match and 0 < int(match[2]) <= 65535:
                            endpoint = b"http://" + match[1] + b":" + match[2]
                            ready.put_nowait((time.monotonic(), endpoint.decode("utf-8", "replace")))
                            announced = True
                            break
    finally:
        if not announced:
            ready.put_nowait(None)


@contextmanager
def spawn_server(exe, *args, ready_timeout=30.0, stop_timeout=10.0):
    """Yield (process, base_url) after its readiness line; stop and reap on exit or startup failure."""
    ready = queue.Queue()
    logs = {"stdout": bytearray(), "stderr": bytearray()}
    stop = threading.Event()
    reader = None
    failure = None
    deadline = time.monotonic() + ready_timeout
    proc = subprocess.Popen([exe, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        reader = threading.Thread(target=drain_server_output, args=(proc, ready, logs, stop))
        reader.start()
        try:
            result = ready.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty:
            failure = "timed out waiting for the readiness line"
        else:
            if result is None:
                failure = "output closed without a readiness line"
            elif result[0] > deadline:
                failure = "timed out waiting for the readiness line"
            else:
                yield proc, result[1]
    finally:
        try:
            try:
                proc.terminate()
                proc.wait(timeout=stop_timeout)
            except subprocess.TimeoutExpired:
                pass
            finally:
                if proc.returncode is None:
                    try:
                        proc.kill()
                    finally:
                        proc.wait()
        finally:
            stop.set()
            if reader is not None and reader.ident is not None:
                reader.join()
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    pipe.close()
    if failure:
        out, err = (logs[name].decode("utf-8", "replace").strip() for name in ("stdout", "stderr"))
        raise SystemExit("could not start %s: %s\nstdout: %s\nstderr: %s" % (exe, failure, out, err))


def run_suite(base, label):
    print("== serve SSE/schema contract: %s (%s)" % (base, label))
    model = check_models(base)
    nonstream = check_chat_nonstream(base, model)
    check_chat_stream(base, model, nonstream, include_usage=False)
    check_chat_stream(base, model, nonstream, include_usage=True)
    messages = check_messages_nonstream(base, model)
    check_messages_stream(base, model, messages)
    check_truncation(base, model)
    check_errors(base, model)
    print("%s: %d check(s), %d failure(s)" % ("ok" if not failures else "FAIL", checks, len(failures)))
    for what, detail in failures:
        print("  FAILED: %s%s" % (what, "" if not detail else " -- %s" % detail))
    return 0 if not failures else 1


def resolve_spawn(explicit):
    if explicit:
        return explicit
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for rel in DEFAULT_SPAWNS:
        candidate = os.path.join(root, rel)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def main(argv=None):
    global quiet
    ap = argparse.ArgumentParser(description="SSE and JSON-schema contract suite for a vegajet serve endpoint.")
    target = ap.add_mutually_exclusive_group()
    target.add_argument("--base-url", help="an already running server (http://host:port)")
    target.add_argument("--spawn", metavar="EXE", help="server binary to start on an ephemeral port")
    target.add_argument("--reference", action="store_true", help="use the in-process Python reference server")
    ap.add_argument("--quiet", action="store_true", help="print only failures and the summary")
    ap.add_argument("--model", default="vegajet-mock", help="model id the reference server advertises")
    args = ap.parse_args(argv)
    quiet = args.quiet

    if args.base_url:
        return run_suite(args.base_url, "live")
    if not args.reference:
        exe = resolve_spawn(args.spawn)
        if exe and not os.access(exe, os.X_OK):
            print("not executable: %s" % exe, file=sys.stderr)
            return 2
        if exe:
            with spawn_server(exe) as (_, base):
                return run_suite(base, os.path.basename(exe))
        print("no server binary found (looked for %s); using --reference" % ", ".join(DEFAULT_SPAWNS),
              file=sys.stderr)
    with ReferenceServer(args.model) as ref:
        return run_suite(ref.base_url, "reference")


if __name__ == "__main__":
    sys.exit(main())
