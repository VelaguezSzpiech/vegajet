"""Native Mistral Tekken v15 tool protocol for the Nano-Vibe server.

The legacy Nano worker protocol lives in nano_vibe.py and is not changed here.
This module implements the checkpoint's native [AVAILABLE_TOOLS], [TOOL_CALLS],
[ARGS], and [TOOL_RESULTS] format for OpenAI-compatible agent clients such as
Vibe. Prompt rendering is checked against mistral_common golden files in
tests/data. Output parsing uses token IDs, not scraped marker text, so literal
marker text inside prose or JSON strings cannot become a tool call.
"""
from __future__ import annotations

import json
import math


_SYSTEM_ROLES = ("system", "developer")
_STRUCTURAL = ("[TOOL_CALLS]", "[THINK]", "[/THINK]", "[ARGS]", "[CALL_ID]")


class _NonFiniteJSON(ValueError):
    pass


def _reject_constant(value):
    raise _NonFiniteJSON(f"non-finite JSON number {value!r} is not RFC 8259")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise _NonFiniteJSON(f"non-finite JSON number {value!r} is not RFC 8259")
    return number


def _strict_loads(text):
    return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float)


_STRICT_DECODER = json.JSONDecoder(parse_constant=_reject_constant, parse_float=_finite_float)


def is_v15_request(query: dict, *, native: bool = False) -> bool:
    """Whether an explicitly native request needs the v15 tool/schema protocol.

    The X-Nano-Profile header opts in. Without it, every request stays on the
    production path, even if it carries tools, response_format, or tool history.
    """
    if not native:
        return False
    if query.get("tools") or query.get("response_format"):
        return True
    messages = query.get("messages")
    return isinstance(messages, list) and any(
        isinstance(message, dict)
        and (message.get("role") == "tool" or bool(message.get("tool_calls")))
        for message in messages
    )


def normalize_tools(tools) -> list[dict]:
    """Return the function schema shape emitted by mistral_common v15."""
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise ValueError("tools must be an array")
    normalized = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type", "function") != "function":
            raise ValueError("only function tools are supported")
        function = tool.get("function")
        if not isinstance(function, dict):
            raise ValueError("every tool needs a function object")
        name = function.get("name")
        description = function.get("description", "")
        parameters = function.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(name, str) or not name:
            raise ValueError("every tool needs a nonempty function.name")
        if description is None:
            description = ""
        if not isinstance(description, str) or not isinstance(parameters, dict):
            raise ValueError("invalid function description or parameters")
        # Key order is significant for prefix reuse and matches the golden
        # mistral_common rendering. Unsupported fields such as strict are
        # deliberately omitted rather than passed through to the model.
        normalized.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        })
    return normalized


def _response_schema(response_format):
    if response_format is None:
        return None
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be an object")
    kind = response_format.get("type")
    if kind == "json_schema":
        wrapper = response_format.get("json_schema")
        schema = wrapper.get("schema") if isinstance(wrapper, dict) else None
        if not isinstance(schema, dict):
            raise ValueError("json_schema response_format needs json_schema.schema")
        return schema
    if kind == "json_object":
        return {"anyOf": [{"type": "object"}, {"type": "array"}]}
    if kind in (None, "text"):
        return None
    raise ValueError(f"unsupported response_format type {kind!r}")


def _effort(value, default):
    value = value or default
    if value is None:
        return None
    word = str(value).strip().lower()
    levels = {
        "low": "low",
        "minimal": "low",
        "medium": "high",
        "high": "high",
        "xhigh": "max",
        "max": "max",
        "maximum": "max",
        "off": None,
        "none": None,
        "no_think": None,
        "disabled": None,
        "false": None,
    }
    if word not in levels:
        raise ValueError(f"unsupported reasoning_effort {value!r}; use low, high, max, or off")
    return levels[word]


def _content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("invalid message content part")
            kind = part.get("type")
            if kind == "text":
                text = part.get("text", "")
                if not isinstance(text, str):
                    raise ValueError("text content must be a string")
                parts.append(text)
            elif kind in ("image", "image_url"):
                raise ValueError("Nano-Vibe is text-only; image input is not supported")
            else:
                raise ValueError(f"unsupported message content type {kind!r}")
        return "".join(parts)
    raise ValueError("message content must be text or text parts")


def _arguments_json(value) -> str:
    """Normalize history arguments like mistral_common's v15 renderer."""
    if value is None:
        value = {}
    elif isinstance(value, str):
        if not value:
            value = {}
        else:
            try:
                value = _strict_loads(value)
            except _NonFiniteJSON:
                raise
            except ValueError:
                # Non-JSON strings remain strings; valid JSON strings keep
                # their parsed type, including numbers, arrays, and null.
                # Non-finite numbers are rejected above, not reclassified as text.
                pass
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _known_ids(message: dict) -> list[int]:
    known = message.get("token_ids")
    if known is None:
        return []
    if not isinstance(known, list) or any(type(token) is not int or not 0 <= token < 262144 for token in known):
        raise ValueError("invalid assistant token_ids")
    return known.copy()


class _Encoder:
    def __init__(self, tok, messages, tools, effort, response_format, continue_final):
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty array")
        if any(not isinstance(message, dict) for message in messages):
            raise ValueError("every message must be an object")
        self.tok = tok
        self.s = tok.special
        self.messages = messages
        self.tools = normalize_tools(tools)
        self.effort = _effort(effort, "high")
        self.schema = _response_schema(response_format)
        self.continue_final = bool(continue_final)
        self.ids = [tok.bos]
        self.pending_calls = 0
        self.previous_role = None
        self.at_end = False

    def _special(self, name):
        self.ids.append(self.s[name])

    def _text(self, text):
        if text:
            self.ids.extend(self.tok.encode(text))

    def _block(self, opening, text, closing):
        self._special(opening)
        self._text(text)
        self._special(closing)

    def _system(self, message):
        if self.previous_role == "assistant":
            raise ValueError("Unexpected role 'system' after role 'assistant'")
        self._block("[SYSTEM_PROMPT]", _content_text(message.get("content")), "[/SYSTEM_PROMPT]")
        self.previous_role = "system"

    def _user_group(self, group):
        parts = []
        for message in group:
            text = _content_text(message.get("content"))
            if text:
                parts.append(text)
        if not parts and self.at_end:
            parts = [""]
        if parts:
            self._block("[INST]", "\n\n".join(parts), "[/INST]")
        self.previous_role = "user"

    def _assistant_group(self, group):
        if any(message.get("tool_calls") for message in group[:-1]):
            raise ValueError("consecutive assistant tool calls need matching tool responses")
        for index, message in enumerate(group):
            reasoning = message.get("reasoning_content") or message.get("thinking")
            calls = message.get("tool_calls") or []
            if (index and not reasoning and not calls
                    and group[index - 1].get("content")):
                self._text("\n\n")
            if not isinstance(calls, list):
                raise ValueError("tool_calls must be an array")
            self.pending_calls += len(calls)
            known = _known_ids(message)
            if known:
                if len(group) != 1:
                    raise ValueError("token_ids history cannot be merged with another assistant turn")
                if self.s["[THINK]"] in known and self.s["[/THINK]"] not in known:
                    known = [token for token in known if token != self.tok.eos] + [self.s["[/THINK]"]]
                if known and known[-1] == self.tok.eos:
                    known.pop()
                self.ids.extend(known)
            else:
                if reasoning:
                    self._block("[THINK]", str(reasoning), "[/THINK]")
                content = message.get("content")
                if isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            raise ValueError("invalid assistant content part")
                        kind = part.get("type")
                        if kind == "thinking":
                            self._block("[THINK]", str(part.get("thinking", "")), "[/THINK]")
                        elif kind == "text":
                            self._text(part.get("text", ""))
                        elif kind in ("image", "image_url"):
                            raise ValueError("Nano-Vibe is text-only; image input is not supported")
                        else:
                            raise ValueError(f"unsupported assistant content type {kind!r}")
                elif content is not None and not isinstance(content, str):
                    raise ValueError("assistant content must be text or content parts")
                else:
                    self._text(content or "")
                for call in calls:
                    if not isinstance(call, dict):
                        raise ValueError("every tool call must be an object")
                    function = call.get("function", call)
                    if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
                        raise ValueError("every tool call needs function.name")
                    self._special("[TOOL_CALLS]")
                    self._text(function["name"])
                    self._special("[ARGS]")
                    self._text(_arguments_json(function.get("arguments")))
                if not reasoning and not content and not calls:
                    raise ValueError("Invalid assistant message: empty content without reasoning or tool calls")
        if not (self.continue_final and self.at_end):
            self.ids.append(self.tok.eos)
        self.previous_role = "assistant"

    def _tool(self, message):
        content = message.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, allow_nan=False)
        self._block("[TOOL_RESULTS]", content, "[/TOOL_RESULTS]")
        self.pending_calls -= 1
        if self.pending_calls < 0:
            raise ValueError("more tool responses than function calls")
        self.previous_role = "tool"

    def _settings(self):
        if self.tools:
            self._block("[AVAILABLE_TOOLS]", json.dumps(self.tools, ensure_ascii=False, allow_nan=False), "[/AVAILABLE_TOOLS]")
        settings = {}
        if self.schema is not None:
            settings["json_schema"] = self.schema
        if self.effort is not None:
            settings["reasoning_effort"] = self.effort
        if settings:
            self._block("[MODEL_SETTINGS]", json.dumps(settings, ensure_ascii=False, allow_nan=False), "[/MODEL_SETTINGS]")

    def encode(self):
        # mistral_common places tools/settings before the first user or tool
        # turn. Leading system turns stay before them; an assistant prefill
        # before the first user remains before them as well.
        first = next((index for index, message in enumerate(self.messages)
                      if message.get("role") in ("user", "tool")), len(self.messages))
        index = 0
        while index < first:
            message = self.messages[index]
            role = message.get("role")
            if role in _SYSTEM_ROLES:
                self._system(message)
                index += 1
            elif role == "assistant":
                end = index + 1
                while end < first and self.messages[end].get("role") == "assistant":
                    end += 1
                self.at_end = end == len(self.messages)
                self._assistant_group(self.messages[index:end])
                index = end
            else:
                raise ValueError(f"unexpected leading role {role!r}")
        self._settings()
        while index < len(self.messages):
            message = self.messages[index]
            role = message.get("role")
            self.at_end = index == len(self.messages) - 1
            if role in _SYSTEM_ROLES:
                self._system(message)
                index += 1
            elif role == "user":
                end = index + 1
                while end < len(self.messages) and self.messages[end].get("role") == "user":
                    end += 1
                self.at_end = end == len(self.messages)
                self._user_group(self.messages[index:end])
                index = end
            elif role == "assistant":
                end = index + 1
                while end < len(self.messages) and self.messages[end].get("role") == "assistant":
                    end += 1
                self.at_end = end == len(self.messages)
                self._assistant_group(self.messages[index:end])
                index = end
            elif role == "tool":
                self._tool(message)
                index += 1
            else:
                raise ValueError("unknown role " + str(role))
        last_role = self.messages[-1].get("role")
        if last_role == "assistant" and not self.continue_final:
            raise ValueError("Expected last role User or Tool (or Assistant with prefix) for serving but got assistant")
        if last_role in _SYSTEM_ROLES:
            raise ValueError("the last message must be from the user, tool, or a continued assistant")
        if self.pending_calls:
            raise ValueError("Not the same number of function calls and responses")
        if self.effort is None and last_role in ("user", "tool"):
            self._special("[THINK]")
            self._special("[/THINK]")
        return self.ids


def encode_v15(tok, messages, tools=None, effort="high", response_format=None, continue_final=False):
    """Encode an OpenAI-style request with the native Tekken v15 template."""
    return _Encoder(tok, messages, tools, effort, response_format, continue_final).encode()


def _json_object(raw: str):
    """Return (argument JSON, trailing text), or None for an invalid object."""
    stripped = raw.lstrip()
    if not stripped:
        return None
    try:
        value, end = _STRICT_DECODER.raw_decode(stripped)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict):
        return None
    return stripped[:end], stripped[end:]


def message_v15(tok, out, request_id=0, allowed_tools=None, parallel=True):
    """Parse generated token IDs into an OpenAI assistant message.

    Returns (message, finish_reason). Incomplete or unknown calls are returned
    as text and are never emitted for execution. Reasoning and visible content
    remain separate, and every emitted call receives a unique ID.
    """
    if not isinstance(out, list) or not out or any(type(token) is not int for token in out):
        raise ValueError("invalid generated token IDs")
    s = tok.special
    eos = tok.eos
    complete = out[-1] == eos
    body = out[:-1] if complete else out
    think_tag, think_end = s["[THINK]"], s["[/THINK]"]
    calls_tag, args_tag, call_id_tag = s["[TOOL_CALLS]"], s["[ARGS]"], s["[CALL_ID]"]
    structural = {calls_tag, think_tag, think_end, args_tag, call_id_tag}
    allowed = set(allowed_tools) if allowed_tools is not None else None
    reasoning_parts, content_parts, calls = [], [], []
    call_ids = set()
    malformed = False

    def raw(start, end):
        return tok.decode(body[start:end])

    def valid_name(name):
        name = name.strip()
        return bool(name) and len(name) <= 256 and not any(character in name for character in "<>\n\r") and (
            allowed is None or name in allowed
        )

    def add_call(name, arguments, call_id=None):
        nonlocal malformed
        name = name.strip()
        # Vibe discards cut-off calls. Never turn a complete-looking prefix
        # into an executable call unless the model actually closed the turn.
        if not complete or not valid_name(name):
            malformed = True
            return False
        base = (call_id or f"nano-{request_id}-call-{len(calls) + 1}").strip()
        if not base:
            base = f"nano-{request_id}-call-{len(calls) + 1}"
        unique = base
        suffix = 2
        while unique in call_ids:
            unique = f"{base}-{suffix}"
            suffix += 1
        call_ids.add(unique)
        calls.append({
            "id": unique,
            "index": len(calls),
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        })
        return True

    def parse_array(start):
        """Read the accepted [TOOL_CALLS][{...}] compatibility form."""
        end = start
        while end < len(body) and body[end] not in structural:
            end += 1
        text = raw(start, end).strip()
        if not text.startswith("["):
            return None
        try:
            items = _strict_loads(text)
        except (ValueError, RecursionError):
            return None
        if not isinstance(items, list) or not items:
            return None
        parsed = []
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                return None
            if item.get("id") is not None and not isinstance(item.get("id"), str):
                return None
            arguments = item.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = _strict_loads(arguments)
                except (ValueError, RecursionError):
                    return None
            if not isinstance(arguments, dict):
                return None
            try:
                normalized = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
            except (ValueError, RecursionError):
                return None
            parsed.append((item["name"], normalized, item.get("id")))
        return end, parsed

    index = 0
    while index < len(body):
        token = body[index]
        if token == think_tag:
            end = index + 1
            while end < len(body) and body[end] != think_end:
                end += 1
            reasoning_parts.append(raw(index + 1, end))
            index = end + 1 if end < len(body) else end
            continue
        if token == think_end:
            index += 1
            continue
        if token != calls_tag:
            end = index + 1
            while end < len(body) and body[end] not in (think_tag, think_end, calls_tag):
                end += 1
            content_parts.append(raw(index, end))
            index = end
            continue

        start = index
        index += 1
        if not parallel and calls:
            end = index
            while end < len(body) and body[end] not in structural:
                end += 1
            content_parts.append(raw(start, end))
            index = end
            continue
        array = parse_array(index)
        if array is not None:
            end, items = array
            # Validate the whole array before emitting any item. A mixed
            # valid/unknown array is text, never a partial execution plus a
            # second conflicting copy in visible content.
            if not complete or any(not valid_name(name) for name, _, _ in items):
                content_parts.append(raw(start, end))
                malformed = True
            else:
                for name, arguments, call_id in items:
                    add_call(name, arguments, call_id)
            index = end
            continue

        # Name, optional [CALL_ID], then mandatory [ARGS].
        end = index
        while end < len(body) and body[end] not in structural:
            end += 1
        name = raw(index, end).strip()
        index = end
        call_id = None
        if index < len(body) and body[index] == call_id_tag:
            index += 1
            end = index
            while end < len(body) and body[end] not in structural:
                end += 1
            call_id = raw(index, end).strip()
            index = end
        if index >= len(body) or body[index] != args_tag:
            content_parts.append(raw(start, index))
            malformed = True
            continue
        index += 1
        end = index
        while end < len(body) and body[end] not in structural:
            end += 1
        arguments_raw = raw(index, end)
        index = end
        parsed = _json_object(arguments_raw)
        if parsed is None:
            content_parts.append(raw(start, index))
            malformed = True
            continue
        arguments, trailing = parsed
        if add_call(name, arguments, call_id):
            if trailing:
                content_parts.append(trailing)
        else:
            content_parts.append(raw(start, index))

    if malformed and calls:
        # Do not execute a valid prefix of a response that also contains a
        # malformed or unknown call. Preserve the valid call as diagnostic text.
        for call in calls:
            function = call["function"]
            content_parts.append(f"[TOOL_CALLS]{function['name']}[ARGS]{function['arguments']}")
        calls.clear()

    message = {
        "role": "assistant",
        "content": "".join(content_parts),
        "token_ids": out,
    }
    reasoning = "".join(reasoning_parts)
    if reasoning:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = calls
    if calls and not malformed:
        finish = "tool_calls"
    else:
        finish = "stop" if complete else "length"
    return message, finish
