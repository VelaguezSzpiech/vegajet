#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Shared reasoning effort translation and deterministic prompt prefix normalization."""
import json
import re

VALID_EFFORTS = ("max", "high", "medium", "low", "off")
EFFORT_ALIASES = {
    "max": "max",
    "xhigh": "max",
    "high": "high",
    "medium": "medium",
    "med": "medium",
    "low": "low",
    "off": "off",
    "none": "off",
    "no_think": "off",
    "minimal": "off",
}

VOLATILE_PREFIX_RE = re.compile(
    r"^(?:\[?\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\]?\s*)+"
)


def normalize_effort(raw, default="max"):
    if raw is None or str(raw).strip() == "":
        return default
    key = str(raw).strip().lower()
    if key not in EFFORT_ALIASES:
        raise ValueError(f"Unsupported effort {raw!r}; choose one of {', '.join(VALID_EFFORTS)}")
    return EFFORT_ALIASES[key]


def translate_payload(backend, payload, effort=None, thinking_budget=None):
    """Translate unified effort/thinking_budget into backend-native OpenAI payload fields.

    Returns a new dict without mutating payload.
    """
    out = dict(payload)
    extra = out.get("extra_body") if isinstance(out.get("extra_body"), dict) else {}
    if thinking_budget is None:
        thinking_budget = out.get("thinking_budget", extra.get("thinking_budget"))
    raw_e = effort or out.get("reasoning_effort") or extra.get("reasoning_effort")
    eff = normalize_effort(raw_e, default="max")

    if backend == "hy41":
        out["reasoning_effort"] = eff
        if thinking_budget is not None:
            out["thinking_budget"] = int(thinking_budget)
        if out.get("max_completion_tokens") is None and out.get("max_tokens") is None:
            out["max_tokens"] = 16384
    elif backend == "nano":
        wire = "none" if eff == "off" else eff
        out["reasoning_effort"] = wire
        budget = out.pop("max_tokens", None) or out.get("max_completion_tokens") or 16384
        out["max_completion_tokens"] = int(budget)
        out.pop("thinking_budget", None)
    elif backend == "qwen4":
        wire = "off" if eff == "off" else ("xhigh" if eff == "max" else eff)
        out["reasoning_effort"] = wire
        if eff == "off":
            kwargs = dict(out.get("chat_template_kwargs") or {})
            kwargs["enable_thinking"] = False
            out["chat_template_kwargs"] = kwargs
        if out.get("max_completion_tokens") is None and out.get("max_tokens") is None:
            out["max_tokens"] = 16384
        if thinking_budget is not None:
            out["thinking_budget"] = int(thinking_budget)
    elif backend == "ds41":
        # Honest mapping: untouched merge4f/iq supports native <think> on vs </think> off only.
        out["reasoning_effort"] = "off" if eff == "off" else "max"
        if out.get("max_completion_tokens") is None and out.get("max_tokens") is None:
            out["max_tokens"] = 16384
        out.pop("thinking_budget", None)
    else:
        raise ValueError(f"Unknown backend {backend!r}")
    return out


def canonicalize_messages(messages, strip_leading_timestamp=False):
    """Ensure deterministic byte-identical static prompt prefixes for KV prefix caching."""
    if not isinstance(messages, list):
        return messages
    out = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        item = {}
        for k in sorted(msg.keys()):
            v = msg[k]
            if k == "content" and isinstance(v, str) and strip_leading_timestamp and idx == 0:
                v = VOLATILE_PREFIX_RE.sub("", v, count=1)
            item[k] = v
        out.append(item)
    return out


def canonical_json_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
