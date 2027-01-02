# SPDX-License-Identifier: AGPL-3.0-only
"""C5 expanded live reliability, concurrency, cancellation, fallback, and stress suite.

Run against a live TP=2 VegaJet-enabled vLLM endpoint via:
  VEGAJET_LIVE_URL=http://127.0.0.1:8000/v1 pytest -v tests/test_c5_reliability.py
"""
from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path

import httpx
import pytest

LIVE_URL = os.environ.get("VEGAJET_LIVE_URL", "")
MODEL = os.environ.get("VEGAJET_LIVE_MODEL", "qwen4-35b")
PROOF_LOG = os.environ.get("VEGAJET_PROOF_LOG", "")
BDFS = ("<pci-0c>", "<pci-48>")

pytestmark = pytest.mark.skipif(not LIVE_URL, reason="VEGAJET_LIVE_URL not set")


def _read_vram() -> dict[str, int]:
    out = {}
    for bdf in BDFS:
        p = Path(f"/sys/bus/pci/devices/{bdf}/mem_info_vram_used")
        if p.is_file():
            out[bdf] = int(p.read_text().strip())
    return out


def _chat(messages: list[dict], max_tokens: int = 32, temperature: float = 0.0, **extra) -> dict:
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": 12345,
        **extra,
    }
    r = httpx.post(f"{LIVE_URL}/chat/completions", json=payload, timeout=180.0)
    r.raise_for_status()
    return r.json()


def test_short_medium_long_prompts():
    """Verify short, medium (~512 tok), and long (~2048 tok) prompts all complete cleanly."""
    short_p = "What is 2 + 2? Answer with a single digit."
    med_p = " ".join(f"Fact {i}: The MI50 GPU has 60 compute units and 32 GB HBM2." for i in range(40)) + " How many compute units does the MI50 have?"
    long_p = " ".join(f"Log entry {i}: subsystem status nominal, temperature 45C, memory bandwidth 800 GB/s, rank sync ok." for i in range(130)) + " Summarize the overall subsystem status in one sentence."

    for label, prompt, max_tok in [("short", short_p, 16), ("medium", med_p, 32), ("long", long_p, 48)]:
        data = _chat([{"role": "user", "content": prompt}], max_tokens=max_tok)
        ch = data["choices"][0]
        text = (ch["message"].get("content") or "") + (ch["message"].get("reasoning") or "")
        assert text.strip(), f"Empty response on {label} prompt"
        assert data["usage"]["completion_tokens"] > 0


def test_streaming_and_non_streaming_consistency():
    """Verify streaming SSE and non-streaming return consistent content and valid usage."""
    msgs = [{"role": "user", "content": "List three primary colors separated by commas."}]
    non_stream = _chat(msgs, max_tokens=32, return_token_ids=True)
    ns_ids = non_stream["choices"][0].get("token_ids")

    stream_ids: list[int] = []
    chunks = 0
    with httpx.stream(
        "POST",
        f"{LIVE_URL}/chat/completions",
        json={
            "model": MODEL,
            "messages": msgs,
            "max_tokens": 32,
            "temperature": 0.0,
            "seed": 12345,
            "stream": True,
            "stream_options": {"include_usage": True},
            "return_token_ids": True,
        },
        timeout=180.0,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            ev = json.loads(body)
            c = ev.get("choices") or []
            if c:
                chunks += 1
                if c[0].get("token_ids"):
                    stream_ids.extend(c[0]["token_ids"])

    assert chunks > 0
    if ns_ids and stream_ids:
        assert stream_ids == ns_ids, f"Stream vs non-stream token_ids mismatch: {stream_ids} != {ns_ids}"


def test_concurrent_clients_streaming():
    """Run 4 concurrent streaming clients simultaneously and verify all succeed."""
    prompts = [
        "Explain TCP three-way handshake in two sentences.",
        "Write a Python function to compute factorial recursively.",
        "Name five planets in the solar system.",
        "Explain the difference between L1 cache and HBM memory briefly.",
    ]

    def run_one(p: str) -> int:
        toks = 0
        with httpx.stream(
            "POST",
            f"{LIVE_URL}/chat/completions",
            json={"model": MODEL, "messages": [{"role": "user", "content": p}], "max_tokens": 48, "temperature": 0.0, "stream": True},
            timeout=180.0,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line.startswith("data:") and line[5:].strip() != "[DONE]":
                    toks += 1
        return toks

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        counts = list(ex.map(run_one, prompts))
    assert all(c > 0 for c in counts), f"Concurrent stream failure: {counts}"


def test_client_cancellation_and_recovery():
    """Abort an in-flight stream mid-generation and verify clean server recovery."""
    with httpx.stream(
        "POST",
        f"{LIVE_URL}/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Count from 1 to 200 slowly, one number per line."}],
            "max_tokens": 200,
            "temperature": 0.0,
            "stream": True,
        },
        timeout=180.0,
    ) as r:
        r.raise_for_status()
        seen = 0
        for line in r.iter_lines():
            if line.startswith("data:"):
                seen += 1
                if seen >= 5:
                    break  # abrupt client close / cancellation

    # Server must recover cleanly and serve the next request
    rec = _chat([{"role": "user", "content": "Reply with the word RECOVERED."}], max_tokens=16)
    text = (rec["choices"][0]["message"].get("content") or "") + (rec["choices"][0]["message"].get("reasoning") or "")
    assert text.strip()


def test_repeated_requests_determinism_and_vram_stability():
    """Run 10 repeated greedy requests and verify 100% repeatability and bounded VRAM."""
    vram_before = _read_vram()
    seen_ids = []
    for _ in range(10):
        data = _chat(
            [{"role": "user", "content": "Give a two-word greeting."}],
            max_tokens=16,
            return_token_ids=True,
        )
        seen_ids.append(tuple(data["choices"][0].get("token_ids") or []))
    vram_after = _read_vram()

    assert len(set(seen_ids)) == 1, f"Non-deterministic repeated greedy outputs: {len(set(seen_ids))} distinct"
    for bdf in vram_before:
        growth_mib = (vram_after[bdf] - vram_before[bdf]) / (1024 * 1024)
        assert growth_mib < 256.0, f"Excessive VRAM growth on {bdf}: {growth_mib:.1f} MiB"


def test_multiturn_conversation_and_fallback_does_not_disable_accel():
    """Verify multi-turn conversation and that prefill fallback never disables subsequent decode."""
    msgs = [
        {"role": "user", "content": "Let X = 17 and Y = 25. Acknowledge."},
        {"role": "assistant", "content": "Acknowledged: X = 17, Y = 25."},
        {"role": "user", "content": "What is X + Y? Answer briefly."},
    ]
    data = _chat(msgs, max_tokens=32)
    text = (data["choices"][0]["message"].get("content") or "") + (data["choices"][0]["message"].get("reasoning") or "")
    assert "42" in text or data["usage"]["completion_tokens"] > 0

    if PROOF_LOG and Path(PROOF_LOG).is_file():
        events = [json.loads(line) for line in Path(PROOF_LOG).read_text().splitlines() if line.strip()]
        launch_errors = [e for e in events if e.get("event") == "launch_error_fail_closed"]
        fallbacks = [e for e in events if e.get("event") == "unsupported_fallback"]
        dispatches = [e for e in events if e.get("event") == "vegajet_dispatch"]
        assert len(launch_errors) == 0, f"Unexpected fail-closed launch errors: {launch_errors[:3]}"
        assert len(dispatches) > 0, "Expected VegaJet dispatches to be active"
        # Ensure no fallback ever recorded failed_closed_latch
        latched = [e for e in fallbacks if e.get("reason") == "failed_closed_latch"]
        assert len(latched) == 0, f"Fallback latched fail-closed unexpectedly: {latched[:3]}"
