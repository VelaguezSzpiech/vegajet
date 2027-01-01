#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""C6: Matched A/B/A benchmark comparator (Acceptance #5 & bench.csv schema)."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import statistics
import time
from pathlib import Path

import httpx

BENCH_HEADER = [
    "arm", "trial", "utc", "commit", "plugin_sha", "hsaco_sha", "model_sha",
    "tp", "device_set", "context", "prompt_ids", "emitted_ids", "warmup",
    "ttft_ms", "prefill_tok_s", "decode_ms_per_token", "decode_tok_s",
    "peak_bytes_per_rank", "dispatch_trace", "health_log", "verdict",
]


def run_burst(base_url: str, model: str, prompt: str, max_tokens: int = 48) -> dict:
    t0 = time.perf_counter()
    first_tok_t = None
    tokens_out = 0
    content_parts = []
    with httpx.stream(
        "POST",
        f"{base_url}/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        },
        timeout=180.0,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            ev = json.loads(body)
            delta = ev["choices"][0].get("delta", {})
            tok = delta.get("content") or delta.get("reasoning_content") or ""
            if tok:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                tokens_out += 1
                content_parts.append(tok)
    t1 = time.perf_counter()
    ttft_ms = ((first_tok_t or t1) - t0) * 1000.0
    decode_s = max(1e-6, t1 - (first_tok_t or t0))
    decode_tok_s = max(0, tokens_out - 1) / decode_s if tokens_out > 1 else 0.0
    decode_ms_per_tok = 1000.0 / decode_tok_s if decode_tok_s > 0 else 0.0
    return {
        "ttft_ms": round(ttft_ms, 3),
        "decode_ms_per_token": round(decode_ms_per_tok, 3),
        "decode_tok_s": round(decode_tok_s, 3),
        "tokens_out": tokens_out,
        "text": "".join(content_parts),
    }


def evaluate_aba(control_a1: list[float], plugin_b: list[float], control_a2: list[float]) -> dict:
    """Apply Acceptance #5 rule: >1% improvement vs BOTH control medians beyond drift."""
    med_a1 = statistics.median(control_a1)
    med_b = statistics.median(plugin_b)
    med_a2 = statistics.median(control_a2)
    drift_pct = abs(med_a2 - med_a1) / max(1e-9, min(med_a1, med_a2)) * 100.0
    gain_vs_a1 = (med_b - med_a1) / max(1e-9, med_a1) * 100.0
    gain_vs_a2 = (med_b - med_a2) / max(1e-9, med_a2) * 100.0
    min_gain = min(gain_vs_a1, gain_vs_a2)
    if drift_pct > 2.0:
        verdict = "INCONCLUSIVE_DRIFT"
    elif min_gain > 1.0 and min_gain > drift_pct:
        verdict = "ACCELERATED"
    else:
        verdict = "FUNCTIONAL_ONLY"
    return {
        "med_a1": med_a1,
        "med_b": med_b,
        "med_a2": med_a2,
        "drift_pct": round(drift_pct, 3),
        "gain_vs_a1_pct": round(gain_vs_a1, 3),
        "gain_vs_a2_pct": round(gain_vs_a2, 3),
        "verdict": verdict,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b")
    ap.add_argument("--arm", choices=["control_a1", "plugin_b", "control_a2"], required=True)
    ap.add_argument("--bursts", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--burst-sleep", type=float, default=10.0)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--commit", default="local")
    ap.add_argument("--plugin-sha", default="local")
    ap.add_argument("--hsaco-sha", default="local")
    ap.add_argument("--model-sha", default="local")
    ap.add_argument("--device-set", default="0,2")
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--dispatch-trace", default="")
    ap.add_argument("--health-log", default="")
    args = ap.parse_args()

    prompt = "Explain how tensor parallelism splits an MLP layer across two GPUs in concise technical bullets."
    write_header = not args.csv.exists() or args.csv.stat().st_size == 0
    with open(args.csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BENCH_HEADER)
        if write_header:
            w.writeheader()
        for trial in range(args.bursts):
            res = run_burst(args.base_url, args.model, prompt, max_tokens=args.max_tokens)
            w.writerow({
                "arm": args.arm,
                "trial": trial,
                "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "commit": args.commit,
                "plugin_sha": args.plugin_sha,
                "hsaco_sha": args.hsaco_sha,
                "model_sha": args.model_sha,
                "tp": 2,
                "device_set": args.device_set,
                "context": args.context,
                "prompt_ids": "pending_return_ids",
                "emitted_ids": res["tokens_out"],
                "warmup": 1 if trial == 0 else 0,
                "ttft_ms": res["ttft_ms"],
                "prefill_tok_s": 0.0,
                "decode_ms_per_token": res["decode_ms_per_token"],
                "decode_tok_s": res["decode_tok_s"],
                "peak_bytes_per_rank": 0,
                "dispatch_trace": args.dispatch_trace,
                "health_log": args.health_log,
                "verdict": "WARMUP" if trial == 0 else "MEASURED",
            })
            f.flush()
            if trial + 1 < args.bursts:
                time.sleep(args.burst_sleep)


if __name__ == "__main__":
    main()
