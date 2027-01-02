#!/usr/bin/env python3
"""Decode-throughput probe against the local Strata OpenAI-compatible server.

Usage: mi50_dec_bench.py [port] [runs] [max_tokens]
One line per run: wall time, token counts and the server-reported timings block.
Uses /v1/chat/completions (the only inference route Strata serve exposes).
"""
import json
import sys
import time
import urllib.request

port = sys.argv[1] if len(sys.argv) > 1 else "8080"
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 160

PROMPT = (
    "Explain, in about 150 words, why a copper wire heats up when current flows "
    "through it, and how that relates to the choice of wire gauge."
)


def main() -> None:
    for i in range(runs):
        body = json.dumps(
            {
                "model": "flash-next-ud-iq3xxs",
                "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": False,
            }
        ).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=1200) as resp:
            data = json.load(resp)
        el = time.time() - t0
        usage = data.get("usage", {})
        timings = data.get("timings", {})
        pn = usage.get("prompt_tokens") or 0
        cn = usage.get("completion_tokens") or 0
        print(
            f"run{i+1} wall={el:.2f}s prompt={pn} compl={cn} "
            f"tg={timings.get('predicted_per_second')} "
            f"pp={timings.get('prompt_per_second')} "
            f"draft_acc={timings.get('draft_n_accepted')}/{timings.get('draft_n')}"
        )


if __name__ == "__main__":
    main()
