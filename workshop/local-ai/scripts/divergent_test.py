#!/usr/bin/env python3
"""Divergent-history gate for draft-mtp (triage action 2).

Starts nothing itself: expects a llama-server on 127.0.0.1:18111 (MTP arm) or 18112 (no-draft arm).
Drops the reasoning_content of turn 1 from the history so the second request's prefix diverges, then
checks that turn 2 still answers with both constants and a unittest suite and finishes with stop.

Usage: divergent_test.py <mtp|nodraft> [--port N]
Writes /tmp/divergent-<arm>.json and prints a one-line verdict.
"""
import argparse
import json
import sys
import urllib.request

ROOT = "$HOME/local-ai"
FIXTURE = f"{ROOT}/results/flash-20261108-8k.request.json"
T2 = ("Write a compact runnable unittest suite for the corrected page function: empty input, zero size, "
      "full page, short last page, start past end, and each negative argument. Use concrete expected lists "
      "and exception assertions. State both configuration constants again.")


def call(url, body, timeout=1800):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["mtp", "nodraft"])
    ap.add_argument("--port", type=int)
    a = ap.parse_args()
    port = a.port or (18111 if a.arm == "mtp" else 18112)
    url = f"http://127.0.0.1:{port}/v1/chat/completions"

    q = json.load(open(FIXTURE))
    r1 = call(url, q)
    m = r1["choices"][0]["message"]
    # deliberately omit reasoning_content / anything the model may have emitted besides content
    q["messages"].append({"role": "assistant", "content": m.get("content") or ""})
    q["messages"].append({"role": "user", "content": T2})
    q["max_tokens"] = 1536
    r2 = call(url, q)
    c = r2["choices"][0]["message"].get("content") or ""
    t1 = r1["timings"]
    t2 = r2["timings"]
    ok = ("7" in c) and ("1536" in c) and ("unittest" in c) and r2["choices"][0]["finish_reason"] == "stop"
    print(f"T1 tg={t1.get('predicted_per_second', 0):.2f} n={t1.get('predicted_n')} | "
          f"T2 prompt_n={t2.get('prompt_n')} cache_n={t2.get('cache_n')} "
          f"tg={t2.get('predicted_per_second', 0):.2f} finish={r2['choices'][0]['finish_reason']}")
    print(f"constants_present={('7' in c) and ('1536' in c)} unittest={('unittest' in c)} -> {'PASS' if ok else 'FAIL'}")
    json.dump([r1, r2], open(f"/tmp/divergent-{a.arm}.json", "w"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
