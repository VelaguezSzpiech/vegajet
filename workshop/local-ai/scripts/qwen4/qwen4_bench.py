#!/usr/bin/env python3
"""Qwen4 endpoint benchmark: single-stream and N-parallel decode speed via llama-server /v1/chat/completions.
Reports server-side timings (predicted_per_second, prompt_per_second) and draft acceptance when present.
usage: qwen4_bench.py --port 8091 [--parallel 1,4] [--tokens 256] [--effort off]"""
import argparse, json, time, urllib.request, concurrent.futures as cf

PROMPTS = [
    "Write a Python function that parses an ISO-8601 duration string like P3DT4H5M into seconds, with tests.",
    "Explain how a B-tree index differs from an LSM tree, with the trade-offs for write-heavy workloads.",
    "Write a bash script that finds the 20 largest files under a directory and prints them human-readable.",
    "Summarise the causes of the 1929 stock market crash in five bullet points.",
    "Implement a thread-safe LRU cache in C++17 with a short usage example.",
    "Translate into German: The quick brown fox jumps over the lazy dog near the river bank.",
    "Write a SQL query that returns the top 3 customers by revenue per country from orders(customer, country, amount).",
    "Describe step by step how TLS 1.3 establishes a session key.",
]

def one(port, prompt, tokens, effort):
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens,
            "temperature": 0, "stream": False,
            # Qwen4 template: effort 'off' must be expressed as enable_thinking=false (it raises on
            # enable_thinking=true + reasoning_effort=off, and llama-server sets enable_thinking by default)
            "chat_template_kwargs": ({"enable_thinking": False} if effort == "off"
                                     else {"enable_thinking": True, "reasoning_effort": effort})}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    wall = time.time() - t
    tm = r.get("timings", {})
    msg = r["choices"][0]["message"]
    return {"wall": wall, "n": r.get("usage", {}).get("completion_tokens", 0),
            "tg": tm.get("predicted_per_second"), "pp": tm.get("prompt_per_second"),
            "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"),
            "text": (msg.get("content") or "")[:120].replace("\n", " ")}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8091); ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--parallel", default="1,4"); ap.add_argument("--effort", default="off")
    a = ap.parse_args()
    one(a.port, "Say OK.", 8, a.effort)  # warm-up
    for p in [int(x) for x in a.parallel.split(",")]:
        t = time.time()
        with cf.ThreadPoolExecutor(p) as ex:
            res = list(ex.map(lambda i: one(a.port, PROMPTS[i % len(PROMPTS)], a.tokens, a.effort), range(p)))
        wall = time.time() - t
        tot = sum(r["n"] for r in res)
        tgs = [r["tg"] for r in res if r["tg"]]
        acc = [(r["draft_acc"], r["draft_n"]) for r in res if r["draft_n"]]
        accs = f" draft accept {sum(x for x, _ in acc)}/{sum(y for _, y in acc)}" if acc else ""
        print(f"B={p}: per-stream tg {min(tgs):.1f}-{max(tgs):.1f} tok/s, aggregate {tot / wall:.1f} tok/s "
              f"({tot} tok in {wall:.1f}s), pp {res[0]['pp']:.0f} tok/s{accs}")
        print(f"      sample: {res[0]['text']}")

if __name__ == "__main__":
    main()
