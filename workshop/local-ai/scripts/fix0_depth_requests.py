#!/usr/bin/env python3
"""Fix 0: two-request steady-state decode through the Strata serve API.

Request 1 sends a long prompt, request 2 reuses its prefix plus a short question.
The prompt is calibrated with /v1/messages/count_tokens so the token count is exact
instead of a chars/token guess.
"""
import argparse, json, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--model", required=True)
ap.add_argument("--target-tokens", type=int, required=True)
ap.add_argument("--max-new", type=int, default=64)
ap.add_argument("--label", required=True)
ap.add_argument("--prompt-file", default="")
ap.add_argument("--lookup-note", default="")
a = ap.parse_args()

if a.prompt_file:
    text = open(a.prompt_file).read()
else:
    base = json.load(open("$HOME/local-ai/results/flash-20261108-68k.request.json"))
    base_text = "\n\n".join(m["content"] for m in base["messages"])
    text = base_text * 8  # plenty for 262K at ~3.3 chars/token

def post(path, body):
    req = urllib.request.Request(a.url + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))

def count_tokens(s):
    return post("/v1/messages/count_tokens",
                {"model": "claude-3-5-sonnet", "messages": [{"role": "user", "content": s}]})["input_tokens"]

lo, hi, best = 1, len(text), 1
while lo <= hi:
    mid = (lo + hi) // 2
    n = count_tokens(text[:mid])
    if n > a.target_tokens:
        hi = mid - 1
    else:
        best, lo = mid, mid + 1
prompt = text[:best]
n = count_tokens(prompt)
print(f"calibrated prompt: {n} tokens, {len(prompt)} chars")

messages = [{"role": "user", "content": prompt}]

def call(msgs, max_tokens, tag):
    body = {"model": a.model, "messages": msgs, "max_tokens": max_tokens,
            "temperature": 0, "reasoning_effort": "none"}
    t = time.time()
    r = post("/v1/chat/completions", body)
    w = time.time() - t
    t1 = r["timings"]
    print(f"{tag} wall {w:.0f}s prompt_n {t1['prompt_n']} cache_n {t1.get('cache_n')} "
          f"prefill {t1['prompt_per_second']:.1f} t/s decode {t1['predicted_per_second']:.2f} t/s")
    return r, w

r1, w1 = call(messages, a.max_new, "R1")
messages.append({"role": "assistant", "content": r1["choices"][0]["message"].get("content") or ""})
messages.append({"role": "user", "content": "In one short paragraph, restate the main conclusion and any configuration constants."})
r2, w2 = call(messages, min(256, a.max_new * 4), "R2")
json.dump({"label": a.label, "prompt_tokens": n, "r1": r1, "r2": r2, "wall1": w1, "wall2": w2},
          open(f"$HOME/local-ai/results/fix0-{a.label}.json", "w"))
