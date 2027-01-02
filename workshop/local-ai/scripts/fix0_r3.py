#!/usr/bin/env python3
"""Fix 0 R3: another follow-up on the same conversation, reusing the 262K prefix cache."""
import argparse, json, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--model", required=True)
ap.add_argument("--target-tokens", type=int, required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--prompt-file", default="")
a = ap.parse_args()

def post(path, body):
    req = urllib.request.Request(a.url + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))

if a.prompt_file:
    text = open(a.prompt_file).read()
else:
    base = json.load(open("$HOME/local-ai/results/flash-20261108-68k.request.json"))
    text = "\n\n".join(m["content"] for m in base["messages"]) * 8
def count_tokens(s):
    return post("/v1/messages/count_tokens", {"model": "claude-3-5-sonnet",
                "messages": [{"role": "user", "content": s}]})["input_tokens"]
lo, hi, best = 1, len(text), 1
while lo <= hi:
    mid = (lo + hi) // 2
    if count_tokens(text[:mid]) > a.target_tokens:
        hi = mid - 1
    else:
        best, lo = mid, mid + 1
prompt = text[:best]
print("prompt tokens", count_tokens(prompt))

prev = json.load(open(f"$HOME/local-ai/results/fix0-{a.label}.json"))
q1 = "In one short paragraph, restate the main conclusion and any configuration constants."
q2 = "Name one risk of relying on that conclusion and one check that would falsify it."
msgs = [{"role": "user", "content": prompt},
        {"role": "assistant", "content": prev["r1"]["choices"][0]["message"].get("content") or ""},
        {"role": "user", "content": q1},
        {"role": "assistant", "content": prev["r2"]["choices"][0]["message"].get("content") or ""},
        {"role": "user", "content": q2}]
r3 = post("/v1/chat/completions", {"model": a.model, "messages": msgs, "max_tokens": 256,
                                   "temperature": 0, "reasoning_effort": "none"})
t = r3["timings"]
print(f"R3 prompt_n {t['prompt_n']} cache_n {t.get('cache_n')} prefill {t['prompt_per_second']:.1f} t/s "
      f"decode {t['predicted_per_second']:.2f} t/s completion {r3['usage']['completion_tokens']}")
prev["r3"] = r3
json.dump(prev, open(f"$HOME/local-ai/results/fix0-{a.label}.json", "w"))
