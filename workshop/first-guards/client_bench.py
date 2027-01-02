"""Tiny llama-server test harness: speed + one real agentic-style coding request.

Usage:
  E:\LocalAI\mi50\venv\Scripts\python.exe E:\LocalAI\mi50\client_bench.py --port 18110
  ... --prompt-tokens 32000 --gen 256      # long-context decode measurement
  ... --skip-coding
"""
import argparse
import json
import time
import urllib.request

CODE_TASK = (
    "You are a coding agent. In this repo there is a Python function "
    "`def parse_kv(lines):` that should parse KEY=VALUE lines, strip surrounding quotes and "
    "trailing comments, and skip blank lines and full-line comments. Write the complete function "
    "plus a pytest test module covering quoted values, inline comments, blank lines and malformed "
    "lines. Output only code."
)


def post(port, path, payload):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req, timeout=1800))


def run(port, name, messages, gen):
    t0 = time.time()
    r = post(port, "/v1/chat/completions", {
        "messages": messages, "max_tokens": gen, "temperature": 0.0, "stream": False,
    })
    wall = time.time() - t0
    u = r.get("usage", {})
    ct = r.get("timings", {})
    out = r["choices"][0]["message"]["content"]
    print(f"--- {name} ---")
    print(f"wall {wall:.1f}s  prompt_tokens {u.get('prompt_tokens')}  completion {u.get('completion_tokens')}")
    if ct:
        print(f"pp {ct.get('prompt_per_second', 0):.1f} t/s   tg {ct.get('predicted_per_second', 0):.1f} t/s")
    else:
        print(f"effective tg {u.get('completion_tokens', 0) / max(wall, 1e-6):.1f} t/s")
    print(out[:400].replace("\n", " ") + ("..." if len(out) > 400 else ""))
    return {"name": name, "wall_s": round(wall, 2), "usage": u, "timings": ct, "text": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18110)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--prompt-tokens", type=int, default=0,
                    help="prepend this many filler tokens to simulate a long context")
    ap.add_argument("--skip-coding", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    results = []
    filler = ("The quick brown fox jumps over the lazy dog. " * ((a.prompt_tokens // 9) + 1)).strip()
    messages = [{"role": "user", "content": (filler + "\n\nSummarise the above in one sentence.").strip()
                 if filler else "Say hello in one short sentence."}]
    results.append(run(a.port, f"decode (filler {a.prompt_tokens} tok)", messages, a.gen))

    if not a.skip_coding:
        results.append(run(a.port, "agentic coding", [{"role": "user", "content": CODE_TASK}], 700))

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
