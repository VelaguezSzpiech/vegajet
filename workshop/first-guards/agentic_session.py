"""Realistic agentic coding session against llama-server: the context grows turn by turn with real source
files, each turn asks for a code change, the answer joins the history, and a pause mimics tool execution.
Prints per-turn prompt size, cache hits, pp/tg speed and draft acceptance.

  E:\\LocalAI\\mi50\\venv\\Scripts\\python.exe E:\\LocalAI\\mi50\\agentic_session.py --port 18110 --turns 12 --pause 8
"""
import argparse
import glob
import json
import os
import time
import urllib.request

FILES = sorted(glob.glob(r"E:\LocalAI\mi50\*.py") + glob.glob(r"E:\LocalAI\mi50\*.ps1"),
               key=os.path.getsize)
ASKS = [
    "Explain in 3 bullets what this file does, then list its two biggest risks.",
    "Write a pytest test for the most important pure function in this file. Output only code.",
    "Refactor the weakest function in this file for clarity; output the full new function only.",
    "Find one real bug or edge case in this file and show a minimal patch as a unified diff.",
]


def post(port, payload):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18110)
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--pause", type=float, default=8.0)
    ap.add_argument("--gen", type=int, default=600)
    ap.add_argument("--preload", type=int, default=0,
                    help="approx. tokens of real llama.cpp source put into the system prompt (realistic full context)")
    ap.add_argument("--out", default=r"E:\LocalAI\mi50\results\agentic-session.json")
    a = ap.parse_args()
    sys_prompt = ("You are a precise senior coding agent working in the repository E:\\LocalAI\\mi50. "
                  "Answer concisely with correct code.")
    if a.preload:
        budget, parts = a.preload * 3, []  # shortcut: ~3 chars/token for C++; exact size is printed per turn
        for p in sorted(glob.glob(r"E:\LocalAI\mi50\src\llama.cpp\src\*.cpp")):
            s = open(p, encoding="utf-8", errors="replace").read()
            parts.append(f"\n=== {os.path.basename(p)} ===\n{s[:budget]}")
            budget -= len(s)
            if budget <= 0:
                break
        sys_prompt += "\n\nRepository context (llama.cpp sources):" + "".join(parts)
    msgs = [{"role": "system", "content": sys_prompt}]
    log = []
    for t in range(a.turns):
        path = FILES[t % len(FILES)]
        src = open(path, encoding="utf-8", errors="replace").read()
        msgs.append({"role": "user", "content": f"File `{os.path.basename(path)}`:\n```\n{src}\n```\n{ASKS[t % len(ASKS)]}"})
        t0 = time.time()
        r = post(a.port, {"messages": msgs, "max_tokens": a.gen, "temperature": 0.2, "cache_prompt": True})
        wall = time.time() - t0
        tm, u = r.get("timings", {}), r.get("usage", {})
        out = r["choices"][0]["message"].get("content") or ""
        msgs.append({"role": "assistant", "content": out})
        acc = (f" draft {tm.get('draft_n_accepted')}/{tm.get('draft_n')}" if tm.get("draft_n") else "")
        row = {"turn": t + 1, "file": os.path.basename(path), "prompt": u.get("prompt_tokens"), "cached": tm.get("cache_n"),
               "new": tm.get("prompt_n"), "pp": round(tm.get("prompt_per_second", 0), 1), "gen": u.get("completion_tokens"),
               "tg": round(tm.get("predicted_per_second", 0), 1), "wall": round(wall, 1),
               "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted")}
        log.append(row)
        print(f"{time.strftime('%H:%M:%S')} turn {t + 1:2d} ctx {row['prompt']:6} (cached {row['cached']}, new {row['new']}) "
              f"pp {row['pp']:6} t/s | gen {row['gen']:4} tg {row['tg']:5} t/s{acc} | {row['wall']} s | {row['file']}",
              flush=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=1)
        time.sleep(a.pause)
    print("done; wrote", a.out)


if __name__ == "__main__":
    main()
