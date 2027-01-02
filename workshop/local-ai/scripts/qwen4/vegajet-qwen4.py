#!/usr/bin/env python3
"""Run one chat message through VegaJet's native Qwen4 GPU path (vj_qwen4exp_gpu) and print the answer.

  vegajet-qwen4.py "your message" [--n 256] [--mtp 2] [--cards all]

Tokenisation and the chat template come from the llama.cpp CPU server (no GPU; VegaJet's own tokenizer does not
implement Qwen4's ignore_merges rule yet). The GPU step runs inside a gpuq window. Engine: VegaJet
(/srv/dev/opt/vegajet-qwen4exp/current), model Qwen4-35B-A3B UD-Q8_K_XL on all three MI50s.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

MODEL = "/srv/ai/models/qwen/qwen4-35b-a3b/unsloth/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
VJ = "/srv/dev/opt/vegajet-qwen4exp/current"
LLAMA_CPU = "/srv/dev-bulk/builds/llama.cpp-qwen4-cpu/bin/llama-server"
WORK = "/srv/ai/work/vegajet-qwen4"
PORT = 8097


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("message")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--mtp", type=int, default=1)  # K=1 is the fastest setting today (batched verify)
    ap.add_argument("--think", action="store_true")
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    tok = subprocess.Popen([LLAMA_CPU, "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT), "-c", "512",
                            "-np", "1", "-t", "4", "--jinja"],
                           stdout=open(f"{WORK}/tokenizer.log", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                break
            except Exception:
                time.sleep(1)
        prompt = post("/apply-template", {"messages": [{"role": "user", "content": a.message}],
                                          "chat_template_kwargs": {"enable_thinking": a.think}})["prompt"]
        ids = post("/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
        out = f"{WORK}/{stamp}.json"
        cmd = [f"{VJ}/vj_qwen4exp_gpu", MODEL, "--hsaco", f"{VJ}/hsaco", "--tokens", ",".join(map(str, ids)),
               "--n", str(a.n), "--ctx", "2048", "--json-out", out]
        if a.mtp:
            cmd += ["--mtp", str(a.mtp)]
        gq = ["gpuq", "run", "--session", "vegajet-qwen4", "--purpose", "VegaJet qwen4exp chat run",
              "--max-sec", "900", "--loads", "1", "--wait", "600", "--"] + cmd
        r = subprocess.run(gq, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        stats = [l for l in r.stderr.replace("\r", "\n").splitlines() if l.startswith("[q4gpu] ") and "uploaded L" not in l]
        if r.returncode != 0 or not os.path.exists(out):
            sys.stderr.write(r.stderr[-3000:])
            return 1
        res = json.load(open(out))
        toks = res["tokens"]
        # stop at the end-of-turn token if the model produced one
        for stop in post("/tokenize", {"content": "<|im_end|>", "parse_special": True})["tokens"]:
            if stop in toks:
                toks = toks[: toks.index(stop)]
        print(post("/detokenize", {"tokens": toks})["content"])
        for l in stats:
            print(l, file=sys.stderr)
        return 0
    finally:
        tok.terminate()
        tok.wait()


if __name__ == "__main__":
    sys.exit(main())
