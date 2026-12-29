#!/usr/bin/env python3
"""Greedy reference ids from a running llama.cpp llama-server (the CPU oracle for the GGUF).

  llama-server -m MODEL.gguf -ngl 0 -c 4096 --port 8089      # build with PR 35028/35052
  python3 ref_ids_llamacpp.py prompts.jsonl ref_ids.json [--url http://127.0.0.1:8089] [--max-new N]

prompts.jsonl comes from `vj_m5n_bench.py --encode-only`; pass ref_ids.json to its --ref.
llama.cpp quantizes activations for Q8_0 products, so a float-activation engine can differ at near
ties: inspect the first divergence before calling it a kernel bug.
"""
import argparse
import json
import urllib.request


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompts")
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8089")
    ap.add_argument("--max-new", type=int, help="shorten every prompt's max_new (the CPU is slow)")
    args = ap.parse_args()
    out = {}
    for line in open(args.prompts):
        p = json.loads(line)
        n = min(p["max_new"], args.max_new or p["max_new"])
        body = json.dumps({"prompt": p["ids"], "n_predict": n, "temperature": 0, "top_k": 1,
                           "ignore_eos": True, "cache_prompt": False, "return_tokens": True}).encode()
        req = urllib.request.Request(args.url + "/completion", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=36000) as resp:
            out[p["id"]] = json.load(resp)["tokens"]
        with open(args.out, "w") as fh:
            json.dump(out, fh)
        print(p["id"], len(out[p["id"]]), flush=True)


if __name__ == "__main__":
    main()
