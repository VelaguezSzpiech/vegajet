#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Token parity between the VegaJet Qwen4Exp reference (vj_qwen4exp_ref --json-out) and llama.cpp.

  llama   : qwen4exp_parity.py llama --url http://127.0.0.1:8095 --prompts prompts.json --n 32 --out llama.json
            (greedy, temperature 0, raw prompt ids from /tokenize, n_probs for the top-k)
  compare : qwen4exp_parity.py compare llama.json ref_<name>.json [...]

prompts.json: {"name": "text", ...}. The llama output holds per prompt {"prompt": ids, "tokens": ids, "top": ...}.
compare prints `parity <name>: N/M first_diff=K` and, at a divergence, both sides' top candidates so a near-tie
(logit gap below --tie) can be told from a real defect.
"""
import argparse
import json
import sys
import urllib.request


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def cmd_llama(a):
    prompts = json.load(open(a.prompts))
    out = {}
    for name, text in prompts.items():
        ids = post(a.url + "/tokenize", {"content": text, "add_special": False})["tokens"]
        r = post(a.url + "/completion", {"prompt": ids, "n_predict": a.n, "temperature": 0, "top_k": 1,
                                         "n_probs": a.top, "cache_prompt": False, "return_tokens": True,
                                         "post_sampling_probs": False, "samplers": ["top_k"]})
        toks = r.get("tokens") or [p["id"] for p in r.get("completion_probabilities", [])]
        top = [[[c["id"], c.get("logprob", 0.0)] for c in p.get("top_logprobs", p.get("top_probs", []))]
               for p in r.get("completion_probabilities", [])]
        out[name] = {"prompt": ids, "tokens": toks[: a.n], "top": top[: a.n], "text": r.get("content", "")}
        print(f"llama {name}: prompt {len(ids)} tok -> {len(out[name]['tokens'])} tok: {out[name]['text'][:80]!r}")
    json.dump(out, open(a.out, "w"))


def cmd_compare(a):
    llama = json.load(open(a.llama))
    worst = 0
    for path in a.refs:
        ref = json.load(open(path))
        name = next((n for n, v in llama.items() if v["prompt"] == ref["prompt"]), None)
        if name is None:
            print(f"{path}: no llama prompt with the same ids")
            worst = 1
            continue
        lt, rt = llama[name]["tokens"], ref["tokens"]
        n = min(len(lt), len(rt))
        first = next((i for i in range(n) if lt[i] != rt[i]), -1)
        same = n if first < 0 else first
        print(f"parity {name}: {same}/{n} first_diff={first}")
        if first >= 0:
            worst = 1
            rtop = ref["top"][first]
            gap = rtop[0][1] - rtop[1][1] if len(rtop) > 1 else float("inf")
            print(f"  ref top   : {rtop[:4]}  (logit gap top1-top2 {gap:.4f})")
            ltop = llama[name]["top"][first] if first < len(llama[name]["top"]) else []
            print(f"  llama top : {ltop[:4]}")
            if gap < a.tie:
                print(f"  near-tie (gap < {a.tie}): numeric noise between engines is a plausible cause")
    return worst


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    l = sp.add_parser("llama")
    l.add_argument("--url", default="http://127.0.0.1:8095")
    l.add_argument("--prompts", required=True)
    l.add_argument("--n", type=int, default=32)
    l.add_argument("--top", type=int, default=5)
    l.add_argument("--out", required=True)
    c = sp.add_parser("compare")
    c.add_argument("llama")
    c.add_argument("refs", nargs="+")
    c.add_argument("--tie", type=float, default=0.05)
    a = p.parse_args()
    if a.cmd == "llama":
        cmd_llama(a)
        return 0
    return cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
