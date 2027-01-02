#!/usr/bin/env python3
"""live.py make > one.jsonl | live.py check LOG: the final single-chat run: 14 prose prompts raw and with gated drafts, and raw and drafts at 600, 2,581 and 8,000 tokens."""
import json, statistics as st, sys
B = "/srv/dev-bulk/builds/m5n/"
if sys.argv[1] == "make":
    for l in open(B + "mtpfast/work/liveA.jsonl"):
        if l.split('"id": "', 1)[1].split('"')[0].endswith(("/raw", "/fast-gated")): print(l.strip())
    long = {}
    for l in open(B + "batch2/work/pre.jsonl"):
        d = json.loads(l); long[len(d["ids"])] = d["ids"]
    raw = {"spec": "off", "fast_m": "0", "draft_screen": "0"}; mtp = {"spec": "mtp", "fast_m": "1", "draft_screen": "1", "k": "3", "gate": "1"}
    base = {"tune": "7,4,4,4,4,1", "merge": "1", "overlap": "1", "prequant": "0", "half": "1", "attn_down": "1", "burst4": "0", "merge_m": "1", "cells": "1", "chunk": "32"}
    for n, ids in ((600, long[2048][:600]), (2581, long[2581]), (8000, long[8000])):
        for k, o in (("raw", raw), ("fast-gated", mtp)): print(json.dumps({**base, **o, "id": f"long{n}/{k}", "ids": ids, "max_new": 200}))
else:
    R = {}
    for l in open(sys.argv[2], errors="replace"):
        if l.startswith("VJ_M5N_RESULT "):
            d = json.loads(l.split(" ", 1)[1]); p, k = d["id"].split("/"); R.setdefault(p, {})[k] = d
    bad = 0; S = {}
    for p, v in R.items():
        if p == "warm": continue
        if set(v) != {"raw", "fast-gated"} or v["raw"]["ids"] != v["fast-gated"]["ids"]: bad += 1; print("FAIL", p); continue
        s = {k: (len(d["ids"]) - 1) / d["decode_ms"] * 1e3 for k, d in v.items()}
        if not p.startswith("long"): S.setdefault("raw", []).append(s["raw"]); S.setdefault("mtp", []).append(s["fast-gated"])
        print("%-14s %5d tokens: prefill %6.0f tok/s, raw %.1f, MTP %.1f (x%.2f)" % (p, v["raw"]["prompt_tokens"], v["raw"]["prompt_tokens"] / v["raw"]["prefill_ms"] * 1e3, s["raw"], s["fast-gated"], s["fast-gated"] / s["raw"]))
    print("prose: raw %.1f mean, MTP %.1f mean (%.0f-%.0f), x%.2f" % (st.mean(S["raw"]), st.mean(S["mtp"]), min(S["mtp"]), max(S["mtp"]), st.mean(S["mtp"]) / st.mean(S["raw"])))
    print(len(R) - 1, "prompts,", bad, "failures"); sys.exit(bool(bad or len(R) != 18))
