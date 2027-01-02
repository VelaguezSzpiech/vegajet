#!/usr/bin/env python3
"""single.py make SMALL|REAL > FILE.jsonl | single.py check LOG: one chat, every setting in one load; ids must equal raw/none."""
import json, re, statistics as st, sys
W = "/srv/dev-bulk/builds/m5n/batch/work/"
RAW = [("none", "none"), ("rq", "router-quick1"), ("uw", "up-wide1"), ("both", "router-quick1,up-wide1"), ("none2", "none")]
M = "up-wide,router-quick"
MTP = [("none", "none"), ("m", M), ("all", M + ",router-quick1,up-wide1"), ("none2", "none")]
if sys.argv[1] == "make":
    src = [json.loads(l) for l in open(W + ("lanes.jsonl" if sys.argv[2] == "small" else "real_lanes.jsonl"))]
    src = sorted(src, key=lambda d: -d["max_new"])[:3]
    base = {"tune": "7,4,4,4,4,1", "merge": "1", "overlap": "1", "prequant": "0", "half": "1", "attn_down": "1", "burst4": "0", "merge_m": "1", "cells": "1", "chunk": "32"}
    for i, d in enumerate(src):
        def out(name, **kw): print(json.dumps({**base, **kw, "id": f"p{i}/{name}", "ids": d["ids"], "max_new": min(200, d["max_new"])}))
        for n, o in RAW: out("raw/" + n, spec="off", fast_m="0", draft_screen="0", step_opts=o)
        for n, o in MTP: out("mtp/" + n, spec="mtp", fast_m="1", draft_screen="1", k="2", gate="0", step_opts=o)
else:
    ref, ms, bad, n = {}, {}, 0, 0
    for l in open(sys.argv[2], errors="replace"):
        if not l.startswith("VJ_M5N_RESULT "): continue
        d = json.loads(l.split(" ", 1)[1]); p, kind, name = d["id"].split("/"); n += 1
        if ref.setdefault(p, d["ids"]) != d["ids"]: bad += 1; print("FAIL", d["id"], "other ids")
        ms.setdefault(kind + "/" + name, []).append(d["decode_ms"] / max(1, len(d["ids"]) - 1))
    for k, v in ms.items(): print("%-12s %.3f ms per token, %.1f tok/s (%s)" % (k, st.mean(v), 1e3 / st.mean(v), " ".join("%.3f" % x for x in v)))
    print(n, "requests,", bad, "failures"); sys.exit(bool(bad or not n))
