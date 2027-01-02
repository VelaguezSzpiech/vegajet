#!/usr/bin/env python3
"""pre.py make > pre.jsonl | pre.py check LOG...: prompt time per chunk of 32 for each order of launches, one load; ids must equal base."""
import json, statistics as st, sys
B = "up-wide,router-quick,router-quick1,up-wide1"
S = [("base", B), ("gemm", B + ",pre-gemm"), ("router", B + ",pre-router-gemm"), ("both", B + ",pre-gemm,pre-router-gemm"), ("base2", B)]
if sys.argv[1] == "make":
    P = {}
    for l in open("/srv/dev-bulk/builds/m5n/release/work/audit12/neonprefill/work/real40_bench.jsonl"):
        d = json.loads(l); P.setdefault(len(d["ids"]), d["ids"])
    use = {512: P[512], 2048: P[2048], 8000: P[8000], 2581: P[2600][:2581]}  # 2581: the last chunk has 21 rows, and the index search runs
    base = {"tune": "7,4,4,4,4,1", "merge": "1", "overlap": "1", "prequant": "0", "half": "1", "attn_down": "1", "burst4": "0", "merge_m": "1", "cells": "1",
            "chunk": "32", "spec": "off", "fast_m": "0", "draft_screen": "0"}
    out = lambda i, ids, o, n, **k: print(json.dumps({**base, "step_opts": o, "id": i, "ids": ids, "max_new": n, **k}))
    out("warm/0/base", use[512], B, 4)
    for name, o in S: out(f"bits/0/{name}", use[2581], o, 1, finals=f"/srv/dev-bulk/builds/m5n/release/work/audit12/batch2/work/pre_fin/{name}.f32")  # not timed
    for rep, lens in enumerate(((512, 2048, 2581, 8000), (512, 2048))):
        for n in lens:
            for name, o in S: out(f"p{n}/{rep}/{name}", use[n], o, 32)
else:
    bad = n = 0
    least = int(sys.argv.pop())  # requests that must be there
    for f in sys.argv[2:]:
        ref, ms, peak = {}, {}, 0
        for l in open(f, errors="replace"):
            if not l.startswith("VJ_M5N_RESULT "): continue
            d = json.loads(l.split(" ", 1)[1]); p, rep, name = d["id"].split("/"); peak = max(peak, d["peak_c"])
            if p in ("warm", "bits"): continue
            n += 1
            if ref.setdefault(p, d["ids"]) != d["ids"]: bad += 1; print("FAIL", d["id"], "other ids")
            ms.setdefault((p, name), []).append((d["prefill_ms"], d["prompt_tokens"]))
        for (p, name), v in ms.items():
            t = st.mean(x[0] for x in v); k = v[0][1]
            print("%-6s %-7s %8.1f ms, %7.1f tok/s, %.3f ms per 32 tokens (%s)" % (p, name, t, 1e3 * k / t, 32 * t / k, " ".join("%.1f" % x[0] for x in v)))
        print("peak %.0f C" % peak)
    F = "/srv/dev-bulk/builds/m5n/release/work/audit12/batch2/work/pre_fin/"
    want = open(F + "base.f32", "rb").read()  # final hidden state of every prompt row, of the last run
    if len(want) != 2581 * 3072 * 4: bad += 1; print("FAIL base.f32 has", len(want), "bytes")
    for name, _ in S[1:]:
        same = open(F + name + ".f32", "rb").read() == want; bad += not same
        print(name, "final states of 2581 rows:", "same bytes" if same else "FAIL, other bytes")
    print(n, "requests,", bad, "failures"); sys.exit(bool(bad or n < least))
