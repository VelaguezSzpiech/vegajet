#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Requests that compare speculative decode on the fast verify path with raw decode, and the check of the engine's output.

  requests.py make PROMPTS.jsonl OUT.jsonl [max_new]   every prompt: raw, then the variants (all settings on every line)
  requests.py check ENGINE.log                         ids of every variant against the raw line of its prompt"""
import json, sys

BASE = dict(tune="7,4,4,4,4,1", merge="1", overlap="1", prequant="0", half="1", attn_down="1", burst4="0", merge_m="1", cells="1", chunk="32")
RAW = dict(spec="off", fast_m="0", draft_screen="0")
VARIANTS = {"raw": RAW, "old-k3": dict(spec="mtp", fast_m="0", draft_screen="0", k="3", gate="0")}
for k in "123":
    VARIANTS["fast-k" + k] = dict(spec="mtp", fast_m="1", draft_screen="1", k=k, gate="0")
    VARIANTS["fast-test-k" + k] = dict(VARIANTS["fast-k" + k], draft_test="1")
VARIANTS["fast-short-k3"] = dict(VARIANTS["fast-k3"], draft_screen="0")
VARIANTS["fast-gated"] = dict(VARIANTS["fast-k3"], gate="1")
VARIANTS["fast-test-gated"] = dict(VARIANTS["fast-gated"], draft_test="1")

if sys.argv[1] == "make":
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 160
    with open(sys.argv[3], "w") as out:
        for line in open(sys.argv[2]):
            if not line.strip(): continue
            q = json.loads(line)
            for name, v in VARIANTS.items():
                out.write(json.dumps({**BASE, **v, "id": "%s/%s" % (q["id"], name), "ids": q["ids"], "max_new": n}) + "\n")
else:
    raw, bad, seen, tests, names = {}, 0, 0, 0, {}
    for line in open(sys.argv[2], errors="replace"):
        if line.startswith("draft-test"):
            tests += 1
            if "FAIL" in line: bad += 1; print(line.strip())
        if not line.startswith("VJ_M5N_RESULT "): continue
        d = json.loads(line.split(" ", 1)[1])
        prompt, name = d["id"].rsplit("/", 1)
        if name == "raw": raw[prompt] = d
        a, b = raw[prompt]["ids"], d["ids"]
        at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
        seen += name != "raw"
        bad += at is not None
        steps = sum(d[k][0] for k in ("verify2", "verify3", "verify4") if k in d)
        want = name.startswith("fast")  # by name, not by what the engine says about itself
        tail = d["prompt_tokens"] % d["chunk"] in (2, 3, 4)  # a short last prompt chunk runs on the fast kernels too
        names.setdefault(prompt, set()).add(name)
        if want and "gated" not in name and not steps: bad += 1; print("NO MULTI-ROW VERIFY: " + d["id"])
        if want and (not d["fast_m"] or d.get("fast_steps", 0) != steps + tail * (2 if "-test-" in name else 1)): bad += 1; print("NOT ON THE FAST PATH: %s %s forwards for %s steps" % (d["id"], d.get("fast_steps"), steps))
        rate = (len(b) - 1) / d["decode_ms"] * 1000
        extra = " ".join("%s=%s" % (k, d[k]) for k in ("verify2", "verify3", "verify4") if k in d)
        if d.get("draft_runs"): extra += " draft=%.2fms acc=%d/%d" % (d["draft_ms"] / d["draft_runs"], d["accepted"], d["drafted"])
        print("%-28s %6.1f tok/s %s %s" % (d["id"], rate, "same as raw" if at is None else "DIFFERS at token %d" % at, extra))
    need = set().union(*names.values()) if names else set()
    if not any(n.startswith("fast") for n in need): bad += 1; print("NO FAST VARIANT IN THIS LOG")
    for p, n in names.items():
        if p != "warm" and n != need: bad += 1; print("MISSING: %s %s" % (p, sorted(need - n)))
    print("%d variants, %d draft tests, %d failures" % (seen, tests, bad))
    sys.exit(bad != 0 or not seen)
