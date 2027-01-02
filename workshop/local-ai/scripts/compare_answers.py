#!/usr/bin/env python3
"""Compare two Fix 0 result JSONs: R2 answer agreement and timing."""
import sys, json, difflib
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
ta = a["r2"]["timings"]; tb = b["r2"]["timings"]
ca = (a["r2"]["choices"][0]["message"].get("content") or "").strip()
cb = (b["r2"]["choices"][0]["message"].get("content") or "").strip()
print(f"A {a['label']}: decode {ta['predicted_per_second']:.2f} t/s, prefill {ta['prompt_per_second']:.1f}, chars {len(ca)}")
print(f"B {b['label']}: decode {tb['predicted_per_second']:.2f} t/s, prefill {tb['prompt_per_second']:.1f}, chars {len(cb)}")
print("exact match:", ca == cb)
print("similarity:", round(difflib.SequenceMatcher(None, ca, cb).ratio(), 3))
print("A:", ca[:160].replace("\n", " "))
print("B:", cb[:160].replace("\n", " "))
