#!/usr/bin/env python3
"""ref.py small|real BUILD GOT...: every answer in the GOT files must be the ids of raw greedy decode of its prompt alone: one chat, no drafts, no cache."""
import glob, json, subprocess, sys
which, build, files = sys.argv[1], sys.argv[2], sys.argv[3:]
W = "/srv/dev-bulk/builds/m5n/release/work/audit12/promptcache/work/"
got = [json.loads(l) for f in files for l in open(W + f)]
need = {}
for g in got: need[tuple(g["ids"])] = max(need.get(tuple(g["ids"]), 0), g["max_new"])
name = {k: f"r{i}" for i, k in enumerate(need)}
with open(W + f"ref_{which}.jsonl", "w") as f:
    for k, n in need.items(): f.write(json.dumps({"id": name[k], "ids": list(k), "max_new": n}) + "\n")
g = ["--gguf", "/srv/ai/work/m5n-scratch/synth6b.gguf", "--layers", "6"] if which == "small" else ["--gguf", glob.glob("/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf")[0]]
rc = subprocess.run([W + build + "/vj_m5n_engine", *g, "--devices", "0,1,2", "--spec", "off", "--prompts", W + f"ref_{which}.jsonl"],
                    stdout=open(W + f"ref_{which}.log", "w"), stderr=open(W + f"ref_{which}.err", "w")).returncode
R = {d["id"]: d for d in (json.loads(l.split(" ", 1)[1]) for l in open(W + f"ref_{which}.log") if l.startswith("VJ_M5N_RESULT "))}
bad = tokens = 0
for g in got:
    r = R.get(name[tuple(g["ids"])], {}).get("ids", [])
    want = r[:g["max_new"]]
    if g["eos"] in want: want = want[:want.index(g["eos"]) + 1]
    ok = bool(want) and g["got"] == want and (len(want) == g["max_new"] or want[-1] == g["eos"])
    bad += not ok; tokens += len(want)
    if not ok: print("FAIL", g["id"], len(g["got"] or []), "ids, expected", len(want))
cached = sum(d.get("cached_tokens", 0) for d in R.values())
print(f"{len(got)} answers, {tokens} ids against raw alone ({len(need)} prompts, rc {rc}, cached {cached}): {bad} wrong")
sys.exit(bool(bad or rc or cached or not got))
