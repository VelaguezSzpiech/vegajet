"""Every wanted id must have exactly one result in the log, and no other result may be there."""
import json, sys
def load(log, wanted):
    wanted = list(wanted); R = {}
    for l in open(log, errors="replace"):
        if l.startswith("VJ_M5N_ERROR"): sys.exit(f"{log}: {l.strip()[:200]}")
        if not l.startswith("VJ_M5N_RESULT "): continue
        d = json.loads(l.split(" ", 1)[1])
        if d["id"] in R: sys.exit(f"{log}: {d['id']} twice")
        R[d["id"]] = d
    if len(set(wanted)) != len(wanted) or set(R) != set(wanted): sys.exit(f"{log}: {len(R)} results, {len(wanted)} wanted, or other ids")
    return R
def jobs(path): return [json.loads(l) for l in open(path)]
def got(path, Q, R, eos=None, pre=""):
    with open(path, "a" if pre else "w") as f:
        for q in Q: f.write(json.dumps({"id": pre + q["id"], "ids": q["ids"], "max_new": q["max_new"], "eos": eos, "got": R[q["id"]]["ids"]}) + "\n")
