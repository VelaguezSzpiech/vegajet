#!/usr/bin/env python3
"""limit.py limit.log: the most that MTP can reach with this draft head on the 14 prose prompts.
Every step drafted 3 tokens (no filter), so tried/hit give the true lengths L of right drafts at the places where steps start.
Limit: a filter that always knows L in advance and drafts exactly L tokens; draft time from the same run, step times for 2-4 rows from the final live run (one.log)."""
import json, statistics as st, sys
R = {}
for l in open(sys.argv[1], errors="replace"):
    if l.startswith("VJ_M5N_RESULT "):
        d = json.loads(l.split(" ", 1)[1]); p, k = d["id"].split("/"); R.setdefault(p, {})[k] = d
R.pop("warm"); T = {2: [], 3: [], 4: []}
G = [json.loads(l.split(" ", 1)[1]) for l in open("one.log", errors="replace") if l.startswith("VJ_M5N_RESULT ") and "/fast-gated" in l]
for d in G:
    for m in T:
        v = d.get(f"verify{m}")
        if v and d["id"][:4] not in ("warm", "long"): T[m].append(v)
V = {m: sum(a * b for a, b in v) / sum(a for a, b in v) for m, v in T.items()}
out = []; H = [0] * 4; bad = 0
for p, v in R.items():
    r, d = v["raw"], v["k3"]; bad += r["ids"] != d["ids"]
    raw = r["decode_ms"] / (len(r["ids"]) - 1); V[1] = raw; draft = d["draft_ms"] / d["draft_runs"]
    tr, hi = d["tried"], d["hit"]; n = sum(d['k_hist'])  # steps, with those at the end that drafted nothing
    L = [n - hi[0], hi[0] - hi[1], hi[1] - hi[2], hi[2]]
    for i in range(4): H[i] += L[i]
    tok = sum(c * (i + 1) for i, c in enumerate(L))
    t = lambda dr: sum(c * (V[i + 1] + dr * i) for i, c in enumerate(L)) / tok
    out.append((raw / t(draft), raw / t(0), raw / (d["decode_ms"] / (len(d["ids"]) - 1))))
    print("%-12s right %.2f %.2f %.2f, perfect filter x%.2f, and free drafts x%.2f; measured without a filter x%.2f" % (p, hi[0] / tr[0], hi[1] / max(tr[1], 1), hi[2] / max(tr[2], 1), *out[-1]))
S = sum(H); print("steps with 0/1/2/3 right drafts:", " ".join("%.3f" % (h / S) for h in H), "| ms for 1-4 rows: " + " ".join("%.2f" % V[m] for m in (1, 2, 3, 4)), "| ms per draft %.2f" % draft)
print("MEAN: perfect filter x%.2f (best prompt x%.2f), with free drafts x%.2f (best x%.2f)" % (st.mean(o[0] for o in out), max(o[0] for o in out), st.mean(o[1] for o in out), max(o[1] for o in out)))
print("all drafts right would give x%.2f" % (V[1] / ((V[4] + 3 * draft) / 4)), "|", len(R), "prompts,", bad, "with other ids"); sys.exit(bool(bad))
