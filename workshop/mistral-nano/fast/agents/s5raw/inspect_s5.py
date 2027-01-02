"""Strictly read-only CPU inspection of spec5 first unmodified control in live.log."""
import json
import sys
from pathlib import Path

sys.path[:0] = ["/srv/dev/projects/m5n-fast/tools/m5n"]
from nano import Tekken, TOKENIZER, answer_parts

B = Path("/srv/dev-bulk/builds/m5n/fast")
w = B / "spec5"
tok = Tekken(TOKENIZER)

lines = (w / "live.log").read_text().splitlines()
screens = [l for l in lines if l.startswith("S5_SCREEN ")]
turns = []
t = None
for ln, l in enumerate(lines, 1):
    if l.startswith("S4_ARM "):
        _, idx, trial, arm, op, label, prefix, c, k, n, scale = l.split()
        t = dict(
            i=int(idx), trial=trial, arm=arm, op=op, label=label,
            prefix=int(prefix), c=int(c), k=int(k), n=int(n),
            scale=float(scale), responses=[], ans={}, wall={},
        )
    elif l.startswith("ANSWER ") and t is not None:
        _, i, first, full = l.split()
        t["ans"][int(i)] = (float(first), float(full))
    elif l.startswith("WALL ") and t is not None:
        _, i, ms, ver, launch, append = l.split()
        t["wall"][int(i)] = list(map(float, [ms, ver, launch, append]))
    elif l.startswith("VJ_M5N_RESULT ") and t is not None:
        row = json.loads(l.split(" ", 1)[1])
        i = int(row["id"])
        first, full = t["ans"][i]
        ms, ver, launch, append = t["wall"][i]
        rounds = sum(row["steps_by_rows"])
        h, v = answer_parts(tok, row["ids"])
        vis = tok.decode(v)
        row.update(
            first=first, full=full, wall=ms, rounds=rounds,
            hidden=len(h), visible=len(v), text=vis,
            verify=ver, launch=launch, append=append,
        )
        t["responses"].append(row)
    elif l.startswith("VJ_M5N_LANES ") and t is not None:
        t["lanes_summary"] = json.loads(l.split(" ", 1)[1])
    elif l.startswith("S4_DONE ") and t is not None:
        _, idx, ms, pause, vr = l.split()
        assert int(idx) == t["i"]
        t.update(duration=float(ms), pause=float(pause), vr=int(vr))
        turns.append(t)
        t = None

first = [x for x in turns if x["trial"] == "first"]
print(f"live.log lines read: {len(lines)}")
print(f"first S5_SCREEN: {screens[0] if screens else None}")
print(f"first-control completed turns: {len(first)} (indices {[x['i'] for x in first]})")
print(f"non-first completed turns skipped: {len(turns) - len(first)}; in-progress excluded: {t is not None}")

readout_lines = (w / "readout-test.log").read_text().splitlines()
print(f"readout-test.log line 1 (base): {readout_lines[0]}")
print(f"baseline screen matches readout-test.log: {bool(screens and screens[0].split()[3] == readout_lines[0])}")

for tr in first:
    if tr["op"] == "teacher":
        print(f"turn {tr['i']:2d}: teacher label={tr['label']} c={tr['c']} k={tr['k']} n={tr['n']} vr={tr['vr']} pause={tr['pause']}")
        continue
    r = sorted(tr["responses"], key=lambda q: q["id"])
    ls = tr["lanes_summary"]
    sbr = [(j + 1, cnt) for j, cnt in enumerate(ls["steps_by_rows"]) if cnt]
    rec = ""
    if tr["op"] == "recall":
        hits = [sum(term in q["text"].lower() for term in ("conductor", "70dc", "74dc")) for q in r]
        ex = [q["ended"] == "eos" and q["text"].lower().split() == ["conductor", "70dc", "74dc"] for q in r]
        rec = f" recall={sum(hits)}/{3*tr['c']} exact={sum(ex)}/{tr['c']}"
    print(
        f"turn {tr['i']:2d}: {tr['op']:6s} {tr['label']:9s} c={tr['c']:2d} k={tr['k']} sc={tr['scale']:.2f} "
        f"lens={[len(q['ids']) for q in r]} sbr={sbr} moved={ls['moved_steps']} "
        f"sparse_mix={ls['sparse_mixed_steps']} ahead={ls['steps_ahead']} dropped={ls['steps_dropped']} "
        f"vr={tr['vr']} pause={tr['pause']}{rec}"
    )

by_ctrl = {}
for tr in first:
    if tr["op"] == "teacher":
        continue
    by_ctrl.setdefault((tr["op"], tr["label"], tr["prefix"], tr["c"], tr["scale"]), {})[tr["k"]] = tr

print("\n=== FIRST CONTROL: K=0 vs K=2 ===")
for key in sorted(by_ctrl):
    d = by_ctrl[key]
    t0, t2 = d[0], d[2]
    r0 = sorted(t0["responses"], key=lambda q: q["id"])
    r2 = sorted(t2["responses"], key=lambda q: q["id"])
    exact = 0
    total = 0
    mm = []
    for q0, q2 in zip(r0, r2):
        x, y = q0["ids"], q2["ids"]
        total += len(y)
        if x == y:
            exact += len(x)
        else:
            z = next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))
            mm.append((q0["id"], z, len(x), len(y), x[z:z+3], y[z:z+3]))
    print(f"  {key} (t{t0['i']} vs t{t2['i']}): exact={exact}/{total} mismatches={mm}")

print("\n=== FIRST CONTROL: C=1 vs C=10 (id=0 shared prompt labels) ===")
tmap = {tr["i"]: {q["id"]: q["ids"] for q in tr["responses"]} for tr in first if tr["op"] != "teacher"}
for label, a0, a2, b0, b2 in [
    ("think_mix sc=0.85", 3, 13, 8, 18),
    ("facts sc=0.00", 4, 14, 9, 19),
    ("facts sc=0.85", 5, 15, 10, 20),
]:
    for tag, x, y in [
        ("c1K0 vs c10K0", tmap[a0][0], tmap[b0][0]),
        ("c1K0 vs c1K2", tmap[a0][0], tmap[a2][0]),
        ("c1K2 vs c10K0", tmap[a2][0], tmap[b0][0]),
        ("c10K0 vs c10K2", tmap[b0][0], tmap[b2][0]),
    ]:
        if x == y:
            print(f"  {label} | {tag}: EXACT ({len(x)})")
        else:
            z = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            print(f"  {label} | {tag}: DIVERGE pos={z} len={len(x)} vs {len(y)} {x[z:z+3]} vs {y[z:z+3]}")

print("\n=== GUARD CHECKS ON FIRST CONTROL ===")
bad_cache, bad_rounds, bad_decode, bad_first, caps = [], [], [], [], []
for tr in first:
    if tr["op"] == "teacher":
        continue
    for q in tr["responses"]:
        if q["cached_tokens"] != tr["prefix"]:
            bad_cache.append((tr["i"], q["id"]))
        if q["rounds"] + q["accepted"] != len(q["ids"]) - 1:
            bad_rounds.append((tr["i"], q["id"]))
        if abs(q["decode_ms"] - (q["verify"] + q["launch"] + q["append"])) > 0.15:
            bad_decode.append((tr["i"], q["id"]))
        if tr["op"] == "answer":
            if bool(q["visible"]) != bool(q["first"]):
                bad_first.append((tr["i"], q["id"]))
            if not q["text"].strip() or q["ended"] != "eos":
                caps.append((tr["i"], q["id"], q["hidden"], q["visible"], q["ended"]))
print("bad_cache:", bad_cache)
print("bad_rounds:", bad_rounds)
print("bad_decode:", bad_decode)
print("bad_first:", bad_first)
print("answer_caps:", caps)
