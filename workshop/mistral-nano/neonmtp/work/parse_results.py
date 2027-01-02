#!/usr/bin/env python3
"""Parse VJ_M5N_RAW_RESULT, VJ_M5N_RESULT, and VJ_M5N_MTP_STATS lines from a run log."""
import json, sys, collections

path = sys.argv[1]
raw = {}
res = collections.defaultdict(list)
stats = collections.defaultdict(list)

for line in open(path):
    if line.startswith("VJ_M5N_RAW_RESULT "):
        d = json.loads(line[len("VJ_M5N_RAW_RESULT "):])
        raw[d["id"]] = d
    elif line.startswith("VJ_M5N_RESULT "):
        d = json.loads(line[len("VJ_M5N_RESULT "):])
        res[d.get("arm", "default")].append(d)
    elif line.startswith("VJ_M5N_MTP_STATS "):
        d = json.loads(line[len("VJ_M5N_MTP_STATS "):])
        stats[d.get("arm", "default")].append(d)

def group_of(pid):
    if pid.startswith("prose"): return "prose"
    if pid.startswith("code"): return "code"
    if pid.startswith("dev"): return "dev"
    return "other"

if raw:
    print("=== RAW BASELINE ===")
    by_g = collections.defaultdict(lambda: [0, 0.0])
    for pid, d in raw.items():
        nt = len(d["ids"]) - 1
        ms = d["decode_ms"]
        g = group_of(pid)
        by_g[g][0] += nt; by_g[g][1] += ms
        print(f"  {pid:18s} toks={nt:4d} decode={ms:8.2f}ms  {nt/(ms*1e-3):6.2f} tok/s  ({ms/nt:.3f} ms/tok)")
    for g, (nt, ms) in sorted(by_g.items()):
        print(f"  [TOTAL {g:6s}]     toks={nt:4d} decode={ms:8.2f}ms  {nt/(ms*1e-3):6.2f} tok/s  ({ms/nt:.3f} ms/tok)")

for arm, slist in stats.items():
    print(f"\n=== MTP ARM: {arm} ===")
    by_g = collections.defaultdict(lambda: dict(
        toks=0, steps=0, decode_ms=0.0, draft_ms=0.0, verify_ms=0.0, rollback_ms=0.0,
        dt=[0,0,0], dh=[0,0,0], raw_toks=0, raw_ms=0.0, diffs=0, exact_cnt=0, n_p=0))
    for s in slist:
        pid = s["id"]
        nt = s["emitted"] - 1
        ms = s["decode_ms"]
        st = s["steps"]
        dt, dh = s["depth_tried"], s["depth_hit"]
        g = by_g[group_of(pid)]
        g["toks"] += nt; g["steps"] += st; g["decode_ms"] += ms
        g["draft_ms"] += s["draft_ms"]; g["verify_ms"] += s["verify_ms"]; g["rollback_ms"] += s["rollback_ms"]
        for i in range(3): g["dt"][i] += dt[i]; g["dh"][i] += dh[i]
        g["diffs"] += s["n_diffs"]; g["exact_cnt"] += int(bool(s["parity_exact"])); g["n_p"] += 1
        r_str = ""
        if pid in raw:
            rt = len(raw[pid]["ids"]) - 1; rms = raw[pid]["decode_ms"]
            g["raw_toks"] += rt; g["raw_ms"] += rms
            r_str = f"  ratio={(nt/ms)/(rt/rms):.2f}x"
        p_str = "/".join(f"{dh[i]/dt[i]:.2f}" if dt[i] else "-" for i in range(3))
        print(f"  {pid:18s} toks={nt:4d} steps={st:3d} tok/st={nt/max(st,1):.2f} p=[{p_str}] "
              f"dec={ms:7.1f}ms (dr={s['draft_ms']:5.1f} ver={s['verify_ms']:6.1f} rb={s['rollback_ms']:5.1f}) "
              f"{nt/(ms*1e-3):6.2f} t/s{r_str} parity={s['parity_exact']}(diff={s['n_diffs']})")
    for gname, g in sorted(by_g.items()):
        nt, st, ms = g["toks"], g["steps"], g["decode_ms"]
        p = [g["dh"][i]/g["dt"][i] if g["dt"][i] else 0.0 for i in range(3)]
        e_tok = 1.0 + p[0] + p[0]*p[1] + p[0]*p[1]*p[2]
        tps = nt / (ms * 1e-3) if ms else 0
        raw_tps = g["raw_toks"] / (g["raw_ms"] * 1e-3) if g["raw_ms"] else 0
        ratio = tps / raw_tps if raw_tps else 0
        print(f"  [TOTAL {gname:6s}] toks={nt:4d} steps={st:4d} emp_tok/step={nt/max(st,1):.3f} "
              f"p=[{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}] (E[tok|K=3]={e_tok:.3f}) "
              f"tps={tps:.2f} (raw={raw_tps:.2f}, ratio={ratio:.2f}x) "
              f"ms/step={ms/max(st,1):.2f} (dr={g['draft_ms']/max(st,1):.2f} ver={g['verify_ms']/max(st,1):.2f} rb={g['rollback_ms']/max(st,1):.2f}) "
              f"exact={g['exact_cnt']}/{g['n_p']} diffs={g['diffs']}")
