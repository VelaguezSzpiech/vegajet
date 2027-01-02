#!/usr/bin/env python3
"""Analyze VJ_M5N_RESULT lines: raw baseline, MTP acceptance per depth, timings, exact greedy parity."""
import json, sys, collections

path = sys.argv[1]
rows = []
for line in open(path):
    if line.startswith("VJ_M5N_RESULT "):
        rows.append(json.loads(line[len("VJ_M5N_RESULT "):]))

by_arm = collections.defaultdict(list)
raw_ids = {}
raw_perf = {}

for r in rows:
    pid = r["id"]
    if "__" in pid:
        arm, base = pid.split("__", 1)
    else:
        arm, base = "misc", pid
    r["_arm"] = arm
    r["_base"] = base
    by_arm[arm].append(r)
    if arm in ("raw", "devraw"):
        raw_ids[base] = r["ids"]
        raw_perf[base] = (len(r["ids"]) - 1, r["decode_ms"])
    elif pid == "s_raw":
        raw_ids["smoke"] = r["ids"]

def cat(base):
    if base.startswith("prose"): return "prose"
    if base.startswith("code"): return "code"
    if base.startswith("dev"): return "dev"
    return "other"

for arm in ["raw", "mtp32k", "mtp262k", "devraw", "dev_shift0", "dev_shift1", "dev_k1", "dev_k2", "misc"]:
    if arm not in by_arm: continue
    print(f"\n================ ARM: {arm} ================")
    agg = collections.defaultdict(lambda: dict(
        toks=0, steps=0, dec=0.0, dr=0.0, ver=0.0, rb=0.0,
        tr=[0,0,0], hi=[0,0,0], rtok=0, rdec=0.0, exact=0, np=0, diffs=0,
        vm_c=[0,0,0,0], vm_ms=[0.0,0.0,0.0,0.0]))
    for r in by_arm[arm]:
        base = r["_base"]
        nt = len(r["ids"]) - 1
        dec = r["decode_ms"]
        st = r.get("steps", 0)
        tr = r.get("tried", [0,0,0])
        hi = r.get("hit", [0,0,0])
        dr, ver, rb = r.get("draft_ms", 0.0), r.get("verify_ms", 0.0), r.get("rollback_ms", 0.0)
        ref_key = base if base in raw_ids else ("smoke" if "smoke" in raw_ids and base.startswith("s_") else None)
        exact_s = "-"
        nd = 0
        fd = -1
        if ref_key is not None and arm not in ("raw", "devraw") and base != "s_raw":
            ref = raw_ids[ref_key]
            got = r["ids"]
            for i in range(min(len(ref), len(got))):
                if ref[i] != got[i]:
                    if fd < 0: fd = i
                    nd += 1
            exact_s = f"EXACT" if nd == 0 and len(ref) == len(got) else f"DIFF({nd}@{fd})"
        tps = nt / (dec * 1e-3) if dec > 0 else 0
        ratio_s = ""
        g = agg[cat(base)]
        g["toks"] += nt; g["steps"] += st; g["dec"] += dec; g["dr"] += dr; g["ver"] += ver; g["rb"] += rb
        for i in range(3): g["tr"][i] += tr[i]; g["hi"][i] += hi[i]
        for i in range(4):
            g["vm_c"][i] += r.get("verify_m_cnt", [0,0,0,0])[i]
            g["vm_ms"][i] += r.get("verify_m_ms", [0,0,0,0])[i]
        if base in raw_perf:
            rt, rd = raw_perf[base]
            g["rtok"] += rt; g["rdec"] += rd
            ratio_s = f" ({tps / (rt/(rd*1e-3)):.2f}x)"
        if exact_s == "EXACT": g["exact"] += 1
        g["diffs"] += nd; g["np"] += 1
        pstr = "/".join(f"{hi[i]/tr[i]:.2f}" if tr[i] else "-" for i in range(3))
        if r.get("spec") == "mtp":
            print(f"  {base:18s} tok={nt:3d} st={st:3d} tok/st={nt/max(st,1):.2f} p=[{pstr}] "
                  f"ms/st={dec/max(st,1):5.2f} (dr={dr/max(st,1):4.2f} ver={ver/max(st,1):5.2f} rb={rb/max(st,1):4.2f}) "
                  f"{tps:6.1f} t/s{ratio_s} {exact_s}")
        else:
            print(f"  {base:18s} tok={nt:3d} dec={dec:7.2f}ms ({dec/max(nt,1):.3f} ms/tok) {tps:6.1f} t/s")
    for cname, g in sorted(agg.items()):
        nt, st, dec = g["toks"], g["steps"], g["dec"]
        tps = nt / (dec * 1e-3) if dec > 0 else 0
        if st > 0:
            p = [g["hi"][i]/g["tr"][i] if g["tr"][i] else 0.0 for i in range(3)]
            e_tok = 1.0 + p[0] + p[0]*p[1] + p[0]*p[1]*p[2]
            r_tps = g["rtok"] / (g["rdec"] * 1e-3) if g["rdec"] > 0 else 0
            rat = tps / r_tps if r_tps > 0 else 0
            vm_s = " ".join(f"M{i+1}:{g['vm_ms'][i]/g['vm_c'][i]:.2f}ms(n={g['vm_c'][i]})" for i in range(4) if g['vm_c'][i])
            print(f"  [SUM {cname:5s}] toks={nt:4d} steps={st:4d} emp_tok/st={nt/st:.3f} "
                  f"p=[{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}] E[tok|K=3]={e_tok:.3f} "
                  f"| {tps:6.2f} t/s vs raw {r_tps:6.2f} ({rat:.2f}x) "
                  f"| ms/st={dec/st:.2f} (dr={g['dr']/st:.2f} ver={g['ver']/st:.2f} rb={g['rb']/st:.2f}) "
                  f"| exact={g['exact']}/{g['np']} diffs={g['diffs']}")
            if vm_s:
                print(f"              verify_by_M: {vm_s}")
        else:
            print(f"  [SUM {cname:5s}] toks={nt:4d} dec={dec:8.2f}ms ({dec/max(nt,1):.3f} ms/tok) | {tps:6.2f} t/s")
