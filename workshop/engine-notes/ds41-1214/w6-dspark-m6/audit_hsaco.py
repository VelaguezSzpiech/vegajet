#!/usr/bin/env python3
"""Parse hipcc -Rpass-analysis=kernel-resource-usage remarks + disassembly of the gfx906 HSACOs.
Gate: ScratchSize == 0, spills == 0, no scratch_* instructions.  Writes AUDIT.md and audit.json."""
import json, re, subprocess, sys, os
W = sys.argv[1]
OBJ = ["vj_dspark_markov_draft", "vj_verify_tropical_argmax_tp3"]
OBJDUMP = "/opt/rocm/llvm/bin/llvm-objdump"
rows, bad = [], []
for o in OBJ:
    txt = open(f"{W}/build/{o}.remarks.txt").read()
    for blk in re.split(r"remark: Function Name: ", txt)[1:]:
        name = blk.split()[0]
        g = lambda k: int(re.search(k + r"[^:]*:\s*(\d+)", blk).group(1))
        r = dict(obj=o, kernel=name, vgpr=g("VGPRs"), sgpr=g("SGPRs"), scratch=g("ScratchSize"),
                 occ=g("Occupancy"), vspill=g("VGPRs Spill"), sspill=g("SGPRs Spill"), lds=g("LDS Size"))
        rows.append(r)
    dis = subprocess.run([OBJDUMP, "-d", "--mcpu=gfx906", f"{W}/build/{o}.hsaco"], capture_output=True, text=True).stdout
    sc = len(re.findall(r"\bscratch_", dis))
    dot2 = len(re.findall(r"v_dot2_f32_f16", dis))
    wb = len(re.findall(r"buffer_wbinvl1", dis))
    for r in rows:
        if r["obj"] == o:
            r.update(scratch_insns=sc, dot2_insns=dot2, wbinvl1=wb)
    sz = subprocess.run(["/opt/rocm/llvm/bin/llvm-readelf", "-S", "-W", f"{W}/build/{o}.hsaco"], capture_output=True, text=True).stdout
    m = re.search(r"\.text\s+PROGBITS\s+\S+\s+\S+\s+([0-9a-f]+)", sz)
    for r in rows:
        if r["obj"] == o: r["text_bytes"] = int(m.group(1), 16) if m else -1
for r in rows:
    if r["scratch"] or r["vspill"] or r["sspill"] or r["scratch_insns"]:
        bad.append(r["kernel"])
json.dump(rows, open(f"{W}/audit.json", "w"), indent=1)
L = ["# gfx906 resource audit (compile-only, `hipcc --offload-arch=gfx906 -O3`)", "",
     "Source: `-Rpass-analysis=kernel-resource-usage` + `llvm-objdump -d --mcpu=gfx906`. Nothing was executed on a GPU.", "",
     "| object | kernel | VGPR | SGPR | LDS B | scratch B/lane | spills v/s | waves/SIMD | `.text` B |", "|---|---|--:|--:|--:|--:|--:|--:|--:|"]
for r in rows:
    L.append(f"| {r['obj']} | `{r['kernel']}` | {r['vgpr']} | {r['sgpr']} | {r['lds']} | {r['scratch']} | {r['vspill']}/{r['sspill']} | {r['occ']} | {r['text_bytes']} |")
L += ["", f"scratch_* instructions: " + ", ".join(f"{o}={next(r['scratch_insns'] for r in rows if r['obj']==o)}" for o in OBJ),
      f"v_dot2_f32_f16 present: " + ", ".join(f"{o}={next(r['dot2_insns'] for r in rows if r['obj']==o)}" for o in OBJ),
      "", "**GATE " + ("FAIL: " + ", ".join(bad) if bad else "PASS: 0 scratch bytes, 0 spills, 0 scratch instructions on all kernels") + "**"]
open(f"{W}/AUDIT.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
sys.exit(1 if bad else 0)
