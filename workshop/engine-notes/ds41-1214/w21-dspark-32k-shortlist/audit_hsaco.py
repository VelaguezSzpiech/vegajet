#!/usr/bin/env python3
"""audit_hsaco.py -- gate the gfx906 compile of vj_dspark_shortlist_argmax.hip.

Reads the `-Rpass-analysis=kernel-resource-usage` remarks and disassembles the HSACO with llvm-objdump / llvm-readelf.
Nothing is executed on a GPU: this is static analysis of a compile-only artifact.

Gates (all must hold, else exit 1):
    .text                    <= 24,576 B      instruction footprint of the wrapper object
    VGPR                     <= 64 per kernel register budget (occupancy)
    ScratchSize              == 0  B/lane     no private-memory spill area
    VGPR/SGPR spills         == 0
    scratch_* instructions   == 0
    lds_dword                == 0             no 32-bit LDS *data* access (ds_read_b32 / ds_write_b32 /
                                              ds_read2_b32 / ds_write2_b32): the x tile must move as 128-bit
    s_bfe_i64                == 0             no 64-bit bitfield extract
    buffer_wbinvl1           == 0             no L1 writeback-invalidate (see the memory-ordering note in the .hip)

`ds_bpermute_b32` is reported separately and is NOT part of the lds_dword gate: it is the gfx906 lowering of
`__shfl_xor`, i.e. cross-lane exchange, not LDS data traffic.

Writes AUDIT.md + audit.json next to the sources and prints the table.
"""
import json
import re
import subprocess
import sys
import os

W = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
OBJ = "vj_dspark_shortlist_argmax"
OBJDUMP = "/opt/rocm/llvm/bin/llvm-objdump"
READELF = "/opt/rocm/llvm/bin/llvm-readelf"

GATES = {"text_bytes": 24576, "vgpr": 64, "scratch": 0, "vspill": 0, "sspill": 0,
         "scratch_insns": 0, "lds_dword": 0, "s_bfe_i64": 0, "buffer_wbinvl1": 0}

rows = []
remarks = open(f"{W}/build/{OBJ}.remarks.txt").read()
for blk in re.split(r"remark: Function Name: ", remarks)[1:]:
    name = blk.split()[0]

    def g(key):
        m = re.search(key + r"[^:]*:\s*(\d+)", blk)
        return int(m.group(1)) if m else -1

    rows.append(dict(obj=OBJ, kernel=name, vgpr=g("VGPRs"), sgpr=g("SGPRs"), scratch=g("ScratchSize"),
                     occ=g("Occupancy"), vspill=g("VGPRs Spill"), sspill=g("SGPRs Spill"), lds=g("LDS Size")))

dis = subprocess.run([OBJDUMP, "-d", "--mcpu=gfx906", f"{W}/build/{OBJ}.hsaco"],
                     capture_output=True, text=True).stdout
insn = {
    "lds_dword": len(re.findall(r"\bds_(?:read|write)(?:2)?_b32\b", dis)),
    "ds_bpermute": len(re.findall(r"\bds_bpermute_b32\b", dis)),
    "ds_vec": len(re.findall(r"\bds_(?:read|write)(?:2)?_(?:b64|b128)\b", dis)),
    "s_bfe_i64": len(re.findall(r"\bs_bfe_i64\b", dis)),
    "buffer_wbinvl1": len(re.findall(r"\bbuffer_wbinvl1\w*\b", dis)),
    "scratch_insns": len(re.findall(r"\bscratch_", dis)),
    "v_dot2_f32_f16": len(re.findall(r"\bv_dot2_f32_f16\b", dis)),
    "glc_loads": len(re.findall(r"\bglobal_load\w*\s+.*\bglc\b", dis)),
    "global_atomics": len(re.findall(r"\bglobal_atomic\w*", dis)),
}
for r in rows:
    r.update(insn)

sects = subprocess.run([READELF, "-S", "-W", f"{W}/build/{OBJ}.hsaco"], capture_output=True, text=True).stdout
m = re.search(r"\.text\s+PROGBITS\s+\S+\s+\S+\s+([0-9a-f]+)", sects)
text_bytes = int(m.group(1), 16) if m else -1
for r in rows:
    r["text_bytes"] = text_bytes

bad = []
for r in rows:
    for k, lim in GATES.items():
        if k in ("text_bytes", "vgpr"):
            if r[k] > lim:
                bad.append(f"{r['kernel']}.{k}={r[k]} > {lim}")
        elif r[k] != lim:
            bad.append(f"{r['kernel']}.{k}={r[k]} != {lim}")

json.dump({"object": f"{OBJ}.hsaco", "kernels": rows, "instruction_counts": insn, "gates": GATES},
          open(f"{W}/build/audit.json", "w"), indent=1)

L = ["# gfx906 resource audit -- `vj_dspark_shortlist_argmax.hip`",
     "",
     "Compile-only: `hipcc --offload-arch=gfx906 -O3 --genco`, then `-Rpass-analysis=kernel-resource-usage` +",
     "`llvm-objdump -d --mcpu=gfx906` + `llvm-readelf -S`. Nothing was executed on a GPU.",
     "",
     "| kernel | VGPR | SGPR | LDS B | scratch B/lane | spills v/s | waves/SIMD | `.text` B |",
     "|---|--:|--:|--:|--:|--:|--:|--:|"]
for r in rows:
    L.append(f"| `{r['kernel']}` | {r['vgpr']} | {r['sgpr']} | {r['lds']} | {r['scratch']} | "
             f"{r['vspill']}/{r['sspill']} | {r['occ']} | {r['text_bytes']} |")
L += ["", "| instruction class | count | gate |", "|---|--:|---|",
      f"| `ds_read_b32` / `ds_write_b32` / `*2_b32` (LDS dword data) | {insn['lds_dword']} | must be 0 |",
      f"| `ds_read/write_b64` / `_b128` (LDS vector) | {insn['ds_vec']} | - |",
      f"| `ds_bpermute_b32` (`__shfl_xor` lowering) | {insn['ds_bpermute']} | not gated (cross-lane, not LDS data) |",
      f"| `s_bfe_i64` | {insn['s_bfe_i64']} | must be 0 |",
      f"| `buffer_wbinvl1*` | {insn['buffer_wbinvl1']} | must be 0 |",
      f"| `scratch_*` | {insn['scratch_insns']} | must be 0 |",
      f"| `global_load ... glc` (coherent partial reads) | {insn['glc_loads']} | - |",
      f"| `global_atomic*` | {insn['global_atomics']} | - |",
      f"| `.text` total | {text_bytes} B | <= {GATES['text_bytes']} B |",
      ""]
L.append("**GATE " + ("FAIL: " + "; ".join(bad) if bad else
                       f"PASS: `.text` {text_bytes} B <= {GATES['text_bytes']} B, VGPR "
                       f"{max(r['vgpr'] for r in rows)} <= {GATES['vgpr']}, 0 scratch, 0 spills, "
                       f"lds_dword={insn['lds_dword']}, s_bfe_i64={insn['s_bfe_i64']}, "
                       f"buffer_wbinvl1={insn['buffer_wbinvl1']}") + "**")
open(f"{W}/build/AUDIT.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
sys.exit(1 if bad else 0)
