#!/usr/bin/env python3
"""Audit split .hsaco objects. Usage: hsaco_audit.py TOOL(therock|rocm641) BUILD_TOOLS_DIR OBJ.hsaco...
Per OBJECT: .text section bytes (llvm-readelf -S), vj_isa_scan (text=, lds_dword=), vj_hsaco_gate verdict.
Per KERNEL (amdhsa notes): vgpr_count, sgpr_count, vgpr/sgpr spills, private_segment_fixed_size (scratch), group segment (LDS bytes).
Per OBJECT disassembly counts: s_bfe_i64, buffer_wbinvl1, scratch_* instructions.
Hard gate (every object): .text<=24576, VGPR<=64, spills==0, scratch==0, lds_dword==0, s_bfe_i64==0, buffer_wbinvl1==0."""
import os, re, subprocess, sys, json
tool, bt = sys.argv[1], sys.argv[2]; objs = sys.argv[3:]
R = (os.getenv("VJ_THEROCK") or os.getenv("VEGAJET_ROCM_PATH") or "/opt/therock-7.12") if tool == "therock" else "/opt/rocm"
RE = "/opt/rocm/lib/llvm/bin/llvm-readelf"   # therock-7.12 ships no llvm-readelf; the reader is toolchain independent
OD = f"{R}/lib/llvm/bin/llvm-objdump"
rows, allok = [], True
for f in objs:
    secs = subprocess.run([RE, "-S", "-W", f], capture_output=True, text=True).stdout
    text = int(re.search(r"\.text\s+PROGBITS\s+\S+\s+\S+\s+([0-9a-f]+)", secs).group(1), 16)
    sc = subprocess.run([f"{bt}/vj_isa_scan", f], capture_output=True, text=True).stdout.strip()
    lds_dword = int(re.search(r"lds_dword=(\d+)", sc).group(1)); scan_text = int(re.search(r"text=(\d+) B", sc).group(1))
    g = subprocess.run([f"{bt}/vj_hsaco_gate", f], capture_output=True, text=True)
    dis = subprocess.run([OD, "-d", "--mcpu=gfx906", f], capture_output=True, text=True).stdout
    bfe = len(re.findall(r"\bs_bfe_i64\b", dis)); wb = len(re.findall(r"\bbuffer_wbinvl1\b", dis)); scr = len(re.findall(r"\bscratch_", dis))
    notes = subprocess.run([RE, "--notes", f], capture_output=True, text=True).stdout
    ks = []
    for blk in re.split(r"\n  - \.args:", notes)[1:]:
        nm = re.search(r"\.symbol:\s+(\S+)\.kd", blk).group(1)
        n = lambda k: int(m.group(1)) if (m := re.search(r"\." + k + r":\s+(\d+)", blk)) else 0
        ks.append(dict(kernel=nm, vgpr=n("vgpr_count"), sgpr=n("sgpr_count"), vspill=n("vgpr_spill_count"), sspill=n("sgpr_spill_count"),
                       scratch=n("private_segment_fixed_size"), lds=n("group_segment_fixed_size")))
    ok = (text <= 24576 and all(k["vgpr"] <= 64 and k["vspill"] == 0 and k["sspill"] == 0 and k["scratch"] == 0 for k in ks)
          and lds_dword == 0 and bfe == 0 and wb == 0 and scr == 0 and g.returncode == 0 and len(ks) > 0)
    allok &= ok
    rows.append(dict(object=f.split("/")[-1], tool=tool, text=text, scan_text=scan_text, lds_dword=lds_dword, s_bfe_i64=bfe,
                     buffer_wbinvl1=wb, scratch_insn=scr, gate_rc=g.returncode, gate=g.stdout.strip() or g.stderr.strip()[:200],
                     kernels=ks, ok=ok))
print(json.dumps(dict(tool=tool, all_ok=allok, rows=rows), indent=1))
sys.exit(0 if allok else 1)
