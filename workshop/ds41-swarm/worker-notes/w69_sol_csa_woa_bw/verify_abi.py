#!/usr/bin/env python3
"""Compare staged candidate ELF ABI/metadata against the repo baseline."""
import os, subprocess, sys
REPO = "/srv/dev-bulk/vj-ds41-swarm/repo"
sys.path.insert(0, os.path.join(REPO, "tools"))
import vj_strict_gate as gate

BASE = os.path.join(REPO, "build-gpu/hsaco/vj_ds41_sol_csa.hsaco")
CAND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vj_ds41_sol_csa.hsaco")

def syms(path):
    out = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-readelf", "--symbols", path], text=True)
    return sorted({l.split()[-1] for l in out.splitlines() if " FUNC " in l})

bk = {k["name"]: k for k in gate.parse_amdhsa_notes(BASE)}
ck = {k["name"]: k for k in gate.parse_amdhsa_notes(CAND)}
assert set(bk) == set(ck) == {"vj_ds41_sol_csa", "vj_ds41_sol_csa_woa"}, (set(bk), set(ck))
assert syms(BASE) == syms(CAND) == ["vj_ds41_sol_csa", "vj_ds41_sol_csa_woa"], (syms(BASE), syms(CAND))
for name in bk:
    b, c = bk[name], ck[name]
    assert b["kernarg_segment_size"] == c["kernarg_segment_size"], name
    assert b["args"] == c["args"], name
    assert c["wavefront"] == 64 and c["scratch"] == 0 and c["sgpr_spill"] == 0 and c["vgpr_spill"] == 0, name
    assert c["vgpr"] <= 40, name
assert ck["vj_ds41_sol_csa_woa"]["lds"] <= 10880, ck["vj_ds41_sol_csa_woa"]["lds"]
print(f"{'kernel':<22} {'VGPR(b->c)':>10} {'LDS(b->c)':>14} {'TEXT(b->c)':>14} {'SGPR(b->c)':>10}")
for name in ("vj_ds41_sol_csa", "vj_ds41_sol_csa_woa"):
    b, c = bk[name], ck[name]
    print(f"{name:<22} {b['vgpr']:>4}->{c['vgpr']:<4} {b['lds']:>5}->{c['lds']:<6} "
          f"{b['text']:>5}->{c['text']:<6} {b['sgpr']:>4}->{c['sgpr']:<4}")
print("PASS verify_abi: exact symbol set, kernarg segment+args ABI, wave64, zero scratch/spills, "
      "VGPR<=40, woa LDS<=10880")
