#!/usr/bin/env python3
"""w30 gate audit: the hard TheRock 7.12 HSACO gates for every w30 fused kernel.

Per OBJECT  : .text bytes (llvm-readelf -S), vj_isa_scan (text=, lds_dword=), vj_hsaco_gate verdict,
              disassembly counts of s_bfe_i64 / buffer_wbinvl1 / scratch_* / buffer_load_*_lds.
              `buffer_wbinvl1_vol` is counted separately and is NOT a gate failure: it is the instruction
              `__threadfence_system()` lowers to on gfx906, i.e. the ledger's mandatory BAR0 system fence. The gate
              bans the coarse L1 wipe `buffer_wbinvl1` (no `_vol` suffix), which is a different instruction.
Per KERNEL  : vgpr_count, sgpr_count, vgpr/sgpr spills, private_segment_fixed_size, group_segment_fixed_size
              (amdhsa code-object notes).
Hard gate   : .text <= 24576 B, VGPR <= 64, 0 VGPR/SGPR spills, private_segment == 0, lds_dword == 0,
              s_bfe_i64 == 0. buffer_wbinvl1 == 0 (ledger rule: glc/slc loads, never an L1 wipe).
Usage: gate_audit.py OBJ.hsaco... [--json OUT.json] [--md OUT.md]
"""
import json
import re
import subprocess
import sys

HERE = __file__.rsplit("/", 2)[0]
TROCK = "/srv/dev/opt/therock-7.12"
READELF = "/opt/rocm/lib/llvm/bin/llvm-readelf"   # toolchain-independent ELF/note reader
OBJDUMP = f"{TROCK}/lib/llvm/bin/llvm-objdump"
GATE = f"{HERE}/build-tools/vj_hsaco_gate"
SCAN = f"{HERE}/build-tools/vj_isa_scan"
LIMITS = dict(text=24576, vgpr=64, vspill=0, sspill=0, scratch=0, lds_dword=0, s_bfe_i64=0, buffer_wbinvl1=0)


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def audit(path):
    secs = run([READELF, "-S", "-W", path])
    m = re.search(r"\.text\s+PROGBITS\s+\S+\s+\S+\s+([0-9a-f]+)", secs)
    text = int(m.group(1), 16) if m else 0
    scan = run([SCAN, path]).strip()
    lds_dword = int(re.search(r"lds_dword=(\d+)", scan).group(1))
    scan_ok = "OK" in scan
    gate = subprocess.run([GATE, path], capture_output=True, text=True)
    dis = run([OBJDUMP, "-d", "--mcpu=gfx906", path])
    counts = {k: len(re.findall(k, dis)) for k in
              [r"\bs_bfe_i64\b", r"\bbuffer_wbinvl1\b", r"\bscratch_", r"buffer_load_\S*\s+lds",
               r"\bds_read_b32\b", r"\bds_write_b32\b", r"\bbuffer_wbinvl1_vol\b"]}
    notes = run([READELF, "--notes", path])
    kernels = []
    for blk in re.split(r"\n  - \.args:", notes)[1:]:
        sym = re.search(r"\.symbol:\s+(\S+)\.kd", blk)
        if not sym:
            continue

        def n(key, blk=blk):
            mm = re.search(r"\." + key + r":\s+(\d+)", blk)
            return int(mm.group(1)) if mm else 0

        kernels.append(dict(kernel=sym.group(1), vgpr=n("vgpr_count"), sgpr=n("sgpr_count"),
                            vspill=n("vgpr_spill_count"), sspill=n("sgpr_spill_count"),
                            scratch=n("private_segment_fixed_size"), lds=n("group_segment_fixed_size")))
    ok = (text <= LIMITS["text"] and scan_ok and lds_dword == 0 and counts[r"\bs_bfe_i64\b"] == 0
          and counts[r"\bbuffer_wbinvl1\b"] == 0 and counts[r"\bscratch_"] == 0
          and counts[r"buffer_load_\S*\s+lds"] == 0 and gate.returncode == 0 and kernels
          and all(k["vgpr"] <= LIMITS["vgpr"] and k["vspill"] == 0 and k["sspill"] == 0
                  and k["scratch"] == 0 for k in kernels))
    return dict(object=path.split("/")[-1], text=text, lds_dword=lds_dword,
                s_bfe_i64=counts[r"\bs_bfe_i64\b"], buffer_wbinvl1=counts[r"\bbuffer_wbinvl1\b"],
                buffer_wbinvl1_vol=counts[r"\bbuffer_wbinvl1_vol\b"],
                scratch_insn=counts[r"\bscratch_"], mubuf_lds=counts[r"buffer_load_\S*\s+lds"],
                ds_read=counts[r"\bds_read_b32\b"], ds_write=counts[r"\bds_write_b32\b"],
                gate_rc=gate.returncode, gate=gate.stdout.strip() or gate.stderr.strip(), kernels=kernels, ok=ok)


def main():
    argv = sys.argv[1:]
    jout = mout = None
    args = []
    i = 0
    while i < len(argv):
        if argv[i] == "--json":
            jout = argv[i + 1]; i += 2; continue
        if argv[i] == "--md":
            mout = argv[i + 1]; i += 2; continue
        if not argv[i].startswith("--"):
            args.append(argv[i])
        i += 1
    rows = [audit(p) for p in args]
    all_ok = all(r["ok"] for r in rows)
    if jout:
        with open(jout, "w") as f:
            json.dump(dict(all_ok=all_ok, rows=rows), f, indent=1)
    if mout:
        with open(mout, "w") as f:
            f.write("| kernel | vgpr | sgpr | vgpr spills | sgpr spills | scratch (B) | LDS (B) | .text (B) | "
                    "lds_dword | s_bfe_i64 | wbinvl1 | sys-fence (`_vol`) | verdict |\n")
            f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
            for r in rows:
                for k in r["kernels"]:
                    f.write(f"| `{k['kernel']}` | {k['vgpr']} | {k['sgpr']} | {k['vspill']} | {k['sspill']} | "
                            f"{k['scratch']} | {k['lds']} | {r['text']} | {r['lds_dword']} | {r['s_bfe_i64']} | "
                            f"{r['buffer_wbinvl1']} | {r['buffer_wbinvl1_vol']} | {'PASS' if r['ok'] else 'FAIL'} |\n")
    for r in rows:
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['object']}: text={r['text']} B "
              f"lds_dword={r['lds_dword']} s_bfe_i64={r['s_bfe_i64']} wbinvl1={r['buffer_wbinvl1']} "
              f"scratch_insn={r['scratch_insn']} sys_fence={r['buffer_wbinvl1_vol']} | " +
              ", ".join(f"{k['kernel']}: vgpr={k['vgpr']} spills={k['vspill']}/{k['sspill']} "
                        f"scratch={k['scratch']} lds={k['lds']}" for k in r["kernels"]))
    print("ALL PASS" if all_ok else "GATE FAILURES PRESENT")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
