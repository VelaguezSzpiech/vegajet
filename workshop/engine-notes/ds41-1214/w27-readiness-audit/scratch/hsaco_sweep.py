#!/usr/bin/env python3
"""w27 read-only hsaco gate sweep.

Enumerates every .hsaco under the build root, unwraps clang offload bundles,
and reports per-object: .text B, max VGPR, SGPR spills, private segment
(scratch), LDS B, lds_dword (MUBUF direct-to-LDS), s_bfe_i64, buffer_wbinvl1.

Read-only: never opens /dev/kfd, never calls gpuq or rocm-smi.
Usage: python3 hsaco_sweep.py <build_root> <outdir>
"""
import json
import os
import re
import struct
import subprocess
import sys

THErock_BIN = "$HOME/therock-7.12/lib/llvm/bin"
OBJDUMP = os.path.join(THErock_BIN, "llvm-objdump")
READOBJ = "/opt/rocm-6.4.1/llvm/bin/llvm-readobj"
AUDIT = "/tmp/verify4/tools/hsaco_audit.py"
ISA_SCAN = "/tmp/verify2/build/vj_isa_scan"
BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600, **kw)


def unwrap(path, outdir):
    """Return list of ELF paths. Unwraps a clang offload bundle if needed."""
    with open(path, "rb") as fh:
        blob = fh.read()
    if not blob.startswith(BUNDLE_MAGIC):
        return [(path, "")]
    n = struct.unpack_from("<Q", blob, len(BUNDLE_MAGIC))[0]
    off = len(BUNDLE_MAGIC) + 8
    members = []
    for i in range(n):
        moff, msize, idlen = struct.unpack_from("<QQQ", blob, off)
        off += 24
        tid = blob[off:off + idlen].decode("utf-8", "replace")
        off += idlen
        data = blob[moff:moff + msize]
        if not data.startswith(b"\x7fELF"):
            continue
        d = os.path.join(outdir, os.path.basename(path) + ".member%d" % i)
        os.makedirs(outdir, exist_ok=True)
        with open(d, "wb") as fh:
            fh.write(data)
        members.append((d, tid))
    return members


def text_size(path):
    r = run([OBJDUMP, "-h", path])
    total = 0
    for line in r.stdout.splitlines():
        # idx name size vma lma offset align
        f = line.split()
        if len(f) >= 6 and f[1] == ".text":
            total += int(f[2], 16)
    return total


def isa_counts(path):
    """Count the three ISA markers across all kernels."""
    r = run([OBJDUMP, "-d", "--mcpu=gfx906", path])
    lds = sbfe = wbinv = 0
    for line in r.stdout.splitlines():
        low = line.lower()
        if "buffer_load_dword" in low and re.search(r"\blds\b", low):
            lds += 1
        if re.search(r"\bs_bfe_i64\b", line):
            sbfe += 1
        # exact mnemonics only; _vol is the correct volatile form
        if re.search(r"\bbuffer_wbinvl1\b(?!_)", line):
            wbinv += 1
    return lds, sbfe, wbinv


def main(root, outdir):
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for base, _dirs, files in os.walk(root):
        for f in files:
            if f.endswith(".hsaco"):
                paths.append(os.path.join(base, f))
    paths.sort()

    elf_map = {}   # elf path -> (owner hsaco, tid)
    for p in paths:
        for elf_path, tid in unwrap(p, os.path.join(outdir, "bundles")):
            elf_map[elf_path] = (p, tid)

    elfs = sorted(elf_map)
    json_out = os.path.join(outdir, "audit.json")
    env = dict(os.environ, LLVM_OBJDUMP=OBJDUMP, LLVM_READOBJ=READOBJ)
    r = run([sys.executable, AUDIT, "--default-class", "tiled",
             "--json", json_out] + elfs, env=env)
    if not os.path.exists(json_out):
        print("AUDIT FAILED", r.stdout[-2000:], r.stderr[-2000:], file=sys.stderr)
        return 1
    audit = json.load(open(json_json := json_out))

    rows = []
    for co in audit["code_objects"]:
        path = co["path"]
        owner, tid = elf_map.get(path, (path, ""))
        text = max([k["text_bytes"] for k in co["kernels"]] or [0])
        tsec = text_size(path)
        lds, sbfe, wbinv = isa_counts(path)
        rows.append({
            "owner": os.path.relpath(owner, root),
            "member": tid,
            "kernels": len(co["kernels"]),
            "text_max": text,
            "text_sec": tsec,
            "vgpr_max": max([k["vgpr_count"] for k in co["kernels"]] or [0]),
            "sgpr_max": max([k["sgpr_count"] for k in co["kernels"]] or [0]),
            "vgpr_spill_max": max([k["vgpr_spill_count"] for k in co["kernels"]] or [0]),
            "priv_max": max([k["private_segment_fixed_size"] for k in co["kernels"]] or [0]),
            "lds_max": max([k["group_segment_fixed_size"] for k in co["kernels"]] or [0]),
            "lds_bad": max([k["lds_bad"] for k in co["kernels"]] or [0]),
            "lds_dword": lds,
            "s_bfe_i64": sbfe,
            "buffer_wbinvl1": wbinv,
            "ok": co["ok"],
            "failures": "; ".join(sorted({f for k in co["kernels"] for f in k["failures"]})),
        })

    with open(os.path.join(outdir, "sweep.json"), "w") as fh:
        json.dump(rows, fh, indent=1)

    # verdict per object
    def verdict(r):
        bad = []
        if r["text_max"] > 24576:
            bad.append("text>24576")
        if r["vgpr_max"] > 64:
            bad.append("vgpr>64")
        if r["priv_max"] != 0:
            bad.append("scratch!=0")
        if r["vgpr_spill_max"] != 0:
            bad.append("spill!=0")
        if r["lds_bad"] != 0:
            bad.append("lds_bad")
        if r["lds_dword"] != 0:
            bad.append("lds_dword")
        if r["s_bfe_i64"] != 0:
            bad.append("s_bfe_i64")
        if r["buffer_wbinvl1"] != 0:
            bad.append("wbinvl1")
        return "PASS" if not bad else "FAIL(" + ",".join(bad) + ")"

    print("| object | bundle member | kernels | .text B | max VGPR | max SGPR | spill | scratch B | LDS B | lds_dword | s_bfe_i64 | wbinvl1 | verdict |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        print("| %s | %s | %d | %d | %d | %d | %d | %d | %d | %d | %d | %d | %s |" % (
            r["owner"], r["member"] or "-", r["kernels"], r["text_max"], r["vgpr_max"],
            r["sgpr_max"], r["vgpr_spill_max"], r["priv_max"], r["lds_max"],
            r["lds_dword"], r["s_bfe_i64"], r["buffer_wbinvl1"], verdict(r)))
    npass = sum(1 for r in rows if verdict(r) == "PASS")
    print("\nOBJECTS: %d, PASS: %d, FAIL: %d" % (len(rows), npass, len(rows) - npass))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
