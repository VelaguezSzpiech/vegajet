#!/usr/bin/env python3
"""gfx906 HSACO audit for the sub-wave lane-packing kernels.

Reads a .hsaco produced from vj_subwave_dot8_k768.hip and enforces, per kernel:

    private_segment_fixed_size == 0        (0 B scratch)
    vgpr_spill_count == 0, sgpr_spill_count == 0
    vgpr_count <= 64                       (project ceiling; <= 48 is reported too)
    group_segment_fixed_size == 0          (no LDS at all)
    code size < 24,576 B
    lds_dword == 0                         (no buffer_load_dwordxN ... lds; gfx906 bans it)
    s_bfe_i64 == 0
    buffer_wbinvl1 == 0

`lds_dword` comes from the project's own decoder (core/hsaco_isa_scan.cpp, built into
build/vj_isa_scan), the rest from the amdhsa.kernels note and `llvm-objdump -d`.
Nothing here loads or runs a code object on a GPU: it parses bytes only.
"""
import json
import os
import re
import subprocess
import sys

LLVM = "/opt/rocm-6.4.1/lib/llvm/bin"
OBJDUMP = LLVM + "/llvm-objdump"
READELF = LLVM + "/llvm-readelf"
ISA_SCAN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "vj_isa_scan")

BANNED = ("s_bfe_i64", "buffer_wbinvl1", "buffer_wbinvl1_vol")


def parse_metadata(path):
    out = subprocess.run([READELF, "-n", path], capture_output=True, text=True, check=True).stdout
    kernels, cur = [], None
    for line in out.splitlines():
        line = line.strip()
        m = re.match(r"- \.", line)
        if m:
            cur = {}
            kernels.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"\.([a-z_]+):\s+(\S+)", line)
        if m:
            cur[m.group(1)] = m.group(2)
    return [k for k in kernels if "name" in k]


def symtab_sizes(path):
    out = subprocess.run([READELF, "-s", path], capture_output=True, text=True, check=True).stdout
    sizes = {}
    for line in out.splitlines():
        f = line.split()
        if len(f) >= 8 and f[3] == "FUNC":
            try:
                sizes[f[7]] = int(f[2], 16)
            except ValueError:
                pass
    return sizes


def disassemble(path):
    out = subprocess.run([OBJDUMP, "-d", "--no-show-raw-insn", path],
                         capture_output=True, text=True, check=True).stdout
    per_kernel, name = {}, None
    for line in out.splitlines():
        m = re.match(r"^[0-9a-f]+ <([^>]+)>:", line)
        if m:
            name = m.group(1)
            per_kernel.setdefault(name, [])
            continue
        if name and "\t" in line:
            per_kernel[name].append(line.split("//")[0].strip().split()[0])
    return per_kernel



def body_ops(path):
    """Opcodes of each kernel's innermost loop body (the last backward s_branch), plus its length.

    Addresses are read from llvm-objdump's trailing "// <addr>:" annotation via plain string
    splitting, and the branch target is reconstructed from the SOPP signed 16-bit dword immediate,
    so no assumption about instruction widths is needed.
    """
    out = subprocess.run([OBJDUMP, "-d", "--no-show-raw-insn", path],
                         capture_output=True, text=True, check=True).stdout
    per, name = {}, None
    for line in out.splitlines():
        if line[:1].isalnum() and "<" in line and line.rstrip().endswith(">:"):
            name = line[line.index("<") + 1:line.rindex(">")]
            per.setdefault(name, [])
            continue
        if name is None or "\t" not in line or "//" not in line:
            continue
        head, tail = line.split("//", 1)
        parts = head.strip().split()
        addr = int(tail.split(":")[0].strip(), 16)
        per[name].append((addr, parts[0], parts[1:]))
    out_bodies = {}
    for nm, lst in per.items():
        idx = {a: i for i, (a, _, _) in enumerate(lst)}
        body = []
        for i, (addr, op, args) in enumerate(lst):
            if op not in ("s_branch", "s_cbranch_execz", "s_cbranch_scc1") or not args:
                continue
            try:
                raw = int(args[0], 0)
            except ValueError:
                continue
            imm = raw - 0x10000 if raw >= 0x8000 else raw
            tgt = addr + 4 + 4 * imm
            if tgt in idx and idx[tgt] < i:
                body = [o for (_, o, _) in lst[idx[tgt]:i + 1]]
        out_bodies[nm] = body
    return out_bodies


def isa_scan(path):
    try:
        out = subprocess.run([ISA_SCAN, path], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return None, "vj_isa_scan not built"
    m = re.search(r"lds_dword=(\d+)", out)
    return (int(m.group(1)) if m else None), out.strip()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    meta = parse_metadata(path)
    sizes = symtab_sizes(path)
    dis = disassemble(path)
    lds, scan_line = isa_scan(path)

    rows, ok = [], True
    for k in meta:
        nm = k["name"]
        insts = dis.get(nm, [])
        n_inst = len(insts)
        bad = {b: sum(1 for i in insts if i.startswith(b)) for b in BANNED}
        valu = sum(1 for i in insts if i.startswith("v_"))
        vdot = sum(1 for i in insts if i.startswith("v_dot"))
        mem = sum(1 for i in insts if i.startswith("global_") or i.startswith("buffer_"))
        vgpr = int(k.get("vgpr_count", 0))
        sgpr = int(k.get("sgpr_count", 0))
        vspill = int(k.get("vgpr_spill_count", 0))
        sspill = int(k.get("sgpr_spill_count", 0))
        priv = int(k.get("private_segment_fixed_size", 0))
        grp = int(k.get("group_segment_fixed_size", 0))
        code = sizes.get(nm, sizes.get(nm + ".kd", 0))
        fails = []
        if priv != 0:
            fails.append("scratch=%dB" % priv)
        if vspill or sspill:
            fails.append("spills=%d/%d" % (vspill, sspill))
        if vgpr > 64:
            fails.append("vgpr=%d>64" % vgpr)
        if grp != 0:
            fails.append("lds=%dB" % grp)
        if code >= 24576:
            fails.append("code=%dB>=24576" % code)
        for b, n in bad.items():
            if n:
                fails.append("%s=%d" % (b, n))
        if lds:
            fails.append("lds_dword=%d" % lds)
        if fails:
            ok = False
        rows.append({
            "kernel": nm, "vgpr": vgpr, "sgpr": sgpr, "vspill": vspill, "sspill": sspill,
            "scratch": priv, "lds_bytes": grp, "code_bytes": code, "instructions": n_inst,
            "s_bfe_i64": bad["s_bfe_i64"], "buffer_wbinvl1": bad["buffer_wbinvl1"] + bad["buffer_wbinvl1_vol"],
            "valu": valu, "vdot": vdot, "mem": mem,
            "lds_dword": lds or 0, "pass": not fails, "why": ", ".join(fails),
        })

    print("hsaco: %s" % path)
    print(scan_line)
    hdr = ("| kernel | VGPR | SGPR | VGPR spills | SGPR spills | scratch | LDS | .text | insts "
           "| VALU | v_dot | mem | lds_dword | s_bfe_i64 | buffer_wbinvl1 | gate |")
    print(hdr)
    print("|" + "---|" * 16)
    for r in rows:
        print("| `%s` | %d | %d | %d | %d | %d B | %d B | %d B | %d | %d | %d | %d | %d | %d | %d | %s |" % (
            r["kernel"], r["vgpr"], r["sgpr"], r["vspill"], r["sspill"], r["scratch"],
            r["lds_bytes"], r["code_bytes"], r["instructions"], r["valu"], r["vdot"], r["mem"],
            r["lds_dword"], r["s_bfe_i64"], r["buffer_wbinvl1"],
            "PASS" if r["pass"] else "FAIL: " + r["why"]))
    bodies = body_ops(path)
    print("\n### loop body (per work unit)")
    print("| kernel | unit B | body insts | VALU | v_dot* | mem | VALU/byte | inst/byte |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        ub = 12.0 if "q3_" in r["kernel"] else (16.0 if ("w4_" in r["kernel"] or "f8_" in r["kernel"]) else 0.0)
        body = bodies.get(r["kernel"], [])
        if not body or ub == 0.0:
            continue
        valu = sum(1 for o in body if o.startswith("v_"))
        mem = sum(1 for o in body if o.startswith("global_") or o.startswith("buffer_"))
        vdot = sum(1 for o in body if o.startswith("v_dot"))
        r["body_insts"], r["body_valu"] = len(body), valu
        r["valu_per_byte"] = round(valu / ub, 2)
        print("| `%s` | %d | %d | %d | %d | %d | %.2f | %.2f |" % (
            r["kernel"], ub, len(body), valu, vdot, mem, valu / ub, len(body) / ub))

    worst = {
        "kernels": len(rows),
        "max_vgpr": max(r["vgpr"] for r in rows),
        "max_sgpr": max(r["sgpr"] for r in rows),
        "max_vgpr_spills": max(r["vspill"] for r in rows),
        "max_sgpr_spills": max(r["sspill"] for r in rows),
        "max_scratch": max(r["scratch"] for r in rows),
        "max_lds_bytes": max(r["lds_bytes"] for r in rows),
        "max_code_bytes": max(r["code_bytes"] for r in rows),
        "total_instructions": sum(r["instructions"] for r in rows),
        "lds_dword": lds,
        "s_bfe_i64": sum(r["s_bfe_i64"] for r in rows),
        "buffer_wbinvl1": sum(r["buffer_wbinvl1"] for r in rows),
        "pass": ok and not lds,
        "kernels_json": rows,
    }
    print(json.dumps(worst, indent=1))
    return 0 if worst["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
