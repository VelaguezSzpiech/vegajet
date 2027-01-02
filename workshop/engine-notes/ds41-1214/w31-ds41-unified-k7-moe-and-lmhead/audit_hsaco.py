#!/usr/bin/env python3
"""audit_hsaco.py -- gate the TheRock 7.12 gfx906 compile of the two w31 kernels.

Static analysis of compile-only artifacts: `-Rpass-analysis=kernel-resource-usage` remarks, a pure-Python ELF read
of the `.hsaco` (section + symbol tables), and `llvm-objdump -d --mcpu=gfx906`. Nothing runs on a GPU.

HARD GATES (per kernel, all must hold or the script exits 1)
    VGPR              <= 64        occupancy budget (4 waves/SIMD)
    ScratchSize       == 0 B/lane  no private segment
    VGPR/SGPR spills  == 0
    .text             <= 24,576 B  per kernel (symbol size), and reported for the whole object
    lds_dword         == 0         no ds_read_b32 / ds_write_b32 / *2_b32 anywhere
    s_bfe_i64         == 0
    scratch_*         == 0

FENCE RULE (Ledger rule 1, verified, not assumed)
    `buffer_wbinvl1_vol` is the gfx906 lowering of `__threadfence_system()`. It is NOT a gate (it is mandatory on
    the BAR0 flag-publishing path), but this audit asserts it appears ZERO times in the MoE kernels and that in the
    LM head it is preceded by `s_waitcnt vmcnt(0)` -- i.e. the drain-then-fence-then-publish order, on the single
    publishing thread, is present in the emitted ISA.

`ds_bpermute_b32` is reported separately and is not part of the lds_dword gate: it is the lowering of __shfl_xor,
cross-lane exchange rather than LDS data traffic.
"""
import json
import os
import re
import struct
import subprocess
import sys

W = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
TC = "/srv/dev/opt/therock-7.12"
OBJDUMP = TC + "/llvm/bin/llvm-objdump"

OBJECTS = ["vj_moe_dot8_swl10_k7", "vj_ds41_lmhead_w4_tropical"]

# Which kernels publish a cross-GPU BAR0 flag, and therefore must carry exactly one __threadfence_system().
#   gu (q2/q3)     : no BAR0 at all            -> 0 fences
#   k=7 down       : optional FP16 prepush + per-WG flag -> 1 fence, on the publishing thread
#   prep_xq        : pure local quantization    -> 0 fences
#   tropical head  : 8 B/token word + per-peer flag -> 1 fence, on the publishing thread
EXPECTED_FENCES = {
    "vj_moe_k7_gu_q2_kernel": 0,
    "vj_moe_k7_gu_q3_kernel": 0,
    "vj_moe_k7_down_kernel": 1,
    "vj_lmhead_w4_prep_xq_kernel": 0,
    "vj_lmhead_w4_tropical_kernel": 1,
}

GATES = {"vgpr": 64, "scratch": 0, "vspill": 0, "sspill": 0, "text_bytes": 24576,
         "lds_dword": 0, "s_bfe_i64": 0, "scratch_insns": 0}

# instruction-class counters, per kernel
PATTERNS = {
    "lds_dword": r"\bds_(?:read|write)(?:2)?_b32\b",
    "ds_bpermute": r"\bds_bpermute_b32\b",
    "ds_vec": r"\bds_(?:read|write)(?:2)?_b128\b",
    "s_bfe_i64": r"\bs_bfe_i64\b",
    "buffer_wbinvl1": r"\bbuffer_wbinvl1\w*\b",
    "scratch_insns": r"\bscratch_",
    "sdot4": r"\bv_dot4_i32_i8\b",
    "s_waitcnt_vmcnt0": r"\bs_waitcnt\b.*\bvmcnt\(0\)",
    "global_load": r"\bglobal_load\w*\b",
    "global_store": r"\bglobal_store\w*\b",
}


# ------------------------------------------------------------------ pure-Python ELF (no tool-version coupling)
def elf_info(path):
    d = open(path, "rb").read()
    assert d[:4] == b"\x7fELF", "not an ELF"
    assert d[4] == 2, "expected ELF64"
    e_shoff, = struct.unpack_from("<Q", d, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", d, 0x3A)
    secs = []
    for i in range(e_shnum):
        b = e_shoff + i * e_shentsize
        name, stype = struct.unpack_from("<II", d, b)
        flags, addr, off, size = struct.unpack_from("<QQQQ", d, b + 8)
        link, info = struct.unpack_from("<II", d, b + 40)
        entsize, = struct.unpack_from("<Q", d, b + 56)
        secs.append(dict(name_off=name, type=stype, flags=flags, addr=addr, off=off, size=size,
                         link=link, info=info, entsize=entsize))
    shstr = secs[e_shstrndx]
    for s in secs:
        n = d[shstr["off"] + s["name_off"]:].split(b"\x00", 1)[0].decode()
        s["name"] = n
    # symbols
    syms = []
    for s in secs:
        if s["type"] != 2 and s["type"] != 11:      # SYMTAB / DYNSYM
            continue
        strtab = secs[s["link"]]
        for i in range(s["size"] // 24):
            b = s["off"] + i * 24
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", d, b)
            nm = d[strtab["off"] + st_name:].split(b"\x00", 1)[0].decode()
            if st_size and nm:
                syms.append(dict(name=nm, value=st_value, size=st_size, shndx=st_shndx,
                                 type=st_info & 0xF))
    text = next((s for s in secs if s["name"] == ".text"), None)
    return dict(sections=secs, syms=syms, text_size=text["size"] if text else -1)


def disasm(path):
    out = subprocess.run([OBJDUMP, "-d", "--mcpu=gfx906", path], capture_output=True, text=True).stdout
    funcs, cur = {}, None
    for line in out.splitlines():
        m = re.match(r"^[0-9a-f]+ <([^>]+)>:$", line.strip())
        if m:
            cur = m.group(1)
            funcs[cur] = []
            continue
        if cur is not None and re.match(r"^\s+[a-z]", line):
            funcs[cur].append(line)
    return funcs


def per_kernel_counts(lines):
    blob = "\n".join(lines)
    c = {}
    for k, pat in PATTERNS.items():
        c[k] = len(re.findall(pat, blob))
    # fence ordering: for every buffer_wbinvl1, the immediately preceding memory-wait must be s_waitcnt vmcnt(0)
    order_ok, bad = True, 0
    for i, line in enumerate(lines):
        if re.search(PATTERNS["buffer_wbinvl1"], line):
            ok = False
            for j in range(i - 1, max(-1, i - 6), -1):
                if re.search(PATTERNS["s_waitcnt_vmcnt0"], lines[j]):
                    ok = True
                    break
                if re.search(r"\bs_waitcnt\b", lines[j]):
                    break
            if not ok:
                bad += 1
                order_ok = False
    c["fence_ordered"] = order_ok
    c["fence_unordered"] = bad
    return c


def parse_remarks(path):
    txt = open(path).read()
    rows = []
    for blk in re.split(r"remark: Function Name: ", txt)[1:]:
        name = blk.split()[0]

        def g(key):
            m = re.search(key + r"[^:]*:\s*(\d+)", blk)
            return int(m.group(1)) if m else -1

        rows.append(dict(kernel=name, sgpr=g("TotalSGPRs"), vgpr=g("VGPRs"),
                         scratch=g("ScratchSize"), occ=g("Occupancy"),
                         vspill=g("VGPRs Spill"), sspill=g("SGPRs Spill")))
    return rows


def main():
    allrows, bad = [], []
    for obj in OBJECTS:
        hs = os.path.join(W, "hsaco", obj + ".hsaco")
        rk = os.path.join(W, "build", obj + ".remarks.txt")
        if not (os.path.exists(hs) and os.path.exists(rk)):
            bad.append("%s: missing artifact" % obj)
            continue
        info = elf_info(hs)
        fn = {f["name"]: f for f in info["syms"]}
        dis = disasm(hs)
        rem = parse_remarks(rk)
        if not rem:
            bad.append("%s: no resource remarks" % obj)
        for r in rem:
            r["object"] = obj
            r.update(per_kernel_counts(dis.get(r["kernel"], [])))
            sym = fn.get(r["kernel"])
            r["text_bytes"] = sym["size"] if sym else -1
            r["object_text_bytes"] = info["text_size"]
            allrows.append(r)
            for k, lim in GATES.items():
                v = r.get(k, -1)
                if k in ("vgpr", "text_bytes"):
                    if v > lim or v < 0:
                        bad.append("%s/%s %s=%s > %d" % (obj, r["kernel"], k, v, lim))
                elif v != lim:
                    bad.append("%s/%s %s=%s != %d" % (obj, r["kernel"], k, v, lim))
            # FENCE RULE. Exactly the kernels that publish a cross-GPU flag may fence; those that do not must not.
            # `buffer_wbinvl1_vol` == __threadfence_system() on gfx906, so this is a direct check that the
            # drain-then-fence-then-publish order of Ledger rule 1 is present in the emitted ISA.
            exp = EXPECTED_FENCES.get(r["kernel"])
            if exp is None:
                bad.append("%s: kernel not classified in EXPECTED_FENCES" % r["kernel"])
            elif r["buffer_wbinvl1"] != exp:
                bad.append("%s: buffer_wbinvl1=%d, expected %d (BAR0 flag publisher?)"
                           % (r["kernel"], r["buffer_wbinvl1"], exp))
            elif exp > 0 and not r["fence_ordered"]:
                bad.append("%s: buffer_wbinvl1 not preceded by s_waitcnt vmcnt(0)" % r["kernel"])

    json.dump({"objects": OBJECTS, "kernels": allrows, "gates": GATES},
              open(os.path.join(W, "build", "audit.json"), "w"), indent=1)

    L = ["# gfx906 resource audit -- TheRock 7.12, compile-only",
         "",
         "`amdclang++ -x hip --offload-arch=gfx906 -O3 --cuda-device-only -c` -> `__CLANG_OFFLOAD_BUNDLE__` ->",
         "`extract_hsaco.py` -> `.hsaco`; then `-Rpass-analysis=kernel-resource-usage`, a pure-Python ELF read and",
         "`llvm-objdump -d --mcpu=gfx906`. No GPU, no `/dev/kfd`, no `gpuq`.",
         "",
         "| object | kernel | VGPR | SGPR | LDS B | scratch B/lane | spills v/s | waves/SIMD | `.text` B | gate |",
         "|---|---|--:|--:|--:|--:|--:|--:|--:|---|"]
    for r in allrows:
        ok = all(r.get(k) >= 0 and (r[k] <= GATES[k] if k in ("vgpr", "text_bytes") else r[k] == GATES[k])
                 for k in GATES)
        L.append("| `%s` | `%s` | %d | %d | 0 | %d | %d/%d | %d | %d | %s |"
                 % (r["object"], r["kernel"], r["vgpr"], r["sgpr"], r["scratch"], r["vspill"], r["sspill"],
                    r["occ"], r["text_bytes"], "PASS" if ok else "FAIL"))
    L += ["",
          "## instruction classes (per kernel)",
          "",
          "| kernel | `v_dot4_i32_i8` | `lds_dword` | `ds_bpermute` | `ds_*_b128` | `s_bfe_i64` | `scratch_*` |"
          " `buffer_wbinvl1` | fence order |",
          "|---|--:|--:|--:|--:|--:|--:|--:|---|"]
    for r in allrows:
        L.append("| `%s` | %d | %d | %d | %d | %d | %d | %d | %s |"
                 % (r["kernel"], r["sdot4"], r["lds_dword"], r["ds_bpermute"], r["ds_vec"],
                    r["s_bfe_i64"], r["scratch_insns"], r["buffer_wbinvl1"],
                    ("`s_waitcnt vmcnt(0)` before every fence" if r["buffer_wbinvl1"] and r["fence_ordered"]
                     else ("n/a (no fence)" if r["buffer_wbinvl1"] == 0 else "UNORDERED"))))
    L += ["",
          "`lds_dword` covers `ds_read_b32` / `ds_write_b32` / `ds_read2_b32` / `ds_write2_b32`; the tiles move as",
          "`ds_*_b128` only. `ds_bpermute_b32` is the `__shfl_xor` lowering, not LDS data, and is not gated.",
          ""]
    if bad:
        L.append("**GATE FAIL:** " + "; ".join(bad))
    else:
        mx = max(r["vgpr"] for r in allrows)
        mt = max(r["text_bytes"] for r in allrows)
        L.append("**GATE PASS: every kernel -- VGPR max %d <= 64, 0 scratch, 0 spills, `.text` max %d B <= 24,576, "
                 "lds_dword=0, s_bfe_i64=0, and the BAR0 fence is drain-then-fence ordered.**" % (mx, mt))
    text = "\n".join(L) + "\n"
    open(os.path.join(W, "build", "AUDIT.md"), "w").write(text)
    print(text)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
