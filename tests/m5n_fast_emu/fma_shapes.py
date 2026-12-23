#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""fma_shapes.py A.co:kernel[,..] B.co:kernel[,..]: how the compiler fused float products and sums.

hipcc contracts a * b + c * d as it likes, so equal source is not equal rounding. A linear walk over the code (branches
ignored) gives every register an expression; the shapes of all fused operations and of sums with a bare product are
printed that occur in B and not in A. Loads are named by component, kernel arguments by offset (+ base after the name)."""
import os
import re, subprocess, sys
OBJ = os.path.join(os.environ.get("VEGAJET_ROCM_PATH") or os.environ.get("ROCM_PATH") or "/opt/rocm", "lib/llvm/bin/llvm-objdump")

def regs(t):
    m = re.fullmatch(r"([vs])\[(\d+):(\d+)\]", t)
    if m: return [m[1] + str(i) for i in range(int(m[2]), int(m[3]) + 1)]
    return [t] if re.fullmatch(r"[vs]\d+", t) else []

def show(e, d):
    if isinstance(e, str): return e
    if e[0] == "x": return "x"  # a value of another lane
    if d == 0: return "."
    a = [show(x, d - 1) for x in e[1:]]
    if e[0] in ("mul", "add", "fma"): a[:2] = sorted(a[:2])
    return e[0] + "(" + ",".join(a) + ")"

def load(kind, dst):  # vectors by component; one or two registers are scalars (the compiler pairs them freely)
    return [kind + str(i) if len(dst) > 2 else kind.lower() for i in range(len(dst))]

def shapes(spec, depth):
    path, name = spec.split(":")
    name, _, base = name.partition("+")
    base = int(base or "0", 0)
    text = subprocess.run([OBJ, "-d", "--disassemble-symbols=" + name, path], capture_output=True, text=True, check=True).stdout
    r, out = {}, {}
    def val(t):
        if t.startswith("sext("): return "byte"
        neg = t.startswith("-") and not re.fullmatch(r"-[\d.]+", t)
        t = t.lstrip("-") if neg else t
        t = re.sub(r"^\|(.*)\|$", r"\1", t)
        v = r.get(t, "?" if regs(t) else t)
        return ("neg", v) if neg else v
    def put(ts, vs):
        for a, b in zip(ts, vs): r[a] = b
    for line in text.splitlines():
        line = line.split("//")[0].strip()
        m = re.match(r"([a-z]\w+)\s+(.*)", line)
        if not m or not re.match(r"[vsbgdf]_|buffer_|global_|ds_|flat_|image_", m[1]): continue
        op = m[1]; ops = re.split(r",\s*", m[2]); last = ops[-1].split(" ")
        ops[-1] = last[0]; dst = regs(ops[0])
        base_op = re.sub(r"_(e32|e64|sdwa|dpp)$", "", op)
        if base_op.startswith("s_load"):
            off = int(ops[2], 0) if re.fullmatch(r"[\dxa-f]+", ops[2]) else 0
            put(dst, ["K%d" % (off + 4 * i - base) for i in range(len(dst))])
        elif re.match(r"(buffer|global|flat)_load", op): put(dst, load("G", dst))
        elif op.startswith("ds_read"): put(dst, load("L", dst))
        elif re.match(r"ds_(swizzle|b?permute)", op): put(dst, [("x", val(ops[-1]))])
        elif re.match(r"(buffer|global|flat)_store|ds_|s_cmp|v_cmp|s_wait|s_c?branch|s_nop|s_bar|s_end|s_send", op): continue
        elif base_op in ("v_mov_b32", "s_mov_b32") and len(ops) > 1:
            v = val(ops[1].split(" ")[0]); put(dst, [("x", v) if op.endswith("dpp") else v])
        elif base_op == "s_mov_b64" and len(ops) > 1: put(dst, [r.get(x, "?") for x in regs(ops[1])] or ["?", "?"])
        elif base_op in ("v_mul_f32", "v_add_f32", "v_sub_f32", "v_subrev_f32"):
            a, b = val(ops[1]), val(ops[2])
            if op.endswith("dpp"): a = ("x", a)
            k = "mul" if "mul" in op else "add"
            if "subrev" in op: a = ("neg", a)
            elif "sub" in op: b = ("neg", b)
            e = (k, a, b); put(dst, [e])
            bare = lambda x: isinstance(x, tuple) and (x[0] == "mul" or x[0] == "neg" and bare(x[1]))
            if k == "add" and (bare(a) or bare(b)): out.setdefault("UNFUSED " + show(e, depth), 0); out["UNFUSED " + show(e, depth)] += 1
        elif base_op in ("v_fma_f32", "v_fmac_f32", "v_fmaak_f32", "v_fmamk_f32"):
            a = [val(x) for x in ops[1:4]]
            if base_op == "v_fmac_f32": a = [val(ops[1]), val(ops[2]), r.get(dst[0], "?")]
            if base_op == "v_fmamk_f32": a = [a[0], a[1], a[2]]
            e = ("fma", *a); put(dst, [e])
            s = show(e, depth); out[s] = out.get(s, 0) + 1
        elif base_op == "v_cndmask_b32":
            a, b = val(ops[1]), val(ops[2]); put(dst, [b if a in ("0", "?", "-1") else a])
        elif dst: put(dst, [(base_op[2:], *[val(x) for x in ops[1:3]])] * len(dst))
    return out

if __name__ == "__main__":
    depth = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    sets = []
    for side in sys.argv[1:3]:
        t = {}
        for s in side.split(","):
            for k, v in shapes(s, depth).items(): t[k] = t.get(k, 0) + v
        sets.append(t)
    a, b = sets
    print("%d shapes in A, %d in B, %d only in B" % (len(a), len(b), len(set(b) - set(a))))
    for k in sorted(set(b) - set(a)): print("  only B x%d %s" % (b[k], k))
    if len(sys.argv) > 4:
        for k in sorted(set(a) - set(b)): print("  only A x%d %s" % (a[k], k))
