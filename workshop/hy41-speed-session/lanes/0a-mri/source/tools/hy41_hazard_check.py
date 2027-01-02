#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_hazard_check.py MODULE.hsaco[:KERNEL] ...   Rules of the gfx9 hardware that the compiler keeps by itself, but not around inline assembler. CPU only.
The simulator does not know them: it finishes every instruction before the next.
  data   a vector store of more than 8 bytes, and the next instruction (no s_nop between) writes one of the vector registers that hold its data: the store may send the new value
  sgpr   a vector instruction writes a scalar register that a vector memory instruction reads less than 5 instructions later
  dpp    a vector instruction writes a vector register that a DPP instruction reads less than 2 instructions later
  wait   a register is read or written while a vector load, scalar load or local read into it is on its way
         (a second vector load into the same register is allowed: they arrive in order)
Follows every branch. FAIL with rule and place; exit code 1."""
import re, subprocess, sys
OBJ = '/opt/rocm-6.4.1/llvm/bin/llvm-objdump'
def regs(op):
    r = set()
    for k, a, b, c in re.findall(r'(?<![a-z0-9_x])([vs])(?:\[(\d+):(\d+)\]|(\d+))(?![0-9a-z_])', op): r |= {(k, i) for i in (range(int(a), int(b)+1) if a else [int(c)])}
    if re.search(r'\bvcc', op): r |= {('s', 106), ('s', 107)}
    return frozenset(r)
def kernels(f):
    t = subprocess.run([OBJ, '-d', f], capture_output=True, text=True, check=True).stdout; out = {}; cur = None
    for l in t.split('\n'):
        m = re.match(r'^([0-9a-f]+) <(\w+)>:', l)
        if m: cur = out.setdefault(m[2], []); continue
        m = re.match(r'^\t(\S+)\s*(.*?)\s*// ([0-9A-F]+):', l)
        if m and cur is not None: cur.append((int(m[3], 16), m[1], m[2]))
    return out
def none(): return frozenset()
class I:
    def __init__(s, a, op, arg):
        p = [x.strip() for x in arg.split(',')]; s.op, s.use, s.kind, s.load, s.wait, s.to, s.data, s.dst = op, regs(arg), None, none(), None, None, none(), none()
        s.vmem = bool(re.match(r'(global|flat|scratch|buffer|tbuffer|image)_', op)); s.valu = op.startswith('v_'); s.steps = int(arg, 0)+1 if op == 's_nop' else 1
        s.addr = regs(' , '.join(p[1:])); s.dpp = 'dpp' in op or 'row_mask' in arg or 'quad_perm' in arg
        if s.valu:
            two = re.search(r'_co_|div_scale|mad_[ui]64_', op); s.dst = regs(p[0]) | (regs(p[1]) if two else none())
            if op.startswith('v_cmp') and op.endswith('_e32') or two and op.endswith('_e32'): s.dst |= regs('vcc')
        if op == 's_waitcnt':
            v = re.search(r'vmcnt\((\d+)\)', arg); g = re.search(r'lgkmcnt\((\d+)\)', arg); s.wait = (int(v[1]) if v else None, int(g[1]) if g else None)
        elif re.match(r'(global|flat|scratch|buffer)_load', op) or s.vmem and 'atomic' in op and ' glc' in arg: s.kind, s.load = 'vector load', regs(p[0])
        elif re.match(r's_(buffer_)?load', op): s.kind, s.load = 'scalar load', regs(p[0])
        elif re.match(r'ds_(read|swizzle|bpermute|permute|\w*_rtn|consume|append)', op): s.kind, s.load = 'local read', regs(p[0])
        elif s.vmem: s.kind = 'vector load'                       # stores count as well, with no register to wait for
        elif op.startswith('ds_'): s.kind = 'local read'
        if re.match(r'(global|flat|scratch)_store_dwordx[34]', op): s.data = regs(p[1])
        elif re.match(r'buffer_store_dwordx[34]', op): s.data = regs(p[0])
        if op.startswith('s_cbranch') or op == 's_branch': o = int(arg.split()[0], 0); s.to = a+4+4*(o-65536 if o > 32767 else o)
def check(code):
    at = {a: i for i, (a, _, _) in enumerate(code)}; ins = [I(*c) for c in code]; bad = {}
    seen, todo = [set() for _ in code], [(0, (), (), ())]; n = 0
    while todo:
        i, vq, gq, last = todo.pop()                              # open loads; what vector instructions wrote: (rule, registers, steps left)
        while i < len(code) and (vq, gq, last) not in seen[i]:
            seen[i].add((vq, gq, last)); n += 1
            if n > 2_000_000: raise SystemExit('too many paths')
            x = ins[i]
            for rule, r, _ in last:
                hit = r & (x.dst | (x.load if x.vmem else none())) if rule == 'data' else r & x.use if rule == 'sgpr' and x.vmem or rule == 'dpp' and x.dpp else none()
                if hit: bad.setdefault((i, rule), sorted(hit)[:4])
            if x.wait:
                v, g = x.wait
                if v is not None: vq = vq[-v:] if v else ()
                if g is not None: gq = () if not g else gq if any(k == 'scalar load' for k, _ in gq) else gq[-g:]
            else:
                for k, d in [*(('vector load', d) for d in vq), *gq]:
                    hit = d & (x.addr if k == 'vector load' and x.kind == k else x.use)
                    if hit: bad.setdefault((i, 'wait'), sorted(hit)[:4])
                if x.kind == 'vector load': vq = (*vq, x.load)[-64:]
                elif x.kind: gq = (*gq, (x.kind, x.load))[-64:]
            new = [(q, r, s-x.steps) for q, r, s in last if s > x.steps]
            if x.data: new.append(('data', x.data, 1))
            if x.valu:
                a, b = frozenset(r for r in x.dst if r[0] == 's'), frozenset(r for r in x.dst if r[0] == 'v')
                if a: new.append(('sgpr', a, 5))
                if b: new.append(('dpp', b, 2))
            last = tuple(new)
            if x.op == 's_endpgm': break
            if x.to is not None:
                if x.op != 's_branch': todo.append((at[x.to], vq, gq, last)); i += 1
                else: i = at[x.to]
            else: i += 1
    return bad
if __name__ == '__main__':
    fail = total = 0
    for a in sys.argv[1:]:
        f, _, only = a.partition(':')
        for k, c in kernels(f).items():
            if only and k != only: continue
            b = check(c); fail += bool(b); total += 1
            if b or len(sys.argv) < 6: print(f'{"FAIL" if b else "PASS"} {k}: {len(c)} instructions, {len(b)} places')
            for i, rule in sorted(b)[:4]: print(f'   {rule} at 0x{c[i][0]-c[0][0]:x}: {c[i-1][1]} {c[i-1][2]} ; {c[i][1]} {c[i][2]}   {b[i, rule]}')
    print(f'{"FAIL" if fail else "PASS"}: {total-fail} of {total} kernels'); sys.exit(fail != 0)
