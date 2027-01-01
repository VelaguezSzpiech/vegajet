#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_hidden_check.py MODULE.hsaco...   Kernels that keep activations in s36..s99 behind the compiler's back (vj_hy41_down_rt_*, inline assembly without outputs).
Checked on the built object, on EVERY path of the control flow graph; exit code 1 if anything fails, so that the build stops:
 1 s36..s99 occur in two forms only: as the destination of s_load_dwordx16 into s[36:51], s[52:67], s[68:83] or s[84:99], and as src1 of v_dot2_f32_f16.
 2 each block goes load -> s_waitcnt lgkmcnt(0) -> reads -> next load: no read of a block that was never loaded or still under way, no load on a block under way, no word read twice, and no
   load on a block of which some word has not been read (a load moved up over the products of the values before it, or products moved down, ends here).
 3 the base of every such load holds, on all paths, the field x of the arguments (offset 16) and nothing else; its offset is written by scalar arithmetic or loads,
   and no instruction between the last write of base or offset and the load is a pending load into them without a wait.
 4 no block is under way at s_endpgm; no indirect register access, calls or jumps through registers.
 5 the descriptor gives every wave s0..s99 and vcc; no spills, no scratch.
What it cannot know: that the offset is the one that was meant. That is covered by the bits of the results (tools/hy41_down_rt_sim.py)."""
import os, re, struct, subprocess, sys
LLVM = os.environ.get('LLVM_BIN', '/opt/rocm-6.4.1/llvm/bin'); LO, HI, X = 36, 99, 16
SREG = re.compile(r'\bs(?:\[(\d+):(\d+)\]|(\d+)\b)')
def regs(t): return [(int(a), int(b)) if a else (int(c), int(c)) for a, b, c in SREG.findall(t)]
def hit(t): return any(b >= LO and a <= HI for a, b in regs(t))
def split(t):
    p = t.split(None, 1); return p[0], [x.strip() for x in re.split(r',(?![^\[]*\])', p[1])] if len(p) > 1 else []
def load(path):
    out = subprocess.run([LLVM+'/llvm-objdump', '-d', '--no-show-raw-insn', path], capture_output=True, text=True, check=True).stdout
    k, name = {}, None
    for s in out.splitlines():
        m = re.match(r'^[0-9a-f]+ <(\S+)>:', s)
        if m: name = m[1]; k[name] = []; continue
        m = re.match(r'^\s+(\S.*?)\s*//\s*([0-9A-F]+):?(.*)$', s)
        if m and name: k[name].append((int(m[2], 16), m[1].strip(), m[3]))
    return k
def check(name, ins, note, kd):
    bad = []; at = {a: i for i, (a, _, _) in enumerate(ins)}; nxt = []; base0 = ins[0][0]
    say = lambda i, s: bad.append(f'{name}+0x{ins[i][0]-base0:x} {ins[i][1]}: {s}')
    for i, (a, t, tail) in enumerate(ins):
        op, arg = split(t)
        if op == 's_endpgm': nxt.append([]); continue
        if re.match(r's_(setpc|swappc|call|cbranch_(g_fork|i_fork|join)|movrel|set_gpr_idx)|v_movrel', op): say(i, 'not allowed here'); nxt.append([]); continue
        if op == 's_branch' or op.startswith('s_cbranch'):
            d = int(arg[0]); d -= 65536*(d > 32767); to = a+4+4*d
            if to not in at: say(i, 'jumps out of the kernel'); nxt.append([]); continue
            nxt.append([at[to]]+([i+1] if op != 's_branch' else [])); continue
        nxt.append([i+1] if i+1 < len(ins) else [])
    kind = []                                                   # (load, block, base, offset) | (read, block, word) | (wait,) | (end,) | None
    for i, (a, t, _) in enumerate(ins):
        op, arg = split(t); k = None
        if op == 's_endpgm': k = ('end',)
        elif op == 's_waitcnt' and 'lgkmcnt(0)' in t: k = ('wait',)
        elif hit(t):
            if op == 's_load_dwordx16':
                (r0, r1), = regs(arg[0]); off = arg[2].split()
                if (r0-LO) % X or r1 != r0+X-1 or r1 > HI or hit(' '.join(arg[1:])): say(i, 'load into a part of a block')
                else: k = ('load', (r0-LO)//X, regs(arg[1])[0], regs(off[0])[0] if regs(off[0]) else None)
                if len(off) > 1 and off[1] not in ('offset:0x0',): say(i, 'unexpected constant offset')
            elif op.startswith('v_dot2_f32_f16') and len(arg) == 4 and re.fullmatch(r's\d+', arg[2]) and not hit(arg[0]+' '+arg[1]+' '+arg[3]):
                r = int(arg[2][1:]); k = ('read', (r-LO)//X, (r-LO) % X)
            else: say(i, 'uses s36..s99')
        kind.append(k)
    if bad: return bad
    # state of the four blocks: None never loaded, -1 under way, else mask of the words read since the wait
    seen = [set() for _ in ins]; todo = [(0, (None,)*4)]; seen[0].add(todo[0][1]); told = set()
    while todo:
        i, st = todo.pop(); k = kind[i]; s = list(st)
        def err(m):
            if (i, m) not in told: told.add((i, m)); say(i, m)
        if k:
            if k[0] == 'wait': s = [0 if v == -1 else v for v in s]
            elif k[0] == 'read':
                if s[k[1]] is None or s[k[1]] == -1: err('reads a block that is '+('under way' if s[k[1]] == -1 else 'not loaded'))
                elif s[k[1]] >> k[2] & 1: err('reads a word a second time: a load is missing between')
                else: s[k[1]] |= 1 << k[2]
            elif k[0] == 'load':
                if s[k[1]] == -1: err('loads a block that is under way')
                elif s[k[1]] not in (None, 0xffff): err('loads a block that has not been read to its end')
                s[k[1]] = -1
            elif k[0] == 'end' and -1 in s: err('ends with a load under way')
        s = tuple(s)
        for n in nxt[i]:
            if s not in seen[n]: seen[n].add(s); todo.append((n, s))
        if sum(map(len, seen)) > 5_000_000: say(i, 'too many states'); break
    # reaching writes of the base registers and of the offset
    writes = []
    for a, t, _ in ins:
        op, arg = split(t); w = set()
        if arg and (op.startswith('s_') and not re.match(r's_(cmp|cbranch|branch|waitcnt|barrier|bitcmp|nop|endpgm|dcache|store|sendmsg|setreg)', op) or op.startswith(('v_readfirstlane', 'v_readlane')) or op.startswith('v_cmp') or '_co_' in op):
            for x in arg[:2] if '_co_' in op else arg[:1]:
                for p, q in regs(x): w |= set(range(p, q+1))
        if 'saveexec' in op or op.startswith('s_and_saveexec'): pass
        writes.append(w)
    prev = [[] for _ in ins]
    for i, ns in enumerate(nxt):
        for n in ns: prev[n].append(i)
    def reach(i, r):
        out, done, go = set(), set(), list(prev[i])+([-1] if i == 0 else [])
        while go:
            j = go.pop()
            if j in done: continue
            done.add(j)
            if j == -1: out.add(-1); continue
            if r in writes[j]: out.add(j); continue
            go += prev[j]+([-1] if j == 0 else [])
        return out
    ka = kd['kernarg']; loads = [i for i, k in enumerate(kind) if k and k[0] == 'load']
    def is_arg(r, want, i, deep=0):                             # does scalar register r, read at i, hold the dword `want` of the arguments on every path
        for j in reach(i, r):
            if j == -1: return False
            op, arg = split(ins[j][1])
            if op.startswith('s_load_dword'):
                (b0, b1), = regs(arg[1]); (d0, _), = regs(arg[0]); f = arg[2].split()
                try: o = int(f[0], 0)
                except ValueError: return False
                if o+4*(r-d0) != want or not is_ka(b0, j, deep): return False
            elif op in ('s_mov_b32', 's_mov_b64') and regs(arg[1]) and deep < 8:
                (d0, _), = regs(arg[0]); (q0, _), = regs(arg[1])
                if not is_arg(q0+r-d0, want, j, deep+1): return False
            else: return False
        return True
    def is_ka(r, i, deep=0):                                    # register pair r holds the address of the arguments
        for q in (0, 1):
            for j in reach(i, r+q):
                if j == -1:
                    if r != ka: return False
                    continue
                op, arg = split(ins[j][1])
                if op not in ('s_mov_b32', 's_mov_b64') or not regs(arg[1]) or deep > 8: return False
                (d0, _), = regs(arg[0]); (q0, _), = regs(arg[1])
                if not is_ka(q0+r-d0 if op == 's_mov_b64' else q0-q, j, deep+1): return False
        return True
    for i in loads:
        _, _, (b, _), off = kind[i]
        if not is_arg(b, 16, i) or not is_arg(b+1, 20, i): say(i, 'its base is not the field x of the arguments on every path')
        if off is None: say(i, 'no offset register'); continue
        for r in (b, b+1, off[0]):
            for j in reach(i, r):
                if j == -1: say(i, f's{r} is not set on every path'); continue
                if ins[j][1].startswith('s_load'):              # a wait has to stand between, on every path
                    go, done = [n for n in nxt[j]], set()
                    while go:
                        n = go.pop()
                        if n == i: say(i, f's{r} may still be under way'); break
                        if n in done or kind[n] == ('wait',) or r in writes[n]: continue
                        done.add(n); go += nxt[n]
    if len(loads) == 0 or not any(k and k[0] == 'read' for k in kind): bad.append(name+': no hidden loads found: wrong kernel for this check')
    if kd['sgprs'] < HI+1+2: bad.append(f"{name}: the descriptor gives a wave {kd['sgprs']} scalar registers")
    if note['sgpr_count'] < HI+1: bad.append(f"{name}: metadata says {note['sgpr_count']} scalar registers")
    for f in ('sgpr_spill_count', 'vgpr_spill_count', 'private_segment_fixed_size'):
        if note[f]: bad.append(f'{name}: {f} {note[f]}')
    print(f"{name}: {len(loads)} loads, {sum(1 for k in kind if k and k[0] == 'read')} reads, {sum(map(len, seen))} states, {kd['sgprs']} scalar registers a wave: {'FAIL' if bad else 'PASS'}")
    return bad
def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); bad = []
    for path in sys.argv[1:]:
        raw = open(path, 'rb').read(); notes = subprocess.run([LLVM+'/llvm-readelf', '--notes', path], capture_output=True, text=True, check=True).stdout
        syms = subprocess.run([LLVM+'/llvm-readelf', '-sW', path], capture_output=True, text=True, check=True).stdout; sect = subprocess.run([LLVM+'/llvm-readelf', '-SW', path], capture_output=True, text=True, check=True).stdout
        ro = re.search(r'\.rodata\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)', sect); names = load(path); meta = {}
        for part in re.split(r'\n  - ', notes)[1:]:
            n = re.search(r'\.name:\s+(\S+)\n(?:.*\n)*?\s+\.private_segment', part); m = re.findall(r'^    \.(\w+):\s+(\d+)$', '    '+part.lstrip(), re.M); s = re.search(r'\.symbol:\s+(\S+)\.kd', part)
            if s: meta[s[1]] = {a: int(b) for a, b in m}
        for n, ins in names.items():
            if n not in meta: continue
            v = next(int(x.split()[1], 16) for x in syms.splitlines() if x.split() and x.split()[-1] == n+'.kd'); o = v-int(ro[1], 16)+int(ro[2], 16)
            r1, r2, prop = struct.unpack_from('<IIH', raw, o+48); ka = sum(c*(prop >> b & 1) for b, c in ((0, 4), (1, 2), (2, 2)))
            while ins and ins[-1][1].startswith(('s_nop', 's_code_end')): ins = ins[:-1]
            bad += check(n, ins, meta[n], {'kernarg': ka, 'sgprs': ((r1 >> 6 & 15)+1)*8})
    for b in bad[:40]: print('  FAIL', b)
    print('hidden registers:', 'FAIL' if bad else 'PASS'); return 1 if bad else 0
if __name__ == '__main__': sys.exit(main())
