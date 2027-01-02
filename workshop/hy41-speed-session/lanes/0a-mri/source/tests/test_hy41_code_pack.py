#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""test_hy41_code_pack.py BINARY MODDIR PACKLIST WORKDIR   Checks core/kfd_code_pack.hpp on the real modules, with LLVM's disassembler as the judge.
For both forms (placement only, with tails): every instruction of a copied kernel is the same as before, except s_endpgm -> branch to its own tail and
the address sums, which must give the same target; descriptors point at the copies and are otherwise unchanged; each tail is walked and every address it reads is
computed: inside the image, and all lines of all next kernels are covered. SPREAD tails are executed for every slot, SIMD, pipe, compute unit, array and
shader engine: which block each wave reads, and which sets of waves cover all blocks. Broken inputs must be refused."""
import os, re, struct, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
MC = '/opt/rocm-6.4.1/llvm/bin/llvm-mc'
binary, moddir, packlist, work = sys.argv[1:5]

def disasm(code):
    """[(offset, bytes, text)] by llvm-objdump, which shows the words as they are (llvm-mc would print a shorter form of some literals)"""
    o = f'{work}/part.o'
    t = '.text\n.globl f\n.type f,@function\nf:\n'+''.join(f'.long {w}\n' for w in struct.unpack(f'<{len(code)//4}I', code))
    subprocess.run([MC, '-arch=amdgcn', '-mcpu=gfx906', '-filetype=obj', '-o', o], input=t, text=True, check=True)
    out = []; at = 0
    for l in subprocess.run([MC.replace('llvm-mc', 'llvm-objdump'), '-d', o], capture_output=True, text=True, check=True).stdout.splitlines():
        m = re.match(r'\s+(\S.*?)\s*// ([0-9A-F]+): ([0-9A-F ]+)', l)
        if m:
            assert int(m[2], 16) == at, l
            b = b''.join(struct.pack('<I', int(x, 16)) for x in m[3].split()); out.append((at, b, m[1])); at += len(b)
    assert at == len(code), (at, len(code)); return out

def module(path, base):
    b = open(path, 'rb').read(); shoff, = struct.unpack_from('<Q', b, 40); n, = struct.unpack_from('<H', b, 60)
    sh = [struct.unpack_from('<IIQQQQIIQQ', b, shoff+64*i) for i in range(n)]; kd = {}; fn = {}
    def data(va, size):
        for s in sh:
            if s[1] == 1 and s[3] <= va and va+size <= s[3]+s[5]: return b[s[4]+va-s[3]:s[4]+va-s[3]+size]
        raise ValueError(hex(va))
    for s in sh:
        if s[1] != 2: continue
        for i in range(s[5]//24):
            name, info, _, _, va, size = struct.unpack_from('<IBBHQQ', b, s[4]+24*i); o = sh[s[6]][4]+name; nm = b[o:b.index(b'\0', o)].decode()
            if nm.endswith('.kd'): kd[nm[:-3]] = data(va, 64), va
            elif info & 15 == 2: fn[nm] = data(va, size), va
    for k in kd: assert kd[k][1]+struct.unpack_from('<q', kd[k][0], 16)[0] == fn[k][1]
    return {k: (kd[k][0], fn[k][0], base+fn[k][1]) for k in kd}

mods = {}
for i, f in enumerate(sorted(os.listdir(moddir))):
    if f.endswith('.hsaco'): mods.update(module(os.path.join(moddir, f), 0x7000000000+i*0x200000))
items = [l.split()[1:] for l in open(packlist)]
for x in items:                                                # NAME<VARIANT: the code of VARIANT under the name NAME
    if '<' in x[0]: x[0], v = x[0].split('<'); assert struct.unpack_from('<I', mods[v][0], 8) == struct.unpack_from('<I', mods[x[0]][0], 8); mods[x[0]] = mods[v]
words = [l.split()[0] for l in open(packlist)]
sites = [[k, w, n if word == 'SPREAD' or 'site' in n or 'split_pick' in n or n == 'self' else '-'] for word, (k, w, n) in zip(words, items)]      # the tails that tools/hy41_engine.cpp keeps

def run(items, tails, base, mangle=None, tag='x', spread=0):
    p = f'{work}/pieces-{tag}'; o = f'{work}/image-{tag}'
    with open(p, 'wb') as f:
        for k, waves, nxt in items:
            d, c, va = mods[k]
            if mangle: c = mangle(k, c)
            f.write(f'{k} {va} {waves} {nxt} {len(c)} {spread}\n'.encode()+d+c)
    r = subprocess.run([binary, p, str(base), str(tails), o], capture_output=True, text=True)
    return r, (open(o, 'rb').read() if r.returncode == 0 else b'')

def execute(tail, start, hw):
    """[addresses a load of the tail reads] of one wave with this HW_ID; start: address of the tail"""
    s = [0xdead]*4; scc = 0; at = {o: i for i, (o, _, _) in enumerate(tail)}; i = 0; got = []; v0 = None
    val = lambda x: s[int(x[1:])] if x[0] == 's' else int(x, 0) & 0xffffffff
    while True:
        o, b, t = tail[i]; op, _, rest = t.partition(' '); a = [x.strip() for x in rest.split(',')]; i += 1
        if op == 's_endpgm': return got
        if op == 's_getreg_b32': assert rest == 's0, hwreg(HW_REG_HW_ID)', t; s[0] = hw
        elif op == 's_bfe_u32': x, y = val(a[1]), val(a[2]); r = x >> (y & 31) & ((1 << (y >> 16 & 127))-1); s[int(a[0][1:])] = r; scc = r != 0
        elif op == 's_and_b32': r = val(a[1]) & val(a[2]); s[int(a[0][1:])] = r; scc = r != 0
        elif op == 's_add_u32': r = val(a[1])+val(a[2]); s[int(a[0][1:])] = r & 0xffffffff; scc = r >> 32
        elif op == 's_addc_u32': r = val(a[1])+val(a[2])+scc; s[int(a[0][1:])] = r & 0xffffffff; scc = r >> 32
        elif op == 's_sub_u32': r = val(a[1])-val(a[2]); s[int(a[0][1:])] = r & 0xffffffff; scc = r < 0
        elif op == 's_mul_i32': s[int(a[0][1:])] = val(a[1])*val(a[2]) & 0xffffffff
        elif op == 's_lshl_b32': r = val(a[1]) << val(a[2]) & 0xffffffff; s[int(a[0][1:])] = r; scc = r != 0
        elif op == 's_lshr_b32': r = val(a[1]) >> val(a[2]); s[int(a[0][1:])] = r; scc = r != 0
        elif op == 's_cmp_lg_u32': scc = val(a[0]) != val(a[1])
        elif op == 's_cbranch_scc1':
            if scc: i = at[o+4+4*struct.unpack('<H', b[:2])[0]]
        elif op == 's_getpc_b64': assert a == ['s[0:1]'], t; s[0], s[1] = (start+o+4) & 0xffffffff, (start+o+4) >> 32
        elif op == 's_mov_b64': assert rest == 'exec, -1', t
        elif op == 's_waitcnt': pass
        elif op == 'v_mbcnt_lo_u32_b32': assert rest == 'v0, -1, 0', t; v0 = 'lo'
        elif op == 'v_mbcnt_hi_u32_b32': assert rest == 'v0, -1, v0' and v0 == 'lo', t; v0 = 1
        elif op == 'v_lshlrev_b32_e32': assert rest == 'v0, 6, v0' and v0 == 1, t; v0 = 64
        elif op == 'global_load_dword': assert t == 'global_load_dword v1, v0, s[0:1] glc' and v0 == 64, t; got.append(s[0] | s[1] << 32)
        else: raise AssertionError(t)
def check_spread(k, tail, start, targets, waves):
    want = [a+j for a, n in targets for j in range(0, n, 4096)]; B = len(want); assert waves >= 240 and 2 <= B <= 8
    hwid = lambda slot, simd, cu, se, pipe=0, sh=0: slot | simd << 4 | pipe << 6 | cu << 8 | sh << 12 | se << 13
    place = {}
    for slot in range(10):
        for simd in range(4):
            for se in range(4):
                g = execute(tail, start, hwid(slot, simd, 5, se)); assert len(g) == 1 and g[0] in want, (k, g); place[slot, simd, se] = want.index(g[0])
                assert g == execute(tail, start, hwid(slot, simd, 5, se, 3, 1) | 0x7fff << 17)
                assert not execute(tail, start, hwid(slot, simd, (slot+simd+se) % 5, se)) and not execute(tail, start, hwid(slot, simd, 6+slot, se))
    one = min(len({place[s, m, e] for m in range(4)}) for s in range(10) for e in range(4)); assert one == min(4, B)
    two = min(len({place[t, m, e] for t in (s, s+1) for m in range(4)}) for s in range(9) for e in range(4)); assert two == B
    four = min(len({place[s, m, e] for m in range(4) for e in range(4)}) for s in range(10)); assert four == B
    print(f'   {k}: {B} blocks; one unit with one wave a SIMD covers {one}, with two neighbouring slots {two}, one wave a SIMD in all four engines {four}')
bad = 0
def s32(v): return v-(1 << 32) if v >> 31 else v
for items, tails, spread in ((items, 0, 0), (items, 1, 0), (sites, 1, 0), (sites, 1, 1)):
    for base in (0x7100000000, 0x6f00000000):
        r, img = run(items, tails, base, tag=f't{tails}', spread=spread); assert r.returncode == 0, r.stdout+r.stderr
        at = {x[1]: tuple(map(int, x[2:])) for x in map(str.split, r.stdout.splitlines())}; ends = pcs = loads = spreads = 0; lo = {}
        spans = sorted((c, c+n) for _, c, n in at.values()); assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
        for k, waves, nxt in items:
            d0, c0, va0 = mods[k]; kd, co, n = at[k]; va = base+co
            assert n == len(c0) and va % 256 == 0 and kd % 64 == 0
            d1 = img[kd:kd+64]; assert d1[:16] == d0[:16] and d1[24:] == d0[24:] and base+kd+struct.unpack_from('<q', d1, 16)[0] == va
            a, b = disasm(c0), disasm(img[co:co+n]); assert len(a) == len(b); i = 0
            while i < len(a):
                (o0, b0, t0), (o1, b1, t1) = a[i], b[i]; assert o0 == o1
                if t0.startswith('s_getpc_b64'):
                    f = lambda x, v: v+x[i][0]+4+(struct.unpack('<I', x[i+1][1][4:])[0] | struct.unpack('<I', x[i+2][1][4:])[0] << 32)
                    assert b0 == b1 and a[i+1][1][:4] == b[i+1][1][:4] and a[i+2][1][:4] == b[i+2][1][:4]
                    assert (f(a, va0)-f(b, va)) % (1 << 64) == 0; pcs += 1; i += 3; continue
                if t0 == 's_endpgm' and tails and nxt != '-':
                    w, = struct.unpack('<I', b1); assert w >> 16 == 0xbf82 and o1+4+4*(w & 0xffff) == n, (k, t1); ends += 1
                else: assert b0 == b1, (k, o0, t0, t1)
                i += 1
            if not tails or nxt == '-': continue
            # walk the tail as a finished wave does
            body = img[co+n:min([c for c, _ in spans if c > co]+[len(img)])]; tail = []
            for x in disasm(body[:body.index(struct.pack('<I', 0xbf810000))+4]):
                tail.append(x)
                if x[2] == 's_endpgm': break
            blocks = [(base+at[k if m == 'self' else m][1], at[k if m == 'self' else m][2]) for m in nxt.split(',') if m != '-' and m != k]
            if spread and int(waves) >= 240 and 'self' not in nxt.split(',') and 2 <= sum((z+4095)//4096 for _, z in blocks) <= 8:
                check_spread(k, tail, base+co+n, blocks, int(waves)); spreads = spreads+1
                for a, z in blocks: assert a-base+(z+4095)//4096*4096 <= len(img)
                continue
            names = [x[2].split()[0] for x in tail]; seen = set(); pc = None; s = [0, 0]
            allowed = {'s_getreg_b32', 's_cmp_lg_u32', 's_cbranch_scc1', 's_waitcnt', 's_mov_b64', 'v_mbcnt_lo_u32_b32', 'v_mbcnt_hi_u32_b32', 'v_lshlrev_b32_e32', 's_getpc_b64', 's_add_u32', 's_addc_u32', 'global_load_dword', 's_endpgm'}
            assert set(names) <= allowed and names[-1] == 's_endpgm' and names.count('s_endpgm') == 1, names
            assert (int(waves) < 128) == ('s_getreg_b32' not in names)
            for j, (o, b_, t) in enumerate(tail):
                if t.startswith('s_cbranch'): assert o+4+4*struct.unpack('<H', b_[:2])[0] == tail[-1][0]
                if t.startswith('s_getreg'): assert 'HW_REG_HW_ID, 8, 4' in t, t
                if t.startswith('s_getpc'): pc = base+co+n+o+4
                if t.startswith('s_add_u32'): low = struct.unpack('<I', b_[4:])[0]; pc += low
                if t.startswith('s_addc_u32'): pc = (pc+(struct.unpack('<I', b_[4:])[0] << 32)) % (1 << 64)
                if t.startswith('global_load'):
                    assert t == 'global_load_dword v1, v0, s[0:1] glc', t
                    for lane in range(64):
                        x = pc+64*lane-base; assert 0 <= x and x+4 <= len(img), (k, x); seen.add(x//64); loads += 1
            for m in nxt.split(','):
                if m == 'self': m = k
                if m != '-': assert all(q in seen for q in range(at[m][1]//64, (at[m][1]+at[m][2]-1)//64+1)), (k, m)
        if spread: assert spreads
        print(f'tails={tails} spread={spread} ({spreads} tails) base={base:#x}: {len(items)} kernels, image {len(img)} bytes, {pcs} address sums, {ends} ends redirected, {loads} tail loads inside the image')
def refused(name, items, mangle=None):
    global bad
    r, _ = run(items, 1, 0x7100000000, mangle, 'neg'); ok = r.returncode == 1 and 'REFUSED' in r.stdout; bad += not ok; print('refused:' if ok else 'NOT REFUSED:', name, r.stdout.strip()[:120])
first = items[0][0]
refused('unknown next kernel', [[first, '16', 'nothing']])
refused('double kernel', [items[0], items[0]])
refused('unknown instruction', [[first, '16', '-']], lambda k, c: b'\xff\xff\xff\xff'+c[4:])
refused('no end', [[first, '16', '-']], lambda k, c: c[:-4]+b'\0\0\x80\xbf' if c[-4:] == b'\0\0\x81\xbf' else c[:-8])
refused('jump through a register', [[first, '16', '-']], lambda k, c: b'\x00\x1d\x80\xbe'+c[4:])
print('FAILED' if bad else 'PASS'); sys.exit(bool(bad))
