#!/usr/bin/env python3
"""k one-row launches against one merged launch, all kernels of core/hy41_rk.hpp and the three q8s products: random weights, every byte of memory compared.
bits.py [NAME...]   newest simulator; the one-row kernels are the objects of draft2's drafted engine."""
import sys, struct, zlib
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
B = '/srv/dev-bulk/builds/hy41'; ONE = B+'/draft2/eng7/mod/'; RK = B+'/decode3/rk/mod/'; RW = B+'/ffn/rows/run-walk/mod/'
print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True)
D, W, C = 3072, 12288, 1024
rng = np.random.default_rng(5)
f32 = lambda n, s=1.0: (rng.standard_normal(n)*s).astype(np.float32).view(np.uint8).copy()
z = lambda n: np.zeros(n, np.uint8)
def bf16(n, s=.05):
    out = np.empty(n, np.uint16)
    for i in range(0, n, 1 << 20):
        m = min(1 << 20, n - i)
        out[i:i+m] = ((rng.standard_normal(m, dtype=np.float32)*s).view(np.uint32) >> 16).astype(np.uint16)
    return out.view(np.uint8)
code = {}
def run(mem, mod, k, ka, gx, gy, block):
    c = code.setdefault(mod, isa.Code(mod)); return card.launch(c, k, ka, (gx*block, gy, 1), (block, 1, 1), mem, threads=4, dry=False)['us']
bad = 0
def compare(name, mem, one, many, written):
    """one: list of launches (mod, kernel, ka, gx, gy, block), many: one of them; written: (address, bytes) that must have changed"""
    global bad
    big = lambda x: len(x) > 20 << 20            # weights: one copy, its sum must stay
    crc = [zlib.crc32(x) for _, x in mem if big(x)]; a = [(v, x if big(x) else x.copy()) for v, x in mem]; b = [(v, x if big(x) else x.copy()) for v, x in mem]
    t1 = [run(a, *q) for q in one]; t = run(b, *many)
    d = {hex(v): int((x != y).sum()) for (v, x), (_, y) in zip(a, b) if (x != y).any()}; w = sum(int((x != y).sum()) for (_, x), (_, y) in zip(a, mem))
    nan = 0
    for v, n in written:
        base, x = next((base, x) for base, x in a if base <= v < base+len(x)); o, = (x[v-base:v-base+n],); before = next(y for q, y in mem if q == base)[v-base:v-base+n]
        if (o == before).all(): w = 0
        nan += int(np.isnan(o.view(np.float32)).sum())
    ok = not d and w > 0 and crc == [zlib.crc32(x) for _, x in mem if big(x)]; bad += not ok
    print(f'{name:12} k={len(one)}: {w} bytes written, {nan} NaN, different: {d or 0} | {"BITS EQUAL" if ok else "DIFFERENT"} | {len(one)} single {sum(t1):.2f} us, merged {t:.2f} us', flush=True)
def check(x, tag):
    a, b, c = (x[:, i] for i in range(3)); v = a ^ (b << 7 | b >> 25) ^ (c << 13 | c >> 19); return np.uint32(tag << 16) | ((v ^ v >> 16) & 0xffff)
def cells(n, tag):
    y = np.zeros((n, 4), np.uint32); y[:, :3] = rng.standard_normal((n, 3)).astype(np.float32).view(np.uint32); y[:, 3] = check(y, tag); return y.view(np.uint8).reshape(-1).copy()
S = lambda i: 0x100000000000+i*0x010000000000
want = sys.argv[1:]
def test(n): return not want or n in want
KS = (2, 3, 4)
def rk(ka, steps, k): b = ka+struct.pack(f'<{len(steps)+1}I', *steps, k); return b+bytes(-len(b) % 8)
def moved(ka, words, steps, m):
    q = bytearray(ka)
    for w, s in zip(words, steps): struct.pack_into('<Q', q, 8*w, struct.unpack_from('<Q', q, 8*w)[0]+s*m)
    return bytes(q)
def pair(name, mem, onemod, one, manymod, many, ka, words, steps, g, block, wr, screen=False):
    for k in KS:
        compare(name, mem, [(onemod, one, moved(ka, words, steps, m), g, 1, block) for m in range(k)],
                (manymod, many.replace('#', str(k)), rk(ka, steps, k), g if screen else k, 1 if screen else g, block), [(v+m*s, n) for v, s, n in wr for m in range(k)])
def hc(partial, mixes, tag=7, peer=True):
    ex = struct.pack('<7Q2I', 0, S(1), S(2), 0, S(3), S(3)+0x100000, S(4), 0, tag) if peer else struct.pack('<7Q2I', *[0]*6, S(4), 0, tag)
    return ex+struct.pack('<9Q4I', S(5) if partial else 0, S(6), S(7), S(8), S(9), S(10), S(11), S(12), S(13), 1, mixes, 0, 0)
def hcmem():
    box = z(0x200000)
    for p in (0, 0x100000):
        for m in range(4): box[p+m*C*16:p+(m+1)*C*16] = cells(C, 7)
    return [(S(1), z(0x20000)), (S(2), z(0x20000)), (S(3), box), (S(4), z(256)), (S(5), f32(4*D)), (S(6), f32(4*W)), (S(7), f32(D)), (S(8), f32(16, .3)), (S(9), f32(8*W, .02)), (S(10), f32(2)), (S(11), f32(8)), (S(12), f32(D)), (S(13), z(4*D*4))]
HW, HS = [0, 1, 2, 3, 4, 5, 8, 9, 11, 16], lambda ex, pa: [0]+([C*16]*2 if ex else [0]*2)+[0]+([C*16]*2 if ex else [0]*2)+[D*4 if pa else 0, W*4, 16, D*4]
ST, SI, EN, HE = RK+'vj_hy41_rk_step_m.hsaco', RK+'vj_hy41_rk_site_m.hsaco', RK+'vj_hy41_rk_engram_m.hsaco', RK+'vj_hy41_rk_head_m.hsaco'
for n, pa, mix in (('close', 1, 8), ('site_head', 1, 4), ('hc_nopartial', 0, 8)):
    if test(n): pair(n, hcmem(), ONE+'vj_hy41_step.hsaco', 'vj_hy41_hc_site', ST, 'vj_hy41_rk_hc_site', hc(pa, mix), HW, HS(1, pa), 1, 1024, [(S(13), D*4, D*4)])
# with partial and peers (not in today's list, but the kernel must be right) and without
for n, pa in (('site', 1), ('site_nopart', 0)):
    if test(n): pair(n, hcmem()+[(S(14), z(0x4000))], ONE+'site.hsaco', 'vj_hy41_site', SI, 'vj_hy41_rk_site', hc(pa, 8)+struct.pack('<Q2I', S(14), 9, 0), HW+[19], HS(1, pa)+[8*11*16], 8, 128, [(S(13), D*4, D*4)])
enm = lambda: [(S(1), f32(4*1536)), (S(2), f32(1536)), (S(3), z(4*5632*4)), (S(4), f32(4*15360)), (S(5), f32(15360)), (S(6), f32(W)), (S(7), f32(W)), (S(8), f32(D)), (S(9), f32(4*W))]
enk = struct.pack('<9Q', *(S(i) for i in range(1, 10)))
if test('engram_rows'): pair('engram_rows', enm(), ONE+'vj_hy41_step.hsaco', 'vj_hy41_engram_rows', ST, 'vj_hy41_rk_engram_rows', enk, [0, 2, 3, 8], [6144, 22528, 61440, W*4], 6, 256, [(S(3), 22528, 6144)])
if test('engram'): pair('engram', enm(), ONE+'vj_hy41_engram.hsaco', 'vj_hy41_engram_parallel', EN, 'vj_hy41_rk_engram', enk, [0, 2, 3, 8], [6144, 22528, 61440, W*4], 1, 1024, [(S(9), W*4, W*4)])
if test('act'): pair('act', [(S(1), f32(4*4608)), (S(2), f32(4*4608)), (S(3), z(4*22528))], ONE+'vj_hy41_step.hsaco', 'vj_hy41_act', ST, 'vj_hy41_rk_act', struct.pack('<3Q2I', S(1), S(2), S(3), 4608, 0), [0, 1, 2], [18432, 18432, 22528], 18, 256, [(S(3), 22528, 18432)])
if test('begin'): pair('begin', [(S(1), f32(4*D)), (S(2), z(4*W*4))], ONE+'vj_hy41_step.hsaco', 'vj_hy41_begin', ST, 'vj_hy41_rk_begin', struct.pack('<2Q', S(1), S(2)), [0, 1], [D*4, W*4], 12, 1024, [(S(2), W*4, W*4)])
NV = 40320
def Q8ONE(w, x, y, rows, cols): return struct.pack('<4Q4I', w, x, y, 0, rows, cols, 0, 0)      # kQ8sStore = 0
def Q8ROWS(w, x, y, xs, ys, g, recs, wv): return struct.pack('<9Q8I6I', w, 0, 0, 0, y, 0, 0, 0, x, *[g]*4, ys, 0, 0, 0, 1, recs, recs//wv, recs % wv, xs, 0)
if test('argmax'):
    lg = np.round(f32(4*NV).view(np.float32)*20)/20; lg[NV:2*NV] = -np.inf; lg[NV+777] = 1.5     # ties, and a row with one survivor
    pair('argmax', [(S(1), lg.view(np.uint8).copy()), (S(2), z(64))], ONE+'vj_hy41_step.hsaco', 'vj_hy41_argmax', ST, 'vj_hy41_rk_argmax', struct.pack('<2Q2I', S(1), S(2), NV, 0), [0, 1], [NV*4, 16], 1, 1024, [(S(2), 16, 8)])
if test('copy'): pair('copy', [(S(1), f32(4*3328)), (S(2), z(4*13312))], ONE+'vj_hy41_step.hsaco', 'vj_hy41_copy', ST, 'vj_hy41_rk_copy', struct.pack('<3Q', S(2), S(1), 3300), [0, 1], [13312, 13312], 13, 256, [(S(2), 13312, 13200)])
if test('q8s'):
    for n, one, blk, many, tiles, recs, xs, ys in (('dense gate', 'l4', 256, 'q8s4', 72, 48, D, 4608), ('dense down', 'l8', 512, 'q8s8', 48, 72, 5632, D), ('engram kv', 'l8', 512, 'q8s8', 240, 24, 5632, 15360)):
        w = rng.integers(0, 256, tiles*recs*4352, dtype=np.uint8); r = w.reshape(-1, 4352); r[:, :256] = (rng.random((tiles*recs, 128))*.01+1e-3).astype(np.float16).view(np.uint8)
        mem = [(S(1), w), (S(2), f32(4*xs)), (S(3), z(4*ys*4))]
        for k in KS:
            ones = [(ONE+'vj_hy41_q8s_attn.hsaco', 'vj_hy41_q8s_one_'+one, Q8ONE(S(1), S(2)+m*xs*4, S(3)+m*ys*4, tiles*64, recs*64), tiles, 1, blk) for m in range(k)]
            compare(n, mem, ones, (RW+f'rows_k{k}.hsaco', f'vj_hy41_rows_{many}_k{k}', Q8ROWS(S(1), S(2), S(3), xs, ys, tiles, recs, blk//64), tiles, 1, blk), [(S(3)+m*ys*4, tiles*256) for m in range(k)])
if test('screen') or test('pick'):
    T = 630; tile = 48*4096+512; q = rng.integers(0, 256, T*tile, dtype=np.uint8); r = q.reshape(T, tile); r[:, -512:-256] = (rng.random((T, 64))*1e-3+1e-4).astype(np.float32).view(np.uint8).reshape(T, 256); e = (rng.random((T, 64))*1e-2).astype(np.float32); e[-1, 40:] = -np.inf; r[:, -256:] = e.view(np.uint8).reshape(T, 256)
    rows = T*64-24; x = f32(4*D); x[D*4:D*8] = 0          # row 1: |x| = 0, the bound is infinite and every row stays
    head = lambda: struct.pack('<5Q6I', S(1), S(2), S(3), S(4), S(5), rows, 0, 1, 0x48533132, T, 0)
    if test('screen'): pair('screen', [(S(1), q), (S(3), x), (S(4), z(4*T*256)), (S(5), z(4*2560))], ONE+'screen8.hsaco', 'vj_hy41_head_screen8', HE, 'vj_hy41_rk_screen_k#', head(), [2, 3, 4], [D*4, T*256, 2560], T, 512, [(S(4), T*256, T*256), (S(5), 2560, T*4)], True)
    if test('pick'):
        hi = f32(4*T*64); lo = np.full(4*640, -9, np.float32); 
        for m, top in enumerate((3.5, 3.0, 4.0, 2.5)): lo[m*640+17*m+5] = top                # own threshold per row
        pair('pick', [(S(2), bf16(rows*D)), (S(3), f32(4*D)), (S(4), hi), (S(5), lo.view(np.uint8).copy())], ONE+'head_pick.hsaco', 'vj_hy41_head_pick', HE, 'vj_hy41_rk_pick', head(), [2, 3, 4], [D*4, T*256, 2560], T, 64, [(S(4), T*256, T*256)])
print('PASS' if not bad else 'FAIL')
