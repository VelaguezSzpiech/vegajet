"""test_values.py: values that earlier versions got wrong, checked against numpy. Needs hipcc for the kernels (built once)."""
import os, struct, subprocess, sys, time
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(H))
os.environ['SIM_NOPAUSE'] = '1'
import card, isa
so = f'{H}/values.hsaco'
if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(H+'/values.hip'):
    subprocess.run(['hipcc', '-O3', '--offload-arch=gfx906', '--cuda-device-only', '--no-gpu-bundle-output', '-o', so, H+'/values.hip'], check=True)
code = isa.Code(so)
rng = np.random.default_rng(1)
A, Bv, O = 0x100000000000, 0x100000100000, 0x100000200000
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print('PASS' if ok else 'FAIL', name)


def go(name, args, groups, block, mem, **k):
    return card.launch(code, name, args, (groups*block, 1, 1), (block, 1, 1), mem, dry=False, threads=3, **k)


a = rng.normal(size=64).astype(np.float32)
b = rng.normal(size=64).astype(np.float32)
ai, bi = a.view(np.uint32), b.view(np.uint32)
S = np.uint32(0x80000000)
o = np.zeros(64*12, np.uint32)
mem = [(A, ai.copy().view(np.uint8)), (Bv, bi.copy().view(np.uint8)), (O, o.view(np.uint8))]
go('flags', struct.pack('<QQQ', A, Bv, O), 1, 64, mem)
o = o.reshape(12, 64)
one = np.arange(64) % 2 == 0
check('v_cndmask_b32 -a, |b|', np.array_equal(o[0], np.where(one, bi & ~S, ai ^ S)))
check('v_cndmask_b32 a, -|b|', np.array_equal(o[1], np.where(one, bi | S, ai)))
h = -np.abs((ai & 0xffff).astype(np.uint16).view(np.float16)).astype(np.float32)
check('v_cvt_f32_f16 -|a|', np.array_equal(np.isnan(h), np.isnan(o[2].view(np.float32))) and np.array_equal(h[~np.isnan(h)], o[2].view(np.float32)[~np.isnan(h)]))
check('v_max_f32 -a, |b|', np.array_equal(o[3].view(np.float32), np.maximum(-a, np.abs(b))))
check('v_fma_mix_f32 -a * |b| + 1 clamp', np.allclose(o[4].view(np.float32), np.clip(-a.astype(np.float64)*np.abs(b)+1, 0, 1), atol=1e-7))
w = ai.astype(np.int64), bi.astype(np.int64)
for k, n, z in ((5, 'sub', w[0]-w[1]), (6, 'subrev', w[1]-w[0]), (7, 'add', w[0]+w[1])):
    check(f'v_{n}_u32 clamp', np.array_equal(o[k], np.clip(z, 0, 2**32-1).astype(np.uint32)))
n = np.arange(64)
shr = np.where(n % 16 > 0, ai[n-1], 7)
check('row_shr:1, lane 0 of a row keeps its value', np.array_equal(o[8], shr))
check('row_shr:1 bound_ctrl, lane 0 of a row becomes 0', np.array_equal(o[9], np.where(n % 16 > 0, ai[n-1], 0)))
check('row_bcast:31 with row_mask 0xc', np.array_equal(o[10], np.where(n > 31, ai[31], 7)))
check('v_add_u32_dpp with both masks', np.array_equal(o[11], np.where((n//16 % 2 == 0) & (n % 4 < 2), ai[n ^ 1]+bi, 7)))

x = rng.integers(0, 2**32, 64, dtype=np.uint32)
x[::4] &= 0x3fffffff
y = rng.integers(0, 2**32, 64, dtype=np.uint32)
x[(x >> 23 & 255) == 255] = 7
y[(y >> 23 & 255) == 255] = 9
i32, f32 = (lambda q: q.view(np.int32)), (lambda q: q.view(np.float32))
with np.errstate(all='ignore'):
    want = [x+y, x-y, y-x, np.where(x >= y, 0, x+1), np.where((x == 0) | (x > y), y, x-1), np.minimum(i32(x), i32(y)).view(np.uint32), np.maximum(i32(x), i32(y)).view(np.uint32), np.minimum(x, y), np.maximum(x, y), x & y, x | y, x ^ y, y,
            np.minimum(f32(x), f32(y)).view(np.uint32), np.maximum(f32(x), f32(y)).view(np.uint32), (f32(x)+f32(y)).view(np.uint32)]
o = np.zeros(64*64, np.uint32)
go('rtn', struct.pack('<QQQ', A, Bv, O), 1, 64, [(A, x.copy().view(np.uint8)), (Bv, y.copy().view(np.uint8)), (O, o.view(np.uint8))])
o = o.reshape(64, 64)
names = 'add sub rsub inc dec min_i max_i min_u max_u and or xor wrxchg min_f max_f add_f'.split()
for k, (n, w) in enumerate(zip(names, want)):
    check(f'ds_{n}_rtn: old value and result', np.array_equal(o[2*k], x) and np.array_equal(o[2*k+1], w))
k = 2*len(names)
odd = np.arange(64) % 2 == 1
check('ds_cmpst_rtn', np.array_equal(o[k], x) and np.array_equal(o[k+1], np.where(odd | (x == 1), y, x)))
check('ds_mskor_rtn', np.array_equal(o[k+2], x) and np.array_equal(o[k+3], x & ~y | (x ^ 5)))
check('ds_add_rtn, all lanes on one word', sorted(o[k+4]) == list(range(100, 164)) and (o[k+5] == 164).all())
check('ds_read_u8_d16_hi', np.array_equal(o[k+6], 0x1234 | (x >> 8 & 255) << 16))
check('ds_write_b16_d16_hi', np.array_equal(o[k+7], x & 0xffff0000 | y >> 16))

for n in (1, 5, 240, 700):
    c, o = np.zeros(1024, np.uint32), np.zeros(128*n, np.uint32)
    t = time.time()
    r = go('meet', struct.pack('<QQI', A, O, n), n, 128, [(A, c.view(np.uint8)), (O, o.view(np.uint8))])
    check(f'{n} groups wait for each other ({time.time()-t:.1f} s, card holds {r["at_once"]*60:.0f})', c[0] == n and np.array_equal(o, np.repeat(np.arange(n)+1, 128)))
c, o = np.zeros(1024, np.uint32), np.zeros(128*1300, np.uint32)
for n, want, why in ((1300, 1300, 'more groups than the card holds'), (3, 4, 'one group too few')):
    c[:] = 0
    try:
        go('meet', struct.pack('<QQI', A, O, want), n, 128, [(A, c.view(np.uint8)), (O, o.view(np.uint8))])
        check('deadlock found: '+why, False)
    except NotImplementedError as e:
        check(f'deadlock found, {why}: {e}', 'deadlock' in str(e))
q = np.arange(66, dtype=np.uint32)+5
for n, fault in (('late_bad', 1), ('late_read', 1), ('late_count', 1), ('late_ok', 0), ('late_twice', 0)):
    o = np.zeros(64, np.uint32)
    try:
        go(n, struct.pack('<QQ', A, O), 1, 64, [(A, q.view(np.uint8)), (O, o.view(np.uint8))])
        check(f'{n}: correct waits, no complaint, right value', not fault and np.array_equal(o, q[:64]))
    except NotImplementedError as e:
        check(f'{n}: {e}', fault and 's_waitcnt missing' in str(e))
d = np.concatenate([[0., -0., np.inf, -np.inf, np.nan, 1., -8., 3e-39, 5e-324, 1e300], rng.normal(size=54)*10.**rng.integers(-30, 30, 54)])
o = np.zeros(512, np.uint32)
with np.errstate(all='ignore'):
    go('parts', struct.pack('<QQ', A, O), 1, 64, [(A, d.view(np.uint8)), (O, o.view(np.uint8))])
    o, fin = o.reshape(64, 8), np.isfinite(d)
    m, e = np.frexp(np.where(fin, d, 0))
    check('v_frexp_*_f64', np.array_equal(o[:, :2].copy().view(np.float64)[:, 0], np.where(fin, m, d), equal_nan=True) and np.array_equal(o[:, 2].view(np.int32), e))
    f = d.astype(np.float32)
    ff = np.isfinite(f) & ((np.abs(f) >= 2.**-126) | (f == 0))      # numbers below 2^-126: depends on the mode, not compared
    m, e = np.frexp(np.where(ff, f, np.float32(0)))
    check('v_frexp_*_f32', np.array_equal(o[ff, 4].copy().view(np.float32), m[ff]) and np.array_equal(o[ff, 3].view(np.int32), e[ff]))
    check('v_cmp_class_f64', np.array_equal(o[:, 5], (d == 0) | (d == np.inf)) and np.array_equal(o[:, 6], np.isnan(d)))
try:
    go('parts', struct.pack('<QQ', A, O), 1, 128, [(A, np.zeros(128).view(np.uint8)), (O, np.zeros(1024, np.uint32).view(np.uint8))])
    check('groups larger than compiled are refused', False)
except ValueError as e:
    check(f'groups larger than compiled are refused: {e}', 'max_flat' in str(e))
print('ALL PASS' if not bad else f'{bad} FAIL')
sys.exit(bad > 0)
