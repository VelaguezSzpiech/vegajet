#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""vj_hy41_split_first2_rows (OLD module) and one-pass forms of it (vj_hy41_split_first2_walk*) on the simulated card 0; launches from rows_ka.
hy41_first_sim.py time K MODULE..       time of k rows
hy41_first_sim.py sens K MODULE         one hardware part made faster at a time
hy41_first_sim.py bits OLD NEW..        k = 1..4, real weights of layers 1, 14, 41, and made-up ones with -0, denormals, inf and NaN: every byte of memory equal, only a NaN may be another NaN"""
import json, os, struct, subprocess, sys
sys.path.insert(0, '/srv/dev/projects/irongate/sim'); os.environ.setdefault('SIM_NOPAUSE', '1')
import numpy as np, card, isa
B = '/srv/dev-bulk/builds/hy41/plain2/rows'; rng = np.random.default_rng(1)
L = [l.split() for l in subprocess.run([B+'/rows_ka', B+'/box.bin'], capture_output=True, text=True, timeout=10).stdout.split('\n') if l]
L = [l for l in L if l[0] == 'first']
f32 = lambda n, s=1.: (rng.standard_normal(n)*s).astype('f4').view('u1').copy()
SEG, SEGB = '<QQQIIIII', 48
def memory(bits):
    q8 = lambda n: rng.integers(0, 256, n, dtype=np.uint8) if bits else np.zeros(n, 'u1')
    bf = lambda n: ((rng.standard_normal(n)*.05).astype('f4').view('u4') >> 16).astype('u2').view('u1').copy()
    s = [(0x100000000000, bf(168*3072)), (0x110000000000, q8(520*3264)), (0x120000000000, q8(1024*3264)), (0x140000000000, f32(0x20000)), (0x150000000000, np.zeros(8 << 20, 'u1')), (0x160000000000, np.zeros(8 << 20, 'u1')), (0x170000000000, np.fromfile(B+'/box.bin', 'u1')), (0x180000000000, f32(512, .1))]
    if bits:                                             # finite scales: half exponent below 31
        for _, w in s[1:3]: v = w.reshape(-1, 3264)[:, 3072:]; v[:, 1::2] &= 0x9f
    return s
def real(layer, share):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hy41_ahead_sim import directory
    m, b, T = directory(); s = memory(False); raw = lambda n, a, k, stride: np.frombuffer(m, 'u1', k*stride, b+T[f'blk.{layer}.{n}.weight'][2]+a*stride)
    def q8(r): r = r.reshape(-1, 96, 34); return np.concatenate([r[:, :, 2:].reshape(len(r), -1), r[:, :, :2].reshape(len(r), -1)], 1)
    a, u, z = ((0, 0, 0), (168, 520, 512), (336, 1016, 1024))[share]
    v = raw('ffn_gate_inp', a, 168, 12288).view('u4').astype('u8'); s[0][1][:] = ((v+0x7fff+(v >> 16 & 1)) >> 16).astype('u2').view('u1')                       # BF16, nearest
    s[1][1][:] = q8(raw('ffn_routed_down', u, 520, 3264)).ravel(); g, w = (q8(raw(n, z, 512, 3264)) for n in ('ffn_gate_shexp', 'ffn_up_shexp')); s[2][1][:] = np.stack([g, w], 1).ravel()
    s[3][1].view('f4')[::97] *= 30; return s
def run(mod, k, mem, par, dry):
    c = isa.Code(mod); name = next(iter(c.kd)); _, g, h = L[k-1]; g = int(g); wg = 192
    h = bytes.fromhex(h)
    if 'walk' in name:                                   # GRID=rows a group of router, of down, groups of shared
        wg = int(os.environ.get('WG', 192)); q0, q1, n2 = map(int, os.environ.get('GRID', '16,16,196').split(',')); f = lambda i, a: struct.pack_into('<I', h, i, a); h = bytearray(h)
        S = [dict(zip(('w', 'x', 'y', 'rows', 'wg_end', 'q', 'rem', 'shape'), struct.unpack_from(SEG, h, i*SEGB))) for i in range(3)]; e = 0
        for i, s in enumerate(S):
            n = n2 if i == 2 else -(-s['rows']//(q0, q1)[i]); e += n; s['wg_end'] = e; s['q'], s['rem'] = divmod(s['rows'], n) if i == 2 else ((q0, q1)[i], 0); struct.pack_into(SEG, h, i*SEGB, *s.values())
        g = e; h = bytes(h)
    return card.launch(c, name, h, (g*wg, 1, 1), (wg, 1, 1), mem, threads=4, par=par, dry=dry)
def line(r): return '%.2f us | L2 %.1f MB, card memory %.1f MB, %d k instructions, %.1f waves a SIMD, local %d' % (r['us'], r['l2_b']/1e6, r['dram_b']/1e6, r['instr']/1e3, r['waves_simd'], r['lds_size'])
P = {'base': {}, 'local memory free': {'lds_gap': 0, 'lat_lds': 4}, 'card memory x10': {'dram': 5600}, 'level 2 x10': {'l2': 12000}, 'level 1 x4': {'l1': 256}, 'loads start faster': {'ta': 1}, 'latency memory low': {'lat_dram': 60, 'lat_l2': 50, 'lat_l1': 40}, 'arithmetic half': {'valu_cost': .5, 'valu_gap': 0}}
if sys.argv[1] == 'time':
    for m in sys.argv[3:]: print(os.path.basename(m), 'k', sys.argv[2], line(run(m, int(sys.argv[2]), memory(False), {}, True)), flush=True)
elif sys.argv[1] == 'sens':
    for n, p in P.items(): print(f'{n:20} %.2f us' % run(sys.argv[3], int(sys.argv[2]), memory(False), p, True)['us'], flush=True)
else:
    print('simulator', open('/srv/dev/projects/irongate/sim/VERSIONS').read().strip().split('\n')[-1][:12], flush=True); bad = 0; base = memory(True)
    kd = isa.Code(sys.argv[2])
    for special in (0, 1, (1, 0), (14, 1), (41, 2)):
        if isinstance(special, tuple): base = real(*special); special = 'real weights, layer %d share %d,' % special
        elif special:
            x = base[3][1].view('f4'); at = rng.integers(0, 4*4096, 40); x[at] = rng.choice(np.array([-0., 1e-40, -1e-40, 3e38, 0.], 'f4'), 40)
            base[2][1][5*3264+3073] = 0x7c; x[3*3072+7] = np.nan; x[1*3072+9] = np.inf
        for k in (1, 2, 3, 4):
            a = [(v, x.copy()) for v, x in base]; t = run(sys.argv[2], k, a, {}, False)['us']; w = sum(int((x != y).sum()) for (_, x), (_, y) in zip(a, base))
            for m in sys.argv[3:]:
                if 'walk2' in m and k != 2 or 'walk4' in m and k < 3: continue
                b = [(v, x.copy()) for v, x in base]; u = run(m, k, b, {}, False)['us']; D = [(hex(v), i, bytes(x[i & ~3:(i & ~3)+4]).hex(), bytes(y[i & ~3:(i & ~3)+4]).hex()) for (v, x), (_, y) in zip(a, b) for i in map(int, np.flatnonzero(x != y))]; d = len(D); nan = sum(int((np.isnan(x[:len(x)//4*4].view('f4')) & np.isnan(y[:len(y)//4*4].view('f4')) & (x[:len(x)//4*4].view('u4') != y[:len(y)//4*4].view('u4'))).sum()) for (_, x), (_, y) in zip(a, b)); D = [e for e in D if not (np.isnan(np.frombuffer(bytes.fromhex(e[2]), 'f4')[0]) and np.isnan(np.frombuffer(bytes.fromhex(e[3]), 'f4')[0]))]; d = len(D); ok = d == 0 and w > 5000; bad += not ok
                print(f'{special} k={k} {os.path.basename(m)}: {w} bytes written, {d} different, {nan} NaN with another payload | {t:.2f} -> {u:.2f} us', 'EQUAL' if ok else 'DIFFERENT', D[:4], flush=True)
    print('FAIL' if bad else 'PASS')
