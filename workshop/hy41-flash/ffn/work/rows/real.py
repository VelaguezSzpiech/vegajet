#!/usr/bin/env python3
"""real.py LAYER OUT.bin   Card 0's share of the five products of a layer (real weights, GGUF rows) and four recorded inputs (en, de, code, tool; exact reference).
File: u32 'ROWS', layer, heads, n; n x (char name[16], u64 bytes); data in the same order."""
import sys, struct, numpy as np
R = '/srv/dev/projects/hy41-flash'; sys.dont_write_bytecode = True
sys.path[:0] = [R + '/ref/src/tools', R + '/math/work']
import gg, hy41_golden
l = int(sys.argv[1]); sp = l == 0 or l % 4 == 1; nh = 11 if sp else 22; nv = nh * 256
T = lambda n: gg.T[f'blk.{l}.{n}.weight']
def rows(n, cols, r0, nr, c0=0, nc=None):          # Q8_0 rows r0.., columns c0.. (multiples of 32)
    shape, fmt, off, size = T(n); assert fmt == 'Q8_0', (n, fmt); st = cols // 32 * 34; nc = nc or cols
    a = np.frombuffer(gg.read(off + r0 * st, nr * st), np.uint8).reshape(nr, st)
    return a[:, c0 // 32 * 34:(c0 + nc) // 32 * 34].tobytes()
G = {c: hy41_golden.read(f'/srv/dev-bulk/builds/hy41/ref/golden/exact/{c}.hyg') for c in ('en', 'de', 'code', 'tool')}
P = []                                             # four different texts, positions as different as they have been recorded
for i, (c, g) in enumerate(G.items()): q = sorted(p for n, a, p in g if n == 'attn_norm' and a == l); P.append((c, q[i % len(q)])); print(c, 'recorded', q)
def rec(n, take=slice(None)): return np.concatenate([np.asarray(G[c][n, l, p], np.float32).ravel()[take] for c, p in P]).tobytes()
sh = T('ffn_gate_inp'); rt = np.frombuffer(gg.read(sh[2], sh[3]), np.uint32); print('router', sh[:2], 'exactly BF16:', bool(np.all(rt & 0xffff == 0)))
gt, up = (rows(n, 3072, 0, 512) for n in ('ffn_gate_shexp', 'ffn_up_shexp')); st = 3072 // 32 * 34
D = {'out': rows('attn_output', T('attn_output')[3] // 3072 // 34 * 32, 0, 3072, 0, nv), 'gate': rows('attn_gate', 3072, 0, nv), 'qa': rows('attn_q_a', 3072, 0, 1024), 'kva': rows('attn_kv_a_mqa', 3072, 0, 576),
     'shared': b''.join(gt[i*st:i*st+st] + up[i*st:i*st+st] for i in range(512)), 'down': rows('ffn_routed_down', 3072, 0, 1536), 'router': (rt >> 16).astype(np.uint16).tobytes(),
     'ffn_up': rows('ffn_routed_up', 1536, 0, 3072), 'shexp_down': rows('ffn_down_shexp', 1536, 0, 3072, 0, 512)}
if sp: D['ik'] = rows('indexer.attn_k', 3072, 0, 128)
D.update(x_attn=rec('attn_norm'), x_out=rec('attn_gated', slice(0, nv)), x_ffn=rec('ffn_norm'), x_z=rec('ffn_moe_out'), x_act=rec('ffn_swiglu', slice(0, 512)))
print('positions', P, {k: len(v) for k, v in D.items()})
with open(sys.argv[2], 'wb') as f:
    f.write(struct.pack('<4sIII', b'ROWS', l, nh, len(D)))
    for k, v in D.items(): f.write(struct.pack('<16sQ', k.encode(), len(v)))
    for v in D.values(): f.write(v)
