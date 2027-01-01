#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""test_hy41_site_join.py BINARY GG_READER_DIR [LAYERS]   Feeds the real weights of all 42 + 37 pairs to tests/test_hy41_site_join.cpp."""
import subprocess, sys
import numpy as np
sys.path.insert(0, sys.argv[2]); import gg
layers = range(42) if len(sys.argv) < 4 else [int(x) for x in sys.argv[3].split(',')]
ENGRAM = (1, 11, 21, 31)
def raw(l, n):
    d, fmt, off, size = gg.T[f'blk.{l}.{n}.weight']; return fmt, d, np.frombuffer(bytes(gg.read(off, size)), 'u1')
def f32(l, n): fmt, _, v = raw(l, n); assert fmt == 'F32'; return v.tobytes()
def native(v):                    # rows x blocks x 34 -> int8 of all blocks, then the scales
    r = v.shape[0]; return np.concatenate([v[:, :, 2:].reshape(r, -1), v[:, :, :2].reshape(r, -1)], 1).tobytes()
def q8(l, n): fmt, d, v = raw(l, n); assert fmt == 'Q8_0' and d[1] == 3072; return v.reshape(3072, d[0]//32, 34)
n = 0
for l in layers:
    for kind in ('attn', 'ffn'):
        if kind == 'ffn' and (l == 0 or l == 41 or l+1 in ENGRAM): continue
        if kind == 'attn':
            m = q8(l, 'attn_output'); cut = {64: [22, 21, 21], 32: [11, 11, 10]}[m.shape[1]*32//256]; at = 0; parts = []
            for c in cut: parts.append(m[:, at*8:(at+c)*8]); at += c
            head = [f32(l, 'hc_ffn_'+s) for s in ('fn', 'scale', 'base')]+[f32(l, 'post_attention_norm'), f32(l, 'ffn_norm')]
        else:
            u, d = q8(l, 'ffn_routed_up'), q8(l, 'ffn_down_shexp'); parts = [np.concatenate([u, d[:, 16*c:16*c+16]], 1) for c in range(3)]
            head = [f32(l+1, 'hc_attn_'+s) for s in ('fn', 'scale', 'base')]+[f32(l, 'post_ffw_norm'), f32(l+1, 'attn_norm')]
        r = subprocess.run([sys.argv[1], str(l), kind], input=b''.join(head+[native(p) for p in parts]), capture_output=True)
        print(r.stdout.decode().strip(), flush=True)
        if r.returncode: print('FAILED', r.returncode, r.stderr.decode()[-300:]); sys.exit(1)
        n += 1
print(f'PASS {n} pairs')
