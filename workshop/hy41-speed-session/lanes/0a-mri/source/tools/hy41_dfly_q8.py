#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_dfly_q8.py IN.safetensors OUT.safetensors
Draft model DFly2.1 of Hy4.1 Flash: BF16 -> Q8_0 for its own product matrices. Everything else is copied byte by byte.
Q8_0 as in ggml: 32 columns = FP16 scale (little endian) + 32 int8, 34 bytes; stored as U8 [rows, cols / 32 * 34].
Kept BF16: norms, gates, sinks, slot_scale, confidence head, logit_correction.out_proj (as in the evaluation dfly_eval.py q=q8)."""
import json, struct, sys, numpy as np
KEEP = ('confidence_head.proj.weight', 'logit_correction.out_proj.weight')
def bf16(raw): return (np.asarray(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
def pack(m):
    b = m.reshape(-1, 32); s = (np.abs(b).max(1) / np.float32(127)).astype(np.float16); f = s.astype(np.float32)
    inv = np.where(f == 0, 0, 1 / np.where(f == 0, 1, f)); q = np.clip(np.round(b * inv[:, None]), -127, 127).astype(np.int8)
    out = np.empty((len(b), 34), np.uint8); out[:, :2] = s.view(np.uint8).reshape(-1, 2); out[:, 2:] = q.view(np.uint8); return out
def unpack(u, rows, cols):
    u = np.ascontiguousarray(u).reshape(-1, 34); s = u[:, :2].copy().view(np.float16).astype(np.float32)
    return (u[:, 2:].view(np.int8) * s).astype(np.float32).reshape(rows, cols)
def main(src, dst):
    f = open(src, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n; meta = h.pop('__metadata__', {}); new, at = {}, 0
    names = sorted(h, key=lambda k: h[k]['data_offsets'][0])
    def q(k): t = h[k]; return t['dtype'] == 'BF16' and len(t['shape']) == 2 and t['shape'][1] % 32 == 0 and not k.endswith(KEEP)
    for k in names:
        t = h[k]; size = t['data_offsets'][1] - t['data_offsets'][0]; e = dict(dtype=t['dtype'], shape=t['shape'])
        if q(k): r, c = t['shape']; size = r * (c // 32) * 34; e = dict(dtype='U8', shape=[r, c // 32 * 34])
        e['data_offsets'] = [at, at + size]; at += size; new[k] = e
    head = json.dumps({'__metadata__': {**meta, 'quant': 'Q8_0 (FP16 scale + 32 int8) for every U8 matrix, rest BF16'}, **new}, separators=(',', ':')).encode(); head += b' ' * (-len(head) % 8)
    src_m = np.memmap(src, np.uint8, 'r', base)
    with open(dst, 'xb') as g:
        g.write(struct.pack('<Q', len(head))); g.write(head)
        for k in names:
            a, b = h[k]['data_offsets']
            if not q(k): g.write(src_m[a:b].tobytes()); continue
            r, c = h[k]['shape']
            for v in range(0, r, 1024): w = min(1024, r - v); g.write(pack(bf16(np.frombuffer(src_m[a + v*c*2:a + (v+w)*c*2].tobytes(), np.uint16)).reshape(w, c)).tobytes())
    print(sum(q(k) for k in names), 'matrices Q8_0 of', len(names), 'tensors;', src_m.size, '->', at, 'bytes')
if __name__ == '__main__': main(*sys.argv[1:3])
