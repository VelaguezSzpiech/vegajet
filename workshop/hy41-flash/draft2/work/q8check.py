import sys, json, struct, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, '/srv/dev/projects/hy41-flash/draft2/src/tools'); import hy41_dfly_q8 as Z
def op(p): f = open(p, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); h.pop('__metadata__', 0); return h, np.memmap(p, np.uint8, 'r', 8 + n)
def quant(m):  # copied from dfly_eval.py, q=q8
    F = np.float32; b = m.reshape(-1, 32); s = np.abs(b).max(1)/F(127.); s = s.astype(np.float16).astype(F); inv = np.where(s == 0, 0, 1/np.where(s == 0, 1, s))
    return (np.clip(np.round(b*inv[:, None]), -127., 127.)*s[:, None]).astype(F).reshape(m.shape)
(a, A), (b, B) = op(sys.argv[1]), op(sys.argv[2]); bad = same = q = 0; worst = 0.
assert a.keys() == b.keys()
for k in a:
    x, y = A[slice(*a[k]['data_offsets'])], B[slice(*b[k]['data_offsets'])]
    if b[k]['dtype'] == 'BF16': same += 1; bad += not np.array_equal(x, y); continue
    r, c = a[k]['shape']; q += 1; e2 = w2 = 0.
    for v in range(0, r, 1024):
        w = min(1024, r-v); m = Z.bf16(np.frombuffer(x[v*c*2:(v+w)*c*2].tobytes(), np.uint16)).reshape(w, c); l = c//32*34; u = Z.unpack(y[v*l:(v+w)*l], w, c)
        bad += not np.array_equal(u, quant(m)); e2 += float(((u-m)**2).sum(dtype=np.float64)); w2 += float((m**2).sum(dtype=np.float64))
    worst = max(worst, (e2/w2)**.5)
print(f'{q} matrices decoded equal to the evaluated weights, {same} tensors copied, {bad} bad, worst relL2 against BF16 {worst:.2e}'); print('FAIL' if bad else 'PASS')
