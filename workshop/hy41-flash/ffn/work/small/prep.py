# prep.py OUT   data of hy41_prefill_small_probe: real expert choices of 12 batches of 64 rows (positions 0..383 and 1536..1919, trace trace64a), real weights and norms of the GGUF,
# inputs of the index store computed back from the raw index rows of a kept decoding (text tool): the row whose products with both matrices are nearest to the kept ones
import sys, json, struct, numpy as np
base, T = json.load(open('/srv/dev/projects/hy41-flash/split/work/prefill128/tensors.json')); T = {t[0]: t for t in T}
g = open('/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf', 'rb')
def ten(n):
    _, sh, t, off = T[n]; assert t == 0, n; k = int(np.prod(sh)); g.seek(base+off); return np.frombuffer(g.read(4*k), '<f4')
f = open('/srv/dev-bulk/builds/hy41/prefill/state14/tool-d54160f57cbd16eb/plain', 'rb'); f.seek(256)
def vec(t): n, = struct.unpack('<Q', f.read(8)); return np.frombuffer(f.read(n*np.dtype(t).itemsize), t)
vec('<u4'); vec('<f4'); rows = [vec('<u2') for _ in range(42)]; raw = [vec('<f2') for _ in range(42)]
SP = [l for l in range(42) if len(raw[l])]; print('sparse layers', SP, 'raw rows', len(raw[SP[0]])//256)
P = [0, 64, 128, 192, 256, 320, 1536, 1600, 1664, 1728, 1792, 1856]; ids = np.zeros((12, 41, 1024), '<u4'); seen = 0
for s in open('/srv/dev-bulk/builds/hy41/decode3/engine_trace1/dump-trace64a/trace.txt'):
    if s[0] == 'E': v = np.array(s.split()[1:], np.int64); ids[P.index(v[0]), v[1]-1] = v[2:]; seen += 1
ids = ids[:, :40]; assert seen == 492 and all(len(set(r)) == 16 for r in ids.reshape(-1, 16))      # layer 41 has no experts in a batch whose logits nobody reads
o = open(sys.argv[1], 'wb'); o.write(struct.pack('<8s4I', b'SMALL001', 12, 40, 42, len(SP))); o.write(np.array(P, '<u4').tobytes()+np.array(SP, '<u4').tobytes()+ids.tobytes())
bias = np.concatenate([ten(f'blk.{l}.exp_probs_b.bias') for l in range(1, 41)]); print('bias', bias.min(), bias.max()); o.write(bias.tobytes())
for l in range(42): o.write(ten(f'blk.{l}.attn_q_a_norm.weight').tobytes()+ten(f'blk.{l}.attn_kv_a_norm.weight').tobytes())
for l in SP:
    p = f'blk.{l}.indexer_compressor_'; V, G = ten(p+'value.weight').reshape(128, 128), ten(p+'gate.weight').reshape(128, 128); kn = ten(f'blk.{l}.indexer.k_norm.weight')
    r = raw[l].reshape(-1, 256)[-64:].astype('f8'); M = np.vstack([V, G]).astype('f8'); x, *_ = np.linalg.lstsq(M, r.T, rcond=None); e = np.linalg.norm(M@x-r.T)/np.linalg.norm(r); ik = (x/kn.astype('f8')[:, None]).T.astype('<f4')
    print('layer', l, 'raw rows', len(r), 'given back with error %.1e' % e, 'mean square of the input', '%.3f' % (ik**2).mean()); assert ik.shape == (64, 128) and np.isfinite(ik).all()
    o.write(kn.tobytes()+V.tobytes()+G.tobytes()+ten(p+'ape.weight').tobytes()+ten(p+'norm.weight').tobytes()+ik.tobytes())
o.close()
