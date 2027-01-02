#!/usr/bin/env python3
"""dump.py TEXT DUMPDIR OUT.npz PART(0|1)   Candidate tree of DFly2.1 (weights as form 8 on the cards) at every greedy anchor of a recorded target text.
Per anchor and slot t = 1..7 and parent P: the four best tokens, their log probabilities, the confidence. Parent 0 = main chain (best token before).
P = 1 + 3(d-1) + (j-1): d = 1..3 slots ago the j-th alternative (j = 1..3: second to fourth choice) of the main chain was taken, best tokens since."""
import os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np
sys.dont_write_bytecode = True; name, d, out = sys.argv[1:4]; part = int(sys.argv[4])
import json, struct, mmap
sys.path.insert(0, '/srv/dev/projects/hy41-flash/draft/src/tools')
import hy41_dfly_ref as R
f = open('/srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors', 'rb'); n8 = struct.unpack('<Q', f.read(8))[0]; hj = json.loads(f.read(n8)); hj.pop('__metadata__', None)
m8 = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); PRE = 'model.dfly_layers.'; q8 = {k[len(PRE):]: v for k, v in hj.items() if v['dtype'] == 'U8'}; old = R.Draft.__getitem__
def get(self, k):                                       # k_b and v_b stay BF16, as in card_plan(card, true)
    if k not in q8 or 'kv_b_proj' in k: return old(self, k)
    r, c = q8[k]['shape']; a = np.frombuffer(m8, np.uint8, r*c, 8+n8+q8[k]['data_offsets'][0]).reshape(-1, 34)
    s = a[:, :2].copy().view('<f2').astype(np.float32); return (a[:, 2:].view(np.int8).astype(np.float32)*s).reshape(r, c//34*32)
R.Draft.__getitem__ = get
F, S, D, H = np.float32, R.ROWS, R.D, R.H; w = R.Draft(); tgt = R.Target(); t0 = time.time()
tok, head, kv, am = (np.load(f'{d}/{x}.npy', mmap_mode='r') for x in ('tokens', 'head', 'kv_rows', 'argmax')); n = len(head)
A = [a for a in range(1, n-S+1) if np.all(am[a-1:a+S] >= 0) and all(tok[a+m] == am[a+m-1] for m in range(S))]; A = A[:len(A)//2] if part == 0 else A[len(A)//2:]
K = len(A); bonus = [int(am[a-1]) for a in A]; truth = np.array([[am[a+m] for m in range(S)] for a in A])
mask = tgt.embed(R.MASK); e = np.stack([np.stack([tgt.embed(b)]+[mask]*(S-1)) for b in bonus])
x = np.stack([np.concatenate([R.rms(e[k, 0])*w['mtp_fusion.enorm.weight'], R.rms(np.array(head[a-1]))*w['mtp_fusion.hnorm.weight']]) for k, a in enumerate(A)]) @ w['mtp_fusion.eh_proj.weight'].T
for m, g in enumerate(('gate', 'gate1', 'gate2')): e[:, m] += w['mtp_fusion.'+g]*x
x = e.reshape(-1, D); del e
pos = np.concatenate([a+np.arange(S) for a in A]); r = np.zeros_like(x); tri = np.tril(np.ones((S, S), bool))
for i in range(R.LAYERS):
    p = f'{i}.self_attn.'; x = x+r; r = x.copy(); z = R.rms(x)*w[f'{i}.input_layernorm.weight']
    q = ((R.rms(z @ w[p+'q_a_proj.weight'].T)*w[p+'q_a_layernorm.weight']) @ w[p+'q_b_proj.weight'].T).reshape(-1, H, 256)
    q[:, :, 192:] = R.rope(q[:, :, 192:].transpose(1, 0, 2), pos).transpose(1, 0, 2)
    own = z @ w[p+'kv_a_proj_with_mqa.weight'].T; own = np.concatenate([R.rms(own[:, :512])*w[p+'kv_a_layernorm.weight'], R.rope(own[:, 512:], pos)], 1).astype(np.float16).astype(F)
    kvb = w[p+'kv_b_proj.weight'].reshape(H, 448, 512); sink = w[p+'learnable_sink_param']; o = np.empty((K*S, 8192), F)
    for k, a in enumerate(A):
        s = slice(k*S, k*S+S); rows = np.concatenate([np.array(kv[i, :a]).astype(np.float16).astype(F), own[s]]); mk = np.ones((S, a+S), bool); mk[:, a:] = tri
        o[s] = R.attend(q[s], rows, mk, kvb, sink).reshape(S, 8192)
    del q, own, kvb
    o *= F(1)/(F(1)+np.exp(-(z @ w[p+'linear_gate.weight'].T))); y = R.rms(o @ w[p+'o_proj.weight'].T)*w[p+'post_proj_norm.weight']; del o
    x = y+r; r = x.copy(); z = R.rms(x)*w[f'{i}.post_attention_layernorm.weight']; p = f'{i}.mlp.'
    act = R.silu(z @ w[p+'gate_proj.weight'].T); act *= z @ w[p+'up_proj.weight'].T; x = act @ w[p+'down_proj.weight'].T; del act, z
    print(f'layer {i} {time.time()-t0:.0f} s', flush=True)
hs = (R.rms(x+r)*w['final_norm.weight']).reshape(K, S, D); del x, r
c = 'logit_correction.'; hn, en, sc = w[c+'hidden_norm.weight'], w[c+'embed_norm.weight'], w[c+'slot_scale']; cw, cb = w['confidence_head.proj.weight'][0], w['confidence_head.proj.bias'][0]
gate, up, down, op = w[c+'gate_proj.weight'], w[c+'up_proj.weight'], w[c+'down_proj.weight'], w[c+'out_proj.weight']
ids = np.full((K, S, 10, 4), -1, np.int32); lp = np.full((K, S, 10, 4), -np.inf, F); conf = np.zeros((K, S, 10), F); B = np.empty((K, tgt.vocab), F)
emb = {}
def E(t):
    if t not in emb: emb[t] = (R.rms(tgt.embed(t))*en).astype(F)
    return emb[t]
for t in range(S):
    for v in range(0, tgt.vocab, 8192): ve = min(v+8192, tgt.vocab); B[:, v:ve] = hs[:, t] @ tgt.output(v, ve).T
    Q = []
    for k in range(K):
        Q.append((k, 0, bonus[k] if t == 0 else ids[k, t-1, 0, 0]))
        for dd in range(1, min(3, t)+1):
            for j in range(1, 4): Q.append((k, 1+3*(dd-1)+j-1, ids[k, t-1, 0, j] if dd == 1 else ids[k, t-1, 1+3*(dd-2)+j-1, 0]))
    hq = R.rms(hs[:, t])*hn
    for b in range(0, len(Q), 16):
        q = Q[b:b+16]; ks = np.array([x[0] for x in q]); ps = np.array([x[1] for x in q]); u = np.stack([np.concatenate([hq[k], E(int(tk))]) for k, _, tk in q])
        low = ((R.silu(u @ gate.T)*(u @ up.T)) @ down.T)*sc[t]; g = low @ op.T; g += B[ks]
        top = np.argpartition(-g, 4, 1)[:, :4]; val = np.take_along_axis(g, top, 1); o = np.argsort(-val, 1, kind='stable'); top = np.take_along_axis(top, o, 1); val = np.take_along_axis(val, o, 1)
        mx = g.max(1, keepdims=True); g -= mx; np.exp(g, out=g); lz = np.log(g.sum(1, keepdims=True))+mx
        ids[ks, t, ps] = top; lp[ks, t, ps] = val-lz; conf[ks, t, ps] = 1/(1+np.exp(-(np.concatenate([hs[ks, t], low], 1) @ cw+cb)))
    print(f'slot {t+1} {len(Q)} parents {time.time()-t0:.0f} s', flush=True)
np.savez(out, anchors=A, bonus=bonus, truth=truth, ids=ids, lp=lp, conf=conf)
ok = np.cumprod(ids[:, :, 0, 0] == truth, 1); print(name, K, 'anchors; accepted of 3 mean %.3f, of 7 %.3f' % (ok[:, :3].sum(1).mean(), ok.sum(1).mean()))
import resource; print('peak MiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
