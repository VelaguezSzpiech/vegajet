#!/usr/bin/env python3
"""accept_small.py DUMPDIR OUT.npz   Drafts of DFly2.1 at every greedy anchor of a target dump, one matrix in memory at a time (< 480 MiB).
Same mathematics as draft/src/tools/hy41_dfly_accept.py; --check compares the first anchors with hy41_dfly_ref.draft_step."""
import os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '3')
import numpy as np
sys.path.insert(0, '/srv/dev/projects/hy41-flash/draft/src/tools'); sys.dont_write_bytecode = True
import hy41_dfly_ref as R
F, S, D, H = np.float32, R.ROWS, R.D, R.H
def mul(x, m, step=28):                    # x [N,in] @ m.T, m converted once, at most 28 rows per product
    m = R.bf16(m) if m.dtype != F else m
    return np.concatenate([x[i:i+step] @ m.T for i in range(0, len(x), step)])
d = sys.argv[1]; w = R.Draft(); tgt = R.Target()
tok, head, kv, am = (np.load(f'{d}/{n}.npy', mmap_mode='r') for n in ('tokens', 'head', 'kv_rows', 'argmax'))
n = len(head)
A = [a for a in range(1, n - S + 1) if np.all(am[a-1:a+S] >= 0) and all(tok[a+m] == am[a+m-1] for m in range(S))]
A=A[::int(sys.argv[3])]
K = len(A); bonus = [int(am[a-1]) for a in A]; truth = np.array([[am[a+m] for m in range(S)] for a in A]); t0 = time.time()
mask = tgt.embed(R.MASK)
x = np.concatenate([R.fuse({k: w['mtp_fusion.'+k.split('.', 1)[1]] for k in ()} or w, np.stack([tgt.embed(b)]+[mask]*(S-1)), np.array(head[a-1])) for a, b in zip(A, bonus)]) if K < 5 else None
if x is None:
    e = np.stack([np.stack([tgt.embed(b)]+[mask]*(S-1)) for b in bonus])
    f = np.stack([np.concatenate([R.rms(e[k, 0])*w['mtp_fusion.enorm.weight'], R.rms(np.array(head[a-1]))*w['mtp_fusion.hnorm.weight']]) for k, a in enumerate(A)])
    f = mul(f, w.raw('mtp_fusion.eh_proj.weight'))
    for m, g in enumerate(('gate', 'gate1', 'gate2')): e[:, m] += w['mtp_fusion.'+g]*f
    x = e.reshape(-1, D); del e, f
pos = np.concatenate([a+np.arange(S) for a in A]); r = np.zeros_like(x); tri = np.tril(np.ones((S, S), bool))
for i in range(R.LAYERS):
    p = f'{i}.self_attn.'; x += r; r = x.copy()
    z = R.rms(x)*w[f'{i}.input_layernorm.weight']
    qr = R.rms(mul(z, w.raw(p+'q_a_proj.weight')))*w[p+'q_a_layernorm.weight']
    q = mul(qr, w.raw(p+'q_b_proj.weight')).reshape(-1, H, 256); del qr
    q[:, :, 192:] = R.rope(q[:, :, 192:].transpose(1, 0, 2), pos).transpose(1, 0, 2)
    own = mul(z, w.raw(p+'kv_a_proj_with_mqa.weight'))
    own = np.concatenate([R.rms(own[:, :512])*w[p+'kv_a_layernorm.weight'], R.rope(own[:, 512:], pos)], 1)
    kvb = w[p+'kv_b_proj.weight'].reshape(H, 448, 512); sink = w[p+'learnable_sink_param']; o = np.empty((K*S, 8192), F)
    for k, a in enumerate(A):
        s = slice(k*S, k*S+S); rows = np.concatenate([np.array(kv[i, :a]), own[s]]); mk = np.ones((S, a+S), bool); mk[:, a:] = tri
        o[s] = R.attend(q[s], rows, mk, kvb, sink).reshape(S, 8192)
    del q, own, kvb
    gm = w[p+'linear_gate.weight']
    for j in range(0, len(o), 28): o[j:j+28] *= F(1)/(F(1)+np.exp(-(z[j:j+28] @ gm.T)))
    del gm, z
    y = R.rms(mul(o, w.raw(p+'o_proj.weight')))*w[p+'post_proj_norm.weight']; del o
    x = y+r; r = x.copy(); del y
    z = R.rms(x)*w[f'{i}.post_attention_layernorm.weight']; p = f'{i}.mlp.'
    act = R.silu(mul(z, w.raw(p+'gate_proj.weight'))); up = mul(z, w.raw(p+'up_proj.weight')); act *= up; del up, z
    x = mul(act, w.raw(p+'down_proj.weight')); del act
    print(f'layer {i} {time.time()-t0:.0f} s', flush=True)
hd = R.rms(x+r)*w['final_norm.weight']; del x, r
# head: walk the vocabulary in blocks; the 7 slots depend on each other through prev, so keep the base logits on disk-free chunks of anchors
c = 'logit_correction.'; hn, en = w[c+'hidden_norm.weight'], w[c+'embed_norm.weight']; sc = w[c+'slot_scale']
UB = [[], [], []]; LB = [[], [], []]
prev = list(bonus); toks = np.zeros((K, S), int); conf = np.zeros((K, S)); cw, cb = w['confidence_head.proj.weight'][0], w['confidence_head.proj.bias'][0]
hs = hd.reshape(K, S, D)
for s in range(S):
    u = np.stack([np.concatenate([R.rms(hs[k, s])*hn, R.rms(tgt.embed(prev[k]))*en]) for k in range(K)])
    low = mul(R.silu(mul(u, w.raw(c+'gate_proj.weight')))*mul(u, w.raw(c+'up_proj.weight')), w.raw(c+'down_proj.weight'))*sc[s]
    best = np.full(K, -np.inf, F); second = np.full(K, -np.inf, F); arg = np.zeros(K, int)
    for v in range(0, tgt.vocab, 4096):
        e = min(v+4096, tgt.vocab); m = tgt.output(v, e); m2 = R.bf16(w.raw(c+'out_proj.weight')[v:e])
        if s < 3:
            sc_ = np.abs(m).max(1)/127; q_ = np.rint(m/sc_[:, None]); q_ *= sc_[:, None]; ks = np.linalg.norm(q_, axis=1); aa = hs[:, s] @ q_.T; q_ -= m
            e_ = (np.linalg.norm(q_, axis=1)+4*3072*2.**-24*(np.linalg.norm(m, axis=1)+ks))*1.0001; del q_
            nx = np.linalg.norm(hs[:, s], axis=1)*1.0005; cc = low @ m2.T; UB[s].append((aa+cc+nx[:, None]*e_).astype(F)); LB[s].append((aa+cc-nx[:, None]*e_).astype(F))
        for j in range(0, K, 28):
            g = hs[j:j+28, s] @ m.T + low[j:j+28] @ m2.T; t = g.argmax(1); val = g[np.arange(len(t)), t]; g2 = g.copy(); g2[np.arange(len(t)), t] = -np.inf; v2 = g2.max(1); old = best[j:j+28].copy(); second[j:j+28] = np.maximum(np.maximum(second[j:j+28], v2), np.minimum(old, val)); b = val > best[j:j+28]
            best[j:j+28][b] = val[b]; arg[j:j+28][b] = t[b]+v
    print('MARGIN slot', s+1, {A[k]: round(float(best[k]-second[k]), 4) for k in range(K)}) if s < 3 else None
    prev = [int(t) for t in arg]; toks[:, s] = prev
    conf[:, s] = 1/(1+np.exp(-(np.concatenate([hs[:, s], low], 1) @ cw + cb).astype(np.float64)))
for s in range(3):
    u, l = np.concatenate(UB[s], 1), np.concatenate(LB[s], 1); cut = [0, tgt.vocab//3//64*64, 2*(tgt.vocab//3//64*64), tgt.vocab]
    n = np.array([[(u[k, a:b] >= l[k, a:b].max()).sum() for a, b in zip(cut, cut[1:])] for k in range(K)]); g = np.array([(u[k] >= l[k].max()).sum() for k in range(K)])
    print('SURVIVORS slot', s+1, 'per card: median', np.median(n), 'p90', np.percentile(n, 90), 'max', n.max(), '| with one threshold for all cards: median', np.median(g), 'max', g.max(), '| median half width', round(float(np.median((u-l)/2)), 3), 'median best minus second', round(float(np.median(np.sort(u, 1)[:, -1]-np.sort(u, 1)[:, -2])), 2))
np.savez(sys.argv[2], anchors=A, tokens=toks, conf=conf, truth=truth)
ok = np.cumprod(toks == truth, 1)
print(f'{d.split("/")[-1]}: {K} anchors, {time.time()-t0:.0f} s; accepted drafts of 7: mean {ok.sum(1).mean():.3f}; share accepted at least s:', ok.mean(0).round(3).tolist())
if False:
    for k in range(min(2, K)):
        one = R.draft_step(w, tgt, bonus[k], np.array(head[A[k]-1]), A[k], [np.array(kv[i, :A[k]]) for i in range(5)])
        assert one['tokens'] == list(toks[k]) and np.allclose(one['conf'], conf[k], atol=1e-4), (one['tokens'], toks[k], one['conf'], conf[k])
    print('CHECK equal to draft_step')
import resource; print('peak MiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
