#!/usr/bin/env python3
"""dfly_eval.py DUMPDIR OUT.npz [S=3] [q=bf16|q8|q4] [skip=1,3] [hist=N] [h=own]
Drafts at every greedy anchor of a target dump, for changed forms of DFly2.1. Drafts never change the text, only how many are accepted.
Exact reference: S=7 q=bf16. S rows are a prefix of 7 (causal block). Saves the head states, the 64 best base logits and the exact chain."""
import os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '3')
import numpy as np
sys.path.insert(0, '/srv/dev/projects/hy41-flash/draft2/src/tools'); sys.dont_write_bytecode = True
import hy41_dfly_ref as R
F, D, H = np.float32, R.D, R.H
o = dict(a.split('=') for a in sys.argv[3:]); S = int(o.get('S', 3)); Q = o.get('q', 'bf16'); SKIP = {int(i) for i in o.get('skip', '').split(',') if i}; HIST = int(o.get('hist', 0))
def quant(m):
    if Q == 'bf16' or m.shape[1] % 32: return m
    b = m.reshape(-1, 32); top = {'q8': 127., 'q4': 7., 'q6': 31.}[Q]
    if Q == 'q4':                                   # sign trick of Q4_0: 16 steps, largest value on -8
        i = np.abs(b).argmax(1); s = b[np.arange(len(b)), i] / F(-8); inv = np.where(s == 0, 0, 1/np.where(s == 0, 1, s))
        return (np.clip(np.round(b*inv[:, None]), -8, 7)*s[:, None]).astype(F).reshape(m.shape)
    s = np.abs(b).max(1)/F(top); s = s.astype(np.float16).astype(F); inv = np.where(s == 0, 0, 1/np.where(s == 0, 1, s))
    return (np.clip(np.round(b*inv[:, None]), -top, top)*s[:, None]).astype(F).reshape(m.shape)
def mul(x, raw):                                     # x [N,in] @ m.T; 1024 matrix rows at a time
    r = np.empty((len(x), len(raw)), F)
    for v in range(0, len(raw), 1024): r[:, v:v+1024] = x @ quant(R.bf16(raw[v:v+1024])).T
    return r
d = sys.argv[1]; w = R.Draft(); tgt = R.Target(); t0 = time.time()
tok, head, kv, am = (np.load(f'{d}/{n}.npy', mmap_mode='r') for n in ('tokens', 'head', 'kv_rows', 'argmax')); n = len(head)
A = [a for a in range(1, n-7+1) if np.all(am[a-1:a+7] >= 0) and all(tok[a+m] == am[a+m-1] for m in range(7) if a+m < n)]
K = len(A); bonus = [int(am[a-1]) for a in A]; truth = np.array([[am[a+m] for m in range(7)] for a in A])
mask = tgt.embed(R.MASK); e = np.stack([np.stack([tgt.embed(b)]+[mask]*(S-1)) for b in bonus])
hh = [np.array(head[a-1]) for a in A]
f = np.stack([np.concatenate([R.rms(e[k, 0])*w['mtp_fusion.enorm.weight'], R.rms(hh[k])*w['mtp_fusion.hnorm.weight']]) for k in range(K)])
f = mul(f, w.raw('mtp_fusion.eh_proj.weight'))
for m, g in enumerate(('gate', 'gate1', 'gate2')[:S]): e[:, m] += w['mtp_fusion.'+g]*f
x = e.reshape(-1, D); del e, f
pos = np.concatenate([a+np.arange(S) for a in A]); r = np.zeros_like(x); tri = np.tril(np.ones((S, S), bool))
for i in range(R.LAYERS):
    if i in SKIP: continue
    p = f'{i}.self_attn.'; x += r; r = x.copy(); z = R.rms(x)*w[f'{i}.input_layernorm.weight']
    qr = R.rms(mul(z, w.raw(p+'q_a_proj.weight')))*w[p+'q_a_layernorm.weight']
    q = mul(qr, w.raw(p+'q_b_proj.weight')).reshape(-1, H, 256); del qr
    q[:, :, 192:] = R.rope(q[:, :, 192:].transpose(1, 0, 2), pos).transpose(1, 0, 2)
    own = mul(z, w.raw(p+'kv_a_proj_with_mqa.weight')); own = np.concatenate([R.rms(own[:, :512])*w[p+'kv_a_layernorm.weight'], R.rope(own[:, 512:], pos)], 1)
    kvb = quant(w[p+'kv_b_proj.weight']).reshape(H, 448, 512); sink = w[p+'learnable_sink_param']; oo = np.empty((K*S, 8192), F)
    for k, a in enumerate(A):
        s = slice(k*S, k*S+S); lo = max(0, a-HIST) if HIST else 0; rows = np.concatenate([np.array(kv[i, lo:a]), own[s]]); mk = np.ones((S, a-lo+S), bool); mk[:, a-lo:] = tri
        oo[s] = R.attend(q[s], rows, mk, kvb, sink).reshape(S, 8192)
    del q, own, kvb
    oo *= F(1)/(F(1)+np.exp(-mul(z, w.raw(p+'linear_gate.weight')))); del z
    y = R.rms(mul(oo, w.raw(p+'o_proj.weight')))*w[p+'post_proj_norm.weight']; del oo
    x = y+r; r = x.copy(); z = R.rms(x)*w[f'{i}.post_attention_layernorm.weight']; p = f'{i}.mlp.'
    act = R.silu(mul(z, w.raw(p+'gate_proj.weight'))); act *= mul(z, w.raw(p+'up_proj.weight')); x = mul(act, w.raw(p+'down_proj.weight')); del act, z
    print(f'layer {i} {time.time()-t0:.0f} s', flush=True)
hd = R.rms(x+r)*w['final_norm.weight']; del x, r
c = 'logit_correction.'; hn, en = w[c+'hidden_norm.weight'], w[c+'embed_norm.weight']; sc = w[c+'slot_scale']
G, U, W = (quant(w[c+k+'_proj.weight']) for k in ('gate', 'up', 'down')); cw, cb = w['confidence_head.proj.weight'][0], w['confidence_head.proj.bias'][0]
T = 64; hs = hd.reshape(K, S, D); prev = list(bonus); toks = np.zeros((K, S), int); conf = np.zeros((K, S)); btop = np.zeros((K, S, T), np.int32); bval = np.full((K, S, T), -np.inf, F)
nh = R.rms(hs)*hn
for s in range(S):
    u = np.concatenate([nh[:, s], np.stack([R.rms(tgt.embed(t))*en for t in prev])], 1); low = ((R.silu(u @ G.T)*(u @ U.T)) @ W.T)*sc[s]
    best = np.full(K, -np.inf, F); arg = np.zeros(K, int)
    for v in range(0, tgt.vocab, 4096):
        E = min(v+4096, tgt.vocab); g = hs[:, s] @ tgt.output(v, E).T
        cv = np.concatenate([bval[:, s], g], 1); ci = np.concatenate([btop[:, s], np.tile(np.arange(v, E, dtype=np.int32), (K, 1))], 1)
        ix = np.argpartition(-cv, T, 1)[:, :T]; bval[:, s] = np.take_along_axis(cv, ix, 1); btop[:, s] = np.take_along_axis(ci, ix, 1); del cv, ci
        g += low @ R.bf16(w.raw(c+'out_proj.weight')[v:E]).T; t = g.argmax(1); val = g[np.arange(K), t]; b = val > best; best[b] = val[b]; arg[b] = t[b]+v
    prev = [int(t) for t in arg]; toks[:, s] = prev; conf[:, s] = 1/(1+np.exp(-(np.concatenate([hs[:, s], low], 1) @ cw + cb).astype(np.float64)))
ix = np.argsort(-bval, 2); np.savez(sys.argv[2], anchors=A, bonus=bonus, tokens=toks, conf=conf, truth=truth, hd=hs, btop=np.take_along_axis(btop, ix, 2), bval=np.take_along_axis(bval, ix, 2), text=np.array(tok), argmax=np.array(am))
ok = np.cumprod(toks == truth[:, :S], 1); print(d.split('/')[-1], sys.argv[3:], K, 'anchors', f'{time.time()-t0:.0f} s; accepted of 3: {ok[:, :3].sum(1).mean():.3f}; share', ok.mean(0).round(3).tolist())
