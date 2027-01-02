#!/usr/bin/env python3
"""screen_eval.py TEXTS   Base logits of the draft from the int8 copy of the output matrix, with the certified bound of vj_hy41_head_abi.hpp:
value = s*(q.h) + correction, bound E|h|. Rows whose upper value reaches the best lower value of their CARD are read exactly.
Prints: rows per slot and card that need the exact BF16 row; how often the int8 value alone (no exact rows) gives another draft; accepted lengths."""
import os, sys, numpy as np
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
sys.path.insert(0, '/srv/dev/projects/hy41-flash/draft2/src/tools'); sys.dont_write_bytecode = True
import hy41_dfly_ref as R
EV = '/srv/dev-bulk/builds/hy41/draft2/ev'; w = R.Draft(); tgt = R.Target(); c = 'logit_correction.'; F = np.float32
hn, en, sc = w[c+'hidden_norm.weight'], w[c+'embed_norm.weight'], w[c+'slot_scale']; G, U, W = (w[c+k+'_proj.weight'] for k in ('gate', 'up', 'down')); O = w.raw(c+'out_proj.weight')
texts = sys.argv[1:] or ['tool', 'en', 'code']; S = 3; Z = {t: dict(np.load(f'{EV}/base7_{t}.npz')) for t in texts}
H, L, TOK, TXT, SL = [], [], [], [], []
for ti, t in enumerate(texts):          # the exact chain: every slot gets the token the plain drafter chose before it
    z = Z[t]; prev = z['bonus'].astype(int)
    for s in range(S):
        h = z['hd'][:, s].astype(F); e = np.stack([R.rms(tgt.embed(int(x)))*en for x in prev]); u = np.concatenate([R.rms(h)*hn, e], 1)
        L.append((((R.silu(u @ G.T)*(u @ U.T)) @ W.T)*sc[s]).astype(F)); H.append(h); prev = z['tokens'][:, s].astype(int); TOK.append(prev); TXT.append(np.full(len(h), ti)); SL.append(np.full(len(h), s))
H, L, TOK, TXT, SL = np.concatenate(H), np.concatenate(L), np.concatenate(TOK), np.concatenate(TXT), np.concatenate(SL); N = len(H); hnorm = np.sqrt((H.astype(np.float64)**2).sum(1)).astype(F)*F(1.0005)
V = O.shape[0]; edge = [0, 13440, 80576, V]     # vocab_range
lo = np.full((3, N), -np.inf, F); ups = []; bi = np.full(N, -np.inf, F); ii = np.zeros(N, int); bx = bi.copy(); ix = ii.copy(); gn = 4*3072*2.**-24
for card in range(3):
    for a in range(edge[card], edge[card+1], 1344):
        b = min(a+1344, edge[card+1]); X = np.asarray(tgt.output(a, b)); X = X if X.dtype == F else R.bf16(X)
        s = np.abs(X).max(1)/127; s[s == 0] = 1; sq = np.clip(np.rint(X/s[:, None]), -127, 127).astype(F)*s[:, None]
        E = (np.sqrt(((X-sq)**2).sum(1)) + gn*(np.sqrt((X**2).sum(1))+np.sqrt((sq**2).sum(1))))*1.0001; co = R.bf16(np.asarray(O[a:b])) @ L.T
        A = sq @ H.T + co; T = X @ H.T + co; B = E[:, None]*hnorm[None]
        for M, bb, idx in ((A, bi, ii), (T, bx, ix)):
            k = M.argmax(0); v = M[k, np.arange(N)]; g = v > bb; bb[g] = v[g]; idx[g] = a+k[g]
        lo[card] = np.maximum(lo[card], (A-B).max(0)); u = A+B; j, n = np.nonzero(u >= lo[card]); ups.append((np.full(len(n), card), n, u[j, n]))
r, n, u = (np.concatenate([x[k] for x in ups]) for k in range(3)); m = u >= lo[r, n]; cnt = np.zeros((3, N), int); np.add.at(cnt, (r[m], n[m]), 1)
glob = u >= lo.max(0)[n]; cg = np.bincount(n[glob], minlength=N)
print('check: exact pass gives the plain drafts in', (ix == TOK).mean().round(4))
for ti, t in enumerate(texts):
    k = TXT == ti; busy = cnt.max(0)
    print(f'{t}: {k.sum()} slots; exact rows on the busiest card: median {np.median(busy[k]):.0f}, 90 % {np.percentile(busy[k],90):.0f}, max {busy[k].max()}; over all cards with one common threshold: median {np.median(cg[k]):.0f}, max {cg[k].max()}; int8 alone gives another draft in {(ii != ix)[k].mean():.4f}')
