#!/usr/bin/env python3
"""policy.py   Tokens per second of whole rounds on the reference texts, for draft rules. Accepted tokens MEASURED (CPU reference), times ESTIMATE.
Rules: conf t = keep drafts while the product of confidences >= t (at most 3); reuse = the unused later slots of a 7-slot draft go on as drafts without a draft step
while the text has followed them; ngram m = if the last m or more tokens occurred before (prompt and text so far), take what followed there, no draft step."""
import sys, os, json, numpy as np
V = '/srv/dev/projects/hy41-flash/ffn/work/verify'; sys.path.insert(0, V); sys.dont_write_bytecode = True
import forecast as FC
UN = {'en': 'draft_en:30-300', 'code': 'draft_code:30-300', 'tool': 'tool:50-220'}
def cost(case, t):
    un = UN[t] if case == 'short' else 'long:1100-1250'
    return {k: [FC.step(case, k, FC.U[un][str(k)]/16, i)[0] for i in range(3)] for k in range(1, 5)}
def load(t, ev='/srv/dev-bulk/builds/hy41/draft2/ev/base7_%s.npz'):
    p = ev % t
    if not os.path.exists(p): p = f'{V}/accept-draft_{t}.npz'
    z = np.load(p); d = f'/srv/dev-bulk/builds/hy41/draft2/dump/draft_{t}'
    return dict(A=z['anchors'], tok=z['tokens'], conf=z['conf'], truth=z['truth'], text=np.load(d+'/tokens.npy').tolist())
def ngram(text, a, lo, L):                      # text[:a+1] known (a = bonus). longest suffix match of at least lo tokens, newest place; -> (length, drafts)
    end = a+1; best = (0, [])
    for j in range(end-1, 0, -1):               # match ends at j-1, continuation starts at j
        n = 0
        while n < 12 and j-1-n >= 0 and text[j-1-n] == text[end-1-n]: n += 1
        if n >= lo and n > best[0]: best = (n, text[j:min(j+L, end)])
        if best[0] >= 12: break
    return best
def run(T, c, i, draft3, draft7=None, t=.7, ng=0, reuse=0., tail=0, ngt=3, plain_below=0.):
    """one pass over the text from each of 8 starts -> tokens, us, rounds, share of rounds without a draft step"""
    A, tok, conf, text = T['A'], T['tok'], T['conf'], T['text']; at = {int(a): j for j, a in enumerate(A)}; N = us = R = free = 0; M = T.setdefault('ng', {})
    for o in range(8):
        a = int(A[0])+o; left = None
        while a <= A[-1]:
            if a not in at: a += 1; left = None; continue
            j = at[a]; tr = T['truth'][j]; d = None
            if ng:
                key = (a, ng)
                if key not in M: M[key] = ngram(text, a, ng, 3)
                n, dr = M[key]
                if n >= ng and len(dr): d = list(dr)[:ngt]; free += 1; left = None
            if d is None and reuse and left is not None:      # left = (anchor index, slot of the bonus): bonus equals that draft
                j0, s = left; q = np.cumprod(conf[j0, s+1:s+4]); L = int((q >= reuse).sum())
                if L: d = list(tok[j0, s+1:s+1+L]); free += 1; src = (j0, s+1)
                else: left = None
            elif d is None: left = None
            if d is None:
                us += draft7 if reuse else draft3; q = np.cumprod(conf[j, :3]); L = int((q >= t).sum()); d = list(tok[j, :L]); src = (j, 0)
            n = 0
            while n < len(d) and d[n] == tr[n]: n += 1
            N += n+1; us += c[len(d)+1][i]; R += 1
            if reuse and n == len(d) and not (ng and M[(a, ng)][0] >= ng and len(M[(a, ng)][1])):
                j0, s0 = src; s = s0+n                       # the new bonus is compared with slot s
                left = (j0, s) if s < 6 and tok[j0, s] == tr[n] else None
            else: left = None
            a += n+1
    return N, us, R, free/R
if __name__ == '__main__':
    d3, d7 = float(sys.argv[1]), float(sys.argv[2]); case = sys.argv[3] if len(sys.argv) > 3 else 'short'; base = FC._L.BASE[case]
    Ts = {t: load(t) for t in ('en', 'code', 'tool') if os.path.exists(f'/srv/dev-bulk/builds/hy41/draft2/ev/base7_{t}.npz') or t != 'tool'}
    C = {t: cost(case, t) for t in Ts}; print(f'{case}: draft step 3 slots {d3:.0f} us, 7 slots {d7:.0f} us, plain {1e6/base:.0f} tok/s; tok/s expected (low cost / high cost), tokens per round, share of rounds without a draft step')
    grid = [('plain draft', dict())]+[(f'reuse {r}', dict(reuse=r)) for r in (.5, .6, .7, .8)]+[(f'ngram {m}', dict(ng=m)) for m in (2, 3, 4, 6)]+[(f'ngram {m} + reuse .7', dict(ng=m, reuse=.7)) for m in (3, 4)]
    for name, kw in grid:
        for t in (.5, .6, .7, .8):
            s = f'{name:22s} conf {t} |'
            for x in Ts:
                r = [run(Ts[x], C[x], i, d3, d7, t, **kw) for i in range(3)]; s += f' {x} {1e6*r[1][0]/r[1][1]:.1f} ({1e6*r[0][0]/r[0][1]:.0f}/{1e6*r[2][0]/r[2][1]:.0f}) {r[1][0]/r[1][2]:.2f} {r[1][3]:.2f} |'
            print(s)
