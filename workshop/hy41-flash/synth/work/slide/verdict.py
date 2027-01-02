"""verdict.py NUDGEDIR GU64DIR: the rule of proofs/synth-gu64/RULE.md. Base = the unchanged cases of NUDGEDIR."""
import sys, struct, numpy as np
exec(open('/srv/dev/projects/hy41-flash/attn/work/nudge_ratio.py').read().split("b,n=sys.argv")[0])
N, G = sys.argv[1:3]; only = sys.argv[3].split(',') if len(sys.argv) > 3 else None; W = {'en':(30,53),'de':(37,60),'code':(32,55),'tool':(219,242),'zero':(39,62),'own':(139,162)}; good = True
for c, (a, b) in W.items():
    if only and c not in only: continue
    P = list(range(a, b + 1)); x = read(f'{N}/{c}.hyg')[0]
    if sorted(x) != P: sys.exit(f'{c}: positions {sorted(x)}')
    def d(f):
        y = read(f)[0]
        if sorted(y) != P: sys.exit(f'{f}: positions {sorted(y)}')
        return max(float(np.abs(y[p].astype(np.float64) - x[p]).max()) for p in P), sum(int(y[p].argmax() != x[p].argmax()) for p in P)
    v = [d(f'{N}/{c}_n{k}.hyg') for k in range(1, 9)]; m = float(np.median([q[0] for q in v])); g, t = d(f'{G}/{c}.hyg'); ok = g <= 3 * m and not t; good &= ok
    print(f'{c:5} nudges 1-8:', ' '.join(f'{q[0]:.4f}' for q in v), f'| median {m:.4f} | gu64 {g:.4f} ratio {g/m:.2f} | best tokens changed: gu64 {t}, nudges {sum(q[1] for q in v)} | {"PASS" if ok else "FAIL"}')
print('VERDICT over', only or 'all six texts', 'PASS' if good else 'FAIL')
