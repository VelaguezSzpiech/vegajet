# pairsq.py   the pairs around the attention core again, with the core of @query (same arguments)
import runpy, sys
sys.argv = sys.argv[:1]; import pairs, isa
pairs.runs[:] = [(r[0], 'vj_hy41_lin_query', *r[2:]) if r[1] == 'vj_hy41_lin_beside' else r for r in pairs.runs]
c = isa.Code('/srv/dev-bulk/builds/hy41/draft2/hand-query/mod/vj_hy41_lin_query.hsaco'); pairs.fn['vj_hy41_lin_query'] = c; print(list(c.kd), flush=True)
from pairs import *
for l in (20, 13):
    for a, b in (('lin_query', 'q8s_val'), ('lin_qk', 'lin_query')):
        fa, ra, _, ga = trace(l, a, 'qa'); fb, rb, _, gb = trace(l, b, 'qb'); A, B = T(fa), T(fb); s = ra['us']+rb['us']; o = f'layer {l} {a} + {b}: {ra["us"]:.2f} + {rb["us"]:.2f} = {s:.2f}, registers {A.h[4]} / {B.h[4]}'
        for m in ('as is', 'free'): (h, ops, g), k, nb = join(A, B, m); write(P+'q.trc', h, ops, g); r = play(P+'q.trc'); o += f' | {m} {r["us"]:.2f} ({r["us"]-s:+.2f})'
        print(o, flush=True)
print('done')
