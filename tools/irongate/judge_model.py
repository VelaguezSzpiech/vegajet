"""judge_model.py 'LIST OF PARAMETER SETS' [family words]: replay every measured case (cases.py) with each set beside today's constants.
A set is CHOSEN on one half of the cases and its error quoted on the other half, both ways round; halves alternate inside each family."""
import collections, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import card, cases


def table(P, cs, workers=3, cap=1e12):
    """time of every case under every set: cases x sets"""
    size = lambda c: sum(os.path.getsize(f) for f in c[4])
    cs = sorted((c for c in cs if size(c) < cap), key=size)
    files = sorted({f for c in cs for f in c[4]}, key=os.path.getsize)
    with ThreadPoolExecutor(workers) as pool:
        r = dict(zip(files, pool.map(lambda f: [x['us'] for x in card.Stored(f).play(P)], files)))
    return cs, np.array([[sum(r[f][k] for f in c[4])+c[3] for k in range(len(P))] for c in cs])


def report(P, cs, Y, show=8):
    e = Y/np.array([c[2] for c in cs])[:, None]-1
    real = np.array([c[1] != 'op' for c in cs])
    fam, n = np.zeros(len(cs), int), collections.Counter()
    for i in sorted(range(len(cs)), key=lambda i: cs[i][0]):
        fam[i] = n[cs[i][1]] % 2
        n[cs[i][1]] += 1
    # every family weighs the same, however many shapes it has
    w = np.array([1/n[c[1]] for c in cs])
    err = lambda k, m: 100*(np.abs(e[m, k])*w[m]).sum()/w[m].sum()
    for k, p in enumerate(P):
        print(f'kernels {100*np.abs(e[real, k]).mean():5.2f} % (bias {100*e[real, k].mean():+5.2f}, worst {100*np.abs(e[real, k]).max():4.0f})  single instructions {100*np.abs(e[~real, k]).mean() if (~real).any() else 0:5.2f}  by family: half A {err(k, real & (fam == 0)):5.2f}  half B {err(k, real & (fam == 1)):5.2f}  {p}')
    a, b = [int(np.argmin([err(k, real & (fam == h)) for k in range(len(P))])) for h in (0, 1)]
    print(f'chosen on A: {P[a]} -> error on B {err(a, real & (fam == 1)):.2f} (today {err(0, real & (fam == 1)):.2f})')
    print(f'chosen on B: {P[b]} -> error on A {err(b, real & (fam == 0)):.2f} (today {err(0, real & (fam == 0)):.2f})')
    if len(P) > 1:
        d = np.abs(e[:, 1:]-e[:, :1]).max(1)
        for i in np.argsort(-d)[:show]:
            print(f'  moves most: {cs[i][0][:44]:44} card {cs[i][2]:8.2f}  '+' '.join(f'{y:8.2f}' for y in Y[i]))
    for f in sorted(n):
        i = [j for j, c in enumerate(cs) if c[1] == f]
        print(f'  {f:24} {len(i):3} cases, mean error (bias): '+'  '.join(f'{100*np.abs(e[i, k]).mean():5.1f} ({100*e[i, k].mean():+5.1f})' for k in range(len(P))))
    return e


if __name__ == '__main__':
    P = [{}]+(eval(sys.argv[1]) if len(sys.argv) > 1 else [])
    words = sys.argv[2:]
    cs = [c for c in cases.load() if not words or any(w in c[1] or w in c[0] for w in words)]
    report(P, *table(P, cs, int(os.environ.get('SIM_WORKERS', 3)), float(os.environ.get('CAP', 1e12))))
