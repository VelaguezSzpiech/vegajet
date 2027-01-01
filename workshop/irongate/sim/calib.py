"""calib.py: fits the few memory and scheduling numbers of the time model to measured launches.
Cases with fit=0 are never used for the fit; they show how well the model carries over to other kernels and models."""
import collections
from glob import glob
import json
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import card
import os
S, T = os.environ.get('IRONGATE_SCRATCH', '/tmp/claude-1000/s/004247853335/scratchpad/'), '/srv/dev-bulk/irongate/traces/'
TABLE = '/srv/dev-bulk/irongate/cases.tsv'
HIP = 1.2       # a launch through HIP flushes to the host: 2.47 instead of 1.27 us (ops1.log)


def cases():
    """Load calibration cases from in-project `/srv/dev-bulk/irongate/cases.tsv` when the legacy scratchpad is gone."""
    if not os.path.isfile(S + 'ops2.jsonl') and os.path.isfile(TABLE):
        out = []
        with open(TABLE, encoding='utf-8') as fh:
            for line in fh:
                line = line.rstrip('\n')
                if not line or line.startswith('#'):
                    continue
                n, fam, us, extra, tr = line.split('\t')
                paths = [t if os.path.isabs(t) else T + t for t in tr.split(',') if t]
                if not paths or not all(os.path.exists(p) for p in paths):
                    continue
                kind = 3 if fam == 'op' else 1
                hip_launches = int(round(float(extra) / HIP)) if float(extra) > 0 else 0
                out.append((n, kind, float(us), paths, hip_launches))
        return out
    out = []
    for i, (n, us) in enumerate(dict(oa=17.56, ob=20.02, sd=7.82, gu=14.62, q8=16.06).items()):
        out.append((f'ds row1 {n}', 1, us, [T+f'p2/{n}.trc'], 1))
    m, f = (lambda k: glob(T+f'mixm6/{k:04d}-*')[0]), (lambda k: glob(T+f'fold/{k:04d}-*')[0])
    out += [('ds q5k six rows q_b', 0, 66.18, [m(0), m(1)], 2), ('ds q5k six rows q_b joined', 0, 55.66, [m(2)], 1), ('ds q5k six rows down', 0, 33.58, [m(0), m(3)], 2), ('ds q5k six rows down joined', 0, 23.46, [m(4)], 1),
            ('ds experts iq1_s chain', 1, 165.35, [f(k) for k in range(5)], 5), ('ds experts iq1_s chain folded', 0, 176.0, [f(0), f(1), f(5), f(6)], 4)]
    for n, us, fit_ in (('v9', 151.4, 1), ('noact_v9', 141.75, 0), ('v11', 134.3, 0), ('offs', 136.3, 0), ('v12', 236*36/38, 0), ('v13', 185*36/38, 0)):
        out.append((f'ds iq1_s down {n}', fit_, us, [glob(T+f'hist/{n}/*down*')[0]], 1))
    for o in ('ops2', 'ops3'):                   # single instructions
        tr, want = [], {}
        for l in open(S+o+'.jsonl'):
            r = json.loads(l)
            if r.get('trace') not in tr:
                tr.append(r.get('trace'))
        for l in open(f'{card.HERE}/bench/{o}.log'):
            m = re.match(r'MEASURED (\S+)\s+reach\s+(\d+) KB(.*)', l)
            for g, us in re.findall(r'(\d+): ([\d.]+) us', m[3]) if m else ():
                if len(want) < len(tr) and (o == 'ops2' or not l.startswith('MEASURED walk')) or m[1] == 'walk':
                    want[len(want)] = (f'op {m[1]} {m[2]}K {g}', float(us))
        for t, (n, us) in zip(tr, want.values()):
            if 'stream' not in n:            # reads the same lines four times over: depends on chance
                out.append((n, 3, us, [t], 1))
    ref = collections.defaultdict(list)
    for l in open('/srv/dev/projects/hy41-flash/q8/work/cards/round_a.log', errors='replace'):
        m = re.match(r'MEASURED args=card (\w+)\s+(\w+)\s+(\d+) groups(?: chain)?\s+([\d.]+) us', l)
        if m:
            ref[m.groups()[:3]].append(float(m[4]))
    seen = {}
    for l in open(S+'q8.jsonl'):
        r = json.loads(l)
        if r.get('trace'):
            seen.setdefault(r['trace'], (r['us'], r['name'], r['groups']))
    for l in open(S+'q8.out', errors='replace'):
        m = re.match(r'MEASURED args=card (\w+)\s+(\w+)\s+(\d+) groups(?: chain)?\s+([\d.]+) us', l)
        if m and m.groups()[:3] in ref and 'WRONG' not in l:
            g = int(m[3])
            hit = [t for t, (us, n, k) in seen.items() if k == g and abs(us-float(m[4])) < .06 and (n.endswith('_'+m[2]) or n.endswith('nb'+m[2].split('_')[-1]) and m[2][0] == 'b')]
            if hit:
                out.append((f'hy {" ".join(m.groups()[:3])}', 2 if m[1] == 'nil' else 1, statistics.median(ref[m.groups()[:3]]), [hit[0]], 0))
    return out


def error(cs, us):
    e = np.array([u/c[2]-1 for c, u in zip(cs, us)])
    return e


def run(cs, st, pars, pool):
    """time of every case under every parameter set"""
    files = sorted({f for c in cs for f in c[3]})
    r = dict(zip(files, pool.map(lambda f: [x['us'] for x in st[f].play(pars)], files)))
    return np.array([[sum(r[f][k] for f in c[3])+HIP*c[4] for c in cs] for k in range(len(pars))])


FREE = dict(lat_l1=(110, 180), lat_l2=(200, 320), lat_dram=(480, 750), lat_lds=(50, 130), lat_salu=(0, 24), valu_gap=(4, 8), dram=(470, 540), l2=(850, 1024), first=(50, 500), branch=(8, 40), lat_sm=(35, 80), lat_sm_miss=(150, 300), launch=(1.1, 1.5), group_wave=(.5e-3, .9e-3), valu_cost=(1.04, 1.12), lds_gap=(4, 16), vm_gap=(4, 24))


def fit(cs, st, pool, rounds=6):
    names, p = list(FREE), {k: card.DEFAULT[k] for k in FREE}
    cs = [c for c in cs if c[1]]
    use = list(range(len(cs)))
    # each family counts equally, however many shapes it has
    fam = [c[0].split()[0]+str(c[1])+(c[0].split()[1] if c[0][0] == 'd' else '') for c in cs]
    w = np.array([1/np.sqrt(sum(fam[j] == fam[i] for j in use)) for i in use])
    want = np.log([cs[i][2] for i in use])
    lam, best = 1e-3, None
    for _ in range(rounds):
        steps = [(FREE[k][1]-FREE[k][0])*.06 for k in names]
        pars = [p]+[dict(p, **{k: p[k]+(d if p[k]+d <= FREE[k][1] else -d)}) for k, d in zip(names, steps)]
        y = np.log(run(cs, st, pars, pool)[:, use])
        r0 = (y[0]-want)*w
        J = np.array([(y[1+n]-y[0])*w/(pars[1+n][k]-p[k])*(FREE[k][1]-FREE[k][0]) for n, k in enumerate(names)]).T
        cost = (r0**2).sum()
        tries = []
        for l in (1e-3, 1e-2, .1, 1, 10):
            d = np.linalg.solve(J.T@J+l*np.eye(len(names))*.05, -J.T@r0)
            tries.append({k: float(np.clip(p[k]+x*(FREE[k][1]-FREE[k][0]), *FREE[k])) for k, x in zip(names, d)})
        c2 = (((np.log(run(cs, st, tries, pool)[:, use])-want)*w)**2).sum(1)
        print(f'cost {cost:.4f} -> {c2.min():.4f}', flush=True)
        if c2.min() >= cost*.995:
            break
        p = tries[int(c2.argmin())]
    return p


def show(cs, us, all_=False):
    e = error(cs, us)
    for t, n in ((1, 'fitted'), (0, 'NOT fitted'), (2, 'empty kernels'), (3, 'single instructions')):
        q = [i for i, c in enumerate(cs) if c[1] == t]
        if q:
            print(f'{n}: {len(q)} cases, mean error {100*np.abs(e[q]).mean():.1f} %, bias {100*e[q].mean():+.1f} %, worst {100*np.abs(e[q]).max():.1f} %')
    for c, u, x in zip(cs, us, e):
        if all_ and c[1] != 2 or c[0][0] == 'd':
            print(f'  {c[0]:36} {"held" if not c[1] else "fit "} measured {c[2]:7.2f} forecast {u:7.2f} {100*x:+5.1f} %')


if __name__ == '__main__':
    cs = cases()
    hy = [i for i, c in enumerate(cs) if c[0].startswith('hy') and c[1] == 1]
    for n, i in enumerate(hy):                       # half of the other model's shapes stay out of the fit
        if n % 2:
            cs[i] = (cs[i][0], 0, *cs[i][2:])
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 14) as pool:
        files = sorted({f for c in cs for f in c[3]})
        st = dict(zip(files, pool.map(card.Stored, files)))
        show(cs, run(cs, st, [{}], pool)[0])
        p = fit(cs, st, pool)
        print({k: round(v, 5) for k, v in p.items()})
        show(cs, run(cs, st, [p], pool)[0], True)
        json.dump(p, open('/srv/dev-bulk/irongate/fit.json', 'w'))
