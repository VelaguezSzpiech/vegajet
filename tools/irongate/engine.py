#!/usr/bin/env python3
"""engine.py TRACE.tsv MODULE_DIR [--rows N] [--par JSON]: every kernel of a traced engine step (columns 13-18 with the arguments) against the
simulator. Memory is empty here: fine for kernels whose work follows from the arguments (dense, attention, state). Kernels that read a task
list from memory do nothing and are marked."""
import collections, glob, json, os, statistics, struct, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import card, isa


def main():
    a = sys.argv[1:]
    get = lambda k, d: a[a.index(k)+1] if k in a else d
    par = json.loads(get('--par', '{}'))
    mods = {}
    for f in glob.glob(a[1]+'/*.hsaco'):
        c = isa.Code(f)
        for n in c.kd:
            mods[n] = c
    seen = collections.defaultdict(lambda: [[], 0, set()])
    steps = collections.Counter()
    for l in open(a[0]):
        x = l.rstrip('\n').split('\t')
        if x[0] != 'P' or len(x) < 18:
            continue
        name = x[4].split('@')[0]
        ka = bytes.fromhex(x[17])
        shape = tuple(q if q < 1 << 32 or q >> 48 else 'p' for q, in struct.iter_unpack('<Q', ka[:len(ka)//8*8]))
        k = (name, int(x[5]), int(x[6]), int(x[12]), int(x[7]), int(x[13]), int(x[14]), int(x[15]), shape)
        s = seen[k]
        s[0].append((int(x[11])-int(x[10]))/25)
        s[1] = ka
        steps[x[1]] += 1
        s[2].add((x[1], x[2]))
    nstep = len(steps)
    def one(it):
        k, (us, ka, _) = it
        name, gx, gy, gz, wx, wy, wz, seg, shape = k
        if name not in mods or name.startswith('kfd_memcpy'):
            return None
        try:
            r = card.launch(mods[name], name, ka, (gx, max(1, gy), max(1, gz)), (wx, max(1, wy), max(1, wz)), [], par=par, lds_extra=seg, threads=2, dry=True)
        except Exception as e:
            r = dict(error=str(e)[:60])
        return k, us, r
    items = [i for i in seen.items() if statistics.median(i[1][0])*len(i[1][0])/nstep > 8]
    mods and [card.compile_code(c) for c in mods.values()]
    with ThreadPoolExecutor(4) as pool:
        res = [r for r in pool.map(one, items) if r]
    tab = collections.defaultdict(lambda: [0, 0., 0., np.zeros(4), 0, 0.])
    for k, us, r in res:
        t = tab[k[0]]
        n = len(us)/nstep
        t[0] += n
        t[1] += sum(us)/nstep
        t[5] += n*statistics.median(us)
        if 'error' in r or r['instr'] < 40*max(1, r['groups']):
            t[4] += n
            continue
        t[2] += n*r['us']
        d = dict(card.DEFAULT, **par)
        t[3] += n*np.array([r['alu']*d['valu_cost']/60, r['lds']/60, r['ta']/60, r['dram_b']/d['dram']])/d['clock']
    print(f'{"kernel (all cards, per step)":46}{"runs":>6}{"card us":>9}{"median":>9}{"forecast":>9}  busy: arithm local loads memory')
    for n, t in sorted(tab.items(), key=lambda x: -x[1][1]):
        b = 100*t[3]/t[2] if t[2] else t[3]
        print(f'{n[-45:]:46}{t[0]:6.0f}{t[1]:9.0f}{t[5]:9.0f}{t[2]:9.0f}   '+''.join(f'{x:6.0f}%' for x in b)+(f'   {t[4]:.0f} runs read a task list or failed' if t[4] else ''))


main()
