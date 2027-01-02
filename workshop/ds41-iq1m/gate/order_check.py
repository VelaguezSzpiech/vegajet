#!/usr/bin/env python3
"""order_check.py DUMP.tsv: do two launches touch the same bytes without a fixed order? Written after one2q_mega6_p16 (two queues, relL2 0.49).
One line per packet, in the order it is put into its queue, tab separated:
  QUEUE  NAME  BARRIER  WAITS  SIGNAL  READS  WRITES
QUEUE any name, also 'host'. BARRIER 1 = starts after all earlier packets of its queue. WAITS and SIGNAL: names, unique per use (sig3#layer7),
several with ','. READS, WRITES: CARD:START-END in hex, end exclusive, several with ','. '-' = none. Lines with # are comments.
Two packets are ordered by the barrier bit, by a signal, or through others. Host packets run one after another.
Not covered: missing cache flushes, and buffers left out of the dump."""
import sys
from collections import defaultdict


def parse(text):
    out = []
    for no, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith('#'):
            continue
        c = line.rstrip('\n').split('\t')
        if len(c) != 7 or c[2] not in ('0', '1'):
            raise ValueError(f'line {no}: 7 columns needed, barrier 0 or 1')
        lst = lambda s: [] if s == '-' else s.split(',')

        def spans(s):
            r = []
            for x in lst(s):
                card, ab = x.split(':')
                a, b = (int(v, 16) for v in ab.split('-'))
                if b <= a:
                    raise ValueError(f'line {no}: empty span {x}')
                r.append((card, a, b))
            return r
        out.append(dict(no=no, q=c[0], name=c[1], barrier=c[2] == '1' or c[0] == 'host', waits=lst(c[3]), sig=lst(c[4]), r=spans(c[5]), w=spans(c[6])))
    return out


def races(text):
    try:
        ps = parse(text)
    except ValueError as x:
        return [f'dump unreadable: {x}']
    if len({p['q'] for p in ps} - {'host'}) < 2:
        return ['the dump shows fewer than two queues']
    if not any(p['w'] for p in ps):
        return ['the dump names no written bytes']
    bad, sets, pred, by = [], {}, defaultdict(set), defaultdict(list)
    for i, p in enumerate(ps):
        for s in p['sig']:
            if s in sets:
                bad.append(f'signal {s} is set twice (lines {ps[sets[s]]["no"]} and {p["no"]})')
            sets[s] = i
    for i, p in enumerate(ps):
        mine = by[p['q']]
        if p['barrier']:
            pred[i] |= set(mine)
        else:                                   # an earlier barrier still holds back everything after it
            b = [j for j in mine if ps[j]['barrier']]
            if b:
                pred[i] |= {j for j in mine if j < b[-1]}
                if not (ps[b[-1]]['r'] or ps[b[-1]]['w']):
                    pred[i].add(b[-1])
        for s in p['waits']:
            if s in sets:
                pred[i].add(sets[s])
            else:
                bad.append(f'{p["name"]} (line {p["no"]}) waits for {s}, which nobody sets')
        mine.append(i)
    before, state = {}, {}

    for root in range(len(ps)):                 # transitive closure without recursion
        stack = [root]
        while stack:
            i = stack[-1]
            if i in before:
                stack.pop()
                continue
            todo = [j for j in pred[i] if j not in before]
            if state.get(i) and todo:
                return bad+[f'circular waiting at {ps[i]["name"]} (line {ps[i]["no"]})']
            state[i] = True
            if todo:
                stack += todo
                continue
            m = 0
            for j in pred[i]:
                m |= before[j] | (1 << j)
            before[i] = m
            stack.pop()
    acc = defaultdict(list)
    for i, p in enumerate(ps):
        for kind in 'rw':
            for card, a, b in p[kind]:
                acc[card].append((a, b, i, kind))
    seen = set()
    for card, xs in acc.items():
        xs.sort()
        live = []
        for a, b, i, k in xs:
            live = [x for x in live if x[1] > a]
            for a2, b2, j, k2 in live:
                if i == j or 'w' not in (k, k2) or (min(i, j), max(i, j)) in seen:
                    continue
                if not (before[i] >> j & 1 or before[j] >> i & 1):
                    seen.add((min(i, j), max(i, j)))
                    x, y = ps[min(i, j)], ps[max(i, j)]
                    bad.append(f'{x["name"]} ({x["q"]}, line {x["no"]}) and {y["name"]} ({y["q"]}, line {y["no"]}) touch card {card} {max(a, a2):x} without an order')
            live.append((a, b, i, k))
    return bad


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    r = races(open(sys.argv[1]).read())
    print('\n'.join(r[:40]) or 'PASS order: every pair of launches on the same bytes has a fixed order')
    sys.exit(bool(r))
