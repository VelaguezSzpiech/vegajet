#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""test_hy41_site_join_flow.py LISTDIR MODDIR   Can the joined launches lock up? Three cards run their real lists (HY41_LISTS of test_hy41_real_arms) in a model.
A group is admitted when a slot is free, never leaves its slot while it waits, and the order is as bad as possible: groups that will be mixers finish first,
whole cards stand still until nothing else can move, slots are few. Rules taken from the kernels: a producer never waits; the last producer of a tile sends its
cells, waits for both peers' cells of its tag, publishes its sums and waits for the sums of the other seven. Mailboxes have two halves by tag parity and
are overwritten, as in memory. A wait can only expire when nothing moves on any card. Slots per card come from the resource numbers of the built files."""
import os, random, re, subprocess, sys
lists, mods = sys.argv[1:3]
JOIN = {'vj_hy41_q8s_site8': 6, 'vj_hy41_q8s_site16': 6, 'vj_hy41_ffn_out_site': 16}; SITE = {'vj_hy41_site': 1, 'vj_hy41_site4': 1}

def slots(kernel):
    for f in ('out_site', 'q8s_site8', 'q8s_site16', 'site4', 'site'):
        n = subprocess.run(['/opt/rocm-6.4.1/llvm/bin/llvm-readelf', '--notes', f'{mods}/{f}.hsaco'], capture_output=True, text=True).stdout
        if re.search(rf'\.name: +{kernel}\n', n):
            g = lambda k: int(re.search(rf'\.{k}: +(\d+)', n)[1]); waves = g('max_flat_workgroup_size')//64
            per = min(10, 256//((g('vgpr_count')+3)//4*4), 800//((g('sgpr_count')+15)//16*16))
            return 60*min(16, 4*per//waves, 65536//((g('group_segment_fixed_size')+511)//512*512))
    raise ValueError(kernel)

class Locked(Exception): pass
def simulate(ls, cap, rng, stall, lost=None, early=False, cuts=None, stop=9, missing=None):
    """stall: order in which cards may move (a later card moves only when the earlier ones cannot). lost: (card, exchange tag, tile, peer) of a store that never arrives
    cuts: the lists are handed over in parts (@ahead), the next part as late as possible: when nothing moves any more, one card at a time, in random order.
    stop: number of parts handed over (a row could not be read). missing: (part, card) whose doorbell never comes"""
    cuts = cuts or [len(ls[0])]; have = [0]*3
    def end(c): return cuts[have[c]-1] if have[c] else 0
    box = {}                                                       # (receiver, sender, parity, tile) -> tag
    pc = [0]*3; status = [0]*3; run = [None]*3; expiries = 0
    def send(c, tag, tile):
        for p in range(3):
            if p != c and lost != (c, tag, tile, p): box[p, c, tag & 1, tile] = tag
    def start(c):
        k, gx, gy, block, bar, tag = ls[c][pc[c]]; per = JOIN.get(k) or SITE.get(k)
        if k == 'vj_hy41_hc_site': per = 0
        if per is None or not tag: return None                     # no wait of any kind; a site without peers only has the local sums, as below without cells
        order = list(range(gx))
        if per: rng.shuffle(order); order.sort(key=lambda g: (g//per == 7 or g//per == rng.randrange(8)))   # one tile last
        return dict(k=k, per=per, tag=tag, queue=order, count=[0]*8, wait=[], sums=set(), done=0, gx=gx)
    def move(c):
        r = run[c]
        if r is None:
            if pc[c] == end(c): return False
            run[c] = r = start(c)
            if r is None: pc[c] += 1; return True
        moved = False
        limit = min(cap[r['k']], r['gx']) if r['k'] in cap else 1
        while r['queue'] and len(r['wait']) < limit:               # producers come and go, mixers stay in their slots
            g = r['queue'].pop(0); moved = True; per = r['per']
            tiles = range(8) if not per else [g//per]
            if per:
                if early and r['count'][g//per] == 0 and per > 1: r['wait'].append(('early', g//per)); r['count'][g//per] += 1; continue
                r['count'][g//per] += 1
                if r['count'][g//per] < per: r['done'] += 1; continue
            for t in tiles: send(c, r['tag'], t)
            if status[c]: r['done'] += 1
            else: r['wait'].append(('peers', tuple(tiles)))
        for w in list(r['wait']):
            if w[0] == 'peers' and all(box.get((c, p, r['tag'] & 1, t)) == r['tag'] for p in range(3) if p != c for t in w[1]):
                r['wait'].remove(w); moved = True
                if r['per']: r['sums'].add(w[1][0]); r['wait'].append(('sums', w[1]))
                else: r['done'] += 1
            elif w[0] == 'sums' and len(r['sums']) == 8: r['wait'].remove(w); r['done'] += 1; moved = True
            elif w[0] == 'early' and r['count'][w[1]] == r['per']: r['wait'].remove(w); r['done'] += 1; moved = True
        if not r['queue'] and not r['wait']:
            assert r['done'] == r['gx'], r; assert not r['per'] or r['count'] == [r['per']]*8; run[c] = None; pc[c] += 1; moved = True
        return moved
    while any(pc[c] < len(ls[c]) for c in range(3)):
        for c in stall() :
            if move(c): break
        else:
            due = [c for c in range(3) if have[c] < min(stop, len(cuts)) and have[c] == min(have) and (have[c], c) != missing]
            if due: have[rng.choice(due)] += 1; continue
            if stop < 9 and all(run[c] is None and pc[c] == end(c) for c in range(3)): return status, expiries
            if missing and all(run[c] is None for c in range(3)): return status, expiries
            if lost is None and missing is None: raise Locked([ls[c][pc[c]][0] if pc[c] < len(ls[c]) else 'end' for c in range(3)])
            expiries += 1
            for c in range(3):
                if run[c] and run[c]['wait']: status[c] = 1; run[c]['done'] += len(run[c]['wait']); run[c]['wait'] = []
    return status, expiries

n = joins = cut_runs = 0; caps = {k: slots(k) for k in [*JOIN, *SITE]}; print('slots per card:', caps); rng = random.Random(5)
ways = {'fair': lambda: rng.sample(range(3), 3), **{f'card {a}{b}{c} in this order': (lambda o=(a, b, c): o) for a, b, c in ((0, 1, 2), (2, 1, 0), (1, 2, 0))}}
for pos in (1, 100, 1200):
    ls = [[(k, *map(int, r)) for k, *r in (l.split() for l in open(f'{lists}/list-{pos}-{c}'))] for c in range(3)]
    kinds = [[(x[0].replace('16', '8') if x[0] in JOIN else x[0], x[5]) for x in l if x[5]] for l in ls]; assert kinds[0] == kinds[1] == kinds[2]
    joins = sum(x[0] in JOIN for x in ls[0]); assert joins == 79
    tags = [x[1] for x in kinds[0]]
    for l in ls:                                                   # around a joined launch nothing else may run
        for i, x in enumerate(l):
            if x[0] in JOIN: assert x[4] and (i+1 == len(l) or l[i+1][4])
    for cap in (caps, {k: 60 for k in caps}, {k: 9 for k in caps}, {k: 8 for k in caps}):
        for name, way in ways.items():
            assert simulate(ls, cap, rng, way) == ([0, 0, 0], 0); n += 1
        for _ in range(4):
            tag = rng.choice(tags); c = rng.randrange(3); st, ex = simulate(ls, cap, rng, ways['fair'], (c, tag, rng.randrange(8), (c+1) % 3)); n += 1
            assert st[(c+1) % 3] == 1 and ex <= 3, (st, ex)
    cuts = [i for i, x in enumerate(ls[0]) if x[0] == 'vj_hy41_engram_rows']+[len(ls[0])]; assert len(cuts) == 5
    for l in ls: assert [i for i, x in enumerate(l) if x[0] == 'vj_hy41_engram_rows'] == cuts[:4] and all(l[i][4] for i in cuts[:4])
    for name, way in ways.items():
        assert simulate(ls, caps, rng, way, cuts=cuts) == ([0, 0, 0], 0)
        for k in range(1, 5): assert simulate(ls, caps, rng, way, cuts=cuts, stop=k) == ([0, 0, 0], 0); cut_runs += 1
        for k in range(1, 5): st, ex = simulate(ls, caps, rng, way, cuts=cuts, stop=k+1, missing=(k, rng.randrange(3))); cut_runs += 1; assert sum(st) == 2 and ex <= 2, (st, ex)
    for what, args in (('seven slots for eight mixers', dict(cap={k: 7 for k in caps})), ('a producer that waits for its tile', dict(cap={k: 8 for k in caps}, early=True))):
        try: simulate(ls, args['cap'], rng, ways['fair'], early=args.get('early', False))
        except Locked: pass
        else: sys.exit('control not found: '+what)
print(f'PASS {n} runs of three full lists, {joins} joined launches each: none locks up, a lost store ends all three cards after at most 3 expired waits; both broken controls lock up')
print(f'PASS {cut_runs} runs with lists in five parts: complete, stopped after 1 to 4 parts (nothing left waiting), or one card without its part (the other two end with a status)')
