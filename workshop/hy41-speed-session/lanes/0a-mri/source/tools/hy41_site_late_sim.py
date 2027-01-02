#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_site_late_sim.py BASE.hsaco NEW.hsaco   The one-row mixing site while its inbox still changes: the module itself runs on the simulated card, a second thread writes the peers' lines
in pieces. Orders: one peer after the other (both ways), lines in random order, quarters in random order, halves of 32 bytes apart (torn lines). Before that the inbox holds valid lines of an OLDER
tag with other numbers, also in the lines nobody sends. Every byte a card writes must equal BASE with everything there. Then a lost card: its lines never come, the limit is set to 0 or 8 clock
counts in a copy of the module (the simulated clock stands still while a card waits); the launch must end and report."""
import os, struct, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hy41_site_mix_sim as s
import numpy as np, card, isa
from hy41_site_sim import K
BOX, LINE = s.BOX, s.LINE
def patched(path, value):
    """Every limit of 5,000,000 counts, also the one of the meeting of the groups: a group that failed writes no cells, the others wait for them, and the simulated clock stands still meanwhile."""
    b = bytearray(open(path, 'rb').read()); n = 0
    for more in (0, 1):                                      # the compiler also writes "at least 5,000,001"
        word = struct.pack('<I', 5000000+more); i = b.find(word)
        while i >= 0: b[i:i+4] = struct.pack('<I', value+more); n += 1; i = b.find(word, i+4)
    out = f'{os.environ["LATE_TMP"]}/limit{value}-{os.path.basename(path)}'; open(out, 'wb').write(b); return out, n
def main():
    base, new = isa.Code(sys.argv[1]), isa.Code(sys.argv[2]); g = np.random.default_rng(11); ok = True; runs = 0; f4 = s.f4; by = s.by
    layer, ffn = 14, True; pn, nn, fn, scale, b0 = s.site(layer, ffn)
    def run(code, me, tag, P, S, post, first, script=None):
        peers = [p for p in range(3) if p != me]; st = np.zeros(4, 'u1'); stag = 77
        rx = {p: np.zeros(BOX+LINE, 'u1') for p in peers}; tx = {p: np.zeros(BOX+LINE, 'u1') for p in peers}
        for p in peers: rx[p][BOX:] = first[p]
        mem = [by(P[me]), by(S), by(pn), by(post), by(f4(fn.transpose(0, 2, 1))), by(scale), by(b0), by(nn), np.zeros(4*K, 'u1'), st, np.zeros(1408, 'u1')]+[tx[p] for p in peers]+[rx[p] for p in peers]
        a = [s.at(i) for i in range(len(mem))]; T3 = [0]*3; R3 = [0]*3
        for j, p in enumerate(peers): T3[p] = a[11+j]; R3[p] = a[13+j]
        ka = struct.pack('<7Q2I', *T3, *R3, a[9], me, tag)+struct.pack('<9Q4I', *a[:9], 1, 8, 0, 0)+struct.pack('<Q2I', a[10], stag, 0); t = [0, 0]
        def feed():
            time.sleep(.03)
            for piece in script: 
                for p, i, n, data in piece: rx[p][BOX+i:BOX+i+n] = data
                t[0] = time.monotonic(); time.sleep(.004)
        th = threading.Thread(target=feed) if script else None
        if th: th.start()
        card.launch(code, next(iter(code.kd)), ka, (12*256, 1, 1), (256, 1, 1), list(zip(a, mem)), threads=1, dry=False, timed=False); t[1] = time.monotonic()
        if th: th.join()
        return [m.tobytes() for m in mem[:13]], bool(st.any()), t[1]-t[0]
    pieces = {}
    for kind in ('plain', 'special'):
        for me in range(3):
            tag = int(g.integers(3, 65536)); P, Q = (f4(g.normal(size=(3, 1, 3, 1024))) for _ in range(2)); S = f4(g.normal(size=(1, 4, K))*3); post = f4(g.random((1, 4))*1.5+.2)
            if kind == 'special': P[:, 0, :, ::7] = -0.0; P[:, 0, 1, 1::7] = np.float32(1e-41); P[1, 0, 0, 5] = np.inf; P[2, 0, 0, 900] = np.nan; P[0, 0, 1, 60] = np.inf; P[1, 0, 1, 60] = -np.inf
            peers = [p for p in range(3) if p != me]; now = {}; old = {}; mask = {}
            for p in peers:
                d, there = s.sent(P, 1, p, me, tag, True); now[p] = d.reshape(-1); mask[p] = there.reshape(-1).astype(bool); old[p] = np.where(mask[p], s.sent(Q, 1, p, me, tag-1, True)[0].reshape(-1), s.sent(Q, 1, p, me, tag-2, False)[0].reshape(-1))
            full = {p: np.where(mask[p], now[p], old[p]) for p in peers}; want, bad, _ = run(base, me, tag, P, S, post, full); assert not bad
            def cut(ps, size, parts, shuffle):
                c = [(p, i, size, now[p][i:i+size].copy()) for p in ps for i in range(0, LINE, size) if mask[p][i]]
                if shuffle: g.shuffle(idx := np.arange(len(c))); c = [c[i] for i in idx]
                n = -(-len(c)//parts); return [c[i:i+n] for i in range(0, len(c), n)]
            orders = {'all there': None, 'first peer, then second': cut(peers[:1], 64, 3, 0)+cut(peers[1:], 64, 3, 0), 'second peer, then first': cut(peers[1:], 64, 3, 0)+cut(peers[:1], 64, 3, 0), 'lines in random order': cut(peers, 64, 16, 1),
                      'quarters in random order': cut(peers, 16, 16, 1), 'torn halves': [[(p, i+h, 32, now[p][i+h:i+h+32].copy()) for p in q for i in range(0, LINE, 64) if mask[p][i]] for h, q in ((32, peers), (0, peers[:1]), (0, peers[1:]))]}
            for name, script in orders.items():
                got, bad, late = run(new, me, tag, P, S, post, old if script else full, script); runs += 1
                same = got == want and not bad; ok &= same and (script is None or late > 0); pieces[name] = pieces.get(name, 0)+1
                if not same or (script and late <= 0): print(f'FAIL {kind} card {me} {name}: buffers', [i for i, (x, y) in enumerate(zip(want, got)) if x != y], 'status', bad, 'end after last write', late)
            if kind == 'plain':
                for value in (0, 8):
                    for lost in [[p] for p in peers]+[peers]:
                        path, n = patched(sys.argv[2], value); assert n >= 2
                        _, bad, _ = run(isa.Code(path), me, tag, P, S, post, {p: old[p] if p in lost else full[p] for p in peers}); runs += 1; ok &= bad
                        if not bad: print(f'FAIL card {me} lost {lost} limit {value}: ended without a status')
            print(f'{kind} card {me} done, ok {ok}', flush=True)
    print(f'simulator {card.VERSION}: {runs} launches; orders {pieces}; lost cards: every launch ended and reported' if ok else 'not equal'); print('PASS' if ok else 'FAIL')
main()
