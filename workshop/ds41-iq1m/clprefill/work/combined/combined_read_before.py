#!/usr/bin/env python3
"""combined_read.py 12k|256k|1m LOG [LOG] | test : reading rules of combined.sh, fixed on 26 Dec 2026 before any run. Exit 1 = refuted, not decided or incomplete.
JUDGED per length over BOTH loads (six pairs, two places of one prose text): time for the same given text, base against new. KEPT = the lower edge of the 95 % range (Student, over the pairs) is above zero, AND
 the own steps of the base arm and of the new arm, each run as base (today's switches, 36 slots) and as new (new switches, 188 slots), give every logit row bit for bit in both loads, AND the cards hold what the host
 holds behind each of the seven passes, AND no pass has more than 5 % forced words, AND both arms ran with the switches and slots they name, AND at least 64 MiB stayed free. One load alone gives no verdict.
 Pairs are the k-th base and the k-th new pass of a load. The bound for unequal numbers of forced words is printed; it does not decide.
FORECAST, same steps in both arms (measured single gains, nothing twice): 12k +9.2 %, 256k +13.5 %, 1m +26.5 % (combined/forecast.py). Reported, decides nothing. Words per second = "same text, not a writing speed".
REPORTED: steps more than 1.5 ms over the median of their pass arm and row count, with run_delay; first other words with margin and relL2; checks of first other words and margins that found no time (OPEN: no bit check among them)."""
import re, sys
from statistics import median
sys.path.insert(0, '/srv/dev-bulk/builds/ds41-iq1m-clprefill/st-slots/tools'); import iq_sametext_read as st
A, B = 'dspark-lazy-prune-s36', 'dspark-lazy-prune-new-s188'; FLOOR = 64<<20; SLOW = 1.5
PLACES = {'12k': ('p12k_on@12480', 'p12k_on@12672'), '256k': ('p256k@262336', 'p256k@262528'), '1m': ('p1m@1047744', 'p1m@1047936')}
ORDER = ([A, B, B, A, A, B], [B, A, A, B, B, A]); FC = {'12k': 9.2, '256k': 13.5, '1m': 26.5}
MASK = {A: ('7022000df597ffa', '70220005f5b5ffa'), B: ('87622000df597ffa', 'c76228125f5b5ffa')}
STEP = re.compile(r'^SPEC STEP (\S+?)(?:-sametext)? (\S+) s=(\d+) rows=(\d) keep=\d+ wall=([\d.]+)ms .*? ram=(\d+) ram_wait=(\d+)us .*? at=(\S+) run_delay=(-?\d+)us forced=(-?\d+)', re.M)
def one(name, t, place, order, say):
    bad = []; E = re.escape
    got = [m[0] for m in re.findall(r'^MEASURED SAMETEXT (\S+) (\S+) pass=', t, re.M) if m[1] == place]
    if got != order: bad.append(f'passes: {got}')
    for x in (A, B):
        b = re.findall(rf"^MEASURED SPEC-SLOTBITS steps-of-{E(x)} {E(place)}: with 36 and with 188 slots \(today's switches against new\), (\d+) of (\d+) logit rows compared, first other bits at (\d+) .*? (PASS|FAIL)$", t, re.M)
        ok = len(b) == 1 and b[0][3] == 'PASS' and b[0][0] == b[0][1] and int(b[0][0]) >= 191 and b[0][2] == '0'
        say(f"{name}: own steps of {x}, run as base and as new: "+(f"{b[0][0]} of {b[0][1]} logit rows, "+('all bit-equal' if ok else f'DIFFER, first {b[0][2]}') if b else 'NOT COMPARED'))
        if not ok: bad.append(f'bits on the steps of {x} not proved')
    c = re.findall(rf'^MEASURED SPEC-CARDS \S+ {E(place)}: .*? (PASS|FAIL)$', t, re.M); say(f'{name}: cards against host, {c.count("PASS")} of {len(c)} passes equal')
    if c != ['PASS']*7: bad.append('cards against host')
    u = [(a, int(n)) for a, n in re.findall(rf'^MEASURED SPEC-SLOTS (\S+) {E(place)}: usable (\d+) per card of 188 188 188 in card memory', t, re.M)]
    if [x for x in u if x[0] != 'plain'] != [(a, 36 if a == A else 188) for a in order]: bad.append(f'slots of the arms: {u}')
    if 'two sizes of slots: 64 of 4546560 bytes and 124 of 2498560 bytes' not in t: bad.append('not the two sizes of slots')
    d = [(a.replace('-sametext', ''), m, n) for a, m, n in re.findall(rf'^SPEC DIAG (\S+) {E(place)}: .*?opt_m1=0x(\w+) opt_m6=0x(\w+)', t, re.M) if a.endswith('-sametext')]
    if [x[0] for x in d] != order or any((m, n) != MASK[a] for a, m, n in d if a in MASK): bad.append(f'switches of the arms: {d}')
    for r in range(3):
        if not re.search(rf'^CSAROWS active card={r}', t, re.M) or not all(re.search(rf'^DENSEP8 active card={r} rows={m}\b', t, re.M) for m in (1, 2, 3)): bad.append(f'new kernels not active on card {r}')
    for w in ('IDXSCAN active', 'GU_DEAL ran launches=[1-9]', 'DOWN_TOKS ran launches=[1-9]'):
        if not re.search('^'+w, t, re.M): bad.append('not active: '+w.split('=')[0])
    m = re.search(r'^MEASURED SPEC-MEMORY lowest: (-?\d+) bytes left .*?: (PASS|FAIL)$', t, re.M)
    if not m or m[2] != 'PASS' or int(m[1]) < FLOOR: bad.append('memory left on the cards')
    else: say(f'{name}: least free memory {int(m[1])/1e6:.0f} MB')
    if not re.search(r'^MEASURED phase work_s', t, re.M): bad.append('the run did not end')
    ties = re.findall(rf'^MEASURED (SPEC-(?:SLOTTIE|TIE)) (\S+) (?:against \S+ )?{E(place)} token (\d+) .*?(NEAR TIE|JUMP|NOT REPRODUCED) \|(.*)$', t, re.M)
    for k, a, w, v, rest in ties:
        q = re.search(r'relL2 plain/draft (\S+), plain row: margin top1-top2 ([^\s,]+)', rest); say(f'{name}: {"against base" if k == "SPEC-SLOTTIE" else "against plain"}, {a} first other word at {w}: {v}'+(f', relL2 {float(q[1]):.3f}, margin {q[2]}' if q else ''))
        if v == 'NOT REPRODUCED': bad.append(f'a replay of {a} does not repeat its words')
    if re.search(rf'^MEASURED SPEC-SLOTWORDS \S+ against \S+ {E(place)} .*: FAIL$', t, re.M): bad.append('other words at equal steps')
    for x in re.findall(r'^SPEC LONG no time.*$', t, re.M):
        (bad.append if re.search('no time for (arm|the bit comparison)', x) else lambda z: say(f'{name}: OPEN, {z}'))(x)
    f = re.findall(r'^MEASURED SAMETEXT-FORCED .*$', t, re.M); say(f'{name}: {len(f)} forced words named, {sum("OPEN" in x for x in f)} of them without a margin')
    # Named slow steps
    ps = []; prev = None
    for a, p, s, r, w, ram, wait, at, delay, sw in STEP.findall(t):
        if p != place or a not in (A, B): prev = None; continue
        if prev is None or a != prev[0] or int(s) <= prev[1]: ps.append((a, []))
        prev = (a, int(s)); ps[-1][1].append((int(s), int(r), float(w), int(ram), int(wait), at, int(delay), int(sw)))
    if [a for a, _ in ps] != order: bad.append(f'step lines of {len(ps)} passes')
    for a in (A, B):
        by = {}
        for x, q in ps:
            if x == a:
                for z in q: by.setdefault(z[1], []).append(z[2])
        med = {k: median(v) for k, v in by.items()}
        for i, (x, q) in enumerate(ps):
            if x != a: continue
            far = sorted(((z[2]-med[z[1]], z) for z in q if z[2]-med[z[1]] > SLOW), reverse=True)
            say(f"{name}: pass {i+1} {a}: {len(q)} steps, {len(far)} slow ones with {sum(v for v, _ in far):.0f} ms over the median, {sum(z[6] > 200 for _, z in far)} of them with run_delay over 200 us; whole run_delay {sum(z[6] for z in q)/1e3:.1f} ms")
            for v, z in far[:6]: say(f'    step {z[0]} at {z[5]}: {z[1]} rows, {z[2]:.2f} ms, +{v:.2f}; run_delay {z[6]} us, forced switches {z[7]}, RAM experts {z[3]}, wait {z[4]} us')
    return [f'{name}: {x}' for x in bad]
def read(k, logs, say=print):
    bad = []; seen = set()
    for name, t in logs:
        i = next((i for i, p in enumerate(PLACES[k]) if f'MEASURED SAMETEXT {A} {p} ' in t), None)
        if i is None or i in seen: bad.append(f'{name}: no pass at a place of {k}, or the same place twice'); continue
        seen.add(i); bad += one(name, t, PLACES[k][i], ORDER[i], say)
    r = st.read(A, B, logs, say)
    if r is None: bad.append('the time comparison does not count')
    else:
        us = {a: [0, 0.] for a in (A, B)}
        for _, t in logs:
            for l in t.splitlines():
                m = st.LINE.match(l)
                if m and m[1] in us: us[m[1]][0] += int(m[5]); us[m[1]][1] += float(m[6])
        v = [1e6*us[a][0]/us[a][1] for a in (A, B)]; say(f'MEASURED {k}: {v[0]:.1f} -> {v[1]:.1f} words per second, SAME TEXT, NOT A WRITING SPEED; {st.pct(r[0]):+.1f} %, range {r[1]:+.1f} to {r[2]:+.1f} %, forecast {FC[k]:+.1f} %')
        if r[1] <= 0: bad.append(f'lower edge of the 95 % range {r[1]:+.2f} %, not above zero')
    if len(seen) != 2: bad.append(f'{len(seen)} of 2 loads: no verdict yet')
    return r, bad
def test():
    arm = {A: 26000., B: 21000.}
    def log(k, i, f=lambda a, n: 1., cut='', bits='PASS', cards='PASS', forced=4, kern=" (today's switches against new)"):
        p = PLACES[k][i]; o = ['DERIVED two sizes of slots: 64 of 4546560 bytes and 124 of 2498560 bytes on cards 0 and 2', f'MEASURED SPEC-SLOTS plain {p}: usable 36 per card of 188 188 188 in card memory, x', f'MEASURED SPEC-CARDS plain {p}: 0 areas differ behind the last step at 1, 20 ms PASS']
        for n, a in enumerate(ORDER[i]):
            u = arm[a]*f(a, n)
            o += [f'SPEC STEP {a}-sametext {p} s={s} rows={2+s%3} keep=1 wall={(u/1e3+(5 if s == 7 else 0)):.2f}ms target=20.00ms eng=0.1ms(pf=0) eng_kb=1 drv_wait=0ms drv_kb=0 drv_busy=1% ram=7 ram_wait=900us drafted=2 at=06:00:0{s%10}.000001 run_delay={400 if s == 7 else 2}us forced=0' for s in range(1, 81)]
            o += [f'SPEC DIAG {a}-sametext {p}: x opt_m1=0x{MASK[a][0]} opt_m6=0x{MASK[a][1]} ordered=1', f'MEASURED SPEC-SLOTS {a} {p}: usable {36 if a == A else 188} per card of 188 188 188 in card memory, x',
                  f'MEASURED SPEC-CARDS {a} {p}: 0 areas differ behind the last step at 1, 20 ms {cards}', f'MEASURED SAMETEXT {a} {p} pass={n+1} text=ab words=191 us={80*u:.1f} steps=80 offered=120 taken=111 forced={forced} share=2% limit=5% {"COUNTS" if forced < 10 else "REFUSED"} | time for a given text, NOT a writing speed']
        o += [f'MEASURED SPEC-SLOTBITS steps-of-{a} {p}: with 36 and with 188 slots{kern}, 191 of 191 logit rows compared, first other bits at {0 if bits == "PASS" else 9} (0 = none) {bits}' for a in (A, B)]
        o += [f'CSAROWS active card={r} x' for r in range(3)]+[f'DENSEP8 active card={r} rows={m}' for r in range(3) for m in (1, 2, 3)]+['IDXSCAN active rows=6', 'GU_DEAL ran launches=5', 'DOWN_TOKS ran launches=5']
        o += [f'MEASURED SPEC-SLOTTIE {B} against {A} {p} token 46 1 and 2: NEAR TIE | largest logit difference plain/draft 1.0, plain/plain 0.0000, relL2 plain/draft 5.196e-02, plain row: margin top1-top2 0.02, x',
              'MEASURED SPEC-MEMORY lowest: 479920128 bytes left under 31.5 GiB, card 0 at x, 21 readings, 0 failed, limit 67108864: PASS', 'MEASURED phase work_s=170.0']
        return '\n'.join(x for x in o if not cut or not re.search(cut, x))
    def go(k='1m', one=False, **q):
        out = []; r, bad = read(k, [(f'l{i}', log(k, i, **q)) for i in range(1 if one else 2)], lambda *x: out.append(' '.join(x))); return r, bad, '\n'.join(out)
    r, bad, out = go(); assert not bad and abs(st.pct(r[0])-23.81) < .05 and 'NOT A WRITING SPEED' in out and '+5.00; run_delay 400 us' in out and '1 slow ones' in out and 'relL2 0.052' in out, (bad, out)
    for k in PLACES: assert not go(k)[1]
    noisy = lambda a, n: 1+(.2 if a == B and n in (1, 3) else 0)*1.6; assert any('not above zero' in x for x in go(f=noisy)[1])
    assert any('1 of 2 loads' in x for x in go(one=True)[1])
    for q in (dict(bits='FAIL'), dict(cards='FAIL'), dict(forced=12), dict(kern=''), dict(cut='SPEC-SLOTBITS steps-of-dspark-lazy-prune-new'), dict(cut='SPEC-MEMORY'), dict(cut='two sizes'), dict(cut='DENSEP8 active card=1'), dict(cut='IDXSCAN'),
              dict(cut='phase work_s'), dict(cut='SPEC DIAG .*new'), dict(cut='SPEC-SLOTS .*new'), dict(cut='SPEC-CARDS plain'), dict(cut='pass=6')): assert go(**q)[1], q
    t = [log('1m', 0), log('1m', 1)]; same = read('1m', [('a', t[0]), ('b', t[0])], lambda *_: None)[1]; assert any('same place twice' in x for x in same)
    late = read('1m', [('a', t[0]+f'\nSPEC LONG no time for the margins of the forced words of x at y'), ('b', t[1])], lambda *_: None)[1]; assert not late
    assert read('1m', [('a', t[0]+f'\nSPEC LONG no time for the bit comparison of x at y'), ('b', t[1])], lambda *_: None)[1]; print('PASS combined_read')
if __name__ == '__main__':
    if sys.argv[1:] == ['test']: test(); sys.exit()
    if len(sys.argv) < 3 or sys.argv[1] not in PLACES: sys.exit(__doc__)
    _, bad = read(sys.argv[1], [(f.split('/')[-1], open(f, errors='replace').read()) for f in sys.argv[2:]])
    print('REFUTED, NOT DECIDED OR INCOMPLETE: '+'; '.join(bad) if bad else 'KEPT: ALL RULES HOLD, for these two places of one prose text'); sys.exit(bool(bad))
