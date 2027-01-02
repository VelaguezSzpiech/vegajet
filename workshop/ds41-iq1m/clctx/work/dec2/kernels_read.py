#!/usr/bin/env python3
"""kernels_read.py 12k|1m LOG [LOG] | test : reading rules of kernels.sh, fixed on 26 Dec 2026 before any run. Exit 1 = refuted, not decided or incomplete.
KEPT = the lower edge of the 95 % range of the time gain over the pairs is above zero, AND at every place the own steps of the old arm and of the new arm give all 191 logit rows bit for bit with both sets of switches,
AND every pass ran with the switches of its arm, AND the new kernels ran where they belong (kernels() of combined_read.py) and no p8 matrix was used, AND no pass has more than 5 % forced words, AND the run ended.
FORECAST before the run (DERIVED, forecast.py): 12k +3.7 % (951 us per step), 1m +8.7 % (2,222 us per step), same steps in both arms. Reported, decides nothing. NOT a writing speed."""
import re, sys
sys.path.insert(0, '/srv/dev-bulk/builds/ds41-iq1m-clctx/dec2/tools'); import iq_sametext_read as st; import kernels_base as kb
A, B = 'dspark-lazy-prune', 'dspark-lazy-prune-new'; kb.B = B; FC = {'12k': 3.7, '1m': 8.7}
MASK = {A: ('2000df597ffa', '20005f5b5ffa'), B: ('7422000df597ffa', '476228125f5b5ffa')}
WANT = {'12k': {'p12k_on@12480': [A,B,B,A,A,B], 'p12k_on@12672': [A,B,B,A,A,B]}, '1m': {'p1m@1047744': [A,B,B,A,A,B,B,A], 'p1m@1047936': [B,A,A,B,B,A,A,B]}}
def read(k, logs, say=print):
    bad = []; seen = set()
    for name, t in logs:
        places = [p for p in WANT[k] if f' {p} pass=' in t]
        if not places or (k == '12k' and len(places) != 2) or seen & set(places): bad.append(f'{name}: places {places}')
        if re.search('^DENSEP8 active', t, re.M): bad.append(f'{name}: p8 matrices were used')
        for p in places:
            seen.add(p); e = re.escape(p)
            got = [a for a in re.findall(rf'^MEASURED SAMETEXT (\S+) {e} pass=', t, re.M)]
            if got != WANT[k][p]: bad.append(f'{name} {p}: passes {got}')
            d = [(a, x, y) for a, x, y in re.findall(rf'^SPEC DIAG (\S+?)-sametext {e}: .*?opt_m1=0x(\w+) opt_m6=0x(\w+)', t, re.M)]
            if [x[0] for x in d] != WANT[k][p] or any((x, y) != MASK[a] for a, x, y in d if a in MASK): bad.append(f'{name} {p}: switches of the arms {d}')
            for w in ('SPEC-NEWBITS', 'SPEC-NEWBITS-OWN'):
                b = re.findall(rf'^MEASURED {w} {re.escape(B)} {e}: .*?(\d+) of (\d+) logit rows compared, first other bits at (\d+) .*? (PASS|FAIL)$', t, re.M); ok = len(b) == 1 and b[0][0] == b[0][1] and int(b[0][0]) >= 191 and b[0][2:] == ('0', 'PASS')
                say(f"{name} {p}: steps of the {'new' if w.endswith('OWN') else 'old'} arm with both sets of switches: "+(f'{b[0][0]} of {b[0][1]} logit rows, {"bit-equal" if ok else "DIFFER at "+b[0][2]}' if b else 'NOT COMPARED'))
                if not ok: bad.append(f'{name} {p}: {w} not proved')
            bad += [f'{name} {p}: {x}' for x in kb.kernels(t, p) if not x.startswith('p8 not active')]
        for x in re.findall(r'^SPEC LONG no time.*$', t, re.M): (bad.append if re.search('no time for (arm|the bit comparison)', x) else say)(f'{name}: {x}')
        for w, a, x, v in re.findall(r'^MEASURED (SPEC-(?:PAIR|TIE|SLOTTIE)) (\S+) .*?(token \d+|equal=\S+).*?(NEAR TIE|JUMP|PASS|OTHER WORD|NOT REPRODUCED)', t, re.M): say(f'{name}: {w} {a} {x}: {v}')
    r = st.read(A, B, logs, say)
    if r is None: bad.append('the time comparison does not count')
    else:
        say(f'MEASURED {k}: {st.pct(r[0]):+.1f} % on the same text, range {r[1]:+.1f} to {r[2]:+.1f} %, forecast {FC[k]:+.1f} %, NOT A WRITING SPEED')
        if r[1] <= 0: bad.append(f'lower edge of the 95 % range {r[1]:+.2f} %, not above zero')
    return r, bad
def test():
    # Made from the finished combined runs: their passes renamed to these arms, the p8 and slot parts taken out. Their numbers mean nothing here.
    C = '/srv/dev/projects/ds41-iq1m/clprefill/work/cards/comb'; q = lambda *_: None
    def make(f, p):
        t = open(C+f, errors='replace').read(); t = re.sub(r'^DENSEP8.*\n', '', t, flags=re.M).replace('dspark-lazy-prune-new-s188', B).replace('dspark-lazy-prune-s36', A)
        for a, b in (('7022000df597ffa', MASK[A][0]), ('70220005f5b5ffa', MASK[A][1]), ('87622000df597ffa', MASK[B][0]), ('c76228125f5b5ffa', MASK[B][1])): t = t.replace('=0x'+a, '=0x'+b)
        for a, w in ((A, 'SPEC-NEWBITS'), (B, 'SPEC-NEWBITS-OWN')): t = re.sub(rf'^MEASURED SPEC-SLOTBITS steps-of-{re.escape(a)} (\S+): .*?, (\d+ of .*)$', rf'MEASURED {w} {B} \1: x steps, \2', t, flags=re.M)
        return t
    a, b = make('12_a.log', 0), make('12_b.log', 0); b = b  # load b begins with new: its order is not that of kernels.sh
    WANT['12k']['p12k_on@12672'] = [B,A,A,B,B,A]; one = a+'\n'+b; r, bad = read('12k', [('t', one)], q); assert r and not bad, bad
    assert read('12k', [('t', a)], q)[1]
    for x, y in (('SPEC-NEWBITS-OWN', 'X'), (MASK[B][1], MASK[A][1]), ('MEASURED phase work_s', 'X'), ('GU_DEAL ran', 'X'), ('CSAROWS active card=0', 'X'), ('first other bits at 0', 'first other bits at 7')): assert x in one and read('12k', [('t', one.replace(x, y))], q)[1], x
    assert read('12k', [('t', one+'\nDENSEP8 active card=0 rows=1')], q)[1] and read('12k', [('t', one+'\nIDXSCAN active rows=6')], q)[1]
    m = make('1m_a.log', 0); WANT['1m']['p1m@1047744'] = [A,B,B,A,A,B]; r, bad = read('1m', [('t', m)], q); assert r and not bad, bad
    for x in ('IDXSCAN active', 'LONG_CHAIN ran'): assert read('1m', [('t', m.replace(x, 'X'))], q)[1], x
    print('PASS kernels_read')
if __name__ == '__main__':
    if sys.argv[1:] == ['test']: test(); sys.exit()
    if len(sys.argv) < 3 or sys.argv[1].rstrip('2') not in ('1m', '1') and sys.argv[1] != '12k': sys.exit(__doc__)
    _, bad = read('12k' if sys.argv[1] == '12k' else '1m', [(f.split('/')[-1], open(f, errors='replace').read()) for f in sys.argv[2:]])
    print('REFUTED, NOT DECIDED OR INCOMPLETE: '+'; '.join(bad) if bad else 'KEPT: ALL RULES HOLD, for these places of one prose text'); sys.exit(bool(bad))
