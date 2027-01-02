#!/usr/bin/env python3
"""yard_sum.py ROWS WAY STEPS8.tsv CARDS_DIR   last step of the yardstick: the counts of the four fixed texts together. Needs one PASS of each text yard1 to yard4 by the same engine and modules.
For tokens changed without forcing and for forced ties: share of the 9^4 = 6561 ways to exchange the prefill with one of the eight nudges within each text whose sum is at least the prefill's. FAIL if one share is under 0.5 %.
CONDITION (coordinator, 2026-12-26, before any verdict): this yardstick applies only to engines whose head (last product and final norm) is shown to be unchanged against the approved form (work/head_proof.sh).
It is weak there: on the small model a head off by 5 layer limits was refused in 23 % only (30 engines). A changed head needs its own check with its own limit first.
No repeat, no second set, no other texts. yard_sum.py --check POWER.log: the same shares as the C++ test program printed."""
import itertools, re, sys
def share(x): seen = sum(t[0] for t in x); s = [sum(c) for c in itertools.product(*x)]; return sum(v >= seen for v in s) / len(s)
def main():
    if sys.argv[1] == '--check':
        run, n, bad = {}, 0, 0
        for l in open(sys.argv[2]):
            m = re.match(r'RUN (\d+) \| (.*?) \| tokens ([\d.]+) ties ([\d.]+)', l)
            if m: run[m[1], m[2]] = m[3], m[4]
            m = re.match(r'COUNT (\d+) \| (.*?) \| tokens (.*) ; ties (.*) ;', l)
            if m and (m[1], m[2]) in run and n < 60:
                n += 1; got = tuple('%.4f' % share([[int(c) for c in t.split()] for t in q.split(';')]) for q in (m[3], m[4])); bad += any(abs(float(a) - float(b)) > 1.01e-4 for a, b in zip(got, run[m[1], m[2]]))
        print('CHECK %d engines, %d differ' % (n, bad)); return int(bad or not n)
    rows, way, steps, cards = sys.argv[1:5]; tok, tie, made, remark = [], [], set(), []
    for t in ('yard1', 'yard2', 'yard3', 'yard4'):
        names = [f[3] for f in (l.rstrip('\n').split('\t') for l in open(steps)) if len(f) > 5 and f[0] == 'PASS' and f[2] == rows and f[4] == 'text-' + t and f[5] == '--' + way]
        if len(names) != 1: print('%s: %d passed runs, exactly one is needed' % (t, len(names))); return 3
        log = open('%s/%s.log' % (cards, names[0]), errors='replace').read(); y = re.findall(r'^YARD %s way %s rows %s \| tokens ([\d ]+) \| ties ([\d ]+)$' % (t, way, rows), log, re.M); by = re.findall(r'^JUDGED BY (.*)$', log, re.M)
        if len(y) != 1 or len(by) != 1 or 'PROGRAM ERROR' in log: print('%s: %d lines with counts, %d with the engine in %s' % (t, len(y), len(by), names[0])); return 3
        a, b = ([int(c) for c in q.split()] for q in y[0])
        if len(a) != 9 or len(b) != 9: print(t + ': eight nudges are needed'); return 3
        tok.append(a), tie.append(b), made.add(by[0]); r = re.findall(r'^JUDGE .* A1 remark: (.*CHANGED.*)$', log, re.M); remark += [t + ': ' + x for x in r]; print('%s %s: tokens %s | ties %s' % (t, names[0], a, b))
    if len(made) != 1: print('the four texts were not judged by one engine: ' + ' / '.join(sorted(made))); return 3
    p, q = share(tok), share(tie); ok = p >= .005 and q >= .005
    print('YARDSTICK way %s rows %s: tokens %d, share %.4f | ties %d, share %.4f | limit 0.0050: %s' % (way, rows, sum(t[0] for t in tok), p, sum(t[0] for t in tie), q, 'PASS' if ok else 'FAIL, final'))
    for x in remark: print('REMARK, belongs into every report: ' + x)
    print('Condition: valid only because the head is shown to be unchanged (head_proof.log); a changed head needs its own check.')
    print('Belongs into every report: this yardstick is more lenient at one text than the rule 128 rows failed (8 against 7 would probably have passed), and was fixed after that failure. A3 decides nothing on its own, B carries it. A1 is only a remark.')
    print('Belongs into every report: the CPU check of the kernels with real weights (emulator) covers 7 of 42 layers; the layer check on the cards covers all 42.')
    print('Belongs into every report: false alarms, SIMULATED: ' + (open(__file__.rsplit('/', 1)[0] + '/false_alarm.txt').read().strip() if '/' in __file__ else 'see false_alarm.txt'))
    return 0 if ok else 5
sys.exit(main())
