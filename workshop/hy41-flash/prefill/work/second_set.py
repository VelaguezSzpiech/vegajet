#!/usr/bin/env python3
"""second_set.py allow FIRST ROWS TEXT whole|split|values|dense|all64   may this text get its second set of nudges? rc 0 yes, 1 no (says why)
second_set.py same FIRST NEW ROWS TEXT whole|split|values|dense|all64    set 1 in the log NEW must repeat the verdict of FIRST line by line
Rule fixed 2026-12-26 before the first run of engine_v13: FAIL only by A2 or by one limit of B (exactly one of the four), by at most a factor 1.5; A1, A3, A4, C, D and the layer check hold. One second set per text, size and way.
FIRST, NEW: names of runs in cards/. CARDS=folder, RAS=file for tests."""
import glob, os, re, sys
W = os.path.dirname(os.path.abspath(__file__)); D = os.environ.get('CARDS', W + '/cards'); RAS = os.environ.get('RAS', W + '/RAS.tsv')
def no(t): print('SECOND SET not allowed:', t); sys.exit(1)
def read(n):
    try: return open('%s/%s.log' % (D, n), errors='replace').read().split('\n')
    except OSError: no('no log ' + n)
num = r'([0-9.]+(?:e[-+]?\d+)?)'
def verdict(lines, who):
    """all lines of one judged goal, without its name; exactly one of each"""
    v = {}
    for l in lines:
        m = re.match(r'JUDGE ' + re.escape(who) + r'(?: (A1|A2|A3|A4|B|C|D) (ok|FAIL))?: (.*)', l)
        if m: v.setdefault(m[1] or 'all', []).append((m[2], m[3]))
    for k in ('A1', 'A2', 'A3', 'A4', 'B', 'C', 'D', 'all'):
        if len(v.get(k, [])) != 1: no('%s: %d lines %s, needed exactly one' % (who, len(v.get(k, [])), k))
    return {k: x[0] for k, x in v.items()}
what, first = sys.argv[1:3]; new = sys.argv[3] if what == 'same' else None; rows, text, way = sys.argv[-3:]; who = '%s way %s rows %s' % (text, way, rows); a = read(first); v = verdict(a, who)
if what == 'same':
    b = read(new); n = verdict(b, '%s set1 way %s rows %s' % (text, way, rows)); bad = [k for k in v if v[k] != n[k]]
    f = lambda x, w: [l.split('forced:', 1)[1] for l in x if l.startswith('JUDGE   %s forced:' % w)]
    if bad or f(a, who) != f(b, '%s set1 way %s rows %s' % (text, way, rows)): no('set 1 does not repeat the first run: ' + (', '.join(bad) or 'forced choices'))
    print('SECOND SET: set 1 repeats', first, 'line by line'); sys.exit(0)
if not re.fullmatch(r'v1[3-9]-[a-z0-9-]+', first): no('the first run must be of engine v13 or later')
if v['all'][1] != 'FAIL': no('the first verdict is "%s", not a plain FAIL' % v['all'][1])
ras = [l.split('\t') for l in open(RAS)] if os.path.exists(RAS) else []; r = [x for x in ras if len(x) > 4 and x[1] == first]
if len(r) != 1 or r[0][3] != 'rows=' + rows or r[0][4] != 'rc=5': no('RAS.tsv does not show one run %s with %s rows and rc 5' % (first, rows))
for k in ('A1', 'A3', 'A4', 'C', 'D'):
    if v[k][0] != 'ok': no(k + ' failed: ' + v[k][1])
if v['A2'][0] == 'ok' and v['B'][0] == 'ok': no('neither A2 nor B failed')
m = re.fullmatch(r'best tokens changed without forcing (\d+)(?: at [\d,.]+)?, largest count of the nudges (\d+)', v['A2'][1]) or no('A2 not readable')
got = [('A2', float(m[1]), float(m[2]))]
m = re.search(r'all choices equal 1, largest logit difference %s \(pos \d+\) limit %s \| caches %s \(layer -?\d+\) limit %s \| keys %s \(layer -?\d+\) limit %s$' % ((num,) * 6), v['B'][1]) or no('B not readable, or choices still differ')
got += [('B logits', float(m[1]), float(m[2])), ('B caches', float(m[3]), float(m[4])), ('B keys', float(m[5]), float(m[6]))]
over = [k for k, x, limit in got if x > limit]
if len(over) != 1: no('%d values over their limit (%s), the rule allows exactly one' % (len(over), ', '.join(over)))
for k, x, limit in got:
    if not x <= 1.5 * limit: no('%s: %g is over 1.5 x %g' % (k, x, limit))
if way != 'split':
    need = [''] + ([' with planted errors'] if text == 'de' else [])
    for n in need:
        c = [l for l in a if re.match(r'LOCAL %s rows %s%s: ' % (text, rows, n), l)]
        if len(c) != 1 or ': PASS,' not in c[0]: no('layer check%s has not passed' % n)
for f in sorted(glob.glob(D + '/*.log')):
    if any(l.startswith('SECOND SET ' + who + ':') for l in open(f, errors='replace')): no('the one second set was already judged in ' + os.path.basename(f))
print('SECOND SET allowed after %s: %s' % (first, '; '.join('%s %g, limit %g%s' % (k, x, l, ' (%.2f times)' % (x / l) if x > l else '') for k, x, l in got)))
