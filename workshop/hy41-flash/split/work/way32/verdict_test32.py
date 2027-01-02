"""verdict_test32.py   tests both verdicts on lines engines printed. Real card logs of other runs must be refused. The replay logs of this build have zero logits: only the remarks about that are turned into the other branch of the same print
statements; then they must pass, and each needed line removed, each count set to 0 and each added failure must be noticed. The speed verdict: real card lines of rows128all1920a with the names moved one way on."""
import re, subprocess, sys, tempfile
bad = 0; C = '/srv/dev/projects/hy41-flash/plain/work/cards/'; Z = ' (all logits are zero: stand-in without cards)'
def need(n, ok):
    global bad; bad += not ok; print(('ok  ' if ok else 'BAD ') + n)
def run(s, t, *a):
    with tempfile.NamedTemporaryFile('w', suffix='.log') as f: f.write(t); f.flush(); return subprocess.run([sys.executable, '-B', s, f.name, *a], capture_output=True, text=True)
rd = lambda f: open(f, errors='replace').read()
for p in 'ABC':
    J = lambda t: run('verdict_ends32.py', t, p).returncode == 0; t = rd(f'rp/ends{p}.log'); n = len(open(f'ends{p}').read().split(',')); need(f'{p}: raw replay refused', not J(t)); need(f'{p}: rows-ends31a refused', not J(rd(C + 'rows-ends31a.log')))
    assert t.count(Z) == n and t.count(f'ENDS: 0 of {n} lengths equal bit by bit to exact64: FAIL') == 1; g = t.replace(Z, '').replace(f'ENDS: 0 of {n} lengths equal bit by bit to exact64: FAIL', f'ENDS: {n} of {n} lengths equal bit by bit to exact64: PASS'); need(f'{p}: passes', J(g))
    L = [x for x in g.split('\n') if re.match(r'(END|ENDS|ROWS256 RAN)\b', x)]; miss = [x for x in L if J(g.replace(x + '\n', '', 1))]; need(f'{p}: each of {len(L)} lines removed is noticed', len(L) > 25 and not miss); [print('    ' + x) for x in miss]
    N = [x for x in L if re.search(r': [1-9]\d* launches$', x)]; need(f'{p}: each of {len(N)} counts at 0 is noticed', len(N) == 19 and not any(J(g.replace(x, re.sub(r': \d+ launches$', ': 0 launches', x), 1)) for x in N))
    need(f'{p}: other load refused', run('verdict_ends32.py', g, 'ABC'['ABC'.index(p) - 1]).returncode == 1)
    for x in ('FATAL: x', 'last logits DIFFER: FAIL', Z): need(f'{p}: added "{x.strip()}" is noticed', not J(g + x + '\n'))
S = lambda t: run('verdict32.py', t); r = rd(C + 'rows128all1920a.log')
for f in ('rows128all1920a', 'rows1920a', 'rows-ends31a'): need(f'speed: {f} refused', S(rd(C + f + '.log')).returncode == 1)
need('speed: replay of the arms refused', S(rd('rp/arms1920.log')).returncode == 1)
own = [x for x in rd('rp/arms1920.log').split('\n') if re.match(r'ROWS(128|256) RAN', x)]; need('replay has the counts of both ways', len(own) == 22)
g = re.sub(r'\brows128all\b', 'rows256', r); g = re.sub(r'\brows128\b', 'rows128all', g) + '\n' + '\n'.join(own) + '\n'; o = S(g); need('speed: real lines of a gain of 82, moved one way on: KEEP', o.returncode == 0 and 'saved 81.6 / 83.0' in o.stdout)
for a, b, n in ((r'(PASS SPEED rows256 round 1 backwards .*cards )[\d.]+', r'\g<1>1900.00', 'gain of 27 one way'), (r'ARM rows256 round 1: last logits equal bit by bit', 'ARM rows256 round 1: last logits differ', 'logits'), (r'ARM rows256 caches.*\n', '', 'caches'), (r'ROWS256 RAN rows256: 14', 'ROWS256 RAN rows256: 13', 'number of batches'), (r'TURNS rows256: 2 of 2', 'TURNS rows256: 1 of 2', 'pass missing')):
    h, k = re.subn(a, b, g); need(f'speed: {n}: OUT', k == 1 and S(h).returncode == 1)
print('VERDICT TEST ' + ('PASS' if not bad else f'BAD {bad}')); sys.exit(bool(bad))
