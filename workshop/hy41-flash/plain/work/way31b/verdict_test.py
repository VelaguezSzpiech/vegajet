"""verdict_test.py   tests verdict_ends.py on lines that the engine printed, none invented. A: every pattern that ends26a (cards) can hold matches there. B: the replay logs of this build (rp/endscard.log, rp/ends29.log) in the
card list; the stand-in has zero logits, so only its two remarks about that are turned into the other branch of the same print statements (engine: live > 0; ok). C: one line changed or removed at a time must fail."""
import re, subprocess, sys, tempfile
import verdict_ends as v
bad = 0
def need(name, ok):
    global bad; bad += not ok; print(('ok  ' if ok else 'BAD ') + name)
c = open('/srv/dev/projects/hy41-flash/split/work/cards/ends26a.log', errors='replace').read(); L = ['1', '33', '63', '129', '130', '131', '159', '161', '190', '191', '1887']
for w in ('bundle', 'attsmall'):
    need(f'ends26a {w}: logits and caches', v.ends(c, w, L)); need(f'ends26a {w}: decoded', v.decoded(c, w, L)); need(f'ends26a {w}: partly filled', v.partly(c, w))
need('ends26a: total 22', v.total(c, 22)); need('ends26a: clean', v.clean(c))
src = open('/srv/dev-bulk/builds/hy41/plain/way31b/tools/hy41_prefill_engine.cpp').read()
Z = ' (all logits are zero: stand-in without cards)'; need('print code has both branches', f'live > 0 ? "" : "{Z}"' in src and 'end_ok, all, ok ? "PASS" : "FAIL"' in src)
def judge(t, *a):
    with tempfile.NamedTemporaryFile('w', suffix='.log') as f: f.write(t); f.flush(); return subprocess.run([sys.executable, '-B', 'verdict_ends.py', f.name, *a], capture_output=True, text=True).returncode == 0
def card(name, n):
    t = open(name, errors='replace').read(); need(f'{name}: raw replay is refused', not judge(t, *(['29'] if n == 7 else [])))
    assert t.count(Z) == n and t.count(f'ENDS: 0 of {n} lengths equal bit by bit to exact64: FAIL') == 1; return t.replace(Z, '').replace(f'ENDS: 0 of {n} lengths equal bit by bit to exact64: FAIL', f'ENDS: {n} of {n} lengths equal bit by bit to exact64: PASS')
g = card('rp/endscard.log', 14); need('both ways: passes', judge(g)); a = card('rp/ends29.log', 7); need('way 29 alone: passes', judge(a, '29')); need('way 29 alone is not way 31', not judge(a)); need('ends26a is no run of 31 or 29', not judge(c))
for w in ('rows128all', 'rows128'):
    lines = [x for x in g.split('\n') if re.match(r'(END|ENDS|ROWS128 RAN)\b.*\b%s\b' % w, x)]; kinds = {}
    for x in lines: kinds.setdefault(re.sub(r'\d+', '#', x), x)
    miss = [x for x in lines if judge(g.replace(x + '\n', '', 1))]; need(f'{w}: each of {len(lines)} lines removed is noticed', len(lines) > 15 and not miss); [print('    not noticed: ' + x) for x in miss]
    counts = [x for x in lines if re.search(r': [1-9]\d* launches$', x)]; miss = [x for x in counts if judge(g.replace(x, re.sub(r': \d+ launches$', ': 0 launches', x), 1))]; need(f'{w}: each of {len(counts)} counts set to 0 is noticed', bool(counts) and not miss)
for x in ('FATAL: x', 'last logits DIFFER: FAIL', Z): need(f'added "{x.strip()}" is noticed', not judge(g + x + '\n'))
print('VERDICT TEST ' + ('PASS' if not bad else f'BAD {bad}')); sys.exit(bool(bad))
