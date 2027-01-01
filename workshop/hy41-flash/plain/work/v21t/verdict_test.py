"""verdict_test.py   verdict_short.py on printed lines only. A: the card log rows-ends31a holds every kind of line it demands. B: the replay of this build in the card list, only the two remarks about the stand-in's zero logits turned into
the other branch of the same print statements. C: every relevant line taken out, every count set to 0, every length renamed must fail."""
import re, subprocess, sys, tempfile
import verdict_short as v
bad = 0
def need(n, ok):
    global bad; bad += not ok; print(('ok  ' if ok else 'BAD ') + n)
def judge(t):
    with tempfile.NamedTemporaryFile('w', suffix='.log') as f: f.write(t); f.flush(); return subprocess.run([sys.executable, '-B', 'verdict_short.py', f.name], capture_output=True, text=True).returncode == 0
c = open('../cards/rows-ends31a.log', errors='replace').read(); L = ['1057', '1151', '129', '159', '191', '192', '193']
for n, ok in (('logits and caches', v.ends(c) == L), ('decoded', v.decoded(c) == L), ('partly filled', v.partly(c)), ('batches of 128', v.full(c)), ('kinds', v.kinds(c)), ('total 14', v.total(c, 14)), ('no error word', v.clean(c))): need('card log rows-ends31a: ' + n, ok)
need('card log rows-ends31a has other lengths: refused', not judge(c))
Z = ' (all logits are zero: stand-in without cards)'; t = open('rp/short.log', errors='replace').read(); need('raw replay refused', not judge(t)); need('ten remarks', t.count(Z) == 10)
A = 'ENDS: 0 of 10 lengths equal bit by bit to exact64: FAIL'; need('total line', t.count(A) == 1); g = t.replace(Z, '').replace(A, A.replace('0 of 10', '10 of 10').replace('FAIL', 'PASS')); need('all ten lengths: passes', judge(g))
lines = [x for x in g.split('\n') if re.match(r'(END|ENDS|ROWS128 RAN)\b.*\brows128all\b', x) or x.startswith('ENDS:')]; need(f'each of {len(lines)} lines taken out is noticed', len(lines) == 43 and not [x for x in lines if judge(g.replace(x + '\n', '', 1))])
C = [x for x in lines if x.endswith(' launches')]; need(f'each of {len(C)} counts at 0 is noticed', len(C) == 19 and not [x for x in C if judge(g.replace(x, re.sub(r': \d+ launches', ': 0 launches', x), 1))])
E = [x for x in lines if re.match(r'END \d+ \(', x)]; need('64 + N in place of N is noticed', len(E) == 10 and not [x for x in E if judge(g.replace(x, re.sub(r'\((\d+) tokens', lambda m: f'({int(m[1]) + 64} tokens', x), 1))])
need('a length twice is noticed', not judge(g.replace(E[-1], E[-1] + '\n' + E[-1], 1))); need('a different bit is noticed', not judge(g.replace(E[-1], E[-1].replace('logits equal', 'logits DIFFER: FAIL'), 1)))
print('VERDICT TEST ' + ('PASS' if not bad else f'BAD {bad}')); sys.exit(bool(bad))
