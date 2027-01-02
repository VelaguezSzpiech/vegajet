"""verdict.py a|b LOG   rule fixed before the load (way 29 rows128, text ends): for every length of the list last logits, all caches and 8 decoded tokens with their logits equal exact64 bit by bit, and the run itself has counted 64 rows
behind a batch of 128 partly filled, full, and partly filled behind the full one, as often as the list says. Way 29 is approved only when a and b both pass; every rest is then there early and late. One different bit: OUT until the cause is found."""
import re, sys, os
W = os.path.dirname(os.path.abspath(__file__)); which = sys.argv[1].upper(); E = {k: [int(x) for x in v.split(',')] for k, v in re.findall(r'^ENDS_([AB])=([\d,]+)$', open(W + '/ends.sh').read(), re.M)}; L = E[which]
t = open(sys.argv[2], errors='replace').read(); bad = []
def need(ok, what):
    if not ok: bad.append(what)
R = [1, 2, 3, 31, 33, 63, 64, 65, 97, 127]; early = sorted(n - 128 for n in E['A'] + E['B'] if n < 256); late = sorted(n % 128 for n in E['A'] + E['B'] if n > 1024); need(early == R and late == R, 'the lists do not hold every rest once early and once late')
need(re.findall(r'^END (\d+) \((\d+) tokens\) rows128 against exact64: last logits equal, caches [1-9][\d.]* MB equal$', t, re.M) == [(str(n), str(n)) for n in L], 'logits and caches of all lengths')
need([int(x) for x in re.findall(r'^END (\d+)[^\n]*: 8 tokens decoded after it, tokens and best logits equal bit by bit$', t, re.M)] == L, 'decoded tokens of all lengths')
r = [n % 128 for n in L]; want = (sum(0 < x < 64 for x in r), sum(x >= 64 for x in r), sum(x > 64 for x in r)); m = re.search(r'^ENDS COVER rows128: behind a batch of 128 rows (\d+) partly filled, (\d+) full, (\d+) partly filled behind the full one: PASS$', t, re.M)
need(m and tuple(map(int, m.groups())) == want, f'cover, wanted {want}'); need(re.search(r'^ENDS: %d of %d lengths equal bit by bit to exact64: PASS$' % (len(L), len(L)), t, re.M), 'ENDS line'); need(not re.search(r'FAIL|FATAL|DIFFER|all logits are zero', t), 'an error in the log')
print(f'{len(L)} lengths, 64 rows behind 128: partly filled, full, partly filled behind it = {m.groups() if m else None}'); print(f'VERDICT ends {which}: ' + ('PASS' if not bad else 'NOT PASSED: ' + ', '.join(bad))); sys.exit(bool(bad))
