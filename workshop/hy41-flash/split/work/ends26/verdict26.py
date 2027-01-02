"""verdict26.py LOG   rule fixed before the load: 11 text ends (1, 33, 63 mean 64 + N: 65, 97, 127 tokens; 129 130 131 159 161 190 191 1887 tokens), last logits, all caches of three cards and 8 decoded tokens with their logits of bundle and attsmall equal exact64 bit by bit;
every kernel of the ways' own ran in a partly filled batch. Each way has its own line; speed is not told."""
import re, sys
t = open(sys.argv[1], errors='replace').read(); L = ['1', '33', '63', '129', '130', '131', '159', '161', '190', '191', '1887']; all_ok = True
for w, k in (('bundle', 9), ('attsmall', 7)):
    a = re.findall(r'^END (\d+) of 64 \(\d+ tokens\) %s against exact64: last logits equal, caches [1-9][\d.]* MB equal$' % w, t, re.M) == L
    b = re.findall(r'^END (\d+) of 64: %s, 8 tokens decoded after it, tokens and best logits equal bit by bit$' % w, t, re.M) == L
    c = bool(re.search(r'^ENDS COVER %s: %d kernels of its own, 0 never in a partly filled batch: PASS$' % (w, k), t, re.M))
    print(f'{w}: logits and caches {a}, decoded tokens {b}, cover {c}'); all_ok &= a and b and c
all_ok &= bool(re.search(r'^ENDS: 22 of 22 lengths equal bit by bit to exact64: PASS$', t, re.M)) and not re.search(r'FAIL|FATAL|DIFFER', t)
print('VERDICT: ' + ('PASS' if all_ok else 'NOT PASSED')); sys.exit(not all_ok)
