"""verdict_ends.py LOG [29]   rule fixed before the load: seven text ends (1057 1151 129 159 191 192 193 tokens: rests 33 127 1 31 63 64 65 behind full batches of 128). Last logits, all caches of three cards and 8 decoded tokens with
their logits of rows128all (31) and rows128 (29) equal exact64 bit by bit; every kernel of the ways' own ran in a partly filled batch, every kind of batch behind 128 rows was reached. Each way has its own line; speed is not told. rows128 has no kernel of its own in batches of 64 (they are same8), rows128all has nine. 29: the load without rows128all.
Rests 2, 3 and 97 are not in this load: they are covered at 64 rows only (ends26a: 97, 129 to 131, 161 tokens)."""
import re, sys
t = open(sys.argv[1], errors='replace').read(); L = ['1057', '1151', '129', '159', '191', '192', '193']; all_ok = True; W = ('rows128',) if sys.argv[2:] == ['29'] else ('rows128all', 'rows128')
for w in W:
    a = re.findall(r'^END (\d+) of 64 \(\d+ tokens\) %s against exact64: last logits equal, caches [1-9][\d.]* MB equal$' % w, t, re.M) == L
    b = re.findall(r'^END (\d+) of 64: %s, 8 tokens decoded after it, tokens and best logits equal bit by bit$' % w, t, re.M) == L
    c = bool(re.search(r'^ENDS COVER %s: %d kernels of its own, 0 never in a partly filled batch: PASS$' % (w, 9 if w == 'rows128all' else 0), t, re.M))
    d = bool(re.search(r'^ENDS BEHIND 128 %s: [1-9]\d* partly filled, [1-9]\d* full, [1-9]\d* partly filled behind the full one: PASS$' % w, t, re.M))
    print(f'{w}: logits and caches {a}, decoded tokens {b}, kernels {c}, kinds {d}: ' + ('PASS' if a and b and c and d else 'NOT PASSED')); all_ok &= a and b and c and d
all_ok &= bool(re.search(r'^ENDS: %d of %d lengths equal bit by bit to exact64: PASS$' % (7 * len(W), 7 * len(W)), t, re.M)) and 'all logits are zero' not in t and not re.search(r'FAIL|FATAL|DIFFER', t)
print('rests 2, 3 and 97 behind 128 rows: not run; covered at 64 rows only (ends26a: 97, 129 to 131, 161 tokens)'); print('VERDICT: ' + ('PASS' if all_ok else 'NOT PASSED')); sys.exit(not all_ok)
