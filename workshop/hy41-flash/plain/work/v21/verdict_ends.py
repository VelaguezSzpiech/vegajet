"""verdict_ends.py LOG [29]   rule fixed before the load: seven text ends (1057 1151 129 159 191 192 193 tokens: rests 33 127 1 31 63 64 65 behind full batches of 128). Last logits, all caches of three cards and 8 decoded tokens with
their logits of rows128all (31) and rows128 (29) equal exact64 bit by bit; every kernel of the ways' own ran in a partly filled batch AND in a batch of 128 rows (counted from the lists that ran), every kind of batch behind 128 rows
was reached. Each way has its own line; speed is not told. rows128 has no kernel of its own in batches of 64 (they are same8). 29: the load without rows128all.
The first END line is 'END N (N tokens)' in this engine and 'END N of 64 (N tokens)' in ends26a.
Rests 2, 3 and 97 are not in this load: they are covered at 64 rows only (ends26a: 97, 129 to 131, 161 tokens)."""
import re, sys
CARD = ['1057', '1151', '129', '159', '191', '192', '193']
PART = dict(rows128all=9, rows128=0, bundle=9, attsmall=7)
SMALL = ['query_s', 'index_store_s', 'router_s']; ATT = ['attend_window', 'attend_window32', 'attend_sparse']; LAT = ['same_vals_window', 'same_vals_sparse']
FULL = dict(rows128all=['plan_mix', 'plan_keep'] + ATT + SMALL + LAT, rows128=['plan_mix', 'plan_keep'])
def ends(t, w, L): return re.findall(r'^END (\d+)(?: of 64)? \(\d+ tokens\) %s against exact64: last logits equal, caches [1-9][\d.]* MB equal$' % w, t, re.M) == L
def decoded(t, w, L): return re.findall(r'^END (\d+) of 64: %s, 8 tokens decoded after it, tokens and best logits equal bit by bit$' % w, t, re.M) == L
def partly(t, w): return len(re.findall(r'^ENDS PARTLY FILLED %s vj_hy41_pre_\w+: [1-9]\d* launches$' % w, t, re.M)) == PART[w] and len(re.findall(r'^ENDS COVER %s: %d kernels of its own, 0 never in a partly filled batch: PASS$' % (w, PART[w]), t, re.M)) == 1
def full(t, w): return re.findall(r'^ROWS128 RAN %s vj_hy41_pre_(\w+): [1-9]\d* launches$' % w, t, re.M) == FULL[w] and len(re.findall(r'^ROWS128 RAN %s: [1-9]\d* batches of 128 rows, %d kernels of its own, 0 never in one: PASS$' % (w, len(FULL[w])), t, re.M)) == 1
def kinds(t, w): return len(re.findall(r'^ENDS BEHIND 128 %s: [1-9]\d* partly filled, [1-9]\d* full, [1-9]\d* partly filled behind the full one: PASS$' % w, t, re.M)) == 1
def total(t, n): return len(re.findall(r'^ENDS: %d of %d lengths equal bit by bit to exact64: PASS$' % (n, n), t, re.M)) == 1
def clean(t): return 'all logits are zero' not in t and not re.search(r'FAIL|FATAL|DIFFER', t)
if __name__ == '__main__':
    t = open(sys.argv[1], errors='replace').read(); W = ('rows128',) if sys.argv[2:] == ['29'] else ('rows128all', 'rows128'); ok = True
    for w in W:
        r = [ends(t, w, CARD), decoded(t, w, CARD), partly(t, w), full(t, w), kinds(t, w)]; ok &= all(r)
        print(f'{w}: logits and caches {r[0]}, decoded tokens {r[1]}, kernels in partly filled batches {r[2]}, in batches of 128 {r[3]}, kinds behind 128 {r[4]}: ' + ('PASS' if all(r) else 'NOT PASSED'))
    ok &= total(t, 7 * len(W)) and clean(t)
    print('rests 2, 3 and 97 behind 128 rows: not run; covered at 64 rows only (ends26a: 97, 129 to 131, 161 tokens)'); print('VERDICT: ' + ('PASS' if ok else 'NOT PASSED')); sys.exit(not ok)
