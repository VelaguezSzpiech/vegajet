"""verdict_short.py LOG   rule fixed before the load: ten texts, each length demanded by name: exactly 2040 1985 129 64 63 33 17 3 2 1 tokens (129 again as the link to rows-ends31a). Last logits, all caches of three cards and 8 decoded
tokens with their logits of rows128all (way 31) equal exact64 bit by bit; every kernel of its own in a partly filled batch and in a batch of 128 rows, every kind behind 128 rows. One length missing, twice or different: NOT PASSED. No speed."""
import re, sys
WANT = ['2040', '1985', '129', '64', '63', '33', '17', '3', '2', '1']; W = 'rows128all'
FULL = ['plan_mix', 'plan_keep', 'attend_window', 'attend_window32', 'attend_sparse', 'query_s', 'index_store_s', 'router_s', 'same_vals_window', 'same_vals_sparse']
def ends(t):       # number and tokens of the text must agree: "END 17 (81 tokens)" would be 64 + 17
    return [n for n, k in re.findall(r'^END (\d+) \((\d+) tokens\) %s against exact64: last logits equal, caches (?!0\.0 )\d+\.\d MB equal$' % W, t, re.M) if n == k]
def decoded(t): return re.findall(r'^END (\d+) of 64: %s, 8 tokens decoded after it, tokens and best logits equal bit by bit$' % W, t, re.M)
def one(t, p): return len(re.findall(p, t, re.M)) == 1
def partly(t): return len(re.findall(r'^ENDS PARTLY FILLED %s vj_hy41_pre_\w+: [1-9]\d* launches$' % W, t, re.M)) == 9 and one(t, r'^ENDS COVER %s: 9 kernels of its own, 0 never in a partly filled batch: PASS$' % W)
def full(t): return re.findall(r'^ROWS128 RAN %s vj_hy41_pre_(\w+): [1-9]\d* launches$' % W, t, re.M) == FULL and one(t, r'^ROWS128 RAN %s: [1-9]\d* batches of 128 rows, 10 kernels of its own, 0 never in one: PASS$' % W)
def kinds(t): return one(t, r'^ENDS BEHIND 128 %s: [1-9]\d* partly filled, [1-9]\d* full, [1-9]\d* partly filled behind the full one: PASS$' % W)
def total(t, n): return one(t, r'^ENDS: %d of %d lengths equal bit by bit to exact64: PASS$' % (n, n))
def clean(t): return 'all logits are zero' not in t and not re.search(r'FAIL|FATAL|DIFFER', t)
if __name__ == '__main__':
    t = open(sys.argv[1], errors='replace').read(); e, d = ends(t), decoded(t); ok = True
    for n in WANT:
        a, b = e.count(n) == 1, d.count(n) == 1; ok &= a and b; print(f'{n:>5s} tokens: logits and caches {"equal" if a else "NOT SHOWN"}, 8 decoded tokens {"equal" if b else "NOT SHOWN"}')
    r = [e == WANT, d == WANT, partly(t), full(t), kinds(t), total(t, 10), clean(t)]; ok &= all(r)
    print('order and number of lengths %s %s, kernels in partly filled batches %s, in batches of 128 %s, kinds behind 128 %s, total %s, no error word %s' % tuple(r)); print('VERDICT: ' + ('PASS' if ok else 'NOT PASSED')); sys.exit(not ok)
