"""verdict_ends32.py LOG A|B|C    or    verdict_ends32.py all LOGA LOGB LOGC     rule fixed before the loads: every length of the load (files endsA, endsB, endsC): last logits, all caches of three cards and 8 decoded tokens with their logits
of rows256 equal exact64 bit by bit; every kernel of the way's own ran in a batch of 256 rows and in a partly filled one (counted from the lists that ran); every length ended in the batches its number of tokens asks for.
all: the three loads together have all seven orders behind a batch of 256, early (it starts before position 1024) and late."""
import re, sys, os
H = os.path.dirname(os.path.abspath(__file__)); FULL = ['plan_mix256', 'plan_keep256', 'attend_window', 'attend_window32', 'attend_sparse', 'query_s', 'index_store_s', 'router_s', 'same_vals_window', 'same_vals_sparse']; w = 'rows256'
def lengths(p): return open(f'{H}/ends{p}').read().strip().split(',')
def order(n): r = n % 256; return '256' + ' 128' * (r >= 128) + ' 64' * (r % 128 >= 64) + ' 64 partly' * (r % 64 > 0), n // 256 >= 5
def judge(t, p):
    L = lengths(p); want = {}
    for n in L: o, late = order(int(n)); want.setdefault(o, [0, 0])[late] += 1
    got = {a: [int(x), int(y)] for a, x, y in re.findall(r'^ENDS ORDER rows256, ([\w ]+): (\d+) early, (\d+) late$', t, re.M)}; one = lambda q: len(re.findall(q, t, re.M)) == 1
    r = dict(logits_and_caches=re.findall(r'^END (\d+) \(\d+ tokens\) rows256 against exact64: last logits equal, caches [1-9][\d.]* MB equal$', t, re.M) == L,
        decoded=re.findall(r'^END (\d+) of 64: rows256, 8 tokens decoded after it, tokens and best logits equal bit by bit$', t, re.M) == L,
        partly=len(re.findall(r'^ENDS PARTLY FILLED rows256 vj_hy41_pre_\w+: [1-9]\d* launches$', t, re.M)) == 9 and one(r'^ENDS COVER rows256: 9 kernels of its own, 0 never in a partly filled batch: PASS$'),
        full=re.findall(r'^ROWS256 RAN rows256 vj_hy41_pre_(\w+): [1-9]\d* launches$', t, re.M) == FULL and one(r'^ROWS256 RAN rows256: [1-9]\d* batches of 256 rows, 10 kernels of its own, 0 never in one: PASS$'),
        behind_128=one(r'^ENDS BEHIND 128 rows256: [1-9]\d* partly filled, [1-9]\d* full, [1-9]\d* partly filled behind the full one: PASS$'),
        orders=got == want and one(r'^ENDS ORDER rows256: %d lengths, the batches their numbers of tokens ask for: PASS$' % len(L)),
        total=one(r'^ENDS: %d of %d lengths equal bit by bit to exact64: PASS$' % (len(L), len(L))), clean='all logits are zero' not in t and not re.search('FAIL|FATAL|DIFFER', t))
    return r
if __name__ == '__main__':
    a = sys.argv[1:]; pairs = list(zip('ABC', a[1:])) if a[0] == 'all' else [(a[1], a[0])]; ok = a[0] != 'all' or len(pairs) == 3
    for p, f in pairs:
        r = judge(open(f, errors='replace').read(), p); ok &= all(r.values()); print(f'load {p}, {len(lengths(p))} lengths: ' + ', '.join(f'{k} {v}' for k, v in r.items()) + (': PASS' if all(r.values()) else ': NOT PASSED'))
    if a[0] == 'all': n = len({order(int(x)) for p in 'ABC' for x in lengths(p)}); ok &= n == 14; print(f'{n} of 14 orders, early and late')
    print('VERDICT: ' + ('PASS' if ok else 'NOT PASSED')); sys.exit(not ok)
