"""check.py   verdict on rp/*.log: 192 lengths x 2 ways equal, every own kernel seen in partly filled batches, planted bits caught, the old short list refused. Return code 5 is wanted: the stand-in returns zeros, so ENDS never says PASS."""
import glob, os, re, sys
D = '/srv/dev/projects/hy41-flash/split/work/ends26/'; bad = []
def need(ok, what):
    if not ok: bad.append(what)
runs = {os.path.basename(f)[:-4]: open(f, errors='replace').read() for f in sorted(glob.glob(D + 'rp/*.log'))}
def ends(s, w): return re.findall(r'^END (\d+) of 64 \(\d+ tokens\) %s against exact64: last logits equal, caches [1-9][\d.]* MB equal' % w, s, re.M)
def toks(s, w, n): return re.findall(r'^END (\d+) of 64: %s, %d tokens decoded after it, tokens and best logits equal bit by bit$' % (w, n), s, re.M)
def cover(s, w): return re.search(r'^ENDS COVER %s: %d kernels of its own, 0 never in a partly filled batch: PASS$' % (w, own[w]), s, re.M)
need(os.path.exists(D + 'rp/DONE') and len(runs) == 13, 'runs'); ways = runs.pop('ways', ''); need(re.findall(r'^rc=(\d+)', ways, re.M) == ['0'] and not re.search('FATAL|DIFFER|FAIL', ways) and len(re.findall(r'^COUNTS ', ways, re.M)) >= 5, 'all ways in turns'); dflt = runs.pop('default', ''); need(re.search(r'^WAY same8$', dflt, re.M) and ends(dflt, 'same8') == ['1', '33'] and 'FATAL' not in dflt, 'default way')
own = {'bundle': 9, 'attsmall': 7}
want = [str(x) for b in (0, 128, 1856) for x in range(b, b + 64)]
for w in own:
    a = ''.join(v for k, v in runs.items() if k.startswith('all-')); need(sorted(ends(a, w), key=int) == want, w + ': logits and caches of 192 lengths'); need(sorted(toks(a, w, 2), key=int) == want, w + ': tokens of 192 lengths')
    c = runs.get('card', ''); L = open(D + 'cardlist').read().strip().split(','); need(ends(c, w) == L and toks(c, w, 8) == L, w + ': card list')
    for k, v in runs.items():
        if k != 'short': need(cover(v, w), f'{w}: cover in run {k}')
    s = runs.get('short', ''); need(re.search(r'^ENDS COVER %s: .*: FAIL$' % w, s, re.M), w + ': the short list was not refused')
    p = runs.get('plant', ''); need(ends(p, w) == ['3', '129', '1857'], w + ': planted logit and cache bit'); need(toks(p, w, 2) == ['1', '2', '129', '1857'], w + ': planted token')
    n = {}
    for k, x in re.findall(r'^ENDS PARTLY FILLED %s (\S+): (\d+) launches' % w, a, re.M): n[k] = n.get(k, 0) + int(x)
    print(w, 'launches in partly filled batches:', ', '.join(f'{k[12:]} {x}' for k, x in n.items()))
for k, v in runs.items(): need(re.findall(r'^rc=(\d+)', v, re.M) == ['5'], 'rc in run ' + k); need('FATAL' not in v, 'FATAL in run ' + k)
for k, v in runs.items():
    need(re.search(r'^COUNTS 1[67]\d\d launches', v, re.M), 'counts in run ' + k); need(all(x == '0' for x in re.findall(r'^CHECK card \d: \d+ uploads, (\d+) outside', v, re.M)), 'upload outside, run ' + k)
print('ALL PASS' if not bad else 'NOT GOOD: ' + '; '.join(bad)); sys.exit(bool(bad))
