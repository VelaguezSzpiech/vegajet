"""verdict20.py LOG   rule fixed before the load (engine_v20, one run): the default path without a switch is same8 in all layers; the text of 1920 tokens and seven ends give the last logits, all caches and 8 decoded tokens
of exact64 bit by bit; the first token after 1920 is the one of same1920a (34102, 20.6765). Speed is told, it decides nothing (same1920a: 2289 us a token)."""
import re, sys
t = open(sys.argv[1], errors='replace').read(); L = ['0', '1', '2', '3', '31', '33', '62', '63']; bad = []
def need(ok, what):
    if not ok: bad.append(what)
need(re.search(r'^WAY same8$', t, re.M), 'default way'); need(re.search(r'^EXPERTS 41 layers checked, wide 1$', t, re.M), 'experts'); need(re.search(r'^SITES [1-9]', t, re.M), 'sites'); need(re.search(r'^PIECES', t, re.M), 'pieces')
need(re.findall(r'^END (\d+) of 64 \(\d+ tokens\) same8 against exact64: last logits equal, caches [1-9][\d.]* MB equal$', t, re.M) == L, 'logits and caches of all 8 lengths')
need(re.findall(r'^END (\d+) of 64: 8 tokens decoded after it, tokens and best logits equal bit by bit$', t, re.M) == L, 'decoded tokens of all 8 lengths')
need(len(re.findall(r'^case end0-(?:exact64|same8) decode_after 0 \(pos 1920, in_tok=\d+\): .* argmax=34102 \(20\.6765\)', t, re.M)) == 2, 'token of same1920a')
need(re.search(r'^ENDS: 8 of 8 lengths equal bit by bit to exact64: PASS$', t, re.M), 'ENDS line'); need(not re.search(r'FAIL|FATAL|DIFFER', t), 'an error in the log')
for w in ('exact64', 'same8'):
    g = [float(x) for x in re.findall(r'^case end0-%s chunk \d+ .*?: gpu ([\d.]+) us' % w, t, re.M)]
    if len(g) == 30: print(f'{w}: {sum(g) / 1920:.1f} us a token on the cards, {1920e6 / sum(g):.1f} tok/s MEASURED, one pass, information')
print('VERDICT: ' + ('PASS' if not bad else 'NOT PASSED: ' + ', '.join(bad))); sys.exit(bool(bad))
