#!/usr/bin/env python3
"""tail_verdict.py TAIL.LOG REF.LOG   strict pass/fail for the first tail-mode card run.
PASS requires: no FATAL / non-zero status, a READ line and the 16 NEXT tokens of the tail engine, the 16 generated
tokens of the one-row decode reference, and the two token lists equal element by element."""
import re, sys

def lines(p):
    try:
        return open(p, errors='replace').read().splitlines()
    except OSError as e:
        print("TAIL CHECK FAIL: cannot read", p, e); sys.exit(1)

t = lines(sys.argv[1]); r = lines(sys.argv[2])
bad = []
for l in t:
    if 'FATAL' in l or 'DIFFER' in l or re.search(r'status=[1-9]', l): bad.append('tail: ' + l[:160])
for l in r:
    if 'FATAL' in l or 'not idle' in l: bad.append('ref: ' + l[:160])
reads = [l for l in t if l.startswith('READ prompt:')]
nexts = [l for l in t if l.startswith('NEXT 16 TOKENS prompt:')]
case = [l for l in r if l.startswith('case prompt:')]
steps = [l for l in t if l.startswith('case prompt decode_after 63 (pos 2111')]
if len(reads) != 1: bad.append('tail READ lines: %d, wanted 1' % len(reads))
if len(nexts) != 1: bad.append('tail NEXT lines: %d, wanted 1' % len(nexts))
if len(case) != 1: bad.append('reference case lines: %d, wanted 1' % len(case))
if len(steps) != 1: bad.append('tail did not decode prompt position 2111')
tok_t = tok_r = []
if len(nexts) == 1:
    s = nexts[0].split(':', 1)[1].strip()
    tok_t = [int(x) for x in s.split()] if s else []
if len(case) == 1:
    if 'out:' not in case[0]: bad.append('reference line has no out:')
    else:
        s = case[0].split('out:', 1)[1].strip()
        tok_r = [int(x) for x in s.split()] if s else []
if len(tok_t) != 16: bad.append('tail tokens: %d, wanted 16' % len(tok_t))
if len(tok_r) != 16: bad.append('reference tokens: %d, wanted 16' % len(tok_r))
if len(tok_t) == 16 and len(tok_r) == 16:
    same = sum(a == b for a, b in zip(tok_t, tok_r))
    if same != 16: bad.append('tokens differ: %d of 16 equal; tail=%s ref=%s' % (same, tok_t, tok_r))
    print('TOKENS tail=%s' % ' '.join(map(str, tok_t)))
    print('TOKENS ref =%s' % ' '.join(map(str, tok_r)))
    # first token in the READ line must be the first generated token
    if len(reads) == 1:
        m = re.search(r'next token (\d+)', reads[0])
        if not m or int(m.group(1)) != tok_t[0]: bad.append('READ next token differs from first generated token')
if bad:
    for b in bad: print('TAIL CHECK FAIL:', b)
    sys.exit(1)
print("tail decode at pos 2111: %s" % steps[0][:180])
print("READ: %s" % reads[0][:240])
sys.exit(0)
