#!/usr/bin/env python3
"""long_verdict.py LOG: strict pass/fail for the batched-prefill-past-2048 card run.
PASS requires: engine rc handled by caller (no FATAL/DIFFER/nonzero status); one READ and one NEXT 16 line for p2112 and p4096;
p2112 NEXT 16 tokens equal the 16 recorded by tail mode (8482 587 ... 4160), READ next token = 8482;
long-batch chunk lines reached (p2112 chunk 16; p4096 chunks 16 and 31); READ times within the fixed speed rule
(p2112 <= 7000 ms, p4096 <= 14000 ms)."""
import re, sys
def fail(msg):
    print("LONG CHECK FAIL:", msg); sys.exit(1)
try: lines = open(sys.argv[1], errors='replace').read().splitlines()
except OSError as e: fail("cannot read log: %s" % e)
for l in lines:
    if 'FATAL' in l or 'DIFFER' in l or re.search(r'status=[1-9]', l): fail("bad line: " + l[:180])
EXP = [8482,587,269,4308,3625,1792,20024,101945,13,360,19866,1792,341,269,3247,4160]
def one_contains(sub, what):
    x = [l for l in lines if sub in l]
    if len(x) != 1: fail("%s lines: %d, wanted 1" % (what, len(x)))
    return x[0]
def read_line(name):
    l = one_contains("READ %s:" % name, "READ %s" % name)
    m = re.search(r'READ \S+: (\d+) tokens in ([0-9.]+) ms,.*?next token (\d+)', l)
    if not m: fail("bad READ line: " + l[:200])
    return int(m.group(1)), float(m.group(2)), int(m.group(3))
def next_tokens(name):
    l = one_contains("NEXT 16 TOKENS %s:" % name, "NEXT %s" % name)
    s = l.split(':', 1)[1].strip()
    toks = [int(x) for x in s.split()]
    if len(toks) != 16: fail("NEXT %s has %d tokens, wanted 16" % (name, len(toks)))
    return toks
n, ms2, nx = read_line("p2112")
if n != 2112: fail("p2112 READ token count %d" % n)
t2 = next_tokens("p2112")
if t2 != EXP: fail("p2112 tokens differ: got %s" % t2)
if nx != EXP[0]: fail("p2112 READ next token %d != %d" % (nx, EXP[0]))
if ms2 > 7000.0: fail("p2112 READ %.1f ms > 7000 ms (old tail 9340 ms)" % ms2)
n, ms4, nx4 = read_line("p4096")
if n != 4096: fail("p4096 READ token count %d" % n)
t4 = next_tokens("p4096")
one_contains("case p2112 chunk 16 (pos 2048..2111, real 64):", "p2112 long chunk 16")
one_contains("case p4096 chunk 16 (pos 2048..2175, real 128):", "p4096 long chunk 16")
one_contains("case p4096 chunk 31 (pos 3968..4095, real 128):", "p4096 long chunk 31")
if ms4 > 14000.0: fail("p4096 READ %.1f ms > 14000 ms" % ms4)
print("p2112: %.1f ms = %.1f tok/s, next %d, tokens %s" % (ms2, 2112e3/ms2 if ms2 else 0, nx, ' '.join(map(str,t2))))
print("p4096: %.1f ms = %.1f tok/s, next %d, tokens %s" % (ms4, 4096e3/ms4 if ms4 else 0, nx4, ' '.join(map(str,t4))))
print("LONG CHECK PASS")
