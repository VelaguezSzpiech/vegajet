#!/usr/bin/env python3
"""rows8-verdict.py LOG [--selftest]
Verdict of the @rows8 card run on edits.i32 (eng34, base 1e9e7784).
Hard rule: the committed text and the best logits of every position must be
exactly those of plain decoding (reference cards/base12a.log entry 0, same
release build 1e9e7784; and entry 0 of this log). @rows8 must stay default off
if it is not faster; KEEP only if mean tok/s rises by at least 1.0 %.
Exit 0 = exact and KEEP, 4 = exact but OUT (keep off), 3 = INVALID."""
import re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
REF = HERE.parent / 'cards/base12a.log'
REF_HASH = '0540d1cad8cc75a3'
def read(f):
    L = open(f, errors='replace').read().splitlines()
    spec, out, bits, exact, rows8, addr = {}, {}, {}, [], [], []
    cur = None
    for l in L:
        if m := re.match(r'MEASURED SPEC entry (\d+) (\S+) case (\w+): (\d+) tokens in (\d+) rounds, ([\d.]+) us per token = ([\d.]+) tok/s; accepted ([\d.]+) of ([\d.]+) drafts a round; rounds with 1/2/3/4 rows: (\d+) (\d+) (\d+) (\d+);', l):
            cur = (int(m[1]), m[3]); spec[cur] = dict(arm=m[2], tokens=int(m[4]), rounds=int(m[5]), us=float(m[6]), toks=float(m[7]), acc=float(m[8]), rows=[int(m[i]) for i in range(10, 14)])
        elif m := re.match(r'MEASURED SPEC8 entry (\d+) case (\w+): rounds with 5/6/7/8 rows: (\d+) (\d+) (\d+) (\d+);', l):
            rows8.append((int(m[1]), m[2], [int(m[i]) for i in range(3, 7)]))
        elif m := re.match(r'BITS entry (\d+) case (\w+): (\d+) best logits, hash (\w+)', l): bits[int(m[1]), m[2]] = (int(m[3]), m[4])
        elif m := re.match(r'case (\w+): (\d+) tokens in, out: ([\d ]+)$', l): out.setdefault(m[1], []).append(m[3].split())
        elif m := re.match(r'EXACT case (\w+), .* (\d+) of (\d+) best logits differ', l): exact.append((m[1], int(m[2]), int(m[3])))
        elif m := re.match(r'address check: (\d+) launches PASS', l): addr.append(int(m[1]))
        elif m := re.match(r'MEASURED ROWS8 first 8-row pass at position \d+: (\d+) launches per card', l): rows8.append(('launches', int(m[1])))
    return L, spec, out, bits, exact, rows8, addr
def selftest():
    # verdict on the real reference log (one arm, no rows8): must be INVALID, not a crash
    L, spec, out, bits, exact, rows8, addr = read(REF)
    assert (0, 'edits') in spec and len(out.get('edits', [])) >= 1 and bits.get((0, 'edits'), (0, ''))[1] == REF_HASH
    return 0
if '--selftest' in sys.argv:
    sys.exit(selftest())
log = [a for a in sys.argv[1:] if a[:2] != '--'][0]
L, spec, out, bits, exact, rows8, addr = read(log)
_, _, refout, refbits, _, _, _ = read(REF)
bad = []
if (0, 'edits') not in spec or (1, 'edits') not in spec: bad.append('need entry 0 (plain arm) and entry 1 (@rows8 arm) on edits')
if len(out.get('edits', [])) != 2: bad.append(f"edits outputs: {len(out.get('edits', []))}, expected 2")
elif len(refout.get('edits', [])) != 1: bad.append('reference edits output missing')
else:
    ref = refout['edits'][0]
    for i, o in enumerate(out['edits']):
        if o != ref: bad.append(f'entry {i}: tokens differ from plain decoding (base12a)')
for e in range(2):
    b = bits.get((e, 'edits'))
    if not b: bad.append(f'entry {e}: no BITS line')
    elif b[1] != REF_HASH or b != refbits.get((0, 'edits')): bad.append(f'entry {e}: best logits hash {b} is not plain {refbits.get((0, "edits"))}')
if len(exact) != 1 or exact[0][0] != 'edits' or exact[0][1] != 0 or exact[0][2] != 2277: bad.append(f'EXACT line: {exact} (need 0 of 2277)')
if not any(n > 0 for n in addr): bad.append('no address check PASS')
if any(re.search(r'FATAL|FAULT|STOPPED|\bNaN\b|did not finish|ending the run|CRASH', l) for l in L): bad.append('the log has a fault, a stop or an abort')
r8 = [x for x in rows8 if x[0] == 1 and x[1] == 'edits']
if not r8 or r8[0][2][3] == 0: bad.append('no 8-row round reached in entry 1')
ln = [x[1] for x in rows8 if x[0] == 'launches']
if not ln: bad.append('no launch count line')
elif ln[0] > 1984: bad.append(f'{ln[0]} launches per card exceeds 1984 per un-flushed window')
if bad:
    for b in bad: print('INVALID:', b)
    sys.exit(3)
a, b = spec[0, 'edits'], spec[1, 'edits']
d = 100.0 * (b['toks'] / a['toks'] - 1.0)
print('exact: entry 1 tokens and 2277 best logits equals plain decoding (base12a hash) and entry 0')
print(f"plain  entry 0: {a['toks']:.1f} tok/s, {a['rounds']} rounds, {a['us']:.0f} us/token")
print(f"@rows8 entry 1: {b['toks']:.1f} tok/s, {b['rounds']} rounds, {b['us']:.0f} us/token, rounds 5/6/7/8 rows {r8[0][2]}, launches/card {ln[0] if ln else 0}")
print(f"speed change {d:+.2f} %: " + ('KEEP' if d >= 1.0 else 'OUT (keep @rows8 off)'))
sys.exit(0 if d >= 1.0 else 4)
