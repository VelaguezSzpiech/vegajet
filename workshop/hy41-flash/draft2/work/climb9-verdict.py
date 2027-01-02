#!/usr/bin/env python3
"""climb9-verdict.py LOG [--climb81]   verdict of climb9, rules fixed before the run (RAW-RACE.md line 337): @walk8 stays only if the mean round is lower with it
in at least three of four texts AND in the mean of the texts, else OUT. Every text of every arm must have the tokens and best logits of plain decoding.
--climb81: the same reader on climb81.log (entries 1 | 2 | 5 | 6 without and with @walk8, texts code and en) against the numbers noted for that run.
Ends with 0 only if the log is complete and exact; missing arm, text, line or number: INVALID, exit code 3."""
import re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; old = '--climb81' in sys.argv; log = [a for a in sys.argv[1:] if a[:2] != '--'][0]; bad = []
def read(f):
    spec, split, bits, out, exact, cur = {}, {}, {}, {}, [], None
    L = open(f, errors='replace').read().splitlines()
    for l in L:
        if m := re.match(r'MEASURED SPEC entry (\d+) (\S+) case (\w+): (\d+) tokens in (\d+) rounds, ([\d.]+) us per token = ([\d.]+) tok/s; accepted ([\d.]+) of ([\d.]+) drafts a round; rounds with 1/2/3/4 rows: (\d+) (\d+) (\d+) (\d+);', l):
            cur = (int(m[1]), m[3]); cur in spec and bad.append(f'{cur} twice')
            spec[cur] = dict(arm=m[2], tokens=int(m[4]), rounds=int(m[5]), us=float(m[6]), toks=float(m[7]), acc=float(m[8]), rows=[int(m[i]) for i in range(10, 14)])
        elif m := re.match(r'MEASURED SPEC split, mean us a round: (\d+) = .*? verify pass (\d+)', l):
            if cur is None or cur in split: bad.append('a split line without its text')
            else: split[cur] = (int(m[1]), int(m[2]))
        elif m := re.match(r'BITS entry (\d+) case (\w+): (\d+) best logits, hash (\w+)', l): bits[int(m[1]), m[2]] = (int(m[3]), m[4])
        elif m := re.match(r'case (\w+): (\d+) tokens in, out: ([\d ]+)$', l): out.setdefault(m[1], []).append(m[3].split())
        elif m := re.match(r'EXACT case (\w+), .* (\d+) of (\d+) best logits differ', l): exact.append((m[1], int(m[2]), int(m[3])))
    return L, spec, split, bits, out, exact
L, spec, split, bits, out, exact = read(log)
P = read(HERE/'cards/texts2.log')                                    # entry 0 of texts2: plain decoding of the same four texts, MEASURED on the cards
TEXTS = ['code', 'en'] if old else ['code', 'en', 'de', 'tool']; N = 8 if old else 4
W, X = ([2, 5], [1, 6]) if old else ([0, 3], [1, 2])                 # entries with @walk8, without
want = {(e, t) for e in range(N) for t in TEXTS}
for n, d in (('SPEC line', spec), ('split line', split), ('BITS line', bits)):
    if set(d) != want: bad.append(f'{n}: missing {sorted(want-set(d))}, too many {sorted(set(d)-want)}')
for t in TEXTS:
    if len(out.get(t, [])) != N: bad.append(f'text {t}: {len(out.get(t, []))} outputs, {N} expected')
    for k, o in enumerate(out.get(t, [])):
        if not P[4].get(t) or o != P[4][t][0]: bad.append(f'text {t}, output {k}: tokens differ from plain decoding (texts2)')
    r = {(spec[e, t]['rounds'], spec[e, t]['tokens'], spec[e, t]['acc'], *spec[e, t]['rows']) for e in range(N) if (e, t) in spec}
    if len(r) != 1: bad.append(f'text {t}: rounds or drafts are not the same in all arms: {r}')
    for e in range(N):
        if (e, t) in bits and bits[e, t] != P[3].get((0, t)): bad.append(f'entry {e} {t}: best logits {bits[e, t]} are not those of plain decoding {P[3].get((0, t))}')
for e in W+X:
    for t in TEXTS:
        if (e, t) in spec and ('@walk8' in spec[e, t]['arm']) != (e in W): bad.append(f'entry {e} {t}: @walk8 is not where it should be')
if not old and len({v['arm'].replace('@walk8', '@walk') for v in spec.values()}) != 1: bad.append('the arms differ in more than @walk8')
if len(exact) != (N-1)*len(TEXTS) or any(x[1] or not x[2] for x in exact): bad.append(f'EXACT lines: {len(exact)} of {(N-1)*len(TEXTS)}, with differences {[x for x in exact if x[1]]}')
if not any(re.match(r'address check: \d+ launches PASS', l) for l in L): bad.append('no address check PASS')
if any(re.search(r'FATAL|FAULT|STOPPED|\bNaN\b|did not finish|ending the run', l) for l in L): bad.append('the log has a fault, a stop or an abort')
if not any(re.match(r'draft weights on the cards: Q8_0 only', l) for l in L) and not old: bad.append('not the build with the Q8_0 draft weights only')
if bad:
    for b in bad: print('INVALID:', b)
    sys.exit(3)
print('exact: every text of every arm has the tokens and best logits of plain decoding')
print('text  entry walk8  rounds  accepted a round  tok/s  round us  verify us')
for t in TEXTS:
    for e in range(N): s = spec[e, t]; print(f'{t:5} {e:5} {"yes" if "@walk8" in s["arm"] else "no":5} {s["rounds"]:7} {s["acc"]:17.3f} {s["toks"]:6.1f} {split[e, t][0]:9} {split[e, t][1]:10}')
mean = lambda x: sum(x)/len(x); d = {t: mean([split[e, t][0] for e in W])-mean([split[e, t][0] for e in X]) for t in TEXTS}
for t in TEXTS: print(f'@walk8 {t:5} round {d[t]:+7.1f} us (pairs {" ".join(f"{split[w, t][0]-split[x, t][0]:+d}" for w, x in zip(W, X))}), verify pass {mean([split[e, t][1] for e in W])-mean([split[e, t][1] for e in X]):+7.1f}')
low = sum(v < 0 for v in d.values()); m = mean(list(d.values()))
if old:
    ok = [split[2, t][1]-split[1, t][1] for t in TEXTS]+[split[5, t][1]-split[6, t][1] for t in TEXTS] == [-38, -35, -20, -17]
    top = {t: mean([spec[e, t]['toks'] for e in (3, 4)]) for t in TEXTS}; rd = {t: round(mean([split[e, t][0] for e in (3, 4)])) for t in TEXTS}
    ok = ok and abs(top['code']-217.7) < .06 and abs(top['en']-194.6) < .06 and abs(rd['code']-11319) < 2 and abs(rd['en']-11479) < 2
    print('whole stack', top, rd); print('READS climb81 AS NOTED' if ok else 'INVALID: does not give the numbers noted for climb81'); sys.exit(0 if ok else 3)
print(f'@walk8 lower in {low} of {len(TEXTS)} texts, mean {m:+.1f} us a round: '+('KEEP' if low >= 3 and m < 0 else 'OUT'))
for t, v in (('code', 217.7), ('en', 194.6)):                        # two loads of the same arm (texts2, climb81) differed by up to 0.3 percent
    q = mean([spec[e, t]['toks'] for e in W]); print(f'whole stack {t}: {q:.1f} tok/s, climb81 {v}: '+('REACHED (within 0.5 percent or above)' if q >= .995*v else 'NOT REACHED'))
for t, v in (('de', 175.2), ('tool', 204.8)): print(f'whole stack {t}: {mean([spec[e, t]["toks"] for e in W]):.1f} tok/s (texts2, older stack: {v}, no rule)')
