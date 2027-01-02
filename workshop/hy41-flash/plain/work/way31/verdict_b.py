"""verdict_b.py LOG   corrected copy of verdict.py for rows128all1920a, written AFTER that run; verdict.py and its OUT stay as they are. Bits, speed and the line of 30 us are unchanged.
Only the demand on the names is new: verdict.py wanted a LATENTS line of a position that is not 0. On the cards that line comes only from the list for kernel names, always position 0, so no card log could fulfil it.
Now: in one block the five lines of a way with 128 rows AND the weighted latents (check_latents is silent when same_latents is off), and module vals_same loaded on three cards. This shows that the switch was on. That no list
from position 128 on had another kernel follows from the code (prefill_list checks every list before it is launched, a wrong one ends the program with FATAL), not from a count in this log."""
import re, sys
t = open(sys.argv[1], errors='replace').read(); P = {}; D = ('forwards', 'backwards'); A = ('exact64', 'rows128', 'rows128all')
for w, d, v in re.findall(r'^PASS PART (\w+) round \d+ (forwards|backwards) cards us/tok per 128 positions: ([\d. ]+)', t, re.M):
    x = [float(a) for a in v.split()]; assert len(x) == 15 and (w, d) not in P, (w, d, len(x)); P[w, d] = sum(x) / 15
one = lambda p: len(re.findall(p, t, re.M)) == 1
block = one(r"^ROWS128 128 rows from 0: plans mixed 18, kept 23, latents 42 and 42 other products with the pieces of 64 rows\nATTEND position 0: 30 window layers with 16 tokens, 0 with 32, 12 sparse with 16\n"
    r"SMALL 1: query norm 42, index store 12, top 16 41, plan 41 launches checked, 136 in all\nLATENTS position 0: 0 window and 0 sparse layers in the new kernel, 42 in today's\nCOUNTS 1674 launches, every name of every layer in the wanted number$")
mod = len(re.findall(r'hsaco manifest ok: \(\S+/vj_hy41_prefill_vals_same\.hsaco, fc6a2c2027ff5a0f', t)) == 3
print(f'new forms: block of way 31 {block}, module vals_same on three cards {mod}')
if any((w, d) not in P for w in A for d in D): print('VERDICT B: INCOMPLETE, not a run of ' + ', '.join(A)); sys.exit(1)
bits = [one(r'^ARM %s round %d: last logits equal bit by bit, largest difference 0$' % (w, r)) for w in A for r in (0, 1)] + [one(r'^ARM %s caches of 1920 positions, 42 layers, three cards, [1-9][\d.]* MB: equal bit by bit$' % w) for w in A[1:]] + [one(r'^TURNS %s: 2 of 2 passes$' % w) for w in A]
for (w, d), v in sorted(P.items()): print(f'{w:11s}{d:10s}{v:8.1f} us a token {1e6 / v:6.1f} tok/s MEASURED' + (f'   saved {P["rows128", d] - v:6.1f}' if w == A[2] else ''))
s = [P['rows128', d] - P['rows128all', d] for d in D]; same = all(bits) and 'all logits are zero' not in t and not re.search('FAIL|FATAL|DIFFER', t); ok = same and block and mod and min(s) >= 30
print(f'VERDICT B: bits {"equal" if same else "NOT PROVEN EQUAL " + str(bits)}, new forms {"shown" if block and mod else "NOT SHOWN"}, saved {s[0]:.1f} / {s[1]:.1f}, line 30: ' + ('KEEP' if ok else 'OUT')); sys.exit(not ok)
