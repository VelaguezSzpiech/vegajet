#!/usr/bin/env python3
"""drafttime.py   Draft step along its longest chain, card 0, us per launch x launches.
measured: chain of whole10 best6+tail3 (draft/work/PATH_SHORT.txt, CHAIN.md), MEASURED stamps. A: three rows, BF16, serial tail. B: A + tail in halves + int8 screen head.
C: B with the products in Q8_0 on the verify step's k-row kernels (needs the owner's yes: a precision change of the DRAFT only, the text stays the same).
Sources: s = simulator (simprod.log, ffn/work/rows/sim3.log: 6.8 us + 1.0 us per MB at three rows), b = bytes over the link plus the measured rest, r = rule, m = measured."""
C3 = {'measured': 0, 'A': 1, 'B': 2, 'C': 3}
q8 = lambda mweights: 6.8+1.0*mweights*1.0625
def ar(rows): return 46*(2*rows*3072*4*4/3/6850+6)/(2*7*3072*4*4/3/6850+6)
T = [  # name, launches, measured short, measured long, A, B, C   (None in A: as measured)
 ('norms, eh_proj, fuse', 1, 85, 85, 85, 85, 25+q8(18.9), 'm/s'),
 ('norm before attention', 5, 12.6, 12.5, 11, 11, 11, 'r'),
 ('q_a + kv_a + gate', 5, 66.5, 66.5, 45, 45, q8(13.6), 's'),
 ('norm, q_b, q', 5, 39.3, 39.3, 30, 30, 4.5+q8(2.9)+9, 'r/s'),
 ('score, softmax, sum', 5, 17, 156.6, (14, 100), (14, 100), (14, 100), 'r'),
 ('value', 5, 16.3, 16.8, 10, 10, 10, 'r'),
 ('o_proj', 5, 57.5, 57.4, 32, 32, q8(8.65), 's'),
 ('sums over the cards', 10, 46, 45, ar(3), ar(3), ar(3), 'b'),
 ('post norm + ffn norm', 5, 24.4, 24.6, 14, 14, 14, 'r'),
 ('gate/up', 5, 75.1, 75, 47, 47, q8(18.9), 's'),
 ('silu', 5, 2.2, 2.2, 2.2, 2.2, 2.2, 'm'),
 ('down', 5, 46.4, 46.3, 33, 33, q8(9.44), 's'),
 ('final norm', 1, 15, 15, 13, 13, 13, 'm'),
 ('base logits, 3 slots', 1, 418, 407, 330, 215, 215, 'r / verify plan'),
 ('tail', 1, 353, 377, 353, 195, 175, 'm / r')]
def total(col, case):
    s = 0
    for t in T:
        v = t[2] if col == 'measured' and case == 'short' else t[3] if col == 'measured' else t[{'A': 4, 'B': 5, 'C': 6}[col]]
        s += t[1]*(v[case == 'long'] if isinstance(v, tuple) else v)
    return s
M = {'short': 3255, 'long': 3975}
OUT = {(c, k): total(c, k)*M[k]/total('measured', k) for c in 'ABC' for k in M}
if __name__ == '__main__':
    for k in M: print(k, 'table of the measured step', round(total('measured', k)), 'MEASURED', M[k], '| scaled by the same rest:', {c: round(OUT[c, k]) for c in 'ABC'})
    for t in T: print(f'{t[0]:26s} x{t[1]:2d} ', *(f'{(str(tuple(round(y) for y in x)) if isinstance(x, tuple) else format(x, ".1f")):>10s}' for x in t[2:7]), t[7])
