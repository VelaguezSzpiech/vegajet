"""Offline sensitivity analysis. Costs are assumptions in integer microseconds, not measurements."""
from fractions import Fraction as F

D = 2670
V = {2:15000, 3:18000, 6:26000}
# Tuple: number of cycles, M, neural submissions per cycle, total accepted in bin.
def rate(rows):
    n = sum(c for c, *_ in rows)
    t = n + sum(a for *_, a in rows)
    ds = sum(c*d*D for c,m,d,a in rows)
    us = ds + sum(c*V[m] for c,m,d,a in rows)
    return F(t*1000000, us), F(ds, n*1000)

def compare(name, old, new):
    a, _ = rate(old)
    b, ms = rate(new)
    print(f'{name:30} {float(a):7.2f} -> {float(b):7.2f} tok/s  {float(100*(b/a-1)):+6.2f}%  DS avg {float(ms):.3f} ms')

prose = [(100,6,1,85)]
compare('Prose, no skips', prose, [(65,2,1,35),(35,3,1,50)])
compare('Prose, 65% CPU guesses', prose, [(65,2,0,35),(35,3,1,50)])
compare('Prose, CPU guesses all miss', prose, [(65,2,0,0),(35,3,1,50)])
compare('Hard streak, steady state', [(3,6,1,0)], [(1,2,1,0),(2,2,0,0)])
code = [(100,6,1,450)]
compare('Code, high confidence', code, code)
compare('Repeat, already suffix-only', [(100,6,0,500)], [(100,6,0,500)])
compare('Code, 20 short suffix hits', [(100,6,1,400)], [(80,6,1,360),(20,3,0,40)])
print(f'Required skipped submissions: {100*(1-1000/D):.4f}% (no DLoop)')
