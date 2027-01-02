#!/usr/bin/env python3
"""tl.py TRACE ROWS LAYER [STEPINDEX]: all launches of one layer on three cards on one clock, us from first launch of the layer."""
import sys,runpy,io,contextlib
f,rows,lay=sys.argv[1],sys.argv[2],int(sys.argv[3]); ix=int(sys.argv[4]) if len(sys.argv)>4 else 0
sys.argv=['c',f,rows,'--arm','0','--top','1','--near',sys.argv[5] if len(sys.argv)>5 else ('12.065' if rows=='1' else '32.7')]
with contextlib.redirect_stdout(io.StringIO()): G=runpy.run_path('/srv/dev/projects/ds41-iq1m/clmri/src/tools/vj_step_crit.py')
(T,_,_,_),M,marks,Q=G['res'][ix]
L=[k for r in Q for k in Q[r] if k.s is not None and k.layer==lay]; z=min(k.s for k in L)
for k in sorted(L,key=lambda k:k.s): print(f'{k.s-z:8.2f} {k.e-z:8.2f} {k.e-k.s:7.2f}  '+'                              '*k.r+f'{k.n} [{k.part[0]}{"" if k.hdr>>8&1 else " nobar"}]')
