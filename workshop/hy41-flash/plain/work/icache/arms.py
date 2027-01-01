"""arms.py   placement of out and lin_in4_t in every list of the coming run one1, misses per window layer"""
from ic import *
import os
W=lambda core,qk,last,fo,g,d,in4:[in4,qk,core,'vj_hy41_q8s_val_t','vj_hy41_q8s_one_l16','vj_hy41_site4_send64_mix',last,g,d,fo,'vj_hy41_site4_send64_mix']
for n in('base','place','t2last','t2out','t2qk','gate1','in16','downsl','core2','raw8','good'):
    it=pack(E+f'eng16/one-{n}.txt'); at,end=layout(it); has=lambda *k:next(x for x in k if x in at)
    L=[(3,k,'') for k in W(has('vj_hy41_core2_win','vj_hy41_lin_query'),has('vj_hy41_lin_qk_t','vj_hy41_lin_qk'),has('vj_hy41_split_last_t','vj_hy41_split_last'),has('vj_hy41_q8_row1_nb8_t','vj_hy41_q8_row1_nb8'),has('vj_hy41_gu_s64_sl_21','vj_hy41_gu_s64_21'),has('vj_hy41_down_sl_23','vj_hy41_down_x64_23'),has('vj_hy41_lin_in4_t','vj_hy41_lin_in16'))]
    m=walk(L,at); o='vj_hy41_q8s_one_l16'; i=L[0][1]
    print('%-8s out at %6d = set %3d, misses %3d of 127 | %s set %3d misses %3d | a window layer: %4d of %4d lines'%(n,at[o],at[o]//64%128,m[4],i[8:],at[i]//64%128,m[0],sum(m),sum((SZ[k]+63)//64 for _,k,_ in L)))
