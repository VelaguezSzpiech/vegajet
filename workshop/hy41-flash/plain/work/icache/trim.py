"""trim.py   code lists whose out and ffn_out fetch only the site that follows them; everything else as it was"""
import sys
from ic import *
P='/srv/dev-bulk/builds/hy41/plain/icache/lists/'; F=('vj_hy41_q8s_one_l16','vj_hy41_q8_row1_nb8','vj_hy41_q8_row1_nb8_t')
def cost(it,d=None): return {k:sum((SZ[k if x=='self' else x]+4095)//4096 for x in nx) for k,w,nx in it if nx}
for src,dst in(('eng16/one-base.txt','base-1t.txt'),('eng16/one-good.txt','good-1t.txt'),('eng15/pack-base137-down64.txt','down64-1t.txt'),('eng15/pack-base137-core2.txt','core2-1t.txt'),('eng15/pack-base137-downsl-gate1-core2-trips2.txt','raw8-1t.txt'),('eng15/pack-base137-downsl-gate1-core2-trips2-engram2.txt','raw8-engram2-1t.txt')):
    o=[]
    for l in open(E+src):
        w=l.split()
        if w[1] in F: assert 'vj_hy41_site4_send64_mix' in w[3].split(','); w[3]='vj_hy41_site4_send64_mix'
        o.append(' '.join(w))
    open(P+dst,'w').write('\n'.join(o)+'\n'); a,b=pack(E+src),pack(P+dst); x,y=cost(a),cost(b)
    assert [i[0] for i in a]==[i[0] for i in b]; A,_=layout(a);B,_=layout(b)
    print(dst,{k[8:]:f'{x[k]} -> {y[k]} blocks' for k in x if x[k]!=y[k]},'| kernels moved:',sum(A[k]!=B[k] for k in A),'by at most',max(abs(A[k]-B[k]) for k in A),'B')
