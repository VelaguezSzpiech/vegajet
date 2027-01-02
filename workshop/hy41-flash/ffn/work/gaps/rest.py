import io,contextlib,itertools,numpy as np
with contextlib.redirect_stdout(io.StringIO()): exec(open('parts.py').read())
def shape(parts,per=89/32):   # (tiles of 64 rows x groups of 32, cols, piece, f32)
    o=[]
    for tiles,cols,ch,f in parts:
        K=-(-cols//ch)
        for p in range(K): c=min(ch,cols-p*ch); o+=[(c*32,c*(14/16 if f else per)+60+(2*(19*K+86) if p==K-1 else 0))]*tiles
    return o
# 128 rows, MEASURED one card before (vj_hy41_prefill_dense.hip, diag1): pieces dense_pieces(128)
G=4
for n,parts,t in (('out window',[(48*G,5632,512,0)],484),('shared down',[(48*G,512,128,0)],112),('qa+gate+kv_a window',[(104*G,3072,512,0),(9*G,3072,256,0)],606),('router+rd+sh_gu',[(40*G,3072,256,0),(8*G,3072,128,1)],416)):
    for g,lab in ((4,'128 rows'),(2,'64 rows, same pieces')):
        w=shape([(a*g//4,b,c,d) for a,b,c,d in parts]); m=makespan([a+b for a,b in w]); print(f'{n:22}{lab:22} waves {len(w):5} makespan {m:6.1f}'+(f' MEASURED {t} rest {t-m:6.1f}' if g==4 else ''))
