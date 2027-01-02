"""iso.py   the single matrices of diag1 (512 x 3072, 128 rows, card 0 MEASURED): router FP32 against kv_a Q8 in the same kernel vj_hy41_pre_diag, 2 to 24 pieces, under different address rules of level 1 and level 2.
Rule of the comparison, written before the first run: a cause counts only if ONE setting brings all eight launches within 15 % and leaves kv_a as good as before."""
import sys,run,card,struct,os,re,numpy as np,json
V=dict(model={},l1set=dict(l1_plain=1),l2ch=dict(l2_shift=2,l2_hash=0),l1l2=dict(l1_plain=1,l2_shift=2,l2_hash=0),l1l2dram=dict(l1_plain=1,l2_shift=2,l2_hash=0,chan_shift=2,chan_hash=0),l1l2h=dict(l1_plain=1,l2_shift=2,l2_hash=1),tlb=dict(tlb=32,tlb_page=12,tlb_miss=30))
M={(m[1],int(m[2])):(float(m[3])+float(m[5]))/2 for m in re.finditer(r'^B (router|kv_a) (\d+) pieces new +forwards +([\d.]+) +([\d.]+)  backwards +([\d.]+)',open('../../../split/work/cards/diag1.log',errors='replace').read(),re.M)}
def args(kind,K,stride,rows=512,cols=3072,g=4):
    f=lambda *v:list(v)+[0]*(4-len(v)); return struct.pack('<3Q4Q4Q4I4I4I4I4I4I6I',0x1010000000,0x1020000000,0x1030000000,*f(0x1000000000),*f(0x1040000000),*f(rows),*f(rows),*f(1),*f(cols//K),*f(stride),*f(kind),cols,cols,g,1,1,0),rows//64*g*K
def sim(b,n,V):
    f=run.O+'iso.%d.sim'%os.getpid(); r=card.launch(run.mods['vj_hy41_pre_diag'],'vj_hy41_pre_diag',b,(n*64,1,1),(64,1,1),run.memory(b),threads=2,dry=False,save=f); S=card.Stored(f); v=S.play(list(V.values()),threads=2); os.unlink(f); return v
if __name__=='__main__':
    print('%-22s %8s '%('','MEASURED')+' '.join('%9s'%k for k in V))
    for K in [int(x) for x in sys.argv[2:]] or (6,24,12,2):
        for n,kind,st in (('router',0,12288),('kv_a',1,3264)):
            if len(sys.argv)>1 and sys.argv[1]!=n: continue
            b,g=args(kind,K,st); v=sim(b,g,V); print('%-7s %2d pieces %4d %8.0f '%(n,K,g,M[n,K])+' '.join('%9.0f'%x['us'] for x in v),flush=True)
