"""run.py   router+rd+sh_gu, k_b, values with their real arguments and addresses (lists of way 26 and way 31) in the kernel simulator; then the same recorded launch with single costs switched off. CPU only, card memory full of zeros (the kernels branch on the count of finished pieces only).
MEASURED beside it: mean of the same launches in trace64b (64 rows only), stamp cost taken off as in parts.py."""
import numpy as np,sys,json,os,time,collections,struct,io,contextlib
sys.path[:0]=['/srv/dev-bulk/builds/hy41/ffn/sim160/simcopy','/srv/dev/projects/hy41-flash/ffn/work/trace']; import card,isa
O='/srv/dev-bulk/builds/hy41/ffn/sim160/'; W='/srv/dev/projects/hy41-flash/ffn/work/'; M='/srv/dev-bulk/builds/hy41/ffn/engine_trace3/mod/'
mods={'vj_hy41_pre_diag':isa.Code(M+'vj_hy41_prefill_dense.hsaco'),'vj_hy41_pre_gemm_q8':isa.Code(M+'vj_hy41_prefill_gemm.hsaco')}
Z=('router+rd+sh_gu','k_b','values','q_b','out','qa+gate+kv_a','routed up','shared down')
free=dict(dram=1e9,l2=1e9,l1=1e9,ta=0.01,lat_l1=0,lat_l2=0,lat_dram=0,lat_sm=0,lat_sm_miss=0,chan=1,l2chan=1)
P=collections.OrderedDict(full={},long_first=dict(skew=1),long_first_no_memory=dict(free,skew=1),l1l2=dict(l1_plain=1,l2_shift=2,l2_hash=0),no_latency=dict(lat_l1=0,lat_l2=0,lat_dram=0),no_bandwidth=dict(dram=1e9,l2=1e9,l1=1e9),no_address=dict(ta=0.01),no_scalar=dict(lat_sm=0,lat_sm_miss=0),
 no_memory=free,no_mem_no_local=dict(free,lat_lds=0,lds_gap=4),no_stall=dict(free,lat_lds=0,lds_gap=4,vm_gap=4,valu_gap=4,branch=4,group_wave=0,first=0,launch=0),
 ch256=dict(l2_shift=2,l2_hash=0),ch256h=dict(l2_shift=2,l2_hash=1),ch256both=dict(l2_shift=2,l2_hash=0,chan_shift=2,chan_hash=0),tlb32=dict(tlb=32,tlb_page=12,tlb_miss=30))
def pick(f):
    s={}
    for l in open(f):
        h,t=l.rstrip('\n').split('|',1); w,ka=t.rsplit(' ',1); q=h.split()
        if w in Z and int(q[1])==256: s.setdefault((w,)+tuple(q[5:8])+(ka[176:] if 'diag' in q[-1] else ka[80:],),[q[-1],ka,0])[2]+=1
    return s
def memory(b):      # zeros behind every pointer of the arguments, up to the next pointer or 64 MiB; written for real, so that the last piece of a tile adds up
    p=sorted({v for v, in struct.iter_unpack('<Q',b[:88 if len(b)>=208 else 40]) if 1<<32<=v<1<<48}); return [(v,np.zeros(min([q-v for q in p if q>v]+[64<<20]),np.uint8)) for v in p]
def one(a):
    N,key,(k,ka,n)=a; w,gx,gy,wx,_=key; b=bytes.fromhex(ka); f=O+'%d-%s-%s-%s-%d.sim'%(N,w.replace('+','_'),gx,gy,abs(hash(key[4]))%9999); t=time.time()
    r=card.launch(mods[k],k,b,(int(gx)*int(wx),int(gy),1),(int(wx),1,1),memory(b),threads=2,dry=False,save=f); S=card.Stored(f); v=S.play(list(P.values()),threads=2); del S; os.unlink(f)
    return dict(rows=N,what=w,groups=int(gx)*int(gy),wg=int(wx),n=n,sim={p:x['us'] for p,x in zip(P,v)},raw=v[0],sec=time.time()-t,ka=ka)
if __name__=='__main__':
    sel=sys.argv[1:] or Z[:3]; o=open(O+'res-'+'_'.join(x.split('+')[0] for x in sel)+'.jsonl','w')
    for N,f in ((64,W+'trace/lists/bundle.txt'),(128,W+'trace128/lists/rows128all.txt')):
        for key,v in pick(f).items():
            if key[0] in sel:
                r=one((N,key,v)); print(json.dumps(r),file=o,flush=True); print(N,r['what'],r['groups'],'n',r['n'],'%.0fs'%r['sec'],' '.join('%s %.1f'%x for x in r['sim'].items()),'waves/simd %d alu/60 %.1f'%(r['raw']['waves_simd'],r['raw']['alu']*1.06/60/1725),flush=True)
