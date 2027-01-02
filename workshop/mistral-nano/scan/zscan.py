import struct,sys,json,numpy as np
path=sys.argv[1]
f=open(path,'rb')
r=lambda fmt:struct.unpack('<'+fmt,f.read(struct.calcsize(fmt)))[0]
s=lambda:f.read(r('Q')).decode('utf-8','replace')
F={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t in F: return r(F[t])
    if t==8: return s()
    et=r('I');n=r('Q');return [val(et) for _ in range(n)]
assert f.read(4)==b'GGUF'; r('I'); nt=r('Q'); nk=r('Q')
for _ in range(nk): s(); val(r('I'))
ts=[]
for _ in range(nt):
    n=s();nd=r('I');d=[r('Q') for _ in range(nd)];t=r('I');o=r('Q');ts.append((n,t,d,o))
base=(f.tell()+31)//32*32
mm=np.memmap(path,np.uint8,'r')
spec={0:(1,4,0),8:(32,34,2),39:(32,17,1)}   # type: elems per block, bytes, scale bytes
report=[]
for name,t,d,o in ts:
    be,bb,sb=spec[t]
    n=int(np.prod(d)); nblk=n//be
    exps=d[2] if ('_exps' in name and len(d)==3) else 1
    per=nblk//exps; rowblk=d[0]//be if t else d[0]
    zfr=[];zblk=0;zrow=0;nrow=0;badscale=0;zero_exp=[]
    for e in range(exps):
        a=np.array(mm[base+o+e*per*bb : base+o+(e+1)*per*bb]).reshape(per,bb)
        if t==0:
            v=a.view('<f4').ravel(); z=(v==0); badscale+=int((~np.isfinite(v)).sum())
            zb=z
        else:
            q=a[:,sb:]
            if t==39:
                z=np.stack([(q&7)==0,((q>>4)&7)==0]); zb=z.all(axis=(0,2)); badscale+=int((a[:,0]==255).sum())
            else:
                z=(q==0); zb=z.all(axis=1)
                sc=a[:,:2].copy().view('<f2').ravel(); badscale+=int((~np.isfinite(sc)).sum())
                zb=zb|(sc==0)
        fr=float(z.mean()); zfr.append(fr); zblk+=int(zb.sum())
        if fr>0.99: zero_exp.append(e)
        if len(d)>1 and per%rowblk==0:
            rows=zb.reshape(-1,rowblk).all(axis=1); zrow+=int(rows.sum()); nrow+=rows.size
    report.append(dict(name=name,type=t,dims=d,zero_frac=float(np.mean(zfr)),max_expert_zero_frac=max(zfr),
        zero_block_frac=zblk/max(1,(nblk if t else n)),zero_rows=zrow,rows=nrow,zero_experts=zero_exp,bad=badscale))
json.dump(report,open('zscan.json','w'))
print('tensors',len(report))
print('all-zero tensors:',[x['name'] for x in report if x['zero_frac']==1.0])
print('tensors with all-zero rows:',[(x['name'],x['zero_rows'],x['rows']) for x in report if x['zero_rows']][:40])
print('experts >99% zero:',sum(len(x['zero_experts']) for x in report),[(x['name'],x['zero_experts'][:8]) for x in report if x['zero_experts']][:20])
print('non-finite scales/values:',sum(x['bad'] for x in report))
for t in (39,8,0):
    g=[x for x in report if x['type']==t]
    w=[np.prod(x['dims']) for x in g]
    print('type',t,'zero elements avg %.4f'%np.average([x['zero_frac'] for x in g],weights=w),'max expert/tensor %.4f'%max(x['max_expert_zero_frac'] for x in g))
print('most zero:',[(x['name'],round(x['zero_frac'],3)) for x in sorted(report,key=lambda x:-x['zero_frac'])[:8]])

import sys as _s; _s.path.insert(0,'/srv/dev-bulk/builds/m5n/scan')
from neurons import dead
off={n:o for n,t,d,o in ts}; sz=768*4096//32*17; out={}
for n in [n for n,t,d,o in ts if n.endswith('ffn_up_exps.weight')]:
    L=int(n.split('.')[1]); dn=f'blk.{L}.ffn_down_exps.weight'
    res=[dead(mm[base+off[n]+e*sz:base+off[n]+(e+1)*sz].tobytes(), mm[base+off[dn]+e*sz:base+off[dn]+(e+1)*sz].tobytes())[:3] for e in range(512)]
    a=np.array(res); out[L]=dict(w1=int(a[:,0].sum()),w2=int(a[:,1].sum()),either=int(a[:,2].sum()),max_expert=int(a[:,2].max()))
    print('layer',L,'dead neurons %.2f%% (w1 rows %d, w2 cols %d, worst expert %d/4096)'%(100*out[L]['either']/(512*4096),out[L]['w1'],out[L]['w2'],out[L]['max_expert']),flush=True)
tot=sum(v['either'] for v in out.values()); print('TOTAL dead neurons %.3f%% = %.2f GiB of expert weights'%(100*tot/(len(out)*512*4096), tot*2*768*17/32/2**30))
json.dump(out,open('neurons.json','w'))
