# new.py NAME WAVES K[,K..]   the new kernel against today's: bits, stock and v2 times, counters. Old results are kept in split9/dt/old-*.
import sys,pickle,time; from one import *
name,W,ks=sys.argv[1],int(sys.argv[2]),list(map(int,sys.argv[3].split(','))); import os; f=int(os.environ.get('F','23')); O=B+'split9/dt/'
try: d=pickle.load(open(O+f'fix{f}.pkl','rb'))
except OSError: d=load(f); d['tiles']=tiles(d['raw'],len(d['ex']),f); pickle.dump(d,open(O+f'fix{f}.pkl','wb'))
import os; R=os.environ.get('ROUTE','')                       # ROUTE=same: all rows the same experts in another order; mix: random rows
if R:                                                         # shN: N experts serve all rows, the others one row each; 64 experts: the recorded ones, some twice under another number
    g=np.random.default_rng(7); e=d['ex']
    if R[:2]=='sh':
        n=len(e); more=np.setdiff1d(np.arange(512),e)[::7][:64-n].astype('u4'); ex=np.concatenate([e,more]); src=np.arange(64)%n; o=np.argsort(ex)
        d['w']=d['w'].reshape(n,-1)[src[o]].ravel(); d['tiles']=d['tiles'][src[o]]; e=d['ex']=ex[o]; m=int(R[2:]); p=g.permutation(e)
        d['ids']=np.array([g.permutation(np.concatenate([p[:m],p[m+r*(16-m):m+(r+1)*(16-m)]])) for r in range(4)],'u4')
    else: d['ids']=np.array([g.permutation(e[:16]) if R=='same' else g.choice(e,16,replace=False) for _ in range(4)],'u4')
c=isa.Code(O+name+'.hsaco'); MEAS={2:29.4,3:39.7,4:49.4}
for k in ks:
    try: r0,y0,addr,stride,step,lst,cnt=pickle.load(open(O+f'old{f}-{k}{R}.pkl','rb'))
    except OSError: q=old(f,k,d); pickle.dump(q,open(O+f'old{f}-{k}{R}.pkl','wb')); r0,y0,addr,stride,step,lst,cnt=q
    ws=np.zeros(512*stride,'u1'); ws.reshape(512,stride)[d['ex']]=d['tiles']
    done=np.zeros(24*16,'u4'); y=np.full((k,step),0xffee1234,'u4'); part=np.zeros(24*64*4*256,'u1')
    mem=list(zip(addr,[ws,lst.view('u1'),d['x'].view('u1').ravel().copy(),d['boost'].ravel().copy(),part,done.view('u1'),y.view('u1').ravel()]))
    t=time.time(); r=v2.launch(c,f'vj_hy41_down_rt_{f}',struct.pack('<7Q4I',*addr,stride,step,k,0x44525431),(60*64*W,1,1),(64*W,1,1),mem,dry=False,threads=1,reference=r0)
    s=r['v2']['times']['stock']; print(f'k{k} {cnt} bits differ {int((y[:,:1536]!=y0).sum())} counters left {int((done!=0).sum())} old {r0["us"]:.2f} new stock {s:.2f} v2 {r["us"]:.2f}; new/old simulated {s/r0["us"]:.3f}, new/measured old {s/MEAS[k]:.3f}  ({time.time()-t:.0f}s)')
    show('   old',r0); show('   new',r)
