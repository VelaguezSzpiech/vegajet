"""lanes.py [part]   every launch kind of way 31 at 128 rows (one window and one sparse layer, without the exchange): how many level 1 sets (64) and level 2 channels (16, 256 bytes) do the lines of one load or store reach, and what does the launch cost
when both are taken straight from the address (l1l2) instead of a hash (model)? The difference is the most that another spacing can bring, SIMULATED. Task lists: the count is set to the size of the list, all entries are 0 (expert 0, token 0),
so experts, gather, combine show their address pattern, not their time."""
import run,card,isa,struct,sys,os,glob,collections,numpy as np
D='/srv/dev-bulk/builds/hy41/ffn/engine_trace3/mod/'; mods={}
for f in sorted(glob.glob(D+'*.hsaco')):
    c=isa.Code(f)
    for n in c.kd: mods.setdefault(n,c)
V=[{},dict(l1_plain=1,l2_shift=2,l2_hash=0)]; EV=np.dtype([('op','<u4'),('at','<u4'),('n','<u4')])
def mem(b,name):
    at,num=(56,struct.unpack_from('<I',b,72)[:1]*1) if '_up_' in name or '_down_' in name else (40,struct.unpack_from('<5I',b,200)) if 'gather' in name else (64,struct.unpack_from('<4I',b,72)) if 'act_all' in name else (None,())
    cnt=struct.unpack_from('<Q',b,at)[0] if at else 0      # how many tiles there are: every place of the list
    p=sorted({v for v, in struct.iter_unpack('<Q',b[:len(b)//8*8]) if 0x1000000000<=v<0x2000000000}); o=[]
    for v in p:
        z=np.zeros(min([q-v for q in p if q>v]+[260<<20]),np.uint8)
        if v==cnt: z[:4*len(num)].view(np.uint32)[:]=num
        o.append((v,z))
    return o
def pattern(f,code):
    """per memory instruction: lines a wave asks for at once, sets, channels, bytes in lines"""
    d=open(f,'rb'); a=np.frombuffer(d.read(64),np.uint64); assert a[7]==EV.itemsize,(a[7],EV.itemsize); d.seek(int(a[1]*a[2]),1); T=collections.defaultdict(lambda:[0,0,0,0]); left=int(a[6]*a[3]); mem_op=[o.base.startswith(('global_','flat_','buffer_')) for o in code.ins]
    for w in range(left):
        m=np.frombuffer(d.read(16),np.uint64); e=np.frombuffer(d.read(int(m[0])*EV.itemsize),EV); l=np.frombuffer(d.read(int(m[1])*8),np.uint64)
        if w%7: continue
        for op,at,n in e:
            if n>>31 or not mem_op[op]: continue
            n=int(n)&0xffff; x=l[at+1:at+1+n]
            t=T[code.ins[op].pc,code.ins[op].base]; t[0]+=1; t[1]+=n; t[2]+=len(np.unique(x%64)); t[3]+=len(np.unique((x>>2)%16))
    return T
if __name__=='__main__':
    seen={}; 
    for l in open('../trace128/lists/rows128all.txt'):
        h,t=l.rstrip('\n').split('|',1); w,ka=t.rsplit(' ',1); q=h.split()
        if q[1]!='256' or q[2]!='0' or 'relay' in q[-1] or 'begin' in q[-1]: continue
        s=seen.setdefault((q[-1],w,q[5],q[6],q[7]),[0,ka]); s[0]+=1
    want=sys.argv[1:]
    for (k,w,gx,gy,wx),(n,ka) in seen.items():
        if want and not any(x in k+' '+w for x in want): continue
        b=bytes.fromhex(ka); f=run.O+'lanes.%d.sim'%os.getpid()
        try:
            card.launch(mods[k],k,b,(int(gx)*int(wx),int(gy),1),(int(wx),1,1),mem(b,k),threads=2,dry=False,save=f); S=card.Stored(f); v=S.play(V,threads=2); T=pattern(f,mods[k])
        except Exception as x: print(k,w,'FAILED',str(x)[:150],flush=True); continue
        finally:
            if os.path.exists(f): os.unlink(f)
        bad=[(pc,o,t) for (pc,o),t in T.items() if t[1]/t[0]>=8 and (t[2]<0.5*min(t[1],64*t[0]) or t[3]<0.5*min(t[1]/4,16*t[0]))]; tot=sum(t[1] for t in T.values())
        print('%-32s %-16s n %3d %6d groups | model %6.1f l1l2 %6.1f us, %+5.1f us a token | lines %d, in crowded loads %.0f %%'%(k,w,n,int(gx)*int(gy),v[0]['us'],v[1]['us'],n/128*(v[1]['us']-v[0]['us']),tot,100*sum(t[1] for _,_,t in bad)/max(tot,1)),flush=True)
        for pc,o,t in sorted(bad,key=lambda x:-x[2][1])[:4]: print('      %-24s at %x: %.0f lines, %.1f sets of 64, %.1f channels of 16, %d times'%(o,pc,t[1]/t[0],t[2]/t[0],t[3]/t[0],t[0]))
