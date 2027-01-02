"""slope.py  same kernel, more bytes: slope of time over bytes, simulated with and without the channel model and with a page cache, at the addresses of the real list"""
import sys
sys.argv=['x','0','1']; src=open('/srv/dev-bulk/builds/hy41/plain/xlat/spread.py').read().split("rng=np.random")[0]; exec(src)
del os.environ['SIM_NOPAUSE']; os.environ['SIM_NOPAUSE']='1'
A={}
mem=[]
for s in open(P+'t8.dump'):
    p=s.split()
    if p[1]!='0': continue
    if p[0]=='MEM': mem.append((int(p[2]),int(p[3])))
    elif (p[2],p[4]) in {('1','engram_kv'),('5','out'),('6','out'),('6','attend+gate'),('6','q_b+k_b+norm'),('0','dense_gate'),('-1','head')} or p[2]=='-1': A.setdefault((p[2],p[4]),p)
mem.sort(); print(list(A),flush=True)
V=[('base',{}),('no channels',{'chan':1,'l2chan':1}),('page cache 48x4K',{'tlb':48,'tlb_page':12,'tlb_miss':3}),('32x2M, 20',{'tlb':32,'tlb_page':21,'tlb_miss':20}),('dram 500',{'dram':500.}),('dram 520',{'dram':520.})]
for (l,w),p in A.items():
    k=p[3]; f,q=K.get(k) or find(k); ka=bytes.fromhex(p[8]); segs=[]; used=set()
    for x in struct.unpack_from('<%dQ'%(len(ka)//8),ka):
        i=bisect.bisect_right(mem,(x,1<<62))-1
        if i<0 or x>=sum(mem[i]) or i in used: continue
        used.add(i); segs.append((mem[i][0],np.zeros(mem[i][1],np.uint8)))
    if sum(len(d) for _,d in segs)>3e8: print('skip',l,w); continue
    o=[]
    for n,par in V:
        try: r=card.launch(q,k,ka,(int(p[5])*int(p[7]),1,1),(int(p[7]),1,1),segs,threads=1,dry=False,par=par); o.append('%s %.2f (%.2f MB)'%(n,r['us'],r.get('dram_b',0)/1e6))
        except Exception as e: o.append(n+' '+str(e)[:70]); break
    print(l,w,k[8:],p[5],p[7],' | '.join(o),flush=True)
