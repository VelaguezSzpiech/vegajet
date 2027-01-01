"""firstrec.py   ffn_first at 2 to 4 rows, card 1 (and 0 at 4 rows): recorded once, then played with code free / 14 / 114 cycles a line (attwhole.py's copy of the simulator) and with one constant changed on top. Bytes sent per launch on paper."""
import sys; sys.argv=['x']; C='/srv/dev-bulk/builds/hy41/decode3/simcold'; sys.path[:0]=[C,'/srv/dev/projects/hy41-flash/decode3/work/en2new']
import card; assert card.HERE==C, card.HERE
from real import *
E='/srv/dev-bulk/builds/hy41/decode3/en3k/'; fn=load(['/srv/dev-bulk/builds/hy41/decode3/hand-en3k/mod']); O='/srv/dev-bulk/builds/hy41/decode3/verify/rec/'
S=[('code free',{}),('L2 14',dict(fetch=14)),('cold 114',dict(fetch=114)),('+dram lat x2',dict(fetch=114,lat_dram=1090)),('+l2 half',dict(fetch=114,l2=600.)),('+dram 480',dict(fetch=114,dram=480.)),('+arith 1.3',dict(fetch=114,valu_cost=1.38)),('+lds_gap 16',dict(fetch=114,lds_gap=16)),('+ta 8',dict(fetch=114,ta=8))]
R=[]
for k in (2,3,4):
    m=Mem(E+f'new-c1-k{k}.txt'); x=next(r for r in m.runs if r[1]==5 and 'split_first2' in r[2]); ka=bytes(x[7]); own={}
    g=[struct.unpack_from('<3Q6I',ka,48*i) for i in range(3)]; tx=struct.unpack_from('<2Q',ka,200)
    if k==2: print('rows,wg_end,q,rem,shape',[s[3:] for s in g],'tail',struct.unpack_from('<14I',ka,0xc0),flush=True)
    for a in tx:
        if not m.owner(a): m.all.append((a&~0xffff,1<<20))
    m.all.sort(); m.st=np.array([a for a,_ in m.all],np.uint64)
    for v in struct.unpack(f'<{len(ka)//8}Q',ka[:len(ka)//8*8]):
        o=m.get(v) if v>=1<<40 else None
        if o: own[o[0]]=o[1]
    f=O+f'first{k}.rec'; r=card.launch(fn[x[2]],x[2],ka,(x[4]*x[6],1,1),(x[6],1,1),list(own.items()),threads=1,dry=False,save=f)
    print(k,x[2],{a:round(r[a],2) for a in ('us','alu','lds','dram_b','l2_b','l1_b','vmem','waves_simd')},flush=True)
    R.append(card.Stored(f).play([p for _,p in S]))
print(f'{"rows":14s}      2       3       4\nMEASURED c1     16.3    19.6    21.6 (net); c0 16.2 18.6 19.9')
for i,(t,_) in enumerate(S): print(f'{t:14s}'+' '.join(f'{r[i]["us"]:7.2f}' for r in R),flush=True)
