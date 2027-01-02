"""firstlink.py   ffn_first with the link switched on: cold code (114), the end of every group from the simulator, then the cells of the sending groups (48 B a block of 8 rows, to two peers) go through one link one after the other.
Launch end = the later of the last group and the last cell. today = 16 rows a sending group (44 groups), new = 8 rows (86 groups, shared part on the other 154), 240 groups in both."""
import sys,os,glob; sys.argv=['x']; C='/srv/dev-bulk/builds/hy41/decode3/simcold'; sys.path[:0]=[C,'/srv/dev/projects/hy41-flash/decode3/work/en2new']
import card; assert card.HERE==C, card.HERE
from real import *
E='/srv/dev-bulk/builds/hy41/decode3/en3k/'; fn=load(['/srv/dev-bulk/builds/hy41/decode3/hand-en3k/mod']); O='/srv/dev-bulk/builds/hy41/decode3/verify/rec/'; TL=O+'tl'
os.environ['SIM_TLW']='1'; os.environ['SIM_TL']=TL
import ctypes; libc=ctypes.CDLL(None)
MEAS={2:(16.2,16.3),3:(18.6,19.6),4:(19.9,21.7)}
def ends(f,name,n0,ns,per):
    for t in glob.glob(TL+'.*'): os.remove(t)
    r=card.Stored(f).play([dict(fetch=114)])[0]; e={}
    for t in glob.glob(TL+'.*'):
        for l in open(t): a=l.split(); e[int(a[0])]=max(e.get(int(a[0]),0),float(a[3]))
    top=max(e.values()); return r['us'],{g:r['us']-(top-v)/1725. for g,v in e.items()}
for k in (2,3,4):
    m=Mem(E+f'new-c1-k{k}.txt'); x=next(r for r in m.runs if r[1]==5 and 'split_first2' in r[2]); ka=bytearray(x[7])
    for a in struct.unpack_from('<2Q',ka,200):
        if not m.owner(a): m.all.append((a&~0xffff,1<<20))
    m.all.sort(); m.st=np.array([a for a,_ in m.all],np.uint64)
    for q in (16,8):
        b=bytearray(ka); n0=-(-168//q); n1=n0+-(-520//q); sh=240-n1
        for i,v in enumerate((n0,n1,240)): struct.pack_into('<I',b,48*i+28,v)
        if q==8: struct.pack_into('<I',b,32,8); struct.pack_into('<I',b,80,8); struct.pack_into('<2I',b,128,512//sh,512%sh)
        else: assert bytes(b)==bytes(ka),'layout'
        f=O+f'link{k}-{q}.rec'
        if not os.path.exists(f):
            own={}
            for v in struct.unpack(f'<{len(b)//8}Q',b[:len(b)//8*8]):
                o=m.get(v) if v>=1<<40 else None
                if o: own[o[0]]=o[1]
            os.environ.pop('SIM_TL',None); card.launch(fn[x[2]],x[2],bytes(b),(x[4]*x[6],1,1),(x[6],1,1),list(own.items()),threads=1,dry=False,save=f); os.environ['SIM_TL']=TL
        us,e=ends(f,x[2],n0,n1,q); s=sorted(e[g] for g in range(n1) if g in e); o=[e[g] for g in range(n1,240) if g in e]
        out=[]
        for rate in (4.0,5.0,6.85,10.,13.7):
            t=0.
            for i,v in enumerate(s): t=max(t,v)+k*96.*(q//8)/rate/1e3 if i or True else 0
            out.append(f'{rate}:{max(t,max(o),us):.2f}')
        print(f'rows {k} q {q}: sim cold {us:.2f}; sending groups end {s[0]:.2f}..{s[len(s)//2]:.2f}..{s[-1]:.2f}, shared {min(o):.2f}..{max(o):.2f}; with link GB/s {" ".join(out)}; MEASURED c0 {MEAS[k][0]} c1 {MEAS[k][1]}',flush=True)
