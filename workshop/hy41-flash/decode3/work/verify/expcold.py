"""expcold.py KIND:FMT:K ..   expert launches with code free / from L2 (14 cycles a line) / from card memory (114): rt = down_rt, sl = down_sl of one row (nx-all asked the cards about it). Harness of split (work/dt), private simulator copy simcold."""
import sys; A=sys.argv[1:]; sys.argv=['x']; C='/srv/dev-bulk/builds/hy41/decode3/simcold'; sys.path[:0]=[C]
import card; assert card.HERE==C
sys.path.insert(1,'/srv/dev/projects/hy41-flash/split/work/dt'); from one import *
import pickle; assert card.HERE==C; E=B+'split9/engrt/mod/'; O=B+'split9/dt/'; F=B+'decode3/verify/rec/ex.rec'
for a in A:
    kind,f,k=a.split(':'); f,k=int(f),int(k)
    try: d=pickle.load(open(O+f'fix{f}.pkl','rb'))
    except OSError: d=load(f); d['tiles']=tiles(d['raw'],len(d['ex']),f)
    if kind=='rt':
        p=args(k,f); *addr,stride,step,_,_=struct.unpack('<7Q4I',bytes.fromhex(p[8])); lst,cnt=sim.dr_list(d['ids'],k)
        ws=np.zeros(512*stride,'u1'); ws.reshape(512,stride)[d['ex']]=d['tiles']; z=lambda n:np.zeros(n,'u1')
        mem=list(zip(addr,[ws,lst.view('u1'),d['x'].view('u1').ravel().copy(),d['boost'].ravel().copy(),z(24*64*4*256*4),z(24*16*4),z(k*step*4)])); n=f'vj_hy41_down_rt_{f}'
        card.launch(isa.Code(E+n+'.hsaco'),n,struct.pack('<7Q4I',*addr,stride,step,k,0x44525431),(60*64*12,1,1),(64*12,1,1),mem,dry=False,threads=1,save=F)
    else:
        t=d['tiles']; n=len(d['ex']); M=[(1<<40)+i*(1<<30) for i in range(8)]; idx=np.searchsorted(d['ex'],d['ids'][0]).astype('u4'); q=qa(d['x'][:16],d['up'][:16]); z=lambda n:np.zeros(n,'u1'); nm=f'vj_hy41_down_sl_{f}'
        card.launch(isa.Code(E+nm+'.hsaco'),nm,struct.pack('<7Q2I',*M[:7],t.shape[1],0x534c3634),(768*128,1,1),(128,1,1),[(M[0],t.ravel()),(M[1],idx.view('u1')),(M[3],q.view('u1').ravel()),(M[4],z(196608)),(M[5],z(1536)),(M[6],z(6144))],dry=False,threads=1,save=F)
    r=card.Stored(F).play([dict(dram=520.),dict(dram=520.,fetch=14),dict(dram=520.,fetch=114)]); os.remove(F)
    print(a,'free %.2f L2 %.2f card memory %.2f'%tuple(x['us'] for x in r),flush=True)
